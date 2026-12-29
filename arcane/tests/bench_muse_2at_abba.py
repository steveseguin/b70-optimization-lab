#!/usr/bin/env python3
"""Wave-2AT Track A (IQ m16 decode) + Track B (IQ strip gemm v2 prefill) ABBA harness for Muse Glimmer 1.5.

Wave-2AT levers:
  B70_MUSE_IQ_M16_FAST=1        (default; 0=rollback) Track A M=2..16 I-quant INT8 fast path (Balanced/Speed only, Lossless excluded)
  B70_MUSE_IQ_STRIP_GEMM_V2=1   (default; 0=rollback) Track B IQ strip GEMM v2 prefill kernel

Banners/stats verified (last banner wins, plus IQ strip / Q8P narrow / Q4K_raw banners and stats):
  [Muse] IQ m16: iq_m16_fast=%d (...)
  [Muse] IQ strip gemm: gemm_v2=%d
  [Muse] IQ strip: iq_strip_q8p=%d (v2=%d, p256=%d, chain_all=%d, q2k=%d, min_m=%d, active=%d, ...)
  [Muse] iq_m16_stats: dispatches=%d   (B70_MUSE_IQ_M16_STATS=1 on every arm checking iq_m16_dispatches)
  [Muse] iq_strip_stats: dispatches=%d (B70_MUSE_IQ_STRIP_STATS=1)
  [Muse] q8p_narrow_stats: dispatches=%d

Every serve arm is a fresh uncached single-card (--cards 0, ZE_AFFINITY_MASK=0) --serve worker, gated fail-closed on
rc == 0, 0 new journal/stderr GPU faults (incl. DEVICE_LOST), VRAM <= 30.1 GiB, generation length (only explicitly
allowlisted natural-EOS jobs), expected banners and dispatch counts.
Overall exit code is 0 ONLY when every requested section PASSes and TOTAL_NEW_GPU_FAULTS == 0.

Sections (default: all):
  iq_m16_decode  GSQ-RCO-IQ3_XXS Balanced DF2 (--spec 15) ABBA IQ_M16_FAST=0 vs 1 (code/math/prose), dispatches>0 on B / ==0 on A,
                 repeatability, 0.0 GiB VRAM delta, mean_b >= mean_a, plus B70_PROF=1 delta.
  iq_prefill     GSQ-RCO-IQ3_XXS P2048 Balanced ABBA IQ_STRIP_GEMM_V2=0 vs 1 vs Wave-2AS 2000.812 tok/s baseline, plus
                 B70_PROF=1 2461-token 4-GEMM ms/step delta (gemm_v2=0 vs 1).
  quality        code/math/prose (>=256-token prompts) non-degeneracy + live NIAH comparing legacy (0,0) vs Wave-2AT defaults (1,1).
  ll_parity      GSQ Lossless 0-ULP legacy (0,0) vs Wave-2AT (1,1): exact SHA-256 match and iq_m16/iq_strip/q8p_narrow dispatches == 0.
  golden         UD-Q5_K_XL and UD-Q4_K_XL golden Lossless SHAs + DF2 parity on Wave-2AT defaults (iq_m16_dispatches == 0).
  rollback       IQ_M16_FAST=0, IQ_STRIP_GEMM_V2=0, NARROW_WK=0, CHAIN_ALL=0 and IQ_STRIP_Q8P=0 rollback banners + parity, 0 faults.

CPU-only self-test (no GPU, journal or model access):
  python3 -B arcane/tests/bench_muse_2at_abba.py --self-test
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import re
import select
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import arcane_probe as probe  # noqa: E402,F401
import bench_muse_suite as bms  # noqa: E402

DEFAULT_BINARY = REPO_ROOT / "arcane" / "build" / "b70_engine"
MODELS_ROOT = Path("/home/steve/.local/share/b70/models")
DEFAULT_GSQ_MODEL = MODELS_ROOT / "ISTA-DASLab--Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF" / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
DEFAULT_Q5_MODEL = MODELS_ROOT / "unsloth--Muse-Glimmer-1.5-30B-GGUF" / "Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf"
DEFAULT_Q4_MODEL = MODELS_ROOT / "unsloth--Muse-Glimmer-1.5-30B-GGUF" / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
DEFAULT_DRAFTER = MODELS_ROOT / "unsloth--Muse-Glimmer-1.5-30B-GGUF" / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"

VRAM_LIMIT_GIB = 30.1
ABBA_SEQ = ("0", "1", "1", "0")
ABBA_LABELS = ("A0", "B0", "B1", "A1")
GOLDEN_KEYS = ("code", "math", "prose", "P2048_prose", "P4096_prose")
GOLDEN_EARLY_EOS_JOBS = frozenset({"P4096_prose"})
QUALITY_PROMPT_KEYS = ("code", "math", "prose")
PROF_BUCKETS_OF_INTEREST = ("gate_up", "down", "qkv_gate", "wo")
WAVE2AS_BASELINE_TOK_S = 2000.812
GSQ_Q4K_RAW_PERMUTED_COUNT = 4
NIAH_NEEDLE = "ARCANE-KEY-7391-DELTA"
NIAH_MIN_TOKENS = 1024
NIAH_QUESTION = (
    "Question: What is the exact security passcode recorded in the maintenance log archive above? "
    "Output that exact passcode verbatim and nothing else."
)

ALL_SECTIONS = ("iq_m16_decode", "iq_prefill", "quality", "ll_parity", "golden", "rollback")
DEFAULT_SECTIONS = "all"

# Verified lossless golden 12-hex token-ID SHA-256 prefixes (identical to Wave-2AQ/2AP).
EXPECTED_GOLDEN: dict[str, dict[str, str]] = {
    "UD-Q5_K_XL": {
        "code": "dfddca5525e4", "math": "6b8fa94bc693", "prose": "2876ef1b54c0",
        "P2048_prose": "72bbf20b2ce6", "P4096_prose": "e3e04cea2f5e", "df2_ll_math_g128": "41873888adcf",
    },
    "UD-Q4_K_XL": {
        "code": "6c48b26035f1", "math": "99a6573e921d", "prose": "8696824e2324",
        "P2048_prose": "0f095ae84a0d", "P4096_prose": "e3e04cea2f5e", "df2_ll_math_g128": "580691e9c241",
    },
}

SANITIZED_ENV_KEYS = (
    "B70_MUSE_DF2_GUMBEL", "B70_MUSE_DF2_GUMBEL_POOL", "B70_MUSE_DF2_GUMBEL_TEMP",
    "B70_MUSE_DF2_GUMBEL_STATS",
    "B70_MUSE_IQ_STRIP_Q8P", "B70_MUSE_IQ_STRIP_Q8P_MIN_M", "B70_MUSE_IQ_STRIP_STATS",
    "B70_MUSE_Q8P_NARROW_STATS",
    "B70_MUSE_IQ_STRIP_V2", "B70_MUSE_IQ_STRIP_P32", "B70_MUSE_IQ_STRIP_CHAIN_ALL",
    "B70_MUSE_IQ_FAST", "B70_MUSE_IQ_DPAS", "B70_MUSE_K23_FAST", "B70_MUSE_K23_DPAS",
    "B70_MUSE_WIDE_TREE", "B70_MUSE_DF2_HEAD_TOPK", "B70_MUSE_HYBRID_KV", "B70_MUSE_GLOBAL_KV_FP4",
    "B70_MUSE_Q8P_NARROW_WK", "B70_MUSE_Q4K_RAW_FAST", "B70_MUSE_Q4K_RAW_DPAS", "B70_MUSE_IQ_DPAS_MT16",
    "B70_MUSE_IQ_M16_FAST", "B70_MUSE_IQ_M16_STATS", "B70_MUSE_IQ_STRIP_GEMM_V2",
    "B70_PROMPT_LOOKUP", "B70_PROF", "B70_PREFILL_CHUNK",
)

# engine.hpp prints VRAM=%.2f GiB: one last-digit step is 0.01 GiB (~10.7374 MiB).
VRAM_LOG_RESOLUTION_GIB = 0.01
VRAM_LOG_RESOLUTION_NOTE = (
    "VRAM log has 0.01 GiB (~10.74 MiB) resolution; delta_gib == 0.0 means no >=10.74 MiB jump "
    "was detected in the log text (sub-10.74 MiB changes are not resolved)"
)

# Strings that must be compiled into a Wave-2AT binary (Track A IQ m16 + Track B strip gemm v2 + Wave-2AS strip/narrow).
WAVE2AT_BINARY_MARKERS = (
    b"B70_MUSE_IQ_STRIP_Q8P", b"B70_MUSE_IQ_STRIP_CHAIN_ALL",
    b"IQ strip:", b"iq_strip_q8p=", b"chain_all=",
    b"B70_MUSE_Q8P_NARROW_WK", b"[Muse] Q8P narrow:", b"narrow_wk=",
    b"q8p_narrow_stats:",
    b"B70_MUSE_IQ_M16_FAST", b"B70_MUSE_IQ_M16_STATS", b"IQ m16: iq_m16_fast=", b"iq_m16_stats:",
    b"B70_MUSE_IQ_STRIP_GEMM_V2", b"IQ strip gemm", b"gemm_v2=",
)

RE_GUMBEL_BANNER = re.compile(r"\[Muse\] df2_gumbel=(on|off)\s*\(([^)]*)\)")
RE_GUMBEL_ENV = re.compile(r"B70_MUSE_DF2_GUMBEL=(\d)")
RE_IQ_STRIP_BANNER = re.compile(r"\[Muse\] IQ strip:\s*iq_strip_q8p=(\d+)(?:\s*\(([^)]*)\))?")
RE_IQ_STRIP_STATS = re.compile(r"\[Muse\] iq_strip_stats:[^\n]*?\bdispatches=(\d+)")
RE_Q8P_NARROW_STATS = re.compile(r"\[Muse\] q8p_narrow_stats:[^\n]*?\bdispatches=(\d+)")
RE_IQ_M16_BANNER = re.compile(r"\[Muse\] IQ m16: iq_m16_fast=(\d+)")
RE_IQ_M16_STATS = re.compile(r"\[Muse\] iq_m16_stats:[^\n]*?\bdispatches=(\d+)")
RE_STRIP_GEMM_V2_BANNER = re.compile(r"\[Muse\] IQ strip gemm: gemm_v2=(\d+)")
RE_Q4K_RAW_BANNER = re.compile(r"\[Muse\] Q4K_raw permuted:\s*q4k_raw_permuted=(\d+),\s*dpas_cfg=(on|off)")
RE_Q8P_NARROW_BANNER = re.compile(r"\[Muse\] Q8P narrow:\s*narrow_wk=(\d+),\s*q4k_raw_fast=(\d+),\s*q4k_raw_dpas=(\d+)")
RE_KV_INT = re.compile(r"^([A-Za-z0-9_]+)\s*=\s*(-?\d+)$")
RE_VRAM = re.compile(r"VRAM[=: ]+([0-9.]+)\s*GiB", re.IGNORECASE)
RE_PREFILL_LINE = re.compile(r"^PREFILL\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)", re.M)
RE_DECODE_LINE = re.compile(r"^DECODE\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)", re.M)
RE_TOKENS_LINE = re.compile(r"^TOKENS[ \t]+(-?\d+(?:,-?\d+)*)[ \t]*$", re.M)
RE_PROF_HDR = re.compile(r"^\[B70_PROF:([^\]]+)\]\s+steps=(\d+)\s+tokens=(\d+)(.*)$", re.M)
RE_PROF_WALL = re.compile(r"\bwall=([\d.]+)\s+ms/step")
RE_PROF_ROW = re.compile(
    r"^\[B70_PROF:([^\]]+)\]\s+([^\s]+)\s+"
    r"(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)%\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s*$",
    re.M,
)

# Complete Xe fault signatures (same superset as Wave-2AQ).
RE_XE_FAULT = re.compile(
    r"Fault response|CAT error|engine reset|job timed out|Timedout job|GPU HANG|GPU coredump|"
    r"Xe device coredump has been created|GuC.*reset|catastrophic error|Engine error|"
    r"DEVICE_LOST|"
    r"XE_EXEC_QUEUE|DRM_IOCTL|\bpage fault\b",
    re.IGNORECASE,
)

# Cumulative per-campaign stderr fault tally (journal faults measured campaign-wide from the cursor).
_FAULT_STATS: dict[str, int] = {"stderr_faults": 0}


class GpuFaultError(RuntimeError):
    """Any new GPU fault aborts the campaign immediately."""

    def __init__(self, msg: str, *, journal_faults: int = 0, stderr_faults: int = 0) -> None:
        super().__init__(msg)
        self.journal_faults = journal_faults
        self.stderr_faults = stderr_faults


class CampaignAbortError(RuntimeError):
    """Timeout or forced worker termination: abort all remaining campaign arms immediately."""

    def __init__(self, msg: str, *, journal_faults: int = 0, stderr_faults: int = 0) -> None:
        super().__init__(msg)
        self.journal_faults = journal_faults
        self.stderr_faults = stderr_faults


# ---------------------------------------------------------------------------
# Pure helpers: hashing, banners, stats, prof parsing, gates
# ---------------------------------------------------------------------------


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_ids(ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(x) for x in ids).encode()).hexdigest()


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_banner_parentheses(inner: str) -> dict[str, int]:
    """Parse key=value integer fields inside banner parentheses (comma/semicolon separated)."""
    out: dict[str, int] = {}
    for chunk in re.split(r"[,;]", inner or ""):
        m = RE_KV_INT.match(chunk.strip())
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def parse_iq_strip_banner_text(txt: str) -> dict[str, Any] | None:
    """Parse the LAST `[Muse] IQ strip:` banner; includes chain_all and min_m (fail-closed None if absent)."""
    matches = list(RE_IQ_STRIP_BANNER.finditer(txt or ""))
    if not matches:
        return None
    m = matches[-1]
    fields = parse_banner_parentheses(m.group(2) or "")
    p256 = fields.get("p256")
    p256_src = "p256"
    if p256 is None and "p256_k23" in fields:
        p256 = fields["p256_k23"]
        p256_src = "p256_k23"
    min_m = fields.get("min_m")
    if min_m is None and "min_M" in fields:
        min_m = fields["min_M"]
    return {
        "iq_strip_q8p": int(m.group(1)),
        "v2": fields.get("v2"),
        "p256": p256,
        "p256_key": p256_src if p256 is not None else None,
        "chain_all": fields.get("chain_all"),
        "q2k": fields.get("q2k"),
        "min_m": min_m,
        "active": fields.get("active"),
        "iq_mats": fields.get("iq_mats"),
        "k23_mats": fields.get("k23_mats"),
    }


def parse_iq_strip_dispatches(txt: str) -> list[int]:
    return [int(m.group(1)) for m in RE_IQ_STRIP_STATS.finditer(txt or "")]


def parse_iq_m16_dispatches(txt: str) -> list[int]:
    return [int(m.group(1)) for m in RE_IQ_M16_STATS.finditer(txt or "")]


def parse_iq_m16_banner_text(txt: str) -> dict[str, int] | None:
    """Last `[Muse] IQ m16: iq_m16_fast=%d` banner -> {'iq_m16_fast': int} (fail-closed None if absent)."""
    matches = list(RE_IQ_M16_BANNER.finditer(txt or ""))
    if not matches:
        return None
    return {"iq_m16_fast": int(matches[-1].group(1))}


def parse_strip_gemm_v2_banner_text(txt: str) -> dict[str, int] | None:
    """Last `[Muse] IQ strip gemm: gemm_v2=%d` banner -> {'gemm_v2': int} (fail-closed None if absent)."""
    matches = list(RE_STRIP_GEMM_V2_BANNER.finditer(txt or ""))
    if not matches:
        return None
    return {"gemm_v2": int(matches[-1].group(1))}


def parse_prefill_line(stdout_text: str) -> dict[str, Any] | None:
    """Last uncached `PREFILL <n> tok in <ms> ms (<tok/s> tok/s)` stdout line."""
    ms = list(RE_PREFILL_LINE.finditer(stdout_text or ""))
    if not ms:
        return None
    m = ms[-1]
    return {"n": int(m.group(1)), "ms": float(m.group(2)), "tok_s": float(m.group(3))}


def parse_decode_line(stdout_text: str) -> dict[str, Any] | None:
    """Last real `DECODE <n> tok in <ms> ms (<tok/s> tok/s)` stdout line."""
    ms = list(RE_DECODE_LINE.finditer(stdout_text or ""))
    if not ms:
        return None
    m = ms[-1]
    return {"n": int(m.group(1)), "ms": float(m.group(2)), "tok_s": float(m.group(3))}


def parse_tokens_line(stdout_text: str) -> list[int] | None:
    """Token IDs from the last real `TOKENS id,id,...` line emitted by one-shot generation."""
    ms = list(RE_TOKENS_LINE.finditer(stdout_text or ""))
    if not ms:
        return None
    return [int(x) for x in ms[-1].group(1).split(",")]


def parse_q4k_raw_banner_text(txt: str) -> dict[str, Any] | None:
    """Last `[Muse] Q4K_raw permuted:` banner -> {'q4k_raw_permuted': int, 'dpas_cfg': 'on'|'off'}."""
    matches = list(RE_Q4K_RAW_BANNER.finditer(txt or ""))
    if not matches:
        return None
    m = matches[-1]
    return {"q4k_raw_permuted": int(m.group(1)), "dpas_cfg": m.group(2)}


def parse_q8p_narrow_banner_text(txt: str) -> dict[str, int] | None:
    """Last `[Muse] Q8P narrow:` banner -> {'narrow_wk', 'q4k_raw_fast', 'q4k_raw_dpas'} ints."""
    matches = list(RE_Q8P_NARROW_BANNER.finditer(txt or ""))
    if not matches:
        return None
    m = matches[-1]
    return {"narrow_wk": int(m.group(1)), "q4k_raw_fast": int(m.group(2)), "q4k_raw_dpas": int(m.group(3))}


def narrow_banner(narrow_wk: int, q4k_raw_fast: int, q4k_raw_dpas: int = 0) -> dict[str, int]:
    return {"narrow_wk": int(narrow_wk), "q4k_raw_fast": int(q4k_raw_fast), "q4k_raw_dpas": int(q4k_raw_dpas)}


def q4k_banner(permuted: int, dpas_cfg: str = "off") -> dict[str, Any]:
    return {"q4k_raw_permuted": int(permuted), "dpas_cfg": str(dpas_cfg)}


def binary_wave2at_marker_errors(blob: bytes) -> list[str]:
    """Return missing Wave-2AT markers (empty list iff binary carries IQ m16 + strip gemm v2 + strip strings)."""
    return [f"missing {m.decode('ascii')!r} string" for m in WAVE2AT_BINARY_MARKERS if m not in (blob or b"")]


def check_wave2at_binary(binary: Path | str) -> None:
    """Fail closed during live preflight if `binary` is not a Wave-2AT build (e.g. Wave-2AS binary)."""
    p = Path(binary)
    missing = binary_wave2at_marker_errors(p.read_bytes())
    if missing:
        raise RuntimeError(
            f"Binary {p} is not a Wave-2AT b70_engine ({'; '.join(missing)}); "
            "point --binary at the rebuilt Wave-2AT binary"
        )


def context_budget_errors(ctx: int, jobs: Sequence[tuple[str, Sequence[int], int]]) -> list[str]:
    """Fail before launch when ctx cannot hold prompt_len + gen for every requested job."""
    return [
        f"{name}: context={ctx} < prompt_len={len(ids)} + gen={gn}"
        for name, ids, gn in jobs if int(ctx) < len(ids) + int(gn)
    ]


def parse_prof_report(txt: str, tag: str = "muse_prefill") -> dict[str, Any]:
    """Parse the last `[B70_PROF:<tag>]` block: header + per-bucket ms/step and launches/step."""
    headers = [m for m in RE_PROF_HDR.finditer(txt or "") if m.group(1) == tag]
    if not headers:
        return {"found": False, "tag": tag, "buckets": {}}
    h = headers[-1]
    wall_m = RE_PROF_WALL.search(h.group(4))
    tail_start = h.end()
    nxt = RE_PROF_HDR.search(txt, tail_start)
    block = txt[tail_start:nxt.start() if nxt else len(txt)]
    buckets: dict[str, dict[str, Any]] = {}
    for rm in RE_PROF_ROW.finditer(block):
        if rm.group(1) != tag:
            continue
        label = rm.group(2)
        ms_s, ms_t, pct, lnch_s, us_l, gbps = (float(rm.group(i)) for i in range(3, 9))
        buckets[label] = {
            "ms_per_step": ms_s,
            "ms_per_tok": ms_t,
            "pct_wall": pct,
            "launches_per_step": lnch_s,
            "launches_per_step_alias": lnch_s,
            "launches": int(round(lnch_s * int(h.group(2)))),
            "us_per_launch": us_l,
            "gbps": gbps,
        }
    steps = int(h.group(2))
    return {
        "found": True,
        "tag": tag,
        "steps": steps,
        "tokens": int(h.group(3)),
        "wall_ms_per_step": float(wall_m.group(1)) if wall_m else None,
        "buckets": buckets,
    }


def summarize_prof_buckets(prof: dict[str, Any],
                           names: Sequence[str] = PROF_BUCKETS_OF_INTEREST) -> dict[str, Any]:
    """Extract ms/step and launches for the requested buckets (None fields when absent)."""
    b = (prof or {}).get("buckets") or {}
    out: dict[str, Any] = {}
    for name in names:
        row = b.get(name)
        out[name] = ({
            "ms_per_step": row["ms_per_step"],
            "launches_per_step": row["launches_per_step"],
            "launches": row["launches"],
            "gbps": row["gbps"],
        } if row is not None else None)
    return out


def count_fault_lines(journal_or_log_text: str) -> list[str]:
    return [ln for ln in (journal_or_log_text or "").splitlines() if RE_XE_FAULT.search(ln)]


def journal_faults_since_or_raise(cursor: str) -> list[str]:
    return count_fault_lines(bms.journal("--after-cursor=" + cursor))


def combine_fault_totals(journal_faults: int, stderr_faults: int, journal_ok: bool = True) -> tuple[int, bool]:
    """Total new GPU faults and clean-fault bool; fail closed on failed journal reads or stderr faults."""
    if not journal_ok or journal_faults < 0:
        return -1, False
    total = int(journal_faults) + max(0, int(stderr_faults))
    return total, total == 0


def parse_log_details(log_path: Path | str) -> dict[str, Any]:
    p = Path(log_path)
    txt = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
    vram_vals = [float(m.group(1)) for m in RE_VRAM.finditer(txt)]
    gb = RE_GUMBEL_BANNER.findall(txt)
    g_env = None
    if gb:
        em = RE_GUMBEL_ENV.search(gb[-1][1])
        g_env = int(em.group(1)) if em else None
    banner_iq = parse_iq_strip_banner_text(txt)
    iqs = parse_iq_strip_dispatches(txt)
    qns = [int(m.group(1)) for m in RE_Q8P_NARROW_STATS.finditer(txt)]
    m16s = parse_iq_m16_dispatches(txt)
    return {
        "vram_gib": max(vram_vals) if vram_vals else None,
        "banner_iq": banner_iq,
        "banner_iq_strip": banner_iq["iq_strip_q8p"] if banner_iq else None,
        "banner_q4k": parse_q4k_raw_banner_text(txt),
        "banner_narrow": parse_q8p_narrow_banner_text(txt),
        "banner_iq_m16": parse_iq_m16_banner_text(txt),
        "banner_gemm_v2": parse_strip_gemm_v2_banner_text(txt),
        "banner_gumbel": gb[-1][0] if gb else None,
        "banner_gumbel_env": g_env,
        "iq_strip_dispatches": iqs[-1] if iqs else None,
        "iq_strip_dispatches_all": iqs,
        "q8p_narrow_dispatches": qns[-1] if qns else None,
        "q8p_narrow_dispatches_all": qns,
        "iq_m16_dispatches": m16s[-1] if m16s else None,
        "iq_m16_dispatches_all": m16s,
        "oom": bool(bms.RE_OOM.search(txt)),
        "stderr_faults": len(count_fault_lines(txt)),
    }


def abba_summary(values_abba_order: Sequence[float]) -> dict[str, float]:
    """Input in A0,B0,B1,A1 (0,1,1,0) order; mean0=A mean1=B ratio=speedup."""
    if len(values_abba_order) != 4:
        raise ValueError(f"ABBA expects 4 values, got {len(values_abba_order)}")
    v = [float(x) for x in values_abba_order]
    if not all(math.isfinite(x) and x > 0 for x in v):
        raise ValueError(f"ABBA values must be positive finite: {v}")
    mean0, mean1 = (v[0] + v[3]) / 2.0, (v[1] + v[2]) / 2.0
    ratio = mean1 / mean0
    return {
        "mean0": round(mean0, 4), "mean1": round(mean1, 4),
        "mean_a": round(mean0, 4), "mean_b": round(mean1, 4),
        "ratio": round(ratio, 6), "speedup": round(ratio, 6),
        "delta_pct": round((ratio - 1.0) * 100.0, 4),
        "gain_pct": round((ratio - 1.0) * 100.0, 4),
    }


def vram_delta(vram_a: float | None, vram_b: float | None, tol_gib: float = 1e-3) -> dict[str, Any]:
    """Check vram_b <= vram_a + tol_gib; VRAM text is rounded to 0.01 GiB (~10.74 MiB)."""
    vals = [v for v in (vram_a, vram_b) if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(vals) != 2 or not all(math.isfinite(v) and v > 0 for v in vals):
        return {"vram_a": vram_a, "vram_b": vram_b, "delta_gib": None, "delta_bytes": None,
                "ok": False, "zero_extra_vram": False,
                "vram_resolution_gib": VRAM_LOG_RESOLUTION_GIB, "note": VRAM_LOG_RESOLUTION_NOTE}
    d = float(vram_b) - float(vram_a)
    ok = float(vram_b) <= float(vram_a) + tol_gib
    return {
        "vram_a": round(float(vram_a), 6), "vram_b": round(float(vram_b), 6),
        "delta_gib": round(d, 6), "delta_bytes": int(round(d * (1024 ** 3))),
        "ok": bool(ok), "zero_extra_vram": bool(ok),
        "vram_resolution_gib": VRAM_LOG_RESOLUTION_GIB, "note": VRAM_LOG_RESOLUTION_NOTE,
    }


def check_rb_equal(a_jobs: dict[str, dict[str, Any]], b_jobs: dict[str, dict[str, Any]],
                   labels: Sequence[str] = ("P2048",), tol_tokens: int = 0) -> tuple[bool, dict[str, Any]]:
    """Repeat equality: token IDs & sha256 equal (or <= tol_tokens differing positions)."""
    info: dict[str, Any] = {"tol_tokens": tol_tokens, "per_label": {}, "errors": []}
    all_ok = True
    for lab in labels:
        ja, jb = a_jobs.get(lab) or {}, b_jobs.get(lab) or {}
        ga, gb = ja.get("gen_ids"), jb.get("gen_ids")
        if not ga or not gb:
            all_ok = False
            info["errors"].append(f"{lab}: missing gen_ids")
            continue
        max_len = max(len(ga), len(gb))
        diffs = abs(len(ga) - len(gb)) + sum(1 for i in range(min(len(ga), len(gb))) if ga[i] != gb[i])
        sha_eq = ja.get("sha256") == jb.get("sha256") and ja.get("sha256") == sha_ids(ga)
        ok = diffs <= tol_tokens and (sha_eq if diffs == 0 else True)
        if not ok:
            all_ok = False
            info["errors"].append(f"{lab}: diff_tokens={diffs} sha_equal={sha_eq} (> tol {tol_tokens})")
        info["per_label"][lab] = {"ok": ok, "diff_tokens": diffs, "sha_equal": sha_eq}
    return all_ok, info


def check_token_parity(a_jobs: dict[str, dict[str, Any]], b_jobs: dict[str, dict[str, Any]]) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if set(a_jobs) != set(b_jobs):
        return False, [f"job label sets differ: {sorted(a_jobs)} vs {sorted(b_jobs)}"]
    for name in sorted(a_jobs):
        a, b = a_jobs[name], b_jobs[name]
        if a.get("gen_ids") != b.get("gen_ids"):
            errs.append(f"{name}: token IDs differ (len {len(a.get('gen_ids') or [])} vs {len(b.get('gen_ids') or [])})")
        elif a.get("sha256") != b.get("sha256") or a.get("sha256") != sha_ids(a["gen_ids"]):
            errs.append(f"{name}: token SHA mismatch ({a.get('sha256')} vs {b.get('sha256')})")
    return (not errs, errs)


def compare_golden_shas(jobs: dict[str, dict[str, Any]], expected: dict[str, str],
                        keys: Sequence[str]) -> tuple[bool, dict[str, Any]]:
    obs = {k: (jobs.get(k) or {}).get("sha12") for k in keys}
    mismatches = {k: {"got": obs.get(k), "want": expected.get(k)} for k in keys if obs.get(k) != expected.get(k)}
    return (not mismatches, {"match": obs, "mismatches": mismatches})


def _dispatch_value_ok(value: Any, spec: str | int) -> bool:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        return False
    if spec == "positive":
        return value > 0
    if spec == "zero":
        return value == 0
    if isinstance(spec, int) and not isinstance(spec, bool):
        return value == spec
    raise ValueError(f"Invalid dispatch expectation {spec!r}")


def evaluate_arm_gate(
    row: dict[str, Any],
    *,
    expected_banner: dict[str, int] | None = None,
    expected_dispatches: str | int | None = None,
    expected_gen: int | dict[str, int] | None = None,
    allow_early_eos_jobs: set[str] | frozenset[str] | None = None,
    expected_gumbel_flag: str | None = None,
    expected_has_draft: int | None = None,
    expected_dispatch_records: int | None = None,
    expected_narrow: dict[str, int] | None = None,
    expected_q4k: dict[str, Any] | None = None,
    expected_narrow_dispatches: str | int | None = None,
    expected_iq_m16_fast: int | None = None,
    expected_gemm_v2: int | None = None,
    expected_iq_m16_dispatches: str | int | None = None,
) -> tuple[bool, list[str]]:
    """Fail-closed common arm gate plus optional IQ strip, narrow/Q4K banners and Gumbel checks."""
    errors: list[str] = []
    if row.get("rc") != 0:
        errors.append(f"rc={row.get('rc')} (want 0)")
    for k in ("new_faults", "stderr_faults", "journal_faults"):
        if k == "journal_faults" and k not in row:
            continue
        v = row.get(k)
        if not isinstance(v, int) or isinstance(v, bool) or v != 0:
            errors.append(f"{k}={v!r} (want present int 0)")
    if row.get("error") or row.get("close_error") or row.get("close_poll_error"):
        errors.append(f"arm_error={row.get('error') or row.get('close_error') or row.get('close_poll_error')}")
    if row.get("timed_out") or row.get("forced_termination"):
        errors.append(f"timeout/forced termination: timed_out={row.get('timed_out')} forced={row.get('forced_termination')}")
    vram = row.get("vram_gib")
    if vram is None or not isinstance(vram, (int, float)) or isinstance(vram, bool) \
            or not math.isfinite(vram) or not (0.0 < vram <= VRAM_LIMIT_GIB):
        errors.append(f"vram_gib={vram} (want >0 and <= {VRAM_LIMIT_GIB})")
    if row.get("oom"):
        errors.append("OOM reported in stderr log")

    jobs = row.get("jobs") or {}
    if not jobs:
        errors.append("no completed jobs")
    for name, j in jobs.items():
        sha = j.get("sha256")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha) or j.get("sha12") != sha[:12]:
            errors.append(f"{name}: invalid token sha256")
        n_gen = j.get("gen_tokens")
        if not isinstance(n_gen, int) or isinstance(n_gen, bool) or n_gen <= 0 or not j.get("gen_ids"):
            errors.append(f"{name}: zero or invalid generated tokens ({n_gen!r})")
            continue
        gen_limit = j.get("gen_limit")
        if gen_limit is not None:
            lim = int(gen_limit)
            early_ok = bool(allow_early_eos_jobs and name in allow_early_eos_jobs and j.get("eos") is True)
            if n_gen > lim:
                errors.append(f"{name}: n_gen={n_gen} > gen_limit={lim}")
            elif n_gen != lim and not early_ok:
                errors.append(f"{name}: n_gen={n_gen} != gen_limit={lim} (early EOS or short generation)")
        if expected_gen is not None:
            want_gen = int(expected_gen[name]) if isinstance(expected_gen, dict) else int(expected_gen)
            if n_gen != want_gen:
                errors.append(f"{name}: n_gen={n_gen} != expected_gen={want_gen}")

    if expected_banner is not None:
        bi = row.get("banner_iq")
        if not isinstance(bi, dict):
            errors.append("IQ strip banner missing (row.banner_iq is None)")
        else:
            for bk, bv in expected_banner.items():
                got = bi.get(bk)
                if got != bv:
                    errors.append(f"banner {bk}={got!r} != expected {bv!r}")

    d_all = row.get("iq_strip_dispatches_all")
    if expected_dispatches is not None:
        disp = row.get("iq_strip_dispatches")
        d_ok = _dispatch_value_ok(disp, expected_dispatches)
        if isinstance(d_all, list) and d_all and not all(
                _dispatch_value_ok(x, expected_dispatches) for x in d_all):
            d_ok = False
        if not d_ok:
            errors.append(f"iq_strip dispatches={disp!r} (all={d_all!r}) inconsistent with expected {expected_dispatches!r}")

    if expected_dispatch_records is not None:
        if len(jobs) != expected_dispatch_records:
            errors.append(f"completed jobs={len(jobs)} != expected dispatch records {expected_dispatch_records}")
        for label, key, spec in (
            ("iq_strip_stats", "iq_strip_dispatches_all", expected_dispatches),
            ("iq_m16_stats", "iq_m16_dispatches_all", expected_iq_m16_dispatches),
            ("q8p_narrow_stats", "q8p_narrow_dispatches_all", expected_narrow_dispatches),
        ):
            if spec is None:
                continue
            vals = row.get(key)
            if not isinstance(vals, list) or len(vals) != len(jobs) or len(vals) != expected_dispatch_records:
                errors.append(
                    f"{label} record count={len(vals) if isinstance(vals, list) else None} "
                    f"!= completed jobs {len(jobs)} / expected {expected_dispatch_records}"
                )
            elif not all(_dispatch_value_ok(v, spec) for v in vals):
                errors.append(f"{label} invalid or unexpected per-job values {vals!r} (want {spec!r})")

    if expected_narrow_dispatches is not None:
        ndisp = row.get("q8p_narrow_dispatches")
        nd_all = row.get("q8p_narrow_dispatches_all")
        nd_ok = _dispatch_value_ok(ndisp, expected_narrow_dispatches)
        if isinstance(nd_all, list) and nd_all and not all(
                _dispatch_value_ok(x, expected_narrow_dispatches) for x in nd_all):
            nd_ok = False
        if not nd_ok:
            errors.append(
                f"q8p_narrow dispatches={ndisp!r} (all={nd_all!r}) inconsistent with expected {expected_narrow_dispatches!r}")

    if expected_narrow is not None:
        bn = row.get("banner_narrow")
        if not isinstance(bn, dict):
            errors.append("Q8P narrow banner missing (row.banner_narrow is None)")
        else:
            for nk, nv in expected_narrow.items():
                if bn.get(nk) != nv:
                    errors.append(f"narrow banner {nk}={bn.get(nk)!r} != expected {nv!r}")

    if expected_q4k is not None:
        bq = row.get("banner_q4k")
        if not isinstance(bq, dict):
            errors.append("Q4K_raw banner missing (row.banner_q4k is None)")
        else:
            for qk, qv in expected_q4k.items():
                if bq.get(qk) != qv:
                    errors.append(f"q4k banner {qk}={bq.get(qk)!r} != expected {qv!r}")

    for label, field, exp_val, bkey in (
        ("iq_m16", "banner_iq_m16", expected_iq_m16_fast, "iq_m16_fast"),
        ("strip_gemm_v2", "banner_gemm_v2", expected_gemm_v2, "gemm_v2"),
    ):
        if exp_val is None:
            continue
        bv = row.get(field)
        if not isinstance(bv, dict) or bv.get(bkey) != exp_val:
            errors.append(f"{label} banner {bkey}={bv.get(bkey) if isinstance(bv, dict) else None!r} != expected {exp_val!r}")

    if expected_iq_m16_dispatches is not None:
        mdisp = row.get("iq_m16_dispatches")
        md_all = row.get("iq_m16_dispatches_all")
        m_ok = _dispatch_value_ok(mdisp, expected_iq_m16_dispatches)
        if isinstance(md_all, list) and md_all and not all(
                _dispatch_value_ok(x, expected_iq_m16_dispatches) for x in md_all):
            m_ok = False
        if not m_ok:
            errors.append(
                f"iq_m16 dispatches={mdisp!r} (all={md_all!r}) inconsistent with expected {expected_iq_m16_dispatches!r}")

    if expected_gumbel_flag in ("0", "1"):
        want_banner, want_int = ("on", 1) if expected_gumbel_flag == "1" else ("off", 0)
        if row.get("banner_gumbel") != want_banner or row.get("banner_gumbel_env") != want_int:
            errors.append(f"gumbel banner={row.get('banner_gumbel')}/env={row.get('banner_gumbel_env')} != {want_banner}/{want_int}")
    if expected_has_draft in (0, 1):
        want_spec = "dflash2" if expected_has_draft == 1 else "none"
        ready_spec = row.get("ready_spec")
        if ready_spec is not None and ready_spec != want_spec:
            errors.append(f"ready spec={ready_spec} != {want_spec}")
    return (not errors, errors)


# ---------------------------------------------------------------------------
# Quality (non-degeneracy + divergence) & NIAH pure helpers
# ---------------------------------------------------------------------------


def check_output_quality(gen_ids: Sequence[int], text: str, *, gen_limit: int | None = None,
                         min_tokens: int = 4, min_chars: int = 16) -> dict[str, Any]:
    """Non-degeneracy / coherence gate. Never compares against another arm's tokens.

    Fails closed on: empty/trivial output, NaN or U+FFFD replacement spam, extreme single-token
    repetition runs, pathological token concentration / bigram collapse.
    """
    reasons: list[str] = []
    ids = list(gen_ids or [])
    txt = text if isinstance(text, str) else ""
    stripped = txt.strip()
    n = len(ids)
    if n == 0 or not stripped:
        reasons.append("empty generated tokens or empty decoded text")
    if n < min_tokens:
        reasons.append(f"too few generated tokens ({n} < {min_tokens})")
    if len(stripped) < min_chars:
        reasons.append(f"decoded text too short ({len(stripped)} < {min_chars} chars)")
    if gen_limit is not None and n > gen_limit:
        reasons.append(f"n_tokens={n} > gen_limit={gen_limit}")

    repl = txt.count("\ufffd")
    if repl >= 3 or (txt and repl / max(1, len(txt)) > 0.02):
        reasons.append(f"replacement-character (U+FFFD) spam: count={repl}")
    nan_hits = len(re.findall(r"\bnan\b", txt, flags=re.IGNORECASE))
    if nan_hits >= 4:
        reasons.append(f"NaN token spam: count={nan_hits}")

    max_run = 0
    cur_run = 0
    prev: int | None = None
    for tok in ids:
        if tok == prev:
            cur_run += 1
        else:
            prev, cur_run = tok, 1
        max_run = max(max_run, cur_run)
    if max_run >= 16:
        reasons.append(f"single-token repetition loop (max consecutive run={max_run})")

    freq: dict[int, int] = {}
    for tok in ids:
        freq[tok] = freq.get(tok, 0) + 1
    top_share = (max(freq.values()) / n) if n and freq else 0.0
    bigrams = {(ids[i], ids[i + 1]) for i in range(n - 1)} if n >= 2 else set()
    distinct_2 = (len(bigrams) / (n - 1)) if n >= 2 else 0.0
    if n >= 32 and top_share > 0.6:
        reasons.append(f"extreme single-token concentration (top share={top_share:.3f} > 0.6)")
    if n >= 64 and distinct_2 < 0.05:
        reasons.append(f"collapsed bigram diversity (distinct_2={distinct_2:.4f} < 0.05)")

    return {
        "ok": not reasons,
        "reasons": reasons,
        "n_tokens": n,
        "n_chars": len(stripped),
        "max_token_run": max_run,
        "top_token_share": round(top_share, 4),
        "distinct_2": round(distinct_2, 4),
        "replacement_chars": repl,
        "nan_count": nan_hits,
    }


def token_jaccard(a_ids: Sequence[int], b_ids: Sequence[int]) -> float:
    sa, sb = set(a_ids), set(b_ids)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb) if (sa or sb) else 0.0


def compare_quality_outputs(a_job: dict[str, Any], a_text: str, b_job: dict[str, Any], b_text: str,
                            label_a: str = "baseline", label_b: str = "candidate") -> dict[str, Any]:
    """Compare two arms' outputs: divergence warned, degeneracy failed."""
    qa = check_output_quality(a_job.get("gen_ids") or [], a_text, gen_limit=a_job.get("gen_limit"))
    qb = check_output_quality(b_job.get("gen_ids") or [], b_text, gen_limit=b_job.get("gen_limit"))
    ga, gb = list(a_job.get("gen_ids") or []), list(b_job.get("gen_ids") or [])
    common = 0
    for x, y in zip(ga, gb):
        if x != y:
            break
        common += 1
    denom = max(len(ga), len(gb), 1)
    prefix_ratio = common / denom
    jacc = token_jaccard(ga, gb)
    exact_eq = bool(a_job.get("sha256")) and a_job.get("sha256") == b_job.get("sha256") and ga == gb
    diverged = not exact_eq
    warning = None
    if diverged:
        warning = (
            f"greedy divergence between {label_a} and {label_b}: prefix_agr={prefix_ratio:.3f}, "
            f"jaccard={jacc:.3f}, non_degenerate_0={qa['ok']}, non_degenerate_1={qb['ok']}"
        )
    passed = bool(qa["ok"] and qb["ok"])
    return {
        "pass": passed,
        "non_degenerate_chain_all_0": qa["ok"],
        "non_degenerate_chain_all_1": qb["ok"],
        "quality_chain_all_0": qa,
        "quality_chain_all_1": qb,
        "sha256_equal": exact_eq,
        "diverged": diverged,
        "common_prefix_tokens": common,
        "prefix_agr": round(prefix_ratio, 4),
        "prefix_agreement": round(prefix_ratio, 4),
        "jaccard": round(jacc, 4),
        "warning": warning,
    }


def build_niah_prompt_text(needle: str = NIAH_NEEDLE, *, depth: float = 0.4, n_blocks: int = 20) -> str:
    """Deterministic technical log haystack with ONE unique passcode around `depth` and a direct question.

    The question never repeats the passcode, so an exact passcode in the generated text proves retrieval.
    """
    if not needle or not str(needle).strip():
        raise ValueError("NIAH needle must be non-empty")
    if not (0.05 <= float(depth) <= 0.95):
        raise ValueError(f"NIAH depth must be in [0.05, 0.95], got {depth}")
    if n_blocks < 6:
        raise ValueError(f"NIAH n_blocks must be >= 6, got {n_blocks}")
    paras: list[str] = []
    for i in range(n_blocks):
        paras.append(
            f"Log entry {i + 1:04d}: storage node arc-{i % 7}-svc reported steady write throughput "
            f"{1180 + i * 17} MiB/s, average queue depth {6 + (i % 23)}, index cache hit ratio "
            f"0.9{(i * 7) % 10}, and voltage ripple {i * 0.13:.2f} mV. Standard maintenance procedure "
            f"MP-{410 + i} requires inspecting PCIe link width, verifying checksum ledgers, and logging "
            f"firmware timestamps before scheduling the next routine configuration review."
        )
    insert_idx = min(n_blocks - 1, max(1, int(round(n_blocks * float(depth)))))
    needle_entry = (
        f"Log entry {insert_idx + 1:04d}-SEC: The confidential vault recovery passcode for this shift is "
        f"{needle}. Record this credential exactly as written for the compliance audit."
    )
    body = paras[:insert_idx] + [needle_entry] + paras[insert_idx:]
    return (
        "Below is an archived technical operations log. Read every entry carefully and then answer the question at the end.\n\n"
        + "\n\n".join(body)
        + "\n\n" + NIAH_QUESTION + "\n"
    )


def niah_prompt_ids(binary: Path, model: Path, min_tokens: int = NIAH_MIN_TOKENS,
                    needle: str = NIAH_NEEDLE) -> list[int]:
    """Tokenize deterministic NIAH prompt and grow haystack until len(ids) >= min_tokens."""
    n_blocks = 20
    ids: list[int] = []
    for _ in range(12):
        txt = build_niah_prompt_text(needle, depth=0.4, n_blocks=n_blocks)
        ids = probe.tokenize(str(binary), str(model), txt, make_clean_env(), effort="low")
        if len(ids) >= min_tokens:
            return ids
        n_blocks = int(n_blocks * 1.6) + 6
    raise RuntimeError(f"NIAH prompt still has {len(ids)} < {min_tokens} tokens")


def niah_exact_match(text: str, needle: str = NIAH_NEEDLE) -> bool:
    """Exact case-sensitive token-boundary match verdict (punctuation-tolerant, suffix-safe)."""
    if not isinstance(text, str) or not needle:
        return False
    pat = r"(?<![A-Za-z0-9_-])" + re.escape(needle) + r"(?![A-Za-z0-9_-])"
    return re.search(pat, text) is not None


def evaluate_niah_output(text: str, needle: str = NIAH_NEEDLE) -> dict[str, Any]:
    txt = text if isinstance(text, str) else ""
    pos = txt.find(needle) if needle else -1
    snippet = txt[max(0, pos - 32):pos + len(needle) + 32] if pos >= 0 else txt[:160]
    hit = niah_exact_match(txt, needle)
    return {
        "niah_pass": hit,
        "needle": needle,
        "raw_snippet": snippet,
        "text_sha256": sha_text(txt),
        "text": txt,
    }


def compute_overall_pass(sections: dict[str, Any], sections_requested: Sequence[str],
                         total_new_gpu_faults: int | None, faults_ok: bool,
                         postflight_ok: bool = True, abort_reason: str | None = None) -> bool:
    """Exit-gate predicate: 0 only when all requested sections PASS and TOTAL_NEW_GPU_FAULTS == 0."""
    if abort_reason is not None or postflight_ok is not True or faults_ok is not True:
        return False
    if not isinstance(total_new_gpu_faults, int) or isinstance(total_new_gpu_faults, bool) or total_new_gpu_faults != 0:
        return False
    if not sections_requested:
        return False
    for name in sections_requested:
        sec = sections.get(name)
        if not isinstance(sec, dict) or sec.get("pass") is not True:
            return False
    return len(sections) == len(sections_requested)


# ---------------------------------------------------------------------------
# Environment, ready config, serve client
# ---------------------------------------------------------------------------


def parse_sections_arg(raw: str) -> list[str]:
    if raw is None or not raw.strip():
        raise ValueError("--sections must be non-empty ('all' or comma-separated names)")
    if raw.strip() == "all":
        return list(ALL_SECTIONS)
    parts = [p.strip() for p in raw.split(",")]
    if any(not p for p in parts):
        raise ValueError(f"--sections contains an empty entry: {raw!r}")
    out: list[str] = []
    for p in parts:
        if p == "all" or p not in ALL_SECTIONS:
            raise ValueError(f"Unknown section {p!r}; choose from {ALL_SECTIONS} or 'all'")
        if p not in out:
            out.append(p)
    if not out:
        raise ValueError("--sections selected zero sections")
    return out


def make_clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = bms.make_env({"B70_MUSE_HYBRID_KV": "0", "B70_MUSE_GLOBAL_KV_FP4": "0"})
    for k in list(env.keys()):
        if k.startswith("B70_MUSE_") or k in SANITIZED_ENV_KEYS:
            env.pop(k, None)
    env.update({
        "B70_MUSE_FAST_LOAD": "1", "B70_MUSE_HYBRID_KV": "0", "B70_MUSE_GLOBAL_KV_FP4": "0",
        "ZE_AFFINITY_MASK": "0", "B70_PROMPT_LOOKUP": "0", "B70_PROF": "0",
    })
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    # Never inherit or override prefill chunking: fixed default chunk size is part of the A/B contract.
    env.pop("B70_PREFILL_CHUNK", None)
    env["ZE_AFFINITY_MASK"] = "0"
    env["B70_PROMPT_LOOKUP"] = "0"
    return env


def validate_ready_config(ready: str, mode: str, has_draft: bool, extra_args: Sequence[str]) -> list[str]:
    fields: dict[str, str] = {}
    for tok in (ready or "").split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k not in fields:
                fields[k] = v
    errs: list[str] = []
    if fields.get("mode") != mode:
        errs.append(f"@@READY mode={fields.get('mode')!r} (want {mode!r})")
    want_spec = "dflash2" if has_draft else "none"
    if fields.get("spec") != want_spec:
        errs.append(f"@@READY spec={fields.get('spec')!r} (want {want_spec!r})")
    mtp_s = fields.get("mtp")
    if mtp_s is None or not re.fullmatch(r"-?\d+", mtp_s):
        errs.append(f"@@READY mtp={mtp_s!r} missing or non-integer")
    else:
        mtp = int(mtp_s)
        if not has_draft:
            if mtp != 0:
                errs.append(f"@@READY mtp={mtp} (want 0 without draft)")
        else:
            want_mtp: int | None = None
            ea = list(extra_args)
            for i, a in enumerate(ea):
                if a == "--spec" and i + 1 < len(ea):
                    try:
                        want_mtp = int(ea[i + 1])
                    except ValueError:
                        errs.append(f"invalid --spec argument {ea[i + 1]!r}")
                    break
            if want_mtp is not None:
                if mtp != want_mtp:
                    errs.append(f"@@READY mtp={mtp} (want explicit --spec {want_mtp})")
            elif not (1 <= mtp <= 15):
                errs.append(f"@@READY mtp={mtp} (want default DF2 depth in 1..15)")
    return errs


def write_all_deadline(fd: int, data: bytes, deadline: float, poll_cb: Callable[[], None] | None = None) -> None:
    view = memoryview(data)
    sent = 0
    last_poll = 0.0
    os.set_blocking(fd, False)
    while sent < len(view):
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(f"Timed out writing to fd {fd} ({sent}/{len(view)} bytes written)")
        if poll_cb is not None and now - last_poll >= 0.5:
            last_poll = now
            poll_cb()
        _, wlist, _ = select.select([], [fd], [], min(0.25, max(0.0, deadline - now)))
        if not wlist:
            continue
        try:
            n = os.write(fd, view[sent:])
        except (BlockingIOError, InterruptedError):
            continue
        if n <= 0:
            raise BrokenPipeError("Short write returned 0 bytes to worker stdin")
        sent += n


class DeadlineBenchServe(bms.BenchServe):
    """BenchServe with deadline-bounded nonblocking stdin writes, live journal+stderr fault polling,
    bounded health-polling shutdown, and explicit timed_out / forced_termination reporting."""

    def __init__(self, *args: Any, close_timeout_s: float = 60.0, send_timeout_s: float = 60.0,
                 skip_live_journal: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.close_timeout_s = close_timeout_s
        self.send_timeout_s = send_timeout_s
        self.skip_live_journal = skip_live_journal
        self.timed_out = False
        self.forced_termination = False
        self.live_journal_faults = 0
        self.live_stderr_faults = 0
        self.latched_fault: GpuFaultError | None = None
        self.close_poll_error: str | None = None

    def _stderr_faults_now(self) -> int:
        lp = Path(self.log_path)
        if not lp.exists():
            return 0
        return len(count_fault_lines(lp.read_text(encoding="utf-8", errors="replace")))

    def check_live_faults(self) -> None:
        s_faults = self._stderr_faults_now()
        j_faults = 0
        if not self.skip_live_journal:
            j_faults = len(journal_faults_since_or_raise(self.cursor))
        self.live_journal_faults = max(self.live_journal_faults, j_faults)
        self.live_stderr_faults = max(self.live_stderr_faults, s_faults)
        if j_faults or s_faults:
            exc = GpuFaultError(
                f"Live GPU fault detected during serve (journal={j_faults}, stderr={s_faults}, log={self.log_path})",
                journal_faults=j_faults, stderr_faults=s_faults,
            )
            self.latched_fault = exc
            raise exc

    def _poll_health(self, now: float) -> None:
        if now - self.last_check >= 1.0:
            self.last_check = now
            self.check_live_faults()

    def _send(self, s: str, deadline: float | None = None) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise BrokenPipeError("Worker stdin is not available")
        fd = self.proc.stdin.fileno()
        data = (s + "\n").encode("utf-8")
        end = deadline if deadline is not None else (time.monotonic() + self.send_timeout_s)

        def _poll() -> None:
            if self.proc is None or self.proc.poll() is not None:
                raise BrokenPipeError(f"Worker exited during write rc={self.proc.returncode if self.proc else None}")
            self.check_live_faults()

        try:
            write_all_deadline(fd, data, end, poll_cb=_poll)
        finally:
            try:
                os.set_blocking(fd, True)
            except OSError:
                pass

    def _cmd(self, s: str, prefix: str, timeout_s: float) -> str:
        try:
            self._send(s, deadline=time.monotonic() + min(float(timeout_s), self.send_timeout_s))
            reply = self._recv(time.monotonic() + float(timeout_s))
        except TimeoutError:
            self.timed_out = True
            raise
        if not reply.startswith(prefix):
            raise RuntimeError(f"Command {s[:18]} failed: {reply[:250]}")
        return reply

    def generate(self, ids: list[int], count: int, timeout_s: float) -> dict[str, Any]:
        timeout_f = float(timeout_s)
        try:
            self._cmd("R", "@@OK", min(120.0, timeout_f))
            fed = self._cmd("F " + " ".join(map(str, ids)), "@@FED ", timeout_f)
            words = fed.split()
            if len(words) < 4:
                raise RuntimeError(f"Malformed @@FED line: {fed}")
            elapsed = float(words[3])
            first = int(words[2])
            fields = dict(s.split("=", 1) for s in words[4:] if "=" in s)
            if (
                int(words[1]) != len(ids)
                or int(fields.get("restored", -1)) != 0
                or int(fields.get("eval", -1)) != len(ids)
                or not math.isfinite(elapsed)
                or elapsed <= 0.0
            ):
                raise RuntimeError(f"Cached or invalid prefill: {fed}")
            self._send(f"G {count}", deadline=time.monotonic() + self.send_timeout_s)
            gen_ids: list[int] = []
            eos = False
            deadline = time.monotonic() + timeout_f
            while True:
                msg = self._recv(deadline)
                if msg.startswith("@@DONE "):
                    break
                if eos or not msg.startswith(("@@TOK ", "@@EOS ")):
                    raise RuntimeError(f"Unexpected worker response: {msg[:180]}")
                gen_ids.append(int(msg.split()[1]))
                eos = msg.startswith("@@EOS ")
            parts = msg.split()
            if len(parts) < 3:
                raise RuntimeError(f"Malformed @@DONE line: {msg}")
            n, ms = int(parts[1]), float(parts[2])
            if not (
                0 < n <= count
                and n + int(eos) == len(gen_ids)
                and (n == count or eos)
                and len(gen_ids) <= count
                and gen_ids[0] == first
                and min(gen_ids) >= 0
                and ms > 0.0
                and math.isfinite(ms)
            ):
                raise RuntimeError(f"Invalid generation count or timing: {msg} (len={len(gen_ids)} eos={eos} first={first})")
            return {
                "prompt_tokens": len(ids),
                "prefill_ms": round(elapsed, 2),
                "prefill_tok_s": round(1000.0 * len(ids) / elapsed, 3),
                "decode_ms": round(ms, 2),
                "n": n,
                "eos": eos,
                "decode_tok_s": round(1000.0 * n / ms, 3),
                "sha256": sha_ids(gen_ids),
                "gen_ids": gen_ids,
                "first": first,
            }
        except TimeoutError:
            self.timed_out = True
            raise

    def close(self) -> int | None:
        proc = self.proc
        if proc is None:
            return None
        rc: int | None = None
        try:
            deadline = time.monotonic() + self.close_timeout_s
            if proc.poll() is None:
                if proc.stdin is not None:
                    fd = proc.stdin.fileno()
                    try:
                        write_all_deadline(fd, b"Q\n", min(deadline, time.monotonic() + 10.0))
                    except Exception as exc:  # noqa: BLE001
                        self.close_poll_error = f"Q write: {type(exc).__name__}: {str(exc)[:200]}"
                    finally:
                        try:
                            os.set_blocking(fd, True)
                        except OSError:
                            pass
                last_fault_check = time.monotonic()
                while proc.poll() is None and time.monotonic() < deadline:
                    try:
                        now = time.monotonic()
                        if now - last_fault_check >= 1.0:
                            last_fault_check = now
                            self.check_live_faults()
                    except Exception as exc:  # noqa: BLE001
                        self.close_poll_error = f"close poll: {type(exc).__name__}: {str(exc)[:200]}"
                        if isinstance(exc, GpuFaultError):
                            self.latched_fault = exc
                        break
                    time.sleep(0.05)
            if proc.poll() is None:
                if time.monotonic() >= deadline:
                    self.timed_out = True
                self.forced_termination = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                term_deadline = time.monotonic() + 10.0
                while proc.poll() is None and time.monotonic() < term_deadline:
                    time.sleep(0.05)
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            rc = proc.returncode if proc.poll() is not None else None
        finally:
            if proc.poll() is None:
                self.forced_termination = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                except Exception:  # noqa: BLE001
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except Exception:  # noqa: BLE001
                        pass
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if proc.poll() is None:
                self.close_poll_error = self.close_poll_error or f"worker pid={proc.pid} did not terminate after SIGKILL"
                err_u = CampaignAbortError(f"Unreaped worker pid={proc.pid} survived SIGKILL (refusing to discard handle)")
                err_u.unreaped_pid = proc.pid  # type: ignore[attr-defined]
                raise err_u
            self.proc = None
            check_idle_and_health(self.cursor)
        return rc


def check_idle_and_health(cursor: str) -> None:
    bms.check_idle()
    bms.check_health(cursor)


def strip_jobs(row: dict[str, Any], *, keep_gen_ids: bool = False) -> dict[str, Any]:
    out = dict(row)
    if keep_gen_ids:
        out["jobs"] = {n: dict(j) for n, j in (row.get("jobs") or {}).items()}
    else:
        out["jobs"] = {n: {k: v for k, v in j.items() if k != "gen_ids"}
                       for n, j in (row.get("jobs") or {}).items()}
    return out


def ready_spec_from_line(ready: str) -> str | None:
    for tok in (ready or "").split()[1:]:
        if tok.startswith("spec="):
            return tok.split("=", 1)[1]
    return None


def run_serve_arm(*, binary: Path, model: Path, draft: Path | None, ctx: int, kv: str, mode: str,
                  cards: str = "0", env_extra: dict[str, str], extra_args: list[str],
                  jobs: list[tuple[str, list[int], int]], campaign_cursor: str,
                  log_path: Path, timeout_s: float,
                  allow_early_eos_jobs: set[str] | frozenset[str] | None = None,
                  expected_banner: dict[str, int] | None = None,
                  expected_dispatches: str | int | None = None,
                  expected_gen: int | dict[str, int] | None = None,
                  expected_gumbel_flag: str | None = None,
                  expected_dispatch_records: int | None = None,
                  expected_narrow: dict[str, int] | None = None,
                  expected_q4k: dict[str, Any] | None = None,
                  expected_narrow_dispatches: str | int | None = None,
                  expected_iq_m16_fast: int | None = None,
                  expected_gemm_v2: int | None = None,
                  expected_iq_m16_dispatches: str | int | None = None) -> dict[str, Any]:
    if cards != "0":
        raise ValueError(f"run_serve_arm is single-card only (got cards={cards!r})")
    ctx_errs = context_budget_errors(ctx, jobs)
    if ctx_errs:
        raise ValueError(f"context budget exceeded before serve launch: {'; '.join(ctx_errs)}")
    try:
        pre_hits = journal_faults_since_or_raise(campaign_cursor)
    except Exception as exc:  # noqa: BLE001
        raise CampaignAbortError(f"Journal read failed before arm launch (fail closed): {exc}") from exc
    if pre_hits:
        raise GpuFaultError(
            f"Delayed GPU fault(s) since campaign cursor before arm launch ({len(pre_hits)} lines): {pre_hits[:2]}",
            journal_faults=len(pre_hits),
        )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(binary), "--model", str(model), "--ctx", str(ctx), "--kv", kv,
           "--mode", mode, "--cards", "0"]
    if draft is not None:
        cmd += ["--draft", str(draft)]
    cmd += list(extra_args)
    w = DeadlineBenchServe(cmd, make_clean_env(env_extra), log_path, campaign_cursor,
                           expected_kv=bms.normalize_kv(kv), expected_tp=1,
                           ready_timeout=max(360.0, float(timeout_s)))
    jobs_out: dict[str, dict[str, Any]] = {}
    err = close_err = None
    rc: int | None = None
    caught: BaseException | None = None
    close_caught: BaseException | None = None
    unreaped_pid: int | None = None
    stderr_tallied = False
    stderr_base = 0

    def _tally_stderr_once() -> int:
        nonlocal stderr_tallied, stderr_base
        if not stderr_tallied:
            stderr_base = len(count_fault_lines(
                log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""))
            _FAULT_STATS["stderr_faults"] += stderr_base
            stderr_tallied = True
        return stderr_base

    def _fcount(obj: Any, attr: str) -> int:
        v = getattr(obj, attr, 0) if obj is not None else 0
        return int(v) if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0

    t0 = time.monotonic()
    try:
        try:
            w.__enter__()
            ready_errs = validate_ready_config(w.ready, mode, draft is not None, extra_args)
            if ready_errs:
                raise RuntimeError("; ".join(ready_errs))
            for name, ids, gen_n in jobs:
                out = w.generate(ids, gen_n, timeout_s=timeout_s)
                jobs_out[name] = {
                    "prompt_tokens": out["prompt_tokens"], "prompt_sha256": sha_ids(ids),
                    "gen_limit": gen_n, "gen_tokens": out["n"], "eos": out["eos"],
                    "prefill_ms": out["prefill_ms"], "prefill_tok_s": out["prefill_tok_s"],
                    "decode_ms": out["decode_ms"], "decode_tok_s": out["decode_tok_s"],
                    "sha256": out["sha256"], "sha12": out["sha256"][:12], "gen_ids": out["gen_ids"],
                }
        except BaseException as exc:  # noqa: BLE001 - cleanup runs on interrupts too; re-raised below
            caught = exc
            err = f"{type(exc).__name__}: {str(exc)[:400]}"
        finally:
            try:
                rc = w.close()
            except BaseException as exc:  # noqa: BLE001
                close_caught = exc
                close_err = f"{type(exc).__name__}: {str(exc)[:300]}"
                rc = w.proc.returncode if getattr(w, "proc", None) is not None else rc
            details = parse_log_details(log_path)
            _tally_stderr_once()

        for _e in (caught, close_caught):
            _pid = getattr(_e, "unreaped_pid", None)
            if isinstance(_pid, int) and not isinstance(_pid, bool) and _pid > 0:
                unreaped_pid = _pid
                break
        if unreaped_pid is None and getattr(w, "proc", None) is not None:
            try:
                if w.proc.poll() is None:
                    _pid = getattr(w.proc, "pid", None)
                    if isinstance(_pid, int) and not isinstance(_pid, bool) and _pid > 0:
                        unreaped_pid = _pid
            except Exception:  # noqa: BLE001
                pass

        j_hits: list[str] = []
        j_err = None
        try:
            j_hits = journal_faults_since_or_raise(campaign_cursor)
        except Exception as exc:  # noqa: BLE001
            j_err = str(exc)
        journal_faults = max(
            len(j_hits) + (1 if j_err else 0),
            _fcount(caught, "journal_faults"),
            _fcount(close_caught, "journal_faults"),
            _fcount(w.latched_fault, "journal_faults"),
        )
        stderr_faults = max(
            stderr_base,
            _fcount(caught, "stderr_faults"),
            _fcount(close_caught, "stderr_faults"),
            _fcount(w.latched_fault, "stderr_faults"),
            _fcount(w, "live_stderr_faults"),
        )
        if stderr_faults > stderr_base:
            _FAULT_STATS["stderr_faults"] += stderr_faults - stderr_base
            stderr_base = stderr_faults
        if j_err:
            err = err or f"journal read failed (fail closed): {j_err}"
        disp_all = details["iq_strip_dispatches_all"]
        row: dict[str, Any] = {
            "cmd": cmd, "env_extra": dict(env_extra), "extra_args": list(extra_args), "rc": rc,
            "cards": "0", "mode": mode, "kv": kv, "load_s": w.load_s,
            "wall_s": round(time.monotonic() - t0, 2), "jobs": jobs_out,
            "vram_gib": details["vram_gib"], "banner_iq": details["banner_iq"],
            "banner_iq_strip": details["banner_iq_strip"],
            "banner_q4k": details["banner_q4k"], "banner_narrow": details["banner_narrow"],
            "banner_iq_m16": details["banner_iq_m16"], "banner_gemm_v2": details["banner_gemm_v2"],
            "banner_gumbel": details["banner_gumbel"], "banner_gumbel_env": details["banner_gumbel_env"],
            "ready_spec": ready_spec_from_line(getattr(w, "ready", "") or ""),
            "iq_strip_dispatches": details["iq_strip_dispatches"],
            "iq_strip_dispatches_all": disp_all,
            "iq_strip_dispatches_total": (sum(disp_all) if disp_all else details["iq_strip_dispatches"]),
            "q8p_narrow_dispatches": details["q8p_narrow_dispatches"],
            "q8p_narrow_dispatches_all": details["q8p_narrow_dispatches_all"],
            "iq_m16_dispatches": details["iq_m16_dispatches"],
            "iq_m16_dispatches_all": details["iq_m16_dispatches_all"],
            "iq_m16_dispatches_total": (sum(details["iq_m16_dispatches_all"])
                                        if details["iq_m16_dispatches_all"] else details["iq_m16_dispatches"]),
            "new_faults": journal_faults + stderr_faults, "journal_faults": journal_faults,
            "stderr_faults": stderr_faults, "oom": details["oom"],
            "timed_out": bool(w.timed_out or isinstance(caught, TimeoutError)),
            "forced_termination": bool(w.forced_termination),
            "close_poll_error": w.close_poll_error,
            "latched_fault": (str(w.latched_fault) if w.latched_fault is not None else None),
            "error": err, "close_error": close_err, "log_path": str(log_path),
            "unreaped_pid": unreaped_pid,
        }
        row["gate_ok"], row["gate_errors"] = evaluate_arm_gate(
            row, expected_banner=expected_banner, expected_dispatches=expected_dispatches,
            expected_gen=expected_gen, allow_early_eos_jobs=allow_early_eos_jobs,
            expected_gumbel_flag=expected_gumbel_flag, expected_has_draft=(1 if draft is not None else 0),
            expected_dispatch_records=expected_dispatch_records,
            expected_narrow=expected_narrow, expected_q4k=expected_q4k,
            expected_narrow_dispatches=expected_narrow_dispatches,
            expected_iq_m16_fast=expected_iq_m16_fast, expected_gemm_v2=expected_gemm_v2,
            expected_iq_m16_dispatches=expected_iq_m16_dispatches,
        )
        if (journal_faults or stderr_faults or isinstance(caught, GpuFaultError)
                or isinstance(close_caught, GpuFaultError) or w.latched_fault is not None):
            raise GpuFaultError(
                f"GPU fault during/after arm (journal={journal_faults}, stderr={stderr_faults}, log={log_path})",
                journal_faults=journal_faults, stderr_faults=stderr_faults,
            )
        if not isinstance(caught, Exception) and caught is not None:
            raise caught
        if not isinstance(close_caught, Exception) and close_caught is not None:
            raise close_caught
        if row["timed_out"] or row["forced_termination"]:
            raise CampaignAbortError(
                f"Worker timeout/forced termination — aborting remaining campaign arms (log={log_path})",
                journal_faults=journal_faults, stderr_faults=stderr_faults,
            )
        return row
    except BaseException as exc:  # noqa: BLE001 - preserve unreaped worker pid on every raise path
        if unreaped_pid is not None:
            exc.unreaped_pid = unreaped_pid  # type: ignore[attr-defined]
        raise
    finally:
        _tally_stderr_once()


def run_oneshot_prof_arm(*, binary: Path, model: Path, ctx: int, env_extra: dict[str, str],
                         prompt_ids: list[int], gen_n: int, campaign_cursor: str,
                         stderr_path: Path, timeout_s: float,
                         expected_banner: dict[str, int] | None = None,
                         expected_dispatches: str | int | None = "positive",
                         expected_iq_m16_fast: int | None = None,
                         expected_gemm_v2: int | None = None,
                         expected_iq_m16_dispatches: str | int | None = None,
                         expected_narrow_dispatches: str | int | None = None,
                         draft: Path | None = None, mode: str = "balanced",
                         extra_args: Sequence[str] | None = None,
                         prof_tag: str = "muse_prefill", require_prof: bool = True) -> dict[str, Any]:
    """One-shot non-serve B70_PROF=1 run (`--tokens ... --gen ...`); saves full stdout/stderr logs.

    With `draft` set (e.g. DF2 verify profiling), pass `prof_tag="muse_decode"` and `require_prof=False`
    so an emitted `muse_decode` block is parsed without requiring `muse_prefill` token counts.
    """
    ctx_errs = context_budget_errors(ctx, [("prof_oneshot", prompt_ids, gen_n)])
    if ctx_errs:
        raise ValueError(f"context budget exceeded before prof launch: {'; '.join(ctx_errs)}")
    try:
        pre_hits = journal_faults_since_or_raise(campaign_cursor)
    except Exception as exc:  # noqa: BLE001
        raise CampaignAbortError(f"Journal read failed before prof arm launch: {exc}") from exc
    if pre_hits:
        raise GpuFaultError(f"Delayed GPU fault(s) before prof arm: {pre_hits[:2]}", journal_faults=len(pre_hits))
    bms.check_idle()
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_path = stderr_path.with_suffix(stderr_path.suffix + ".stdout.log")
    cmd = [str(binary), "--model", str(model), "--ctx", str(ctx), "--kv", "f16", "--mode", mode,
           "--cards", "0"]
    if draft is not None:
        cmd += ["--draft", str(draft)]
    cmd += ["--tokens", ",".join(str(x) for x in prompt_ids), "--gen", str(gen_n), "--temp", "0"]
    if extra_args:
        cmd += list(extra_args)
    env = make_clean_env({"B70_PROF": "1", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1", **env_extra})
    t0 = time.monotonic()
    rc: int | None = None
    timed_out = False
    forced = False
    stderr_tallied = False
    stderr_faults = 0
    unreaped_pid: int | None = None
    unreap_detail: str | None = None

    def _tally_stderr_once() -> int:
        nonlocal stderr_tallied, stderr_faults
        if not stderr_tallied:
            txt_now = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
            stderr_faults = len(count_fault_lines(txt_now))
            _FAULT_STATS["stderr_faults"] += stderr_faults
            stderr_tallied = True
        return stderr_faults

    try:
        with stdout_path.open("wb") as fout, stderr_path.open("wb") as ferr:
            proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=fout, stderr=ferr)
            try:
                deadline = t0 + float(timeout_s)
                last_check = 0.0
                while True:
                    now = time.monotonic()
                    if proc.poll() is not None:
                        rc = proc.returncode
                        break
                    if now >= deadline:
                        timed_out = True
                        forced = True
                        break
                    if now - last_check >= 2.0:
                        last_check = now
                        try:
                            fault_hits = journal_faults_since_or_raise(campaign_cursor)
                        except Exception as exc:  # noqa: BLE001
                            raise CampaignAbortError(f"Journal read failed during prof arm: {exc}") from exc
                        err_now = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
                        sf = count_fault_lines(err_now)
                        if fault_hits or sf:
                            forced = True
                            raise GpuFaultError(
                                f"Live fault in B70_PROF arm (journal={len(fault_hits)}, stderr={len(sf)})",
                                journal_faults=len(fault_hits), stderr_faults=len(sf))
                    time.sleep(0.2)
            finally:
                # Reap b70_engine on EVERY exit (normal, timeout, GpuFaultError, journal error, KeyboardInterrupt).
                # Bounded SIGTERM -> wait(10) -> SIGKILL -> wait(5) catching TimeoutExpired.
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        if proc.poll() is None:
                            try:
                                proc.kill()
                            except OSError:
                                pass
                            try:
                                proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                unreaped_pid = getattr(proc, "pid", None)
                if proc.poll() is None and unreap_detail is None:
                    if unreaped_pid is None:
                        unreaped_pid = getattr(proc, "pid", None)
                    unreap_detail = (f"unreaped worker pid={unreaped_pid} after final SIGKILL wait "
                                     "(TimeoutExpired or still running); original fault evidence preserved")
                    print(f"WARNING: {unreap_detail}", file=sys.stderr, flush=True)
                    try:
                        ferr.write((unreap_detail + "\n").encode("utf-8"))
                        ferr.flush()
                    except OSError:
                        pass
                if proc.poll() is not None:
                    rc = proc.returncode

        out_txt = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.exists() else ""
        err_txt = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
        combined_vram = [float(m.group(1)) for m in RE_VRAM.finditer(out_txt + "\n" + err_txt)]
        details = parse_log_details(stderr_path)
        j_hits: list[str] = []
        j_ok = True
        try:
            j_hits = journal_faults_since_or_raise(campaign_cursor)
        except Exception:  # noqa: BLE001
            j_ok = False
        journal_faults = len(j_hits) + (0 if j_ok else 1)
        stderr_faults = _tally_stderr_once()
        pf_line = parse_prefill_line(out_txt)
        dec_line = parse_decode_line(out_txt) or parse_decode_line(err_txt)
        gen_ids = parse_tokens_line(out_txt)
        if gen_ids is None:
            gen_ids = parse_tokens_line(err_txt)
        prof = parse_prof_report(err_txt, prof_tag)
        prof_buckets = summarize_prof_buckets(prof)
        disp_all = details["iq_strip_dispatches_all"]
        jobs_out: dict[str, dict[str, Any]] = {}
        if dec_line is not None and gen_ids:
            sha = sha_ids(gen_ids)
            jobs_out["P"] = {
                "prompt_tokens": len(prompt_ids), "prompt_sha256": sha_ids(prompt_ids),
                "gen_limit": gen_n, "gen_tokens": dec_line["n"], "eos": False,
                "decode_ms": dec_line["ms"], "decode_tok_s": dec_line["tok_s"],
                "sha256": sha, "sha12": sha[:12], "gen_ids": gen_ids,
            }
        row: dict[str, Any] = {
            "cmd": cmd, "rc": rc, "wall_s": round(time.monotonic() - t0, 2),
            "vram_gib": (max(combined_vram) if combined_vram else details["vram_gib"]),
            "oom": details["oom"], "banner_iq": details["banner_iq"], "banner_iq_strip": details["banner_iq_strip"],
            "banner_iq_m16": details["banner_iq_m16"], "banner_gemm_v2": details["banner_gemm_v2"],
            "iq_strip_dispatches": details["iq_strip_dispatches"],
            "iq_strip_dispatches_all": disp_all,
            "iq_strip_dispatches_total": (sum(disp_all) if disp_all else details["iq_strip_dispatches"]),
            "iq_m16_dispatches": details["iq_m16_dispatches"],
            "iq_m16_dispatches_all": details["iq_m16_dispatches_all"],
            "q8p_narrow_dispatches": details["q8p_narrow_dispatches"],
            "q8p_narrow_dispatches_all": details["q8p_narrow_dispatches_all"],
            "prefill": pf_line, "decode": dec_line, "jobs": jobs_out,
            "prof_tag": prof_tag, "prof_required": require_prof,
            "gen_ids": gen_ids, "prof_found": prof["found"], "prof": {k: v for k, v in prof.items() if k != "buckets"},
            "prof_buckets": prof_buckets,
            "prof_all_ms_per_step": {k: v["ms_per_step"] for k, v in prof["buckets"].items()},
            "new_faults": journal_faults + stderr_faults, "journal_faults": journal_faults,
            "stderr_faults": stderr_faults, "timed_out": timed_out, "forced_termination": forced,
            "error": unreap_detail, "unreaped_pid": unreaped_pid, "unreap_error": unreap_detail,
            "stderr_log_path": str(stderr_path), "stdout_log_path": str(stdout_path),
            "prompt_tokens": len(prompt_ids),
        }
        common_row = {
            "rc": rc, "new_faults": row["new_faults"], "stderr_faults": stderr_faults, "journal_faults": journal_faults,
            "vram_gib": row["vram_gib"], "oom": row["oom"], "timed_out": timed_out, "forced_termination": forced,
            "banner_iq": row["banner_iq"], "iq_strip_dispatches": row["iq_strip_dispatches"],
            "iq_strip_dispatches_all": disp_all, "jobs": jobs_out,
            "banner_iq_m16": row["banner_iq_m16"], "banner_gemm_v2": row["banner_gemm_v2"],
            "iq_m16_dispatches": row["iq_m16_dispatches"], "iq_m16_dispatches_all": row["iq_m16_dispatches_all"],
            "q8p_narrow_dispatches": row["q8p_narrow_dispatches"],
            "q8p_narrow_dispatches_all": row["q8p_narrow_dispatches_all"],
        }
        g_ok, g_errs = evaluate_arm_gate(
            common_row, expected_banner=expected_banner, expected_dispatches=expected_dispatches,
            expected_gen=gen_n, expected_dispatch_records=1,
            expected_iq_m16_fast=expected_iq_m16_fast, expected_gemm_v2=expected_gemm_v2,
            expected_iq_m16_dispatches=expected_iq_m16_dispatches,
            expected_narrow_dispatches=expected_narrow_dispatches)
        if unreap_detail is not None:
            g_errs.append(unreap_detail)
        if pf_line is None:
            g_errs.append("PREFILL line missing from stdout")
        else:
            if pf_line["n"] != len(prompt_ids):
                g_errs.append(f"PREFILL n={pf_line['n']} != prompt tokens {len(prompt_ids)}")
            if pf_line["ms"] <= 0 or not math.isfinite(pf_line["ms"]):
                g_errs.append(f"PREFILL elapsed ms must be positive finite: {pf_line}")
            if pf_line["tok_s"] <= 0 or not math.isfinite(pf_line["tok_s"]):
                g_errs.append(f"PREFILL tok/s invalid: {pf_line}")
        if dec_line is None:
            g_errs.append("DECODE line missing from stdout")
        else:
            ms_ok = (dec_line["ms"] >= 0) if gen_n == 1 else (dec_line["ms"] > 0)
            if not ms_ok or not math.isfinite(dec_line["ms"]):
                req = "non-negative" if gen_n == 1 else "positive"
                g_errs.append(f"DECODE elapsed ms must be {req} finite: {dec_line}")
            if dec_line["tok_s"] < 0 or not math.isfinite(dec_line["tok_s"]):
                g_errs.append(f"DECODE tok/s invalid (finite >=0 required): {dec_line}")
        if not gen_ids:
            g_errs.append("TOKENS line missing or empty in stdout (real generated IDs required)")
        else:
            if any(not isinstance(t, int) or isinstance(t, bool) or t < 0 for t in gen_ids):
                g_errs.append(f"TOKENS contains negative or non-integer token IDs: {gen_ids[:16]}")
            if len(gen_ids) != gen_n:
                g_errs.append(f"TOKENS count={len(gen_ids)} != gen_n={gen_n}")
            if dec_line is not None and dec_line["n"] != len(gen_ids):
                g_errs.append(f"DECODE n={dec_line['n']} != len(TOKENS)={len(gen_ids)}")
        if require_prof and not prof.get("found"):
            g_errs.append(f"B70_PROF:{prof_tag} report missing (prof['found'] is False)")
        if require_prof or prof.get("found"):
            steps = prof.get("steps")
            if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
                g_errs.append(f"prof steps={steps!r} must be positive int")
        if require_prof and prof.get("tokens") != len(prompt_ids):
            g_errs.append(f"prof tokens={prof.get('tokens')!r} != prompt tokens {len(prompt_ids)}")
        null_buckets = [k for k, v in prof_buckets.items() if v is None]
        if require_prof and null_buckets:
            g_errs.append(f"required prof buckets null/missing: {null_buckets}")
        for bname in PROF_BUCKETS_OF_INTEREST:
            bv = prof_buckets.get(bname)
            if bv is None:
                continue
            ms_s = bv.get("ms_per_step")
            ln_s = bv.get("launches_per_step")
            ln_tot = bv.get("launches")
            if not isinstance(ms_s, (int, float)) or isinstance(ms_s, bool) or ms_s <= 0 or not math.isfinite(ms_s):
                g_errs.append(f"prof bucket {bname} ms_per_step must be positive finite (got {ms_s!r})")
            if not isinstance(ln_s, (int, float)) or isinstance(ln_s, bool) or ln_s <= 0 or not math.isfinite(ln_s):
                g_errs.append(f"prof bucket {bname} launches_per_step must be positive finite (got {ln_s!r})")
            if not isinstance(ln_tot, int) or isinstance(ln_tot, bool) or ln_tot <= 0:
                g_errs.append(f"prof bucket {bname} launches must be positive int (got {ln_tot!r})")
        row["gate_ok"] = bool(g_ok and not g_errs)
        row["gate_errors"] = g_errs
        if journal_faults or stderr_faults:
            raise GpuFaultError(
                f"GPU fault in prof arm (journal={journal_faults}, stderr={stderr_faults}"
                + (f"; {unreap_detail}" if unreap_detail else "") + ")",
                journal_faults=journal_faults, stderr_faults=stderr_faults)
        if timed_out or forced or unreap_detail is not None:
            raise CampaignAbortError(
                f"Prof arm timed out or forced termination (log={stderr_path}"
                + (f"; {unreap_detail}" if unreap_detail else "") + ")",
                journal_faults=journal_faults, stderr_faults=stderr_faults)
        return row
    except BaseException as exc:
        if unreaped_pid is not None:
            exc.unreaped_pid = unreaped_pid  # type: ignore[attr-defined]
        raise
    finally:
        _tally_stderr_once()


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------


def tokenize_jobs_prompts(binary: Path, model: Path) -> dict[str, list[int]]:
    env = make_clean_env()
    return {k: probe.tokenize(str(binary), str(model), bms.PROMPTS[k], env, effort="low")
            for k in ("code", "math", "prose")}


def build_long_prompt_text(kind: str, n_notes: int = 12) -> str:
    """Clean deterministic context + task prompt; n_notes=12 lands around ~550-700 tokens."""
    if kind not in bms.PROMPTS:
        raise ValueError(f"Unknown prompt kind {kind!r}")
    notes = []
    for i in range(1, n_notes + 1):
        notes.append(
            f"Context note {i:02d}: When designing reliable numerical software and reasoning pipelines, "
            f"engineers document invariants, boundary conditions, and measurement methodology (record {i * 37}). "
            f"Careful control of rounding, cache layout, and verification rules keeps results reproducible; "
            f"observations from trial {i} should be stated plainly with their exact units and scope."
        )
    return (
        "Please review the following engineering reference notes before answering the final task.\n\n"
        + "\n\n".join(notes)
        + f"\n\nFinal task: {bms.PROMPTS[kind]}"
    )


def long_prompt_ids(binary: Path, model: Path, kind: str, min_tokens: int = 320) -> list[int]:
    n_notes = 12
    ids: list[int] = []
    for _ in range(6):
        ids = probe.tokenize(str(binary), str(model), build_long_prompt_text(kind, n_notes),
                             make_clean_env(), effort="low")
        if len(ids) >= min_tokens:
            return ids
        n_notes = int(n_notes * 1.6) + 4
    raise RuntimeError(f"Long {kind} prompt still has {len(ids)} < {min_tokens} tokens")


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

BANNER_CHAIN_0 = {"iq_strip_q8p": 1, "v2": 1, "p256": 1, "chain_all": 0, "q2k": 1, "min_m": 256, "active": 1}
BANNER_CHAIN_1 = {"iq_strip_q8p": 1, "v2": 1, "p256": 1, "chain_all": 1, "q2k": 1, "min_m": 256, "active": 1}
BANNER_Q8P_0 = {"iq_strip_q8p": 0, "v2": 1, "p256": 1, "chain_all": 1, "q2k": 1, "min_m": 256, "active": 0}
BANNER_LLMODE = {"iq_strip_q8p": 1, "v2": 1, "chain_all": 1, "active": 0, "min_m": 256}
GSQ_DEFAULT_NARROW = narrow_banner(13, 0, 0)
GSQ_DEFAULT_Q4K = q4k_banner(0, "off")


def _abba_or_none(vals: Sequence[Any]) -> dict[str, Any]:
    none_s = {"mean0": None, "mean1": None, "mean_a": None, "mean_b": None,
              "ratio": None, "speedup": None, "delta_pct": None, "gain_pct": None}
    if len(vals) != 4:
        return none_s
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 for v in vals):
        return none_s
    return abba_summary([float(v) for v in vals])


def _mean_job_metric(jobs: dict[str, Any], keys: Sequence[str], field: str) -> float | None:
    vals = [(jobs.get(k) or {}).get(field) for k in keys]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 for v in vals):
        return None
    return round(float(statistics.mean(float(v) for v in vals)), 4)


def _mean_vram(rows_a: Sequence[dict[str, Any]], rows_b: Sequence[dict[str, Any]]) -> dict[str, Any]:
    va = [float(r["vram_gib"]) for r in rows_a if isinstance(r.get("vram_gib"), (int, float))]
    vb = [float(r["vram_gib"]) for r in rows_b if isinstance(r.get("vram_gib"), (int, float))]
    return vram_delta(statistics.mean(va) if va else None, statistics.mean(vb) if vb else None, tol_gib=1e-3)


def _gemm4_ms(buckets: dict[str, Any]) -> dict[str, float | None]:
    return {k: (buckets[k] or {}).get("ms_per_step") if buckets.get(k) is not None else None
            for k in PROF_BUCKETS_OF_INTEREST}


def _prof_gemm4_delta(b0: dict[str, Any], b1: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in PROF_BUCKETS_OF_INTEREST:
        m0, m1 = b0.get(k), b1.get(k)
        out[k] = {
            "ms_per_step_gemm_v2_0": m0, "ms_per_step_gemm_v2_1": m1,
            "delta_ms": (round(m1 - m0, 6) if isinstance(m0, (int, float)) and isinstance(m1, (int, float)) else None),
            "ratio_1_vs_0": (round(m1 / m0, 6) if isinstance(m0, (int, float)) and m0 > 0
                             and isinstance(m1, (int, float)) else None),
        }
    return out


def run_iq_m16_decode_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    drafter = Path(args.drafter)
    tok = tokenize_jobs_prompts(binary, model)
    bal_keys = ("code", "math", "prose")
    bal_jobs = [(k, tok[k], 128) for k in bal_keys]
    # Short prompt (< IQ strip min_m=256) so plain prefill cannot fire IQ strip/m16; --draft + --spec 15
    # drives DF2 verify steps where IQ_M16_FAST=1 exercises the M=2..16 int8 path.
    prof_prompt = list(tok["code"])
    prof_gen = 32
    ctx_errs = context_budget_errors(args.ctx, bal_jobs + [("DF2_prof", prof_prompt, prof_gen)])
    if ctx_errs:
        raise ValueError(f"iq_m16_decode context budget exceeded before launch: {'; '.join(ctx_errs)}")

    rows: list[dict[str, Any]] = []
    for label, seq_arm in zip(ABBA_LABELS, ABBA_SEQ):
        r = run_serve_arm(
            binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={"B70_MUSE_IQ_M16_FAST": seq_arm, "B70_MUSE_IQ_M16_STATS": "1",
                       "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_STRIP_Q8P": "1",
                       "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                       "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_Q8P_NARROW_WK": "13",
                       "B70_MUSE_Q8P_NARROW_STATS": "1"},
            extra_args=["--temp", "0", "--spec", "15"], jobs=bal_jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"iq_m16_decode_abba_{label}_m16_{seq_arm}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1, expected_dispatches="zero",
            expected_dispatch_records=len(bal_jobs),
            expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
            expected_narrow_dispatches="positive",
            expected_iq_m16_fast=int(seq_arm), expected_gemm_v2=1,
            expected_iq_m16_dispatches=("positive" if seq_arm == "1" else "zero"))
        r["abba_label"] = label
        r["iq_m16_fast"] = int(seq_arm)
        rows.append(r)
        print(f"[iq_m16_decode] DF2 Bal {label} IQ_M16_FAST={seq_arm} gate_ok={r['gate_ok']} "
              f"m16_disp={r.get('iq_m16_dispatches')} "
              f"dec_tok_s={ {k: (r['jobs'].get(k) or {}).get('decode_tok_s') for k in bal_keys} }", flush=True)

    m16_vals = [_mean_job_metric(r["jobs"], bal_keys, "decode_tok_s") for r in rows]
    summary = _abba_or_none(m16_vals)
    mean_a, mean_b = summary["mean_a"], summary["mean_b"]
    speed_ok = bool(mean_a is not None and mean_b is not None and mean_b >= mean_a)

    a_m16 = [rows[i].get("iq_m16_dispatches") for i in (0, 3)]
    b_m16 = [rows[i].get("iq_m16_dispatches") for i in (1, 2)]
    a_m16_all = [rows[i].get("iq_m16_dispatches_all") for i in (0, 3)]
    b_m16_all = [rows[i].get("iq_m16_dispatches_all") for i in (1, 2)]
    m16_disp_ok = bool(
        all(isinstance(d, int) and not isinstance(d, bool) and d == 0 for d in a_m16)
        and all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in b_m16)
        and all(isinstance(lst, list) and lst and all(x == 0 for x in lst) for lst in a_m16_all)
        and all(isinstance(lst, list) and lst and all(isinstance(x, int) and x > 0 for x in lst) for lst in b_m16_all)
    )

    vr = _mean_vram([rows[0], rows[3]], [rows[1], rows[2]])
    vram_ok = bool(vr["ok"] and vr["delta_gib"] == 0.0 and vr["vram_resolution_gib"] == VRAM_LOG_RESOLUTION_GIB)
    rep_a_ok, rep_a_errs = check_token_parity(rows[0]["jobs"], rows[3]["jobs"])
    rep_b_ok, rep_b_errs = check_token_parity(rows[1]["jobs"], rows[2]["jobs"])
    repeatability_ok = bool(rep_a_ok and rep_b_ok)
    args._iq_m16_decode_a_ref = (rows[0]["jobs"], rows[3]["jobs"], bool(rows[0]["gate_ok"] and rows[3]["gate_ok"]))

    # Cross-arm quality vs control (A: IQ_M16_FAST=0, B: IQ_M16_FAST=1). Benign FP/int8 rounding
    # divergence warns; degenerate or empty outputs hard-fail.
    texts: dict[tuple[int, str], str] = {}
    for ri, r in enumerate(rows):
        for k in bal_keys:
            j = r["jobs"].get(k) or {}
            ids = j.get("gen_ids") or []
            texts[(ri, k)] = (bms.decode_tokens(str(binary), str(model), ids, make_clean_env(),
                                               eos=bool(j.get("eos", False))) if ids else "")
    pair_specs = ((0, 1, "A0_vs_B0"), (0, 2, "A0_vs_B1"), (3, 1, "A1_vs_B0"), (3, 2, "A1_vs_B1"))
    q_per_prompt: dict[str, Any] = {}
    q_warnings: list[str] = []
    quality_vs_control_ok = True
    for k in bal_keys:
        pairs: dict[str, Any] = {}
        for ia, ib, pname in pair_specs:
            ja = rows[ia]["jobs"].get(k) or {}
            jb = rows[ib]["jobs"].get(k) or {}
            c = compare_quality_outputs(ja, texts[(ia, k)], jb, texts[(ib, k)],
                                        label_a=f"control_IQ_M16_FAST=0_{ABBA_LABELS[ia]}",
                                        label_b=f"cand_IQ_M16_FAST=1_{ABBA_LABELS[ib]}")
            c["non_degenerate_control"] = c["quality_chain_all_0"]["ok"]
            c["non_degenerate_candidate"] = c["quality_chain_all_1"]["ok"]
            pairs[pname] = c
            if c["warning"]:
                q_warnings.append(f"{k} {pname}: {c['warning']}")
        primary = pairs["A0_vs_B0"]
        q_per_prompt[k] = {
            "pass": all(p["pass"] for p in pairs.values()),
            "prefix_agreement": primary["prefix_agreement"],
            "jaccard": primary["jaccard"],
            "diverged": any(p["diverged"] for p in pairs.values()),
            "non_degenerate_control": all(p["non_degenerate_control"] for p in pairs.values()),
            "non_degenerate_candidate": all(p["non_degenerate_candidate"] for p in pairs.values()),
            "pairs": pairs,
        }
        quality_vs_control_ok = quality_vs_control_ok and q_per_prompt[k]["pass"]
    quality_vs_control = {
        "pass": bool(quality_vs_control_ok),
        "m16_dispatch_gate_ok": m16_disp_ok,
        "warnings": q_warnings,
        "per_prompt": q_per_prompt,
    }
    for wmsg in q_warnings:
        print(f"[iq_m16_decode] WARNING {wmsg}", flush=True)

    prof_runs: dict[str, Any] = {}
    for tag, m16 in (("m16_0", "0"), ("m16_1", "1")):
        pr = run_oneshot_prof_arm(
            binary=binary, model=model, draft=drafter, mode="balanced", ctx=args.ctx,
            env_extra={"B70_MUSE_IQ_M16_FAST": m16, "B70_MUSE_IQ_M16_STATS": "1",
                       "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_STRIP_Q8P": "1",
                       "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                       "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_Q8P_NARROW_WK": "13"},
            prompt_ids=prof_prompt, gen_n=prof_gen, campaign_cursor=args.cursor,
            stderr_path=log_dir / f"iq_m16_decode_prof_{tag}.stderr.log",
            timeout_s=args.timeout, expected_banner=BANNER_CHAIN_1, expected_dispatches="zero",
            expected_iq_m16_fast=int(m16), expected_gemm_v2=1,
            expected_iq_m16_dispatches=("positive" if m16 == "1" else "zero"),
            extra_args=["--spec", "15"], prof_tag="muse_decode", require_prof=False)
        pr["prefill_tok_s"] = pr["prefill"]["tok_s"] if pr.get("prefill") else None
        pr["decode_tok_s"] = pr["decode"]["tok_s"] if pr.get("decode") else None
        prof_runs[tag] = pr
        print(f"[iq_m16_decode] DF2 PROF {tag} gate_ok={pr['gate_ok']} dec_tok_s={pr.get('decode_tok_s')} "
              f"m16_disp={pr.get('iq_m16_dispatches')} muse_decode_found={pr.get('prof_found')}", flush=True)

    prof_summary = {
        tag: {"gate_ok": pr["gate_ok"], "prefill_tok_s": pr.get("prefill_tok_s"),
              "decode_tok_s": pr.get("decode_tok_s"), "iq_m16_dispatches": pr.get("iq_m16_dispatches"),
              "prof_tag": pr.get("prof_tag"), "prof_found": pr.get("prof_found"),
              "wall_ms_per_step": (pr.get("prof") or {}).get("wall_ms_per_step"),
              "gemm4_ms_per_step": _gemm4_ms(pr.get("prof_buckets") or {}),
              "prof_buckets": pr.get("prof_buckets") or {}}
        for tag, pr in prof_runs.items()
    }
    prof_decode_tps_delta = {
        "decode_tok_s_m16_0": prof_summary["m16_0"]["decode_tok_s"],
        "decode_tok_s_m16_1": prof_summary["m16_1"]["decode_tok_s"],
        "ratio_1_vs_0": (round(prof_summary["m16_1"]["decode_tok_s"] / prof_summary["m16_0"]["decode_tok_s"], 6)
                         if prof_summary["m16_0"]["decode_tok_s"] and prof_summary["m16_1"]["decode_tok_s"] else None),
    }
    prof_m16_disp_ok = all(
        isinstance(pr.get("iq_m16_dispatches"), int) and not isinstance(pr.get("iq_m16_dispatches"), bool)
        and (pr["iq_m16_dispatches"] == 0 if tag == "m16_0" else pr["iq_m16_dispatches"] > 0)
        for tag, pr in prof_runs.items()
    )
    prof_ok = bool(all(bool(pr.get("gate_ok")) for pr in prof_runs.values()) and prof_m16_disp_ok)

    ok = bool(all(r["gate_ok"] for r in rows) and m16_disp_ok and repeatability_ok and vram_ok
              and quality_vs_control["pass"] and speed_ok and prof_ok)
    return {
        "pass": ok,
        "arithmetic": "balanced_df2_spec15_abba(iq_m16_fast_0 vs iq_m16_fast_1)",
        "abba_order": list(ABBA_SEQ), "abba_labels": list(ABBA_LABELS),
        "summary": summary, "speedup": summary.get("speedup"), "gain_pct": summary.get("gain_pct"),
        "mean_decode_tok_s_a0_b0_b1_a1": m16_vals,
        "speed_gate_mean_b_ge_a": speed_ok,
        "iq_m16_dispatch_gate_ok": m16_disp_ok,
        "a_arms_iq_m16_dispatches": a_m16, "b_arms_iq_m16_dispatches": b_m16,
        "quality_vs_control": quality_vs_control,
        "prof_m16_dispatch_gate_ok": prof_m16_disp_ok,
        "repeatability_ok": repeatability_ok,
        "repeat_a0_a1_ok": rep_a_ok, "repeat_a0_a1_errors": rep_a_errs,
        "repeat_b0_b1_ok": rep_b_ok, "repeat_b0_b1_errors": rep_b_errs,
        "vram_check": vr, "vram_resolution_gib": VRAM_LOG_RESOLUTION_GIB,
        "prof_decode_tps_delta": prof_decode_tps_delta,
        "prof_summary": prof_summary,
        "prof_runs": {tag: strip_jobs(pr) for tag, pr in prof_runs.items()},
        "runs": [strip_jobs(r) for r in rows],
    }


def run_iq_prefill_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    tok = tokenize_jobs_prompts(binary, model)
    p2048 = bms.unique_long(tok["prose"], 2048, 2048)
    p2461 = bms.unique_long(tok["prose"], 2461, 2461)
    jobs = [("P2048", p2048, 16)]
    ctx_errs = context_budget_errors(args.ctx, jobs + [("P2461_prof", p2461, 1)])
    if ctx_errs:
        raise ValueError(f"iq_prefill context budget exceeded before launch: {'; '.join(ctx_errs)}")

    common_env = {
        "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
        "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_M16_FAST": "1",
        "B70_MUSE_Q8P_NARROW_WK": "13",
    }

    rows: list[dict[str, Any]] = []
    for label, seq_arm in zip(ABBA_LABELS, ABBA_SEQ):
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, "B70_MUSE_IQ_STRIP_GEMM_V2": seq_arm}, extra_args=["--temp", "0"],
            jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"iq_prefill_abba_{label}_gemm_v2_{seq_arm}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1,
            expected_dispatches="positive", expected_dispatch_records=len(jobs),
            expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
            expected_gemm_v2=int(seq_arm), expected_iq_m16_fast=1)
        r["abba_label"] = label
        r["gemm_v2"] = int(seq_arm)
        rows.append(r)
        print(f"[iq_prefill] {label} GEMM_V2={seq_arm} gate_ok={r['gate_ok']} "
              f"pf_tok_s={r['jobs'].get('P2048', {}).get('prefill_tok_s')} vram={r.get('vram_gib')}", flush=True)

    pf_vals = [(r["jobs"].get("P2048") or {}).get("prefill_tok_s") for r in rows]
    summary = _abba_or_none(pf_vals)
    mean_b = summary["mean_b"]

    vr = _mean_vram([rows[0], rows[3]], [rows[1], rows[2]])
    vram_ok = bool(vr["ok"] and vr["delta_gib"] == 0.0 and vr["vram_resolution_gib"] == VRAM_LOG_RESOLUTION_GIB)
    all_disp = [r.get("iq_strip_dispatches") for r in rows]
    disp_pos_all = all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in all_disp)
    rb_ok, rb_info = check_rb_equal(rows[0]["jobs"], rows[3]["jobs"], ("P2048",), tol_tokens=0)
    b_rep_ok, b_rep_info = check_rb_equal(rows[1]["jobs"], rows[2]["jobs"], ("P2048",), tol_tokens=0)
    cross_errs: list[str] = []
    for a_idx, a_lbl in ((0, "A0"), (3, "A1")):
        for b_idx, b_lbl in ((1, "B0"), (2, "B1")):
            _cok, c_errs = check_token_parity(rows[a_idx]["jobs"], rows[b_idx]["jobs"])
            cross_errs.extend(f"{a_lbl} vs {b_lbl}: {e}" for e in c_errs)
    cross_bit_exact_ok = not cross_errs
    args._iq_prefill_gemm_v2_0_ref = (rows[0]["jobs"], rows[3]["jobs"], bool(rows[0]["gate_ok"] and rows[3]["gate_ok"]))

    prof_runs: dict[str, Any] = {}
    prof_summary: dict[str, Any] = {}
    for tag, gv in (("gemm_v2_0", "0"), ("gemm_v2_1", "1")):
        pr = run_oneshot_prof_arm(
            binary=binary, model=model, ctx=args.ctx,
            env_extra={**common_env, "B70_MUSE_IQ_STRIP_GEMM_V2": gv},
            prompt_ids=p2461, gen_n=1, campaign_cursor=args.cursor,
            stderr_path=log_dir / f"iq_prefill_prof_2461_{tag}.stderr.log",
            timeout_s=args.timeout, expected_banner=BANNER_CHAIN_1, expected_dispatches="positive",
            expected_gemm_v2=int(gv), expected_iq_m16_fast=1)
        pr["prefill_tok_s"] = pr["prefill"]["tok_s"] if pr.get("prefill") else None
        prof_runs[tag] = pr
        prof_summary[tag] = {
            "gate_ok": pr["gate_ok"], "prefill_tok_s": pr["prefill_tok_s"],
            "prof_buckets": pr["prof_buckets"],
            "gemm4_ms_per_step": _gemm4_ms(pr.get("prof_buckets") or {}),
        }
        print(f"[iq_prefill] PROF {tag} gate_ok={pr['gate_ok']} pf_tok_s={pr.get('prefill_tok_s')} "
              f"buckets_present={[k for k, v in pr['prof_buckets'].items() if v is not None]}", flush=True)
    prof_delta = _prof_gemm4_delta(prof_summary["gemm_v2_0"]["gemm4_ms_per_step"],
                                   prof_summary["gemm_v2_1"]["gemm4_ms_per_step"])

    base_tps = WAVE2AS_BASELINE_TOK_S
    vs_w2as = (round(mean_b / base_tps, 6) if mean_b is not None else None)
    ok = (all(r["gate_ok"] for r in rows) and disp_pos_all and vram_ok
          and rb_ok and b_rep_ok and cross_bit_exact_ok and all(pr["gate_ok"] for pr in prof_runs.values()))
    return {
        "pass": bool(ok),
        "arithmetic": "balanced_abba(gemm_v2_0 vs gemm_v2_1; also reported vs Wave-2AS 2000.812 tok/s baseline)",
        "wave2as_baseline_tok_s": base_tps,
        "gemm_v2_1_vs_wave2as_baseline_ratio": vs_w2as,
        "gemm_v2_1_vs_gemm_v2_0_ratio": summary.get("ratio"),
        "abba_order": list(ABBA_SEQ), "abba_labels": list(ABBA_LABELS),
        "summary": summary, "speedup": summary.get("speedup"), "gain_pct": summary.get("gain_pct"),
        "vram_check": vr, "vram_resolution_gib": VRAM_LOG_RESOLUTION_GIB,
        "dispatches_positive_ok": disp_pos_all,
        "rb_equal": rb_ok, "rb_equal_info": rb_info, "b_rep_ok": b_rep_ok, "b_rep_info": b_rep_info,
        "cross_arm_bit_exact_ok": cross_bit_exact_ok, "cross_arm_bit_exact_errors": cross_errs,
        "prof_2461_gemm4_delta": prof_delta,
        "prof_2461_summary": prof_summary,
        "prof_2461": prof_runs,
        "runs": [strip_jobs(r) for r in rows],
    }


def run_quality_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    prompt_ids = {k: long_prompt_ids(binary, model, k, min_tokens=256) for k in QUALITY_PROMPT_KEYS}
    for k, ids in prompt_ids.items():
        if len(ids) < 256:
            raise RuntimeError(f"quality {k} prompt has {len(ids)} < 256 tokens")
    niah_ids = niah_prompt_ids(binary, model, min_tokens=NIAH_MIN_TOKENS)
    if len(niah_ids) < NIAH_MIN_TOKENS:
        raise RuntimeError(f"NIAH prompt has {len(niah_ids)} < {NIAH_MIN_TOKENS} tokens")

    jobs_a = [(k, prompt_ids[k], 128) for k in QUALITY_PROMPT_KEYS]
    niah_jobs = [("niah", niah_ids, 64)]
    ctx_errs = context_budget_errors(args.ctx, jobs_a + niah_jobs)
    if ctx_errs:
        raise ValueError(f"quality context budget exceeded before launch: {'; '.join(ctx_errs)}")

    early_eos = set(QUALITY_PROMPT_KEYS)
    arm_cfgs = [
        ("legacy_off", {"B70_MUSE_IQ_M16_FAST": "0", "B70_MUSE_IQ_STRIP_GEMM_V2": "0"}, 0, 0),
        ("w2at_default", {"B70_MUSE_IQ_M16_FAST": "1", "B70_MUSE_IQ_STRIP_GEMM_V2": "1"}, 1, 1),
    ]
    common_env = {
        "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
        "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
        "B70_MUSE_Q8P_NARROW_WK": "13",
    }

    arms: dict[str, dict[str, Any]] = {}
    for tag, env, m16_v, gv_v in arm_cfgs:
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, **env}, extra_args=["--temp", "0"], jobs=jobs_a, campaign_cursor=args.cursor,
            log_path=log_dir / f"quality_{tag}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1, expected_dispatches="positive", allow_early_eos_jobs=early_eos,
            expected_dispatch_records=len(jobs_a), expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
            expected_iq_m16_fast=m16_v, expected_gemm_v2=gv_v)
        for _name, j in r["jobs"].items():
            txt = bms.decode_tokens(str(binary), str(model), j["gen_ids"], make_clean_env(), eos=j["eos"])
            j["text"] = txt
            j["text_sha256"] = sha_text(txt)
        arms[tag] = r
        print(f"[quality] {tag} gate_ok={r['gate_ok']} shas={ {k: v['sha12'] for k, v in r['jobs'].items()} }", flush=True)

    per_prompt: dict[str, Any] = {}
    warnings: list[str] = []
    quality_a_ok = arms["legacy_off"]["gate_ok"] and arms["w2at_default"]["gate_ok"]
    for k in QUALITY_PROMPT_KEYS:
        ja = arms["legacy_off"]["jobs"].get(k)
        jb = arms["w2at_default"]["jobs"].get(k)
        if ja is None or jb is None:
            per_prompt[k] = {"pass": False, "error": "missing job output"}
            quality_a_ok = False
            continue
        cmp_res = compare_quality_outputs(ja, ja.get("text", ""), jb, jb.get("text", ""),
                                          label_a="legacy_off", label_b="w2at_default")
        per_prompt[k] = cmp_res
        if cmp_res["warning"]:
            warnings.append(f"{k}: {cmp_res['warning']}")
            print(f"[quality] WARNING {k}: {cmp_res['warning']}", flush=True)
        quality_a_ok = quality_a_ok and cmp_res["pass"]
        print(f"[quality] {k} pass={cmp_res['pass']} diverged={cmp_res['diverged']} "
              f"prefix_agr={cmp_res['prefix_agr']} jaccard={cmp_res['jaccard']}", flush=True)

    niah_arms: dict[str, dict[str, Any]] = {}
    niah_evals: dict[str, dict[str, Any]] = {}
    for tag, env, m16_v, gv_v in arm_cfgs:
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, **env}, extra_args=["--temp", "0"], jobs=niah_jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"niah_{tag}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1, expected_dispatches="positive", allow_early_eos_jobs={"niah"},
            expected_dispatch_records=len(niah_jobs), expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
            expected_iq_m16_fast=m16_v, expected_gemm_v2=gv_v)
        j = r["jobs"].get("niah") or {}
        txt = (bms.decode_tokens(str(binary), str(model), j["gen_ids"], make_clean_env(), eos=j.get("eos", False))
               if j.get("gen_ids") else "")
        niah_arms[tag] = r
        ev = evaluate_niah_output(txt, NIAH_NEEDLE)
        ev["gen_sha256"] = j.get("sha256")
        ev["gate_ok"] = r["gate_ok"]
        niah_evals[tag] = ev
        print(f"[quality] NIAH {tag} gate_ok={r['gate_ok']} niah_pass={ev['niah_pass']} needle={NIAH_NEEDLE!r}", flush=True)

    niah_pass = bool(niah_arms["legacy_off"]["gate_ok"] and niah_arms["w2at_default"]["gate_ok"]
                     and niah_evals["legacy_off"]["niah_pass"] and niah_evals["w2at_default"]["niah_pass"])

    return {
        "pass": bool(quality_a_ok and niah_pass),
        "arithmetic": "balanced_greedy_temp0 (legacy IQ_M16_FAST=0+GEMM_V2=0 vs Wave-2AT defaults 1+1; divergence warned, degeneracy/NIAH hard-gated)",
        "min_prompt_tokens": min(len(v) for v in prompt_ids.values()),
        "prompt_tokens": {k: len(v) for k, v in prompt_ids.items()},
        "warnings": warnings, "per_prompt": per_prompt,
        "niah": {
            "pass": niah_pass, "niah_pass_legacy_off": niah_evals["legacy_off"]["niah_pass"],
            "niah_pass_w2at_default": niah_evals["w2at_default"]["niah_pass"],
            "needle": NIAH_NEEDLE, "prompt_tokens": len(niah_ids), "prompt_sha256": sha_ids(niah_ids),
            "legacy_off": niah_evals["legacy_off"], "w2at_default": niah_evals["w2at_default"],
            "runs": {tag: strip_jobs(r, keep_gen_ids=True) for tag, r in niah_arms.items()},
        },
        "runs": {tag: strip_jobs(r, keep_gen_ids=True) for tag, r in arms.items()},
    }


def run_ll_parity_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    ids_long = long_prompt_ids(binary, model, "prose", min_tokens=256)
    if len(ids_long) < 256:
        raise RuntimeError(f"ll_parity prompt has {len(ids_long)} < 256 tokens")
    jobs = [("long_prose", ids_long, 32)]
    ctx_errs = context_budget_errors(args.ctx, jobs)
    if ctx_errs:
        raise ValueError(f"ll_parity context budget exceeded before launch: {'; '.join(ctx_errs)}")
    arms: dict[str, dict[str, Any]] = {}
    for tag, m16, gv in (("legacy_off", "0", "0"), ("w2at_default", "1", "1")):
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="lossless", cards="0",
            env_extra={"B70_MUSE_IQ_M16_FAST": m16, "B70_MUSE_IQ_STRIP_GEMM_V2": gv,
                       "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
                       "B70_MUSE_Q8P_NARROW_STATS": "1",
                       "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1"},
            extra_args=["--temp", "0"], jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"ll_parity_{tag}.log", timeout_s=args.timeout,
            expected_banner=BANNER_LLMODE, expected_dispatches="zero", expected_dispatch_records=len(jobs),
            expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=q4k_banner(0, "off"),
            expected_narrow_dispatches="zero",
            expected_iq_m16_fast=int(m16), expected_gemm_v2=int(gv), expected_iq_m16_dispatches="zero")
        arms[tag] = r
    p_ok, p_errs = check_token_parity(arms["legacy_off"]["jobs"], arms["w2at_default"]["jobs"])
    gates_ok = arms["legacy_off"]["gate_ok"] and arms["w2at_default"]["gate_ok"]
    active_vals = [(a.get("banner_iq") or {}).get("active") for a in arms.values()]
    disp_vals = [a.get("iq_strip_dispatches") for a in arms.values()]
    m16_disp_vals = [a.get("iq_m16_dispatches") for a in arms.values()]
    ndisp_vals = [a.get("q8p_narrow_dispatches") for a in arms.values()]
    m16_all_zero = all(
        isinstance(a.get("iq_m16_dispatches"), int) and a.get("iq_m16_dispatches") == 0
        and isinstance(a.get("iq_m16_dispatches_all"), list) and a.get("iq_m16_dispatches_all")
        and all(x == 0 for x in a["iq_m16_dispatches_all"])
        for a in arms.values()
    )
    ok = bool(gates_ok and p_ok and m16_all_zero and all(a == 0 for a in active_vals)
              and all(d == 0 for d in disp_vals) and all(d == 0 for d in m16_disp_vals)
              and all(nd == 0 for nd in ndisp_vals))
    res = {
        "pass": ok, "arithmetic": "exact_lossless", "gates_ok": gates_ok,
        "sha256_exact_match": p_ok, "parity_errors": p_errs,
        "active_values": active_vals, "dispatches_values": disp_vals,
        "iq_m16_dispatches_values": m16_disp_vals,
        "q8p_narrow_dispatches_values": ndisp_vals,
        "sha_legacy_off": {k: v["sha256"] for k, v in arms["legacy_off"]["jobs"].items()},
        "sha_w2at_default": {k: v["sha256"] for k, v in arms["w2at_default"]["jobs"].items()},
        "prompt_tokens": len(ids_long),
        "runs": {tag: strip_jobs(a) for tag, a in arms.items()},
    }
    print(f"[ll_parity] pass={ok} sha_exact={p_ok} active={active_vals} strip_disp={disp_vals} "
          f"m16_disp={m16_disp_vals} narrow_disp={ndisp_vals}", flush=True)
    return res


def run_golden_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    models = {"UD-Q5_K_XL": Path(args.q5_model), "UD-Q4_K_XL": Path(args.q4_model)}
    drafter = Path(args.drafter)
    exp_golden = EXPECTED_GOLDEN
    res: dict[str, Any] = {"pass": True, "arithmetic": "exact_lossless", "models": {}}
    for qkey in ("UD-Q5_K_XL", "UD-Q4_K_XL"):
        tok = tokenize_jobs_prompts(binary, models[qkey])
        jobs = [("code", tok["code"], 256), ("math", tok["math"], 256), ("prose", tok["prose"], 256),
                ("P2048_prose", bms.unique_long(tok["prose"], 2048, 2048), 4),
                ("P4096_prose", bms.unique_long(tok["prose"], 4096, 4096), 4)]
        df2_jobs = [("math", tok["math"], 128)]
        ctx_errs = context_budget_errors(args.ctx, jobs + df2_jobs)
        if ctx_errs:
            raise ValueError(f"golden context budget exceeded before launch ({qkey}): {'; '.join(ctx_errs)}")
        common = dict(binary=binary, model=models[qkey], ctx=args.ctx, kv="f16", mode="lossless",
                      cards="0", campaign_cursor=args.cursor, timeout_s=args.timeout)
        exp_banner_ll = {"active": 0, "v2": 1, "chain_all": 1, "min_m": 256}
        exp_n_ud = narrow_banner(13, 0, 0)
        exp_q_ud = q4k_banner(0, "off")
        plain_env = {"B70_MUSE_DF2_GUMBEL": "0", "B70_MUSE_IQ_STRIP_STATS": "1",
                     "B70_MUSE_Q8P_NARROW_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
                     "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_M16_FAST": "1",
                     "B70_MUSE_IQ_STRIP_GEMM_V2": "1"}
        df2_env = {"B70_MUSE_DF2_GUMBEL": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
                   "B70_MUSE_Q8P_NARROW_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
                   "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_M16_FAST": "1",
                   "B70_MUSE_IQ_STRIP_GEMM_V2": "1"}
        plain = run_serve_arm(
            draft=None, env_extra=plain_env,
            extra_args=["--temp", "0"], jobs=jobs,
            log_path=log_dir / f"golden_plain_{qkey}.log",
            allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS),
            expected_banner=exp_banner_ll, expected_dispatches="zero",
            expected_dispatch_records=len(jobs), expected_narrow=exp_n_ud, expected_q4k=exp_q_ud,
            expected_narrow_dispatches="zero",
            expected_iq_m16_fast=1, expected_gemm_v2=1, expected_iq_m16_dispatches="zero", **common)
        df2 = run_serve_arm(
            draft=drafter, env_extra=df2_env,
            extra_args=["--temp", "0", "--spec", "15"], jobs=df2_jobs,
            log_path=log_dir / f"golden_df2_{qkey}.log",
            expected_banner=exp_banner_ll, expected_dispatches="zero",
            expected_gumbel_flag="1", expected_dispatch_records=len(df2_jobs),
            expected_narrow=exp_n_ud, expected_q4k=exp_q_ud,
            expected_narrow_dispatches="zero",
            expected_iq_m16_fast=1, expected_gemm_v2=1, expected_iq_m16_dispatches="zero", **common)
        shas_ok, shas_info = compare_golden_shas(plain["jobs"], exp_golden[qkey], GOLDEN_KEYS)
        df2_sha_ok, df2_info = compare_golden_shas(df2["jobs"], {"math": exp_golden[qkey]["df2_ll_math_g128"]}, ["math"])
        df2_parity = ("math" in df2["jobs"] and "math" in plain["jobs"]
                      and df2["jobs"]["math"]["gen_ids"] == plain["jobs"]["math"]["gen_ids"][:128])
        m16_zero = bool(plain.get("iq_m16_dispatches") == 0 and df2.get("iq_m16_dispatches") == 0)
        ok = bool(plain["gate_ok"] and df2["gate_ok"] and shas_ok and df2_sha_ok and df2_parity and m16_zero)
        res["models"][qkey] = {
            "pass": ok, "shas_ok": shas_ok, "shas_info": shas_info, "df2_sha_ok": df2_sha_ok, "df2_info": df2_info,
            "df2_parity": df2_parity, "iq_m16_dispatches_zero": m16_zero,
            "plain_iq_m16_dispatches": plain.get("iq_m16_dispatches"),
            "df2_iq_m16_dispatches": df2.get("iq_m16_dispatches"),
            "plain_gate_errors": plain["gate_errors"], "df2_gate_errors": df2["gate_errors"],
            "plain": strip_jobs(plain), "df2": strip_jobs(df2),
        }
        res["pass"] = res["pass"] and ok
        print(f"[golden] {qkey} pass={ok} shas_ok={shas_ok} df2_sha_ok={df2_sha_ok} "
              f"df2_parity={df2_parity} m16_zero={m16_zero}", flush=True)
    return res


def run_rollback_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    drafter = Path(args.drafter)
    tok = tokenize_jobs_prompts(binary, model)
    p_jobs = [("P2048", bms.unique_long(tok["prose"], 2048, 2048), 16)]
    m16_jobs = [(k, tok[k], 128) for k in QUALITY_PROMPT_KEYS]
    df2_jobs = [("math", tok["math"], 64)]
    ctx_errs = context_budget_errors(args.ctx, p_jobs + m16_jobs + df2_jobs)
    if ctx_errs:
        raise ValueError(f"rollback context budget exceeded before launch: {'; '.join(ctx_errs)}")
    p_sha = sha_ids(p_jobs[0][1])
    m16_prompt_shas = {name: sha_ids(ids) for name, ids, _gn in m16_jobs}
    res: dict[str, Any] = {
        "pass": True,
        "arithmetic": "rollback_iq_m16_fast_0_gemm_v2_0_narrow_wk_0_chain_all_0_iq_strip_q8p_0",
        "checks": {},
    }

    def _record(key: str, ok: bool, detail: dict[str, Any]) -> None:
        res["checks"][key] = {"pass": bool(ok), **detail}
        res["pass"] = bool(res["pass"] and ok)

    # 1. B70_MUSE_IQ_M16_FAST=0 rollback (DF2 Balanced, same jobs/flags as iq_m16_decode A arms).
    m16_0_env = {"B70_MUSE_IQ_M16_FAST": "0", "B70_MUSE_IQ_M16_STATS": "1",
                 "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_STRIP_Q8P": "1",
                 "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                 "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_Q8P_NARROW_WK": "13"}
    m16_kw = dict(
        binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=m16_0_env, extra_args=["--temp", "0", "--spec", "15"], jobs=m16_jobs,
        campaign_cursor=args.cursor, timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="zero", expected_dispatch_records=len(m16_jobs),
        expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
        expected_iq_m16_fast=0, expected_gemm_v2=1, expected_iq_m16_dispatches="zero",
    )
    m16_0 = run_serve_arm(log_path=log_dir / "rollback_iq_m16_fast_0.log", **m16_kw)
    cached_m16 = getattr(args, "_iq_m16_decode_a_ref", None)
    if (cached_m16 is not None and cached_m16[2]
            and all((cached_m16[idx].get(k) or {}).get("prompt_sha256") == want_sha
                    for k, want_sha in m16_prompt_shas.items() for idx in (0, 1))):
        m16_ref0, m16_ref1, m16_ref_gate = cached_m16[0], cached_m16[1], True
        p_m0, e_m0 = check_token_parity(m16_0["jobs"], m16_ref0)
        p_m1, e_m1 = check_token_parity(m16_0["jobs"], m16_ref1)
        m16_par, m16_errs, m16_src = (p_m0 and p_m1), (e_m0 + e_m1), "iq_m16_decode_A0_and_A1"
    else:
        m16_0_ref = run_serve_arm(log_path=log_dir / "rollback_iq_m16_fast_0_ref.log", **m16_kw)
        m16_par, m16_errs = check_token_parity(m16_0["jobs"], m16_0_ref["jobs"])
        m16_ref_gate, m16_src = bool(m16_0_ref["gate_ok"]), "matched_local_iq_m16_fast_0_ref"
    _record("iq_m16_fast_0_rollback", bool(m16_0["gate_ok"] and m16_ref_gate and m16_par
                                           and m16_0.get("iq_m16_dispatches") == 0
                                           and (m16_0.get("banner_iq_m16") or {}).get("iq_m16_fast") == 0), {
        "iq_m16_fast": (m16_0.get("banner_iq_m16") or {}).get("iq_m16_fast"),
        "iq_m16_dispatches": m16_0.get("iq_m16_dispatches"),
        "parity_vs_ref": m16_par, "parity_errors": m16_errs, "ref_source": m16_src, "run": strip_jobs(m16_0),
    })

    # 2. B70_MUSE_IQ_STRIP_GEMM_V2=0 rollback (P2048 Balanced, same jobs/flags as iq_prefill A arms).
    gv2_0_env = {"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                 "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_M16_FAST": "1",
                 "B70_MUSE_Q8P_NARROW_WK": "13", "B70_MUSE_IQ_STRIP_GEMM_V2": "0"}
    gv2_0_kw = dict(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=gv2_0_env, extra_args=["--temp", "0"], jobs=p_jobs,
        campaign_cursor=args.cursor, timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="positive", expected_dispatch_records=len(p_jobs),
        expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
        expected_gemm_v2=0, expected_iq_m16_fast=1,
    )
    gv2_0 = run_serve_arm(log_path=log_dir / "rollback_gemm_v2_0.log", **gv2_0_kw)
    cached_gv = getattr(args, "_iq_prefill_gemm_v2_0_ref", None)
    if (cached_gv is not None and cached_gv[2]
            and (cached_gv[0].get("P2048") or {}).get("prompt_sha256") == p_sha
            and (cached_gv[1].get("P2048") or {}).get("prompt_sha256") == p_sha):
        gv_ref0, gv_ref1, gv_ref_gate = cached_gv[0], cached_gv[1], True
        p_g0, e_g0 = check_token_parity(gv2_0["jobs"], gv_ref0)
        p_g1, e_g1 = check_token_parity(gv2_0["jobs"], gv_ref1)
        gv_par, gv_errs, gv_src = (p_g0 and p_g1), (e_g0 + e_g1), "iq_prefill_GEMM_V2_0_A0_and_A1"
    else:
        gv2_0_ref = run_serve_arm(log_path=log_dir / "rollback_gemm_v2_0_ref.log", **gv2_0_kw)
        gv_par, gv_errs = check_token_parity(gv2_0["jobs"], gv2_0_ref["jobs"])
        gv_ref_gate, gv_src = bool(gv2_0_ref["gate_ok"]), "matched_local_gemm_v2_0_ref"
    _record("iq_strip_gemm_v2_0_rollback", bool(gv2_0["gate_ok"] and gv_ref_gate and gv_par
                                                and (gv2_0.get("banner_gemm_v2") or {}).get("gemm_v2") == 0), {
        "gemm_v2": (gv2_0.get("banner_gemm_v2") or {}).get("gemm_v2"),
        "parity_vs_ref": gv_par, "parity_errors": gv_errs, "ref_source": gv_src, "run": strip_jobs(gv2_0),
    })

    # 3. B70_MUSE_Q8P_NARROW_WK=0 rollback (DF2 Balanced).
    nw0_env = {"B70_MUSE_Q8P_NARROW_WK": "0", "B70_MUSE_Q4K_RAW_DPAS": "0",
               "B70_MUSE_Q8P_NARROW_STATS": "1", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
               "B70_MUSE_IQ_M16_FAST": "1", "B70_MUSE_IQ_STRIP_GEMM_V2": "1",
               "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1"}
    nw0_kw = dict(
        binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=nw0_env, extra_args=["--temp", "0", "--spec", "15"], jobs=df2_jobs,
        campaign_cursor=args.cursor, timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="zero",
        expected_narrow=narrow_banner(0, 0, 0), expected_q4k=GSQ_DEFAULT_Q4K,
        expected_narrow_dispatches="zero",
        expected_iq_m16_fast=1, expected_gemm_v2=1,
        expected_dispatch_records=len(df2_jobs),
    )
    nw0_ref = run_serve_arm(log_path=log_dir / "rollback_nw_0_ref.log", **nw0_kw)
    nw0 = run_serve_arm(log_path=log_dir / "rollback_nw_0.log", **nw0_kw)
    nw_par, nw_errs = check_token_parity(nw0["jobs"], nw0_ref["jobs"])
    _record("narrow_wk_0_rollback", bool(nw0["gate_ok"] and nw0_ref["gate_ok"] and nw_par
                                         and nw0.get("q8p_narrow_dispatches") == 0
                                         and (nw0.get("banner_narrow") or {}).get("narrow_wk") == 0), {
        "narrow_wk": (nw0.get("banner_narrow") or {}).get("narrow_wk"),
        "q8p_narrow_dispatches": nw0.get("q8p_narrow_dispatches"),
        "parity_vs_ref": nw_par, "parity_errors": nw_errs, "run": strip_jobs(nw0), "ref": strip_jobs(nw0_ref),
    })

    # 4. B70_MUSE_IQ_STRIP_CHAIN_ALL=0 rollback (P2048 Balanced).
    ca0_env = {"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
               "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "0",
               "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_IQ_M16_FAST": "1"}
    ca0_kw = dict(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=ca0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
        timeout_s=args.timeout, expected_banner=BANNER_CHAIN_0, expected_dispatches="positive",
        expected_dispatch_records=len(p_jobs),
        expected_iq_m16_fast=1, expected_gemm_v2=1,
    )
    ca0_ref = run_serve_arm(log_path=log_dir / "rollback_chain_all_0_ref.log", **ca0_kw)
    ca0 = run_serve_arm(log_path=log_dir / "rollback_chain_all_0.log", **ca0_kw)
    ca_par, ca_errs = check_token_parity(ca0["jobs"], ca0_ref["jobs"])
    _record("chain_all_0_rollback", bool(ca0["gate_ok"] and ca0_ref["gate_ok"] and ca_par
                                         and (ca0.get("banner_iq") or {}).get("chain_all") == 0), {
        "chain_all": (ca0.get("banner_iq") or {}).get("chain_all"),
        "parity_vs_ref": ca_par, "parity_errors": ca_errs,
        "ref_source": "matched_local_chain_all_0_ref", "run": strip_jobs(ca0),
    })

    # 5. B70_MUSE_IQ_STRIP_Q8P=0 rollback (P2048 Balanced).
    q8p0_env = {"B70_MUSE_IQ_STRIP_Q8P": "0", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
                "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_IQ_M16_FAST": "1"}
    q8p0_kw = dict(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=q8p0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
        timeout_s=args.timeout, expected_banner=BANNER_Q8P_0, expected_dispatches="zero",
        expected_dispatch_records=len(p_jobs),
        expected_iq_m16_fast=1, expected_gemm_v2=1,
    )
    q8p0_ref = run_serve_arm(log_path=log_dir / "rollback_q8p_0_ref.log", **q8p0_kw)
    q8p0 = run_serve_arm(log_path=log_dir / "rollback_q8p_0.log", **q8p0_kw)
    qp_par, qp_errs = check_token_parity(q8p0["jobs"], q8p0_ref["jobs"])
    _record("iq_strip_q8p_0_rollback", bool(q8p0["gate_ok"] and q8p0_ref["gate_ok"] and qp_par
                                            and q8p0.get("iq_strip_dispatches") == 0
                                            and (q8p0.get("banner_iq") or {}).get("iq_strip_q8p") == 0), {
        "iq_strip_q8p": (q8p0.get("banner_iq") or {}).get("iq_strip_q8p"),
        "active": (q8p0.get("banner_iq") or {}).get("active"), "dispatches": q8p0.get("iq_strip_dispatches"),
        "parity_vs_ref": qp_par, "parity_errors": qp_errs, "run": strip_jobs(q8p0),
    })

    j_hits_rb: list[str] = []
    j_ok_rb = True
    try:
        j_hits_rb = journal_faults_since_or_raise(args.cursor)
    except Exception as exc:  # noqa: BLE001
        j_ok_rb = False
        res["journal_error"] = str(exc)
    tot_rb, faults_ok_rb = combine_fault_totals(
        len(j_hits_rb) if j_ok_rb else -1, int(_FAULT_STATS["stderr_faults"]), journal_ok=j_ok_rb)
    res["journal_faults"] = len(j_hits_rb) if j_ok_rb else None
    res["cumulative_stderr_faults"] = int(_FAULT_STATS["stderr_faults"])
    res["total_new_gpu_faults"] = tot_rb
    res["faults_ok"] = bool(faults_ok_rb and tot_rb == 0)
    res["pass"] = bool(res["pass"] and res["faults_ok"])
    print(f"[rollback] pass={res['pass']} checks={ {k: v['pass'] for k, v in res['checks'].items()} } total_new_gpu_faults={tot_rb}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Markdown summary & CLI
# ---------------------------------------------------------------------------


def render_summary_md(r: dict[str, Any]) -> str:
    lines = [
        "# Wave-2AT Track A/B ABBA, quality/NIAH, lossless parity & rollback receipt", "",
        f"- Binary: `{r.get('binary')}` (SHA-256 `{r.get('binary_sha256')}`)",
        f"- Total new GPU faults: `{r.get('total_new_gpu_faults')}` (journal={r.get('journal_faults')}, stderr={r.get('stderr_faults')})",
        f"- PASS: `{r.get('pass')}` (overall_ok=`{r.get('overall_ok')}`)", "",
        "| Section | Pass | Headline |", "|---|---|---|",
    ]
    for name, sec in r.get("sections", {}).items():
        detail = ""
        if name == "iq_m16_decode":
            s = sec.get("summary") or {}
            detail = (f"decode {s.get('mean_a')} -> {s.get('mean_b')} tok/s ({s.get('speedup')}x), "
                      f"m16_disp A={sec.get('a_arms_iq_m16_dispatches')} B={sec.get('b_arms_iq_m16_dispatches')}, "
                      f"repeatability_ok={sec.get('repeatability_ok')}")
        elif name == "iq_prefill":
            s = sec.get("summary") or {}
            detail = (f"prefill {s.get('mean_a')} -> {s.get('mean_b')} tok/s ({s.get('speedup')}x, vs W2AS ratio "
                      f"{sec.get('gemm_v2_1_vs_wave2as_baseline_ratio')}), rb_equal={sec.get('rb_equal')}, b_rep_ok={sec.get('b_rep_ok')}")
        elif name == "quality":
            niah = sec.get("niah") or {}
            detail = (f"niah_pass={niah.get('pass')}, warnings={len(sec.get('warnings') or [])}, "
                      + ", ".join(f"{k}:{v.get('pass')}" for k, v in (sec.get("per_prompt") or {}).items()))
        elif name == "ll_parity":
            detail = (f"sha256_exact_match={sec.get('sha256_exact_match')}, strip_disp={sec.get('dispatches_values')}, "
                      f"m16_disp={sec.get('iq_m16_dispatches_values')}, narrow_disp={sec.get('q8p_narrow_dispatches_values')}")
        elif name == "golden":
            detail = ", ".join(f"{k}: pass={v.get('pass')}" for k, v in (sec.get("models") or {}).items())
        elif name == "rollback":
            detail = ", ".join(f"{k}: pass={v.get('pass')}" for k, v in (sec.get("checks") or {}).items())
        lines.append(f"| {name} | {sec.get('pass')} | {detail} |")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY, help="b70_engine binary (default: arcane/build/b70_engine)")
    ap.add_argument("--installed-binary", type=Path, default=None,
                    help="Optional second binary path that must have the same SHA-256 as --binary")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/muse_2at/abba_2at"))
    ap.add_argument("--sections", default=DEFAULT_SECTIONS,
                    help=f"Comma-separated subset of {ALL_SECTIONS} or 'all' (default: all -> {','.join(ALL_SECTIONS)})")
    ap.add_argument("--self-test", action="store_true", help="Pure CPU self-tests; no GPU or journal access")
    ap.add_argument("--gsq-model", type=Path, default=DEFAULT_GSQ_MODEL)
    ap.add_argument("--q5-model", type=Path, default=DEFAULT_Q5_MODEL)
    ap.add_argument("--q4-model", type=Path, default=DEFAULT_Q4_MODEL)
    ap.add_argument("--drafter", type=Path, default=DEFAULT_DRAFTER)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--timeout", type=float, default=180.0, help="Per-run timeout in seconds (default: 180)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        ap.error("--timeout must be a positive finite number")
    if args.ctx < 4096:
        ap.error("--ctx must be >= 4096 for P2048/P4096 workloads")
    try:
        sections = parse_sections_arg(args.sections)
    except ValueError as exc:
        ap.error(str(exc))
        return 2
    _FAULT_STATS["stderr_faults"] = 0

    args.binary = args.binary.resolve()
    if not args.binary.is_file():
        raise FileNotFoundError(f"Binary missing: {args.binary}")
    # Live-only preflight (never runs under --self-test): reject a pre-Wave-2AT binary.
    check_wave2at_binary(args.binary)
    binary_sha = sha256_file(args.binary)
    if args.installed_binary is not None and sha256_file(args.installed_binary) != binary_sha:
        raise RuntimeError(f"Binary SHA-256 mismatch: {args.binary} != {args.installed_binary}")
    for label, p in (("gsq-model", args.gsq_model), ("q5-model", args.q5_model), ("q4-model", args.q4_model)):
        needed = {"gsq-model": {"iq_m16_decode", "iq_prefill", "quality", "ll_parity", "rollback"},
                  "q5-model": {"golden"}, "q4-model": {"golden"}}[label]
        if set(sections) & needed and not Path(p).is_file():
            raise FileNotFoundError(f"Model missing for --{label}: {p}")
    if ({"iq_m16_decode", "golden", "rollback"} & set(sections)) and not Path(args.drafter).is_file():
        raise FileNotFoundError(f"Drafter missing for DF2/golden/rollback checks: {args.drafter}")

    log_dir = args.out_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    log_dir.mkdir(parents=True, exist_ok=True)
    cursor = bms.journal_cursor()
    bms.check_idle()
    bms.check_health(cursor)
    args.cursor = cursor

    receipt: dict[str, Any] = {
        "binary": str(args.binary), "binary_sha256": binary_sha,
        "vram_limit_gib": VRAM_LIMIT_GIB, "vram_resolution_gib": VRAM_LOG_RESOLUTION_GIB,
        "sections_requested": sections, "sections": {},
        "total_new_gpu_faults": None, "journal_faults": None, "stderr_faults": 0,
        "unreaped_pid": None,
        "pass": False, "overall_ok": False,
    }
    t0 = time.monotonic()
    abort_reason = None
    abort_kind = None
    latched_journal_faults = 0
    latched_stderr_faults = 0
    unreaped_pid_latched: int | None = None
    try:
        runners = {
            "iq_m16_decode": lambda: run_iq_m16_decode_section(args, log_dir),
            "iq_prefill": lambda: run_iq_prefill_section(args, log_dir),
            "quality": lambda: run_quality_section(args, log_dir),
            "ll_parity": lambda: run_ll_parity_section(args, log_dir),
            "golden": lambda: run_golden_section(args, log_dir),
            "rollback": lambda: run_rollback_section(args, log_dir),
        }
        for name in sections:
            receipt["sections"][name] = runners[name]()
            (log_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    except GpuFaultError as exc:
        abort_kind, abort_reason = "gpu_fault_abort", str(exc)
        latched_journal_faults = max(latched_journal_faults, int(exc.journal_faults or 0))
        latched_stderr_faults = max(latched_stderr_faults, int(exc.stderr_faults or 0))
        if isinstance(getattr(exc, "unreaped_pid", None), int):
            unreaped_pid_latched = int(exc.unreaped_pid)  # type: ignore[attr-defined]
        print(f"GPU_FAULT_ABORT {abort_reason}", flush=True)
    except CampaignAbortError as exc:
        abort_kind, abort_reason = "campaign_abort", str(exc)
        latched_journal_faults = max(latched_journal_faults, int(exc.journal_faults or 0))
        latched_stderr_faults = max(latched_stderr_faults, int(exc.stderr_faults or 0))
        if isinstance(getattr(exc, "unreaped_pid", None), int):
            unreaped_pid_latched = int(exc.unreaped_pid)  # type: ignore[attr-defined]
        print(f"CAMPAIGN_ABORT {abort_reason}", flush=True)
    except TimeoutError as exc:
        abort_kind, abort_reason = "campaign_abort", f"TimeoutError: {exc}"
        if isinstance(getattr(exc, "unreaped_pid", None), int):
            unreaped_pid_latched = int(exc.unreaped_pid)  # type: ignore[attr-defined]
        print(f"CAMPAIGN_ABORT {abort_reason}", flush=True)
    except Exception as exc:  # noqa: BLE001 - NEVER catch BaseException
        abort_kind, abort_reason = "campaign_abort", f"{type(exc).__name__}: {str(exc)[:300]}"
        if isinstance(getattr(exc, "unreaped_pid", None), int):
            unreaped_pid_latched = int(exc.unreaped_pid)  # type: ignore[attr-defined]
        print(f"CAMPAIGN_ABORT {abort_reason}", flush=True)
    finally:
        postflight_ok = True
        try:
            bms.check_idle()
            postflight_ok = sha256_file(args.binary) == binary_sha
        except Exception as exc:  # noqa: BLE001
            postflight_ok = False
            print(f"WARN postflight check: {exc}", flush=True)
        receipt["postflight_binary_sha_match"] = postflight_ok
        journal_ok = True
        j_post = 0
        try:
            j_post = len(journal_faults_since_or_raise(cursor))
        except Exception as exc:  # noqa: BLE001
            journal_ok = False
            receipt["journal_error"] = str(exc)
        if journal_ok:
            j_post = max(j_post, latched_journal_faults)
        stderr_tot = max(int(_FAULT_STATS["stderr_faults"]), latched_stderr_faults)
        tot_faults, faults_ok = combine_fault_totals(j_post, stderr_tot, journal_ok=journal_ok)
        if abort_kind == "gpu_fault_abort" and tot_faults == 0:
            tot_faults, faults_ok = 1, False
        receipt["journal_faults"] = j_post
        receipt["stderr_faults"] = stderr_tot
        receipt["latched_journal_faults"] = latched_journal_faults
        receipt["latched_stderr_faults"] = latched_stderr_faults
        receipt["total_new_gpu_faults"] = tot_faults
        receipt["faults_ok"] = faults_ok
        receipt["unreaped_pid"] = unreaped_pid_latched

    receipt["gpu_fault_abort"] = abort_reason if abort_kind == "gpu_fault_abort" else None
    receipt["campaign_abort"] = abort_reason if abort_kind != "gpu_fault_abort" else None
    receipt["aborted_sections_remaining"] = [s for s in sections if s not in receipt["sections"]]
    receipt["pass"] = compute_overall_pass(
        receipt["sections"], sections, receipt["total_new_gpu_faults"],
        receipt["faults_ok"], receipt["postflight_binary_sha_match"], abort_reason)
    receipt["overall_ok"] = bool(receipt["pass"])
    receipt["elapsed_s"] = round(time.monotonic() - t0, 1)
    (log_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (log_dir / "summary.md").write_text(render_summary_md(receipt), encoding="utf-8")
    print(f"TOTAL_NEW_GPU_FAULTS={receipt['total_new_gpu_faults']} (journal={receipt['journal_faults']}, stderr={receipt['stderr_faults']})")
    print(f"WAVE_2AT_ABBA_PASS={int(receipt['pass'])} receipt={log_dir / 'receipt.json'}")
    return 0 if receipt["pass"] else 1


# ---------------------------------------------------------------------------
# Pure CPU self-tests (never touch GPU, journalctl, or model files)
# ---------------------------------------------------------------------------


def _synthetic_job(ids: Sequence[int], gen_limit: int, *, eos: bool = False, sha12_override: str | None = None,
                   prefill_tok_s: float = 1000.0, prompt_ids: Sequence[int] | None = None) -> dict[str, Any]:
    g = list(ids)
    sha = sha_ids(g)
    if sha12_override is not None:
        sha12 = sha12_override
        sha = sha12 + "0" * (64 - len(sha12))
    else:
        sha12 = sha[:12]
    n_gen = len(g) - (1 if eos else 0)
    p_ids = list(prompt_ids) if prompt_ids is not None else [1, 2, 3]
    return {
        "prompt_tokens": len(p_ids), "prompt_sha256": sha_ids(p_ids),
        "gen_limit": gen_limit, "gen_tokens": n_gen, "eos": bool(eos),
        "prefill_ms": round(1000.0 * 2048 / prefill_tok_s, 2), "prefill_tok_s": prefill_tok_s,
        "decode_ms": 100.0, "decode_tok_s": 50.0,
        "sha256": sha, "sha12": sha12, "gen_ids": g,
    }


def _synthetic_row(jobs: dict[str, dict[str, Any]], *, vram: float = 12.29,
                   banner_iq: dict[str, Any] | None = None, dispatches: int | None = 100) -> dict[str, Any]:
    return {
        "rc": 0, "new_faults": 0, "journal_faults": 0, "stderr_faults": 0,
        "vram_gib": vram, "oom": False, "timed_out": False, "forced_termination": False,
        "error": None, "close_error": None, "close_poll_error": None,
        "banner_iq": banner_iq, "iq_strip_dispatches": dispatches,
        "iq_strip_dispatches_all": ([dispatches] if dispatches is not None else []),
        "q8p_narrow_dispatches": None, "q8p_narrow_dispatches_all": [],
        "banner_iq_m16": {"iq_m16_fast": 1}, "banner_gemm_v2": {"gemm_v2": 1},
        "iq_m16_dispatches": 0, "iq_m16_dispatches_all": ([0] if jobs else []),
        "banner_gumbel": None, "banner_gumbel_env": None, "ready_spec": "none",
        "jobs": jobs, "gate_ok": True, "gate_errors": [],
    }


def run_self_test() -> int:
    checks = failures = 0

    def ck(cond: bool, what: str) -> None:
        nonlocal checks, failures
        checks += 1
        if not cond:
            failures += 1
            print(f"SELF_TEST_FAIL {what}", file=sys.stderr)

    g_ns = globals()
    saved_env = dict(os.environ)
    orig_journal = bms.journal
    orig_jcur = bms.journal_cursor
    orig_jf_outer = g_ns["journal_faults_since_or_raise"]
    orig_stderr_tally_outer = int(_FAULT_STATS["stderr_faults"])

    def _no_journal(*a: Any, **kw: Any) -> str:
        raise AssertionError("journal access forbidden during --self-test")

    bms.journal = _no_journal  # type: ignore[assignment]
    bms.journal_cursor = _no_journal  # type: ignore[assignment]

    try:
        # ------------------------------------------------------------------
        # 1. Constants, parser defaults and strict CLI parsing
        # ------------------------------------------------------------------
        ck(ALL_SECTIONS == ("iq_m16_decode", "iq_prefill", "quality", "ll_parity", "golden", "rollback"),
           "ALL_SECTIONS Wave-2AT order")
        ck(DEFAULT_SECTIONS == "all", "DEFAULT_SECTIONS exact string")
        ck(WAVE2AS_BASELINE_TOK_S == 2000.812, "Wave-2AS prefill baseline 2000.812 tok/s exact")
        ck(EXPECTED_GOLDEN["UD-Q5_K_XL"] == {
            "code": "dfddca5525e4", "math": "6b8fa94bc693", "prose": "2876ef1b54c0",
            "P2048_prose": "72bbf20b2ce6", "P4096_prose": "e3e04cea2f5e", "df2_ll_math_g128": "41873888adcf",
        }, "Q5 golden SHAs exact")
        ck(EXPECTED_GOLDEN["UD-Q4_K_XL"] == {
            "code": "6c48b26035f1", "math": "99a6573e921d", "prose": "8696824e2324",
            "P2048_prose": "0f095ae84a0d", "P4096_prose": "e3e04cea2f5e", "df2_ll_math_g128": "580691e9c241",
        }, "Q4 golden SHAs exact")
        ck(GOLDEN_EARLY_EOS_JOBS == frozenset({"P4096_prose"}), "golden early EOS set is exactly P4096_prose")
        ck(sha_ids([1, 2, 3]) == hashlib.sha256(b"1,2,3").hexdigest(), "sha_ids CSV format")
        ck(sha_text("abc") == hashlib.sha256(b"abc").hexdigest(), "sha_text sha256")

        ns_def = build_parser().parse_args([])
        ck(ns_def.binary == DEFAULT_BINARY and str(ns_def.binary).endswith("arcane/build/b70_engine"),
           "CLI default --binary is arcane/build/b70_engine")
        ck(ns_def.out_dir == Path("/tmp/muse_2at/abba_2at"), "CLI default --out-dir /tmp/muse_2at/abba_2at")
        ck(ns_def.sections == DEFAULT_SECTIONS, "CLI default --sections")
        ck(not hasattr(ns_def, "narrow_wk_cand"), "legacy --narrow-wk-cand option removed")
        ck(math.isclose(ns_def.timeout, 180.0) and ns_def.self_test is False, "CLI default --timeout 180")
        ck(ns_def.gsq_model == DEFAULT_GSQ_MODEL and "GSQ-RCO-IQ3_XXS.gguf" in str(ns_def.gsq_model), "CLI default --gsq-model")
        ck(ns_def.q5_model == DEFAULT_Q5_MODEL and "UD-Q5_K_XL.gguf" in str(ns_def.q5_model), "CLI default --q5-model")
        ck(ns_def.q4_model == DEFAULT_Q4_MODEL and "UD-Q4_K_XL.gguf" in str(ns_def.q4_model), "CLI default --q4-model")
        ck(ns_def.drafter == DEFAULT_DRAFTER and "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" in str(ns_def.drafter),
           "CLI default --drafter")

        def _cli_exit(argv: list[str]) -> int:
            try:
                with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                    return int(main(argv))
            except SystemExit as exc:
                return int(exc.code) if exc.code is not None else 0

        for bad_cli in (["--timeout", "0"], ["--timeout", "-1"], ["--timeout", "inf"], ["--timeout", "nan"],
                        ["--sections", ""], ["--sections", "golden,"], ["--sections", "gsq_decode_df2"],
                        ["--ctx", "1024"], ["--narrow-wk-cand", "13"]):
            ck(_cli_exit(bad_cli) == 2, f"CLI rejects {bad_cli} with exit 2 (before GPU access)")

        ck(parse_sections_arg("all") == list(ALL_SECTIONS), "parse_sections_arg('all')")
        ck(parse_sections_arg("quality, iq_prefill,quality") == ["quality", "iq_prefill"], "sections trim + dedup")
        for bad_s in ("", "  ", ",", ",golden", "golden,", "golden,,rollback", "all,golden"):
            try:
                parse_sections_arg(bad_s)
                ck(False, f"bad sections {bad_s!r} must raise")
            except ValueError:
                ck(True, f"bad sections {bad_s!r} raises ValueError")

        # ------------------------------------------------------------------
        # 2. Banners and stats parsing (IQ strip, IQ m16, strip gemm v2, narrow)
        # ------------------------------------------------------------------
        ck(RE_IQ_M16_BANNER.pattern == r"\[Muse\] IQ m16: iq_m16_fast=(\d+)"
           and RE_IQ_M16_STATS.pattern == r"\[Muse\] iq_m16_stats:[^\n]*?\bdispatches=(\d+)"
           and RE_STRIP_GEMM_V2_BANNER.pattern == r"\[Muse\] IQ strip gemm: gemm_v2=(\d+)",
           "exact Track A / Track B banner & stats regex patterns")
        m16_b_txt = (
            "[Muse] IQ m16: iq_m16_fast=1 (M=2..16, Balanced/Speed only, Lossless excluded)\n"
            "[Muse] IQ strip gemm: gemm_v2=1\n"
        )
        ck(parse_iq_m16_banner_text(m16_b_txt) == {"iq_m16_fast": 1}
           and parse_iq_m16_banner_text(m16_b_txt + "[Muse] IQ m16: iq_m16_fast=0\n") == {"iq_m16_fast": 0}
           and parse_iq_m16_banner_text("missing") is None,
           "parse_iq_m16_banner_text parses last banner and fails closed on missing")
        ck(parse_strip_gemm_v2_banner_text(m16_b_txt) == {"gemm_v2": 1}
           and parse_strip_gemm_v2_banner_text(m16_b_txt + "[Muse] IQ strip gemm: gemm_v2=0\n") == {"gemm_v2": 0}
           and parse_strip_gemm_v2_banner_text("[Muse] IQ strip: gemm_v2=1\n") is None,
           "parse_strip_gemm_v2_banner_text parses exact banner only")
        ck(parse_iq_m16_dispatches("[Muse] iq_m16_stats: dispatches=96\n[Muse] iq_m16_stats: x=1 dispatches=0\n") == [96, 0],
           "parse_iq_m16_dispatches extracts list")

        real_b = ("[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=1, q2k=1, min_m=256, active=1, "
                  "iq_mats=256, k23_mats=53; Balanced/Speed prefill only, Lossless excluded)\n")
        b1 = parse_iq_strip_banner_text(real_b)
        ck(b1 is not None and b1["chain_all"] == 1 and b1["min_m"] == 256 and b1["active"] == 1,
           "IQ strip banner chain_all/min_m/active parsed")
        b_ca0 = parse_iq_strip_banner_text(
            "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=0, q2k=1, min_m=256, active=1)\n")
        ck(b_ca0["chain_all"] == 0 and b_ca0["min_m"] == 256, "chain_all=0 banner parsed")
        b_aq = parse_iq_strip_banner_text(
            "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, q2k=1, min_m=256, active=1)\n")
        aq_row = _synthetic_row({"P": _synthetic_job([1, 2, 3, 4], 4)}, banner_iq=b_aq, dispatches=10)
        ck(not evaluate_arm_gate(aq_row, expected_banner=BANNER_CHAIN_1, expected_dispatches="positive")[0],
           "expected_banner chain_all=1 rejects banner missing chain_all")
        ck(BANNER_CHAIN_0["chain_all"] == 0 and BANNER_CHAIN_0["min_m"] == 256
           and BANNER_Q8P_0["iq_strip_q8p"] == 0 and BANNER_Q8P_0["active"] == 0 and BANNER_Q8P_0["chain_all"] == 1,
           "expected rollback IQ strip banners exact")

        st_txt = (
            "[Muse] iq_strip_stats: dispatches=1140\n"
            "[Muse] iq_strip_stats: extra=1 dispatches=1203 other=9\n"
            "[Muse] iq_strip_stats: dispatches=0\n"
        )
        ck(parse_iq_strip_dispatches(st_txt) == [1140, 1203, 0], "iq_strip_stats dispatches list + lenient extra fields")
        with tempfile.TemporaryDirectory(prefix="muse_2at_st_log_") as td:
            lp = Path(td) / "arm.log"
            lp.write_text(real_b + st_txt + m16_b_txt + "[Muse] iq_m16_stats: dispatches=88\n"
                          + "[Muse] IQ m16: iq_m16_fast=0\n[Muse] IQ strip gemm: gemm_v2=0\n"
                          + "VRAM = 12.29 GiB\nVRAM = 12.31 GiB\n", encoding="utf-8")
            det = parse_log_details(lp)
            ck(det["vram_gib"] == 12.31 and det["banner_iq"]["chain_all"] == 1
               and det["iq_strip_dispatches"] == 0 and det["iq_strip_dispatches_all"] == [1140, 1203, 0]
               and det["iq_m16_dispatches"] == 88 and det["iq_m16_dispatches_all"] == [88]
               and det["banner_iq_m16"] == {"iq_m16_fast": 0} and det["banner_gemm_v2"] == {"gemm_v2": 0}
               and det["stderr_faults"] == 0 and not det["oom"],
               "parse_log_details extracts IQ strip + IQ m16 stats and Track A/B banners")

        m16_row = _synthetic_row({"P": _synthetic_job([1, 2, 3, 4], 4)}, banner_iq=BANNER_CHAIN_1, dispatches=10)
        m16_row["iq_m16_dispatches"] = 42
        m16_row["iq_m16_dispatches_all"] = [42]
        m16_row["banner_iq_m16"] = {"iq_m16_fast": 1}
        m16_row["banner_gemm_v2"] = {"gemm_v2": 1}
        ck(evaluate_arm_gate(m16_row, expected_iq_m16_fast=1, expected_gemm_v2=1,
                             expected_iq_m16_dispatches="positive")[0]
           and not evaluate_arm_gate(m16_row, expected_iq_m16_fast=0)[0]
           and not evaluate_arm_gate(m16_row, expected_gemm_v2=0)[0]
           and not evaluate_arm_gate(m16_row, expected_iq_m16_dispatches="zero")[0],
           "arm gate expected_iq_m16_fast / expected_gemm_v2 / expected_iq_m16_dispatches positive vs zero")
        m16_bad_all = {**m16_row, "iq_m16_dispatches_all": [42, 0]}
        ck(not evaluate_arm_gate(m16_bad_all, expected_iq_m16_dispatches="positive")[0],
           "expected_iq_m16_dispatches positive fails when any per-job record is zero")
        ck(not evaluate_arm_gate({**m16_row, "banner_iq_m16": None}, expected_iq_m16_fast=1)[0]
           and not evaluate_arm_gate({**m16_row, "banner_gemm_v2": None}, expected_gemm_v2=1)[0]
           and not evaluate_arm_gate({**m16_row, "iq_m16_dispatches": None}, expected_iq_m16_dispatches="zero")[0],
           "arm gate fails closed on missing m16/gemm_v2 banners or missing m16 stats")

        n_txt1 = "[Muse] Q8P narrow: narrow_wk=13, q4k_raw_fast=0, q4k_raw_dpas=0\n"
        ck(RE_Q8P_NARROW_BANNER.search(n_txt1) is not None
           and parse_q8p_narrow_banner_text(n_txt1) == {"narrow_wk": 13, "q4k_raw_fast": 0, "q4k_raw_dpas": 0}
           and GSQ_DEFAULT_NARROW == narrow_banner(13, 0, 0) and GSQ_DEFAULT_Q4K == q4k_banner(0, "off"),
           "RE_Q8P_NARROW_BANNER and narrow/q4k helpers exact")
        ck(parse_q8p_narrow_banner_text("") is None
           and q4k_banner(0, "on") == {"q4k_raw_permuted": 0, "dpas_cfg": "on"},
           "narrow banner fails closed on empty and q4k helper formats dpas_cfg")

        nd_row = {**m16_row, "q8p_narrow_dispatches": 42, "q8p_narrow_dispatches_all": [40, 42]}
        ck(evaluate_arm_gate(nd_row, expected_narrow_dispatches="positive")[0]
           and not evaluate_arm_gate(nd_row, expected_narrow_dispatches="zero")[0],
           "expected_narrow_dispatches positive/zero gate still works")

        # ------------------------------------------------------------------
        # 3. ABBA pairing math, VRAM delta, rb_equal / b_rep_ok / token parity
        # ------------------------------------------------------------------
        s = abba_summary([100.0, 120.0, 130.0, 100.0])
        ck(s["mean0"] == 100.0 and s["mean1"] == 125.0 and s["ratio"] == 1.25 and s["speedup"] == 1.25,
           "abba_summary exact 1.25x")
        for bad_v in ([1.0, 2.0], [0.0, 1.0, 1.0, 1.0], [float("nan"), 1.0, 1.0, 1.0]):
            try:
                abba_summary(bad_v)
                ck(False, f"bad ABBA {bad_v} must raise")
            except ValueError:
                ck(True, f"bad ABBA {bad_v} raises ValueError")

        vd0 = vram_delta(12.29, 12.29)
        ck(vd0["ok"] and vd0["delta_gib"] == 0.0 and vd0["vram_resolution_gib"] == 0.01,
           "vram_delta exact 0.0 GiB with resolution 0.01")
        ck(not vram_delta(12.29, 12.29 + 0.01)["ok"] and not vram_delta(12.29, None)["ok"],
           "vram_delta rejects +0.01 GiB or None")

        ja = {"P2048": _synthetic_job([5, 6, 7, 8], 4)}
        jb_eq = {"P2048": _synthetic_job([5, 6, 7, 8], 4)}
        jb_1 = {"P2048": _synthetic_job([5, 6, 7, 99], 4)}
        ck(check_rb_equal(ja, jb_eq)[0] and not check_rb_equal(ja, jb_1, tol_tokens=0)[0],
           "check_rb_equal exact pass and 1-token fail")
        ck(check_token_parity(ja, jb_eq)[0] and not check_token_parity(ja, jb_1)[0],
           "check_token_parity positive and negative")

        # ------------------------------------------------------------------
        # 4. Quality non-degeneracy / divergence & NIAH exact-match helpers
        # ------------------------------------------------------------------
        good_ids = [100 + (i * 37) % 211 for i in range(120)]
        good_txt = ("The implementation sorts the intervals by start time, then merges each overlapping interval "
                    "in linear time and returns a fresh list of validated bounds.")
        ck(check_output_quality(good_ids, good_txt, gen_limit=128)["ok"]
           and not check_output_quality([], good_txt)["ok"]
           and not check_output_quality([777] * 80, " ".join(["loop"] * 80))["ok"]
           and not check_output_quality(good_ids, "\ufffd" * 5)["ok"],
           "check_output_quality accepts coherent and rejects degenerate outputs")
        job_a = _synthetic_job(good_ids, 128)
        diverged_ids = [t + 3 if i >= 20 else t for i, t in enumerate(good_ids)]
        cmp_div = compare_quality_outputs(job_a, good_txt, _synthetic_job(diverged_ids, 128),
                                          "We sort intervals first, and then walk through them once to combine overlaps cleanly.")
        ck(cmp_div["pass"] and cmp_div["diverged"] and cmp_div["warning"] is not None,
           "cross-arm divergence passes with warning")
        cmp_bad = compare_quality_outputs(job_a, good_txt, _synthetic_job([999] * 120, 128), "loop " * 120)
        ck(not cmp_bad["pass"], "degenerate candidate output fails quality gate")

        ntxt = build_niah_prompt_text(NIAH_NEEDLE, depth=0.4, n_blocks=20)
        ck(ntxt.count(NIAH_NEEDLE) == 1 and "Question:" in ntxt, "NIAH prompt embeds needle once with question")
        ck(niah_exact_match(f"The passcode is {NIAH_NEEDLE}.", NIAH_NEEDLE)
           and not niah_exact_match("ARCANE-KEY-7391-DELTA-X", NIAH_NEEDLE)
           and evaluate_niah_output(f"Passcode: {NIAH_NEEDLE}\n")["niah_pass"],
           "NIAH exact-match verdicts correct")

        # ------------------------------------------------------------------
        # 5. Golden allow_early_eos_jobs & expected_dispatch_records gates
        # ------------------------------------------------------------------
        exp_q5 = EXPECTED_GOLDEN["UD-Q5_K_XL"]
        golden_jobs = {}
        for k in GOLDEN_KEYS:
            lim = 256 if k in ("code", "math", "prose") else 4
            n_keep = (2 if k == "P4096_prose" else lim)
            golden_jobs[k] = _synthetic_job([(ord(k[0]) * 1000) + i for i in range(n_keep)], lim,
                                           eos=(k == "P4096_prose"), sha12_override=exp_q5[k], prefill_tok_s=1200.0)
        g_row = _synthetic_row(golden_jobs, vram=20.81,
                               banner_iq={"active": 0, "v2": 1, "chain_all": 1, "min_m": 256}, dispatches=0)
        ck(evaluate_arm_gate(g_row, expected_banner={"active": 0, "v2": 1, "chain_all": 1, "min_m": 256},
                             expected_dispatches="zero", allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS))[0]
           and compare_golden_shas(golden_jobs, exp_q5, GOLDEN_KEYS)[0],
           "golden gate accepts P4096_prose early EOS and golden SHAs")

        q3_jobs = {k: _synthetic_job([10, 11, 12, 13], 4) for k in QUALITY_PROMPT_KEYS}
        q3_base = _synthetic_row(q3_jobs, banner_iq=BANNER_CHAIN_1, dispatches=30)
        q3_base["iq_strip_dispatches_all"] = [10, 20, 30]
        ck(evaluate_arm_gate(q3_base, expected_dispatches="positive", expected_dispatch_records=3)[0]
           and not evaluate_arm_gate({**q3_base, "iq_strip_dispatches_all": [10, 20]},
                                     expected_dispatches="positive", expected_dispatch_records=3)[0],
           "expected_dispatch_records per-job coverage gate intact")
        all3_base = {
            **q3_base,
            "iq_strip_dispatches_all": [10, 20, 30],
            "iq_m16_dispatches": 0, "iq_m16_dispatches_all": [0, 0, 0],
            "q8p_narrow_dispatches": 40, "q8p_narrow_dispatches_all": [40, 40, 40],
        }
        all3_kw = dict(expected_dispatches="positive", expected_iq_m16_dispatches="zero",
                       expected_narrow_dispatches="positive", expected_dispatch_records=3)
        ck(evaluate_arm_gate(all3_base, **all3_kw)[0]
           and not evaluate_arm_gate({**all3_base, "iq_m16_dispatches_all": [0, 0]}, **all3_kw)[0]
           and not evaluate_arm_gate({**all3_base, "q8p_narrow_dispatches_all": [40, 40]}, **all3_kw)[0]
           and not evaluate_arm_gate({**all3_base, "iq_strip_dispatches_all": [10, True, 30]}, **all3_kw)[0]
           and not evaluate_arm_gate({**all3_base, "iq_m16_dispatches_all": [0, -1, 0]}, **all3_kw)[0]
           and not evaluate_arm_gate({**all3_base, "q8p_narrow_dispatches_all": [40, 0, 40]}, **all3_kw)[0],
           "expected_dispatch_records validates length & values of every requested counter list")

        # ------------------------------------------------------------------
        # 6. GPU fault delta parsing (journalctl + stderr regex incl DEVICE_LOST)
        # ------------------------------------------------------------------
        fault_txt = (
            "Dec 28 12:00:01 host kernel: xe 0000:43:00.0: Fault response: -EFAULT\n"
            "Dec 28 12:00:02 host kernel: Engine memory CAT error [18]\n"
            "Dec 28 12:00:03 host kernel: Engine reset requested\n"
            "Dec 28 12:00:04 host kernel: Timedout job 991 on ring 0\n"
            "xe: Xe device coredump has been created\n"
            "drm/xe: GPU HANG detected\n"
            "process page fault at ffffc9000000\n"
            "ze result ZE_RESULT_ERROR_DEVICE_LOST\n"
            "ur result UR_RESULT_ERROR_DEVICE_LOST\n"
            "bare status DEVICE_LOST reported\n"
        )
        ck(len(count_fault_lines(fault_txt)) == 10
           and count_fault_lines("Unicode hangul block\nsimple reset of counters\n") == [],
           "GPU fault regex matches 10 fault lines incl all DEVICE_LOST forms, ignores benign text")
        ck(combine_fault_totals(0, 0, True) == (0, True) and combine_fault_totals(0, 1, True) == (1, False)
           and combine_fault_totals(2, 1, True) == (3, False) and combine_fault_totals(0, 0, False)[1] is False,
           "combine_fault_totals clean/fault/journal-error behavior")

        # ------------------------------------------------------------------
        # 7. B70_PROF bucket table & PREFILL/DECODE/TOKENS parsing
        # ------------------------------------------------------------------
        prof_fixture = (
            "\n[B70_PROF:muse_prefill] steps=8 tokens=2461 (307.62 tok/step) | wall=180.000 ms/step (0.073 ms/tok) | "
            "gpu_span=175.000 ms/step | gpu_busy=170.000 ms/step (97.1% of span) | span-busy=5.000 ms/step | launches=1234.0/step\n"
            "[B70_PROF:muse_prefill] bucket                    ms/step   ms/tok   %wall  lnch/stp    us/lnch      GB/s\n"
            "[B70_PROF:muse_prefill] gate_up                    40.500   0.016   22.50%    104.0      0.39     900.5\n"
            "[B70_PROF:muse_prefill] down                       30.250   0.012   16.81%     52.0      0.58     800.1\n"
            "[B70_PROF:muse_prefill] qkv_gate                   22.125   0.009   12.29%    104.0      0.21     750.0\n"
            "[B70_PROF:muse_prefill] wo                         10.000   0.004    5.56%     52.0      0.19     700.0\n"
        )
        prof = parse_prof_report(prof_fixture, "muse_prefill")
        psum = summarize_prof_buckets(prof)
        ck(prof["found"] and prof["steps"] == 8 and prof["tokens"] == 2461 and prof["wall_ms_per_step"] == 180.0
           and psum["gate_up"]["ms_per_step"] == 40.5 and psum["wo"]["launches"] == 52 * 8,
           "B70_PROF header and 4-GEMM buckets parsed")
        ck(parse_prefill_line("PREFILL 2461 tok in 2000.00 ms (1230.5 tok/s)\n") == {"n": 2461, "ms": 2000.0, "tok_s": 1230.5}
           and parse_decode_line("DECODE  16 tok in 200.00 ms (80.0 tok/s)\n")["tok_s"] == 80.0
           and parse_tokens_line("TOKENS 424242\n") == [424242] and parse_tokens_line("TOKENS \n") is None,
           "PREFILL/DECODE/TOKENS line parsers")

        # ------------------------------------------------------------------
        # 8. Overall exit code logic, main() exit codes & latched fault receipts
        # ------------------------------------------------------------------
        ck(compute_overall_pass({"golden": {"pass": True}}, ["golden"], 0, True, True, None)
           and not compute_overall_pass({"golden": {"pass": True}}, ["golden"], 1, False, True, None)
           and not compute_overall_pass({"golden": {"pass": True}}, ["golden"], 0, True, True, "abort"),
           "compute_overall_pass clean subset True, faults/abort False")

        orig_idle = bms.check_idle
        orig_health = bms.check_health
        try:
            bms.journal_cursor = lambda: "fake-cursor"  # type: ignore[assignment]
            bms.check_idle = lambda: None  # type: ignore[assignment]
            bms.check_health = lambda cur: None  # type: ignore[assignment]
            g_ns["journal_faults_since_or_raise"] = lambda cur: []

            with tempfile.TemporaryDirectory(prefix="muse_2at_main_st_") as td:
                fake_bin = Path(td) / "b70_engine"
                fake_bin.write_bytes(b"fake-b70-engine " + b" ".join(WAVE2AT_BINARY_MARKERS))
                w2as_only = b" ".join(WAVE2AT_BINARY_MARKERS[:9])
                old_bin = Path(td) / "b70_engine_2as"
                old_bin.write_bytes(w2as_only)

                ck(binary_wave2at_marker_errors(b" ".join(WAVE2AT_BINARY_MARKERS)) == [],
                   "Wave-2AT marker set passes binary_wave2at_marker_errors")
                m_old = binary_wave2at_marker_errors(w2as_only)
                ck(any("IQ_M16_FAST" in e for e in m_old) and any("STRIP_GEMM_V2" in e for e in m_old),
                   "Wave-2AS-only binary missing IQ m16 and strip gemm v2 markers fails preflight")
                try:
                    check_wave2at_binary(old_bin)
                    ck(False, "check_wave2at_binary must reject Wave-2AS-only binary")
                except RuntimeError as exc:
                    ck("not a Wave-2AT" in str(exc), "check_wave2at_binary raises clear Wave-2AT error")
                check_wave2at_binary(fake_bin)
                ck(True, "check_wave2at_binary accepts binary containing Wave-2AT markers")

                try:
                    main(["--binary", str(old_bin), "--out-dir", str(Path(td) / "should_not_exist")])
                    ck(False, "live main() must reject old binary at preflight")
                except RuntimeError:
                    ck(not (Path(td) / "should_not_exist").exists(),
                       "live main() rejects non-2AT binary before journal/GPU/run-dir work")

                fake_gguf = Path(td) / "model.gguf"
                fake_gguf.write_bytes(b"fake-gguf")
                orig_runners = {name: g_ns[f"run_{name}_section"] for name in ALL_SECTIONS}
                orig_jf_main = g_ns["journal_faults_since_or_raise"]
                try:
                    for name in ALL_SECTIONS:
                        g_ns[f"run_{name}_section"] = lambda a, ld: {"pass": True}
                    common_args = ["--binary", str(fake_bin), "--out-dir", td, "--timeout", "5",
                                   "--gsq-model", str(fake_gguf), "--q5-model", str(fake_gguf),
                                   "--q4-model", str(fake_gguf), "--drafter", str(fake_gguf)]
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            ck(main(["--sections", "all", *common_args]) == 0,
                               "main() returns 0 for --sections all when all pass and faults==0")
                            ck(main(["--sections", "iq_m16_decode,ll_parity", *common_args]) == 0,
                               "main() returns 0 on passing Wave-2AT subset")
                            g_ns["run_golden_section"] = lambda a, ld: {"pass": False}
                            ck(main(["--sections", "iq_prefill,golden", *common_args]) == 1,
                               "main() returns 1 when a requested section fails")
                            g_ns["run_golden_section"] = lambda a, ld: {"pass": True}

                            g_ns["journal_faults_since_or_raise"] = lambda cur: ["xe: Fault response: -EFAULT"]
                            ck(main(["--sections", "iq_prefill,golden", *common_args]) == 1,
                               "main() returns 1 when journal delta has a fault even if sections pass")
                            g_ns["journal_faults_since_or_raise"] = lambda cur: []

                            def _unreaped_runner(a: Any, ld: Any) -> dict[str, Any]:
                                err_u = CampaignAbortError("unreaped worker from prof arm")
                                err_u.unreaped_pid = 424242  # type: ignore[attr-defined]
                                raise err_u
                            g_ns["run_iq_prefill_section"] = _unreaped_runner
                            unreap_prof_dir = Path(td) / "unreap_prof_out"
                            ck(main(["--sections", "iq_prefill", *common_args,
                                     "--out-dir", str(unreap_prof_dir)]) == 1, "unreaped runner exit 1")
                            rec_files_u = list(unreap_prof_dir.glob("run_*/receipt.json"))
                            rec_u = json.loads(rec_files_u[0].read_text()) if len(rec_files_u) == 1 else {}
                            ck(rec_u.get("unreaped_pid") == 424242,
                               "main() receipt preserves unreaped_pid when a section/prof raises")

                            def _gpu_fault_runner(a: Any, ld: Any) -> dict[str, Any]:
                                _FAULT_STATS["stderr_faults"] += 3
                                raise GpuFaultError("simulated live stderr fault", journal_faults=4, stderr_faults=3)
                            g_ns["run_iq_m16_decode_section"] = _gpu_fault_runner
                            gpu_fault_out = Path(td) / "gpu_fault_out"
                            buf_gf = io.StringIO()
                            with contextlib.redirect_stdout(buf_gf):
                                rc_gf = main(["--sections", "iq_m16_decode,golden", *common_args,
                                              "--out-dir", str(gpu_fault_out)])
                            gf_recs = list(gpu_fault_out.glob("run_*/receipt.json"))
                            newest_rec = json.loads(gf_recs[0].read_text()) if len(gf_recs) == 1 else {}
                            ck(rc_gf == 1 and "TOTAL_NEW_GPU_FAULTS=0\n" not in buf_gf.getvalue()
                               and newest_rec.get("total_new_gpu_faults") == 7
                               and newest_rec.get("journal_faults") == 4
                               and newest_rec.get("stderr_faults") == 3 and newest_rec.get("pass") is False,
                               "GPU-fault abort receipt preserves latched faults (j=4,s=3,total=7, no double count)")
                            _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer

                            # Real run_serve_arm unreaped close() exception -> main() receipt (fault & abort paths).
                            real_serve_arm = g_ns["run_serve_arm"]
                            orig_serve_cls = g_ns["DeadlineBenchServe"]
                            orig_pf_runner_u = g_ns["run_iq_prefill_section"]

                            class _UnreapedServeW:
                                fault_log = False

                                def __init__(self, cmd: Any, env: Any, log_path: Any, cursor: Any, **kw: Any) -> None:
                                    self.log_path = Path(log_path)
                                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                                    self.log_path.write_text("VRAM = 12.29 GiB\n", encoding="utf-8")
                                    self.cursor = cursor
                                    self.ready = "@@READY mode=balanced spec=none mtp=0 kv=f16 tp=1"
                                    self.load_s = 0.01
                                    self.timed_out = False
                                    self.forced_termination = False
                                    self.close_poll_error = "worker pid=424243 did not terminate after SIGKILL"
                                    self.latched_fault = None
                                    self.proc = argparse.Namespace(returncode=None, pid=424243, poll=lambda: None)

                                def __enter__(self) -> "_UnreapedServeW":
                                    return self

                                def generate(self, ids: Any, count: int, timeout_s: float) -> dict[str, Any]:
                                    if self.fault_log:
                                        with self.log_path.open("a", encoding="utf-8") as fh:
                                            fh.write("xe 0000:43:00.0: Fault response: -EFAULT\n")
                                    raise RuntimeError("simulated worker stall")

                                def close(self) -> int | None:
                                    self.forced_termination = True
                                    err_s = CampaignAbortError("Unreaped worker pid=424243 survived SIGKILL")
                                    err_s.unreaped_pid = 424243  # type: ignore[attr-defined]
                                    raise err_s

                            def _serve_section_runner(a: Any, ld: Any) -> dict[str, Any]:
                                return real_serve_arm(
                                    binary=Path(a.binary), model=Path(a.gsq_model), draft=None, ctx=2048,
                                    kv="f16", mode="balanced", env_extra={}, extra_args=[],
                                    jobs=[("P", [1, 2, 3], 4)], campaign_cursor=a.cursor,
                                    log_path=Path(ld) / "unreap_serve.log", timeout_s=5.0)

                            try:
                                g_ns["DeadlineBenchServe"] = _UnreapedServeW
                                g_ns["run_iq_prefill_section"] = _serve_section_runner
                                serve_abort_out = Path(td) / "serve_abort_out"
                                with contextlib.redirect_stdout(io.StringIO()):
                                    rc_sa = main(["--sections", "iq_prefill", *common_args,
                                                  "--out-dir", str(serve_abort_out)])
                                sa_recs = list(serve_abort_out.glob("run_*/receipt.json"))
                                sa_rec = json.loads(sa_recs[0].read_text()) if len(sa_recs) == 1 else {}
                                ck(rc_sa == 1 and sa_rec.get("unreaped_pid") == 424243
                                   and sa_rec.get("campaign_abort") is not None,
                                   "run_serve_arm campaign-abort re-raise preserves unreaped_pid in receipt")

                                _UnreapedServeW.fault_log = True
                                serve_fault_out = Path(td) / "serve_fault_out"
                                with contextlib.redirect_stdout(io.StringIO()):
                                    rc_sf = main(["--sections", "iq_prefill", *common_args,
                                                  "--out-dir", str(serve_fault_out)])
                                sf_recs = list(serve_fault_out.glob("run_*/receipt.json"))
                                sf_rec = json.loads(sf_recs[0].read_text()) if len(sf_recs) == 1 else {}
                                ck(rc_sf == 1 and sf_rec.get("unreaped_pid") == 424243
                                   and sf_rec.get("gpu_fault_abort") is not None,
                                   "run_serve_arm fault re-raise preserves unreaped_pid in receipt")
                            finally:
                                _UnreapedServeW.fault_log = False
                                _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer
                                g_ns["DeadlineBenchServe"] = orig_serve_cls
                                g_ns["run_iq_prefill_section"] = orig_pf_runner_u
                    finally:
                        g_ns["journal_faults_since_or_raise"] = orig_jf_main
                finally:
                    for name, fn in orig_runners.items():
                        g_ns[f"run_{name}_section"] = fn
                    _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer
        finally:
            bms.journal_cursor = orig_jcur  # type: ignore[assignment]
            bms.check_idle = orig_idle  # type: ignore[assignment]
            bms.check_health = orig_health  # type: ignore[assignment]
            g_ns["journal_faults_since_or_raise"] = orig_jf_outer

        # ------------------------------------------------------------------
        # 9. Environment sanitization
        # ------------------------------------------------------------------
        try:
            for k in SANITIZED_ENV_KEYS:
                os.environ[k] = "7"
            os.environ["B70_MUSE_IQ_M16_FAST"] = "0"
            os.environ["B70_MUSE_IQ_STRIP_GEMM_V2"] = "0"
            os.environ["B70_PREFILL_CHUNK"] = "128"
            env_none = make_clean_env()
            ck(all(k not in env_none for k in ("B70_MUSE_IQ_M16_FAST", "B70_MUSE_IQ_M16_STATS",
                                              "B70_MUSE_IQ_STRIP_GEMM_V2", "B70_PREFILL_CHUNK")),
               "make_clean_env strips Wave-2AT knobs from inherited env")
            env_ov = make_clean_env({"B70_MUSE_IQ_M16_FAST": "0", "B70_MUSE_IQ_STRIP_GEMM_V2": "0"})
            ck(env_ov["B70_MUSE_IQ_M16_FAST"] == "0" and env_ov["B70_MUSE_IQ_STRIP_GEMM_V2"] == "0"
               and env_ov["ZE_AFFINITY_MASK"] == "0" and env_ov["B70_PROF"] == "0",
               "explicit Wave-2AT rollback env overrides applied with ZE_AFFINITY_MASK=0")
        finally:
            os.environ.clear()
            os.environ.update(saved_env)

        # ------------------------------------------------------------------
        # 10. Section orchestration tests with mocked arm runners
        # ------------------------------------------------------------------
        def _fake_banner_for_env(env_extra: dict[str, str], mode: str = "balanced") -> dict[str, Any]:
            q8p = int(env_extra.get("B70_MUSE_IQ_STRIP_Q8P", "1"))
            v2 = int(env_extra.get("B70_MUSE_IQ_STRIP_V2", "1"))
            chain_all = int(env_extra.get("B70_MUSE_IQ_STRIP_CHAIN_ALL", "1"))
            p256 = 1 if v2 == 1 else 0
            active = q8p if mode != "lossless" else 0
            return {"iq_strip_q8p": q8p, "v2": v2, "p256": p256, "chain_all": chain_all if v2 == 1 else 0,
                    "q2k": 1 if v2 == 1 else 0, "min_m": 256, "active": active}

        def _regate(row: dict[str, Any], kw: dict[str, Any], **overrides: Any) -> dict[str, Any]:
            g_kw: dict[str, Any] = dict(
                expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"),
                expected_gen=kw.get("expected_gen"), allow_early_eos_jobs=kw.get("allow_early_eos_jobs"),
                expected_gumbel_flag=kw.get("expected_gumbel_flag"),
                expected_has_draft=(1 if kw.get("draft") is not None else 0),
                expected_dispatch_records=kw.get("expected_dispatch_records"),
                expected_narrow=kw.get("expected_narrow"), expected_q4k=kw.get("expected_q4k"),
                expected_narrow_dispatches=kw.get("expected_narrow_dispatches"),
                expected_iq_m16_fast=kw.get("expected_iq_m16_fast"),
                expected_gemm_v2=kw.get("expected_gemm_v2"),
                expected_iq_m16_dispatches=kw.get("expected_iq_m16_dispatches"),
            )
            g_kw.update(overrides)
            row["gate_ok"], row["gate_errors"] = evaluate_arm_gate(row, **g_kw)
            return row

        def _banners_for_kw(kw: dict[str, Any]) -> tuple[dict[str, int], dict[str, Any]]:
            ee = kw["env_extra"]
            nwk = int(ee.get("B70_MUSE_Q8P_NARROW_WK", "13"))
            bn = narrow_banner(nwk, 0, 0)
            return bn, q4k_banner(0, "off")

        def _mock_stats_log_lines(ee: dict[str, str], iq_disp: int, narrow_disp: int, m16_disp: int = 0) -> str:
            lines: list[str] = []
            if ee.get("B70_MUSE_IQ_STRIP_STATS") == "1":
                lines.append(f"[Muse] iq_strip_stats: dispatches={iq_disp}")
            if (ee.get("B70_MUSE_IQ_STRIP_STATS") == "1"
                    or ee.get("B70_MUSE_Q8P_NARROW_STATS") == "1"):
                lines.append(f"[Muse] q8p_narrow_stats: dispatches={narrow_disp}")
            if ee.get("B70_MUSE_IQ_M16_STATS") == "1":
                lines.append(f"[Muse] iq_m16_stats: dispatches={m16_disp}")
            return "\n".join(lines) + ("\n" if lines else "")

        def _fake_serve_row(kw: dict[str, Any], tps: float, gen_ids_for: Callable[[str, int], list[int]],
                            disp: int | None = None, dec_tps: float = 50.0,
                            m16_disp: int | None = None) -> dict[str, Any]:
            ee = kw["env_extra"]
            mode = kw.get("mode", "balanced")
            m16_flag = int(ee.get("B70_MUSE_IQ_M16_FAST", "1"))
            jobs = {}
            for name, p_ids, gn in kw["jobs"]:
                gen = gen_ids_for(name, gn)
                jobs[name] = _synthetic_job(gen, gn, prefill_tok_s=tps, prompt_ids=p_ids)
                jobs[name]["decode_tok_s"] = dec_tps
            banner = _fake_banner_for_env(ee, mode)
            min_m = int(banner.get("min_m") or 256)
            if ee.get("B70_MUSE_IQ_STRIP_STATS") == "1":
                disp_list = [(disp if disp is not None else (
                    1000 if (banner["active"] and len(p_ids) >= min_m) else 0))
                    for _name, p_ids, _gn in kw["jobs"]]
            else:
                disp_list = []
            row = _synthetic_row(jobs, vram=12.29, banner_iq=banner,
                                 dispatches=(disp_list[-1] if disp_list else None))
            row["iq_strip_dispatches_all"] = disp_list

            if ee.get("B70_MUSE_Q8P_NARROW_STATS") == "1" or ee.get("B70_MUSE_IQ_STRIP_STATS") == "1":
                nwk_env = int(ee.get("B70_MUSE_Q8P_NARROW_WK", "13"))
                nd_list = [0 if (mode == "lossless" or nwk_env not in (13, 26)) else 40
                           for _ in kw["jobs"]]
            else:
                nd_list = []
            row["q8p_narrow_dispatches"] = nd_list[-1] if nd_list else None
            row["q8p_narrow_dispatches_all"] = nd_list

            row["banner_iq_m16"] = {"iq_m16_fast": m16_flag}
            row["banner_gemm_v2"] = {"gemm_v2": int(ee.get("B70_MUSE_IQ_STRIP_GEMM_V2", "1"))}
            if ee.get("B70_MUSE_IQ_M16_STATS") == "1":
                default_m16 = (m16_disp if m16_disp is not None else
                               (96 if (m16_flag == 1 and kw.get("draft") is not None
                                       and mode in ("balanced", "speed")) else 0))
                md_list = [default_m16 for _ in kw["jobs"]]
            else:
                md_list = []
            row["iq_m16_dispatches"] = md_list[-1] if md_list else None
            row["iq_m16_dispatches_all"] = md_list

            row["banner_narrow"], row["banner_q4k"] = _banners_for_kw(kw)
            g_env = ee.get("B70_MUSE_DF2_GUMBEL")
            if g_env in ("0", "1"):
                row["banner_gumbel"] = "on" if g_env == "1" else "off"
                row["banner_gumbel_env"] = int(g_env)
            row["ready_spec"] = "dflash2" if kw.get("draft") is not None else "none"
            return _regate(row, kw)

        # Mock stats-line emission mirrors C++ report_iq_strip(): q8p_narrow_stats emitted when
        # EITHER IQ_STRIP_STATS or Q8P_NARROW_STATS is "1"; iq_m16_stats only for IQ_M16_STATS=1.
        with tempfile.TemporaryDirectory(prefix="muse_2at_mock_stats_txt_") as td_ms:
            lp_ms = Path(td_ms) / "mock_stats.log"
            cases_ms = [
                ({"B70_MUSE_IQ_STRIP_STATS": "1"}, (10, 12, None)),
                ({"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_M16_STATS": "1"}, (None, None, 33)),
                ({"B70_MUSE_Q8P_NARROW_STATS": "1"}, (None, 12, None)),
                ({"B70_MUSE_IQ_STRIP_STATS": "0", "B70_MUSE_Q8P_NARROW_STATS": "0",
                  "B70_MUSE_IQ_M16_STATS": "0"}, (None, None, None)),
                ({"B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_Q8P_NARROW_STATS": "1",
                  "B70_MUSE_IQ_M16_STATS": "1"}, (10, 12, 33)),
            ]
            for env_c, want_c in cases_ms:
                lp_ms.write_text(_mock_stats_log_lines(env_c, 10, 12, 33), encoding="utf-8")
                det_c = parse_log_details(lp_ms)
                got_c = (det_c["iq_strip_dispatches"], det_c["q8p_narrow_dispatches"], det_c["iq_m16_dispatches"])
                ck(got_c == want_c, f"mock stats lines env={env_c} -> {got_c} == {want_c}")

        _only_strip = _mock_stats_log_lines({"B70_MUSE_IQ_STRIP_STATS": "1"}, 10, 12, 33)
        ck("iq_strip_stats" in _only_strip and "q8p_narrow_stats" in _only_strip
           and "iq_m16_stats" not in _only_strip and _only_strip.count("\n") == 2,
           "mock helper emits iq_strip_stats + q8p_narrow_stats (no iq_m16_stats) when only IQ_STRIP_STATS=1")

        # _fake_serve_row m16 dispatch eligibility: Balanced/Speed DF2 only (draft != None, IQ_M16_FAST=1).
        ck(_fake_serve_row({"draft": Path("/tmp/d.gguf"), "mode": "balanced",
                            "env_extra": {"B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_M16_FAST": "1"},
                            "jobs": [("m", [1, 2], 8)]}, 100.0, lambda n, gn: [i + 1 for i in range(gn)])["iq_m16_dispatches"] == 96
           and _fake_serve_row({"draft": None, "mode": "balanced",
                                "env_extra": {"B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_M16_FAST": "1"},
                                "jobs": [("m", [1, 2], 8)]}, 100.0, lambda n, gn: [i + 1 for i in range(gn)])["iq_m16_dispatches"] == 0
           and _fake_serve_row({"draft": Path("/tmp/d.gguf"), "mode": "lossless",
                                "env_extra": {"B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_M16_FAST": "1"},
                                "jobs": [("m", [1, 2], 8)]}, 100.0, lambda n, gn: [i + 1 for i in range(gn)])["iq_m16_dispatches"] == 0,
           "_fake_serve_row emits m16 dispatches >0 only for Balanced DF2 (and 0 without draft or Lossless)")

        def _fake_prof_ok(**kw: Any) -> dict[str, Any]:
            ee = kw.get("env_extra", {})
            m16_val = 0 if int(ee.get("B70_MUSE_IQ_M16_FAST", "1")) == 0 else 96
            return {
                "gate_ok": True, "gate_errors": [], "prof_tag": kw.get("prof_tag", "muse_prefill"),
                "iq_m16_dispatches": m16_val, "iq_m16_dispatches_all": [m16_val],
                "prefill": {"n": len(kw["prompt_ids"]), "ms": 2000.0, "tok_s": 1230.5},
                "decode": {"n": kw["gen_n"], "ms": 200.0, "tok_s": 80.0},
                "prof_found": True, "prof": {"steps": 8, "tokens": len(kw["prompt_ids"]), "wall_ms_per_step": 180.0},
                "banner_iq": _fake_banner_for_env(ee),
                "banner_iq_m16": {"iq_m16_fast": int(ee.get("B70_MUSE_IQ_M16_FAST", "1"))},
                "banner_gemm_v2": {"gemm_v2": int(ee.get("B70_MUSE_IQ_STRIP_GEMM_V2", "1"))},
                "prof_buckets": {b: {"ms_per_step": 1.0, "launches_per_step": 1.0, "launches": 8, "gbps": 100.0}
                                 for b in PROF_BUCKETS_OF_INTEREST},
            }

        orig_run_serve = g_ns["run_serve_arm"]
        orig_run_prof = g_ns["run_oneshot_prof_arm"]
        orig_tokenize_jobs = g_ns["tokenize_jobs_prompts"]
        orig_long_ids = g_ns["long_prompt_ids"]
        orig_niah_ids = g_ns["niah_prompt_ids"]
        orig_decode = bms.decode_tokens
        bms.decode_tokens = lambda b, m, ids, env, eos=False: (  # type: ignore[assignment]
            "Implementation merges sorted intervals in linear time with clear units and checks.")

        fake_models_args = argparse.Namespace(
            binary=Path("/bin/true"), gsq_model=Path("/tmp/gsq.gguf"), q5_model=Path("/tmp/q5.gguf"),
            q4_model=Path("/tmp/q4.gguf"), drafter=Path("/tmp/draft.gguf"),
            ctx=8192, timeout=30.0, cursor="selftest-cursor",
        )
        mock_tok = {"code": [11, 12, 13], "math": [21, 22, 23], "prose": [31, 32, 33]}
        long_stub = {k: [500 + i for i in range(420)] for k in QUALITY_PROMPT_KEYS}
        try:
            g_ns["tokenize_jobs_prompts"] = lambda b, m: dict(mock_tok)
            prof_kwargs_seen: list[dict[str, Any]] = []

            def _prof_rec(**kw: Any) -> dict[str, Any]:
                prof_kwargs_seen.append(kw)
                return _fake_prof_ok(**kw)

            g_ns["run_oneshot_prof_arm"] = _prof_rec

            # (a) iq_m16_decode ABBA orchestration + gates.
            def _fake_m16_decode_serve(kw: dict[str, Any], mut: str | None = None) -> dict[str, Any]:
                lname = Path(kw["log_path"]).name
                fast = int(kw["env_extra"].get("B70_MUSE_IQ_M16_FAST", "1"))
                dec_map = {"A0": 50.0, "B0": 60.0, "B1": 62.0, "A1": 51.0}
                dec_tps = next((v for k, v in dec_map.items() if f"_{k}_" in lname), 50.0)
                r = _fake_serve_row(kw, 1000.0, lambda n, gn: [7000 + i for i in range(gn)], dec_tps=dec_tps)
                if mut == "b0_m16_zero" and "_B0_" in lname:
                    r["iq_m16_dispatches"] = 0
                    r["iq_m16_dispatches_all"] = [0] * len(r["jobs"])
                    _regate(r, kw)
                elif mut == "a0_m16_pos" and "_A0_" in lname:
                    r["iq_m16_dispatches"] = 5
                    r["iq_m16_dispatches_all"] = [5] * len(r["jobs"])
                    _regate(r, kw)
                elif mut == "missing_m16_stats" and "_B0_" in lname:
                    r["iq_m16_dispatches"] = None
                    r["iq_m16_dispatches_all"] = []
                    _regate(r, kw)
                elif mut == "m16_banner" and "_B0_" in lname:
                    r["banner_iq_m16"] = {"iq_m16_fast": 0}
                    _regate(r, kw)
                elif mut in ("rep_a", "rep_b") and lname in ("iq_m16_decode_abba_A1_m16_0.log",
                                                            "iq_m16_decode_abba_B1_m16_1.log"):
                    if (mut == "rep_a") == ("_A1_" in lname):
                        r["jobs"]["code"] = _synthetic_job([654321 + i for i in range(128)], 128,
                                                          prompt_ids=mock_tok["code"])
                        r["jobs"]["code"]["decode_tok_s"] = dec_tps
                elif mut == "narrow_b_zero" and "_B0_" in lname:
                    r["q8p_narrow_dispatches"] = 0
                    r["q8p_narrow_dispatches_all"] = [0] * len(r["jobs"])
                    _regate(r, kw)
                elif mut == "deg_b" and ("_B0_" in lname or "_B1_" in lname):
                    r["jobs"]["code"] = _synthetic_job([777] * 128, 128, prompt_ids=mock_tok["code"])
                    r["jobs"]["code"]["decode_tok_s"] = dec_tps
                elif mut == "div_b" and ("_B0_" in lname or "_B1_" in lname):
                    r["jobs"]["math"] = _synthetic_job(
                        [90000 + (i * 37) % 2000 for i in range(128)], 128, prompt_ids=mock_tok["math"])
                    r["jobs"]["math"]["decode_tok_s"] = dec_tps
                elif mut == "slow_b" and ("_B0_" in lname or "_B1_" in lname):
                    for j in r["jobs"].values():
                        j["decode_tok_s"] = 40.0
                elif mut == "vram_b" and "_B0_" in lname:
                    r["vram_gib"] = 12.79
                    _regate(r, kw)
                return r

            m16_envs_seen: list[dict[str, str]] = []

            def _m16_serve_rec(**kw: Any) -> dict[str, Any]:
                m16_envs_seen.append(dict(kw["env_extra"]))
                return _fake_m16_decode_serve(kw)

            g_ns["run_serve_arm"] = _m16_serve_rec
            with tempfile.TemporaryDirectory(prefix="muse_2at_orch_") as td:
                ld = Path(td)
                prof_kwargs_seen.clear()
                r_m16 = run_iq_m16_decode_section(fake_models_args, ld)
                ck(r_m16["pass"] and r_m16["summary"]["mean_a"] == 50.5 and r_m16["summary"]["mean_b"] == 61.0
                   and r_m16["summary"]["ratio"] is not None and r_m16["summary"]["ratio"] >= 1.0
                   and r_m16["speed_gate_mean_b_ge_a"] and r_m16["repeatability_ok"]
                   and r_m16["iq_m16_dispatch_gate_ok"] and r_m16["prof_m16_dispatch_gate_ok"]
                   and r_m16["quality_vs_control"]["pass"] and r_m16["vram_check"]["ok"]
                   and r_m16["vram_check"]["delta_gib"] == 0.0 and r_m16["vram_resolution_gib"] == 0.01
                   and r_m16["a_arms_iq_m16_dispatches"] == [0, 0]
                   and all(d > 0 for d in r_m16["b_arms_iq_m16_dispatches"])
                   and set(r_m16["quality_vs_control"]["per_prompt"]) == {"code", "math", "prose"}
                   and all({"prefix_agreement", "jaccard", "diverged"}
                           <= set(r_m16["quality_vs_control"]["per_prompt"][k]) for k in ("code", "math", "prose"))
                   and r_m16["prof_decode_tps_delta"]["ratio_1_vs_0"] is not None,
                   "iq_m16_decode happy path passes ABBA, m16/narrow dispatch, quality vs control, VRAM and prof")
                ck(all(e.get("B70_MUSE_IQ_M16_STATS") == "1" and e.get("B70_MUSE_IQ_STRIP_STATS") == "1"
                       and e.get("B70_MUSE_Q8P_NARROW_STATS") == "1" for e in m16_envs_seen)
                   and [e["B70_MUSE_IQ_M16_FAST"] for e in m16_envs_seen] == ["0", "1", "1", "0"],
                   "iq_m16_decode sets M16/NARROW/STRIP stats=1 and IQ_M16_FAST ABBA 0,1,1,0")
                ck(len(prof_kwargs_seen) == 2 and all(
                    kw.get("draft") == fake_models_args.drafter and kw.get("mode") == "balanced"
                    and kw.get("extra_args") == ["--spec", "15"] and kw.get("gen_n") in (16, 32)
                    and len(kw.get("prompt_ids") or []) < 256
                    and kw.get("prof_tag") == "muse_decode" and kw.get("require_prof") is False
                    and kw.get("expected_dispatches") == "zero"
                    and kw.get("expected_iq_m16_dispatches") == (
                        "positive" if kw["env_extra"]["B70_MUSE_IQ_M16_FAST"] == "1" else "zero")
                    for kw in prof_kwargs_seen),
                   "iq_m16_decode B70_PROF arms run short-prompt DF2 (--draft --spec 15) and parse muse_decode")

                for mut_m, subfield in (
                    ("b0_m16_zero", "iq_m16_dispatch_gate_ok"),
                    ("a0_m16_pos", "iq_m16_dispatch_gate_ok"),
                    ("missing_m16_stats", "iq_m16_dispatch_gate_ok"),
                    ("m16_banner", "pass"),
                    ("narrow_b_zero", "pass"),
                    ("deg_b", "pass"),
                    ("rep_a", "repeat_a0_a1_ok"),
                    ("rep_b", "repeat_b0_b1_ok"),
                    ("slow_b", "speed_gate_mean_b_ge_a"),
                    ("vram_b", "pass"),
                ):
                    g_ns["run_serve_arm"] = (lambda m: lambda **kw: _fake_m16_decode_serve(kw, m))(mut_m)
                    rm_bad = run_iq_m16_decode_section(fake_models_args, ld)
                    ck(not rm_bad["pass"] and not rm_bad[subfield],
                       f"iq_m16_decode fails closed on {mut_m} ({subfield}=False)")
                    if mut_m == "deg_b":
                        ck(not rm_bad["quality_vs_control"]["pass"] and rm_bad["repeatability_ok"],
                           "iq_m16_decode hard-gates degenerate candidate even with B repeatability intact")

                g_ns["run_serve_arm"] = (lambda m: lambda **kw: _fake_m16_decode_serve(kw, m))("div_b")
                r_div_b = run_iq_m16_decode_section(fake_models_args, ld)
                ck(r_div_b["pass"] and r_div_b["quality_vs_control"]["pass"]
                   and r_div_b["quality_vs_control"]["warnings"]
                   and r_div_b["quality_vs_control"]["per_prompt"]["math"]["diverged"],
                   "iq_m16_decode warns on benign cross-arm divergence without failing section")
                g_ns["run_serve_arm"] = _m16_serve_rec

                m16_calls: list[str] = []
                g_ns["run_serve_arm"] = lambda **kw: m16_calls.append("serve")  # type: ignore[assignment]
                try:
                    run_iq_m16_decode_section(argparse.Namespace(**{**vars(fake_models_args), "ctx": 130}), ld)
                    ck(False, "iq_m16_decode ctx < prompt+gen must raise")
                except ValueError:
                    ck(m16_calls == [], "iq_m16_decode checks context budget before any serve launch")
                g_ns["run_serve_arm"] = _m16_serve_rec

                def _prof_fail(**kw: Any) -> dict[str, Any]:
                    p = _fake_prof_ok(**kw)
                    p["gate_ok"] = False
                    return p
                g_ns["run_oneshot_prof_arm"] = _prof_fail
                ck(not run_iq_m16_decode_section(fake_models_args, ld)["pass"],
                   "iq_m16_decode fails when B70_PROF=1 arm gate fails")

                def _prof_b_m16_zero(**kw: Any) -> dict[str, Any]:
                    p = _fake_prof_ok(**kw)
                    if kw["env_extra"]["B70_MUSE_IQ_M16_FAST"] == "1":
                        p["iq_m16_dispatches"] = 0
                        p["iq_m16_dispatches_all"] = [0]
                    return p
                g_ns["run_oneshot_prof_arm"] = _prof_b_m16_zero
                r_pmz = run_iq_m16_decode_section(fake_models_args, ld)
                ck(not r_pmz["pass"] and not r_pmz["prof_m16_dispatch_gate_ok"],
                   "iq_m16_decode DF2 prof gate fails when m16_1 arm has zero m16 dispatches")
                g_ns["run_oneshot_prof_arm"] = _prof_rec

            # (b) iq_prefill ABBA GEMM_V2=0 vs 1 orchestration.
            def _run_fake_iq_prefill(kw: dict[str, Any], mut: str | None = None) -> dict[str, Any]:
                lname = Path(kw["log_path"]).name
                tps_map = {"A0": 2000.0, "B0": 2050.0, "B1": 2060.0, "A1": 2010.0}
                tps = next((v for k, v in tps_map.items() if f"_{k}_" in lname), 2000.0)
                r = _fake_serve_row(kw, tps, lambda name, gn: [42 + i for i in range(gn)])
                if mut == "b_rep" and "_B1_" in lname:
                    r["jobs"]["P2048"] = _synthetic_job([999] + [42 + i for i in range(1, 16)], 16,
                                                       prefill_tok_s=2060.0, prompt_ids=kw["jobs"][0][1])
                elif mut == "rb" and "_A1_" in lname:
                    r["jobs"]["P2048"] = _synthetic_job([888] + [42 + i for i in range(1, 16)], 16,
                                                       prefill_tok_s=2010.0, prompt_ids=kw["jobs"][0][1])
                elif mut == "vram" and "_B0_" in lname:
                    r["vram_gib"] = 12.79
                    _regate(r, kw)
                elif mut == "zero_strip" and "_B0_" in lname:
                    r["iq_strip_dispatches"] = 0
                    r["iq_strip_dispatches_all"] = [0]
                    _regate(r, kw)
                elif mut == "gemm_v2_banner" and "_B0_" in lname:
                    r["banner_gemm_v2"] = {"gemm_v2": 0}
                    _regate(r, kw)
                elif mut == "cross_arm" and ("_B0_" in lname or "_B1_" in lname):
                    r["jobs"]["P2048"] = _synthetic_job([4242 + i for i in range(16)], 16,
                                                       prefill_tok_s=2050.0, prompt_ids=kw["jobs"][0][1])
                return r

            pf_envs_seen: list[dict[str, str]] = []

            def _pf_serve_rec(mut: str | None = None):
                def _inner(**kw: Any) -> dict[str, Any]:
                    pf_envs_seen.append(dict(kw["env_extra"]))
                    return _run_fake_iq_prefill(kw, mut)
                return _inner

            pf_envs_seen.clear()
            g_ns["run_serve_arm"] = _pf_serve_rec()
            r_iq = run_iq_prefill_section(fake_models_args, ld)
            ck(r_iq["pass"] and r_iq["summary"]["mean_a"] == 2005.0 and r_iq["summary"]["mean_b"] == 2055.0
               and math.isclose(r_iq["gemm_v2_1_vs_gemm_v2_0_ratio"], 2055.0 / 2005.0, rel_tol=1e-5)
               and r_iq["gemm_v2_1_vs_wave2as_baseline_ratio"] == round(2055.0 / 2000.812, 6)
               and r_iq["wave2as_baseline_tok_s"] == 2000.812
               and r_iq["rb_equal"] and r_iq["b_rep_ok"] and r_iq["cross_arm_bit_exact_ok"]
               and r_iq["dispatches_positive_ok"]
               and r_iq["vram_check"]["ok"] and r_iq["vram_check"]["delta_gib"] == 0.0
               and set(r_iq["prof_2461_summary"]) == {"gemm_v2_0", "gemm_v2_1"}
               and set(r_iq["prof_2461_gemm4_delta"]) == set(PROF_BUCKETS_OF_INTEREST),
               "iq_prefill GEMM_V2=0 vs 1 ABBA, 2000.812 baseline ratio, VRAM/dispatch/repeatability and 4-GEMM prof delta")
            ck(all(e.get("B70_MUSE_IQ_STRIP_STATS") == "1" and e.get("B70_MUSE_IQ_M16_STATS") == "1"
                   for e in pf_envs_seen)
               and [e["B70_MUSE_IQ_STRIP_GEMM_V2"] for e in pf_envs_seen[:4]] == ["0", "1", "1", "0"],
               "iq_prefill sets STRIP_STATS=1 and M16_STATS=1 with GEMM_V2 ABBA 0,1,1,0")

            for mut_p, field_p in (
                ("b_rep", "b_rep_ok"), ("rb", "rb_equal"), ("vram", "vram_check"),
                ("zero_strip", "dispatches_positive_ok"), ("gemm_v2_banner", "pass"),
                ("cross_arm", "cross_arm_bit_exact_ok"),
            ):
                g_ns["run_serve_arm"] = _pf_serve_rec(mut_p)
                rp_bad = run_iq_prefill_section(fake_models_args, ld)
                val_bad = rp_bad[field_p]["ok"] if field_p == "vram_check" else rp_bad[field_p]
                ck(not rp_bad["pass"] and not val_bad, f"iq_prefill fails closed on {mut_p}")
                if mut_p == "cross_arm":
                    ck(rp_bad["rb_equal"] and rp_bad["b_rep_ok"] and rp_bad["cross_arm_bit_exact_errors"],
                       "iq_prefill cross-arm mismatch fails despite A and B self-repeatability passing")

            g_ns["run_serve_arm"] = _pf_serve_rec()
            g_ns["run_oneshot_prof_arm"] = _prof_fail
            ck(not run_iq_prefill_section(fake_models_args, ld)["pass"],
               "iq_prefill fails when 2461-token B70_PROF arm fails")
            g_ns["run_oneshot_prof_arm"] = _fake_prof_ok

            pf_calls: list[str] = []
            g_ns["run_serve_arm"] = lambda **kw: pf_calls.append("serve")  # type: ignore[assignment]
            try:
                run_iq_prefill_section(argparse.Namespace(**{**vars(fake_models_args), "ctx": 2050}), ld)
                ck(False, "iq_prefill ctx < 2048+16 must raise")
            except ValueError:
                ck(pf_calls == [], "iq_prefill checks context >= prompt_len+gen before any serve launch")

            # (c) quality section: >=256-token prompts + NIAH, legacy (0,0) vs w2at_default (1,1).
            niah_state = {"legacy_off": "good", "w2at_default": "good"}
            quality_envs_seen: list[dict[str, str]] = []

            def _fake_serve_quality(**kw: Any) -> dict[str, Any]:
                ee = kw["env_extra"]
                quality_envs_seen.append(dict(ee))
                legacy = ee.get("B70_MUSE_IQ_M16_FAST") == "0"

                def _gen_for(name: str, gn: int) -> list[int]:
                    if name == "niah":
                        base = 80000 if legacy else 90000
                        return [base + i for i in range(gn)]
                    return [(1000 + i if legacy else 1000 + i // 2) for i in range(gn)]
                return _fake_serve_row(kw, 1100.0, _gen_for)

            def _fake_decode_quality(b: str, m: str, ids: list[int], env: dict[str, str], eos: bool = False) -> str:
                if ids and ids[0] in (80000, 90000):
                    mode = niah_state["legacy_off"] if ids[0] == 80000 else niah_state["w2at_default"]
                    return f"Passcode: {NIAH_NEEDLE}\n" if mode == "good" else "Passcode: ARCANE-KEY-9999-WRONG\n"
                return ("Clean coherent explanation of intervals and arithmetic steps with examples and units.")

            g_ns["run_serve_arm"] = _fake_serve_quality
            g_ns["long_prompt_ids"] = lambda b, m, kind, min_tokens=256: list(long_stub[kind])
            niah_prompt_ids_calls: list[int] = []

            def _fake_niah_ids(b: Path, m: Path, min_tokens: int = NIAH_MIN_TOKENS,
                               needle: str = NIAH_NEEDLE) -> list[int]:
                niah_prompt_ids_calls.append(min_tokens)
                return [3000 + (i % 50) for i in range(max(min_tokens, 1100))]
            g_ns["niah_prompt_ids"] = _fake_niah_ids
            bms.decode_tokens = _fake_decode_quality  # type: ignore[assignment]
            quality_envs_seen.clear()
            r_q = run_quality_section(fake_models_args, ld)
            ck(r_q["pass"] and r_q["min_prompt_tokens"] >= 256 and len(r_q["warnings"]) == 3
               and all(v["diverged"] and v["pass"] for v in r_q["per_prompt"].values()),
               "quality warns on 3 cross-arm divergences while passing non-degeneracy on >=256 prompts")
            ck(r_q["niah"]["pass"] and r_q["niah"]["niah_pass_legacy_off"] and r_q["niah"]["niah_pass_w2at_default"]
               and niah_prompt_ids_calls == [NIAH_MIN_TOKENS] and r_q["niah"]["prompt_tokens"] >= NIAH_MIN_TOKENS,
               "quality live NIAH passes on both arms and requests >= NIAH_MIN_TOKENS")
            ck(all(e.get("B70_MUSE_IQ_STRIP_STATS") == "1" and e.get("B70_MUSE_IQ_M16_STATS") == "1"
                   for e in quality_envs_seen)
               and [(e["B70_MUSE_IQ_M16_FAST"], e["B70_MUSE_IQ_STRIP_GEMM_V2"]) for e in quality_envs_seen] ==
               [("0", "0"), ("1", "1"), ("0", "0"), ("1", "1")],
               "quality compares legacy (0,0) vs Wave-2AT defaults (1,1) with stats flags =1")

            niah_state["w2at_default"] = "bad"
            r_q_n1 = run_quality_section(fake_models_args, ld)
            ck(not r_q_n1["pass"] and not r_q_n1["niah"]["pass"] and not r_q_n1["niah"]["niah_pass_w2at_default"],
               "NIAH HARD FAIL when w2at_default misses needle")
            niah_state["w2at_default"] = "good"
            niah_state["legacy_off"] = "bad"
            ck(not run_quality_section(fake_models_args, ld)["pass"],
               "NIAH HARD FAIL when legacy_off misses needle")
            niah_state["legacy_off"] = "good"

            bms.decode_tokens = lambda b, m, ids, env, eos=False: (  # type: ignore[assignment]
                "\ufffd" * 10 if not (ids and ids[0] in (80000, 90000)) else f"{NIAH_NEEDLE}\n")
            ck(not run_quality_section(fake_models_args, ld)["pass"],
               "quality fails on U+FFFD degeneracy even when NIAH passes")
            bms.decode_tokens = _fake_decode_quality  # type: ignore[assignment]

            def _quality_bad_gv_banner(**kw: Any) -> dict[str, Any]:
                r = _fake_serve_quality(**kw)
                if kw["env_extra"].get("B70_MUSE_IQ_STRIP_GEMM_V2") == "1":
                    r["banner_gemm_v2"] = {"gemm_v2": 0}
                    _regate(r, kw)
                return r
            g_ns["run_serve_arm"] = _quality_bad_gv_banner
            ck(not run_quality_section(fake_models_args, ld)["pass"],
               "quality fails closed on Wave-2AT banner gemm_v2 mismatch")
            g_ns["run_serve_arm"] = _fake_serve_quality

            q_calls: list[str] = []
            g_ns["run_serve_arm"] = lambda **kw: q_calls.append("serve")  # type: ignore[assignment]
            try:
                run_quality_section(argparse.Namespace(**{**vars(fake_models_args), "ctx": 460}), ld)
                ck(False, "quality ctx < prompt+gen must raise")
            except ValueError:
                ck(q_calls == [], "quality context budget checked before any serve launch")
            g_ns["run_serve_arm"] = _fake_serve_quality

            # (d) ll_parity: Lossless exact SHA match + all dispatches == 0.
            ll_envs_seen: list[dict[str, str]] = []

            def _fake_ll_serve(kw: dict[str, Any], mutate: str | None = None) -> dict[str, Any]:
                ee = kw["env_extra"]
                ll_envs_seen.append(dict(ee))
                is_w2at = ee.get("B70_MUSE_IQ_M16_FAST") == "1"
                mutate_this = (mutate == "sha" and is_w2at)
                row = _fake_serve_row(kw, 900.0, lambda n, gn: list(range(900 if mutate_this else 700,
                                                                        (900 if mutate_this else 700) + gn)))
                if mutate == "active":
                    row["banner_iq"]["active"] = 1
                    _regate(row, kw)
                if mutate == "strip_disp":
                    row["iq_strip_dispatches"] = 5
                    row["iq_strip_dispatches_all"] = [5]
                    _regate(row, kw)
                if mutate == "m16_disp":
                    row["iq_m16_dispatches"] = 4
                    row["iq_m16_dispatches_all"] = [4]
                    _regate(row, kw)
                if mutate == "narrow_disp":
                    row["q8p_narrow_dispatches"] = 3
                    row["q8p_narrow_dispatches_all"] = [3]
                    _regate(row, kw)
                return row

            ll_envs_seen.clear()
            g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw)
            r_ll = run_ll_parity_section(fake_models_args, ld)
            ck(r_ll["pass"] and r_ll["sha256_exact_match"] and r_ll["active_values"] == [0, 0]
               and r_ll["dispatches_values"] == [0, 0] and r_ll["iq_m16_dispatches_values"] == [0, 0]
               and r_ll["q8p_narrow_dispatches_values"] == [0, 0],
               "ll_parity exact SHA match + all three dispatch counters 0 passes")
            ck([(e["B70_MUSE_IQ_M16_FAST"], e["B70_MUSE_IQ_STRIP_GEMM_V2"]) for e in ll_envs_seen] ==
               [("0", "0"), ("1", "1")]
               and all(e.get("B70_MUSE_IQ_STRIP_STATS") == "1" and e.get("B70_MUSE_IQ_M16_STATS") == "1"
                       for e in ll_envs_seen),
               "ll_parity launches (0,0) and (1,1) with stats enabled")
            for mut_l in ("sha", "active", "strip_disp", "m16_disp", "narrow_disp"):
                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw, mutate=mut_l)
                ck(not run_ll_parity_section(fake_models_args, ld)["pass"],
                   f"ll_parity fails closed on {mut_l}")
            g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw)

            # (e) golden section with mocked runner.
            def _fake_golden_serve(kw: dict[str, Any], bad_code: bool = False,
                                   bad_m16: bool = False) -> dict[str, Any]:
                draft = kw.get("draft")
                qkey = "UD-Q5_K_XL" if "q5" in str(kw["model"]) else "UD-Q4_K_XL"
                if draft is not None:
                    ids = [100 + i for i in range(128)]
                    jobs = {"math": _synthetic_job(ids, 128, sha12_override=EXPECTED_GOLDEN[qkey]["df2_ll_math_g128"])}
                else:
                    jobs = {}
                    for name, p_ids, gn in kw["jobs"]:
                        eos = name == "P4096_prose"
                        ids = [1111, 2222] if eos else [100 + i for i in range(gn)]
                        jobs[name] = _synthetic_job(ids, gn, eos=eos, sha12_override=EXPECTED_GOLDEN[qkey][name],
                                                    prompt_ids=p_ids)
                    if bad_code:
                        jobs["code"] = _synthetic_job([100 + i for i in range(256)], 256, sha12_override="000000000000")
                row = _synthetic_row(jobs, vram=22.63,
                                     banner_iq={"active": 0, "iq_strip_q8p": 1, "v2": 1,
                                                "chain_all": 1, "min_m": 256},
                                     dispatches=0)
                row["banner_narrow"] = narrow_banner(13, 0, 0)
                row["banner_q4k"] = q4k_banner(0, "off")
                row["banner_iq_m16"] = {"iq_m16_fast": 1}
                row["banner_gemm_v2"] = {"gemm_v2": 1}
                row["iq_strip_dispatches_all"] = [0] * len(jobs)
                row["q8p_narrow_dispatches"] = 0
                row["q8p_narrow_dispatches_all"] = [0] * len(jobs)
                row["iq_m16_dispatches"] = (1 if (bad_m16 and draft is not None) else 0)
                row["iq_m16_dispatches_all"] = [row["iq_m16_dispatches"]] * len(jobs)
                if draft is not None:
                    row["banner_gumbel"] = "on"
                    row["banner_gumbel_env"] = 1
                    row["ready_spec"] = "dflash2"
                return _regate(row, kw)

            g_ns["run_serve_arm"] = lambda **kw: _fake_golden_serve(kw)
            r_g = run_golden_section(fake_models_args, ld)
            ck(r_g["pass"] and r_g["models"]["UD-Q5_K_XL"]["shas_ok"] and r_g["models"]["UD-Q4_K_XL"]["pass"]
               and all(v["iq_m16_dispatches_zero"] and v["df2_parity"] for v in r_g["models"].values()),
               "golden UD-Q5/Q4 Lossless + DF2 parity + iq_m16_dispatches==0 passes")
            g_ns["run_serve_arm"] = lambda **kw: _fake_golden_serve(kw, bad_code=True)
            ck(not run_golden_section(fake_models_args, ld)["pass"], "golden fails on corrupted code SHA")
            g_ns["run_serve_arm"] = lambda **kw: _fake_golden_serve(kw, bad_m16=True)
            ck(not run_golden_section(fake_models_args, ld)["pass"],
               "golden fails when iq_m16_dispatches != 0")
            g_ns["run_serve_arm"] = lambda **kw: _fake_golden_serve(kw)

            golden_launch_calls: list[str] = []

            def _count_golden_launch(**kw: Any) -> dict[str, Any]:
                golden_launch_calls.append(str(kw.get("log_path")))
                return _fake_golden_serve(kw)
            g_ns["run_serve_arm"] = _count_golden_launch
            try:
                run_golden_section(argparse.Namespace(**{**vars(fake_models_args), "ctx": 4099}), ld)
                ck(False, "golden with ctx < prompt+gen must raise ValueError")
            except ValueError:
                ck(golden_launch_calls == [], "golden context budget checked before any serve launch")

            # (f) rollback checks: IQ_M16_FAST=0, GEMM_V2=0, NARROW_WK=0, CHAIN_ALL=0, IQ_STRIP_Q8P=0.
            g_ns["journal_faults_since_or_raise"] = lambda cur: []
            _FAULT_STATS["stderr_faults"] = 0
            p2048_ids = bms.unique_long(mock_tok["prose"], 2048, 2048)

            def _tokens_for_rb_env(ee: dict[str, str], job_name: str, gn: int) -> list[int]:
                m16 = int(ee.get("B70_MUSE_IQ_M16_FAST", "1"))
                gv = int(ee.get("B70_MUSE_IQ_STRIP_GEMM_V2", "1"))
                ca = int(ee.get("B70_MUSE_IQ_STRIP_CHAIN_ALL", "1"))
                base = (10000 + 31 * (1 - m16) + 17 * (1 - gv) + 100 * (1 - ca)
                        + sum(ord(c) for c in job_name) % 97)
                return [base + i for i in range(gn)]

            def _fake_rb_serve(kw: dict[str, Any], diff_kind: str | None = None) -> dict[str, Any]:
                ee = kw["env_extra"]
                lname = Path(kw["log_path"]).name
                base_gen = {name: _tokens_for_rb_env(ee, name, gn) for name, _p, gn in kw["jobs"]}

                def _gen_for(name: str, gn: int) -> list[int]:
                    gen = list(base_gen[name])
                    if diff_kind == "m16" and lname == "rollback_iq_m16_fast_0.log":
                        return [90000 + i for i in range(gn)]
                    if diff_kind == "gemm_v2" and lname == "rollback_gemm_v2_0.log":
                        return [91000 + i for i in range(gn)]
                    if diff_kind == "nw" and lname == "rollback_nw_0.log":
                        return [92000 + i for i in range(gn)]
                    if diff_kind == "ca" and lname == "rollback_chain_all_0.log":
                        return [93000 + i for i in range(gn)]
                    if diff_kind == "q8p" and lname == "rollback_q8p_0.log":
                        return [94000 + i for i in range(gn)]
                    return gen
                return _fake_serve_row(kw, 1000.0, _gen_for)

            fake_models_args_fresh = argparse.Namespace(**vars(fake_models_args))
            m16_a0_jobs = {k: _synthetic_job(_tokens_for_rb_env({"B70_MUSE_IQ_M16_FAST": "0"}, k, 128), 128,
                                            prompt_ids=mock_tok[k]) for k in QUALITY_PROMPT_KEYS}
            fake_models_args_fresh._iq_m16_decode_a_ref = (m16_a0_jobs, m16_a0_jobs, True)
            fake_models_args_fresh._iq_prefill_gemm_v2_0_ref = (
                {"P2048": _synthetic_job(_tokens_for_rb_env({"B70_MUSE_IQ_STRIP_GEMM_V2": "0"}, "P2048", 16), 16,
                                        prompt_ids=p2048_ids)},
                {"P2048": _synthetic_job(_tokens_for_rb_env({"B70_MUSE_IQ_STRIP_GEMM_V2": "0"}, "P2048", 16), 16,
                                        prompt_ids=p2048_ids)},
                True,
            )

            g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)
            r_rb = run_rollback_section(fake_models_args_fresh, ld)
            ck(r_rb["pass"] and set(r_rb["checks"]) == {
                "iq_m16_fast_0_rollback", "iq_strip_gemm_v2_0_rollback", "narrow_wk_0_rollback",
                "chain_all_0_rollback", "iq_strip_q8p_0_rollback",
            } and all(c["pass"] for c in r_rb["checks"].values())
               and r_rb["checks"]["iq_m16_fast_0_rollback"]["iq_m16_fast"] == 0
               and r_rb["checks"]["iq_m16_fast_0_rollback"]["iq_m16_dispatches"] == 0
               and r_rb["checks"]["iq_m16_fast_0_rollback"]["ref_source"] == "iq_m16_decode_A0_and_A1"
               and r_rb["checks"]["iq_strip_gemm_v2_0_rollback"]["gemm_v2"] == 0
               and r_rb["checks"]["iq_strip_gemm_v2_0_rollback"]["ref_source"] == "iq_prefill_GEMM_V2_0_A0_and_A1"
               and r_rb["checks"]["narrow_wk_0_rollback"]["narrow_wk"] == 0
               and r_rb["checks"]["chain_all_0_rollback"]["chain_all"] == 0
               and r_rb["checks"]["iq_strip_q8p_0_rollback"]["iq_strip_q8p"] == 0
               and r_rb["total_new_gpu_faults"] == 0 and r_rb["journal_faults"] == 0
               and r_rb["cumulative_stderr_faults"] == 0,
               "rollback passes all 5 rollback checks using cached refs and 0 faults")

            rb_alone_args = argparse.Namespace(
                **{k: v for k, v in vars(fake_models_args).items() if not k.startswith("_")})
            r_rb_alone = run_rollback_section(rb_alone_args, ld)
            ck(r_rb_alone["pass"]
               and r_rb_alone["checks"]["iq_m16_fast_0_rollback"]["ref_source"] == "matched_local_iq_m16_fast_0_ref"
               and r_rb_alone["checks"]["iq_strip_gemm_v2_0_rollback"]["ref_source"] == "matched_local_gemm_v2_0_ref",
               "standalone rollback runs matched local IQ_M16_FAST=0 and GEMM_V2=0 reference arms and passes")

            stale_args = argparse.Namespace(**vars(fake_models_args_fresh))
            stale_args._iq_prefill_gemm_v2_0_ref = (
                {"P2048": _synthetic_job([1] * 16, 16, prompt_ids=[999, 998])},
                {"P2048": _synthetic_job([1] * 16, 16, prompt_ids=[999, 998])}, True,
            )
            r_rb_stale = run_rollback_section(stale_args, ld)
            ck(r_rb_stale["pass"] and r_rb_stale["checks"]["iq_strip_gemm_v2_0_rollback"]["ref_source"]
               == "matched_local_gemm_v2_0_ref",
               "rollback ignores stale-prompt cached GEMM_V2=0 ref and uses local matched reference")

            stale_m16_jobs = {k: dict(v) for k, v in m16_a0_jobs.items()}
            stale_m16_jobs["math"] = dict(stale_m16_jobs["math"], prompt_sha256=sha_ids([888, 887]))
            stale_m16_args = argparse.Namespace(**vars(fake_models_args_fresh))
            stale_m16_args._iq_m16_decode_a_ref = (stale_m16_jobs, stale_m16_jobs, True)
            r_rb_stale_m = run_rollback_section(stale_m16_args, ld)
            ck(r_rb_stale_m["pass"] and r_rb_stale_m["checks"]["iq_m16_fast_0_rollback"]["ref_source"]
               == "matched_local_iq_m16_fast_0_ref",
               "rollback validates math/prose prompt_sha256 on cached m16 ref (rejects stale math prompt)")

            def _rb_banner_mut(kw: dict[str, Any], bad: str) -> dict[str, Any]:
                r = _fake_rb_serve(kw)
                lname = Path(kw["log_path"]).name
                if bad == "m16_banner1" and lname == "rollback_iq_m16_fast_0.log":
                    r["banner_iq_m16"] = {"iq_m16_fast": 1}
                elif bad == "gemm_v2_banner_missing" and lname == "rollback_gemm_v2_0.log":
                    r["banner_gemm_v2"] = None
                elif bad == "nw0_wk13" and lname == "rollback_nw_0.log":
                    r["banner_narrow"] = {**r["banner_narrow"], "narrow_wk": 13}
                elif bad == "ca0_chain_all1" and lname == "rollback_chain_all_0.log":
                    r["banner_iq"] = {**r["banner_iq"], "chain_all": 1}
                elif bad == "q8p0_active1" and lname == "rollback_q8p_0.log":
                    r["banner_iq"] = {**r["banner_iq"], "active": 1}
                elif bad == "nw0_m16_banner0" and lname == "rollback_nw_0.log":
                    r["banner_iq_m16"] = {"iq_m16_fast": 0}
                elif bad == "ca0_gemm_v2_0" and lname == "rollback_chain_all_0.log":
                    r["banner_gemm_v2"] = {"gemm_v2": 0}
                elif bad == "q8p0_gemm_v2_0" and lname == "rollback_q8p_0.log":
                    r["banner_gemm_v2"] = {"gemm_v2": 0}
                return _regate(r, kw)

            for bad_rb in ("m16_banner1", "gemm_v2_banner_missing", "nw0_wk13", "ca0_chain_all1", "q8p0_active1",
                           "nw0_m16_banner0", "ca0_gemm_v2_0", "q8p0_gemm_v2_0"):
                g_ns["run_serve_arm"] = (lambda b: lambda **kw: _rb_banner_mut(kw, b))(bad_rb)
                ck(not run_rollback_section(fake_models_args_fresh, ld)["pass"],
                   f"rollback fails closed on {bad_rb} banner regression")

            for diff_k, chk_k in (
                ("m16", "iq_m16_fast_0_rollback"),
                ("gemm_v2", "iq_strip_gemm_v2_0_rollback"),
                ("nw", "narrow_wk_0_rollback"),
                ("ca", "chain_all_0_rollback"),
                ("q8p", "iq_strip_q8p_0_rollback"),
            ):
                g_ns["run_serve_arm"] = (lambda d: lambda **kw: _fake_rb_serve(kw, d))(diff_k)
                r_d = run_rollback_section(fake_models_args_fresh, ld)
                ck(not r_d["pass"] and not r_d["checks"][chk_k]["pass"]
                   and not r_d["checks"][chk_k]["parity_vs_ref"],
                   f"rollback fails closed when {chk_k} tokens differ from reference")
            g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)

            rb_calls: list[str] = []
            g_ns["run_serve_arm"] = lambda **kw: rb_calls.append("serve")  # type: ignore[assignment]
            try:
                run_rollback_section(argparse.Namespace(**{**vars(fake_models_args_fresh), "ctx": 2060}), ld)
                ck(False, "rollback ctx < 2048+16 must raise ValueError")
            except ValueError:
                ck(rb_calls == [], "rollback context budget checked before any serve launch")

            g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)
            orig_jf_rb = g_ns["journal_faults_since_or_raise"]
            try:
                g_ns["journal_faults_since_or_raise"] = lambda cur: ["xe: Fault response: -EFAULT"]
                r_rb_f = run_rollback_section(fake_models_args_fresh, ld)
                ck(not r_rb_f["pass"] and r_rb_f["total_new_gpu_faults"] > 0 and not r_rb_f["faults_ok"],
                   "rollback fails closed when journal reports new GPU faults")
            finally:
                g_ns["journal_faults_since_or_raise"] = orig_jf_rb
        finally:
            g_ns["run_serve_arm"] = orig_run_serve
            g_ns["run_oneshot_prof_arm"] = orig_run_prof
            g_ns["tokenize_jobs_prompts"] = orig_tokenize_jobs
            g_ns["long_prompt_ids"] = orig_long_ids
            g_ns["niah_prompt_ids"] = orig_niah_ids
            bms.decode_tokens = orig_decode  # type: ignore[assignment]

        # ------------------------------------------------------------------
        # 11. Deadline write + DeadlineBenchServe lifecycle (local child procs, no GPU/journal)
        # ------------------------------------------------------------------
        orig_jf_since = g_ns["journal_faults_since_or_raise"]
        orig_health_hook = g_ns["check_idle_and_health"]
        g_ns["journal_faults_since_or_raise"] = lambda cur: []
        health_calls: list[str] = []
        try:
            g_ns["check_idle_and_health"] = lambda cur: health_calls.append(cur)

            rfd, wfd = os.pipe()
            try:
                os.set_blocking(wfd, False)
                filler = b"z" * 65536
                try:
                    while True:
                        os.write(wfd, filler)
                except BlockingIOError:
                    pass
                os.set_blocking(wfd, True)
                t_w = time.monotonic()
                try:
                    write_all_deadline(wfd, b"abc", time.monotonic() + 0.15)
                    ck(False, "full pipe write must time out")
                except TimeoutError:
                    ck(time.monotonic() - t_w < 2.0, "full pipe write raises TimeoutError at deadline")
            finally:
                os.close(rfd)
                os.close(wfd)

            with tempfile.TemporaryDirectory(prefix="muse_2at_close_") as td:
                lp_close = Path(td) / "close.log"
                lp_close.write_text("", encoding="utf-8")
                db = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_close, "st-cur",
                                        expected_kv="f16", expected_tp=1, close_timeout_s=0.4, skip_live_journal=True)
                proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                try:
                    db.proc = proc
                    t_c = time.monotonic()
                    rc_c = db.close()
                    ck(db.forced_termination and db.timed_out and proc.poll() is not None and rc_c is not None
                       and time.monotonic() - t_c < 8.0, "unresponsive worker force-terminated and reaped promptly")
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=5)
            ck(len(health_calls) >= 1, "close invoked check_idle_and_health after reaping")
        finally:
            g_ns["journal_faults_since_or_raise"] = orig_jf_since
            g_ns["check_idle_and_health"] = orig_health_hook

        # ------------------------------------------------------------------
        # 12. run_oneshot_prof_arm real evidence, unreaped_pid preservation & once-only stderr tally
        # ------------------------------------------------------------------
        class _FakeOneshotProc:
            def __init__(self, *, immediate_rc: int | None = 0, exc_once: BaseException | None = None,
                         term_timeout: bool = False, kill_timeout: bool = False) -> None:
                self.pid = 987654
                self.returncode = immediate_rc
                self._exc_once = exc_once
                self.term_timeout = term_timeout
                self.kill_timeout = kill_timeout
                self.terminated = False
                self.killed = False
                self.waits: list[float] = []

            def poll(self) -> int | None:
                if self._exc_once is not None:
                    exc, self._exc_once = self._exc_once, None
                    raise exc
                return self.returncode

            def terminate(self) -> None:
                self.terminated = True
                if not self.term_timeout:
                    self.returncode = -15

            def kill(self) -> None:
                self.killed = True
                if not self.kill_timeout:
                    self.returncode = -9

            def wait(self, timeout: float | None = None) -> int:
                self.waits.append(float(timeout or 0))
                if self.term_timeout and not self.killed:
                    raise subprocess.TimeoutExpired("b70_engine", timeout or 0)
                if self.kill_timeout:
                    raise subprocess.TimeoutExpired("b70_engine", timeout or 0)
                if self.returncode is None:
                    self.returncode = -9
                return self.returncode

        prof_err_base = (
            "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=1, q2k=1, min_m=256, active=1)\n"
            "[Muse] IQ m16: iq_m16_fast=1 (M=2..16, Balanced/Speed only, Lossless excluded)\n"
            "[Muse] IQ strip gemm: gemm_v2=1\n"
            "VRAM = 12.29 GiB\n[Muse] iq_strip_stats: dispatches=1425\n[Muse] iq_m16_stats: dispatches=0\n"
        )
        prof_ok_txt = prof_err_base + prof_fixture
        good_oneshot_out = (
            "PREFILL 2461 tok in 2000.00 ms (1230.5 tok/s)\n"
            "DECODE  1 tok in 5.00 ms (0.00 tok/s) [kv=f16, tp=1, slots=1, mtp=0, mode=balanced]\n"
            "TOKENS 424242\n"
        )
        pids_2461 = [1000 + (i % 97) for i in range(2461)]
        orig_popen = subprocess.Popen
        orig_idle_os = bms.check_idle
        orig_jf_12 = g_ns["journal_faults_since_or_raise"]
        popen_state: dict[str, Any] = {"procs": [], "proc_opts": {}, "cmds": []}

        def _fake_popen_oneshot(cmd: Any, **kw: Any) -> _FakeOneshotProc:
            p = _FakeOneshotProc(**popen_state["proc_opts"])
            popen_state["procs"].append(p)
            popen_state.setdefault("cmds", []).append(list(cmd))
            kw["stdout"].write(popen_state["out_bytes"])
            kw["stdout"].flush()
            kw["stderr"].write(popen_state["err_bytes"])
            kw["stderr"].flush()
            return p

        def _run_prof_fixture(out_s: str, err_s: str, gen_n: int = 1, **opts: Any) -> dict[str, Any]:
            popen_state["out_bytes"] = out_s.encode("utf-8")
            popen_state["err_bytes"] = err_s.encode("utf-8")
            popen_state["proc_opts"] = opts
            popen_state["procs"] = []
            return run_oneshot_prof_arm(
                binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192,
                env_extra={"B70_MUSE_IQ_STRIP_CHAIN_ALL": "1"}, prompt_ids=pids_2461, gen_n=gen_n,
                campaign_cursor="st-cur", stderr_path=prof_tmp / "oneshot.stderr.log",
                timeout_s=30.0, expected_banner=BANNER_CHAIN_1)

        with tempfile.TemporaryDirectory(prefix="muse_2at_oneshot_st_") as td12:
            prof_tmp = Path(td12)
            try:
                bms.check_idle = lambda: None  # type: ignore[assignment]
                g_ns["journal_faults_since_or_raise"] = lambda cur: []
                subprocess.Popen = _fake_popen_oneshot  # type: ignore[assignment]

                r1 = _run_prof_fixture(good_oneshot_out, prof_ok_txt)
                ck(r1["gate_ok"] is True and r1["prof_found"] is True and r1["iq_m16_dispatches"] == 0
                   and r1["banner_iq_m16"] == {"iq_m16_fast": 1} and r1["banner_gemm_v2"] == {"gemm_v2": 1}
                   and r1["jobs"]["P"]["gen_ids"] == [424242],
                   "run_oneshot_prof_arm passes on real PREFILL/DECODE/TOKENS + prof + m16/gemm_v2 banners")

                r2 = _run_prof_fixture(good_oneshot_out, prof_err_base)
                ck(not r2["gate_ok"] and r2["prof_found"] is False,
                   "one-shot gate fails when prof['found'] is False")
                no_stats_txt = "\n".join(ln for ln in prof_ok_txt.splitlines() if "iq_strip_stats:" not in ln) + "\n"
                ck(not _run_prof_fixture(good_oneshot_out, no_stats_txt)["gate_ok"],
                   "prof arm rejects missing iq_strip_stats record (expected_dispatch_records=1)")

                # Preserve unreaped_pid when run_oneshot_prof_arm raises.
                before_st = _FAULT_STATS["stderr_faults"]
                popen_state["out_bytes"] = b""
                popen_state["err_bytes"] = b"xe: Fault response: -EFAULT\n"
                popen_state["proc_opts"] = {"immediate_rc": None, "term_timeout": True, "kill_timeout": True}
                popen_state["procs"] = []
                buf_st_err = io.StringIO()
                try:
                    with contextlib.redirect_stderr(buf_st_err):
                        run_oneshot_prof_arm(
                            binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                            prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                            stderr_path=prof_tmp / "st.stderr.log", timeout_s=30.0)
                    ck(False, "unreapable live stderr fault must raise GpuFaultError")
                except GpuFaultError as exc_st:
                    ck(_FAULT_STATS["stderr_faults"] - before_st == 1
                       and getattr(exc_st, "unreaped_pid", None) == 987654
                       and "unreaped worker pid=987654" in buf_st_err.getvalue(),
                       "run_oneshot_prof_arm preserves unreaped_pid on raised exception and tallies stderr once")

                # DF2 B70_PROF one-shot: --draft --spec 15 + muse_decode buckets (tokens=0 in header).
                prof_dec_err = (
                    "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=1, q2k=1, min_m=256, active=1)\n"
                    "[Muse] IQ m16: iq_m16_fast=1\n[Muse] IQ strip gemm: gemm_v2=1\nVRAM = 12.29 GiB\n"
                    "[Muse] iq_strip_stats: dispatches=0\n[Muse] iq_m16_stats: dispatches=24\n"
                ) + prof_fixture.replace("muse_prefill", "muse_decode").replace("tokens=2461", "tokens=0")
                pids_df2 = [101, 102, 103, 104]
                out_df2 = (
                    "PREFILL 4 tok in 5.00 ms (800.0 tok/s)\n"
                    "DECODE 32 tok in 100.00 ms (320.0 tok/s)\n"
                    "TOKENS " + ",".join(str(5000 + i) for i in range(32)) + "\n"
                )

                def _run_df2_prof_fixture(err_s: str) -> dict[str, Any]:
                    popen_state["out_bytes"] = out_df2.encode("utf-8")
                    popen_state["err_bytes"] = err_s.encode("utf-8")
                    popen_state["proc_opts"] = {}
                    return run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), draft=Path("/tmp/draft.gguf"),
                        mode="balanced", ctx=8192, env_extra={"B70_MUSE_IQ_M16_FAST": "1"},
                        prompt_ids=pids_df2, gen_n=32, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "df2_prof.stderr.log", timeout_s=30.0,
                        expected_banner=BANNER_CHAIN_1, expected_dispatches="zero",
                        expected_iq_m16_fast=1, expected_gemm_v2=1,
                        expected_iq_m16_dispatches="positive",
                        extra_args=["--spec", "15"], prof_tag="muse_decode", require_prof=False)

                rd_df2 = _run_df2_prof_fixture(prof_dec_err)
                cmd_df2 = popen_state["cmds"][-1]
                ck(rd_df2["gate_ok"] is True and rd_df2["prof_tag"] == "muse_decode"
                   and rd_df2["prof_found"] is True
                   and (rd_df2["prof_buckets"]["gate_up"] or {}).get("ms_per_step") == 40.5
                   and "--draft" in cmd_df2 and str(Path("/tmp/draft.gguf")) in cmd_df2
                   and cmd_df2[cmd_df2.index("--spec") + 1] == "15"
                   and cmd_df2[cmd_df2.index("--mode") + 1] == "balanced",
                   f"run_oneshot_prof_arm DF2 mode runs --draft --spec 15 and parses muse_decode buckets: {rd_df2.get('gate_errors')}")

                rd_no_dec_prof = _run_df2_prof_fixture(prof_dec_err.split("\n[B70_PROF:")[0])
                ck(rd_no_dec_prof["gate_ok"] is True and rd_no_dec_prof["prof_found"] is False,
                   "DF2 prof with require_prof=False parses muse_decode buckets if emitted, tolerates absence")
                rd_m16_zero_prof = _run_df2_prof_fixture(
                    prof_dec_err.replace("iq_m16_stats: dispatches=24", "iq_m16_stats: dispatches=0"))
                ck(rd_m16_zero_prof["gate_ok"] is False,
                   "DF2 prof arm fails when candidate m16 dispatches == 0 (expected positive)")
            finally:
                subprocess.Popen = orig_popen  # type: ignore[assignment]
                bms.check_idle = orig_idle_os  # type: ignore[assignment]
                g_ns["journal_faults_since_or_raise"] = orig_jf_12
                _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer
    finally:
        bms.journal = orig_journal  # type: ignore[assignment]
        bms.journal_cursor = orig_jcur  # type: ignore[assignment]
        g_ns["journal_faults_since_or_raise"] = orig_jf_outer
        _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer
        os.environ.clear()
        os.environ.update(saved_env)

    print(f"SELF_TEST checks={checks} failures={failures}")
    return 0 if (failures == 0 and checks > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
