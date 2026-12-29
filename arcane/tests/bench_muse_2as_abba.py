#!/usr/bin/env python3
"""Wave-2AS Track B ABBA, DF2 decode, NIAH/quality, lossless parity, golden & rollback harness for Muse Glimmer 1.5.

Wave-2AS levers:
  B70_MUSE_Q8P_NARROW_WK=13     (default; 0|13|26) narrow Q8_0_P wk/wk+wv (width<=512, K>4096) K-split over 13/26 threads, AHEAD=true
  B70_MUSE_Q4K_RAW_FAST=0       (default; 1=opt-in) 0-ULP Lossless Q4kExactKernel on non-uniform Q4_K (4 tensors on GSQ, 0 on UD)
  B70_MUSE_Q4K_RAW_DPAS=0       (default; 0|1)   lossy FP16-activation DPAS for q4k_raw (Balanced/Speed only; ABBA 0 vs 1 non-regression)
  B70_MUSE_IQ_STRIP_CHAIN_ALL=1 (default)        Wave-2AR CHAIN_ALL Balanced prefill (Wave-2AR baseline 1969.113 tok/s P2048)

Banners verified (last banner wins, plus IQ strip banner/dispatch checks unchanged from Wave-2AR):
  [Muse] IQ strip: iq_strip_q8p=%d (v2=%d, p256=%d, chain_all=%d, q2k=%d, min_m=%d, active=%d, ...)
  [Muse] Q4K_raw permuted: q4k_raw_permuted=%zu, dpas_cfg=(on|off)
  [Muse] Q8P narrow: narrow_wk=%d, q4k_raw_fast=%d, q4k_raw_dpas=%d

Every serve arm is a fresh uncached single-card (--cards 0, ZE_AFFINITY_MASK=0) --serve worker, gated fail-closed on
rc == 0, 0 new journal/stderr GPU faults, VRAM <= 30.1 GiB, generation length (only explicitly allowlisted natural-EOS jobs,
e.g. allow_early_eos_jobs={"niah"}), expected IQ strip / narrow / q4k banners and iq_strip_stats dispatch counts.
Overall exit code is 0 ONLY when every requested section PASSes and TOTAL_NEW_GPU_FAULTS == 0.

Sections (default: all):
  iq_prefill     GSQ-RCO-IQ3_XXS P2048 Balanced ABBA CHAIN_ALL=0 vs 1 vs Wave-2AR 1969.113 baseline, V2_0 ref, plus
                 B70_PROF=1 2461-token runs (4 GEMMs + gate_up/UnpackKernel ms/step summary).
  gsq_decode_df2 (a) GSQ DF2 Balanced (--draft dflash-Q4_K_M) ABBA narrow_wk=0 vs cand (13/26);
                 (b) GSQ DF2 Lossless ABBA RAW_FAST=0 vs 1 (exact 0-ULP SHA match + plain prefix parity);
                 (c) GSQ P2048 Balanced DPAS=0 vs 1 and RAW_FAST=0 vs 1 prefill non-regression.
  quality        code/math/prose non-degeneracy + live >=1024-token NIAH (ARCANE-KEY-7391-DELTA) on legacy vs Wave-2AS defaults.
  ll_parity      GSQ Lossless 0-ULP (NARROW_WK=0 vs 13, RAW_FAST=0 default, active=0, disp=0, narrow_disp=0, exact SHA match).
  golden         UD-Q5_K_XL and UD-Q4_K_XL golden Lossless SHAs (plain + DF2) on the new defaults (q4k_raw_permuted=0).
  rollback       NARROW_WK=0, Q4K_RAW_FAST=0, IQ_STRIP_CHAIN_ALL=0, V2=0 and Q8P=0 rollback banners + parity.

CPU-only self-test (no GPU, journal or model access):
  python3 -B arcane/tests/bench_muse_2as_abba.py --self-test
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
WAVE2AR_CHAIN_ALL_BASELINE_TOK_S = 1969.113
GSQ_Q4K_RAW_PERMUTED_COUNT = 4
NIAH_NEEDLE = "ARCANE-KEY-7391-DELTA"
NIAH_MIN_TOKENS = 1024
NIAH_QUESTION = (
    "Question: What is the exact security passcode recorded in the maintenance log archive above? "
    "Output that exact passcode verbatim and nothing else."
)

ALL_SECTIONS = ("iq_prefill", "gsq_decode_df2", "quality", "ll_parity", "golden", "rollback")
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
    "B70_PROMPT_LOOKUP", "B70_PROF", "B70_PREFILL_CHUNK",
)

# engine.hpp prints VRAM=%.2f GiB: one last-digit step is 0.01 GiB (~10.7374 MiB).
VRAM_LOG_RESOLUTION_GIB = 0.01
VRAM_LOG_RESOLUTION_NOTE = (
    "VRAM log has 0.01 GiB (~10.74 MiB) resolution; delta_gib == 0.0 means no >=10.74 MiB jump "
    "was detected in the log text (sub-10.74 MiB changes are not resolved)"
)

# Strings that must be compiled into a Wave-2AS binary (Wave-2AR lacks B70_MUSE_Q8P_NARROW_WK / Q8P narrow banner strings).
WAVE2AS_BINARY_MARKERS = (
    b"B70_MUSE_IQ_STRIP_Q8P", b"B70_MUSE_IQ_STRIP_CHAIN_ALL",
    b"IQ strip:", b"iq_strip_q8p=", b"chain_all=",
    b"B70_MUSE_Q8P_NARROW_WK", b"[Muse] Q8P narrow:", b"narrow_wk=",
    b"q8p_narrow_stats:",
)

RE_GUMBEL_BANNER = re.compile(r"\[Muse\] df2_gumbel=(on|off)\s*\(([^)]*)\)")
RE_GUMBEL_ENV = re.compile(r"B70_MUSE_DF2_GUMBEL=(\d)")
RE_IQ_STRIP_BANNER = re.compile(r"\[Muse\] IQ strip:\s*iq_strip_q8p=(\d+)(?:\s*\(([^)]*)\))?")
RE_IQ_STRIP_STATS = re.compile(r"\[Muse\] iq_strip_stats:[^\n]*?\bdispatches=(\d+)")
RE_Q8P_NARROW_STATS = re.compile(r"\[Muse\] q8p_narrow_stats:[^\n]*?\bdispatches=(\d+)")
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
    r"ZE_RESULT_ERROR_DEVICE_LOST|UR_RESULT_ERROR_DEVICE_LOST|"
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


def binary_wave2as_marker_errors(blob: bytes) -> list[str]:
    """Return missing Wave-2AS markers (empty list iff binary carries narrow_wk + CHAIN_ALL strings)."""
    return [f"missing {m.decode('ascii')!r} string" for m in WAVE2AS_BINARY_MARKERS if m not in (blob or b"")]


def check_wave2as_binary(binary: Path | str) -> None:
    """Fail closed during live preflight if `binary` is not a Wave-2AS build (e.g. Wave-2AR binary)."""
    p = Path(binary)
    missing = binary_wave2as_marker_errors(p.read_bytes())
    if missing:
        raise RuntimeError(
            f"Binary {p} is not a Wave-2AS b70_engine ({'; '.join(missing)}); "
            "point --binary at the rebuilt Wave-2AS binary"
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
    return {
        "vram_gib": max(vram_vals) if vram_vals else None,
        "banner_iq": banner_iq,
        "banner_iq_strip": banner_iq["iq_strip_q8p"] if banner_iq else None,
        "banner_q4k": parse_q4k_raw_banner_text(txt),
        "banner_narrow": parse_q8p_narrow_banner_text(txt),
        "banner_gumbel": gb[-1][0] if gb else None,
        "banner_gumbel_env": g_env,
        "iq_strip_dispatches": iqs[-1] if iqs else None,
        "iq_strip_dispatches_all": iqs,
        "q8p_narrow_dispatches": qns[-1] if qns else None,
        "q8p_narrow_dispatches_all": qns,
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
        if expected_dispatches == "positive":
            d_ok = isinstance(disp, int) and not isinstance(disp, bool) and disp > 0
        elif expected_dispatches == "zero":
            d_ok = isinstance(disp, int) and not isinstance(disp, bool) and disp == 0
        elif isinstance(expected_dispatches, int) and not isinstance(expected_dispatches, bool):
            d_ok = isinstance(disp, int) and not isinstance(disp, bool) and disp == expected_dispatches
        else:
            raise ValueError(f"Invalid expected_dispatches {expected_dispatches!r}")
        if isinstance(d_all, list) and d_all:
            for d_item in d_all:
                if expected_dispatches == "positive" and not (isinstance(d_item, int) and not isinstance(d_item, bool) and d_item > 0):
                    d_ok = False
                elif expected_dispatches == "zero" and d_item != 0:
                    d_ok = False
        if not d_ok:
            errors.append(f"iq_strip dispatches={disp!r} (all={d_all!r}) inconsistent with expected {expected_dispatches!r}")

    if expected_dispatch_records is not None:
        if len(jobs) != expected_dispatch_records:
            errors.append(f"completed jobs={len(jobs)} != expected dispatch records {expected_dispatch_records}")
        if not isinstance(d_all, list) or len(d_all) != expected_dispatch_records:
            errors.append(
                f"iq_strip_stats record count={len(d_all) if isinstance(d_all, list) else None} "
                f"!= expected {expected_dispatch_records} (one per completed job)"
            )
        elif expected_dispatches == "positive" and not all(
                isinstance(d_item, int) and not isinstance(d_item, bool) and d_item > 0 for d_item in d_all):
            errors.append(f"per-job iq_strip_stats dispatches not all positive: {d_all!r}")

    if expected_narrow_dispatches is not None:
        ndisp = row.get("q8p_narrow_dispatches")
        nd_all = row.get("q8p_narrow_dispatches_all")
        if expected_narrow_dispatches == "positive":
            nd_ok = isinstance(ndisp, int) and not isinstance(ndisp, bool) and ndisp > 0
        elif expected_narrow_dispatches == "zero":
            nd_ok = isinstance(ndisp, int) and not isinstance(ndisp, bool) and ndisp == 0
        elif isinstance(expected_narrow_dispatches, int) and not isinstance(expected_narrow_dispatches, bool):
            nd_ok = isinstance(ndisp, int) and not isinstance(ndisp, bool) and ndisp == expected_narrow_dispatches
        else:
            raise ValueError(f"Invalid expected_narrow_dispatches {expected_narrow_dispatches!r}")
        if isinstance(nd_all, list) and nd_all:
            for nd_item in nd_all:
                if expected_narrow_dispatches == "positive" and not (
                        isinstance(nd_item, int) and not isinstance(nd_item, bool) and nd_item > 0):
                    nd_ok = False
                elif expected_narrow_dispatches == "zero" and nd_item != 0:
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
                raise CampaignAbortError(f"Unreaped worker pid={proc.pid} survived SIGKILL (refusing to discard handle)")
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
                  expected_narrow_dispatches: str | int | None = None) -> dict[str, Any]:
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
            "banner_gumbel": details["banner_gumbel"], "banner_gumbel_env": details["banner_gumbel_env"],
            "ready_spec": ready_spec_from_line(getattr(w, "ready", "") or ""),
            "iq_strip_dispatches": details["iq_strip_dispatches"],
            "iq_strip_dispatches_all": disp_all,
            "iq_strip_dispatches_total": (sum(disp_all) if disp_all else details["iq_strip_dispatches"]),
            "q8p_narrow_dispatches": details["q8p_narrow_dispatches"],
            "q8p_narrow_dispatches_all": details["q8p_narrow_dispatches_all"],
            "new_faults": journal_faults + stderr_faults, "journal_faults": journal_faults,
            "stderr_faults": stderr_faults, "oom": details["oom"],
            "timed_out": bool(w.timed_out or isinstance(caught, TimeoutError)),
            "forced_termination": bool(w.forced_termination),
            "close_poll_error": w.close_poll_error,
            "latched_fault": (str(w.latched_fault) if w.latched_fault is not None else None),
            "error": err, "close_error": close_err, "log_path": str(log_path),
        }
        row["gate_ok"], row["gate_errors"] = evaluate_arm_gate(
            row, expected_banner=expected_banner, expected_dispatches=expected_dispatches,
            expected_gen=expected_gen, allow_early_eos_jobs=allow_early_eos_jobs,
            expected_gumbel_flag=expected_gumbel_flag, expected_has_draft=(1 if draft is not None else 0),
            expected_dispatch_records=expected_dispatch_records,
            expected_narrow=expected_narrow, expected_q4k=expected_q4k,
            expected_narrow_dispatches=expected_narrow_dispatches,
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
    finally:
        _tally_stderr_once()


def run_oneshot_prof_arm(*, binary: Path, model: Path, ctx: int, env_extra: dict[str, str],
                         prompt_ids: list[int], gen_n: int, campaign_cursor: str,
                         stderr_path: Path, timeout_s: float,
                         expected_banner: dict[str, int] | None = None,
                         expected_dispatches: str | int | None = "positive") -> dict[str, Any]:
    """One-shot non-serve B70_PROF=1 run (`--tokens ... --gen ...`); saves full stdout/stderr logs."""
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
    cmd = [str(binary), "--model", str(model), "--ctx", str(ctx), "--kv", "f16", "--mode", "balanced",
           "--cards", "0", "--tokens", ",".join(str(x) for x in prompt_ids), "--gen", str(gen_n), "--temp", "0"]
    env = make_clean_env({"B70_PROF": "1", "B70_MUSE_IQ_STRIP_STATS": "1", **env_extra})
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
        prof = parse_prof_report(err_txt, "muse_prefill")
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
            "iq_strip_dispatches": details["iq_strip_dispatches"],
            "iq_strip_dispatches_all": disp_all,
            "iq_strip_dispatches_total": (sum(disp_all) if disp_all else details["iq_strip_dispatches"]),
            "prefill": pf_line, "decode": dec_line, "jobs": jobs_out,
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
        }
        g_ok, g_errs = evaluate_arm_gate(
            common_row, expected_banner=expected_banner, expected_dispatches=expected_dispatches,
            expected_gen=gen_n, expected_dispatch_records=1)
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
        if not prof.get("found"):
            g_errs.append("B70_PROF:muse_prefill report missing (prof['found'] is False)")
        steps = prof.get("steps")
        if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
            g_errs.append(f"prof steps={steps!r} must be positive int")
        if prof.get("tokens") != len(prompt_ids):
            g_errs.append(f"prof tokens={prof.get('tokens')!r} != prompt tokens {len(prompt_ids)}")
        null_buckets = [k for k, v in prof_buckets.items() if v is None]
        if null_buckets:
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
BANNER_V2_0 = {"iq_strip_q8p": 1, "v2": 0, "p256": 0, "chain_all": 0, "q2k": 0, "min_m": 256, "active": 1}
BANNER_Q8P_0 = {"iq_strip_q8p": 0, "v2": 1, "p256": 1, "chain_all": 0, "q2k": 1, "min_m": 256, "active": 0}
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
        "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
    }

    rows: list[dict[str, Any]] = []
    for label, chain_all in zip(ABBA_LABELS, ABBA_SEQ):
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, "B70_MUSE_IQ_STRIP_CHAIN_ALL": chain_all}, extra_args=["--temp", "0"],
            jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"iq_prefill_abba_{label}_chain_all_{chain_all}.log", timeout_s=args.timeout,
            expected_banner=(BANNER_CHAIN_0 if chain_all == "0" else BANNER_CHAIN_1),
            expected_dispatches="positive", expected_dispatch_records=len(jobs),
            expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K)
        r["abba_label"] = label
        r["arithmetic"] = "wave2ar_chain_all" if chain_all == "1" else "wave2aq_hybrid_b_chain0"
        rows.append(r)
        print(f"[iq_prefill] {label} CHAIN_ALL={chain_all} gate_ok={r['gate_ok']} banner={r.get('banner_iq')} "
              f"pf_tok_s={r['jobs'].get('P2048', {}).get('prefill_tok_s')} vram={r.get('vram_gib')}", flush=True)

    pf_vals = [(r["jobs"].get("P2048") or {}).get("prefill_tok_s") for r in rows]
    summary = _abba_or_none(pf_vals)
    vals_ok = summary["mean_a"] is not None
    mean_a, mean_b = summary["mean_a"], summary["mean_b"]
    speed_gate = bool(vals_ok and mean_b is not None and mean_a is not None and mean_b > mean_a)

    vr = _mean_vram([rows[0], rows[3]], [rows[1], rows[2]])
    all_disp = [r.get("iq_strip_dispatches") for r in rows]
    disp_pos_all = all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in all_disp)
    rb_ok, rb_info = check_rb_equal(rows[0]["jobs"], rows[3]["jobs"], ("P2048",), tol_tokens=0)
    b_rep_ok, b_rep_info = check_rb_equal(rows[1]["jobs"], rows[2]["jobs"], ("P2048",), tol_tokens=0)
    args._iq_prefill_a_ref = (rows[0]["jobs"], rows[3]["jobs"], bool(rows[0]["gate_ok"] and rows[3]["gate_ok"]))

    v2_0_env = {
        "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
        "B70_MUSE_IQ_STRIP_V2": "0", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "0",
    }
    v2_0_ref = run_serve_arm(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=v2_0_env, extra_args=["--temp", "0"], jobs=jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "iq_prefill_v2_0_ref.log", timeout_s=args.timeout,
        expected_banner=BANNER_V2_0, expected_dispatches="positive", expected_dispatch_records=len(jobs),
        expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K)
    args._iq_prefill_v2_0_ref = (v2_0_ref["jobs"], bool(v2_0_ref["gate_ok"]))
    v2_0_pf = (v2_0_ref["jobs"].get("P2048") or {}).get("prefill_tok_s")
    print(f"[iq_prefill] V2_0 ref gate_ok={v2_0_ref['gate_ok']} pf_tok_s={v2_0_pf}", flush=True)

    prof_runs: dict[str, Any] = {}
    prof_summary: dict[str, Any] = {}
    for tag, chain_all, exp_b in (("chain_all_0", "0", BANNER_CHAIN_0), ("chain_all_1", "1", BANNER_CHAIN_1)):
        pr = run_oneshot_prof_arm(
            binary=binary, model=model, ctx=args.ctx,
            env_extra={"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": chain_all},
            prompt_ids=p2461, gen_n=1, campaign_cursor=args.cursor,
            stderr_path=log_dir / f"iq_prefill_prof_2461_{tag}.stderr.log",
            timeout_s=args.timeout, expected_banner=exp_b, expected_dispatches="positive")
        pr["prefill_tok_s"] = pr["prefill"]["tok_s"] if pr.get("prefill") else None
        prof_runs[tag] = pr
        b = pr.get("prof_buckets") or {}
        unpack_rows = {k: v["ms_per_step"] for k, v in (pr.get("prof_all_ms_per_step") or {}).items() if "unpack" in k.lower()}
        prof_summary[tag] = {
            "gate_ok": pr["gate_ok"], "prefill_tok_s": pr["prefill_tok_s"],
            "prof_buckets": pr["prof_buckets"],
            "gemm4_ms_per_step": {k: (b[k] or {}).get("ms_per_step") if b.get(k) is not None else None for k in PROF_BUCKETS_OF_INTEREST},
            "gate_up_ms_per_step_incl_unpack": (b.get("gate_up") or {}).get("ms_per_step"),
            "explicit_unpack_ms_per_step": unpack_rows or None,
            "unpack_attribution_note": "B70_PROF attributes UnpackKernel time to its enclosing GEMM scope (gate_up/down/qkv_gate/wo); explicit unpack buckets reported when present",
        }
        print(f"[iq_prefill] PROF {tag} gate_ok={pr['gate_ok']} pf_tok_s={pr.get('prefill_tok_s')} "
              f"buckets_present={[k for k, v in pr['prof_buckets'].items() if v is not None]}", flush=True)

    base_tps = WAVE2AR_CHAIN_ALL_BASELINE_TOK_S
    vs_w2ar = (round(mean_b / base_tps, 6) if mean_b is not None else None)
    ok = (all(r["gate_ok"] for r in rows) and speed_gate and vr["ok"] and disp_pos_all
          and rb_ok and b_rep_ok and v2_0_ref["gate_ok"]
          and all(pr["gate_ok"] for pr in prof_runs.values()))
    return {
        "pass": bool(ok),
        "arithmetic": "balanced_abba(chain_all_0_wave2aq_hybrid_b vs chain_all_1_wave2ar; also reported vs Wave-2AR 1969.113 baseline)",
        "wave2ar_chain_all_baseline_tok_s": base_tps,
        "chain_all_1_vs_wave2ar_baseline_ratio": vs_w2ar,
        "abba_order": list(ABBA_SEQ), "abba_labels": list(ABBA_LABELS),
        "summary": summary, "speedup": summary.get("speedup"), "gain_pct": summary.get("gain_pct"),
        "speed_gate_mean_b_gt_a": speed_gate,
        "vram_check": vr, "vram_resolution_gib": VRAM_LOG_RESOLUTION_GIB,
        "dispatches_positive_ok": disp_pos_all,
        "rb_equal": rb_ok, "rb_equal_info": rb_info, "b_rep_ok": b_rep_ok, "b_rep_info": b_rep_info,
        "v2_0_ref": {"gate_ok": v2_0_ref["gate_ok"], "prefill_tok_s": v2_0_pf, "run": strip_jobs(v2_0_ref)},
        "prof_2461_summary": prof_summary,
        "prof_2461": prof_runs,
        "runs": [strip_jobs(r) for r in rows],
    }


def run_gsq_decode_df2_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    drafter = Path(args.drafter)
    cand_wk = int(getattr(args, "narrow_wk_cand", "13"))
    if cand_wk not in (13, 26):
        raise ValueError(f"narrow_wk_cand must be 13 or 26, got {cand_wk}")

    tok = tokenize_jobs_prompts(binary, model)
    bal_keys = ("code", "math", "prose")
    bal_jobs = [(k, tok[k], 128) for k in bal_keys]
    math_jobs = [("math", tok["math"], 128)]
    p2048_jobs = [("P2048", bms.unique_long(tok["prose"], 2048, 2048), 8)]
    ctx_errs = context_budget_errors(args.ctx, bal_jobs + p2048_jobs)
    if ctx_errs:
        raise ValueError(f"gsq_decode_df2 context budget exceeded before launch: {'; '.join(ctx_errs)}")

    bal_rows: list[dict[str, Any]] = []
    for label, seq_arm in zip(ABBA_LABELS, ABBA_SEQ):
        wk_val = 0 if seq_arm == "0" else cand_wk
        r = run_serve_arm(
            binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={"B70_MUSE_Q8P_NARROW_WK": str(wk_val),
                       "B70_MUSE_Q4K_RAW_DPAS": "0",
                       "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_STRIP_STATS": "1"},
            extra_args=["--temp", "0", "--spec", "15"], jobs=bal_jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"gsq_df2_bal_narrow_wk_{label}_wk{wk_val}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1, expected_dispatches="zero",
            expected_narrow=narrow_banner(wk_val, 0, 0), expected_q4k=GSQ_DEFAULT_Q4K,
            expected_narrow_dispatches=("positive" if wk_val != 0 else "zero"))
        r["narrow_wk"] = wk_val
        r["abba_label"] = label
        bal_rows.append(r)
        print(f"[gsq_decode_df2] DF2 Bal {label} NARROW_WK={wk_val} gate_ok={r['gate_ok']} "
              f"dec_tok_s={ {k: (r['jobs'].get(k) or {}).get('decode_tok_s') for k in bal_keys} }", flush=True)
    bal_vals = [_mean_job_metric(r["jobs"], bal_keys, "decode_tok_s") for r in bal_rows]
    bal_sum = _abba_or_none(bal_vals)
    bal_vr = _mean_vram([bal_rows[0], bal_rows[3]], [bal_rows[1], bal_rows[2]])
    bal_a_rb_ok, bal_a_rb_errs = check_token_parity(bal_rows[0]["jobs"], bal_rows[3]["jobs"])
    bal_b_rb_ok, bal_b_rb_errs = check_token_parity(bal_rows[1]["jobs"], bal_rows[2]["jobs"])
    bal_ok = bool(all(r["gate_ok"] for r in bal_rows) and bal_sum["ratio"] is not None and bal_vr["ok"]
                  and bal_a_rb_ok and bal_b_rb_ok)
    df2_bal_res = {
        "pass": bal_ok, "a_wk": 0, "b_wk": cand_wk, "gen_per_job": 128,
        "summary": bal_sum, "speedup": bal_sum.get("speedup"), "gain_pct": bal_sum.get("gain_pct"),
        "mean_decode_tok_s_a0_b0_b1_a1": bal_vals, "vram_check": bal_vr,
        "repeatability_ok": bool(bal_a_rb_ok and bal_b_rb_ok),
        "repeat_a0_a1_ok": bal_a_rb_ok, "repeat_a0_a1_errors": bal_a_rb_errs,
        "repeat_b0_b1_ok": bal_b_rb_ok, "repeat_b0_b1_errors": bal_b_rb_errs,
        "runs": [strip_jobs(r) for r in bal_rows],
    }

    ll_rows: list[dict[str, Any]] = []
    for label, seq_arm in zip(ABBA_LABELS, ABBA_SEQ):
        fast = int(seq_arm)
        r = run_serve_arm(
            binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode="lossless", cards="0",
            env_extra={"B70_MUSE_Q4K_RAW_FAST": str(fast), "B70_MUSE_Q4K_RAW_DPAS": "0",
                       "B70_MUSE_Q8P_NARROW_WK": "0", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                       "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_DF2_GUMBEL": "1"},
            extra_args=["--temp", "0", "--spec", "15"], jobs=math_jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"gsq_df2_ll_rawfast_{label}_fast{fast}.log", timeout_s=args.timeout,
            expected_banner=BANNER_LLMODE, expected_dispatches="zero", expected_dispatch_records=len(math_jobs),
            expected_gumbel_flag="1", expected_narrow=narrow_banner(0, fast, 0),
            expected_q4k=q4k_banner(GSQ_Q4K_RAW_PERMUTED_COUNT * fast, "off"),
            expected_narrow_dispatches="zero")
        ll_rows.append(r)
        print(f"[gsq_decode_df2] DF2 LL {label} RAW_FAST={fast} gate_ok={r['gate_ok']} "
              f"dec_tok_s={(r['jobs'].get('math') or {}).get('decode_tok_s')} sha12={(r['jobs'].get('math') or {}).get('sha12')}", flush=True)
    ll_ref_jobs = ll_rows[0]["jobs"]
    ll_exact_pairs = [check_token_parity(r["jobs"], ll_ref_jobs) for r in ll_rows]
    ll_exact = bool(all(ok for ok, _ in ll_exact_pairs))
    ll_par_errs = [e for _, errs in ll_exact_pairs for e in errs]
    ll_sum = _abba_or_none([(r["jobs"].get("math") or {}).get("decode_tok_s") for r in ll_rows])
    ll_vr = _mean_vram([ll_rows[0], ll_rows[3]], [ll_rows[1], ll_rows[2]])

    plain_ll = run_serve_arm(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="lossless", cards="0",
        env_extra={"B70_MUSE_Q4K_RAW_FAST": "1", "B70_MUSE_Q4K_RAW_DPAS": "0", "B70_MUSE_Q8P_NARROW_WK": "0",
                   "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_STRIP_STATS": "1"},
        extra_args=["--temp", "0"], jobs=math_jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "gsq_df2_ll_plain_ref.log", timeout_s=args.timeout,
        expected_banner=BANNER_LLMODE, expected_dispatches="zero", expected_dispatch_records=len(math_jobs),
        expected_narrow=narrow_banner(0, 1, 0), expected_q4k=q4k_banner(GSQ_Q4K_RAW_PERMUTED_COUNT, "off"),
        expected_narrow_dispatches="zero")
    p_g, p_b = plain_ll["jobs"].get("math") or {}, ll_rows[0]["jobs"].get("math") or {}
    df2_par_ok = bool(p_g.get("gen_ids") and p_b.get("gen_ids")
                      and list(p_b["gen_ids"]) == list(p_g["gen_ids"])[:len(p_b["gen_ids"])])
    df2_ll_ok = bool(all(r["gate_ok"] for r in ll_rows) and plain_ll["gate_ok"]
                     and ll_exact and df2_par_ok and ll_sum["ratio"] is not None and ll_vr["ok"])
    df2_ll_res = {
        "pass": df2_ll_ok, "sha256_exact_match": ll_exact, "parity_errors": ll_par_errs,
        "df2_plain_prefix_parity": df2_par_ok, "plain_ref_gate_ok": plain_ll["gate_ok"],
        "summary": ll_sum, "speedup": ll_sum.get("speedup"), "gain_pct": ll_sum.get("gain_pct"),
        "vram_check": ll_vr,
        "runs": [strip_jobs(r) for r in ll_rows], "plain_ref": strip_jobs(plain_ll),
    }

    def _p2048_abba(kind: str) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for label, seq_arm in zip(ABBA_LABELS, ABBA_SEQ):
            if kind == "dpas":
                dpas, fast = int(seq_arm), 1
            else:
                dpas, fast = 0, int(seq_arm)
            r = run_serve_arm(
                binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
                env_extra={"B70_MUSE_Q4K_RAW_FAST": str(fast), "B70_MUSE_Q4K_RAW_DPAS": str(dpas),
                           "B70_MUSE_Q8P_NARROW_WK": "0", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                           "B70_MUSE_IQ_STRIP_STATS": "1"},
                extra_args=["--temp", "0"], jobs=p2048_jobs, campaign_cursor=args.cursor,
                log_path=log_dir / f"gsq_p2048_{kind}_{label}.log", timeout_s=args.timeout,
                expected_banner=BANNER_CHAIN_1, expected_dispatches="positive",
                expected_dispatch_records=len(p2048_jobs),
                expected_narrow=narrow_banner(0, fast, dpas),
                expected_q4k=q4k_banner(GSQ_Q4K_RAW_PERMUTED_COUNT * fast, "on" if dpas == 1 else "off"))
            rows.append(r)
        vals = [(r["jobs"].get("P2048") or {}).get("prefill_tok_s") for r in rows]
        s = _abba_or_none(vals)
        vr = _mean_vram([rows[0], rows[3]], [rows[1], rows[2]])
        nonreg = bool(s["ratio"] is not None and s["ratio"] >= 0.98)
        ok = bool(all(r["gate_ok"] for r in rows) and vr["ok"] and nonreg)
        print(f"[gsq_decode_df2] P2048 {kind} pass={ok} ratio={s.get('ratio')} pf_a={s.get('mean_a')} pf_b={s.get('mean_b')}", flush=True)
        return {
            "pass": ok, "nonreg_threshold": 0.98, "nonreg_ok": nonreg, "summary": s,
            "prefill_tok_s_a0_b0_b1_a1": vals, "vram_check": vr, "runs": [strip_jobs(r) for r in rows],
        }

    p_dpas = _p2048_abba("dpas")
    p_fast = _p2048_abba("raw_fast")
    overall = bool(bal_ok and df2_ll_ok and p_dpas["pass"] and p_fast["pass"])
    return {
        "pass": overall,
        "df2_bal_narrow_wk": df2_bal_res,
        "df2_ll_raw_fast": df2_ll_res,
        "p2048_dpas_abba": p_dpas,
        "p2048_raw_fast_abba": p_fast,
    }


def run_quality_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    prompt_ids = {k: long_prompt_ids(binary, model, k, min_tokens=300) for k in QUALITY_PROMPT_KEYS}
    for k, ids in prompt_ids.items():
        if len(ids) < 300:
            raise RuntimeError(f"quality {k} prompt has {len(ids)} < 300 tokens")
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
        ("legacy_off", {"B70_MUSE_Q8P_NARROW_WK": "0", "B70_MUSE_Q4K_RAW_FAST": "0", "B70_MUSE_Q4K_RAW_DPAS": "0",
                        "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_STRIP_STATS": "1"},
         narrow_banner(0, 0, 0), q4k_banner(0, "off")),
        ("w2as_default", {"B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_STRIP_STATS": "1"},
         GSQ_DEFAULT_NARROW, GSQ_DEFAULT_Q4K),
    ]

    arms: dict[str, dict[str, Any]] = {}
    for tag, env, exp_n, exp_q in arm_cfgs:
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra=dict(env), extra_args=["--temp", "0"], jobs=jobs_a, campaign_cursor=args.cursor,
            log_path=log_dir / f"quality_{tag}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1, expected_dispatches="positive", allow_early_eos_jobs=early_eos,
            expected_dispatch_records=len(jobs_a), expected_narrow=exp_n, expected_q4k=exp_q)
        for _name, j in r["jobs"].items():
            txt = bms.decode_tokens(str(binary), str(model), j["gen_ids"], make_clean_env(), eos=j["eos"])
            j["text"] = txt
            j["text_sha256"] = sha_text(txt)
        arms[tag] = r
        print(f"[quality] {tag} gate_ok={r['gate_ok']} shas={ {k: v['sha12'] for k, v in r['jobs'].items()} }", flush=True)

    per_prompt: dict[str, Any] = {}
    warnings: list[str] = []
    quality_a_ok = arms["legacy_off"]["gate_ok"] and arms["w2as_default"]["gate_ok"]
    for k in QUALITY_PROMPT_KEYS:
        ja = arms["legacy_off"]["jobs"].get(k)
        jb = arms["w2as_default"]["jobs"].get(k)
        if ja is None or jb is None:
            per_prompt[k] = {"pass": False, "error": "missing job output"}
            quality_a_ok = False
            continue
        cmp_res = compare_quality_outputs(ja, ja.get("text", ""), jb, jb.get("text", ""),
                                          label_a="legacy_off", label_b="w2as_default")
        per_prompt[k] = cmp_res
        if cmp_res["warning"]:
            warnings.append(f"{k}: {cmp_res['warning']}")
        quality_a_ok = quality_a_ok and cmp_res["pass"]
        print(f"[quality] {k} pass={cmp_res['pass']} diverged={cmp_res['diverged']} "
              f"prefix_agr={cmp_res['prefix_agr']} jaccard={cmp_res['jaccard']}", flush=True)

    niah_arms: dict[str, dict[str, Any]] = {}
    niah_evals: dict[str, dict[str, Any]] = {}
    for tag, env, exp_n, exp_q in arm_cfgs:
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra=dict(env), extra_args=["--temp", "0"], jobs=niah_jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"niah_{tag}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1, expected_dispatches="positive", allow_early_eos_jobs={"niah"},
            expected_dispatch_records=len(niah_jobs), expected_narrow=exp_n, expected_q4k=exp_q)
        j = r["jobs"].get("niah") or {}
        txt = (bms.decode_tokens(str(binary), str(model), j["gen_ids"], make_clean_env(), eos=j.get("eos", False))
               if j.get("gen_ids") else "")
        niah_arms[tag] = r
        ev = evaluate_niah_output(txt, NIAH_NEEDLE)
        ev["gen_sha256"] = j.get("sha256")
        ev["gate_ok"] = r["gate_ok"]
        niah_evals[tag] = ev
        print(f"[quality] NIAH {tag} gate_ok={r['gate_ok']} niah_pass={ev['niah_pass']} needle={NIAH_NEEDLE!r}", flush=True)

    niah_pass = bool(niah_arms["legacy_off"]["gate_ok"] and niah_arms["w2as_default"]["gate_ok"]
                     and niah_evals["legacy_off"]["niah_pass"] and niah_evals["w2as_default"]["niah_pass"])

    return {
        "pass": bool(quality_a_ok and niah_pass),
        "arithmetic": "balanced_greedy_temp0 (legacy narrow0+rawfast0 vs Wave-2AS defaults narrow13+rawfast0; divergence warned, degeneracy/NIAH hard-gated)",
        "min_prompt_tokens": min(len(v) for v in prompt_ids.values()),
        "prompt_tokens": {k: len(v) for k, v in prompt_ids.items()},
        "warnings": warnings, "per_prompt": per_prompt,
        "niah": {
            "pass": niah_pass, "niah_pass_legacy_off": niah_evals["legacy_off"]["niah_pass"],
            "niah_pass_w2as_default": niah_evals["w2as_default"]["niah_pass"],
            "needle": NIAH_NEEDLE, "prompt_tokens": len(niah_ids), "prompt_sha256": sha_ids(niah_ids),
            "legacy_off": niah_evals["legacy_off"], "w2as_default": niah_evals["w2as_default"],
            "runs": {tag: strip_jobs(r, keep_gen_ids=True) for tag, r in niah_arms.items()},
        },
        "runs": {tag: strip_jobs(r, keep_gen_ids=True) for tag, r in arms.items()},
    }


def run_ll_parity_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    ids_long = long_prompt_ids(binary, model, "prose", min_tokens=300)
    if len(ids_long) < 300:
        raise RuntimeError(f"ll_parity prompt has {len(ids_long)} < 300 tokens")
    jobs = [("long_prose", ids_long, 32)]
    ctx_errs = context_budget_errors(args.ctx, jobs)
    if ctx_errs:
        raise ValueError(f"ll_parity context budget exceeded before launch: {'; '.join(ctx_errs)}")
    arms: dict[str, dict[str, Any]] = {}
    for nwk in (0, 13):
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="lossless", cards="0",
            env_extra={"B70_MUSE_Q4K_RAW_DPAS": "0",
                       "B70_MUSE_Q8P_NARROW_WK": str(nwk), "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                       "B70_MUSE_IQ_STRIP_STATS": "1"},
            extra_args=["--temp", "0"], jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"ll_parity_narrow_wk_{nwk}.log", timeout_s=args.timeout,
            expected_banner=BANNER_LLMODE, expected_dispatches="zero", expected_dispatch_records=len(jobs),
            expected_narrow=narrow_banner(nwk, 0, 0), expected_q4k=q4k_banner(0, "off"),
            expected_narrow_dispatches="zero")
        arms[f"narrow_wk_{nwk}"] = r
    p_ok, p_errs = check_token_parity(arms["narrow_wk_0"]["jobs"], arms["narrow_wk_13"]["jobs"])
    gates_ok = arms["narrow_wk_0"]["gate_ok"] and arms["narrow_wk_13"]["gate_ok"]
    active_vals = [(a.get("banner_iq") or {}).get("active") for a in arms.values()]
    disp_vals = [a.get("iq_strip_dispatches") for a in arms.values()]
    ndisp_vals = [a.get("q8p_narrow_dispatches") for a in arms.values()]
    ok = bool(gates_ok and p_ok and all(a == 0 for a in active_vals)
              and all(d == 0 for d in disp_vals) and all(nd == 0 for nd in ndisp_vals))
    res = {
        "pass": ok, "arithmetic": "exact_lossless", "gates_ok": gates_ok,
        "sha256_exact_match": p_ok, "parity_errors": p_errs,
        "active_values": active_vals, "dispatches_values": disp_vals,
        "q8p_narrow_dispatches_values": ndisp_vals,
        "sha_narrow_wk_0": {k: v["sha256"] for k, v in arms["narrow_wk_0"]["jobs"].items()},
        "sha_narrow_wk_13": {k: v["sha256"] for k, v in arms["narrow_wk_13"]["jobs"].items()},
        "prompt_tokens": len(ids_long),
        "runs": {tag: strip_jobs(a) for tag, a in arms.items()},
    }
    args._ll_parity_nw0 = (arms["narrow_wk_0"]["jobs"], bool(arms["narrow_wk_0"]["gate_ok"]))
    print(f"[ll_parity] pass={ok} sha_exact={p_ok} active={active_vals} disp={disp_vals} narrow_disp={ndisp_vals}", flush=True)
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
        plain = run_serve_arm(
            draft=None, env_extra={"B70_MUSE_DF2_GUMBEL": "0", "B70_MUSE_IQ_STRIP_STATS": "1",
                                   "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1"},
            extra_args=["--temp", "0"], jobs=jobs,
            log_path=log_dir / f"golden_plain_{qkey}.log",
            allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS),
            expected_banner=exp_banner_ll, expected_dispatches="zero",
            expected_dispatch_records=len(jobs), expected_narrow=exp_n_ud, expected_q4k=exp_q_ud,
            expected_narrow_dispatches="zero", **common)
        df2 = run_serve_arm(
            draft=drafter, env_extra={"B70_MUSE_DF2_GUMBEL": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
                                      "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1"},
            extra_args=["--temp", "0", "--spec", "15"], jobs=df2_jobs,
            log_path=log_dir / f"golden_df2_{qkey}.log",
            expected_banner=exp_banner_ll, expected_dispatches="zero",
            expected_gumbel_flag="1", expected_dispatch_records=len(df2_jobs),
            expected_narrow=exp_n_ud, expected_q4k=exp_q_ud,
            expected_narrow_dispatches="zero", **common)
        shas_ok, shas_info = compare_golden_shas(plain["jobs"], exp_golden[qkey], GOLDEN_KEYS)
        df2_sha_ok, df2_info = compare_golden_shas(df2["jobs"], {"math": exp_golden[qkey]["df2_ll_math_g128"]}, ["math"])
        df2_parity = ("math" in df2["jobs"] and "math" in plain["jobs"]
                      and df2["jobs"]["math"]["gen_ids"] == plain["jobs"]["math"]["gen_ids"][:128])
        ok = bool(plain["gate_ok"] and df2["gate_ok"] and shas_ok and df2_sha_ok and df2_parity)
        res["models"][qkey] = {
            "pass": ok, "shas_ok": shas_ok, "shas_info": shas_info, "df2_sha_ok": df2_sha_ok, "df2_info": df2_info,
            "df2_parity": df2_parity, "plain_gate_errors": plain["gate_errors"], "df2_gate_errors": df2["gate_errors"],
            "plain": strip_jobs(plain), "df2": strip_jobs(df2),
        }
        res["pass"] = res["pass"] and ok
        print(f"[golden] {qkey} pass={ok} shas_ok={shas_ok} df2_sha_ok={df2_sha_ok} df2_parity={df2_parity}", flush=True)
    return res


def run_rollback_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    tok = tokenize_jobs_prompts(binary, model)
    p_jobs = [("P2048", bms.unique_long(tok["prose"], 2048, 2048), 16)]
    l_jobs = [("long_prose", long_prompt_ids(binary, model, "prose", min_tokens=300), 32)]
    df2_jobs = [("math", tok["math"], 64)]
    ctx_errs = context_budget_errors(args.ctx, p_jobs + l_jobs + df2_jobs)
    if ctx_errs:
        raise ValueError(f"rollback context budget exceeded before launch: {'; '.join(ctx_errs)}")
    p_sha = sha_ids(p_jobs[0][1])
    l_sha = sha_ids(l_jobs[0][1])
    res: dict[str, Any] = {"pass": True, "arithmetic": "rollback_narrow_wk_0_raw_fast_0_chain_all_0_v2_0_q8p_0", "checks": {}}

    def _record(key: str, ok: bool, detail: dict[str, Any]) -> None:
        res["checks"][key] = {"pass": bool(ok), **detail}
        res["pass"] = bool(res["pass"] and ok)

    nw0_env = {"B70_MUSE_Q8P_NARROW_WK": "0", "B70_MUSE_Q4K_RAW_DPAS": "0",
               "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_STRIP_STATS": "1"}
    nw0_ref = run_serve_arm(
        binary=binary, model=model, draft=Path(args.drafter), ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=nw0_env, extra_args=["--temp", "0", "--spec", "15"], jobs=df2_jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "rollback_nw_0_ref.log", timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="zero",
        expected_narrow=narrow_banner(0, 0, 0), expected_q4k=GSQ_DEFAULT_Q4K,
        expected_narrow_dispatches="zero")
    nw0 = run_serve_arm(
        binary=binary, model=model, draft=Path(args.drafter), ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=nw0_env, extra_args=["--temp", "0", "--spec", "15"], jobs=df2_jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "rollback_nw_0.log", timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="zero",
        expected_narrow=narrow_banner(0, 0, 0), expected_q4k=GSQ_DEFAULT_Q4K,
        expected_narrow_dispatches="zero")
    nw_par, nw_errs = check_token_parity(nw0["jobs"], nw0_ref["jobs"])
    _record("narrow_wk_0_rollback", bool(nw0["gate_ok"] and nw0_ref["gate_ok"] and nw_par), {
        "narrow_wk": (nw0.get("banner_narrow") or {}).get("narrow_wk"),
        "q4k_raw_fast": (nw0.get("banner_narrow") or {}).get("q4k_raw_fast"),
        "q8p_narrow_dispatches": nw0.get("q8p_narrow_dispatches"),
        "parity_vs_ref": nw_par, "parity_errors": nw_errs, "run": strip_jobs(nw0), "ref": strip_jobs(nw0_ref),
    })

    rf0_env = {"B70_MUSE_Q4K_RAW_FAST": "0", "B70_MUSE_Q4K_RAW_DPAS": "0",
               "B70_MUSE_Q8P_NARROW_WK": "0", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_STRIP_STATS": "1"}
    rf0 = run_serve_arm(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="lossless", cards="0",
        env_extra=rf0_env, extra_args=["--temp", "0"], jobs=l_jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "rollback_raw_fast_0.log", timeout_s=args.timeout,
        expected_banner=BANNER_LLMODE, expected_dispatches="zero", expected_dispatch_records=len(l_jobs),
        expected_narrow=narrow_banner(0, 0, 0), expected_q4k=q4k_banner(0, "off"),
        expected_narrow_dispatches="zero")
    cached_ll = getattr(args, "_ll_parity_nw0", None)
    if (cached_ll is not None and cached_ll[1]
            and (cached_ll[0].get("long_prose") or {}).get("prompt_sha256") == l_sha):
        rf_ref_jobs, rf_ref_gate, rf_src = cached_ll[0], True, "ll_parity_narrow_wk_0"
        rf_par, rf_errs = check_token_parity(rf0["jobs"], rf_ref_jobs)
    else:
        rf_ref = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="lossless", cards="0",
            env_extra=rf0_env, extra_args=["--temp", "0"], jobs=l_jobs, campaign_cursor=args.cursor,
            log_path=log_dir / "rollback_raw_fast_0_ref.log", timeout_s=args.timeout,
            expected_banner=BANNER_LLMODE, expected_dispatches="zero", expected_dispatch_records=len(l_jobs),
            expected_narrow=narrow_banner(0, 0, 0), expected_q4k=q4k_banner(0, "off"),
            expected_narrow_dispatches="zero")
        rf_par, rf_errs = check_token_parity(rf0["jobs"], rf_ref["jobs"])
        rf_ref_gate, rf_src = bool(rf_ref["gate_ok"]), "matched_local_raw_fast_0_ref"
    _record("q4k_raw_fast_0_rollback", bool(rf0["gate_ok"] and rf_ref_gate and rf_par), {
        "q4k_raw_permuted": (rf0.get("banner_q4k") or {}).get("q4k_raw_permuted"),
        "q4k_raw_fast": (rf0.get("banner_narrow") or {}).get("q4k_raw_fast"),
        "parity_vs_ref": rf_par, "parity_errors": rf_errs, "ref_source": rf_src, "run": strip_jobs(rf0),
    })

    ca0_env = {"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
               "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "0"}
    ca0 = run_serve_arm(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=ca0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "rollback_chain_all_0.log", timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_0, expected_dispatches="positive", expected_dispatch_records=len(p_jobs))
    cached_a = getattr(args, "_iq_prefill_a_ref", None)
    if (cached_a is not None
            and cached_a[0].get("P2048", {}).get("prompt_sha256") == p_sha
            and cached_a[1].get("P2048", {}).get("prompt_sha256") == p_sha):
        a0_jobs, a1_jobs, a_ref_gate = cached_a
        p_a0, e_a0 = check_token_parity(ca0["jobs"], a0_jobs)
        p_a1, e_a1 = check_token_parity(ca0["jobs"], a1_jobs)
        ca_par, ca_errs, ca_src = (p_a0 and p_a1), (e_a0 + e_a1), "iq_prefill_A0_and_A1"
    else:
        ca_ref = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra=ca0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
            log_path=log_dir / "rollback_chain_all_0_ref.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_0, expected_dispatches="positive", expected_dispatch_records=len(p_jobs))
        ca_par, ca_errs = check_token_parity(ca0["jobs"], ca_ref["jobs"])
        a_ref_gate, ca_src = bool(ca_ref["gate_ok"]), "matched_local_chain_all_0_ref"
    _record("chain_all_0_rollback", bool(ca0["gate_ok"] and a_ref_gate and ca_par
                                         and (ca0.get("banner_iq") or {}).get("chain_all") == 0), {
        "chain_all": (ca0.get("banner_iq") or {}).get("chain_all"),
        "parity_vs_ref": ca_par, "parity_errors": ca_errs, "ref_source": ca_src, "run": strip_jobs(ca0),
    })

    v2_0_env = {"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
                "B70_MUSE_IQ_STRIP_V2": "0", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "0"}
    v2_0 = run_serve_arm(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=v2_0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "rollback_v2_0.log", timeout_s=args.timeout,
        expected_banner=BANNER_V2_0, expected_dispatches="positive", expected_dispatch_records=len(p_jobs))
    cached_v2 = getattr(args, "_iq_prefill_v2_0_ref", None)
    if (cached_v2 is not None and cached_v2[1]
            and cached_v2[0].get("P2048", {}).get("prompt_sha256") == p_sha):
        v2_ref_jobs, v2_ref_gate, v2_src = cached_v2[0], True, "iq_prefill_V2_0"
    else:
        v2_ref = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra=v2_0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
            log_path=log_dir / "rollback_v2_0_ref.log", timeout_s=args.timeout,
            expected_banner=BANNER_V2_0, expected_dispatches="positive", expected_dispatch_records=len(p_jobs))
        v2_ref_jobs, v2_ref_gate, v2_src = v2_ref["jobs"], bool(v2_ref["gate_ok"]), "matched_local_v2_0_ref"
    v2_par, v2_errs = check_token_parity(v2_0["jobs"], v2_ref_jobs)
    _record("iq_strip_v2_0_rollback", bool(v2_0["gate_ok"] and v2_ref_gate and v2_par), {
        "v2": (v2_0.get("banner_iq") or {}).get("v2"), "chain_all": (v2_0.get("banner_iq") or {}).get("chain_all"),
        "parity_vs_ref": v2_par, "parity_errors": v2_errs, "ref_source": v2_src, "run": strip_jobs(v2_0),
    })

    q8p0_env = {"B70_MUSE_IQ_STRIP_Q8P": "0", "B70_MUSE_IQ_STRIP_STATS": "1",
                "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "0"}
    q8p0 = run_serve_arm(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=q8p0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "rollback_q8p_0.log", timeout_s=args.timeout,
        expected_banner=BANNER_Q8P_0, expected_dispatches="zero", expected_dispatch_records=len(p_jobs))
    q8p0_ref = run_serve_arm(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=q8p0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "rollback_q8p_0_ref.log", timeout_s=args.timeout,
        expected_banner=BANNER_Q8P_0, expected_dispatches="zero", expected_dispatch_records=len(p_jobs))
    qp_par, qp_errs = check_token_parity(q8p0["jobs"], q8p0_ref["jobs"])
    _record("iq_strip_q8p_0_rollback", bool(q8p0["gate_ok"] and q8p0_ref["gate_ok"] and qp_par
                                            and q8p0.get("iq_strip_dispatches") == 0), {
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
    res["faults_ok"] = bool(faults_ok_rb)
    res["pass"] = bool(res["pass"] and faults_ok_rb)
    print(f"[rollback] pass={res['pass']} checks={ {k: v['pass'] for k, v in res['checks'].items()} } total_new_gpu_faults={tot_rb}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Markdown summary & CLI
# ---------------------------------------------------------------------------


def render_summary_md(r: dict[str, Any]) -> str:
    lines = [
        "# Wave-2AS Track B ABBA, DF2 decode, NIAH & parity receipt", "",
        f"- Binary: `{r.get('binary')}` (SHA-256 `{r.get('binary_sha256')}`)",
        f"- Total new GPU faults: `{r.get('total_new_gpu_faults')}` (journal={r.get('journal_faults')}, stderr={r.get('stderr_faults')})",
        f"- PASS: `{r.get('pass')}` (overall_ok=`{r.get('overall_ok')}`)", "",
        "| Section | Pass | Headline |", "|---|---|---|",
    ]
    for name, sec in r.get("sections", {}).items():
        detail = ""
        if name == "iq_prefill":
            s = sec.get("summary") or {}
            detail = (f"prefill {s.get('mean_a')} -> {s.get('mean_b')} tok/s ({s.get('speedup')}x, vs W2AR ratio "
                      f"{sec.get('chain_all_1_vs_wave2ar_baseline_ratio')}), rb_equal={sec.get('rb_equal')}")
        elif name == "gsq_decode_df2":
            b = sec.get("df2_bal_narrow_wk") or {}
            ll = sec.get("df2_ll_raw_fast") or {}
            dp = sec.get("p2048_dpas_abba") or {}
            rf = sec.get("p2048_raw_fast_abba") or {}
            detail = (f"bal_nwk_speedup={b.get('speedup')} ll_rawfast_speedup={ll.get('speedup')} "
                      f"ll_sha_exact={ll.get('sha256_exact_match')} p2048_dpas_pf={dp.get('pass')} p2048_rf_pf={rf.get('pass')}")
        elif name == "quality":
            niah = sec.get("niah") or {}
            detail = (f"niah_pass={niah.get('pass')}, warnings={len(sec.get('warnings') or [])}, "
                      + ", ".join(f"{k}:{v.get('pass')}" for k, v in (sec.get("per_prompt") or {}).items()))
        elif name == "ll_parity":
            detail = (f"sha256_exact_match={sec.get('sha256_exact_match')}, dispatches={sec.get('dispatches_values')}, "
                      f"narrow_disp={sec.get('q8p_narrow_dispatches_values')}")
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
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/muse_2as/abba_2as"))
    ap.add_argument("--sections", default=DEFAULT_SECTIONS,
                    help=f"Comma-separated subset of {ALL_SECTIONS} or 'all' (default: all -> {','.join(ALL_SECTIONS)})")
    ap.add_argument("--self-test", action="store_true", help="Pure CPU self-tests; no GPU or journal access")
    ap.add_argument("--narrow-wk-cand", choices=("13", "26"), default="13",
                    help="Candidate B70_MUSE_Q8P_NARROW_WK for DF2 Balanced ABBA vs 0 (default: 13)")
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
    # Live-only preflight (never runs under --self-test): reject a pre-Wave-2AS binary.
    check_wave2as_binary(args.binary)
    binary_sha = sha256_file(args.binary)
    if args.installed_binary is not None and sha256_file(args.installed_binary) != binary_sha:
        raise RuntimeError(f"Binary SHA-256 mismatch: {args.binary} != {args.installed_binary}")
    for label, p in (("gsq-model", args.gsq_model), ("q5-model", args.q5_model), ("q4-model", args.q4_model)):
        needed = {"gsq-model": {"iq_prefill", "gsq_decode_df2", "quality", "ll_parity", "rollback"},
                  "q5-model": {"golden"}, "q4-model": {"golden"}}[label]
        if set(sections) & needed and not Path(p).is_file():
            raise FileNotFoundError(f"Model missing for --{label}: {p}")
    if ({"gsq_decode_df2", "golden", "rollback"} & set(sections)) and not Path(args.drafter).is_file():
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
            "iq_prefill": lambda: run_iq_prefill_section(args, log_dir),
            "gsq_decode_df2": lambda: run_gsq_decode_df2_section(args, log_dir),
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
    print(f"WAVE_2AS_TRACK_B_PASS={int(receipt['pass'])} receipt={log_dir / 'receipt.json'}")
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

    def _no_journal(*a: Any, **kw: Any) -> str:
        raise AssertionError("journal access forbidden during --self-test")

    bms.journal = _no_journal  # type: ignore[assignment]
    bms.journal_cursor = _no_journal  # type: ignore[assignment]

    try:
        # ------------------------------------------------------------------
        # 1. Constants, parser defaults and strict CLI parsing
        # ------------------------------------------------------------------
        ck(ALL_SECTIONS == ("iq_prefill", "gsq_decode_df2", "quality", "ll_parity", "golden", "rollback"), "ALL_SECTIONS order")
        ck(DEFAULT_SECTIONS == "all", "DEFAULT_SECTIONS exact string")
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
        ck(ns_def.out_dir == Path("/tmp/muse_2as/abba_2as"), "CLI default --out-dir /tmp/muse_2as/abba_2as")
        ck(ns_def.sections == DEFAULT_SECTIONS, "CLI default --sections")
        ck(math.isclose(ns_def.timeout, 180.0) and ns_def.self_test is False, "CLI default --timeout 180")
        ck(ns_def.gsq_model == DEFAULT_GSQ_MODEL and "GSQ-RCO-IQ3_XXS.gguf" in str(ns_def.gsq_model), "CLI default --gsq-model")
        ck(ns_def.q5_model == DEFAULT_Q5_MODEL and "UD-Q5_K_XL.gguf" in str(ns_def.q5_model), "CLI default --q5-model")
        ck(ns_def.q4_model == DEFAULT_Q4_MODEL and "UD-Q4_K_XL.gguf" in str(ns_def.q4_model), "CLI default --q4-model")
        ck(ns_def.drafter == DEFAULT_DRAFTER and "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" in str(ns_def.drafter),
           "CLI default --drafter")
        ck(ns_def.narrow_wk_cand == "13" and build_parser().parse_args(["--narrow-wk-cand", "26"]).narrow_wk_cand == "26",
           "CLI --narrow-wk-cand defaults to 13 and accepts 26")

        def _cli_exit(argv: list[str]) -> int:
            try:
                with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                    return int(main(argv))
            except SystemExit as exc:
                return int(exc.code) if exc.code is not None else 0

        for bad_cli in (["--timeout", "0"], ["--timeout", "-1"], ["--timeout", "inf"], ["--timeout", "nan"],
                        ["--sections", ""], ["--sections", "golden,"], ["--sections", "nope"],
                        ["--ctx", "1024"], ["--narrow-wk-cand", "7"], ["--narrow-wk-cand", "0"]):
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
        # 2. Banner and iq_strip_stats parsing (incl. chain_all= and min_m=256)
        # ------------------------------------------------------------------
        real_b = ("[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=1, q2k=1, min_m=256, active=1, "
                  "iq_mats=256, k23_mats=53; Balanced/Speed prefill only, Lossless excluded)\n")
        b1 = parse_iq_strip_banner_text(real_b)
        ck(b1 is not None and b1["iq_strip_q8p"] == 1 and b1["v2"] == 1 and b1["p256"] == 1 and b1["q2k"] == 1,
           "2AR banner q8p/v2/p256/q2k parsed")
        ck(b1["chain_all"] == 1 and b1["min_m"] == 256 and b1["active"] == 1
           and b1["iq_mats"] == 256 and b1["k23_mats"] == 53, "2AR banner chain_all/min_m/active/mats parsed")

        b_ca0 = parse_iq_strip_banner_text(
            "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=0, q2k=1, min_m=256, active=1, "
            "iq_mats=256, k23_mats=53; Balanced/Speed prefill only, Lossless excluded)\n")
        ck(b_ca0["chain_all"] == 0 and b_ca0["p256"] == 1 and b_ca0["q2k"] == 1, "chain_all=0 banner parsed")

        b_semi = parse_iq_strip_banner_text(
            "[Muse] IQ strip: iq_strip_q8p=1 (chain_all=1; min_M=256; active=0; q2k=0; p256_k23=1; v2=1)\n")
        ck(b_semi["chain_all"] == 1 and b_semi["min_m"] == 256 and b_semi["p256"] == 1
           and b_semi["p256_key"] == "p256_k23", "chain_all with semicolon delimiters + aliases parsed")

        b_aq = parse_iq_strip_banner_text(
            "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, q2k=1, min_m=256, active=1)\n")
        ck(b_aq is not None and b_aq["chain_all"] is None and b_aq["min_m"] == 256,
           "Wave-2AQ banner without chain_all= yields chain_all=None (fail-closed)")
        aq_row = _synthetic_row({"P": _synthetic_job([1, 2, 3, 4], 4)}, banner_iq=b_aq, dispatches=10)
        ck(not evaluate_arm_gate(aq_row, expected_banner=BANNER_CHAIN_1, expected_dispatches="positive")[0],
           "expected_banner chain_all=1 rejects banner missing chain_all")
        aq_row0 = {**aq_row, "banner_iq": {**b_aq, "chain_all": 0}}
        ck(not evaluate_arm_gate(aq_row0, expected_banner=BANNER_CHAIN_1, expected_dispatches="positive")[0]
           and evaluate_arm_gate(aq_row0, expected_banner=BANNER_CHAIN_0, expected_dispatches="positive")[0],
           "expected_banner chain_all=1 rejects chain_all=0 and accepts exact chain_all=1 match")

        b_last = parse_iq_strip_banner_text(
            real_b + "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=0, q2k=1, min_m=256, active=1)\n")
        ck(b_last["chain_all"] == 0, "multiple banners: last chain_all value selected")
        ck(parse_iq_strip_banner_text("no banner here") is None, "missing banner returns None")
        ck(BANNER_CHAIN_0["min_m"] == 256 and BANNER_CHAIN_1["min_m"] == 256 and BANNER_V2_0["min_m"] == 256,
           "all active expected banners pin min_m=256")
        ck(BANNER_Q8P_0["chain_all"] == 0 and BANNER_Q8P_0["iq_strip_q8p"] == 0 and BANNER_Q8P_0["active"] == 0
           and len(BANNER_Q8P_0) == 7,
           "rollback BANNER_Q8P_0 complete (chain_all=0)")

        st_txt = (
            "[Muse] iq_strip_stats: dispatches=1140\n"
            "[Muse] iq_strip_stats: extra=1 dispatches=1203 other=9\n"
            "[Muse] iq_strip_stats: dispatches=0\n"
        )
        ck(parse_iq_strip_dispatches(st_txt) == [1140, 1203, 0], "iq_strip_stats dispatches list + lenient extra fields")

        with tempfile.TemporaryDirectory(prefix="muse_2ar_st_log_") as td:
            lp = Path(td) / "arm.log"
            lp.write_text(real_b + st_txt + "VRAM = 12.29 GiB\nVRAM = 12.31 GiB\n", encoding="utf-8")
            det = parse_log_details(lp)
            ck(det["vram_gib"] == 12.31 and det["banner_iq"]["chain_all"] == 1
               and det["iq_strip_dispatches"] == 0 and det["iq_strip_dispatches_all"] == [1140, 1203, 0]
               and det["stderr_faults"] == 0 and not det["oom"],
               "parse_log_details vram max, chain_all banner, final dispatches, clean faults")

        # Wave-2AS Q8P narrow and Q4K_raw permuted banners.
        n_txt1 = "[Muse] Q8P narrow: narrow_wk=13, q4k_raw_fast=1, q4k_raw_dpas=0\n"
        n_txt2 = "[Muse] Q8P narrow: narrow_wk=0, q4k_raw_fast=1, q4k_raw_dpas=1\n"
        ck(RE_Q8P_NARROW_BANNER.search(n_txt1) is not None
           and parse_q8p_narrow_banner_text(n_txt1) == {"narrow_wk": 13, "q4k_raw_fast": 1, "q4k_raw_dpas": 0}
           and parse_q8p_narrow_banner_text(n_txt1 + n_txt2) == {"narrow_wk": 0, "q4k_raw_fast": 1, "q4k_raw_dpas": 1},
           "RE_Q8P_NARROW_BANNER / parse_q8p_narrow_banner_text parses fields and last banner wins")
        ck(parse_q8p_narrow_banner_text("") is None
           and parse_q8p_narrow_banner_text("narrow_wk=13 q4k_raw_fast=1 q4k_raw_dpas=0") is None
           and parse_q8p_narrow_banner_text("[Muse] Q8P narrow: narrow_wk=13, q4k_raw_fast=1") is None,
           "parse_q8p_narrow_banner_text fails closed (None) on missing or malformed banner")
        ck(narrow_banner(13, 1, 0) == {"narrow_wk": 13, "q4k_raw_fast": 1, "q4k_raw_dpas": 0}
           and GSQ_DEFAULT_NARROW == narrow_banner(13, 0, 0),
           "narrow_banner helper and GSQ_DEFAULT_NARROW exact (q4k_raw_fast default 0)")

        q_txt1 = "[Muse] Q4K_raw permuted: q4k_raw_permuted=4, dpas_cfg=off\n"
        q_txt2 = "[Muse] Q4K_raw permuted: q4k_raw_permuted=0, dpas_cfg=on\n"
        ck(RE_Q4K_RAW_BANNER.search(q_txt1) is not None
           and parse_q4k_raw_banner_text(q_txt1) == {"q4k_raw_permuted": 4, "dpas_cfg": "off"}
           and parse_q4k_raw_banner_text(q_txt1 + q_txt2) == {"q4k_raw_permuted": 0, "dpas_cfg": "on"},
           "RE_Q4K_RAW_BANNER / parse_q4k_raw_banner_text parses permuted/dpas_cfg and last wins")
        ck(parse_q4k_raw_banner_text("") is None
           and parse_q4k_raw_banner_text("[Muse] Q4K_raw permuted: q4k_raw_permuted=4, dpas_cfg=yes") is None
           and parse_q4k_raw_banner_text("q4k_raw_permuted=4") is None,
           "parse_q4k_raw_banner_text fails closed (None) on missing or invalid dpas_cfg")
        ck(q4k_banner(4, "on") == {"q4k_raw_permuted": 4, "dpas_cfg": "on"}
           and GSQ_DEFAULT_Q4K == q4k_banner(0, "off"),
           "q4k_banner helper and GSQ_DEFAULT_Q4K exact (q4k_raw_permuted default 0)")

        qn_txt = ("[Muse] q8p_narrow_stats: dispatches=312\n"
                  "[Muse] q8p_narrow_stats: extra=1 dispatches=0 other=2\n")
        ck(RE_Q8P_NARROW_STATS.search(qn_txt) is not None
           and [int(m.group(1)) for m in RE_Q8P_NARROW_STATS.finditer(qn_txt)] == [312, 0],
           "RE_Q8P_NARROW_STATS parses dispatches with lenient extra fields")
        with tempfile.TemporaryDirectory(prefix="muse_2as_qn_stats_") as td_qn:
            lp_qn = Path(td_qn) / "qn.log"
            lp_qn.write_text(qn_txt + "[Muse] q8p_narrow_stats: dispatches=7\n", encoding="utf-8")
            det_qn = parse_log_details(lp_qn)
            ck(det_qn["q8p_narrow_dispatches"] == 7 and det_qn["q8p_narrow_dispatches_all"] == [312, 0, 7],
               "parse_log_details extracts q8p_narrow_dispatches and q8p_narrow_dispatches_all")
            lp_qn.write_text("no narrow stats here\n", encoding="utf-8")
            det_qn0 = parse_log_details(lp_qn)
            ck(det_qn0["q8p_narrow_dispatches"] is None and det_qn0["q8p_narrow_dispatches_all"] == [],
               "parse_log_details yields None/[] q8p narrow dispatches when absent")
        with tempfile.TemporaryDirectory(prefix="muse_2as_banners_st_") as td_b:
            lp_b = Path(td_b) / "banners.log"
            lp_b.write_text(real_b + n_txt1 + q_txt1 + "VRAM = 12.29 GiB\n", encoding="utf-8")
            det_b = parse_log_details(lp_b)
            ck(det_b["banner_narrow"] == {"narrow_wk": 13, "q4k_raw_fast": 1, "q4k_raw_dpas": 0}
               and det_b["banner_q4k"] == {"q4k_raw_permuted": 4, "dpas_cfg": "off"},
               "parse_log_details extracts banner_narrow and banner_q4k")
            lp_b.write_text(real_b, encoding="utf-8")
            det_b_missing = parse_log_details(lp_b)
            ck(det_b_missing["banner_narrow"] is None and det_b_missing["banner_q4k"] is None,
               "parse_log_details yields None banners when Wave-2AS banners absent")

        # ------------------------------------------------------------------
        # 3. ABBA pairing math, VRAM delta, rb_equal / b_rep_ok / token parity
        # ------------------------------------------------------------------
        s = abba_summary([100.0, 120.0, 130.0, 100.0])
        ck(s["mean0"] == 100.0 and s["mean1"] == 125.0 and s["ratio"] == 1.25 and s["speedup"] == 1.25
           and s["delta_pct"] == 25.0 and s["gain_pct"] == 25.0, "abba_summary exact 1.25x / +25%")
        for bad_v in ([1.0, 2.0], [0.0, 1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0],
                      [float("nan"), 1.0, 1.0, 1.0], [float("inf"), 1.0, 1.0, 1.0]):
            try:
                abba_summary(bad_v)
                ck(False, f"bad ABBA {bad_v} must raise")
            except ValueError:
                ck(True, f"bad ABBA {bad_v} raises ValueError")

        vd0 = vram_delta(12.29, 12.29)
        ck(vd0["ok"] and vd0["delta_gib"] == 0.0 and vd0["delta_bytes"] == 0
           and vd0["vram_resolution_gib"] == 0.01 and "10.74 MiB" in vd0["note"],
           "vram_delta exact 0 B extra passes with vram_resolution_gib=0.01")
        ck(vram_delta(12.29, 12.29 + 0.0005)["ok"], "vram_delta within 1e-3 tolerance passes")
        ck(not vram_delta(12.29, 12.29 + 0.01)["ok"], "vram_delta +0.01 GiB extra fails")
        for bad_vram in (None, float("nan"), float("inf"), 0.0, -1.0):
            ck(not vram_delta(12.29, bad_vram)["ok"] and vram_delta(12.29, bad_vram)["vram_resolution_gib"] == 0.01,
               f"vram_delta rejects invalid vram_b={bad_vram} with resolution tag")

        ja = {"P2048": _synthetic_job([5, 6, 7, 8], 4)}
        jb_eq = {"P2048": _synthetic_job([5, 6, 7, 8], 4)}
        jb_1 = {"P2048": _synthetic_job([5, 6, 7, 99], 4)}
        rb_eq, _ = check_rb_equal(ja, jb_eq)
        rb_neq, _ = check_rb_equal(ja, jb_1, tol_tokens=0)
        ck(rb_eq and not rb_neq, "check_rb_equal (rb_equal/b_rep_ok helper) exact pass and 1-token fail")
        ck(check_rb_equal(ja, jb_1, tol_tokens=1)[0], "check_rb_equal 1-token diff passes at tol_tokens=1")
        ck(not check_rb_equal(ja, {}, tol_tokens=10)[0], "check_rb_equal missing job fails closed")
        ck(check_token_parity(ja, jb_eq)[0] and not check_token_parity(ja, jb_1)[0],
           "check_token_parity positive and negative")

        # ------------------------------------------------------------------
        # 4. Quality non-degeneracy / divergence & NIAH exact-match helpers
        # ------------------------------------------------------------------
        good_ids = [100 + (i * 37) % 211 for i in range(120)]
        good_txt = ("The implementation sorts the intervals by start time, then merges each overlapping interval "
                    "in linear time and returns a fresh list of validated bounds.")
        qg = check_output_quality(good_ids, good_txt, gen_limit=128)
        ck(qg["ok"] and qg["n_tokens"] == 120, "coherent diverse greedy output passes non-degeneracy")
        ck(not check_output_quality([], good_txt)["ok"], "empty gen_ids fails")
        ck(not check_output_quality(good_ids, "   ")["ok"], "empty/whitespace text fails")
        ck(not check_output_quality(good_ids, "\ufffd" * 5 + " bad")["ok"], "U+FFFD replacement spam fails")
        ck(not check_output_quality(good_ids, "nan NaN nan nan nan computed")["ok"], "NaN spam fails")
        ck(not check_output_quality([777] * 80, " ".join(["loop"] * 80))["ok"], "single-token repetition loop fails")
        ck(not check_output_quality([11, 11, 11, 12] * 25, "alpha beta gamma delta epsilon zeta eta theta")["ok"],
           "high token concentration fails")
        ck(not check_output_quality([11, 12] * 50, "alternating alpha beta gamma delta epsilon zeta eta theta")["ok"],
           "bigram collapse fails")

        job_a = _synthetic_job(good_ids, 128)
        cmp_same = compare_quality_outputs(job_a, good_txt, _synthetic_job(good_ids, 128), good_txt)
        ck(cmp_same["pass"] and not cmp_same["diverged"] and cmp_same["warning"] is None
           and cmp_same["prefix_agr"] == 1.0 and cmp_same["jaccard"] == 1.0, "identical quality pair")

        diverged_ids = [t + 3 if i >= 20 else t for i, t in enumerate(good_ids)]
        cmp_div = compare_quality_outputs(
            job_a, good_txt, _synthetic_job(diverged_ids, 128),
            "We sort intervals first, and then walk through them once to combine overlaps cleanly in linear space.")
        ck(cmp_div["pass"] and cmp_div["diverged"] and cmp_div["warning"] is not None
           and 0 < cmp_div["prefix_agr"] < 1.0 and cmp_div["common_prefix_tokens"] == 20,
           "minor divergence passes non-degeneracy gate with warning + prefix_agr/jaccard")

        cmp_bad = compare_quality_outputs(job_a, good_txt, _synthetic_job([999] * 120, 128), "loop " * 120)
        ck(not cmp_bad["pass"] and not cmp_bad["non_degenerate_chain_all_1"],
           "degenerate CHAIN_ALL=1 output fails quality gate even though divergence alone is allowed")

        # NIAH prompt text & exact-match verdicts.
        ntxt = build_niah_prompt_text(NIAH_NEEDLE, depth=0.4, n_blocks=20)
        ck(ntxt.count(NIAH_NEEDLE) == 1, "NIAH prompt embeds needle string exactly once")
        ck("Question:" in ntxt and "verbatim" in ntxt, "NIAH prompt ends with direct verbatim question")
        pos_n = ntxt.index(NIAH_NEEDLE) / max(1, len(ntxt))
        ck(0.25 <= pos_n <= 0.6, f"NIAH needle placed near 40% depth (char fraction {pos_n:.3f})")
        ck(niah_exact_match(f"The passcode is {NIAH_NEEDLE}.", NIAH_NEEDLE), "niah_exact_match finds needle in sentence")
        ck(niah_exact_match(NIAH_NEEDLE, NIAH_NEEDLE), "niah_exact_match bare needle passes")
        for bad_txt in ("", "ARCANE-KEY-7391-DELTA-X", "arcane-key-7391-delta", "ARCANE-KEY-7391",
                        "wrong passcode", "X" + NIAH_NEEDLE):
            ck(not niah_exact_match(bad_txt, NIAH_NEEDLE), f"niah_exact_match rejects {bad_txt!r}")
        ck(niah_exact_match(f"Passcode: {NIAH_NEEDLE}.\n", NIAH_NEEDLE)
           and niah_exact_match(f"{NIAH_NEEDLE}\n\n", NIAH_NEEDLE),
           "niah_exact_match accepts needle followed by punctuation or newline")
        ev_ok = evaluate_niah_output(f"Passcode: {NIAH_NEEDLE}\n")
        ev_bad = evaluate_niah_output("Passcode: ARCANE-KEY-0000-OMEGA\n")
        ck(ev_ok["niah_pass"] and ev_ok["raw_snippet"] and len(ev_ok["text_sha256"]) == 64
           and not ev_bad["niah_pass"] and ev_bad["text_sha256"] != ev_ok["text_sha256"],
           "evaluate_niah_output records niah_pass, raw_snippet and SHA-256 and fails wrong key")
        try:
            build_niah_prompt_text("BAD NEEDLE WITH SPACES", depth=0.4, n_blocks=20)  # allowed; only empty rejected
            ck(True, "custom needle accepted when non-empty")
        except ValueError:
            ck(False, "non-empty custom needle must be accepted")
        try:
            build_niah_prompt_text("", depth=0.4, n_blocks=20)
            ck(False, "empty needle must raise")
        except ValueError:
            ck(True, "empty needle raises ValueError")

        # niah_prompt_ids tokenization loop guarantees >= min_tokens (mock probe.tokenize only).
        orig_probe_tok = probe.tokenize
        try:
            seen_lengths: list[int] = []

            def _fake_tok_len(b: str, m: str, txt: str, env: dict[str, str], effort: str = "low") -> list[int]:
                # ~6 chars per BPE token (~60 tokens per ~370-char log block): 20 blocks -> ~1200 tokens >= 1024.
                n = len(txt) // 6
                seen_lengths.append(n)
                return [(i * 13) % 50000 for i in range(n)]

            probe.tokenize = _fake_tok_len  # type: ignore[assignment]
            ids_n = niah_prompt_ids(Path("/bin/true"), Path("/tmp/m.gguf"), min_tokens=NIAH_MIN_TOKENS)
            ck(len(ids_n) >= NIAH_MIN_TOKENS and seen_lengths[0] >= NIAH_MIN_TOKENS,
               "niah_prompt_ids returns >=1024 tokens via tokenization")
            seen_lengths.clear()
            ids_n2 = niah_prompt_ids(Path("/bin/true"), Path("/tmp/m.gguf"), min_tokens=5000)
            ck(len(ids_n2) >= 5000 and len(seen_lengths) >= 2 and seen_lengths[-1] > seen_lengths[0],
               "niah_prompt_ids grows haystack when initial prompt < min_tokens")
        finally:
            probe.tokenize = orig_probe_tok  # type: ignore[assignment]

        # Early-EOS policy in evaluate_arm_gate for quality jobs.
        q_eos_row = _synthetic_row({"code": _synthetic_job(good_ids[:64], 128, eos=True)}, banner_iq={"active": 1}, dispatches=10)
        ck(evaluate_arm_gate(q_eos_row, expected_banner={"active": 1}, expected_dispatches="positive",
                             allow_early_eos_jobs={"code", "math", "prose"})[0],
           "quality natural EOS before 128 allowed via allow_early_eos_jobs")
        q_short_noeos = _synthetic_row({"code": _synthetic_job(good_ids[:64], 128, eos=False)},
                                       banner_iq={"active": 1}, dispatches=10)
        ck(not evaluate_arm_gate(q_short_noeos, allow_early_eos_jobs={"code"})[0],
           "quality short output without EOS rejected")
        niah_eos_row = _synthetic_row({"niah": _synthetic_job(good_ids[:12], 64, eos=True)},
                                      banner_iq=BANNER_CHAIN_1, dispatches=12)
        niah_eos_row["iq_strip_dispatches_all"] = [12]
        ck(evaluate_arm_gate(niah_eos_row, expected_dispatches="positive",
                             allow_early_eos_jobs={"niah"}, expected_dispatch_records=1)[0],
           "niah early EOS before gen=64 passes with allow_early_eos_jobs={'niah'} and dispatches>0")
        ck(not evaluate_arm_gate(niah_eos_row, expected_dispatches="positive", expected_dispatch_records=1)[0],
           "niah early EOS fails without allow_early_eos_jobs={'niah'}")
        niah_noeos_row = _synthetic_row({"niah": _synthetic_job(good_ids[:12], 64, eos=False)},
                                        banner_iq=BANNER_CHAIN_1, dispatches=12)
        niah_noeos_row["iq_strip_dispatches_all"] = [12]
        ck(not evaluate_arm_gate(niah_noeos_row, expected_dispatches="positive",
                                 allow_early_eos_jobs={"niah"}, expected_dispatch_records=1)[0],
           "niah short non-EOS truncation rejected with allow_early_eos_jobs={'niah'}")
        niah_zero_row = {**niah_eos_row,
                         "jobs": {"niah": {**niah_eos_row["jobs"]["niah"], "gen_tokens": 0, "gen_ids": []}}}
        ck(not evaluate_arm_gate(niah_zero_row, expected_dispatches="positive",
                                 allow_early_eos_jobs={"niah"}, expected_dispatch_records=1)[0]
           and not evaluate_niah_output("")["niah_pass"],
           "niah empty output rejected even with allow_early_eos_jobs={'niah'}")

        # ------------------------------------------------------------------
        # 5. Golden allow_early_eos_jobs & common gate checks
        # ------------------------------------------------------------------
        exp_q5 = EXPECTED_GOLDEN["UD-Q5_K_XL"]
        golden_jobs = {}
        for k in GOLDEN_KEYS:
            lim = 256 if k in ("code", "math", "prose") else 4
            n_keep = (2 if k == "P4096_prose" else lim)
            base_ids = [(ord(k[0]) * 1000) + i for i in range(n_keep)]
            golden_jobs[k] = _synthetic_job(base_ids, lim, eos=(k == "P4096_prose"),
                                           sha12_override=exp_q5[k], prefill_tok_s=1200.0)
        g_row = _synthetic_row(golden_jobs, vram=20.81, banner_iq={"active": 0, "v2": 1, "chain_all": 1, "min_m": 256}, dispatches=0)
        g_ok, g_errs = evaluate_arm_gate(g_row, expected_banner={"active": 0, "v2": 1, "chain_all": 1, "min_m": 256},
                                         expected_dispatches="zero", allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS))
        ck(g_ok and compare_golden_shas(golden_jobs, exp_q5, GOLDEN_KEYS)[0],
           f"P4096_prose natural early EOS passes golden gate with chain_all=1 banner (errs={g_errs})")

        for other_k in ("code", "math", "prose", "P2048_prose"):
            lim = 256 if other_k in ("code", "math", "prose") else 4
            bad_jobs = dict(golden_jobs)
            bad_jobs[other_k] = _synthetic_job([11, 12], lim, eos=True, sha12_override=exp_q5[other_k])
            ck(not evaluate_arm_gate({**g_row, "jobs": bad_jobs},
                                     allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS))[0],
               f"unexpected short generation/EOS on {other_k} still fails gate")

        ck(not evaluate_arm_gate({**g_row, "jobs": {**golden_jobs, "P4096_prose": _synthetic_job([11, 12], 4, eos=False)}},
                                 allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS))[0],
           "P4096_prose short generation without eos=True fails")
        ck(not compare_golden_shas({"code": {"sha12": "abcabcabcabd"}}, {"code": "abcabcabcabc"}, ("code",))[0],
           "golden sha12 mismatch fails compare_golden_shas")

        base_row = _synthetic_row({"code": _synthetic_job([10, 11, 12, 13], 4)}, vram=22.5,
                                  banner_iq={"iq_strip_q8p": 1, "v2": 1, "p256": 1, "chain_all": 1, "q2k": 1, "min_m": 256, "active": 1},
                                  dispatches=5)
        ck(evaluate_arm_gate(base_row, expected_banner=BANNER_CHAIN_1, expected_dispatches="positive")[0],
           "clean chain_all=1 arm gate passes")
        for patch in ({"rc": 1}, {"new_faults": 1}, {"stderr_faults": 1}, {"journal_faults": 1},
                      {"vram_gib": 30.11}, {"vram_gib": None}, {"vram_gib": 0}, {"oom": True},
                      {"timed_out": True}, {"forced_termination": True}, {"error": "boom"},
                      {"banner_iq": None}, {"banner_iq": {**BANNER_CHAIN_1, "chain_all": 0}},
                      {"banner_iq": {**BANNER_CHAIN_1, "min_m": 128}}):
            ck(not evaluate_arm_gate({**base_row, **patch},
                                     expected_banner=BANNER_CHAIN_1, expected_dispatches="positive")[0],
               f"arm gate rejects {patch}")
        for fk in ("new_faults", "stderr_faults"):
            r_miss = {k: v for k, v in base_row.items() if k != fk}
            ck(not evaluate_arm_gate(r_miss)[0], f"missing {fk} fails closed")

        # Per-job iq_strip_stats record coverage (expected_dispatch_records=len(jobs)).
        q3_jobs = {k: _synthetic_job([10, 11, 12, 13], 4) for k in QUALITY_PROMPT_KEYS}
        q3_base = _synthetic_row(q3_jobs, banner_iq=BANNER_CHAIN_1, dispatches=30)
        q3_base["iq_strip_dispatches_all"] = [10, 20, 30]
        ck(evaluate_arm_gate(q3_base, expected_dispatches="positive", expected_dispatch_records=3)[0],
           "3 jobs + 3 positive iq_strip_stats records passes expected_dispatch_records=3")
        for bad_all in ([100], [10, 0, 30], [10, 20, 30, 40]):
            ck(not evaluate_arm_gate({**q3_base, "iq_strip_dispatches_all": bad_all},
                                     expected_dispatches="positive", expected_dispatch_records=3)[0],
               f"per-job dispatch gate rejects records {bad_all} for 3 completed jobs")
        ck(not evaluate_arm_gate({**q3_base, "iq_strip_dispatches_all": None},
                                 expected_dispatches="positive", expected_dispatch_records=3)[0],
           "missing iq_strip_dispatches_all list fails expected_dispatch_records gate")

        # expected_narrow / expected_q4k fail-closed gates.
        nq_row = {**base_row, "banner_narrow": narrow_banner(13, 1, 0), "banner_q4k": q4k_banner(4, "off")}
        ck(evaluate_arm_gate(nq_row, expected_narrow=narrow_banner(13, 1, 0), expected_q4k=q4k_banner(4, "off"))[0],
           "arm gate passes matching expected_narrow and expected_q4k")
        for bad_nq in (
            {"banner_narrow": None}, {"banner_narrow": narrow_banner(0, 1, 0)},
            {"banner_narrow": narrow_banner(13, 0, 0)}, {"banner_narrow": narrow_banner(13, 1, 1)},
        ):
            ck(not evaluate_arm_gate({**nq_row, **bad_nq}, expected_narrow=narrow_banner(13, 1, 0))[0],
               f"expected_narrow rejects {bad_nq}")
        for bad_q in (
            {"banner_q4k": None}, {"banner_q4k": q4k_banner(0, "off")}, {"banner_q4k": q4k_banner(4, "on")},
        ):
            ck(not evaluate_arm_gate({**nq_row, **bad_q}, expected_q4k=q4k_banner(4, "off"))[0],
               f"expected_q4k rejects {bad_q}")
        ck(evaluate_arm_gate(nq_row, expected_narrow=narrow_banner(13, 1, 0))[0]
           and evaluate_arm_gate(nq_row, expected_q4k=q4k_banner(4, "off"))[0],
           "expected_narrow and expected_q4k can be checked independently")

        nd_row = {**nq_row, "q8p_narrow_dispatches": 42, "q8p_narrow_dispatches_all": [40, 42]}
        ck(evaluate_arm_gate(nd_row, expected_narrow_dispatches="positive")[0]
           and not evaluate_arm_gate(nd_row, expected_narrow_dispatches="zero")[0],
           "expected_narrow_dispatches positive passes >0 and fails on positive for zero")
        nd_zero = {**nq_row, "q8p_narrow_dispatches": 0, "q8p_narrow_dispatches_all": [0, 0]}
        ck(evaluate_arm_gate(nd_zero, expected_narrow_dispatches="zero")[0]
           and not evaluate_arm_gate(nd_zero, expected_narrow_dispatches="positive")[0],
           "expected_narrow_dispatches zero passes 0 and fails for positive")
        ck(not evaluate_arm_gate({**nd_zero, "q8p_narrow_dispatches_all": [0, 3]},
                                 expected_narrow_dispatches="zero")[0]
           and not evaluate_arm_gate({**nq_row, "q8p_narrow_dispatches": None, "q8p_narrow_dispatches_all": []},
                                     expected_narrow_dispatches="zero")[0]
           and evaluate_arm_gate({**nq_row, "q8p_narrow_dispatches": None}, expected_narrow_dispatches=None)[0],
           "expected_narrow_dispatches fail-closed on per-job mismatch or missing stats, ignored when None")

        # ------------------------------------------------------------------
        # 6. GPU fault delta parsing (journalctl + stderr regex)
        # ------------------------------------------------------------------
        ck(count_fault_lines("task hung for 3s\nUnicode hangul block\nsimple reset of counters\n") == [],
           "benign strings do not match GPU fault regex")
        fault_txt = (
            "Dec 28 12:00:01 host kernel: xe 0000:43:00.0: Fault response: -EFAULT\n"
            "Dec 28 12:00:02 host kernel: Engine memory CAT error [18]\n"
            "Dec 28 12:00:03 host kernel: Engine reset requested\n"
            "Dec 28 12:00:04 host kernel: Timedout job 991 on ring 0\n"
            "Dec 28 12:00:05 host kernel: job timed out on GuC\n"
            "xe: Xe device coredump has been created\n"
            "drm/xe: GPU HANG detected\n"
            "process page fault at ffffc9000000\n"
            "GuC engine reset completed\n"
        )
        ck(len(count_fault_lines(fault_txt)) == 9, "all 9 fault lines counted")
        ck(len(count_fault_lines("ze result ZE_RESULT_ERROR_DEVICE_LOST\nur result UR_RESULT_ERROR_DEVICE_LOST\n")) == 2,
           "ZE_RESULT_ERROR_DEVICE_LOST and UR_RESULT_ERROR_DEVICE_LOST match GPU fault regex")
        ck(combine_fault_totals(0, 0, True) == (0, True), "combine_fault_totals clean -> (0, True)")
        ck(combine_fault_totals(0, 1, True) == (1, False), "stderr-only fault -> total != 0 and fail")
        ck(combine_fault_totals(2, 1, True) == (3, False), "journal + stderr faults summed -> (3, False)")
        t_f, ok_f = combine_fault_totals(0, 0, False)
        ck(t_f != 0 and not ok_f, "failed journalctl query never reports 0 or clean")

        # ------------------------------------------------------------------
        # 7. B70_PROF bucket table & PREFILL/DECODE/TOKENS parsing
        # ------------------------------------------------------------------
        prof_fixture = (
            "\n[B70_PROF:muse_prefill] steps=8 tokens=2461 (307.62 tok/step) | wall=180.000 ms/step (0.073 ms/tok) | "
            "gpu_span=175.000 ms/step | gpu_busy=170.000 ms/step (97.1% of span) | span-busy=5.000 ms/step "
            "(tp_sync=0.000 + idle_gaps=5.000) | host_outside_gpu=5.000 ms/step | launches=1234.0/step\n"
            "[B70_PROF:muse_prefill] bucket                    ms/step   ms/tok   %wall  lnch/stp    us/lnch      GB/s\n"
            "[B70_PROF:muse_prefill] gate_up                    40.500   0.016   22.50%    104.0      0.39     900.5\n"
            "[B70_PROF:muse_prefill] down                       30.250   0.012   16.81%     52.0      0.58     800.1\n"
            "[B70_PROF:muse_prefill] qkv_gate                   22.125   0.009   12.29%    104.0      0.21     750.0\n"
            "[B70_PROF:muse_prefill] wo                         10.000   0.004    5.56%     52.0      0.19     700.0\n"
            "[B70_PROF:muse_prefill:host] bucket                ms/step   ms/tok   call/stp   us/call\n"
            "[B70_PROF:muse_prefill:host] submit_host            2.000   0.001     10.0     200.0\n"
            "\n[B70_PROF:muse_decode] steps=1 tokens=1 (1.00 tok/step) | wall=20.000 ms/step (20.000 ms/tok)\n"
            "[B70_PROF:muse_decode] gate_up                      5.000   5.000   25.00%      1.0   5000.00     100.0\n"
        )
        prof = parse_prof_report(prof_fixture, "muse_prefill")
        ck(prof["found"] and prof["steps"] == 8 and prof["tokens"] == 2461 and prof["wall_ms_per_step"] == 180.0,
           "B70_PROF header steps/tokens/wall parsed")
        psum = summarize_prof_buckets(prof)
        ck(psum["down"]["ms_per_step"] == 30.25 and psum["qkv_gate"]["ms_per_step"] == 22.125
           and psum["wo"]["ms_per_step"] == 10.0 and psum["gate_up"]["ms_per_step"] == 40.5,
           "summarize_prof_buckets extracts all 4 target buckets")
        ck(all(v is None for v in summarize_prof_buckets(prof, PROF_BUCKETS_OF_INTEREST + ("missing_b",)).values()
               if v is None) and summarize_prof_buckets(prof, ("missing_b",))["missing_b"] is None,
           "missing bucket summarized as None")

        pf_line = parse_prefill_line(
            "noise line\nPREFILL 100 tok in 50.00 ms (2000.0 tok/s)\n"
            "PREFILL 2461 tok in 2000.00 ms (1230.5 tok/s)\n")
        ck(pf_line == {"n": 2461, "ms": 2000.0, "tok_s": 1230.5}, "parse_prefill_line picks last PREFILL line")
        ck(parse_prefill_line("no prefill") is None, "missing PREFILL line returns None")
        dec_parsed = parse_decode_line("DECODE  1 tok in 5.00 ms (0.00 tok/s) [kv=f16, tp=1]\n")
        ck(dec_parsed == {"n": 1, "ms": 5.0, "tok_s": 0.0}, "parse_decode_line parses real DECODE line")
        ck(parse_tokens_line("TOKENS 1,2,3\nTEXT ignored\nTOKENS 424242\n") == [424242],
           "parse_tokens_line returns real last TOKENS id list")
        ck(parse_tokens_line("TOKENS \n") is None and parse_tokens_line("none") is None,
           "empty or missing TOKENS returns None")

        # ------------------------------------------------------------------
        # 8. Overall exit code logic, main() exit codes & latched fault receipts
        # ------------------------------------------------------------------
        ck(compute_overall_pass({"golden": {"pass": True}}, ["golden"], 0, True, True, None),
           "compute_overall_pass clean subset True")
        ck(not compute_overall_pass({"golden": {"pass": True}}, ["golden"], 1, False, True, None)
           and not compute_overall_pass({"golden": {"pass": True}}, ["golden"], 0, True, True, "abort"),
           "compute_overall_pass rejects faults or abort")

        orig_idle = bms.check_idle
        orig_health = bms.check_health
        try:
            bms.journal_cursor = lambda: "fake-cursor"  # type: ignore[assignment]
            bms.check_idle = lambda: None  # type: ignore[assignment]
            bms.check_health = lambda cur: None  # type: ignore[assignment]
            g_ns["journal_faults_since_or_raise"] = lambda cur: []

            with tempfile.TemporaryDirectory(prefix="muse_2ar_main_st_") as td:
                fake_bin = Path(td) / "b70_engine"
                fake_bin.write_bytes(b"fake-b70-engine " + b" ".join(WAVE2AS_BINARY_MARKERS))
                w2ar_only = (b"B70_MUSE_IQ_STRIP_Q8P B70_MUSE_IQ_STRIP_CHAIN_ALL "
                             b"IQ strip: iq_strip_q8p= chain_all=")
                w2ap_only = b"B70_MUSE_IQ_STRIP_Q8P IQ strip: iq_strip_q8p="
                old_bin = Path(td) / "b70_engine_2ar"
                old_bin.write_bytes(w2ar_only)

                # Wave-2AS binary marker preflight checks.
                ck(binary_wave2as_marker_errors(b" ".join(WAVE2AS_BINARY_MARKERS)) == [],
                   "Wave-2AS marker set passes binary_wave2as_marker_errors")
                ck(len(binary_wave2as_marker_errors(w2ar_only)) == 4
                   and any("NARROW_WK" in e for e in binary_wave2as_marker_errors(w2ar_only))
                   and any("q8p_narrow_stats" in e for e in binary_wave2as_marker_errors(w2ar_only)),
                   "Wave-2AR-only binary missing narrow + q8p_narrow_stats markers fails binary_wave2as_marker_errors")
                ck(len(binary_wave2as_marker_errors(w2ap_only)) >= 5, "Wave-2AP-only blob fails 2AS markers")
                try:
                    check_wave2as_binary(old_bin)
                    ck(False, "check_wave2as_binary must reject Wave-2AR-only binary")
                except RuntimeError as exc:
                    ck("not a Wave-2AS" in str(exc), "check_wave2as_binary raises clear Wave-2AS error")
                check_wave2as_binary(fake_bin)
                ck(True, "check_wave2as_binary accepts binary containing Wave-2AS markers")

                try:
                    main(["--binary", str(old_bin), "--out-dir", str(Path(td) / "should_not_exist")])
                    ck(False, "live main() must reject old binary at preflight")
                except RuntimeError:
                    ck(not (Path(td) / "should_not_exist").exists(),
                       "live main() rejects non-2AR binary before journal/GPU/run-dir work")

                fake_gguf = Path(td) / "model.gguf"
                fake_gguf.write_bytes(b"fake-gguf")
                orig_runners = {name: g_ns[f"run_{name}_section"] for name in ALL_SECTIONS}
                try:
                    for name in ALL_SECTIONS:
                        g_ns[f"run_{name}_section"] = lambda a, ld: {"pass": True}
                    common_args = ["--binary", str(fake_bin), "--out-dir", td, "--timeout", "5",
                                   "--gsq-model", str(fake_gguf), "--q5-model", str(fake_gguf),
                                   "--q4-model", str(fake_gguf), "--drafter", str(fake_gguf)]
                    orig_jf_main = g_ns["journal_faults_since_or_raise"]
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            rc_pass = main(["--sections", "all", *common_args])
                            ck(rc_pass == 0, "main() returns 0 for --sections all when all pass and faults==0")
                            rc_sub = main(["--sections", "iq_prefill,golden", *common_args])
                            ck(rc_sub == 0, "main() returns 0 on passing subset")

                            g_ns["run_golden_section"] = lambda a, ld: {"pass": False}
                            ck(main(["--sections", "iq_prefill,golden", *common_args]) == 1,
                               "main() returns 1 when a requested section fails")
                            g_ns["run_golden_section"] = lambda a, ld: {"pass": True}

                            g_ns["journal_faults_since_or_raise"] = lambda cur: ["xe: Fault response: -EFAULT"]
                            ck(main(["--sections", "iq_prefill,golden", *common_args]) == 1,
                               "main() returns 1 when journal delta has a fault even if sections pass")
                            g_ns["journal_faults_since_or_raise"] = orig_jf_main

                            def _raising_runner(a: Any, ld: Any) -> dict[str, Any]:
                                raise CampaignAbortError("simulated worker timeout")
                            g_ns["run_iq_prefill_section"] = _raising_runner
                            ck(main(["--sections", "iq_prefill,golden", *common_args]) == 1,
                               "main() returns 1 on CampaignAbortError")

                            def _stderr_fault_runner(a: Any, ld: Any) -> dict[str, Any]:
                                _FAULT_STATS["stderr_faults"] += 2
                                return {"pass": True}
                            g_ns["run_iq_prefill_section"] = _stderr_fault_runner
                            ck(main(["--sections", "iq_prefill,golden", *common_args]) == 1,
                               "main() returns 1 on stderr-only faults (TOTAL_NEW_GPU_FAULTS=2)")

                            def _unreaped_runner(a: Any, ld: Any) -> dict[str, Any]:
                                err_u = CampaignAbortError("unreaped worker")
                                err_u.unreaped_pid = 424242  # type: ignore[attr-defined]
                                raise err_u
                            g_ns["run_iq_prefill_section"] = _unreaped_runner
                            with contextlib.redirect_stdout(io.StringIO()):
                                rc_unr = main(["--sections", "iq_prefill", *common_args])
                            rec_files_u = list(Path(td).glob("run_*/receipt.json"))
                            rec_u = json.loads(max(rec_files_u, key=lambda p: p.stat().st_mtime_ns).read_text())
                            ck(rc_unr == 1 and rec_u["unreaped_pid"] == 424242,
                               "main() receipt preserves unreaped_pid when a section abort raises")
                            g_ns["journal_faults_since_or_raise"] = orig_jf_main

                            # GPU-fault abort with postflight journal read showing 0: latched faults preserved,
                            # stderr tallied once (never double-counted), never prints TOTAL_NEW_GPU_FAULTS=0.
                            g_ns["journal_faults_since_or_raise"] = lambda cur: []
                            def _gpu_fault_runner(a: Any, ld: Any) -> dict[str, Any]:
                                _FAULT_STATS["stderr_faults"] += 3
                                raise GpuFaultError("simulated live stderr fault", journal_faults=4, stderr_faults=3)
                            g_ns["run_iq_prefill_section"] = _gpu_fault_runner
                            buf_gf = io.StringIO()
                            with contextlib.redirect_stdout(buf_gf):
                                rc_gf = main(["--sections", "iq_prefill,golden", *common_args])
                            rec_files = list(Path(td).glob("run_*/receipt.json"))
                            newest_rec = json.loads(max(rec_files, key=lambda p: p.stat().st_mtime_ns).read_text())
                            ck(rc_gf == 1 and "TOTAL_NEW_GPU_FAULTS=0 " not in buf_gf.getvalue()
                               and "TOTAL_NEW_GPU_FAULTS=0\n" not in buf_gf.getvalue()
                               and newest_rec["total_new_gpu_faults"] == 7 and newest_rec["journal_faults"] == 4
                               and newest_rec["stderr_faults"] == 3 and newest_rec["pass"] is False
                               and newest_rec["gpu_fault_abort"] is not None,
                               "GPU-fault abort receipt preserves latched faults (j=4,s=3,total=7, no double count, never 0)")
                            _FAULT_STATS["stderr_faults"] = 0
                            g_ns["journal_faults_since_or_raise"] = orig_jf_main
                    finally:
                        g_ns["journal_faults_since_or_raise"] = orig_jf_main
                finally:
                    for name, fn in orig_runners.items():
                        g_ns[f"run_{name}_section"] = fn
                    _FAULT_STATS["stderr_faults"] = 0
        finally:
            bms.journal_cursor = orig_jcur  # type: ignore[assignment]
            bms.check_idle = orig_idle  # type: ignore[assignment]
            bms.check_health = orig_health  # type: ignore[assignment]

        # ------------------------------------------------------------------
        # 9. Environment sanitization
        # ------------------------------------------------------------------
        try:
            for k in SANITIZED_ENV_KEYS:
                os.environ[k] = "7"
            os.environ["B70_MUSE_SOME_UNLISTED_KNOB"] = "1"
            os.environ["ZE_AFFINITY_MASK"] = "3"
            os.environ["B70_PREFILL_CHUNK"] = "128"
            for k in ("B70_MUSE_IQ_STRIP_CHAIN_ALL", "B70_MUSE_IQ_STRIP_V2", "B70_MUSE_IQ_STRIP_P32",
                      "B70_MUSE_IQ_STRIP_Q8P", "B70_MUSE_IQ_STRIP_Q8P_MIN_M"):
                os.environ[k] = "0"
            env = make_clean_env({"B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_PROF": "1"})
            ck("B70_PREFILL_CHUNK" not in env and "B70_PREFILL_CHUNK" not in make_clean_env({"B70_PREFILL_CHUNK": "64"}),
               "B70_PREFILL_CHUNK stripped from inherited env and env_extra in make_clean_env")
            env_none = make_clean_env()
            ck(all(k not in env_none for k in ("B70_MUSE_IQ_STRIP_CHAIN_ALL", "B70_MUSE_IQ_STRIP_V2",
                                              "B70_MUSE_IQ_STRIP_P32", "B70_MUSE_IQ_STRIP_Q8P",
                                              "B70_MUSE_IQ_STRIP_Q8P_MIN_M", "B70_PREFILL_CHUNK")),
               "make_clean_env strips all IQ strip knobs and B70_PREFILL_CHUNK from inherited env")
            ck(env["B70_MUSE_IQ_STRIP_CHAIN_ALL"] == "1" and env["B70_PROF"] == "1",
               "explicit env_extra CHAIN_ALL override applied after sanitization")
            ck(env["ZE_AFFINITY_MASK"] == "0" and env["B70_PROMPT_LOOKUP"] == "0", "single-card ZE_AFFINITY_MASK forced 0")
            ck(make_clean_env()["B70_PROF"] == "0", "B70_PROF defaults to 0 for non-prof serve arms")
        finally:
            os.environ.clear()
            os.environ.update(saved_env)

        ck(validate_ready_config("@@READY mode=balanced mtp=0 spec=none kv=f16", "balanced", False, ["--temp", "0"]) == [],
           "plain non-draft @@READY accepted")
        ck(bool(validate_ready_config("@@READY mode=lossless mtp=0 spec=none", "balanced", False, ["--temp", "0"])),
           "mode mismatch in @@READY rejected")

        # ------------------------------------------------------------------
        # 10. Section orchestration tests with mocked arm runners
        # ------------------------------------------------------------------
        def _fake_banner_for_env(env_extra: dict[str, str], mode: str = "balanced") -> dict[str, Any]:
            q8p = int(env_extra.get("B70_MUSE_IQ_STRIP_Q8P", "1"))
            v2 = int(env_extra.get("B70_MUSE_IQ_STRIP_V2", "1"))
            chain_all = int(env_extra.get("B70_MUSE_IQ_STRIP_CHAIN_ALL", "1"))
            p32_flag = env_extra.get("B70_MUSE_IQ_STRIP_P32", "0") == "1"
            p256 = 1 if (v2 == 1 and not p32_flag) else 0
            q2k = 1 if (v2 == 1 and not p32_flag) else 0
            active = q8p if mode != "lossless" else 0
            eff_chain_all = chain_all if (v2 == 1 and not p32_flag) else 0
            return {"iq_strip_q8p": q8p, "v2": v2, "p256": p256, "chain_all": eff_chain_all,
                    "q2k": q2k, "min_m": 256, "active": active}

        def _regate(row: dict[str, Any], kw: dict[str, Any], **overrides: Any) -> dict[str, Any]:
            g_kw: dict[str, Any] = dict(
                expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"),
                expected_gen=kw.get("expected_gen"), allow_early_eos_jobs=kw.get("allow_early_eos_jobs"),
                expected_gumbel_flag=kw.get("expected_gumbel_flag"),
                expected_has_draft=(1 if kw.get("draft") is not None else 0),
                expected_dispatch_records=kw.get("expected_dispatch_records"),
                expected_narrow=kw.get("expected_narrow"), expected_q4k=kw.get("expected_q4k"),
                expected_narrow_dispatches=kw.get("expected_narrow_dispatches"),
            )
            g_kw.update(overrides)
            row["gate_ok"], row["gate_errors"] = evaluate_arm_gate(row, **g_kw)
            return row

        def _banners_for_kw(kw: dict[str, Any]) -> tuple[dict[str, int], dict[str, Any]]:
            ee = kw["env_extra"]
            nwk = int(ee.get("B70_MUSE_Q8P_NARROW_WK", "13"))
            raw_fast = int(ee.get("B70_MUSE_Q4K_RAW_FAST", "0"))
            raw_dpas = int(ee.get("B70_MUSE_Q4K_RAW_DPAS", "0")) if raw_fast else 0
            bn = narrow_banner(nwk, raw_fast, raw_dpas)
            mname = Path(kw["model"]).name
            is_ud = "q5.gguf" in mname or "q4.gguf" in mname
            permuted = 0 if is_ud else GSQ_Q4K_RAW_PERMUTED_COUNT * raw_fast
            return bn, q4k_banner(permuted, "on" if raw_dpas == 1 else "off")

        def _mock_stats_log_lines(ee: dict[str, str], iq_disp: int, narrow_disp: int) -> str:
            lines: list[str] = []
            if ee.get("B70_MUSE_IQ_STRIP_STATS") == "1":
                lines.append(f"[Muse] iq_strip_stats: dispatches={iq_disp}")
            if ee.get("B70_MUSE_IQ_STRIP_STATS") == "1" or ee.get("B70_MUSE_Q8P_NARROW_STATS") == "1":
                lines.append(f"[Muse] q8p_narrow_stats: dispatches={narrow_disp}")
            return "\n".join(lines) + ("\n" if lines else "")

        # Helper with exact run_serve_arm gate wiring; never synthesizes stats records unless STATS=1.
        def _fake_serve_row(kw: dict[str, Any], tps: float, gen_ids_for: Callable[[str, int], list[int]],
                            disp: int | None = None, dec_tps: float = 50.0) -> dict[str, Any]:
            ee = kw["env_extra"]
            jobs = {}
            for name, p_ids, gn in kw["jobs"]:
                gen = gen_ids_for(name, gn)
                jobs[name] = _synthetic_job(gen, gn, prefill_tok_s=tps, prompt_ids=p_ids)
                jobs[name]["decode_tok_s"] = dec_tps
            banner = _fake_banner_for_env(ee, kw.get("mode", "balanced"))
            if ee.get("B70_MUSE_IQ_STRIP_STATS") == "1":
                disp_list = []
                for _name, p_ids, _gn in kw["jobs"]:
                    d = disp if disp is not None else (
                        1000 if (banner["active"] and len(p_ids) >= int(banner.get("min_m") or 256)) else 0)
                    disp_list.append(d)
            else:
                disp_list = []
            row = _synthetic_row(jobs, vram=12.29, banner_iq=banner,
                                 dispatches=(disp_list[-1] if disp_list else None))
            row["iq_strip_dispatches_all"] = disp_list
            if ee.get("B70_MUSE_IQ_STRIP_STATS") == "1" or ee.get("B70_MUSE_Q8P_NARROW_STATS") == "1":
                nwk_env = int(ee.get("B70_MUSE_Q8P_NARROW_WK", "13"))
                nd_list = [0 if (kw.get("mode", "balanced") == "lossless" or nwk_env not in (13, 26)) else 40
                           for _ in kw["jobs"]]
            else:
                nd_list = []
            row["q8p_narrow_dispatches"] = nd_list[-1] if nd_list else None
            row["q8p_narrow_dispatches_all"] = nd_list
            row["banner_narrow"], row["banner_q4k"] = _banners_for_kw(kw)
            g_env = ee.get("B70_MUSE_DF2_GUMBEL")
            if g_env in ("0", "1"):
                row["banner_gumbel"] = "on" if g_env == "1" else "off"
                row["banner_gumbel_env"] = int(g_env)
            row["ready_spec"] = "dflash2" if kw.get("draft") is not None else "none"
            return _regate(row, kw)

        def _run_fake_iq_serve(kw: dict[str, Any]) -> dict[str, Any]:
            lname = Path(kw["log_path"]).name
            tps_map = {"A0": 1000.0, "B0": 1200.0, "B1": 1220.0, "A1": 1010.0}
            tps = 1150.0
            for lab, val in tps_map.items():
                if f"_{lab}_" in lname:
                    tps = val
            return _fake_serve_row(kw, tps, lambda name, gn: [42 + i for i in range(gn)])

        _st_kw_base = {
            "jobs": [("short", [1, 2], 16)], "mode": "balanced", "model": Path("/tmp/gsq.gguf"),
            "expected_dispatches": "zero",
        }
        _row_nostats = _fake_serve_row({**_st_kw_base, "env_extra": {"B70_MUSE_IQ_STRIP_STATS": "0"}}, 1000.0,
                                       lambda n, gn: list(range(gn)))
        _row_stats = _fake_serve_row({**_st_kw_base, "env_extra": {"B70_MUSE_IQ_STRIP_STATS": "1"}}, 1000.0,
                                     lambda n, gn: list(range(gn)))
        ck(_row_nostats["iq_strip_dispatches"] is None and _row_nostats["iq_strip_dispatches_all"] == []
           and _row_nostats["q8p_narrow_dispatches"] is None and not _row_nostats["gate_ok"]
           and _row_stats["iq_strip_dispatches"] == 0 and _row_stats["iq_strip_dispatches_all"] == [0]
           and _row_stats["gate_ok"],
           "self-test mock emits no dispatch records when STATS=0 and synthesizes them only when STATS=1")
        with tempfile.TemporaryDirectory(prefix="muse_2as_mock_stats_txt_") as td_ms:
            lp_ms = Path(td_ms) / "mock_stats.log"
            lp_ms.write_text(_mock_stats_log_lines({"B70_MUSE_Q8P_NARROW_STATS": "1"}, 10, 12), encoding="utf-8")
            det_ms = parse_log_details(lp_ms)
            ck(det_ms["iq_strip_dispatches"] is None and det_ms["iq_strip_dispatches_all"] == []
               and det_ms["q8p_narrow_dispatches"] == 12 and det_ms["q8p_narrow_dispatches_all"] == [12],
               "mock log text emits q8p_narrow_stats when Q8P_NARROW_STATS=1 without iq_strip_stats")
            lp_ms.write_text(_mock_stats_log_lines({"B70_MUSE_IQ_STRIP_STATS": "0"}, 10, 12), encoding="utf-8")
            det_ms0 = parse_log_details(lp_ms)
            ck(det_ms0["iq_strip_dispatches"] is None and det_ms0["q8p_narrow_dispatches"] is None
               and det_ms0["q8p_narrow_dispatches_all"] == [],
               "mock log text emits neither stats line when IQ_STRIP_STATS=0 and Q8P_NARROW_STATS unset")

        def _fake_prof_ok(**kw: Any) -> dict[str, Any]:
            ee = kw.get("env_extra", {})
            return {
                "gate_ok": True, "gate_errors": [], "prefill": {"n": len(kw["prompt_ids"]), "ms": 2000.0, "tok_s": 1230.5},
                "prof_found": True, "prof": {"steps": 8, "tokens": len(kw["prompt_ids"])}, "banner_iq": _fake_banner_for_env(ee),
                "prof_buckets": {b: {"ms_per_step": 1.0, "launches_per_step": 1.0, "launches": 8, "gbps": 100.0}
                                 for b in PROF_BUCKETS_OF_INTEREST},
            }

        orig_run_serve = g_ns["run_serve_arm"]
        orig_run_prof = g_ns["run_oneshot_prof_arm"]
        orig_tokenize_jobs = g_ns["tokenize_jobs_prompts"]
        orig_long_ids = g_ns["long_prompt_ids"]
        orig_niah_ids = g_ns["niah_prompt_ids"]
        orig_decode = bms.decode_tokens

        fake_models_args = argparse.Namespace(
            binary=Path("/bin/true"), gsq_model=Path("/tmp/gsq.gguf"), q5_model=Path("/tmp/q5.gguf"),
            q4_model=Path("/tmp/q4.gguf"), drafter=Path("/tmp/draft.gguf"),
            ctx=8192, timeout=30.0, cursor="selftest-cursor",
        )
        long_stub = {k: [500 + i for i in range(420)] for k in QUALITY_PROMPT_KEYS}
        try:
            g_ns["run_serve_arm"] = lambda **kw: _run_fake_iq_serve(kw)
            g_ns["run_oneshot_prof_arm"] = _fake_prof_ok
            g_ns["tokenize_jobs_prompts"] = lambda b, m: {"code": [1, 2], "math": [3, 4], "prose": [5, 6]}
            with tempfile.TemporaryDirectory(prefix="muse_2ar_orch_") as td, contextlib.redirect_stdout(io.StringIO()):
                ld = Path(td)
                # (a) iq_prefill happy path
                r_iq = run_iq_prefill_section(fake_models_args, ld)
                ck(r_iq["pass"] and r_iq["summary"]["mean_a"] == 1005.0 and r_iq["summary"]["mean_b"] == 1210.0,
                   "iq_prefill ABBA (CHAIN_ALL=0 vs 1) mean_a/mean_b computed from A0,B0,B1,A1")
                ck(r_iq["pass"] and r_iq["speed_gate_mean_b_gt_a"] and math.isclose(r_iq["speedup"], 1210.0 / 1005.0, rel_tol=1e-5)
                   and r_iq["gain_pct"] > 20.0, "iq_prefill speedup & gain_pct reported")
                ck(r_iq["chain_all_1_vs_wave2ar_baseline_ratio"] == round(1210.0 / WAVE2AR_CHAIN_ALL_BASELINE_TOK_S, 6),
                   "iq_prefill records chain_all_1_vs_wave2ar_baseline_ratio explicitly")
                ck(r_iq["vram_check"]["ok"] and r_iq["vram_check"]["vram_resolution_gib"] == 0.01
                   and r_iq["rb_equal"] and r_iq["b_rep_ok"] and r_iq["dispatches_positive_ok"],
                   "iq_prefill vram/rb_equal/b_rep_ok/dispatches>0 gates pass")
                ck(r_iq["v2_0_ref"]["gate_ok"] and len(r_iq["prof_2461"]) == 2
                   and set(r_iq["prof_2461_summary"]) == {"chain_all_0", "chain_all_1"},
                   "iq_prefill V2_0 reference and CHAIN_ALL 0/1 B70_PROF summaries included")

                # b_rep_ok False fails iq_prefill even when speed gate passes.
                def _b1_diverges(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    if "_B1_" in kw["log_path"].name:
                        j = r["jobs"]["P2048"]
                        new_ids = list(j["gen_ids"][:-1]) + [j["gen_ids"][-1] + 999]
                        r["jobs"]["P2048"] = _synthetic_job(new_ids, len(new_ids), prefill_tok_s=1220.0,
                                                           prompt_ids=[5, 6])
                    return r
                g_ns["run_serve_arm"] = _b1_diverges
                r_iq_brep = run_iq_prefill_section(fake_models_args, ld)
                ck(not r_iq_brep["pass"] and not r_iq_brep["b_rep_ok"] and r_iq_brep["speed_gate_mean_b_gt_a"],
                   "b_rep_ok == False fails iq_prefill section pass even when speed gate passes")

                # rb_equal False fails iq_prefill (A0 != A1).
                def _a1_diverges(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    if "_A1_" in kw["log_path"].name:
                        j = r["jobs"]["P2048"]
                        new_ids = list(j["gen_ids"][:-1]) + [j["gen_ids"][-1] + 555]
                        r["jobs"]["P2048"] = _synthetic_job(new_ids, len(new_ids), prefill_tok_s=1010.0,
                                                           prompt_ids=[5, 6])
                    return r
                g_ns["run_serve_arm"] = _a1_diverges
                r_iq_rb = run_iq_prefill_section(fake_models_args, ld)
                ck(not r_iq_rb["pass"] and not r_iq_rb["rb_equal"] and r_iq_rb["b_rep_ok"],
                   "rb_equal == False (A0 != A1) fails iq_prefill section pass")

                # Slower B fails; extra VRAM fails; zero dispatch fails; prof gate False fails.
                def _slow_b(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    if "_B0_" in kw["log_path"].name or "_B1_" in kw["log_path"].name:
                        r["jobs"]["P2048"]["prefill_tok_s"] = 800.0
                    return r
                g_ns["run_serve_arm"] = _slow_b
                ck(not run_iq_prefill_section(fake_models_args, ld)["pass"], "iq_prefill fails when mean(B) <= mean(A)")

                def _vram_b(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    if "_B0_" in kw["log_path"].name or "_B1_" in kw["log_path"].name:
                        r["vram_gib"] = 12.79
                        r["gate_ok"], r["gate_errors"] = evaluate_arm_gate(
                            r, expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"),
                            expected_dispatch_records=kw.get("expected_dispatch_records"))
                    return r
                g_ns["run_serve_arm"] = _vram_b
                r_iq_vr = run_iq_prefill_section(fake_models_args, ld)
                ck(not r_iq_vr["pass"] and not r_iq_vr["vram_check"]["ok"], "iq_prefill fails on extra VRAM in B")

                def _zero_disp_b(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    if "_B0_" in kw["log_path"].name:
                        r["iq_strip_dispatches"] = 0
                        r["gate_ok"], r["gate_errors"] = evaluate_arm_gate(
                            r, expected_banner=kw.get("expected_banner"), expected_dispatches="positive",
                            expected_dispatch_records=1)
                    return r
                g_ns["run_serve_arm"] = _zero_disp_b
                r_iq_zd = run_iq_prefill_section(fake_models_args, ld)
                ck(not r_iq_zd["pass"] and not r_iq_zd["dispatches_positive_ok"],
                   "iq_prefill fails when an active arm reports dispatches=0")

                def _prof_not_found(**kw: Any) -> dict[str, Any]:
                    p = _fake_prof_ok(**kw)
                    p["gate_ok"] = False
                    p["prof_found"] = False
                    return p
                g_ns["run_serve_arm"] = lambda **kw: _run_fake_iq_serve(kw)
                g_ns["run_oneshot_prof_arm"] = _prof_not_found
                ck(not run_iq_prefill_section(fake_models_args, ld)["pass"],
                   "iq_prefill fails when one-shot prof gate fails (prof found False)")
                g_ns["run_oneshot_prof_arm"] = _fake_prof_ok

                # Pre-launch context check in iq_prefill (no launches when ctx too small).
                calls_before: list[str] = []
                g_ns["run_serve_arm"] = lambda **kw: calls_before.append("serve")  # type: ignore[assignment]
                try:
                    run_iq_prefill_section(argparse.Namespace(**{**vars(fake_models_args), "ctx": 2050}), ld)
                    ck(False, "iq_prefill ctx < 2048+16 must raise")
                except ValueError:
                    ck(calls_before == [], "iq_prefill checks context >= prompt_len+gen before any serve launch")

                def _iq_bad_narrow_b(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    if "_B0_" in kw["log_path"].name:
                        r["banner_narrow"] = narrow_banner(0, 1, 0)
                        _regate(r, kw)
                    return r
                g_ns["run_serve_arm"] = _iq_bad_narrow_b
                ck(not run_iq_prefill_section(fake_models_args, ld)["pass"],
                   "iq_prefill fails closed when narrow banner narrow_wk != 13 on B arm")

                def _iq_missing_q4k_b(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    if "_B1_" in kw["log_path"].name:
                        r["banner_q4k"] = None
                        _regate(r, kw)
                    return r
                g_ns["run_serve_arm"] = _iq_missing_q4k_b
                ck(not run_iq_prefill_section(fake_models_args, ld)["pass"],
                   "iq_prefill fails closed when Q4K_raw banner missing on B arm")

                # gsq_decode_df2 section: DF2 bal narrow_wk ABBA, DF2 LL raw_fast parity, P2048 dpas/raw_fast ABBA.
                def _fake_gsq_df2_serve(kw: dict[str, Any], mut: str | None = None) -> dict[str, Any]:
                    lname = Path(kw["log_path"]).name
                    ee = kw["env_extra"]
                    wk_val = int(ee.get("B70_MUSE_Q8P_NARROW_WK", "0"))
                    fast = int(ee.get("B70_MUSE_Q4K_RAW_FAST", "0"))
                    dec_tps = (60.0 if wk_val != 0 else 50.0) if lname.startswith("gsq_df2_bal_") else (
                        55.0 if fast == 1 else 50.0)
                    pf_tps = 1000.0
                    r = _fake_serve_row(kw, pf_tps, lambda n, gn: [7000 + i for i in range(gn)], dec_tps=dec_tps)
                    if mut == "bal_narrow_zero_on_b" and lname.startswith("gsq_df2_bal_narrow_wk_B0_"):
                        r["q8p_narrow_dispatches"] = 0
                        r["q8p_narrow_dispatches_all"] = [0] * len(r["jobs"])
                        _regate(r, kw)
                    elif mut == "bal_narrow_pos_on_a" and lname.startswith("gsq_df2_bal_narrow_wk_A0_"):
                        r["q8p_narrow_dispatches"] = 7
                        r["q8p_narrow_dispatches_all"] = [7] * len(r["jobs"])
                        _regate(r, kw)
                    elif mut in ("bal_rep_a", "bal_rep_b") and lname in (
                            "gsq_df2_bal_narrow_wk_A1_wk0.log", "gsq_df2_bal_narrow_wk_B1_wk13.log"):
                        if (mut == "bal_rep_a") == lname.startswith("gsq_df2_bal_narrow_wk_A1_"):
                            j_new = _synthetic_job([654321 + i for i in range(128)], 128,
                                                   prompt_ids=kw["jobs"][0][1])
                            j_new["decode_tok_s"] = dec_tps
                            r["jobs"]["code"] = j_new
                    elif mut == "ll_sha" and lname == "gsq_df2_ll_rawfast_B0_fast1.log":
                        r["jobs"]["math"] = _synthetic_job([7000 + i for i in range(127)] + [7999], 128,
                                                          prompt_ids=kw["jobs"][0][1])
                        r["jobs"]["math"]["decode_tok_s"] = dec_tps
                    elif mut == "plain_prefix" and lname == "gsq_df2_ll_plain_ref.log":
                        r["jobs"]["math"] = _synthetic_job([6999] + [7000 + i for i in range(1, 128)], 128,
                                                          prompt_ids=kw["jobs"][0][1])
                    elif mut == "narrow_banner" and "_B0_" in lname and lname.startswith("gsq_df2_bal_"):
                        r["banner_narrow"] = narrow_banner(0, 1, 0)
                        _regate(r, kw)
                    elif mut == "q4k_missing" and lname == "gsq_p2048_dpas_A0.log":
                        r["banner_q4k"] = None
                        _regate(r, kw)
                    elif mut == "q4k_dpas_cfg" and lname == "gsq_p2048_dpas_B0.log":
                        r["banner_q4k"] = q4k_banner(GSQ_Q4K_RAW_PERMUTED_COUNT, "off")
                        _regate(r, kw)
                    elif mut == "dpas_nonreg" and lname in ("gsq_p2048_dpas_B0.log", "gsq_p2048_dpas_B1.log"):
                        r["jobs"]["P2048"]["prefill_tok_s"] = 800.0
                    elif mut == "gumbel_banner" and lname.startswith("gsq_df2_ll_rawfast_"):
                        r["banner_gumbel"] = "off"
                        r["banner_gumbel_env"] = 0
                        _regate(r, kw)
                    return r

                g_ns["run_serve_arm"] = lambda **kw: _fake_gsq_df2_serve(kw)
                r_gd = run_gsq_decode_df2_section(fake_models_args, ld)
                ck(r_gd["pass"] and r_gd["df2_bal_narrow_wk"]["pass"]
                   and r_gd["df2_bal_narrow_wk"]["b_wk"] == 13
                   and r_gd["df2_bal_narrow_wk"]["repeatability_ok"]
                   and r_gd["df2_bal_narrow_wk"]["runs"][0]["iq_strip_dispatches"] == 0
                   and r_gd["df2_bal_narrow_wk"]["runs"][1]["iq_strip_dispatches"] == 0
                   and r_gd["df2_bal_narrow_wk"]["runs"][1]["q8p_narrow_dispatches"] > 0
                   and r_gd["df2_bal_narrow_wk"]["runs"][0]["q8p_narrow_dispatches"] == 0
                   and r_gd["df2_bal_narrow_wk"]["runs"][1]["banner_narrow"]["q4k_raw_fast"] == 0
                   and r_gd["df2_bal_narrow_wk"]["runs"][1]["banner_q4k"]["q4k_raw_permuted"] == 0
                   and r_gd["df2_bal_narrow_wk"]["summary"]["ratio"] is not None
                   and r_gd["df2_ll_raw_fast"]["pass"] and r_gd["df2_ll_raw_fast"]["sha256_exact_match"]
                   and r_gd["df2_ll_raw_fast"]["df2_plain_prefix_parity"]
                   and r_gd["p2048_dpas_abba"]["pass"] and r_gd["p2048_raw_fast_abba"]["pass"],
                   "gsq_decode_df2 passes all four sub-ABBA/parity blocks with narrow/q4k banners verified")
                ck(math.isclose(r_gd["df2_bal_narrow_wk"]["speedup"], 1.2, rel_tol=1e-6),
                   "gsq_decode_df2 bal narrow_wk speedup computed from decode_tok_s ABBA means")

                args_wk26 = argparse.Namespace(**{**vars(fake_models_args), "narrow_wk_cand": "26"})
                r_gd26 = run_gsq_decode_df2_section(args_wk26, ld)
                ck(r_gd26["pass"] and r_gd26["df2_bal_narrow_wk"]["b_wk"] == 26,
                   "gsq_decode_df2 supports narrow_wk_cand=26 with matching narrow_wk=26 banner")

                gd_calls: list[str] = []
                g_ns["run_serve_arm"] = lambda **kw: gd_calls.append("serve")  # type: ignore[assignment]
                try:
                    run_gsq_decode_df2_section(argparse.Namespace(**{**vars(fake_models_args), "narrow_wk_cand": "7"}), ld)
                    ck(False, "gsq_decode_df2 must reject narrow_wk_cand=7")
                except ValueError:
                    ck(gd_calls == [], "gsq_decode_df2 rejects invalid narrow_wk_cand before any serve launch")
                try:
                    run_gsq_decode_df2_section(argparse.Namespace(**{**vars(fake_models_args), "ctx": 2050}), ld)
                    ck(False, "gsq_decode_df2 must reject ctx < 2048+8")
                except ValueError:
                    ck(gd_calls == [], "gsq_decode_df2 checks context budget before any serve launch")

                for mut_kind, sub_key, sub_field in (
                    ("ll_sha", "df2_ll_raw_fast", "sha256_exact_match"),
                    ("plain_prefix", "df2_ll_raw_fast", "df2_plain_prefix_parity"),
                    ("narrow_banner", "df2_bal_narrow_wk", "pass"),
                    ("bal_narrow_zero_on_b", "df2_bal_narrow_wk", "pass"),
                    ("bal_narrow_pos_on_a", "df2_bal_narrow_wk", "pass"),
                    ("bal_rep_a", "df2_bal_narrow_wk", "repeat_a0_a1_ok"),
                    ("bal_rep_b", "df2_bal_narrow_wk", "repeat_b0_b1_ok"),
                    ("q4k_missing", "p2048_dpas_abba", "pass"),
                    ("q4k_dpas_cfg", "p2048_dpas_abba", "pass"),
                    ("dpas_nonreg", "p2048_dpas_abba", "nonreg_ok"),
                    ("gumbel_banner", "df2_ll_raw_fast", "pass"),
                ):
                    g_ns["run_serve_arm"] = (lambda m: lambda **kw: _fake_gsq_df2_serve(kw, m))(mut_kind)
                    r_mut = run_gsq_decode_df2_section(fake_models_args, ld)
                    ck(not r_mut["pass"] and not r_mut[sub_key][sub_field],
                       f"gsq_decode_df2 fails closed on {mut_kind} ({sub_key}.{sub_field}=False)")
                g_ns["run_serve_arm"] = lambda **kw: _fake_gsq_df2_serve(kw)

                # (b) quality section: (a) long prompts + (b) NIAH hard gate.
                niah_state = {"c0": "good", "c1": "good"}

                def _fake_serve_quality(**kw: Any) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    legacy = int(ee.get("B70_MUSE_Q8P_NARROW_WK", "13")) == 0
                    def _gen_for(name: str, gn: int) -> list[int]:
                        if name == "niah":
                            base = 80000 if legacy else 90000
                            return [base + i for i in range(gn)]
                        return [(1000 + i if legacy else 1000 + i // 2) for i in range(gn)]
                    row = _fake_serve_row(kw, 1100.0, _gen_for)
                    row["allow_early_eos_jobs"] = kw.get("allow_early_eos_jobs")
                    return _regate(row, kw)

                def _fake_decode_quality(b: str, m: str, ids: list[int], env: dict[str, str], eos: bool = False) -> str:
                    if ids and ids[0] in (80000, 90000):
                        mode = niah_state["c0"] if ids[0] == 80000 else niah_state["c1"]
                        return f"Passcode: {NIAH_NEEDLE}\n" if mode == "good" else "Passcode: ARCANE-KEY-9999-WRONG\n"
                    return ("Clean coherent explanation of intervals and arithmetic steps with examples and units.")

                g_ns["run_serve_arm"] = _fake_serve_quality
                g_ns["long_prompt_ids"] = lambda b, m, kind, min_tokens=300: list(long_stub[kind])
                g_ns["niah_prompt_ids"] = lambda b, m, min_tokens=NIAH_MIN_TOKENS, needle=NIAH_NEEDLE: [
                    3000 + (i % 50) for i in range(max(min_tokens, 1100))
                ]
                bms.decode_tokens = _fake_decode_quality  # type: ignore[assignment]
                r_q = run_quality_section(fake_models_args, ld)
                ck(r_q["pass"] and len(r_q["warnings"]) == 3 and all(v["diverged"] for v in r_q["per_prompt"].values()),
                   "quality (a) passes with 3 divergence warnings and logs prefix_agr/jaccard/diverged")
                ck(r_q["niah"]["pass"] and r_q["niah"]["niah_pass_legacy_off"] and r_q["niah"]["niah_pass_w2as_default"]
                   and r_q["niah"]["prompt_tokens"] >= NIAH_MIN_TOKENS
                   and r_q["niah"]["w2as_default"]["raw_snippet"]
                   and len(r_q["niah"]["w2as_default"]["text_sha256"]) == 64,
                   "quality (b) NIAH passes when legacy_off and w2as_default emit exact needle and records snippet+SHA")
                ck(r_q["runs"]["w2as_default"]["banner_narrow"] == narrow_banner(13, 0, 0)
                   and r_q["runs"]["w2as_default"]["banner_q4k"] == q4k_banner(0, "off"),
                   "quality w2as_default expects default Q4K_RAW_FAST=0 banners (narrow13, q4k_raw_fast=0, permuted=0)")
                niah_eos_seen: list[Any] = []
                niah_eos_opts: dict[str, Any] = {"on": True, "eos": True}

                def _fake_serve_quality_eos(**kw: Any) -> dict[str, Any]:
                    if [j[0] for j in kw["jobs"]] == ["niah"]:
                        niah_eos_seen.append(kw.get("allow_early_eos_jobs"))
                        if niah_eos_opts["on"]:
                            ids = [95000 + i for i in range(10)]
                            jobs = {"niah": _synthetic_job(ids, 64, eos=niah_eos_opts["eos"])}
                            row = _synthetic_row(jobs, vram=12.29, banner_iq=_fake_banner_for_env(kw["env_extra"]),
                                                 dispatches=200)
                            row["banner_narrow"], row["banner_q4k"] = _banners_for_kw(kw)
                            row["iq_strip_dispatches_all"] = [200]
                            return _regate(row, kw, expected_dispatches="positive")
                    return _fake_serve_quality(**kw)

                g_ns["run_serve_arm"] = _fake_serve_quality_eos
                bms.decode_tokens = lambda b, m, ids, env, eos=False: (  # type: ignore[assignment]
                    NIAH_NEEDLE + "\n" if ids and 95000 <= ids[0] < 95010 else _fake_decode_quality(b, m, ids, env, eos))
                r_q_eos = run_quality_section(fake_models_args, ld)
                ck(r_q_eos["pass"] and r_q_eos["niah"]["pass"] and niah_eos_seen == [{"niah"}, {"niah"}],
                   "quality NIAH passes short early-EOS output with allow_early_eos_jobs={'niah'} on both arms")
                niah_eos_opts["eos"] = False
                r_q_noeos = run_quality_section(fake_models_args, ld)
                ck(not r_q_noeos["pass"] and not r_q_noeos["niah"]["pass"],
                   "quality NIAH rejects short non-EOS truncation even with allow_early_eos_jobs={'niah'}")
                g_ns["run_serve_arm"] = _fake_serve_quality
                bms.decode_tokens = _fake_decode_quality  # type: ignore[assignment]

                # NIAH HARD FAIL when w2as_default misses needle.
                niah_state["c1"] = "bad"
                r_q_n1 = run_quality_section(fake_models_args, ld)
                ck(not r_q_n1["pass"] and not r_q_n1["niah"]["pass"] and not r_q_n1["niah"]["niah_pass_w2as_default"],
                   "NIAH HARD FAIL when w2as_default misses exact needle string")
                niah_state["c1"] = "good"
                niah_state["c0"] = "bad"
                r_q_n0 = run_quality_section(fake_models_args, ld)
                ck(not r_q_n0["pass"] and not r_q_n0["niah"]["pass"] and not r_q_n0["niah"]["niah_pass_legacy_off"],
                   "NIAH HARD FAIL when legacy_off misses exact needle string")
                niah_state["c0"] = "good"

                # Degeneracy fails quality (a).
                bms.decode_tokens = lambda b, m, ids, env, eos=False: (  # type: ignore[assignment]
                    "\ufffd" * 10 if not (ids and ids[0] in (80000, 90000)) else f"{NIAH_NEEDLE}\n")
                ck(not run_quality_section(fake_models_args, ld)["pass"],
                   "quality (a) fails on U+FFFD degeneracy even when NIAH passes")
                bms.decode_tokens = _fake_decode_quality  # type: ignore[assignment]

                # Per-job dispatch records & min_m=256 enforcement in quality.
                def _quality_one_record(**kw: Any) -> dict[str, Any]:
                    r = _fake_serve_quality(**kw)
                    if len(kw["jobs"]) > 1:
                        r["iq_strip_dispatches_all"] = [500]
                        _regate(r, kw)
                    return r
                g_ns["run_serve_arm"] = _quality_one_record
                r_q_1rec = run_quality_section(fake_models_args, ld)
                ck(not r_q_1rec["pass"] and not r_q_1rec["runs"]["w2as_default"]["gate_ok"],
                   "quality fails when expected_dispatch_records not met (1 record for 3 jobs)")

                def _quality_bad_minm(**kw: Any) -> dict[str, Any]:
                    r = _fake_serve_quality(**kw)
                    r["banner_iq"] = {**r["banner_iq"], "min_m": 128}
                    _regate(r, kw)
                    return r
                g_ns["run_serve_arm"] = _quality_bad_minm
                ck(not run_quality_section(fake_models_args, ld)["pass"], "quality rejects min_m != 256 banner")

                # Quality context check before launch.
                q_calls: list[str] = []
                g_ns["run_serve_arm"] = lambda **kw: q_calls.append("serve")  # type: ignore[assignment]
                try:
                    run_quality_section(argparse.Namespace(**{**vars(fake_models_args), "ctx": 460}), ld)
                    ck(False, "quality ctx < prompt+gen must raise")
                except ValueError:
                    ck(q_calls == [], "quality context budget checked before any serve launch")

                def _quality_bad_q4k(**kw: Any) -> dict[str, Any]:
                    r = _fake_serve_quality(**kw)
                    r["banner_q4k"] = (q4k_banner(GSQ_Q4K_RAW_PERMUTED_COUNT, "off")
                                       if "w2as_default" in Path(kw["log_path"]).name else r["banner_q4k"])
                    _regate(r, kw)
                    return r
                g_ns["run_serve_arm"] = _quality_bad_q4k
                ck(not run_quality_section(fake_models_args, ld)["pass"],
                   "quality fails closed on w2as_default q4k_raw_permuted banner mismatch")

                # (c) ll_parity: exact match + active=0 + dispatches=0.
                def _fake_ll_serve(kw: dict[str, Any], mutate: str | None = None) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    nwk = int(ee.get("B70_MUSE_Q8P_NARROW_WK", "13"))
                    mutate_this = (mutate == "sha" and nwk == 13)
                    row = _fake_serve_row(kw, 900.0, lambda n, gn: list(range(900 if mutate_this else 700,
                                                                            (900 if mutate_this else 700) + gn)))
                    if mutate == "active":
                        row["banner_iq"]["active"] = 1
                        _regate(row, kw)
                    if mutate == "disp":
                        row["iq_strip_dispatches"] = 5
                        _regate(row, kw)
                    if mutate == "narrow_disp":
                        row["q8p_narrow_dispatches"] = 3
                        row["q8p_narrow_dispatches_all"] = [3] * len(row["jobs"])
                        _regate(row, kw)
                    return row

                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw)
                r_ll = run_ll_parity_section(fake_models_args, ld)
                ck(r_ll["pass"] and r_ll["sha256_exact_match"] and r_ll["active_values"] == [0, 0]
                   and r_ll["dispatches_values"] == [0, 0] and r_ll["q8p_narrow_dispatches_values"] == [0, 0],
                   "ll_parity NARROW_WK=0 vs 13 exact match + active=0 + disp=0 + narrow_disp=0 passes")
                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw, mutate="narrow_disp")
                ck(not run_ll_parity_section(fake_models_args, ld)["pass"],
                   "ll_parity fails when q8p_narrow_dispatches>0 in lossless")
                ll_seen_envs: list[dict[str, str]] = []

                def _ll_capture_env(**kw: Any) -> dict[str, Any]:
                    ll_seen_envs.append(dict(kw["env_extra"]))
                    return _fake_ll_serve(kw)
                g_ns["run_serve_arm"] = _ll_capture_env
                run_ll_parity_section(fake_models_args, ld)
                ck([int(e["B70_MUSE_Q8P_NARROW_WK"]) for e in ll_seen_envs] == [0, 13]
                   and all("B70_MUSE_Q4K_RAW_FAST" not in e or e["B70_MUSE_Q4K_RAW_FAST"] == "0" for e in ll_seen_envs)
                   and all(e.get("B70_MUSE_IQ_STRIP_STATS") == "1" for e in ll_seen_envs),
                   "ll_parity launches NARROW_WK=0 and 13 with RAW_FAST default 0 and IQ_STRIP_STATS=1")
                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw, mutate="sha")
                ck(not run_ll_parity_section(fake_models_args, ld)["pass"], "ll_parity fails on token SHA difference")
                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw, mutate="active")
                ck(not run_ll_parity_section(fake_models_args, ld)["pass"], "ll_parity fails when active=1 in lossless")
                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw, mutate="disp")
                ck(not run_ll_parity_section(fake_models_args, ld)["pass"], "ll_parity fails when dispatches>0 in lossless")
                ll_rec_kws: list[Any] = []

                def _fake_ll_records(kw: dict[str, Any], rec_kind: str | None = None) -> dict[str, Any]:
                    ll_rec_kws.append(kw.get("expected_dispatch_records"))
                    r = _fake_ll_serve(kw)
                    if rec_kind == "missing":
                        r["iq_strip_dispatches_all"] = []
                    elif rec_kind == "duplicate":
                        r["iq_strip_dispatches_all"] = [0, 0]
                    if rec_kind is not None:
                        _regate(r, kw)
                    return r

                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_records(kw)
                ck(run_ll_parity_section(fake_models_args, ld)["pass"] and ll_rec_kws == [1, 1],
                   "ll_parity passes expected_dispatch_records=len(jobs)=1 on both arms")
                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_records(kw, "missing")
                ck(not run_ll_parity_section(fake_models_args, ld)["pass"],
                   "ll_parity rejects missing dispatch record when expected_dispatch_records=1")
                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_records(kw, "duplicate")
                ck(not run_ll_parity_section(fake_models_args, ld)["pass"],
                   "ll_parity rejects duplicate dispatch record when expected_dispatch_records=1")

                # (d) golden section with mocked runner matching golden SHAs and banner chain_all=1, min_m=256.
                def _fake_golden_serve(kw: dict[str, Any], bad_code: bool = False, chain_all_banner: int = 1) -> dict[str, Any]:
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
                                                    "chain_all": chain_all_banner, "min_m": 256},
                                         dispatches=0)
                    row["banner_narrow"] = narrow_banner(13, 0, 0)
                    row["banner_q4k"] = q4k_banner(0, "off")
                    row["iq_strip_dispatches_all"] = [0] * len(jobs)
                    row["q8p_narrow_dispatches"] = 0
                    row["q8p_narrow_dispatches_all"] = [0] * len(jobs)
                    if draft is not None:
                        row["banner_gumbel"] = "on"
                        row["banner_gumbel_env"] = 1
                        row["ready_spec"] = "dflash2"
                    return _regate(row, kw)

                g_ns["run_serve_arm"] = lambda **kw: _fake_golden_serve(kw)
                r_g = run_golden_section(fake_models_args, ld)
                ck(r_g["pass"] and r_g["models"]["UD-Q5_K_XL"]["shas_ok"] and r_g["models"]["UD-Q4_K_XL"]["pass"],
                   "golden section passes with exact SHAs, P4096_prose early EOS and chain_all=1 banner")
                g_ns["run_serve_arm"] = lambda **kw: _fake_golden_serve(kw, bad_code=True)
                ck(not run_golden_section(fake_models_args, ld)["pass"], "golden section fails on corrupted code SHA")
                g_ns["run_serve_arm"] = lambda **kw: _fake_golden_serve(kw, chain_all_banner=0)
                ck(not run_golden_section(fake_models_args, ld)["pass"], "golden section requires banner chain_all=1")

                def _fake_golden_bad_q4k(**kw: Any) -> dict[str, Any]:
                    r = _fake_golden_serve(kw)
                    r["banner_q4k"] = q4k_banner(GSQ_Q4K_RAW_PERMUTED_COUNT, "off")
                    return _regate(r, kw)
                g_ns["run_serve_arm"] = _fake_golden_bad_q4k
                ck(not run_golden_section(fake_models_args, ld)["pass"],
                   "golden fails closed on q4k_raw_permuted=4 UD banner (expected 0)")

                def _fake_golden_missing_narrow(**kw: Any) -> dict[str, Any]:
                    r = _fake_golden_serve(kw)
                    r["banner_narrow"] = None
                    return _regate(r, kw)
                g_ns["run_serve_arm"] = _fake_golden_missing_narrow
                ck(not run_golden_section(fake_models_args, ld)["pass"],
                   "golden fails closed on missing Q8P narrow banner")
                golden_rec_kws: list[Any] = []

                def _fake_golden_records(kw: dict[str, Any], rec_mut: tuple[str, str] | None = None) -> dict[str, Any]:
                    golden_rec_kws.append(kw.get("expected_dispatch_records"))
                    r = _fake_golden_serve(kw)
                    arm_kind = "df2" if kw.get("draft") is not None else "plain"
                    if rec_mut is not None and rec_mut[0] == arm_kind:
                        r["iq_strip_dispatches_all"] = (
                            [] if rec_mut[1] == "missing" else [0] * (len(r["jobs"]) + 1))
                        _regate(r, kw)
                    return r

                g_ns["run_serve_arm"] = lambda **kw: _fake_golden_records(kw)
                golden_rec_kws.clear()
                ck(run_golden_section(fake_models_args, ld)["pass"] and golden_rec_kws == [5, 1, 5, 1],
                   "golden passes expected_dispatch_records=5 on plain and len(df2_jobs)=1 on DF2 arms")
                for target_arm in ("plain", "df2"):
                    for bad_kind in ("missing", "duplicate"):
                        g_ns["run_serve_arm"] = lambda **kw: _fake_golden_records(kw, (target_arm, bad_kind))
                        ck(not run_golden_section(fake_models_args, ld)["pass"],
                           f"golden rejects {bad_kind} dispatch record on {target_arm} arm")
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

                # (f) rollback checks: narrow_wk=0, q4k_raw_fast=0, chain_all=0, V2=0 and Q8P=0 banners + parity.
                p2048_ids = bms.unique_long([5, 6], 2048, 2048)

                def _tokens_for_rb_env(ee: dict[str, str], job_name: str, gn: int,
                                       mode: str = "balanced") -> list[int]:
                    if mode == "lossless":
                        base = 50000 + (sum(ord(c) for c in job_name) % 1000)
                        return [base + i for i in range(gn)]
                    nwk = int(ee.get("B70_MUSE_Q8P_NARROW_WK", "13"))
                    ca = int(ee.get("B70_MUSE_IQ_STRIP_CHAIN_ALL", "1"))
                    v2 = int(ee.get("B70_MUSE_IQ_STRIP_V2", "1"))
                    q8p = int(ee.get("B70_MUSE_IQ_STRIP_Q8P", "1"))
                    base = (10000 + 1000 * (1 if nwk == 0 else 0) + 100 * (1 - ca)
                            + 17 * (1 - v2) + 5 * (1 - q8p))
                    return [base + i for i in range(gn)]

                def _fake_rb_serve(kw: dict[str, Any], *, nw_diff: bool = False, rf_diff: bool = False,
                                   q8p_unstable: bool = False, v2_diff: bool = False,
                                   ca0_diff: bool = False) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    lname = Path(kw["log_path"]).name
                    jname, _, gn = kw["jobs"][0]
                    gen = _tokens_for_rb_env(ee, jname, gn, kw.get("mode", "balanced"))
                    if nw_diff and lname == "rollback_nw_0.log":
                        gen = [61000 + i for i in range(gn)]
                    if rf_diff and lname == "rollback_raw_fast_0.log":
                        gen = [62000 + i for i in range(gn)]
                    if q8p_unstable and lname == "rollback_q8p_0.log":
                        gen = [7100 + i for i in range(gn)]
                    if v2_diff and lname == "rollback_v2_0.log":
                        gen = [8100 + i for i in range(gn)]
                    if ca0_diff and lname == "rollback_chain_all_0.log":
                        gen = [130 + i for i in range(gn)]
                    return _fake_serve_row(kw, 1000.0, lambda n, g: gen)

                # Fresh cached refs matching rollback prompt SHAs and rollback token math.
                fake_models_args_fresh = argparse.Namespace(
                    **{k: v for k, v in vars(fake_models_args).items()
                       if not k.startswith("_iq_prefill_") and k != "_ll_parity_nw0"})
                a0_job = _synthetic_job(
                    _tokens_for_rb_env({"B70_MUSE_IQ_STRIP_CHAIN_ALL": "0", "B70_MUSE_IQ_STRIP_V2": "1"}, "P2048", 16),
                    16, prompt_ids=p2048_ids)
                fake_models_args_fresh._iq_prefill_a_ref = (
                    {"P2048": a0_job}, {"P2048": a0_job}, True,
                )
                fake_models_args_fresh._iq_prefill_v2_0_ref = (
                    {"P2048": _synthetic_job(
                        _tokens_for_rb_env({"B70_MUSE_IQ_STRIP_CHAIN_ALL": "0", "B70_MUSE_IQ_STRIP_V2": "0"}, "P2048", 16),
                        16, prompt_ids=p2048_ids)},
                    True,
                )
                fake_models_args_fresh._ll_parity_nw0 = (
                    {"long_prose": _synthetic_job(
                        _tokens_for_rb_env({}, "long_prose", 32, "lossless"), 32, prompt_ids=long_stub["prose"])},
                    True,
                )

                g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)
                r_rb = run_rollback_section(fake_models_args_fresh, ld)
                ck(r_rb["pass"] and set(r_rb["checks"]) == {
                    "narrow_wk_0_rollback", "q4k_raw_fast_0_rollback", "chain_all_0_rollback",
                    "iq_strip_v2_0_rollback", "iq_strip_q8p_0_rollback"}
                   and all(c["pass"] for c in r_rb["checks"].values())
                   and r_rb["checks"]["narrow_wk_0_rollback"]["narrow_wk"] == 0
                   and r_rb["checks"]["narrow_wk_0_rollback"]["q4k_raw_fast"] == 0
                   and r_rb["checks"]["narrow_wk_0_rollback"]["q8p_narrow_dispatches"] == 0
                   and r_rb["checks"]["q4k_raw_fast_0_rollback"]["q4k_raw_permuted"] == 0
                   and r_rb["checks"]["q4k_raw_fast_0_rollback"]["ref_source"] == "ll_parity_narrow_wk_0"
                   and r_rb["checks"]["iq_strip_q8p_0_rollback"]["iq_strip_q8p"] == 0
                   and r_rb["checks"]["iq_strip_q8p_0_rollback"]["active"] == 0
                   and r_rb["checks"]["iq_strip_q8p_0_rollback"]["dispatches"] == 0
                   and r_rb["checks"]["chain_all_0_rollback"]["chain_all"] == 0
                   and r_rb["checks"]["chain_all_0_rollback"]["ref_source"] == "iq_prefill_A0_and_A1"
                   and r_rb["checks"]["iq_strip_v2_0_rollback"]["ref_source"] == "iq_prefill_V2_0"
                   and r_rb["total_new_gpu_faults"] == 0,
                   "rollback passes narrow_wk=0/raw_fast=0/chain_all=0/V2=0/Q8P=0 checks with cached refs and 0 faults")

                def _rb_banner_mut(kw: dict[str, Any], bad: str) -> dict[str, Any]:
                    r = _fake_rb_serve(kw)
                    lname = Path(kw["log_path"]).name
                    touched = False
                    if bad == "nw0_banner_wk13" and lname == "rollback_nw_0.log":
                        r["banner_narrow"] = {**r["banner_narrow"], "narrow_wk": 13}
                        touched = True
                    elif bad == "nw0_missing_narrow_banner" and lname == "rollback_nw_0.log":
                        r["banner_narrow"] = None
                        touched = True
                    elif bad == "rf0_q4k_permuted4" and lname == "rollback_raw_fast_0.log":
                        r["banner_q4k"] = q4k_banner(GSQ_Q4K_RAW_PERMUTED_COUNT, "off")
                        touched = True
                    elif bad == "ca0_chain_all1" and lname == "rollback_chain_all_0.log":
                        r["banner_iq"] = {**r["banner_iq"], "chain_all": 1}
                        touched = True
                    elif bad == "q8p0_chain_all1" and lname in ("rollback_q8p_0_ref.log", "rollback_q8p_0.log"):
                        r["banner_iq"] = {**r["banner_iq"], "chain_all": 1}
                        touched = True
                    if touched:
                        _regate(r, kw)
                    return r

                for bad_case in ("nw0_banner_wk13", "nw0_missing_narrow_banner", "rf0_q4k_permuted4",
                                 "ca0_chain_all1", "q8p0_chain_all1"):
                    g_ns["run_serve_arm"] = (lambda b: lambda **kw: _rb_banner_mut(kw, b))(bad_case)
                    r_bad = run_rollback_section(fake_models_args_fresh, ld)
                    ck(not r_bad["pass"], f"rollback fails closed on {bad_case} banner regression")
                g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)

                # Standalone rollback without cached refs runs local matched refs and passes.
                rb_alone_args = argparse.Namespace(
                    **{k: v for k, v in vars(fake_models_args).items()
                       if not k.startswith("_iq_prefill_") and k != "_ll_parity_nw0"})
                r_rb_alone = run_rollback_section(rb_alone_args, ld)
                ck(r_rb_alone["pass"]
                   and r_rb_alone["checks"]["q4k_raw_fast_0_rollback"]["ref_source"] == "matched_local_raw_fast_0_ref"
                   and r_rb_alone["checks"]["chain_all_0_rollback"]["ref_source"] == "matched_local_chain_all_0_ref"
                   and r_rb_alone["checks"]["iq_strip_v2_0_rollback"]["ref_source"] == "matched_local_v2_0_ref",
                   "standalone rollback runs matched local raw_fast=0, CHAIN_ALL=0 and V2_0 reference arms")

                # Stale cached prompt_sha256 ignored -> falls back to local matched reference.
                stale_args = argparse.Namespace(**vars(fake_models_args_fresh))
                stale_args._iq_prefill_a_ref = (
                    {"P2048": _synthetic_job([1] * 16, 16, prompt_ids=[999, 998, 997])},
                    {"P2048": _synthetic_job([1] * 16, 16, prompt_ids=[999, 998, 997])}, True,
                )
                r_rb_stale = run_rollback_section(stale_args, ld)
                ck(r_rb_stale["pass"] and r_rb_stale["checks"]["chain_all_0_rollback"]["ref_source"]
                   == "matched_local_chain_all_0_ref",
                   "rollback ignores stale-prompt cached A ref and uses local matched reference")

                for diff_kw, chk_key in (
                    ({"nw_diff": True}, "narrow_wk_0_rollback"),
                    ({"rf_diff": True}, "q4k_raw_fast_0_rollback"),
                    ({"q8p_unstable": True}, "iq_strip_q8p_0_rollback"),
                    ({"v2_diff": True}, "iq_strip_v2_0_rollback"),
                    ({"ca0_diff": True}, "chain_all_0_rollback"),
                ):
                    g_ns["run_serve_arm"] = (lambda d: lambda **kw: _fake_rb_serve(kw, **d))(diff_kw)
                    r_rb_d = run_rollback_section(fake_models_args_fresh, ld)
                    ck(not r_rb_d["pass"] and not r_rb_d["checks"][chk_key]["pass"]
                       and not r_rb_d["checks"][chk_key]["parity_vs_ref"],
                       f"rollback fails closed when {chk_key} tokens differ from its reference")

                # Rollback context budget check before any launch.
                rb_calls: list[str] = []
                g_ns["run_serve_arm"] = lambda **kw: rb_calls.append("serve")  # type: ignore[assignment]
                try:
                    run_rollback_section(argparse.Namespace(**{**vars(fake_models_args_fresh), "ctx": 2060}), ld)
                    ck(False, "rollback ctx < 2048+16 must raise ValueError")
                except ValueError:
                    ck(rb_calls == [], "rollback context budget checked before any serve launch")

                # Rollback fails on nonzero journal fault delta.
                g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)
                orig_jf_rb = g_ns["journal_faults_since_or_raise"]
                g_ns["journal_faults_since_or_raise"] = lambda cur: ["xe: Fault response: -EFAULT"]
                try:
                    r_rb_f = run_rollback_section(fake_models_args_fresh, ld)
                    ck(not r_rb_f["pass"] and r_rb_f["total_new_gpu_faults"] > 0 and not r_rb_f["faults_ok"],
                       "rollback section fails closed when journal reports new GPU faults")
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

            with tempfile.TemporaryDirectory(prefix="muse_2ar_close_") as td:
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

            # run_serve_arm fault latching on interrupt/exception: max over base/caught/latched/live, once-only stderr tally.
            class _FakeServeFaultWorker:
                scenario: dict[str, Any] = {}
                instances: list[Any] = []

                def __init__(self, cmd: Any, env: Any, log_path: Any, cursor: str, **kw: Any) -> None:
                    self.log_path = Path(log_path)
                    self.cursor = cursor
                    self.ready = "@@READY mode=balanced mtp=0 spec=none kv=f16"
                    self.load_s = 0.1
                    self.timed_out = False
                    self.forced_termination = False
                    self.live_journal_faults = 0
                    self.live_stderr_faults = 0
                    self.latched_fault: GpuFaultError | None = None
                    self.close_poll_error: str | None = None
                    self.proc = None
                    self.closed = False
                    _FakeServeFaultWorker.instances.append(self)

                def __enter__(self) -> Any:
                    self.log_path.write_text(
                        "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=1, q2k=1, min_m=256, active=1)\n"
                        "VRAM = 12.29 GiB\n", encoding="utf-8")
                    return self

                def generate(self, ids: Any, count: Any, timeout_s: Any) -> dict[str, Any]:
                    sc = _FakeServeFaultWorker.scenario
                    if sc.get("log_fault_lines"):
                        with self.log_path.open("a", encoding="utf-8") as fh:
                            fh.write("xe: Fault response: -EFAULT\n" * int(sc["log_fault_lines"]))
                    if sc.get("live_stderr") is not None:
                        self.live_stderr_faults = int(sc["live_stderr"])
                    if sc.get("latched") is not None:
                        lj, ls = sc["latched"]
                        self.latched_fault = GpuFaultError("latched live fault", journal_faults=lj, stderr_faults=ls)
                    raise sc["exc"]

                def close(self) -> int | None:
                    self.closed = True
                    return -15

            orig_dbs = g_ns["DeadlineBenchServe"]
            g_ns["DeadlineBenchServe"] = _FakeServeFaultWorker
            try:
                def _run_serve_interrupt(sc: dict[str, Any], post_j: list[str],
                                         log_dir_s: Path) -> tuple[Any, int, _FakeServeFaultWorker]:
                    _FakeServeFaultWorker.scenario = sc
                    _FakeServeFaultWorker.instances = []
                    jcalls = {"n": 0}

                    def _jf(cur: str) -> list[str]:
                        jcalls["n"] += 1
                        return [] if jcalls["n"] == 1 else list(post_j)

                    before_sf_s = _FAULT_STATS["stderr_faults"]
                    g_ns["journal_faults_since_or_raise"] = _jf
                    try:
                        try:
                            run_serve_arm(
                                binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), draft=None, ctx=4096,
                                kv="f16", mode="balanced", cards="0", env_extra={}, extra_args=["--temp", "0"],
                                jobs=[("P", [1, 2, 3], 16)], campaign_cursor="st-cur",
                                log_path=log_dir_s / "serve_int.log", timeout_s=5.0)
                            raised_s: Any = None
                        except BaseException as exc_s:  # noqa: BLE001
                            raised_s = exc_s
                    finally:
                        g_ns["journal_faults_since_or_raise"] = lambda cur: []
                    return raised_s, _FAULT_STATS["stderr_faults"] - before_sf_s, _FakeServeFaultWorker.instances[0]

                with tempfile.TemporaryDirectory(prefix="muse_2ar_serve_int_") as td_serve:
                    lp_s = Path(td_serve)
                    r_int1, d_sf1, w_int1 = _run_serve_interrupt(
                        {"exc": KeyboardInterrupt(), "latched": (4, 3), "live_stderr": 5, "log_fault_lines": 2},
                        ["xe: Fault response: -EFAULT"], lp_s)
                    ck(isinstance(r_int1, GpuFaultError) and r_int1.journal_faults == 4 and r_int1.stderr_faults == 5
                       and d_sf1 == 5 and w_int1.closed,
                       "run_serve_arm KeyboardInterrupt latches max journal (latched=4>base=1) and stderr (live=5>latched=3>log=2), stderr tallied once")

                    r_int2, d_sf2, w_int2 = _run_serve_interrupt(
                        {"exc": GpuFaultError("caught fault", journal_faults=7, stderr_faults=8), "log_fault_lines": 1},
                        [], lp_s)
                    ck(isinstance(r_int2, GpuFaultError) and r_int2.journal_faults == 7 and r_int2.stderr_faults == 8
                       and d_sf2 == 8 and w_int2.closed,
                       "run_serve_arm latches max over caught.journal_faults/stderr_faults and tallies stderr once without double count")

                    r_int3, d_sf3, w_int3 = _run_serve_interrupt(
                        {"exc": KeyboardInterrupt()}, ["xe: Fault response: -EFAULT", "GPU HANG"],
                        lp_s)
                    ck(isinstance(r_int3, GpuFaultError) and r_int3.journal_faults == 2 and r_int3.stderr_faults == 0
                       and d_sf3 == 0 and w_int3.closed,
                       "run_serve_arm KeyboardInterrupt with post-close journal faults raises GpuFaultError and tallies clean stderr once")

                    r_int4, d_sf4, w_int4 = _run_serve_interrupt({"exc": KeyboardInterrupt()}, [], lp_s)
                    ck(isinstance(r_int4, KeyboardInterrupt) and d_sf4 == 0 and w_int4.closed,
                       "run_serve_arm clean KeyboardInterrupt re-raises original interrupt after close with 0 fault tally")
            finally:
                g_ns["DeadlineBenchServe"] = orig_dbs
        finally:
            g_ns["journal_faults_since_or_raise"] = orig_jf_since
            g_ns["check_idle_and_health"] = orig_health_hook

        # run_serve_arm context pre-launch check (raises ValueError before any journal/worker).
        try:
            run_serve_arm(binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), draft=None, ctx=100,
                          kv="f16", mode="balanced", cards="0", env_extra={}, extra_args=[],
                          jobs=[("too_long", [1, 2, 3], 100)], campaign_cursor="c",
                          log_path=Path(tempfile.gettempdir()) / "never_created_2ar.log", timeout_s=1.0)
            ck(False, "run_serve_arm must reject ctx < prompt_len+gen")
        except ValueError:
            ck(True, "run_serve_arm rejects ctx < prompt_len+gen before launch")

        # ------------------------------------------------------------------
        # 12. run_oneshot_prof_arm real evidence, try/finally cleanup & once-only stderr tally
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
            "VRAM = 12.29 GiB\n[Muse] iq_strip_stats: dispatches=1425\n"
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
        popen_state: dict[str, Any] = {"procs": [], "proc_opts": {}}

        def _fake_popen_oneshot(cmd: Any, **kw: Any) -> _FakeOneshotProc:
            p = _FakeOneshotProc(**popen_state["proc_opts"])
            popen_state["procs"].append(p)
            kw["stdout"].write(popen_state["out_bytes"])
            kw["stdout"].flush()
            kw["stderr"].write(popen_state["err_bytes"])
            kw["stderr"].flush()
            return p

        def _run_prof_fixture(out_s: str, err_s: str, gen_n: int = 1, **opts: Any) -> tuple[dict[str, Any], _FakeOneshotProc]:
            popen_state["out_bytes"] = out_s.encode("utf-8")
            popen_state["err_bytes"] = err_s.encode("utf-8")
            popen_state["proc_opts"] = opts
            popen_state["procs"] = []
            r = run_oneshot_prof_arm(
                binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192,
                env_extra={"B70_MUSE_IQ_STRIP_CHAIN_ALL": "1"}, prompt_ids=pids_2461, gen_n=gen_n,
                campaign_cursor="st-cur", stderr_path=prof_tmp / "oneshot.stderr.log",
                timeout_s=30.0, expected_banner=BANNER_CHAIN_1)
            return r, popen_state["procs"][0]

        with tempfile.TemporaryDirectory(prefix="muse_2ar_oneshot_st_") as td12:
            prof_tmp = Path(td12)
            try:
                bms.check_idle = lambda: None  # type: ignore[assignment]
                g_ns["journal_faults_since_or_raise"] = lambda cur: []
                subprocess.Popen = _fake_popen_oneshot  # type: ignore[assignment]

                r1, proc1 = _run_prof_fixture(good_oneshot_out, prof_ok_txt)
                ck(r1["gate_ok"] is True and r1["prof_found"] is True and r1["prof"]["steps"] == 8
                   and r1["jobs"]["P"]["gen_ids"] == [424242]
                   and r1["jobs"]["P"]["sha256"] == sha_ids([424242]) and proc1.returncode == 0,
                   "run_oneshot_prof_arm passes on real PREFILL/DECODE/TOKENS + full prof buckets")

                r2, _ = _run_prof_fixture(good_oneshot_out, prof_err_base)
                ck(not r2["gate_ok"] and r2["prof_found"] is False
                   and any("prof['found']" in e for e in r2["gate_errors"]),
                   "one-shot gate fails when prof['found'] is False")

                no_wo = "\n".join(ln for ln in prof_ok_txt.splitlines() if "] wo " not in ln) + "\n"
                r_no_wo, _ = _run_prof_fixture(good_oneshot_out, no_wo)
                ck(not r_no_wo["gate_ok"] and r_no_wo["prof_buckets"]["wo"] is None,
                   "one-shot gate fails when wo bucket is null/missing")
                r_bad_tok, _ = _run_prof_fixture(good_oneshot_out, prof_ok_txt.replace("tokens=2461", "tokens=2460", 1))
                ck(not r_bad_tok["gate_ok"], "one-shot gate fails when profiler token count != len(prompt_ids)")
                r_zero_step, _ = _run_prof_fixture(good_oneshot_out, prof_ok_txt.replace("steps=8", "steps=0", 1))
                ck(not r_zero_step["gate_ok"], "one-shot gate fails when profiler steps is 0")
                r_neg_tok, _ = _run_prof_fixture(good_oneshot_out.replace("TOKENS 424242", "TOKENS -7"), prof_ok_txt)
                ck(not r_neg_tok["gate_ok"] and any("negative" in e for e in r_neg_tok["gate_errors"]),
                   "one-shot gate rejects negative generated token IDs (TOKENS -7)")
                r_pf_ms0, _ = _run_prof_fixture(good_oneshot_out.replace("in 2000.00 ms", "in 0.00 ms"), prof_ok_txt)
                ck(not r_pf_ms0["gate_ok"] and any("PREFILL elapsed ms" in e for e in r_pf_ms0["gate_errors"]),
                   "one-shot gate rejects zero PREFILL elapsed ms")
                r_dec_ms0_g1, _ = _run_prof_fixture(good_oneshot_out.replace("in 5.00 ms", "in 0.00 ms"), prof_ok_txt, gen_n=1)
                ck(r_dec_ms0_g1["gate_ok"] is True,
                   "one-shot gate allows zero DECODE elapsed ms when gen_n=1 (token #1 produced during prefill)")
                dec_ms0_g2 = good_oneshot_out.replace(
                    "DECODE  1 tok in 5.00 ms", "DECODE  2 tok in 0.00 ms"
                ).replace("TOKENS 424242", "TOKENS 424242,424243")
                r_dec_ms0_g2, _ = _run_prof_fixture(dec_ms0_g2, prof_ok_txt, gen_n=2)
                ck(not r_dec_ms0_g2["gate_ok"] and any("DECODE elapsed ms" in e for e in r_dec_ms0_g2["gate_errors"]),
                   "one-shot gate rejects zero DECODE elapsed ms when gen_n=2")
                bad_b_ms = re.sub(r"(\[B70_PROF:muse_prefill\] gate_up\s+)40\.500", r"\g<1>0.000", prof_ok_txt)
                r_b_ms0, _ = _run_prof_fixture(good_oneshot_out, bad_b_ms)
                ck(not r_b_ms0["gate_ok"] and any("gate_up ms_per_step" in e for e in r_b_ms0["gate_errors"]),
                   "one-shot gate rejects zero bucket ms_per_step")
                bad_b_ln = re.sub(r"(\[B70_PROF:muse_prefill\] down\s+30\.250\s+0\.012\s+16\.81%\s+)52\.0",
                                  r"\g<1>0.0", prof_ok_txt)
                r_b_ln0, _ = _run_prof_fixture(good_oneshot_out, bad_b_ln)
                ck(not r_b_ln0["gate_ok"] and any("down launches_per_step" in e for e in r_b_ln0["gate_errors"])
                   and any("down launches must be positive" in e for e in r_b_ln0["gate_errors"]),
                   "one-shot gate rejects zero bucket launch counts (per-step and total)")
                no_stats_txt = "\n".join(ln for ln in prof_ok_txt.splitlines() if "iq_strip_stats:" not in ln) + "\n"
                r_prof_norec, _ = _run_prof_fixture(good_oneshot_out, no_stats_txt)
                ck(not r_prof_norec["gate_ok"] and any("record count" in e for e in r_prof_norec["gate_errors"]),
                   "prof arm rejects missing iq_strip_stats record (expected_dispatch_records=1)")
                r_prof_duprec, _ = _run_prof_fixture(
                    good_oneshot_out, prof_ok_txt + "[Muse] iq_strip_stats: dispatches=1426\n")
                ck(not r_prof_duprec["gate_ok"] and any("record count" in e for e in r_prof_duprec["gate_errors"]),
                   "prof arm rejects duplicate iq_strip_stats record (expected_dispatch_records=1)")

                no_tokens_out = good_oneshot_out.replace("TOKENS 424242\n", "")
                r_no_tok, _ = _run_prof_fixture(no_tokens_out, prof_ok_txt)
                ck(not r_no_tok["gate_ok"] and r_no_tok["jobs"] == {} and r_no_tok["gen_ids"] is None,
                   "missing TOKENS fails gate without synthesizing placeholder gen_ids")
                no_dec_out = "\n".join(ln for ln in good_oneshot_out.splitlines() if not ln.startswith("DECODE")) + "\n"
                r_no_dec, _ = _run_prof_fixture(no_dec_out, prof_ok_txt)
                ck(not r_no_dec["gate_ok"], "missing DECODE line fails one-shot gate")

                # KeyboardInterrupt mid-poll: inner finally reaps and outer finally tallies stderr ONCE.
                before_ki = _FAULT_STATS["stderr_faults"]
                popen_state["out_bytes"] = good_oneshot_out.encode("utf-8")
                popen_state["err_bytes"] = b"xe: Fault response: -EFAULT\n"
                popen_state["proc_opts"] = {"immediate_rc": None, "exc_once": KeyboardInterrupt()}
                popen_state["procs"] = []
                try:
                    run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                        prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "ki.stderr.log", timeout_s=30.0)
                    ck(False, "KeyboardInterrupt from oneshot poll must propagate")
                except KeyboardInterrupt:
                    p_ki = popen_state["procs"][0]
                    ck(p_ki.terminated and p_ki.poll() is not None
                       and _FAULT_STATS["stderr_faults"] - before_ki == 1,
                       "try/finally KeyboardInterrupt reaps child and tallies 1 stderr fault exactly once")

                # Live stderr fault + TimeoutExpired on SIGTERM wait -> SIGKILL + wait(5), once-only tally.
                before_gf = _FAULT_STATS["stderr_faults"]
                popen_state["out_bytes"] = b""
                popen_state["err_bytes"] = b"xe: Fault response: -EFAULT\nGPU HANG detected\n"
                popen_state["proc_opts"] = {"immediate_rc": None, "term_timeout": True}
                popen_state["procs"] = []
                try:
                    run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                        prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "gf.stderr.log", timeout_s=30.0)
                    ck(False, "live stderr fault must raise GpuFaultError")
                except GpuFaultError as exc:
                    p_gf = popen_state["procs"][0]
                    ck(p_gf.terminated and p_gf.killed and p_gf.poll() == -9 and 5.0 in p_gf.waits
                       and 10.0 in p_gf.waits and _FAULT_STATS["stderr_faults"] - before_gf == 2
                       and exc.stderr_faults == 2,
                       "GpuFaultError path SIGTERM(10s)->SIGKILL(5s) reaps and tallies 2 stderr faults once")

                # Double TimeoutExpired (unreapable even after SIGKILL) still never double-tallies stderr in finally.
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
                    ck(False, "unreapable live stderr fault still raises GpuFaultError after bounded reaper")
                except GpuFaultError as exc_st:
                    st_log_txt = (prof_tmp / "st.stderr.log").read_text(encoding="utf-8")
                    ck(_FAULT_STATS["stderr_faults"] - before_st == 1
                       and exc_st.journal_faults >= 0 and "pid=987654" in st_log_txt
                       and "unreaped worker pid=987654" in buf_st_err.getvalue()
                       and getattr(exc_st, "unreaped_pid", None) == 987654
                       and "Live fault in B70_PROF arm" in str(exc_st),
                       "final SIGKILL wait TimeoutExpired explicitly logs unreaped PID, attaches unreaped_pid attr and preserves original GpuFaultError evidence")
            finally:
                subprocess.Popen = orig_popen  # type: ignore[assignment]
                bms.check_idle = orig_idle_os  # type: ignore[assignment]
                g_ns["journal_faults_since_or_raise"] = orig_jf_12
                _FAULT_STATS["stderr_faults"] = 0

        ck("Context note" in build_long_prompt_text("prose", 3) and bms.PROMPTS["prose"] in build_long_prompt_text("prose", 3),
           "build_long_prompt_text includes context notes + original task")
    finally:
        bms.journal = orig_journal  # type: ignore[assignment]
        bms.journal_cursor = orig_jcur  # type: ignore[assignment]
        g_ns["journal_faults_since_or_raise"] = orig_jf_outer
        os.environ.clear()
        os.environ.update(saved_env)

    print(f"SELF_TEST checks={checks} failures={failures}")
    return 0 if (failures == 0 and checks > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
