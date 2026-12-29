#!/usr/bin/env python3
"""Wave-2AU Track B (FP4 prefill slab on FP4-G32-F16 global KV) + optional Track A2 (IQ strip unpack v2) ABBA harness for Muse Glimmer 1.5.

Wave-2AU levers:
  B70_MUSE_FP4_PF_SLAB=1         (default; 0=rollback) Track B FP4 prefill slab (FP4 global KV Balanced/Speed prefill; opt-in UD-Q4_K_XL FP4-G32-F16 KV)
  B70_MUSE_IQ_STRIP_UNPACK_V2=1  (optional Track A2; not in default ALL_SECTIONS — request via --sections ...,iq_unpack_v2)

Banners/stats verified (last banner wins, plus IQ strip / Q8P narrow / Q4K_raw / IQ m16 banners and stats):
  [Muse] FP4 prefill slab: fp4_pf_slab=%d
  [Muse] fp4_pf_slab_stats: dispatches=%d   (B70_MUSE_FP4_PF_SLAB_STATS=1 on every arm checking fp4_pf_slab_dispatches)
  [Muse] IQ strip unpack: unpack_v2=%d      (optional Track A2 banner)
  [Muse] fp4_global_fmt=f16                 (B70_MUSE_GLOBAL_KV_FP4=1, B70_MUSE_GLOBAL_KV_FP4_FMT=f16)

Every serve arm is a fresh uncached single-card (--cards 0, ZE_AFFINITY_MASK=0) --serve worker, gated fail-closed on
rc == 0, 0 new journal/stderr GPU faults (incl. DEVICE_LOST), VRAM <= 30.1 GiB, generation length (only explicitly
allowlisted natural-EOS jobs), expected banners and per-job dispatch record counts (len == len(jobs)).
Overall exit code is 0 ONLY when every requested section PASSes and TOTAL_NEW_GPU_FAULTS == 0.

Sections (default `all`: fp4_pf_slab, iq_prefill, quality, ll_parity, golden, rollback):
  fp4_pf_slab    Opt-in UD-Q4_K_XL with FP4-G32-F16 global KV (--kv q8_0, B70_MUSE_GLOBAL_KV_FP4=1, B70_MUSE_GLOBAL_KV_FP4_FMT=f16,
                 B70_MUSE_HYBRID_KV=1, B70_MUSE_HOST_EMBED=1), P32768 (--ctx 65536, --gen 16) ABBA FP4_PF_SLAB=0 vs 1:
                 dispatches>0 on B / ==0 on A (per-job len==len(jobs)), repeatability, 0.0 GiB VRAM delta, mean_b > mean_a,
                 cross-arm quality + live NIAH, plus B70_PROF=1 attention ms/step delta.
  iq_prefill     GSQ-RCO-IQ3_XXS P2048 Balanced non-regression sanity vs Wave-2AT 2019.47 tok/s baseline (--kv f16,
                 fp4_pf_slab_dispatches == 0, iq_strip_dispatches > 0, 0.0 GiB VRAM delta), plus B70_PROF=1 4-GEMM delta.
  iq_unpack_v2   (optional; --sections ...,iq_unpack_v2) GSQ-RCO-IQ3_XXS P2048 Balanced ABBA IQ_STRIP_UNPACK_V2=0 vs 1
                 gated on `[Muse] IQ strip unpack: unpack_v2=%d` banner, strip dispatches>0, fp4_pf_slab_dispatches==0.
  quality        GSQ-RCO-IQ3_XXS Balanced greedy code/math/prose (>=256-token prompts) + live NIAH (--kv f16) on defaults.
  ll_parity      GSQ Lossless 0-ULP FP4_PF_SLAB=0 vs 1 (--kv f16): exact SHA-256 match and fp4_pf_slab/iq_m16/iq_strip/q8p_narrow dispatches == 0.
  golden         UD-Q5_K_XL and UD-Q4_K_XL golden Lossless SHAs + DF2 parity (fp4_pf_slab_dispatches == 0, iq_m16_dispatches == 0).
  rollback       FP4_PF_SLAB=0, IQ_M16_FAST=0, IQ_STRIP_GEMM_V2=0, NARROW_WK=0, CHAIN_ALL=0, IQ_STRIP_Q8P=0 + TOTAL_NEW_GPU_FAULTS=0.

CPU-only self-test (no GPU, journal or model access):
  python3 -B arcane/tests/bench_muse_2au_abba.py --self-test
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
# Linux MAX_ARG_STRLEN is 131,072 B per single argv string; stay well below it for --tokens CSV.
MAX_ARG_STRLEN_LIMIT = 131_072
MAX_TOKENS_CSV_BYTES = 120_000
ABBA_SEQ = ("0", "1", "1", "0")
ABBA_LABELS = ("A0", "B0", "B1", "A1")
GOLDEN_KEYS = ("code", "math", "prose", "P2048_prose", "P4096_prose")
GOLDEN_EARLY_EOS_JOBS = frozenset({"P4096_prose"})
QUALITY_PROMPT_KEYS = ("code", "math", "prose")
PROF_BUCKETS_OF_INTEREST = ("gate_up", "down", "qkv_gate", "wo")
PROF_ATTN_BUCKET = "attention"
PROF_ATTN_BUCKETS = (PROF_ATTN_BUCKET,)
WAVE2AT_BASELINE_TOK_S = 2019.47
FP4_PF_SLAB_CTX = 65536
FP4_PF_SLAB_PROMPT_TOKENS = 32768
FP4_PF_SLAB_GEN = 16
FP4_GLOBAL_KV_LABEL = "compressed-kv:39xf16+13xfp4"
# Exact Wave-2AO opt-in UD-Q4_K_XL FP4-G32-F16 global KV flags (39x f16 SWA + 13x FP4 global layers).
FP4_GLOBAL_KV_ENV = {
    "B70_MUSE_GLOBAL_KV_FP4": "1",
    "B70_MUSE_GLOBAL_KV_FP4_FMT": "f16",
    "B70_MUSE_HYBRID_KV": "1",
    "B70_MUSE_HOST_EMBED": "1",
}
NIAH_NEEDLE = "ARCANE-KEY-7391-DELTA"
NIAH_MIN_TOKENS = 1024
NIAH_QUESTION = (
    "Question: What is the exact calibration batch ID recorded in the maintenance log archive above? "
    "Output that exact identifier verbatim and nothing else."
)

ALL_SECTIONS = ("fp4_pf_slab", "iq_prefill", "quality", "ll_parity", "golden", "rollback")
OPTIONAL_SECTIONS = ("iq_unpack_v2",)
KNOWN_SECTIONS = ALL_SECTIONS + OPTIONAL_SECTIONS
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
    "B70_MUSE_FP4_PF_SLAB", "B70_MUSE_FP4_PF_SLAB_STATS",
    "B70_MUSE_IQ_STRIP_UNPACK_V2", "B70_MUSE_GLOBAL_KV_FP4_FMT", "B70_MUSE_HOST_EMBED",
    "B70_PROMPT_LOOKUP", "B70_PROF", "B70_PREFILL_CHUNK",
)

# engine.hpp prints VRAM=%.2f GiB: one last-digit step is 0.01 GiB (~10.7374 MiB).
VRAM_LOG_RESOLUTION_GIB = 0.01
VRAM_LOG_RESOLUTION_NOTE = (
    "VRAM log has 0.01 GiB (~10.74 MiB) resolution; delta_gib == 0.0 means no >=10.74 MiB jump "
    "was detected in the log text (sub-10.74 MiB changes are not resolved)"
)

# Strings that must be compiled into a Wave-2AU binary (Wave-2AT knobs + Track B FP4 prefill slab).
WAVE2AU_BINARY_MARKERS = (
    b"B70_MUSE_IQ_STRIP_Q8P", b"B70_MUSE_IQ_STRIP_CHAIN_ALL",
    b"IQ strip:", b"iq_strip_q8p=", b"chain_all=",
    b"B70_MUSE_Q8P_NARROW_WK", b"[Muse] Q8P narrow:", b"narrow_wk=",
    b"q8p_narrow_stats:",
    b"B70_MUSE_IQ_M16_FAST", b"B70_MUSE_IQ_M16_STATS", b"IQ m16: iq_m16_fast=", b"iq_m16_stats:",
    b"B70_MUSE_IQ_STRIP_GEMM_V2", b"IQ strip gemm", b"gemm_v2=",
    b"B70_MUSE_FP4_PF_SLAB", b"B70_MUSE_FP4_PF_SLAB_STATS",
    b"FP4 prefill slab", b"fp4_pf_slab_stats:",
)
# Optional Track A2 marker: required only when iq_unpack_v2 is explicitly requested via --sections.
WAVE2AU_A2_BINARY_MARKERS = (b"B70_MUSE_IQ_STRIP_UNPACK_V2", b"IQ strip unpack", b"unpack_v2=")

RE_GUMBEL_BANNER = re.compile(r"\[Muse\] df2_gumbel=(on|off)\s*\(([^)]*)\)")
RE_GUMBEL_ENV = re.compile(r"B70_MUSE_DF2_GUMBEL=(\d)")
RE_IQ_STRIP_BANNER = re.compile(r"\[Muse\] IQ strip:\s*iq_strip_q8p=(\d+)(?:\s*\(([^)]*)\))?")
RE_IQ_STRIP_STATS = re.compile(r"\[Muse\] iq_strip_stats:[^\n]*?\bdispatches=(\d+)")
RE_Q8P_NARROW_STATS = re.compile(r"\[Muse\] q8p_narrow_stats:[^\n]*?\bdispatches=(\d+)")
RE_IQ_M16_BANNER = re.compile(r"\[Muse\] IQ m16: iq_m16_fast=(\d+)")
RE_IQ_M16_STATS = re.compile(r"\[Muse\] iq_m16_stats:[^\n]*?\bdispatches=(\d+)")
RE_STRIP_GEMM_V2_BANNER = re.compile(r"\[Muse\] IQ strip gemm: gemm_v2=(\d+)")
RE_FP4_PF_SLAB_BANNER = re.compile(r"\[Muse\] FP4 prefill slab: fp4_pf_slab=(\d+)")
RE_FP4_PF_SLAB_STATS = re.compile(r"\[Muse\] fp4_pf_slab_stats:[^\n]*?\bdispatches=(\d+)")
RE_UNPACK_V2_BANNER = re.compile(r"\[Muse\] IQ strip unpack: unpack_v2=(\d+)")
RE_FP4_GLOBAL_BANNER = re.compile(r"\bfp4_global_fmt=(off|f16|e8m0)\b")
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


def parse_fp4_pf_slab_banner_text(txt: str) -> dict[str, int] | None:
    """Last `[Muse] FP4 prefill slab: fp4_pf_slab=%d` banner -> {'fp4_pf_slab': int} (fail-closed None if absent)."""
    matches = list(RE_FP4_PF_SLAB_BANNER.finditer(txt or ""))
    if not matches:
        return None
    return {"fp4_pf_slab": int(matches[-1].group(1))}


def parse_fp4_pf_slab_dispatches(txt: str) -> list[int]:
    return [int(m.group(1)) for m in RE_FP4_PF_SLAB_STATS.finditer(txt or "")]


def parse_unpack_v2_banner_text(txt: str) -> dict[str, int] | None:
    """Last `[Muse] IQ strip unpack: unpack_v2=%d` banner -> {'unpack_v2': int} (fail-closed None if absent)."""
    matches = list(RE_UNPACK_V2_BANNER.finditer(txt or ""))
    if not matches:
        return None
    return {"unpack_v2": int(matches[-1].group(1))}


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


def binary_wave2au_marker_errors(blob: bytes, *, require_a2: bool = False) -> list[str]:
    """Return missing Wave-2AU markers (optionally also requiring Track A2 IQ strip unpack v2 strings)."""
    markers = WAVE2AU_BINARY_MARKERS + (WAVE2AU_A2_BINARY_MARKERS if require_a2 else ())
    return [f"missing {m.decode('ascii')!r} string" for m in markers if m not in (blob or b"")]


def check_wave2au_binary(binary: Path | str, *, require_a2: bool = False) -> None:
    """Fail closed during live preflight if `binary` lacks Wave-2AU Track B (or optional A2) markers."""
    p = Path(binary)
    missing = binary_wave2au_marker_errors(p.read_bytes(), require_a2=require_a2)
    if missing:
        raise RuntimeError(
            f"Binary {p} is not a Wave-2AU b70_engine with required markers ({'; '.join(missing)}); "
            "point --binary at the rebuilt Wave-2AU binary"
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
    slabs = parse_fp4_pf_slab_dispatches(txt)
    fg = RE_FP4_GLOBAL_BANNER.findall(txt)
    return {
        "vram_gib": max(vram_vals) if vram_vals else None,
        "banner_iq": banner_iq,
        "banner_iq_strip": banner_iq["iq_strip_q8p"] if banner_iq else None,
        "banner_q4k": parse_q4k_raw_banner_text(txt),
        "banner_narrow": parse_q8p_narrow_banner_text(txt),
        "banner_iq_m16": parse_iq_m16_banner_text(txt),
        "banner_gemm_v2": parse_strip_gemm_v2_banner_text(txt),
        "banner_fp4_pf_slab": parse_fp4_pf_slab_banner_text(txt),
        "banner_unpack_v2": parse_unpack_v2_banner_text(txt),
        "fp4_global_fmt": fg[-1] if fg else None,
        "banner_gumbel": gb[-1][0] if gb else None,
        "banner_gumbel_env": g_env,
        "iq_strip_dispatches": iqs[-1] if iqs else None,
        "iq_strip_dispatches_all": iqs,
        "q8p_narrow_dispatches": qns[-1] if qns else None,
        "q8p_narrow_dispatches_all": qns,
        "iq_m16_dispatches": m16s[-1] if m16s else None,
        "iq_m16_dispatches_all": m16s,
        "fp4_pf_slab_dispatches": slabs[-1] if slabs else None,
        "fp4_pf_slab_dispatches_all": slabs,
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
    expected_fp4_pf_slab: int | None = None,
    expected_fp4_pf_slab_dispatches: str | int | None = None,
    expected_unpack_v2: int | None = None,
    expected_fp4_global_fmt: str | None = None,
) -> tuple[bool, list[str]]:
    """Fail-closed common arm gate plus optional FP4 slab/unpack banners, dispatch counts and FP4 KV format checks."""
    errors: list[str] = []
    if row.get("rc") != 0:
        errors.append(f"rc={row.get('rc')} (want 0)")
    if row.get("unreaped_pid") is not None:
        errors.append(f"unreaped_pid={row.get('unreaped_pid')!r} (want None)")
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
            ("fp4_pf_slab_stats", "fp4_pf_slab_dispatches_all", expected_fp4_pf_slab_dispatches),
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

    if expected_fp4_pf_slab_dispatches is not None:
        sdisp = row.get("fp4_pf_slab_dispatches")
        sd_all = row.get("fp4_pf_slab_dispatches_all")
        s_ok = _dispatch_value_ok(sdisp, expected_fp4_pf_slab_dispatches)
        if isinstance(sd_all, list) and sd_all and not all(
                _dispatch_value_ok(x, expected_fp4_pf_slab_dispatches) for x in sd_all):
            s_ok = False
        if not s_ok:
            errors.append(
                f"fp4_pf_slab dispatches={sdisp!r} (all={sd_all!r}) inconsistent with expected {expected_fp4_pf_slab_dispatches!r}")

    if expected_fp4_global_fmt is not None and row.get("fp4_global_fmt") != expected_fp4_global_fmt:
        errors.append(f"fp4_global_fmt={row.get('fp4_global_fmt')!r} != expected {expected_fp4_global_fmt!r}")

    for label, field, exp_val, bkey in (
        ("iq_m16", "banner_iq_m16", expected_iq_m16_fast, "iq_m16_fast"),
        ("strip_gemm_v2", "banner_gemm_v2", expected_gemm_v2, "gemm_v2"),
        ("fp4_pf_slab", "banner_fp4_pf_slab", expected_fp4_pf_slab, "fp4_pf_slab"),
        ("unpack_v2", "banner_unpack_v2", expected_unpack_v2, "unpack_v2"),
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
        f"Log entry {insert_idx + 1:04d}-CAL: The calibration batch ID recorded for this shift is "
        f"{needle}. Record this identifier exactly as written for the maintenance report."
    )
    body = paras[:insert_idx] + [needle_entry] + paras[insert_idx:]
    return (
        "Below is an archived technical operations log. Read every entry carefully and then answer the question at the end.\n\n"
        + "\n\n".join(body)
        + "\n\n" + NIAH_QUESTION + "\n"
    )


def niah_prompt_ids(binary: Path, model: Path, min_tokens: int = NIAH_MIN_TOKENS,
                    needle: str = NIAH_NEEDLE) -> list[int]:
    """Tokenize three small constant pieces and assemble a >=min_tokens NIAH prompt in Python.

    Avoids passing the full >32K-token prompt via `probe.tokenize --chat <text>`, which exceeds
    Linux MAX_ARG_STRLEN (131,072 B) and fails with E2BIG. Needle sits near depth=0.4.
    """
    if not needle:
        raise ValueError("NIAH needle must be non-empty")
    if NIAH_NEEDLE in NIAH_QUESTION:
        raise ValueError("NIAH_NEEDLE must not appear in NIAH_QUESTION")
    prefix = ("Below is an archived technical operations log. Read every entry carefully and then answer "
              "the question at the end.\n\n")
    filler_block = (
        "Log entry 0001: storage node arc-0-svc reported steady write throughput 1180 MiB/s, average queue "
        "depth 6, index cache hit ratio 0.91, and voltage ripple 0.00 mV. Standard maintenance procedure "
        "MP-410 requires inspecting PCIe link width, verifying checksum ledgers, and logging firmware "
        "timestamps before scheduling the next routine configuration review."
    )
    needle_entry = (
        f"Log entry 9999-CAL: The calibration batch ID recorded for this shift is {needle}. "
        "Record this identifier exactly as written for the maintenance report."
    )
    tail = "\n\n" + NIAH_QUESTION + "\n"
    pieces = (prefix + filler_block, needle_entry, tail)
    clean_env = make_clean_env()
    tok_pieces: list[list[int]] = []
    for txt in pieces:
        n_bytes = len(txt.encode("utf-8"))
        if n_bytes >= 100_000:
            raise ValueError(f"NIAH constant piece is {n_bytes} B (>= 100,000 B guard)")
        tok_pieces.append(list(probe.tokenize(str(binary), str(model), txt, clean_env, effort="low")))
    unit_ids, needle_ids, tail_ids = tok_pieces
    if not unit_ids:
        raise RuntimeError("NIAH filler block tokenized to zero tokens")

    depth = 0.4
    unit_len = len(unit_ids)
    overhead = len(needle_ids) + len(tail_ids)
    n_units = max(2, math.ceil(max(1, int(min_tokens) - overhead) / unit_len))
    n_before = int(round((depth * (n_units * unit_len + overhead)) / unit_len))
    n_before = min(n_units - 1, max(1, n_before))
    ids: list[int] = (
        unit_ids * n_before + needle_ids + unit_ids * (n_units - n_before) + tail_ids
    )
    if len(ids) < min_tokens:
        extra = math.ceil((int(min_tokens) - len(ids)) / unit_len)
        ids.extend(unit_ids * extra)
    return ids


RE_THINK_CLOSED = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think_blocks(text: str) -> str:
    """Remove closed <think>...</think> blocks and any unclosed <think>...EOF tail."""
    s = RE_THINK_CLOSED.sub("", text or "")
    idx = s.find("<think>")
    return s[:idx] if idx >= 0 else s


def niah_exact_match(text: str, needle: str = NIAH_NEEDLE) -> bool:
    """Exact case-sensitive token-boundary match verdict (punctuation-tolerant, suffix-safe)."""
    if not isinstance(text, str) or not needle:
        return False
    pat = r"(?<![A-Za-z0-9_-])" + re.escape(needle) + r"(?![A-Za-z0-9_-])"
    return re.search(pat, text) is not None


def evaluate_niah_output(text: str, needle: str = NIAH_NEEDLE) -> dict[str, Any]:
    txt = text if isinstance(text, str) else ""
    user_reply = bms.extract_user_reply(txt)
    visible = strip_think_blocks(user_reply) if isinstance(user_reply, str) and user_reply else ""
    pos = visible.find(needle) if needle else -1
    snippet = visible[max(0, pos - 32):pos + len(needle) + 32] if pos >= 0 else visible[:160]
    hit = bool(needle) and bool(visible) and needle in visible and niah_exact_match(visible, needle)
    return {
        "niah_pass": hit,
        "needle": needle,
        "raw_snippet": txt[max(0, txt.find(needle) - 32):txt.find(needle) + len(needle) + 32]
        if (needle and txt.find(needle) >= 0) else txt[:160],
        "visible_snippet": snippet,
        "visible_text": visible,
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
        if p == "all" or p not in KNOWN_SECTIONS:
            raise ValueError(f"Unknown section {p!r}; choose from {KNOWN_SECTIONS} or 'all'")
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
        self.live_stdout_faults = 0
        self.live_stdout_fault_lines: list[str] = []
        self.latched_fault: GpuFaultError | None = None
        self.close_poll_error: str | None = None
        self._reap_attempted = False
        self._kill_attempted = False

    def _raise_stdout_fault(self, hits: list[str]) -> None:
        self.live_stdout_fault_lines.extend(hits)
        self.live_stdout_faults = len(self.live_stdout_fault_lines)
        stderr_lines = self._stderr_fault_lines_now()
        s_faults = len(stderr_lines)
        # Identical lines already present on stderr (e.g. engine echo) are not double-counted.
        extra_stdout = sum(1 for ln in self.live_stdout_fault_lines if ln not in stderr_lines)
        combined_stderr = s_faults + extra_stdout
        exc = GpuFaultError(
            f"GPU fault signature on worker stdout ({len(hits)} new line(s)): {hits[0][:200]} "
            f"(stderr_faults={s_faults}, stdout_faults={self.live_stdout_faults}, "
            f"combined_stderr={combined_stderr}, log={self.log_path})",
            journal_faults=0, stderr_faults=combined_stderr,
        )
        self.latched_fault = exc
        raise exc

    def _recv(self, deadline: float) -> str:
        try:
            line = super()._recv(deadline)
        except RuntimeError as exc:
            # BenchServe prefixes protocol @@ERR lines with "Engine error: "; that wrapper is not a GPU fault.
            unwrapped = re.sub(r"^\s*Engine error:\s*", "", str(exc), count=1, flags=re.IGNORECASE)
            err_hits = count_fault_lines(unwrapped)
            if err_hits:
                self._raise_stdout_fault(err_hits)
            raise
        hits = count_fault_lines(line)
        if hits:
            self._raise_stdout_fault(hits)
        return line

    def _stderr_fault_lines_now(self) -> list[str]:
        lp = Path(self.log_path)
        if not lp.exists():
            return []
        return count_fault_lines(lp.read_text(encoding="utf-8", errors="replace"))

    def _stderr_faults_now(self) -> int:
        return len(self._stderr_fault_lines_now())

    def _drain_stdout_and_check_faults(self, max_bytes: int = 4 * 1024 * 1024) -> None:
        """Non-blocking bounded drain of self.buf plus readable stdout bytes; latch+raise on faults."""
        chunks: list[bytes] = [bytes(self.buf)]
        self.buf.clear()
        total = len(chunks[0])
        proc = self.proc
        stream = proc.stdout if proc is not None else None
        if stream is not None and total < max_bytes:
            fd: int | None = None
            was_blocking: bool | None = None
            try:
                fd = stream.fileno()
                was_blocking = os.get_blocking(fd)
                os.set_blocking(fd, False)
            except (OSError, ValueError):
                fd = None
            if fd is not None:
                try:
                    while total < max_bytes:
                        try:
                            rlist, _, _ = select.select([fd], [], [], 0)
                        except (OSError, ValueError):
                            break
                        if not rlist:
                            break
                        try:
                            chunk = os.read(fd, min(65536, max_bytes - total))
                        except BlockingIOError:
                            break
                        except InterruptedError:
                            continue
                        except OSError:
                            break
                        if not chunk:
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                finally:
                    if was_blocking is not None:
                        try:
                            os.set_blocking(fd, was_blocking)
                        except OSError:
                            pass
        data = b"".join(chunks)
        if not data:
            return
        hits = count_fault_lines(data.decode("utf-8", "replace"))
        if hits:
            self._raise_stdout_fault(hits)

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
            # Catch fault output already buffered immediately after the final @@DONE line.
            self._drain_stdout_and_check_faults()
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
        pending_fault: GpuFaultError | None = None

        def _drain_close() -> None:
            nonlocal pending_fault
            try:
                self._drain_stdout_and_check_faults()
            except GpuFaultError as exc:
                self.latched_fault = exc
                if pending_fault is None:
                    pending_fault = exc
            except Exception as exc:  # noqa: BLE001
                self.close_poll_error = self.close_poll_error or (
                    f"stdout drain: {type(exc).__name__}: {str(exc)[:200]}")

        try:
            deadline = time.monotonic() + self.close_timeout_s
            if self._reap_attempted:
                # A prior close (e.g. from failed __enter__) already ran a terminate/kill cycle;
                # drain once more without launching a second terminate/kill cycle.
                _drain_close()
            elif proc.poll() is None:
                _drain_close()  # before closing / before Q
                if proc.poll() is None and pending_fault is None and proc.stdin is not None:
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
                _drain_close()  # immediately after Q
                last_fault_check = time.monotonic()
                while proc.poll() is None and time.monotonic() < deadline and pending_fault is None:
                    _drain_close()
                    if pending_fault is not None or proc.poll() is not None:
                        break
                    try:
                        now = time.monotonic()
                        if now - last_fault_check >= 1.0:
                            last_fault_check = now
                            self.check_live_faults()
                    except Exception as exc:  # noqa: BLE001
                        self.close_poll_error = f"close poll: {type(exc).__name__}: {str(exc)[:200]}"
                        if isinstance(exc, GpuFaultError):
                            self.latched_fault = exc
                            if pending_fault is None:
                                pending_fault = exc
                        break
                    time.sleep(0.05)
            try:
                if proc.poll() is None and not self._reap_attempted:
                    self._reap_attempted = True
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
            finally:
                # Even a non-OSError interrupting SIGTERM wait before kill() still runs kill() -> wait(5).
                if proc.poll() is None and not self._kill_attempted:
                    self._kill_attempted = True
                    self.forced_termination = True
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
            rc = proc.returncode if proc.poll() is not None else None
        finally:
            try:
                if proc.poll() is None:
                    if not self._reap_attempted:
                        self._reap_attempted = True
                        self.forced_termination = True
                        try:
                            proc.terminate()
                        except Exception:  # noqa: BLE001
                            pass
                    if not self._kill_attempted:
                        self._kill_attempted = True
                        self.forced_termination = True
                        try:
                            proc.kill()
                        except Exception:  # noqa: BLE001
                            pass
                        try:
                            proc.wait(timeout=5)
                        except Exception:  # noqa: BLE001
                            pass
            except Exception:  # noqa: BLE001
                pass
            _drain_close()  # final drain of trailing buffered/OS stdout bytes before closing streams
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            try:
                still_running = proc.poll() is None
            except Exception:  # noqa: BLE001
                still_running = True
            if still_running:
                self.close_poll_error = self.close_poll_error or (
                    f"worker pid={proc.pid} did not terminate after SIGTERM/SIGKILL "
                    f"(kill_attempted={self._kill_attempted})")
                err_u = CampaignAbortError(
                    f"Unreaped worker pid={proc.pid} did not terminate after SIGTERM/SIGKILL "
                    f"(kill_attempted={self._kill_attempted}; refusing to discard handle)")
                err_u.unreaped_pid = proc.pid  # type: ignore[attr-defined]
                raise err_u
            self.proc = None
            check_idle_and_health(self.cursor)
        if pending_fault is not None:
            raise pending_fault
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
                  expected_iq_m16_dispatches: str | int | None = None,
                  expected_fp4_pf_slab: int | None = None,
                  expected_fp4_pf_slab_dispatches: str | int | None = None,
                  expected_unpack_v2: int | None = None,
                  expected_fp4_global_fmt: str | None = None) -> dict[str, Any]:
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
            "banner_fp4_pf_slab": details["banner_fp4_pf_slab"],
            "fp4_pf_slab_dispatches": details["fp4_pf_slab_dispatches"],
            "fp4_pf_slab_dispatches_all": details["fp4_pf_slab_dispatches_all"],
            "fp4_pf_slab_dispatches_total": (sum(details["fp4_pf_slab_dispatches_all"])
                                             if details["fp4_pf_slab_dispatches_all"]
                                             else details["fp4_pf_slab_dispatches"]),
            "banner_unpack_v2": details["banner_unpack_v2"], "fp4_global_fmt": details["fp4_global_fmt"],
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
            expected_fp4_pf_slab=expected_fp4_pf_slab,
            expected_fp4_pf_slab_dispatches=expected_fp4_pf_slab_dispatches,
            expected_unpack_v2=expected_unpack_v2, expected_fp4_global_fmt=expected_fp4_global_fmt,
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
                         prof_tag: str = "muse_prefill", require_prof: bool = True,
                         kv: str = "f16", prof_bucket_names: Sequence[str] = PROF_BUCKETS_OF_INTEREST,
                         expected_fp4_pf_slab: int | None = None,
                         expected_fp4_pf_slab_dispatches: str | int | None = None,
                         expected_fp4_global_fmt: str | None = None) -> dict[str, Any]:
    """One-shot non-serve B70_PROF=1 run (`--tokens ... --gen ...`); saves full stdout/stderr logs.

    With `draft` set (e.g. DF2 verify profiling), pass `prof_tag="muse_decode"` and `require_prof=False`
    so an emitted `muse_decode` block is parsed without requiring `muse_prefill` token counts.
    """
    tokens_csv = ",".join(str(x) for x in prompt_ids)
    csv_bytes = len(tokens_csv.encode("utf-8"))
    if csv_bytes >= MAX_TOKENS_CSV_BYTES:
        raise ValueError(
            f"--tokens CSV is {csv_bytes} bytes (>= {MAX_TOKENS_CSV_BYTES} B cap; Linux "
            f"MAX_ARG_STRLEN={MAX_ARG_STRLEN_LIMIT} B rejects single argv >=131072 B with E2BIG); "
            "use run_serve_arm (tokens over stdin) for long prompts"
        )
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
    cmd = [str(binary), "--model", str(model), "--ctx", str(ctx), "--kv", kv, "--mode", mode,
           "--cards", "0"]
    if draft is not None:
        cmd += ["--draft", str(draft)]
    cmd += ["--tokens", tokens_csv, "--gen", str(gen_n), "--temp", "0"]
    if extra_args:
        cmd += list(extra_args)
    env = make_clean_env({"B70_PROF": "1", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
                          "B70_MUSE_FP4_PF_SLAB_STATS": "1", **env_extra})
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
        prof_buckets = summarize_prof_buckets(prof, prof_bucket_names)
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
            "cmd": cmd, "rc": rc, "wall_s": round(time.monotonic() - t0, 2), "kv": kv,
            "vram_gib": (max(combined_vram) if combined_vram else details["vram_gib"]),
            "oom": details["oom"], "banner_iq": details["banner_iq"], "banner_iq_strip": details["banner_iq_strip"],
            "banner_iq_m16": details["banner_iq_m16"], "banner_gemm_v2": details["banner_gemm_v2"],
            "banner_fp4_pf_slab": details["banner_fp4_pf_slab"],
            "fp4_pf_slab_dispatches": details["fp4_pf_slab_dispatches"],
            "fp4_pf_slab_dispatches_all": details["fp4_pf_slab_dispatches_all"],
            "banner_unpack_v2": details["banner_unpack_v2"], "fp4_global_fmt": details["fp4_global_fmt"],
            "banner_narrow": details["banner_narrow"], "banner_q4k": details["banner_q4k"],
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
            "banner_fp4_pf_slab": row["banner_fp4_pf_slab"],
            "fp4_pf_slab_dispatches": row["fp4_pf_slab_dispatches"],
            "fp4_pf_slab_dispatches_all": row["fp4_pf_slab_dispatches_all"],
            "fp4_global_fmt": row["fp4_global_fmt"],
            "banner_narrow": row["banner_narrow"], "banner_q4k": row["banner_q4k"],
            "unreaped_pid": unreaped_pid,
        }
        g_ok, g_errs = evaluate_arm_gate(
            common_row, expected_banner=expected_banner, expected_dispatches=expected_dispatches,
            expected_gen=gen_n, expected_dispatch_records=1,
            expected_iq_m16_fast=expected_iq_m16_fast, expected_gemm_v2=expected_gemm_v2,
            expected_iq_m16_dispatches=expected_iq_m16_dispatches,
            expected_narrow_dispatches=expected_narrow_dispatches,
            expected_fp4_pf_slab=expected_fp4_pf_slab,
            expected_fp4_pf_slab_dispatches=expected_fp4_pf_slab_dispatches,
            expected_fp4_global_fmt=expected_fp4_global_fmt)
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
        for bname in prof_buckets:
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


def _prof_bucket_ms_delta(b0: dict[str, Any], b1: dict[str, Any], bucket: str = PROF_ATTN_BUCKET) -> dict[str, Any]:
    r0, r1 = b0.get(bucket) or {}, b1.get(bucket) or {}
    m0, m1 = r0.get("ms_per_step"), r1.get("ms_per_step")
    ok0 = isinstance(m0, (int, float)) and not isinstance(m0, bool) and math.isfinite(m0) and m0 > 0
    ok1 = isinstance(m1, (int, float)) and not isinstance(m1, bool) and math.isfinite(m1) and m1 > 0
    return {
        "bucket": bucket,
        "ms_per_step_0": (m0 if ok0 else None),
        "ms_per_step_1": (m1 if ok1 else None),
        "delta_ms": (round(m1 - m0, 6) if (ok0 and ok1) else None),
        "ratio_1_vs_0": (round(m1 / m0, 6) if (ok0 and ok1) else None),
    }


def run_fp4_pf_slab_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.q4_model)
    ctx = FP4_PF_SLAB_CTX
    tok = tokenize_jobs_prompts(binary, model)
    p32768 = bms.unique_long(tok["prose"], FP4_PF_SLAB_PROMPT_TOKENS, FP4_PF_SLAB_PROMPT_TOKENS)
    if len(p32768) != FP4_PF_SLAB_PROMPT_TOKENS:
        raise RuntimeError(f"P32768 prompt has {len(p32768)} != {FP4_PF_SLAB_PROMPT_TOKENS} tokens")
    niah_ids = niah_prompt_ids(binary, model, min_tokens=FP4_PF_SLAB_PROMPT_TOKENS)
    if len(niah_ids) < FP4_PF_SLAB_PROMPT_TOKENS:
        raise RuntimeError(f"P32768 NIAH prompt has {len(niah_ids)} < {FP4_PF_SLAB_PROMPT_TOKENS} tokens")
    jobs = [("P32768", p32768, FP4_PF_SLAB_GEN), ("niah", niah_ids, 256)]
    early_eos = {"niah"}
    ctx_errs = context_budget_errors(ctx, jobs)
    if ctx_errs:
        raise ValueError(f"fp4_pf_slab context budget exceeded before launch: {'; '.join(ctx_errs)}")

    common_env = {**FP4_GLOBAL_KV_ENV, "B70_MUSE_FP4_PF_SLAB_STATS": "1"}

    rows: list[dict[str, Any]] = []
    for label, seq_arm in zip(ABBA_LABELS, ABBA_SEQ):
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=ctx, kv="q8_0", mode="balanced", cards="0",
            env_extra={**common_env, "B70_MUSE_FP4_PF_SLAB": seq_arm},
            extra_args=["--temp", "0"], jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"fp4_pf_slab_abba_{label}_slab_{seq_arm}.log", timeout_s=args.timeout,
            allow_early_eos_jobs=early_eos, expected_fp4_pf_slab=int(seq_arm),
            expected_fp4_pf_slab_dispatches=("positive" if seq_arm == "1" else "zero"),
            expected_dispatch_records=len(jobs), expected_fp4_global_fmt="f16")
        r["abba_label"] = label
        r["fp4_pf_slab"] = int(seq_arm)
        rows.append(r)
        print(f"[fp4_pf_slab] {label} FP4_PF_SLAB={seq_arm} gate_ok={r['gate_ok']} "
              f"slab_disp={r.get('fp4_pf_slab_dispatches')} "
              f"pf_tok_s={r['jobs'].get('P32768', {}).get('prefill_tok_s')} vram={r.get('vram_gib')}", flush=True)

    pf_vals = [(r["jobs"].get("P32768") or {}).get("prefill_tok_s") for r in rows]
    summary = _abba_or_none(pf_vals)
    mean_a, mean_b = summary["mean_a"], summary["mean_b"]
    speed_ok = bool(mean_a is not None and mean_b is not None and mean_b > mean_a)

    a_slab = [rows[i].get("fp4_pf_slab_dispatches") for i in (0, 3)]
    b_slab = [rows[i].get("fp4_pf_slab_dispatches") for i in (1, 2)]
    a_slab_all = [rows[i].get("fp4_pf_slab_dispatches_all") for i in (0, 3)]
    b_slab_all = [rows[i].get("fp4_pf_slab_dispatches_all") for i in (1, 2)]
    slab_disp_ok = bool(
        all(isinstance(d, int) and not isinstance(d, bool) and d == 0 for d in a_slab)
        and all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in b_slab)
        and all(isinstance(lst, list) and len(lst) == len(jobs) and all(x == 0 for x in lst) for lst in a_slab_all)
        and all(isinstance(lst, list) and len(lst) == len(jobs) and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in lst)
                for lst in b_slab_all)
    )

    vr = _mean_vram([rows[0], rows[3]], [rows[1], rows[2]])
    vram_ok = bool(vr["ok"] and vr["delta_gib"] == 0.0 and vr["vram_resolution_gib"] == VRAM_LOG_RESOLUTION_GIB)
    rep_a_ok, rep_a_errs = check_token_parity(rows[0]["jobs"], rows[3]["jobs"])
    rep_b_ok, rep_b_errs = check_token_parity(rows[1]["jobs"], rows[2]["jobs"])
    repeatability_ok = bool(rep_a_ok and rep_b_ok)
    args._fp4_pf_slab_a_ref = (rows[0]["jobs"], rows[3]["jobs"], bool(rows[0]["gate_ok"] and rows[3]["gate_ok"]))

    # Cross-arm quality (P32768 non-degeneracy hard-gated, greedy divergence warned) + live NIAH at >=32K tokens.
    texts: dict[int, str] = {}
    niah_evals: dict[str, Any] = {}
    for ri, r in enumerate(rows):
        j = r["jobs"].get("P32768") or {}
        ids = j.get("gen_ids") or []
        texts[ri] = (bms.decode_tokens(str(binary), str(model), ids, make_clean_env(),
                                      eos=bool(j.get("eos", False))) if ids else "")
        jn = r["jobs"].get("niah") or {}
        ids_n = jn.get("gen_ids") or []
        txt_n = (bms.decode_tokens(str(binary), str(model), ids_n, make_clean_env(),
                                  eos=bool(jn.get("eos", False))) if ids_n else "")
        ev = evaluate_niah_output(txt_n, NIAH_NEEDLE)
        ev["gate_ok"] = r["gate_ok"]
        ev["gen_sha256"] = jn.get("sha256")
        niah_evals[r["abba_label"]] = ev

    pair_specs = ((0, 1, "A0_vs_B0"), (0, 2, "A0_vs_B1"), (3, 1, "A1_vs_B0"), (3, 2, "A1_vs_B1"))
    pairs: dict[str, Any] = {}
    q_warnings: list[str] = []
    for ia, ib, pname in pair_specs:
        ja, jb = rows[ia]["jobs"].get("P32768") or {}, rows[ib]["jobs"].get("P32768") or {}
        c = compare_quality_outputs(ja, texts[ia], jb, texts[ib],
                                    label_a=f"FP4_PF_SLAB=0_{ABBA_LABELS[ia]}",
                                    label_b=f"FP4_PF_SLAB=1_{ABBA_LABELS[ib]}")
        pairs[pname] = c
        if c["warning"]:
            q_warnings.append(f"P32768 {pname}: {c['warning']}")
    cross_arm_quality_ok = bool(pairs) and all(p["pass"] for p in pairs.values())
    niah_ok = bool(all(ev["niah_pass"] and ev["gate_ok"] for ev in niah_evals.values()))
    for wmsg in q_warnings:
        print(f"[fp4_pf_slab] WARNING {wmsg}", flush=True)

    # B70_PROF=1 P32768 via --serve (tokens over stdin avoids MAX_ARG_STRLEN E2BIG on ~161 KB --tokens CSV).
    # muse_glimmer_graph.hpp prints [B70_PROF:muse_prefill] to stderr (log_path) after every serve request.
    prof_runs: dict[str, Any] = {}
    for tag, slab in (("slab_0", "0"), ("slab_1", "1")):
        prof_log_path = log_dir / f"fp4_pf_slab_prof_{tag}.stderr.log"
        pr = run_serve_arm(
            binary=binary, model=model, draft=None, mode="balanced", ctx=ctx, kv="q8_0", cards="0",
            env_extra={**FP4_GLOBAL_KV_ENV, "B70_MUSE_FP4_PF_SLAB": slab,
                       "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_PROF": "1"},
            extra_args=["--temp", "0"],
            jobs=[("P32768", p32768, FP4_PF_SLAB_GEN)], campaign_cursor=args.cursor,
            log_path=prof_log_path, timeout_s=args.timeout, allow_early_eos_jobs={"P32768"},
            expected_banner=None, expected_dispatches=None,
            expected_fp4_pf_slab=int(slab),
            expected_fp4_pf_slab_dispatches=("positive" if slab == "1" else "zero"),
            expected_dispatch_records=1, expected_fp4_global_fmt="f16")
        prof_log_txt = (prof_log_path.read_text(encoding="utf-8", errors="replace")
                        if prof_log_path.exists() else "")
        prof = parse_prof_report(prof_log_txt, "muse_prefill")
        prof_buckets = summarize_prof_buckets(prof, PROF_ATTN_BUCKETS)
        pf_job = (pr.get("jobs") or {}).get("P32768") or {}
        pr["prof_tag"] = "muse_prefill"
        pr["prof_required"] = True
        pr["prof_found"] = prof["found"]
        pr["prof"] = {k: v for k, v in prof.items() if k != "buckets"}
        pr["prof_buckets"] = prof_buckets
        pr["prefill"] = ({"n": pf_job.get("prompt_tokens"), "ms": pf_job.get("prefill_ms"),
                          "tok_s": pf_job.get("prefill_tok_s")} if pf_job else None)
        pr["prefill_tok_s"] = pf_job.get("prefill_tok_s")
        prof_errs = list(pr.get("gate_errors") or [])
        if not prof.get("found"):
            prof_errs.append("B70_PROF:muse_prefill report missing from serve log")
        else:
            steps = prof.get("steps")
            if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
                prof_errs.append(f"prof steps={steps!r} must be positive int")
            if prof.get("tokens") != len(p32768):
                prof_errs.append(f"prof tokens={prof.get('tokens')!r} != prompt tokens {len(p32768)}")
        attn_b = prof_buckets.get(PROF_ATTN_BUCKET)
        if attn_b is None or not (
                isinstance(attn_b.get("ms_per_step"), (int, float)) and not isinstance(attn_b.get("ms_per_step"), bool)
                and math.isfinite(attn_b["ms_per_step"]) and attn_b["ms_per_step"] > 0):
            prof_errs.append("B70_PROF:muse_prefill attention bucket missing or non-positive ms/step")
        pr["gate_errors"] = prof_errs
        pr["gate_ok"] = bool(pr.get("gate_ok")) and not prof_errs
        prof_runs[tag] = pr
        print(f"[fp4_pf_slab] PROF {tag} gate_ok={pr['gate_ok']} pf_tok_s={pr.get('prefill_tok_s')} "
              f"slab_disp={pr.get('fp4_pf_slab_dispatches')} attn_ms={((pr.get('prof_buckets') or {}).get(PROF_ATTN_BUCKET) or {}).get('ms_per_step')}",
              flush=True)

    prof_attn_delta = _prof_bucket_ms_delta(prof_runs["slab_0"].get("prof_buckets") or {},
                                            prof_runs["slab_1"].get("prof_buckets") or {}, PROF_ATTN_BUCKET)
    prof_slab_disp_ok = all(
        isinstance(pr.get("fp4_pf_slab_dispatches"), int) and not isinstance(pr.get("fp4_pf_slab_dispatches"), bool)
        and isinstance(pr.get("fp4_pf_slab_dispatches_all"), list)
        and len(pr["fp4_pf_slab_dispatches_all"]) == 1
        and (pr["fp4_pf_slab_dispatches"] == 0 if tag == "slab_0" else pr["fp4_pf_slab_dispatches"] > 0)
        for tag, pr in prof_runs.items()
    )
    prof_ok = bool(all(bool(pr.get("gate_ok")) for pr in prof_runs.values()) and prof_slab_disp_ok
                   and prof_attn_delta["ms_per_step_0"] is not None and prof_attn_delta["ms_per_step_1"] is not None)
    quality_niah_pass = bool(cross_arm_quality_ok and niah_ok)

    ok = bool(all(r["gate_ok"] for r in rows) and slab_disp_ok and repeatability_ok and vram_ok
              and speed_ok and quality_niah_pass and prof_ok)
    return {
        "pass": ok,
        "label": FP4_GLOBAL_KV_LABEL,
        "kv": "q8_0", "mode": "balanced", "ctx": ctx, "gen": FP4_PF_SLAB_GEN,
        "env_fp4_kv": dict(FP4_GLOBAL_KV_ENV),
        "arithmetic": "balanced_fp4_g32_f16_global_kv_abba(fp4_pf_slab_0 vs fp4_pf_slab_1, P32768)",
        "abba_order": list(ABBA_SEQ), "abba_labels": list(ABBA_LABELS),
        "summary": summary, "speedup": summary.get("speedup"), "gain_pct": summary.get("gain_pct"),
        "mean_prefill_tok_s_a0_b0_b1_a1": pf_vals,
        "speed_gate_mean_b_gt_a": speed_ok,
        "fp4_pf_slab_dispatch_gate_ok": slab_disp_ok,
        "a_arms_fp4_pf_slab_dispatches": a_slab, "b_arms_fp4_pf_slab_dispatches": b_slab,
        "quality_vs_control": {
            "pass": cross_arm_quality_ok, "warnings": q_warnings, "pairs": pairs,
            "prefix_agreement": pairs["A0_vs_B0"]["prefix_agreement"], "jaccard": pairs["A0_vs_B0"]["jaccard"],
        },
        "niah": {
            "pass": niah_ok, "needle": NIAH_NEEDLE, "prompt_tokens": len(niah_ids),
            "prompt_sha256": sha_ids(niah_ids), "evals": niah_evals,
        },
        "cross_arm_quality_niah_ok": quality_niah_pass,
        "repeatability_ok": repeatability_ok,
        "repeat_a0_a1_ok": rep_a_ok, "repeat_a0_a1_errors": rep_a_errs,
        "repeat_b0_b1_ok": rep_b_ok, "repeat_b0_b1_errors": rep_b_errs,
        "vram_check": vr, "vram_resolution_gib": VRAM_LOG_RESOLUTION_GIB,
        "prof_attention_ms_delta": prof_attn_delta,
        "prof_slab_dispatch_gate_ok": prof_slab_disp_ok,
        "prof_ok": prof_ok,
        "prof_summary": {
            tag: {"gate_ok": pr["gate_ok"], "prefill_tok_s": pr.get("prefill_tok_s"),
                  "fp4_pf_slab_dispatches": pr.get("fp4_pf_slab_dispatches"),
                  "attention_ms_per_step": ((pr.get("prof_buckets") or {}).get(PROF_ATTN_BUCKET) or {}).get("ms_per_step"),
                  "wall_ms_per_step": (pr.get("prof") or {}).get("wall_ms_per_step"),
                  "prof_buckets": pr.get("prof_buckets") or {}}
            for tag, pr in prof_runs.items()
        },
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
        "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1",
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
            expected_gemm_v2=int(seq_arm), expected_iq_m16_fast=1,
            expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
            expected_fp4_global_fmt="off")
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
            expected_gemm_v2=int(gv), expected_iq_m16_fast=1, expected_fp4_pf_slab=1,
            expected_fp4_pf_slab_dispatches="zero", expected_fp4_global_fmt="off")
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

    base_tps = WAVE2AT_BASELINE_TOK_S
    vs_w2at = (round(mean_b / base_tps, 6) if mean_b is not None else None)
    non_regression_ok = bool(mean_b is not None and mean_b >= 0.99 * base_tps)
    fp4_zero_ok = all(r.get("fp4_pf_slab_dispatches") == 0 for r in rows)
    ok = (all(r["gate_ok"] for r in rows) and disp_pos_all and fp4_zero_ok and non_regression_ok and vram_ok
          and rb_ok and b_rep_ok and cross_bit_exact_ok and all(pr["gate_ok"] for pr in prof_runs.values()))
    return {
        "pass": bool(ok),
        "arithmetic": "balanced_abba(gemm_v2_0 vs gemm_v2_1 non-regression sanity vs Wave-2AT 2019.47 tok/s baseline; --kv f16)",
        "wave2at_baseline_tok_s": base_tps,
        "mean_b_vs_wave2at_baseline_ratio": vs_w2at,
        "non_regression_ok": non_regression_ok,
        "fp4_pf_slab_dispatches_zero_ok": fp4_zero_ok,
        "fp4_pf_slab_dispatches_values": [r.get("fp4_pf_slab_dispatches") for r in rows],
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


def run_iq_unpack_v2_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    """Optional Track A2 section (only run when explicitly listed in --sections)."""
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    tok = tokenize_jobs_prompts(binary, model)
    p2048 = bms.unique_long(tok["prose"], 2048, 2048)
    jobs = [("P2048", p2048, 16)]
    ctx_errs = context_budget_errors(args.ctx, jobs)
    if ctx_errs:
        raise ValueError(f"iq_unpack_v2 context budget exceeded before launch: {'; '.join(ctx_errs)}")

    common_env = {
        "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
        "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_M16_FAST": "1",
        "B70_MUSE_Q8P_NARROW_WK": "13", "B70_MUSE_IQ_STRIP_GEMM_V2": "1",
        "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1",
    }
    rows: list[dict[str, Any]] = []
    for label, seq_arm in zip(ABBA_LABELS, ABBA_SEQ):
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, "B70_MUSE_IQ_STRIP_UNPACK_V2": seq_arm}, extra_args=["--temp", "0"],
            jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"iq_unpack_v2_abba_{label}_unpack_{seq_arm}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1, expected_dispatches="positive",
            expected_dispatch_records=len(jobs), expected_narrow=GSQ_DEFAULT_NARROW,
            expected_q4k=GSQ_DEFAULT_Q4K, expected_gemm_v2=1, expected_iq_m16_fast=1,
            expected_unpack_v2=int(seq_arm), expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
            expected_fp4_global_fmt="off")
        r["abba_label"] = label
        r["unpack_v2"] = int(seq_arm)
        rows.append(r)
        print(f"[iq_unpack_v2] {label} UNPACK_V2={seq_arm} gate_ok={r['gate_ok']} "
              f"pf_tok_s={r['jobs'].get('P2048', {}).get('prefill_tok_s')} vram={r.get('vram_gib')}", flush=True)

    pf_vals = [(r["jobs"].get("P2048") or {}).get("prefill_tok_s") for r in rows]
    summary = _abba_or_none(pf_vals)
    mean_a, mean_b = summary["mean_a"], summary["mean_b"]
    speed_ok = bool(mean_a is not None and mean_b is not None and mean_b >= mean_a)
    vr = _mean_vram([rows[0], rows[3]], [rows[1], rows[2]])
    vram_ok = bool(vr["ok"] and vr["delta_gib"] == 0.0 and vr["vram_resolution_gib"] == VRAM_LOG_RESOLUTION_GIB)
    disp_pos_all = all(isinstance(r.get("iq_strip_dispatches"), int) and r.get("iq_strip_dispatches") > 0 for r in rows)
    rb_ok, _ = check_token_parity(rows[0]["jobs"], rows[3]["jobs"])
    b_rep_ok, _ = check_token_parity(rows[1]["jobs"], rows[2]["jobs"])
    cross_errs: list[str] = []
    for a_idx in (0, 3):
        for b_idx in (1, 2):
            _cok, c_errs = check_token_parity(rows[a_idx]["jobs"], rows[b_idx]["jobs"])
            cross_errs.extend(c_errs)
    cross_ok = not cross_errs
    ok = bool(all(r["gate_ok"] for r in rows) and speed_ok and vram_ok and disp_pos_all
              and rb_ok and b_rep_ok and cross_ok)
    return {
        "pass": ok, "arithmetic": "optional_a2_abba(unpack_v2_0 vs unpack_v2_1, P2048 Balanced --kv f16)",
        "summary": summary, "speed_gate_mean_b_ge_a": speed_ok,
        "repeatability_ok": bool(rb_ok and b_rep_ok), "cross_arm_bit_exact_ok": cross_ok,
        "cross_arm_bit_exact_errors": cross_errs, "dispatches_positive_ok": disp_pos_all,
        "vram_check": vr, "runs": [strip_jobs(r) for r in rows],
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
    niah_jobs = [("niah", niah_ids, 256)]
    ctx_errs = context_budget_errors(args.ctx, jobs_a + niah_jobs)
    if ctx_errs:
        raise ValueError(f"quality context budget exceeded before launch: {'; '.join(ctx_errs)}")

    early_eos = set(QUALITY_PROMPT_KEYS)
    arm_cfgs = [
        ("legacy_off", {"B70_MUSE_FP4_PF_SLAB": "0", "B70_MUSE_IQ_M16_FAST": "0",
                        "B70_MUSE_IQ_STRIP_GEMM_V2": "0"}, 0, 0, 0),
        ("defaults", {"B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_IQ_M16_FAST": "1",
                      "B70_MUSE_IQ_STRIP_GEMM_V2": "1"}, 1, 1, 1),
    ]
    common_env = {
        "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
        "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
        "B70_MUSE_Q8P_NARROW_WK": "13", "B70_MUSE_FP4_PF_SLAB_STATS": "1",
    }

    arms: dict[str, dict[str, Any]] = {}
    for tag, env, m16_v, gv_v, slab_v in arm_cfgs:
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, **env}, extra_args=["--temp", "0"], jobs=jobs_a, campaign_cursor=args.cursor,
            log_path=log_dir / f"quality_{tag}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1, expected_dispatches="positive", allow_early_eos_jobs=early_eos,
            expected_dispatch_records=len(jobs_a), expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
            expected_iq_m16_fast=m16_v, expected_gemm_v2=gv_v,
            expected_fp4_pf_slab=slab_v, expected_fp4_pf_slab_dispatches="zero", expected_fp4_global_fmt="off")
        for _name, j in r["jobs"].items():
            txt = bms.decode_tokens(str(binary), str(model), j["gen_ids"], make_clean_env(), eos=j["eos"])
            j["text"] = txt
            j["text_sha256"] = sha_text(txt)
        arms[tag] = r
        print(f"[quality] {tag} gate_ok={r['gate_ok']} shas={ {k: v['sha12'] for k, v in r['jobs'].items()} }", flush=True)

    per_prompt: dict[str, Any] = {}
    warnings: list[str] = []
    quality_a_ok = (arms["legacy_off"]["gate_ok"] and arms["defaults"]["gate_ok"]
                    and arms["legacy_off"].get("fp4_pf_slab_dispatches") == 0
                    and arms["defaults"].get("fp4_pf_slab_dispatches") == 0)
    for k in QUALITY_PROMPT_KEYS:
        ja = arms["legacy_off"]["jobs"].get(k)
        jb = arms["defaults"]["jobs"].get(k)
        if ja is None or jb is None:
            per_prompt[k] = {"pass": False, "error": "missing job output"}
            quality_a_ok = False
            continue
        cmp_res = compare_quality_outputs(ja, ja.get("text", ""), jb, jb.get("text", ""),
                                          label_a="legacy_off", label_b="defaults")
        per_prompt[k] = cmp_res
        if cmp_res["warning"]:
            warnings.append(f"{k}: {cmp_res['warning']}")
            print(f"[quality] WARNING {k}: {cmp_res['warning']}", flush=True)
        quality_a_ok = quality_a_ok and cmp_res["pass"]
        print(f"[quality] {k} pass={cmp_res['pass']} diverged={cmp_res['diverged']} "
              f"prefix_agr={cmp_res['prefix_agr']} jaccard={cmp_res['jaccard']}", flush=True)

    niah_arms: dict[str, dict[str, Any]] = {}
    niah_evals: dict[str, dict[str, Any]] = {}
    for tag, env, m16_v, gv_v, slab_v in arm_cfgs:
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, **env}, extra_args=["--temp", "0"], jobs=niah_jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"niah_{tag}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1, expected_dispatches="positive", allow_early_eos_jobs={"niah"},
            expected_dispatch_records=len(niah_jobs), expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
            expected_iq_m16_fast=m16_v, expected_gemm_v2=gv_v,
            expected_fp4_pf_slab=slab_v, expected_fp4_pf_slab_dispatches="zero", expected_fp4_global_fmt="off")
        j = r["jobs"].get("niah") or {}
        txt = (bms.decode_tokens(str(binary), str(model), j["gen_ids"], make_clean_env(), eos=j.get("eos", False))
               if j.get("gen_ids") else "")
        niah_arms[tag] = r
        ev = evaluate_niah_output(txt, NIAH_NEEDLE)
        ev["gen_sha256"] = j.get("sha256")
        ev["gate_ok"] = r["gate_ok"]
        niah_evals[tag] = ev
        print(f"[quality] NIAH {tag} gate_ok={r['gate_ok']} niah_pass={ev['niah_pass']} needle={NIAH_NEEDLE!r}", flush=True)

    niah_pass = bool(niah_arms["legacy_off"]["gate_ok"] and niah_arms["defaults"]["gate_ok"]
                     and niah_evals["legacy_off"]["niah_pass"] and niah_evals["defaults"]["niah_pass"])

    return {
        "pass": bool(quality_a_ok and niah_pass),
        "arithmetic": "balanced_greedy_temp0 --kv f16 (legacy (0,0,0) vs Wave-2AU defaults (FP4_PF_SLAB=1, IQ_M16_FAST=1, GEMM_V2=1); fp4_pf_slab_dispatches==0; divergence warned, degeneracy/NIAH hard-gated)",
        "min_prompt_tokens": min(len(v) for v in prompt_ids.values()),
        "prompt_tokens": {k: len(v) for k, v in prompt_ids.items()},
        "warnings": warnings, "per_prompt": per_prompt,
        "niah": {
            "pass": niah_pass, "niah_pass_legacy_off": niah_evals["legacy_off"]["niah_pass"],
            "niah_pass_defaults": niah_evals["defaults"]["niah_pass"],
            "needle": NIAH_NEEDLE, "prompt_tokens": len(niah_ids), "prompt_sha256": sha_ids(niah_ids),
            "legacy_off": niah_evals["legacy_off"], "defaults": niah_evals["defaults"],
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
    for tag, slab in (("fp4_pf_slab_0", "0"), ("fp4_pf_slab_1", "1")):
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="lossless", cards="0",
            env_extra={"B70_MUSE_FP4_PF_SLAB": slab, "B70_MUSE_FP4_PF_SLAB_STATS": "1",
                       "B70_MUSE_IQ_M16_FAST": "1", "B70_MUSE_IQ_STRIP_GEMM_V2": "1",
                       "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
                       "B70_MUSE_Q8P_NARROW_STATS": "1",
                       "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1"},
            extra_args=["--temp", "0"], jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"ll_parity_{tag}.log", timeout_s=args.timeout,
            expected_banner=BANNER_LLMODE, expected_dispatches="zero", expected_dispatch_records=len(jobs),
            expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=q4k_banner(0, "off"),
            expected_narrow_dispatches="zero",
            expected_iq_m16_fast=1, expected_gemm_v2=1, expected_iq_m16_dispatches="zero",
            expected_fp4_pf_slab=int(slab), expected_fp4_pf_slab_dispatches="zero",
            expected_fp4_global_fmt="off")
        arms[tag] = r
    a0, a1 = arms["fp4_pf_slab_0"], arms["fp4_pf_slab_1"]
    p_ok, p_errs = check_token_parity(a0["jobs"], a1["jobs"])
    gates_ok = bool(a0["gate_ok"] and a1["gate_ok"])
    active_vals = [(a.get("banner_iq") or {}).get("active") for a in arms.values()]
    disp_vals = [a.get("iq_strip_dispatches") for a in arms.values()]
    m16_disp_vals = [a.get("iq_m16_dispatches") for a in arms.values()]
    ndisp_vals = [a.get("q8p_narrow_dispatches") for a in arms.values()]
    slab_disp_vals = [a.get("fp4_pf_slab_dispatches") for a in arms.values()]
    slab_banners = [(a.get("banner_fp4_pf_slab") or {}).get("fp4_pf_slab") for a in arms.values()]

    def _all_zero_per_job(key: str) -> bool:
        return all(isinstance(a.get(key), list) and len(a[key]) == len(jobs) and all(x == 0 for x in a[key])
                   for a in arms.values())

    all_counters_zero = bool(
        all(v == 0 for v in disp_vals + m16_disp_vals + ndisp_vals + slab_disp_vals)
        and all(_all_zero_per_job(k) for k in ("iq_strip_dispatches_all", "iq_m16_dispatches_all",
                                              "q8p_narrow_dispatches_all", "fp4_pf_slab_dispatches_all"))
    )
    ok = bool(gates_ok and p_ok and all_counters_zero and slab_banners == [0, 1]
              and all(a == 0 for a in active_vals))
    res = {
        "pass": ok, "arithmetic": "exact_lossless_fp4_pf_slab_0_vs_1", "gates_ok": gates_ok,
        "sha256_exact_match": p_ok, "parity_errors": p_errs,
        "active_values": active_vals, "dispatches_values": disp_vals,
        "iq_m16_dispatches_values": m16_disp_vals,
        "q8p_narrow_dispatches_values": ndisp_vals,
        "fp4_pf_slab_dispatches_values": slab_disp_vals,
        "fp4_pf_slab_banners": slab_banners,
        "sha_fp4_pf_slab_0": {k: v["sha256"] for k, v in a0["jobs"].items()},
        "sha_fp4_pf_slab_1": {k: v["sha256"] for k, v in a1["jobs"].items()},
        "prompt_tokens": len(ids_long),
        "runs": {tag: strip_jobs(a) for tag, a in arms.items()},
    }
    print(f"[ll_parity] pass={ok} sha_exact={p_ok} active={active_vals} strip_disp={disp_vals} "
          f"m16_disp={m16_disp_vals} narrow_disp={ndisp_vals} slab_disp={slab_disp_vals}", flush=True)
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
                     "B70_MUSE_IQ_STRIP_GEMM_V2": "1",
                     "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1"}
        df2_env = {"B70_MUSE_DF2_GUMBEL": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
                   "B70_MUSE_Q8P_NARROW_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
                   "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_M16_FAST": "1",
                   "B70_MUSE_IQ_STRIP_GEMM_V2": "1",
                   "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1"}
        plain = run_serve_arm(
            draft=None, env_extra=plain_env,
            extra_args=["--temp", "0"], jobs=jobs,
            log_path=log_dir / f"golden_plain_{qkey}.log",
            allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS),
            expected_banner=exp_banner_ll, expected_dispatches="zero",
            expected_dispatch_records=len(jobs), expected_narrow=exp_n_ud, expected_q4k=exp_q_ud,
            expected_narrow_dispatches="zero",
            expected_iq_m16_fast=1, expected_gemm_v2=1, expected_iq_m16_dispatches="zero",
            expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
            expected_fp4_global_fmt="off", **common)
        df2 = run_serve_arm(
            draft=drafter, env_extra=df2_env,
            extra_args=["--temp", "0", "--spec", "15"], jobs=df2_jobs,
            log_path=log_dir / f"golden_df2_{qkey}.log",
            expected_banner=exp_banner_ll, expected_dispatches="zero",
            expected_gumbel_flag="1", expected_dispatch_records=len(df2_jobs),
            expected_narrow=exp_n_ud, expected_q4k=exp_q_ud,
            expected_narrow_dispatches="zero",
            expected_iq_m16_fast=1, expected_gemm_v2=1, expected_iq_m16_dispatches="zero",
            expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
            expected_fp4_global_fmt="off", **common)
        shas_ok, shas_info = compare_golden_shas(plain["jobs"], exp_golden[qkey], GOLDEN_KEYS)
        df2_sha_ok, df2_info = compare_golden_shas(df2["jobs"], {"math": exp_golden[qkey]["df2_ll_math_g128"]}, ["math"])
        df2_parity = ("math" in df2["jobs"] and "math" in plain["jobs"]
                      and df2["jobs"]["math"]["gen_ids"] == plain["jobs"]["math"]["gen_ids"][:128])
        m16_zero = bool(plain.get("iq_m16_dispatches") == 0 and df2.get("iq_m16_dispatches") == 0)
        slab_zero = bool(plain.get("fp4_pf_slab_dispatches") == 0 and df2.get("fp4_pf_slab_dispatches") == 0)
        ok = bool(plain["gate_ok"] and df2["gate_ok"] and shas_ok and df2_sha_ok and df2_parity and m16_zero and slab_zero)
        res["models"][qkey] = {
            "pass": ok, "shas_ok": shas_ok, "shas_info": shas_info, "df2_sha_ok": df2_sha_ok, "df2_info": df2_info,
            "df2_parity": df2_parity, "iq_m16_dispatches_zero": m16_zero,
            "fp4_pf_slab_dispatches_zero": slab_zero,
            "plain_iq_m16_dispatches": plain.get("iq_m16_dispatches"),
            "df2_iq_m16_dispatches": df2.get("iq_m16_dispatches"),
            "plain_fp4_pf_slab_dispatches": plain.get("fp4_pf_slab_dispatches"),
            "df2_fp4_pf_slab_dispatches": df2.get("fp4_pf_slab_dispatches"),
            "plain_gate_errors": plain["gate_errors"], "df2_gate_errors": df2["gate_errors"],
            "plain": strip_jobs(plain), "df2": strip_jobs(df2),
        }
        res["pass"] = res["pass"] and ok
        print(f"[golden] {qkey} pass={ok} shas_ok={shas_ok} df2_sha_ok={df2_sha_ok} "
              f"df2_parity={df2_parity} m16_zero={m16_zero} slab_zero={slab_zero}", flush=True)
    return res


def run_rollback_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    q4_model = Path(args.q4_model)
    drafter = Path(args.drafter)
    tok = tokenize_jobs_prompts(binary, model)
    tok_q4 = tokenize_jobs_prompts(binary, q4_model)
    fp_jobs = [("P32768", bms.unique_long(tok_q4["prose"], FP4_PF_SLAB_PROMPT_TOKENS, FP4_PF_SLAB_PROMPT_TOKENS),
                FP4_PF_SLAB_GEN)]
    p_jobs = [("P2048", bms.unique_long(tok["prose"], 2048, 2048), 16)]
    m16_jobs = [(k, tok[k], 128) for k in QUALITY_PROMPT_KEYS]
    df2_jobs = [("math", tok["math"], 64)]
    ctx_errs = context_budget_errors(args.ctx, p_jobs + m16_jobs + df2_jobs)
    ctx_errs += context_budget_errors(FP4_PF_SLAB_CTX, fp_jobs)
    if ctx_errs:
        raise ValueError(f"rollback context budget exceeded before launch: {'; '.join(ctx_errs)}")
    fp_p_sha = sha_ids(fp_jobs[0][1])
    p_sha = sha_ids(p_jobs[0][1])
    res: dict[str, Any] = {
        "pass": True,
        "arithmetic": "rollback_fp4_pf_slab_0_iq_m16_fast_0_gemm_v2_0_narrow_wk_0_chain_all_0_iq_strip_q8p_0",
        "checks": {},
    }

    def _record(key: str, ok: bool, detail: dict[str, Any]) -> None:
        res["checks"][key] = {"pass": bool(ok), **detail}
        res["pass"] = bool(res["pass"] and ok)

    # 1. B70_MUSE_FP4_PF_SLAB=0 rollback on UD-Q4_K_XL FP4-G32-F16 global KV (same P32768 job as fp4_pf_slab A arms).
    fp0_kw = dict(
        binary=binary, model=q4_model, draft=None, ctx=FP4_PF_SLAB_CTX, kv="q8_0", mode="balanced", cards="0",
        env_extra={**FP4_GLOBAL_KV_ENV, "B70_MUSE_FP4_PF_SLAB": "0", "B70_MUSE_FP4_PF_SLAB_STATS": "1"},
        extra_args=["--temp", "0"], jobs=fp_jobs, campaign_cursor=args.cursor, timeout_s=args.timeout,
        expected_fp4_pf_slab=0, expected_fp4_pf_slab_dispatches="zero",
        expected_fp4_global_fmt="f16", expected_dispatch_records=len(fp_jobs),
    )
    fp0 = run_serve_arm(log_path=log_dir / "rollback_fp4_pf_slab_0.log", **fp0_kw)
    cached_fp = getattr(args, "_fp4_pf_slab_a_ref", None)
    if (cached_fp is not None and cached_fp[2]
            and (cached_fp[0].get("P32768") or {}).get("prompt_sha256") == fp_p_sha
            and (cached_fp[1].get("P32768") or {}).get("prompt_sha256") == fp_p_sha):
        fp_ref0 = {"P32768": cached_fp[0]["P32768"]}
        fp_ref1 = {"P32768": cached_fp[1]["P32768"]}
        pf_p0, pf_e0 = check_token_parity(fp0["jobs"], fp_ref0)
        pf_p1, pf_e1 = check_token_parity(fp0["jobs"], fp_ref1)
        fp_par, fp_errs, fp_src = (pf_p0 and pf_p1), (pf_e0 + pf_e1), "fp4_pf_slab_A0_and_A1"
        fp_ref_gate = True
    else:
        fp0_ref = run_serve_arm(log_path=log_dir / "rollback_fp4_pf_slab_0_ref.log", **fp0_kw)
        fp_par, fp_errs = check_token_parity(fp0["jobs"], fp0_ref["jobs"])
        fp_ref_gate, fp_src = bool(fp0_ref["gate_ok"]), "matched_local_fp4_pf_slab_0_ref"
    _record("fp4_pf_slab_0_rollback", bool(fp0["gate_ok"] and fp_ref_gate and fp_par
                                          and fp0.get("fp4_pf_slab_dispatches") == 0
                                          and (fp0.get("banner_fp4_pf_slab") or {}).get("fp4_pf_slab") == 0), {
        "fp4_pf_slab": (fp0.get("banner_fp4_pf_slab") or {}).get("fp4_pf_slab"),
        "fp4_pf_slab_dispatches": fp0.get("fp4_pf_slab_dispatches"),
        "parity_vs_ref": fp_par, "parity_errors": fp_errs, "ref_source": fp_src, "run": strip_jobs(fp0),
    })

    # 2. B70_MUSE_IQ_M16_FAST=0 rollback (DF2 Balanced, matched local reference).
    m16_0_env = {"B70_MUSE_IQ_M16_FAST": "0", "B70_MUSE_IQ_M16_STATS": "1",
                 "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_STRIP_Q8P": "1",
                 "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                 "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_Q8P_NARROW_WK": "13",
                 "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1"}
    m16_kw = dict(
        binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=m16_0_env, extra_args=["--temp", "0", "--spec", "15"], jobs=m16_jobs,
        campaign_cursor=args.cursor, timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="zero", expected_dispatch_records=len(m16_jobs),
        expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
        expected_iq_m16_fast=0, expected_gemm_v2=1, expected_iq_m16_dispatches="zero",
        expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
        expected_fp4_global_fmt="off",
    )
    m16_0_ref = run_serve_arm(log_path=log_dir / "rollback_iq_m16_fast_0_ref.log", **m16_kw)
    m16_0 = run_serve_arm(log_path=log_dir / "rollback_iq_m16_fast_0.log", **m16_kw)
    m16_par, m16_errs = check_token_parity(m16_0["jobs"], m16_0_ref["jobs"])
    _record("iq_m16_fast_0_rollback", bool(m16_0["gate_ok"] and m16_0_ref["gate_ok"] and m16_par
                                           and m16_0.get("iq_m16_dispatches") == 0
                                           and (m16_0.get("banner_iq_m16") or {}).get("iq_m16_fast") == 0), {
        "iq_m16_fast": (m16_0.get("banner_iq_m16") or {}).get("iq_m16_fast"),
        "iq_m16_dispatches": m16_0.get("iq_m16_dispatches"),
        "parity_vs_ref": m16_par, "parity_errors": m16_errs, "ref_source": "matched_local_iq_m16_fast_0_ref",
        "run": strip_jobs(m16_0),
    })

    # 3. B70_MUSE_IQ_STRIP_GEMM_V2=0 rollback (P2048 Balanced).
    gv2_0_env = {"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                 "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_M16_FAST": "1",
                 "B70_MUSE_Q8P_NARROW_WK": "13", "B70_MUSE_IQ_STRIP_GEMM_V2": "0",
                 "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1"}
    gv2_0_kw = dict(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=gv2_0_env, extra_args=["--temp", "0"], jobs=p_jobs,
        campaign_cursor=args.cursor, timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="positive", expected_dispatch_records=len(p_jobs),
        expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
        expected_gemm_v2=0, expected_iq_m16_fast=1,
        expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
        expected_fp4_global_fmt="off",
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

    # 4. B70_MUSE_Q8P_NARROW_WK=0 rollback (DF2 Balanced) — P1-5 per-job record count enforced on BOTH arms.
    nw0_env = {"B70_MUSE_Q8P_NARROW_WK": "0", "B70_MUSE_Q4K_RAW_DPAS": "0",
               "B70_MUSE_Q8P_NARROW_STATS": "1", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
               "B70_MUSE_IQ_M16_FAST": "1", "B70_MUSE_IQ_STRIP_GEMM_V2": "1",
               "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1",
               "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1"}
    nw0_kw = dict(
        binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=nw0_env, extra_args=["--temp", "0", "--spec", "15"], jobs=df2_jobs,
        campaign_cursor=args.cursor, timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="zero",
        expected_narrow=narrow_banner(0, 0, 0), expected_q4k=GSQ_DEFAULT_Q4K,
        expected_narrow_dispatches="zero",
        expected_iq_m16_fast=1, expected_gemm_v2=1,
        expected_dispatch_records=len(df2_jobs),
        expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
        expected_fp4_global_fmt="off",
    )
    nw0_ref = run_serve_arm(log_path=log_dir / "rollback_nw_0_ref.log", **nw0_kw)
    nw0 = run_serve_arm(log_path=log_dir / "rollback_nw_0.log", **nw0_kw)
    nw_par, nw_errs = check_token_parity(nw0["jobs"], nw0_ref["jobs"])
    nw_recs_ok = bool(nw0.get("q8p_narrow_dispatches_all") == [0] * len(df2_jobs)
                      and nw0_ref.get("q8p_narrow_dispatches_all") == [0] * len(df2_jobs))
    _record("narrow_wk_0_rollback", bool(nw0["gate_ok"] and nw0_ref["gate_ok"] and nw_par and nw_recs_ok
                                         and nw0.get("q8p_narrow_dispatches") == 0
                                         and (nw0.get("banner_narrow") or {}).get("narrow_wk") == 0), {
        "narrow_wk": (nw0.get("banner_narrow") or {}).get("narrow_wk"),
        "q8p_narrow_dispatches": nw0.get("q8p_narrow_dispatches"), "nw0_records_ok": nw_recs_ok,
        "parity_vs_ref": nw_par, "parity_errors": nw_errs, "run": strip_jobs(nw0), "ref": strip_jobs(nw0_ref),
    })

    # 5. B70_MUSE_IQ_STRIP_CHAIN_ALL=0 rollback (P2048 Balanced).
    ca0_env = {"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
               "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "0",
               "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_IQ_M16_FAST": "1",
               "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1"}
    ca0_kw = dict(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=ca0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
        timeout_s=args.timeout, expected_banner=BANNER_CHAIN_0, expected_dispatches="positive",
        expected_dispatch_records=len(p_jobs), expected_iq_m16_fast=1, expected_gemm_v2=1,
        expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
        expected_fp4_global_fmt="off",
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

    # 6. B70_MUSE_IQ_STRIP_Q8P=0 rollback (P2048 Balanced).
    q8p0_env = {"B70_MUSE_IQ_STRIP_Q8P": "0", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
                "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_IQ_M16_FAST": "1",
                "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1"}
    q8p0_kw = dict(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=q8p0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
        timeout_s=args.timeout, expected_banner=BANNER_Q8P_0, expected_dispatches="zero",
        expected_dispatch_records=len(p_jobs), expected_iq_m16_fast=1, expected_gemm_v2=1,
        expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
        expected_fp4_global_fmt="off",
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
    res["faults_ok"] = bool(faults_ok_rb and tot_rb == 0 and res["journal_faults"] == 0
                            and res["cumulative_stderr_faults"] == 0)
    res["pass"] = bool(res["pass"] and res["faults_ok"])
    print(f"[rollback] pass={res['pass']} checks={ {k: v['pass'] for k, v in res['checks'].items()} } "
          f"TOTAL_NEW_GPU_FAULTS={tot_rb} (journal={res['journal_faults']}, stderr={res['cumulative_stderr_faults']})", flush=True)
    return res


# ---------------------------------------------------------------------------
# Markdown summary & CLI
# ---------------------------------------------------------------------------


def render_summary_md(r: dict[str, Any]) -> str:
    lines = [
        "# Wave-2AU Track B FP4 prefill slab (+ optional A2 IQ strip unpack v2) ABBA, quality/NIAH, lossless parity & rollback receipt", "",
        f"- Binary: `{r.get('binary')}` (SHA-256 `{r.get('binary_sha256')}`)",
        f"- Total new GPU faults: `{r.get('total_new_gpu_faults')}` (journal={r.get('journal_faults')}, stderr={r.get('stderr_faults')})",
        f"- PASS: `{r.get('pass')}` (overall_ok=`{r.get('overall_ok')}`)", "",
        "| Section | Pass | Headline |", "|---|---|---|",
    ]
    for name, sec in r.get("sections", {}).items():
        detail = ""
        if name == "fp4_pf_slab":
            s = sec.get("summary") or {}
            detail = (f"prefill {s.get('mean_a')} -> {s.get('mean_b')} tok/s ({s.get('speedup')}x), "
                      f"slab_disp A={sec.get('a_arms_fp4_pf_slab_dispatches')} B={sec.get('b_arms_fp4_pf_slab_dispatches')}, "
                      f"attn_ms_delta={(sec.get('prof_attention_ms_delta') or {}).get('delta_ms')}, "
                      f"niah_pass={(sec.get('niah') or {}).get('pass')}, repeatability_ok={sec.get('repeatability_ok')}")
        elif name == "iq_prefill":
            s = sec.get("summary") or {}
            detail = (f"prefill mean_b={s.get('mean_b')} tok/s vs W2AT {sec.get('wave2at_baseline_tok_s')} "
                      f"(ratio {sec.get('mean_b_vs_wave2at_baseline_ratio')}), non_regression_ok={sec.get('non_regression_ok')}, "
                      f"fp4_slab_disp={sec.get('fp4_pf_slab_dispatches_values')}")
        elif name == "iq_unpack_v2":
            s = sec.get("summary") or {}
            detail = (f"unpack_v2 prefill {s.get('mean_a')} -> {s.get('mean_b')} tok/s, "
                      f"cross_arm_bit_exact_ok={sec.get('cross_arm_bit_exact_ok')}")
        elif name == "quality":
            niah = sec.get("niah") or {}
            detail = (f"niah_pass={niah.get('pass')}, warnings={len(sec.get('warnings') or [])}, "
                      + ", ".join(f"{k}:{v.get('pass')}" for k, v in (sec.get("per_prompt") or {}).items()))
        elif name == "ll_parity":
            detail = (f"sha256_exact_match={sec.get('sha256_exact_match')}, strip_disp={sec.get('dispatches_values')}, "
                      f"m16_disp={sec.get('iq_m16_dispatches_values')}, narrow_disp={sec.get('q8p_narrow_dispatches_values')}, "
                      f"slab_disp={sec.get('fp4_pf_slab_dispatches_values')}")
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
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/muse_2au/abba_2au"))
    ap.add_argument("--sections", default=DEFAULT_SECTIONS,
                    help=f"Comma-separated subset of {KNOWN_SECTIONS} (incl. optional iq_unpack_v2) or 'all' (default: all -> {','.join(ALL_SECTIONS)})")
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
    # Live-only preflight (never runs under --self-test): reject pre-Wave-2AU binary, and A2-less binary only if iq_unpack_v2 requested.
    check_wave2au_binary(args.binary, require_a2=("iq_unpack_v2" in sections))
    binary_sha = sha256_file(args.binary)
    if args.installed_binary is not None and sha256_file(args.installed_binary) != binary_sha:
        raise RuntimeError(f"Binary SHA-256 mismatch: {args.binary} != {args.installed_binary}")
    for label, p in (("gsq-model", args.gsq_model), ("q5-model", args.q5_model), ("q4-model", args.q4_model)):
        needed = {"gsq-model": {"iq_prefill", "iq_unpack_v2", "quality", "ll_parity", "rollback"},
                  "q5-model": {"golden"}, "q4-model": {"fp4_pf_slab", "golden"}}[label]
        if set(sections) & needed and not Path(p).is_file():
            raise FileNotFoundError(f"Model missing for --{label}: {p}")
    if ({"golden", "rollback"} & set(sections)) and not Path(args.drafter).is_file():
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
            "fp4_pf_slab": lambda: run_fp4_pf_slab_section(args, log_dir),
            "iq_prefill": lambda: run_iq_prefill_section(args, log_dir),
            "iq_unpack_v2": lambda: run_iq_unpack_v2_section(args, log_dir),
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
    print(f"WAVE_2AU_ABBA_PASS={int(receipt['pass'])} receipt={log_dir / 'receipt.json'}")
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
    orig_idle_outer = bms.check_idle
    orig_health_outer = bms.check_health
    orig_decode_outer = bms.decode_tokens

    def _no_journal(*a: Any, **kw: Any) -> str:
        raise AssertionError("journal access forbidden during --self-test")

    bms.journal = _no_journal  # type: ignore[assignment]
    bms.journal_cursor = _no_journal  # type: ignore[assignment]

    def _make_row(jobs: dict[str, dict[str, Any]], **over: Any) -> dict[str, Any]:
        n = len(jobs)
        base: dict[str, Any] = {
            "rc": 0, "new_faults": 0, "journal_faults": 0, "stderr_faults": 0,
            "vram_gib": 12.29, "oom": False, "timed_out": False, "forced_termination": False,
            "error": None, "close_error": None, "close_poll_error": None,
            "banner_iq": dict(BANNER_CHAIN_1), "iq_strip_dispatches": (10 if n else None),
            "iq_strip_dispatches_all": ([10] * n),
            "q8p_narrow_dispatches": (0 if n else None), "q8p_narrow_dispatches_all": [0] * n,
            "banner_iq_m16": {"iq_m16_fast": 1}, "banner_gemm_v2": {"gemm_v2": 1},
            "iq_m16_dispatches": (0 if n else None), "iq_m16_dispatches_all": [0] * n,
            "banner_fp4_pf_slab": {"fp4_pf_slab": 1},
            "fp4_pf_slab_dispatches": (0 if n else None), "fp4_pf_slab_dispatches_all": [0] * n,
            "banner_unpack_v2": {"unpack_v2": 0}, "fp4_global_fmt": "off",
            "banner_narrow": narrow_banner(13, 0, 0), "banner_q4k": q4k_banner(0, "off"),
            "banner_gumbel": None, "banner_gumbel_env": None, "ready_spec": "none",
            "jobs": jobs, "gate_ok": True, "gate_errors": [],
        }
        base.update(over)
        return base

    try:
        # ------------------------------------------------------------------
        # 1. Constants, parser defaults, ALL_SECTIONS vs optional iq_unpack_v2, strict CLI
        # ------------------------------------------------------------------
        ck(ALL_SECTIONS == ("fp4_pf_slab", "iq_prefill", "quality", "ll_parity", "golden", "rollback"),
           "ALL_SECTIONS Wave-2AU default order (no iq_m16_decode / no iq_unpack_v2)")
        ck(OPTIONAL_SECTIONS == ("iq_unpack_v2",) and KNOWN_SECTIONS == ALL_SECTIONS + OPTIONAL_SECTIONS,
           "OPTIONAL_SECTIONS = iq_unpack_v2 appended to KNOWN_SECTIONS")
        ck(DEFAULT_SECTIONS == "all", "DEFAULT_SECTIONS exact string 'all'")
        ck(WAVE2AT_BASELINE_TOK_S == 2019.47, "Wave-2AT prefill baseline 2019.47 tok/s exact")
        ck(FP4_PF_SLAB_CTX == 65536 and FP4_PF_SLAB_PROMPT_TOKENS == 32768 and FP4_PF_SLAB_GEN == 16,
           "fp4_pf_slab P32768 / ctx 65536 / gen 16 constants")
        ck(VRAM_LOG_RESOLUTION_GIB == 0.01, "VRAM log resolution constant 0.01 GiB")
        ck(FP4_GLOBAL_KV_ENV == {
            "B70_MUSE_GLOBAL_KV_FP4": "1", "B70_MUSE_GLOBAL_KV_FP4_FMT": "f16",
            "B70_MUSE_HYBRID_KV": "1", "B70_MUSE_HOST_EMBED": "1",
        }, "Exact Wave-2AO FP4-G32-F16 global KV env flags")
        ck(EXPECTED_GOLDEN["UD-Q5_K_XL"] == {
            "code": "dfddca5525e4", "math": "6b8fa94bc693", "prose": "2876ef1b54c0",
            "P2048_prose": "72bbf20b2ce6", "P4096_prose": "e3e04cea2f5e", "df2_ll_math_g128": "41873888adcf",
        }, "Q5 golden SHAs exact")
        ck(EXPECTED_GOLDEN["UD-Q4_K_XL"] == {
            "code": "6c48b26035f1", "math": "99a6573e921d", "prose": "8696824e2324",
            "P2048_prose": "0f095ae84a0d", "P4096_prose": "e3e04cea2f5e", "df2_ll_math_g128": "580691e9c241",
        }, "Q4 golden SHAs exact")
        ck(GOLDEN_EARLY_EOS_JOBS == frozenset({"P4096_prose"}), "golden early EOS set is exactly P4096_prose")

        ns_def = build_parser().parse_args([])
        ck(ns_def.binary == DEFAULT_BINARY and str(ns_def.binary).endswith("arcane/build/b70_engine"),
           "CLI default --binary is arcane/build/b70_engine")
        ck(ns_def.out_dir == Path("/tmp/muse_2au/abba_2au"), "CLI default --out-dir is /tmp/muse_2au/abba_2au")
        ck(ns_def.sections == DEFAULT_SECTIONS and ns_def.ctx == 8192, "CLI default --sections all and --ctx 8192")
        ck(math.isclose(ns_def.timeout, 180.0) and ns_def.self_test is False, "CLI default --timeout 180")
        ck("GSQ-RCO-IQ3_XXS.gguf" in str(ns_def.gsq_model) and "UD-Q5_K_XL.gguf" in str(ns_def.q5_model)
           and "UD-Q4_K_XL.gguf" in str(ns_def.q4_model) and "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" in str(ns_def.drafter),
           "CLI default model and drafter paths")

        def _cli_exit(argv: list[str]) -> int:
            try:
                with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                    return int(main(argv))
            except SystemExit as exc:
                return int(exc.code) if exc.code is not None else 0

        for bad_cli in (["--timeout", "0"], ["--timeout", "-1"], ["--timeout", "inf"], ["--timeout", "nan"],
                        ["--sections", ""], ["--sections", "golden,"], ["--sections", "iq_m16_decode"],
                        ["--sections", "iq_m16_decode,golden"], ["--sections", "fp4_pf_slab,"],
                        ["--ctx", "1024"], ["--narrow-wk-cand", "13"]):
            ck(_cli_exit(bad_cli) == 2, f"CLI rejects {bad_cli} with exit 2 before any GPU/journal access")

        ck(parse_sections_arg("all") == list(ALL_SECTIONS) and "iq_unpack_v2" not in parse_sections_arg("all"),
           "parse_sections_arg('all') excludes optional iq_unpack_v2")
        ck(parse_sections_arg("quality, fp4_pf_slab,quality") == ["quality", "fp4_pf_slab"], "sections trim + dedup")
        ck(parse_sections_arg("iq_unpack_v2") == ["iq_unpack_v2"]
           and parse_sections_arg("fp4_pf_slab,iq_unpack_v2") == ["fp4_pf_slab", "iq_unpack_v2"],
           "iq_unpack_v2 accepted when explicitly requested")
        for bad_s in ("", "  ", ",", ",golden", "golden,", "golden,,rollback", "all,golden", "iq_m16_decode"):
            try:
                parse_sections_arg(bad_s)
                ck(False, f"bad sections {bad_s!r} must raise")
            except ValueError:
                ck(True, f"bad sections {bad_s!r} raises ValueError")

        # ------------------------------------------------------------------
        # 2. Exact Track B / optional A2 regexes, banners, stats, log details, arm gate
        # ------------------------------------------------------------------
        ck(RE_FP4_PF_SLAB_BANNER.pattern == r"\[Muse\] FP4 prefill slab: fp4_pf_slab=(\d+)"
           and RE_FP4_PF_SLAB_STATS.pattern == r"\[Muse\] fp4_pf_slab_stats:[^\n]*?\bdispatches=(\d+)"
           and RE_UNPACK_V2_BANNER.pattern == r"\[Muse\] IQ strip unpack: unpack_v2=(\d+)",
           "exact Track B FP4 prefill slab and optional A2 unpack_v2 regex patterns")
        slab_b_txt = ("[Muse] FP4 prefill slab: fp4_pf_slab=1 (M>=512, FP4 global KV only)\n"
                      "[Muse] IQ strip unpack: unpack_v2=0\n")
        ck(parse_fp4_pf_slab_banner_text(slab_b_txt) == {"fp4_pf_slab": 1}
           and parse_fp4_pf_slab_banner_text(slab_b_txt + "[Muse] FP4 prefill slab: fp4_pf_slab=0\n") == {"fp4_pf_slab": 0}
           and parse_fp4_pf_slab_banner_text("missing") is None
           and parse_fp4_pf_slab_banner_text("[Muse] IQ strip: fp4_pf_slab=1\n") is None,
           "parse_fp4_pf_slab_banner_text last-wins and fails closed on missing/decoy")
        ck(parse_unpack_v2_banner_text(slab_b_txt) == {"unpack_v2": 0}
           and parse_unpack_v2_banner_text(slab_b_txt + "[Muse] IQ strip unpack: unpack_v2=1\n") == {"unpack_v2": 1}
           and parse_unpack_v2_banner_text("[Muse] IQ strip: unpack_v2=1\n") is None,
           "parse_unpack_v2_banner_text last-wins and fails closed on missing/decoy")
        ck(parse_fp4_pf_slab_dispatches(
            "[Muse] fp4_pf_slab_stats: dispatches=512\n[Muse] fp4_pf_slab_stats: k=1 dispatches=0\n") == [512, 0],
           "parse_fp4_pf_slab_dispatches extracts list")

        with tempfile.TemporaryDirectory(prefix="muse_2au_st_log_") as td:
            lp = Path(td) / "arm.log"
            lp.write_text(
                "[Muse] fp4_global_fmt=f16 (B70_MUSE_GLOBAL_KV_FP4=1)\n"
                "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=1, q2k=1, min_m=256, active=1)\n"
                "[Muse] IQ strip unpack: unpack_v2=1\n"
                "[Muse] FP4 prefill slab: fp4_pf_slab=1\n"
                "[Muse] fp4_pf_slab_stats: dispatches=120\n[Muse] fp4_pf_slab_stats: dispatches=118\n"
                "VRAM = 14.20 GiB\nVRAM = 14.21 GiB\n", encoding="utf-8")
            det = parse_log_details(lp)
            ck(det["vram_gib"] == 14.21 and det["banner_fp4_pf_slab"] == {"fp4_pf_slab": 1}
               and det["fp4_pf_slab_dispatches"] == 118 and det["fp4_pf_slab_dispatches_all"] == [120, 118]
               and det["banner_unpack_v2"] == {"unpack_v2": 1} and det["fp4_global_fmt"] == "f16"
               and det["stderr_faults"] == 0 and not det["oom"],
               "parse_log_details extracts FP4 slab banner/stats, unpack_v2 banner, fp4_global_fmt and VRAM")

        g1 = _synthetic_job([11, 12, 13, 14], 4)
        g2 = _synthetic_job([21, 22, 23, 24], 4)
        row2 = _make_row({"j0": dict(g1), "j1": dict(g2)})
        row2["banner_fp4_pf_slab"] = {"fp4_pf_slab": 1}
        row2["fp4_pf_slab_dispatches"] = 60
        row2["fp4_pf_slab_dispatches_all"] = [50, 60]
        ck(evaluate_arm_gate(row2, expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="positive",
                             expected_dispatch_records=2)[0]
           and not evaluate_arm_gate(row2, expected_fp4_pf_slab=0)[0]
           and not evaluate_arm_gate({**row2, "banner_fp4_pf_slab": None}, expected_fp4_pf_slab=1)[0]
           and not evaluate_arm_gate({**row2, "fp4_pf_slab_dispatches_all": [50, 0]},
                                     expected_fp4_pf_slab_dispatches="positive", expected_dispatch_records=2)[0],
           "arm gate fp4_pf_slab banner + per-job positive dispatch checks")
        ck(not evaluate_arm_gate({**row2, "fp4_pf_slab_dispatches_all": [50]},
                                 expected_fp4_pf_slab_dispatches="positive", expected_dispatch_records=2)[0]
           and not evaluate_arm_gate({**row2, "fp4_pf_slab_dispatches_all": [50, 60, 60]},
                                     expected_fp4_pf_slab_dispatches="positive", expected_dispatch_records=2)[0]
           and not evaluate_arm_gate({**row2, "fp4_pf_slab_dispatches_all": [50, True]},
                                     expected_fp4_pf_slab_dispatches="positive", expected_dispatch_records=2)[0],
           "expected_dispatch_records enforces len==len(jobs) and int values on fp4_pf_slab_dispatches_all")
        nw1 = _make_row({"m": dict(g1)}, q8p_narrow_dispatches=0, q8p_narrow_dispatches_all=[0])
        ck(evaluate_arm_gate(nw1, expected_narrow_dispatches="zero", expected_dispatch_records=1)[0]
           and not evaluate_arm_gate({**nw1, "q8p_narrow_dispatches_all": [0, 0]},
                                     expected_narrow_dispatches="zero", expected_dispatch_records=1)[0]
           and not evaluate_arm_gate({**nw1, "q8p_narrow_dispatches_all": []},
                                     expected_narrow_dispatches="zero", expected_dispatch_records=1)[0],
           "nw0 per-job narrow counter rejects [0,0] and [] for 1 job, accepts [0]")

        u_row = _make_row({"u": dict(g1)}, banner_unpack_v2={"unpack_v2": 1}, fp4_global_fmt="f16")
        ck(evaluate_arm_gate(u_row, expected_unpack_v2=1, expected_fp4_global_fmt="f16")[0]
           and not evaluate_arm_gate(u_row, expected_unpack_v2=0)[0]
           and not evaluate_arm_gate({**u_row, "banner_unpack_v2": None}, expected_unpack_v2=1)[0]
           and not evaluate_arm_gate(u_row, expected_fp4_global_fmt="e8m0")[0],
           "arm gate expected_unpack_v2 and expected_fp4_global_fmt fail closed")

        # ------------------------------------------------------------------
        # 3. ABBA, VRAM delta, repeatability, quality/NIAH pure helpers
        # ------------------------------------------------------------------
        s = abba_summary([675.0, 720.0, 730.0, 680.0])
        ck(s["mean_a"] == 677.5 and s["mean_b"] == 725.0 and s["ratio"] == round(725.0 / 677.5, 6),
           "abba_summary A0,B0,B1,A1 pairing math exact")
        for bad_v in ([1.0, 2.0], [0.0, 1.0, 1.0, 1.0], [float("nan"), 1.0, 1.0, 1.0]):
            try:
                abba_summary(bad_v)
                ck(False, f"bad ABBA {bad_v} must raise")
            except ValueError:
                ck(True, f"bad ABBA {bad_v} raises ValueError")
        vd0 = vram_delta(12.29, 12.29)
        ck(vd0["ok"] and vd0["delta_gib"] == 0.0 and vd0["vram_resolution_gib"] == 0.01
           and not vram_delta(12.29, 12.30)["ok"] and not vram_delta(12.29, None)["ok"],
           "vram_delta exact 0.0 GiB at 0.01 resolution and rejects +0.01/None")
        ja = {"P32768": _synthetic_job([5, 6, 7, 8], 4)}
        ck(check_token_parity(ja, {"P32768": _synthetic_job([5, 6, 7, 8], 4)})[0]
           and not check_token_parity(ja, {"P32768": _synthetic_job([5, 6, 7, 99], 4)})[0]
           and check_rb_equal(ja, {"P32768": _synthetic_job([5, 6, 7, 8], 4)}, ("P32768",))[0],
           "token parity and rb_equal checks")

        good_ids = [100 + (i * 37) % 211 for i in range(64)]
        good_txt = ("We sort the intervals by start time and merge overlapping ranges in linear time, "
                    "returning validated bounds with clear units.")
        ck(check_output_quality(good_ids, good_txt, gen_limit=64)["ok"]
           and not check_output_quality([777] * 64, "loop " * 64)["ok"]
           and not check_output_quality(good_ids, "\ufffd" * 8)["ok"],
           "check_output_quality accepts coherent and rejects degenerate outputs")
        cmp_div = compare_quality_outputs(_synthetic_job(good_ids, 64), good_txt,
                                          _synthetic_job([t + 3 for t in good_ids], 64), good_txt[::-1])
        ck(cmp_div["pass"] and cmp_div["diverged"] and cmp_div["warning"] is not None,
           "benign cross-arm divergence warns without failing quality gate")
        ntxt = build_niah_prompt_text(NIAH_NEEDLE, depth=0.4, n_blocks=20)
        ck(ntxt.count(NIAH_NEEDLE) == 1 and niah_exact_match(f"Passcode: {NIAH_NEEDLE}.", NIAH_NEEDLE)
           and not niah_exact_match("ARCANE-KEY-7391-DELTA-X", NIAH_NEEDLE)
           and evaluate_niah_output(f"Passcode: {NIAH_NEEDLE}\n")["niah_pass"],
           "NIAH prompt single needle and exact-match boundary verdicts")
        niah_think_only = evaluate_niah_output(f"<think>{NIAH_NEEDLE}</think>wrong")
        niah_think_unclosed = evaluate_niah_output(f"wrong answer\n<think>let me recall {NIAH_NEEDLE}")
        niah_think_ok = evaluate_niah_output(f"<think>{NIAH_NEEDLE} maybe</think>\nPasscode: {NIAH_NEEDLE}\n")
        ck(not niah_think_only["niah_pass"] and NIAH_NEEDLE not in niah_think_only["visible_text"]
           and niah_think_only["text"] == f"<think>{NIAH_NEEDLE}</think>wrong"
           and not niah_think_unclosed["niah_pass"]
           and niah_think_ok["niah_pass"] and NIAH_NEEDLE in niah_think_ok["visible_text"],
           "NIAH strips closed and unclosed <think> reasoning blocks before matching while preserving raw text")
        # P1-1: large NIAH prompts tokenize only small constant pieces and assemble IDs in Python.
        orig_probe_tok = probe.tokenize
        tok_piece_calls: list[tuple[int, int]] = []

        def _mock_piece_tokenize(engine: str, model: str, txt: str, env: dict[str, str],
                                 effort: str | None = None) -> list[int]:
            n_b = len(txt.encode("utf-8"))
            tok_piece_calls.append((n_b, len(txt)))
            assert effort == "low"
            if NIAH_NEEDLE in txt:
                return [900001, 900002, 900003, 900004]
            if "Log entry 0001" in txt:
                return [1000 + (i % 61) for i in range(64)]
            return [700001 + i for i in range(24)]

        try:
            probe.tokenize = _mock_piece_tokenize  # type: ignore[assignment]
            ids_32k_a = niah_prompt_ids(Path("/bin/true"), Path("/tmp/m.gguf"), min_tokens=32768)
            ids_32k_b = niah_prompt_ids(Path("/bin/true"), Path("/tmp/m.gguf"), min_tokens=32768)
        finally:
            probe.tokenize = orig_probe_tok  # type: ignore[assignment]
        needle_seq = [900001, 900002, 900003, 900004]
        needle_pos = next((i for i in range(len(ids_32k_a) - 3)
                           if ids_32k_a[i:i + 4] == needle_seq), -1)
        needle_hits = sum(1 for i in range(len(ids_32k_a) - 3) if ids_32k_a[i:i + 4] == needle_seq)
        ck(len(tok_piece_calls) == 6 and all(0 < nb < 10_000 and nb < 100_000 for nb, _ in tok_piece_calls)
           and len(ids_32k_a) >= 32768 and ids_32k_a == ids_32k_b
           and needle_pos > 0 and needle_hits == 1
           and 0.35 <= (needle_pos / len(ids_32k_a)) <= 0.45
           and NIAH_NEEDLE not in NIAH_QUESTION,
           "niah_prompt_ids(32768) uses only small (<100KB, <10KB) constant tokenize pieces with needle near depth 0.4")

        # P1-2: private to=self reasoning containing needle must not pass NIAH; public user reply must pass.
        raw_self_only = f"to=self<|message|>recall passcode {NIAH_NEEDLE}<|eom|>"
        raw_self_then_user = (
            f"to=self<|message|>private {NIAH_NEEDLE}<|eom|>"
            f"<|start|>assistant<|channel|>to=user<|message|>The passcode is {NIAH_NEEDLE}.<|eom|>"
        )
        ev_self = evaluate_niah_output(raw_self_only)
        ev_pub = evaluate_niah_output(raw_self_then_user)
        orig_extract_ur = bms.extract_user_reply
        try:
            bms.extract_user_reply = lambda _t: None  # type: ignore[assignment]
            ev_none_reply = evaluate_niah_output(raw_self_then_user)
        finally:
            bms.extract_user_reply = orig_extract_ur  # type: ignore[assignment]
        ck(not ev_self["niah_pass"] and ev_self["text"] == raw_self_only
           and NIAH_NEEDLE not in ev_self["visible_text"]
           and ev_pub["niah_pass"] and ev_pub["text"] == raw_self_then_user
           and not ev_none_reply["niah_pass"] and ev_none_reply["text"] == raw_self_then_user,
           "NIAH grades only user reply after think stripping (to=self-only and empty/None reply miss; raw text kept)")

        # evaluate_arm_gate must fail closed standalone on unreaped_pid.
        g_base_jobs = {"P": _synthetic_job([10, 11, 12, 13], 4)}
        g_clean_row = _make_row(g_base_jobs, fp4_global_fmt="off")
        g_unreap_row = {**g_clean_row, "unreaped_pid": 1122}
        g_ok_u, g_errs_u = evaluate_arm_gate(g_unreap_row, expected_fp4_global_fmt="off")
        ck(not g_ok_u and any("unreaped_pid=1122" in e for e in g_errs_u)
           and evaluate_arm_gate(g_clean_row, expected_fp4_global_fmt="off")[0]
           and not evaluate_arm_gate({**g_clean_row, "fp4_global_fmt": "f16"},
                                     expected_fp4_global_fmt="off")[0],
           "evaluate_arm_gate fails standalone on unreaped_pid=1122 and enforces expected_fp4_global_fmt='off'")

        # ------------------------------------------------------------------
        # 4. Golden early-EOS + all four per-job dispatch record lists
        # ------------------------------------------------------------------
        exp_q5 = EXPECTED_GOLDEN["UD-Q5_K_XL"]
        golden_jobs = {}
        for k in GOLDEN_KEYS:
            lim = 256 if k in ("code", "math", "prose") else 4
            n_keep = (2 if k == "P4096_prose" else lim)
            golden_jobs[k] = _synthetic_job([(ord(k[0]) * 1000) + i for i in range(n_keep)], lim,
                                           eos=(k == "P4096_prose"), sha12_override=exp_q5[k], prefill_tok_s=1200.0)
        g_row = _make_row(golden_jobs, vram=20.81,
                          banner_iq={"active": 0, "v2": 1, "chain_all": 1, "min_m": 256},
                          iq_strip_dispatches=0, iq_strip_dispatches_all=[0] * 5)
        ck(evaluate_arm_gate(g_row, expected_banner={"active": 0, "v2": 1, "chain_all": 1, "min_m": 256},
                             expected_dispatches="zero", allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS))[0]
           and compare_golden_shas(golden_jobs, exp_q5, GOLDEN_KEYS)[0],
           "golden gate accepts P4096_prose early EOS and expected SHAs")

        q3_jobs = {k: _synthetic_job([10, 11, 12, 13], 4) for k in QUALITY_PROMPT_KEYS}
        all4_base = _make_row(
            q3_jobs, iq_strip_dispatches=30, iq_strip_dispatches_all=[10, 20, 30],
            iq_m16_dispatches=0, iq_m16_dispatches_all=[0, 0, 0],
            q8p_narrow_dispatches=40, q8p_narrow_dispatches_all=[40, 40, 40],
            fp4_pf_slab_dispatches=0, fp4_pf_slab_dispatches_all=[0, 0, 0])
        all4_kw = dict(expected_dispatches="positive", expected_iq_m16_dispatches="zero",
                       expected_narrow_dispatches="positive", expected_fp4_pf_slab_dispatches="zero",
                       expected_dispatch_records=3)
        ck(evaluate_arm_gate(all4_base, **all4_kw)[0]
           and not evaluate_arm_gate({**all4_base, "iq_strip_dispatches_all": [10, 20]}, **all4_kw)[0]
           and not evaluate_arm_gate({**all4_base, "iq_m16_dispatches_all": [0, 0]}, **all4_kw)[0]
           and not evaluate_arm_gate({**all4_base, "q8p_narrow_dispatches_all": [40, 40]}, **all4_kw)[0]
           and not evaluate_arm_gate({**all4_base, "fp4_pf_slab_dispatches_all": [0]}, **all4_kw)[0]
           and not evaluate_arm_gate({**all4_base, "iq_strip_dispatches_all": [10, True, 30]}, **all4_kw)[0],
           "expected_dispatch_records validates length & values of every requested counter list")

        # ------------------------------------------------------------------
        # 5. GPU fault delta regex incl DEVICE_LOST & fault totals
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
           "GPU fault regex matches 10 fault lines incl DEVICE_LOST variants, ignores benign text")
        ck(combine_fault_totals(0, 0, True) == (0, True) and combine_fault_totals(0, 1, True) == (1, False)
           and combine_fault_totals(0, 0, False)[1] is False,
           "combine_fault_totals clean/stderr-fault/journal-error behavior")

        # ------------------------------------------------------------------
        # 6. B70_PROF attention bucket & PREFILL/DECODE/TOKENS parsing
        # ------------------------------------------------------------------
        prof_fixture = (
            "\n[B70_PROF:muse_prefill] steps=8 tokens=2461 (307.62 tok/step) | wall=180.000 ms/step (0.073 ms/tok) | "
            "gpu_span=175.000 ms/step | gpu_busy=170.000 ms/step (97.1% of span) | span-busy=5.000 ms/step | launches=1234.0/step\n"
            "[B70_PROF:muse_prefill] bucket                    ms/step   ms/tok   %wall  lnch/stp    us/lnch      GB/s\n"
            "[B70_PROF:muse_prefill] attention                  95.500   0.039   53.06%    104.0      0.92     600.0\n"
            "[B70_PROF:muse_prefill] gate_up                    40.500   0.016   22.50%    104.0      0.39     900.5\n"
            "[B70_PROF:muse_prefill] down                       30.250   0.012   16.81%     52.0      0.58     800.1\n"
            "[B70_PROF:muse_prefill] qkv_gate                   22.125   0.009   12.29%    104.0      0.21     750.0\n"
            "[B70_PROF:muse_prefill] wo                         10.000   0.004    5.56%     52.0      0.19     700.0\n"
        )
        prof = parse_prof_report(prof_fixture, "muse_prefill")
        psum_attn = summarize_prof_buckets(prof, PROF_ATTN_BUCKETS)
        ck(prof["found"] and psum_attn["attention"]["ms_per_step"] == 95.5 and psum_attn["attention"]["launches"] == 832
           and _prof_bucket_ms_delta({"attention": {"ms_per_step": 100.0}}, {"attention": {"ms_per_step": 80.0}})["delta_ms"] == -20.0,
           "B70_PROF attention bucket parsed and attention ms/step delta computed")
        ck(parse_prefill_line("PREFILL 2461 tok in 2000.00 ms (1230.5 tok/s)\n")["tok_s"] == 1230.5
           and parse_decode_line("DECODE  16 tok in 200.00 ms (80.0 tok/s)\n")["tok_s"] == 80.0
           and parse_tokens_line("TOKENS 424242\n") == [424242] and parse_tokens_line("TOKENS \n") is None,
           "PREFILL/DECODE/TOKENS line parsers")

        # ------------------------------------------------------------------
        # 7. Wave-2AU binary preflight markers (Track B required, A2 optional)
        # ------------------------------------------------------------------
        full_blob = b" ".join(WAVE2AU_BINARY_MARKERS)
        a2_blob = full_blob + b" " + b" ".join(WAVE2AU_A2_BINARY_MARKERS)
        pre_2au_blob = b" ".join(m for m in WAVE2AU_BINARY_MARKERS if b"FP4_PF_SLAB" not in m and b"FP4 prefill" not in m and b"fp4_pf_slab" not in m)
        ck(binary_wave2au_marker_errors(full_blob) == []
           and binary_wave2au_marker_errors(pre_2au_blob) != []
           and binary_wave2au_marker_errors(full_blob, require_a2=True) != []
           and binary_wave2au_marker_errors(a2_blob, require_a2=True) == [],
           "binary_wave2au_marker_errors requires FP4 slab markers always and A2 markers only when require_a2=True")
        ck(compute_overall_pass({"golden": {"pass": True}}, ["golden"], 0, True, True, None)
           and not compute_overall_pass({"golden": {"pass": True}}, ["golden"], 1, False, True, None)
           and not compute_overall_pass({"golden": {"pass": True}}, ["golden"], 0, True, True, "abort"),
           "compute_overall_pass clean subset True, faults/abort False")

        # ------------------------------------------------------------------
        # 8. Environment sanitization of Wave-2AU knobs
        # ------------------------------------------------------------------
        try:
            for k in SANITIZED_ENV_KEYS:
                os.environ[k] = "7"
            os.environ["B70_MUSE_FP4_PF_SLAB"] = "0"
            os.environ["B70_MUSE_IQ_STRIP_UNPACK_V2"] = "1"
            os.environ["B70_MUSE_GLOBAL_KV_FP4_FMT"] = "e8m0"
            os.environ["B70_PREFILL_CHUNK"] = "128"
            env_none = make_clean_env()
            ck(all(k not in env_none for k in ("B70_MUSE_FP4_PF_SLAB", "B70_MUSE_FP4_PF_SLAB_STATS",
                                              "B70_MUSE_IQ_STRIP_UNPACK_V2", "B70_MUSE_GLOBAL_KV_FP4_FMT",
                                              "B70_MUSE_HOST_EMBED", "B70_PREFILL_CHUNK"))
               and env_none["B70_MUSE_GLOBAL_KV_FP4"] == "0" and env_none["B70_MUSE_HYBRID_KV"] == "0",
               "make_clean_env strips Wave-2AU and FP4 KV knobs from inherited env")
            env_ov = make_clean_env({"B70_MUSE_FP4_PF_SLAB": "0", "B70_MUSE_FP4_PF_SLAB_STATS": "1"})
            ck(env_ov["B70_MUSE_FP4_PF_SLAB"] == "0" and env_ov["B70_MUSE_FP4_PF_SLAB_STATS"] == "1"
               and env_ov["ZE_AFFINITY_MASK"] == "0" and env_ov["B70_PROF"] == "0",
               "make_clean_env applies explicit FP4 slab rollback + stats overrides")
        finally:
            os.environ.clear()
            os.environ.update(saved_env)

        # ------------------------------------------------------------------
        # 9. main() exit codes, A2 preflight gating, dedicated out-dirs, unreaped_pid receipts
        # ------------------------------------------------------------------
        orig_idle_m = bms.check_idle
        orig_health_m = bms.check_health
        try:
            bms.journal_cursor = lambda: "fake-cursor"  # type: ignore[assignment]
            bms.check_idle = lambda: None  # type: ignore[assignment]
            bms.check_health = lambda cur: None  # type: ignore[assignment]
            g_ns["journal_faults_since_or_raise"] = lambda cur: []

            with tempfile.TemporaryDirectory(prefix="muse_2au_main_st_") as td:
                fake_bin = Path(td) / "b70_engine_2au"
                fake_bin.write_bytes(b"fake " + full_blob)
                a2_bin = Path(td) / "b70_engine_2au_a2"
                a2_bin.write_bytes(b"fake " + a2_blob)
                old_bin = Path(td) / "b70_engine_2at_only"
                old_bin.write_bytes(pre_2au_blob)
                fake_gguf = Path(td) / "model.gguf"
                fake_gguf.write_bytes(b"fake-gguf")

                out_pre = Path(td) / "preflight_should_not_exist"
                try:
                    main(["--binary", str(old_bin), "--out-dir", str(out_pre)])
                    ck(False, "live main() must reject pre-2AU binary lacking FP4 slab markers")
                except RuntimeError as exc:
                    ck("Wave-2AU" in str(exc) and not out_pre.exists(),
                       "main() rejects pre-2AU binary before journal/GPU/out-dir creation")
                out_a2_pre = Path(td) / "preflight_a2_should_not_exist"
                try:
                    main(["--binary", str(fake_bin), "--sections", "iq_unpack_v2", "--out-dir", str(out_a2_pre)])
                    ck(False, "live main() must reject binary missing A2 strings when iq_unpack_v2 requested")
                except RuntimeError as exc:
                    ck("UNPACK_V2" in str(exc) and not out_a2_pre.exists(),
                       "main() rejects missing A2 markers only when iq_unpack_v2 explicitly requested")

                orig_runners = {name: g_ns[f"run_{name}_section"] for name in KNOWN_SECTIONS}
                orig_jf_main = g_ns["journal_faults_since_or_raise"]
                orig_dl_cls = g_ns["DeadlineBenchServe"]
                orig_popen_m = subprocess.Popen
                case_idx = 0

                def _dedicated_out(tag: str) -> Path:
                    nonlocal case_idx
                    case_idx += 1
                    return Path(td) / f"{tag}_{case_idx:03d}"

                def _one_receipt(out_d: Path) -> dict[str, Any]:
                    recs = list(out_d.glob("run_*/receipt.json")) if out_d.exists() else []
                    return json.loads(recs[0].read_text()) if len(recs) == 1 else {}

                try:
                    called: list[str] = []
                    for name in KNOWN_SECTIONS:
                        def _mk(nm: str):
                            def _fn(a: Any, ld: Any) -> dict[str, Any]:
                                called.append(nm)
                                return {"pass": True, "tag": nm}
                            return _fn
                        g_ns[f"run_{name}_section"] = _mk(name)

                    common_args = ["--timeout", "5", "--gsq-model", str(fake_gguf), "--q5-model", str(fake_gguf),
                                   "--q4-model", str(fake_gguf), "--drafter", str(fake_gguf)]

                    called.clear()
                    od = _dedicated_out("main_all")
                    buf_all = io.StringIO()
                    with contextlib.redirect_stdout(buf_all):
                        rc_all = main(["--binary", str(fake_bin), "--out-dir", str(od), "--sections", "all", *common_args])
                    rec_all = _one_receipt(od)
                    ck(rc_all == 0 and rec_all.get("pass") is True and rec_all.get("overall_ok") is True
                       and rec_all.get("sections_requested") == list(ALL_SECTIONS)
                       and list(rec_all.get("sections", {})) == list(ALL_SECTIONS)
                       and called == list(ALL_SECTIONS) and "WAVE_2AU_ABBA_PASS=1" in buf_all.getvalue()
                       and "TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)" in buf_all.getvalue(),
                       "main() --sections all runs the 6 ALL_SECTIONS (skipping iq_unpack_v2), exit 0, 0 faults")

                    # Two back-to-back calls in the same 1s window each get a dedicated out-dir with unambiguous receipts.
                    od1 = _dedicated_out("main_t1")
                    od2 = _dedicated_out("main_t2")
                    with contextlib.redirect_stdout(io.StringIO()):
                        r_a = main(["--binary", str(fake_bin), "--out-dir", str(od1),
                                    "--sections", "fp4_pf_slab,ll_parity", *common_args])
                        r_b = main(["--binary", str(a2_bin), "--out-dir", str(od2),
                                    "--sections", "fp4_pf_slab,iq_unpack_v2", *common_args])
                    rec1, rec2 = _one_receipt(od1), _one_receipt(od2)
                    ck(r_a == 0 and r_b == 0 and od1 != od2
                       and rec1.get("sections_requested") == ["fp4_pf_slab", "ll_parity"]
                       and rec2.get("sections_requested") == ["fp4_pf_slab", "iq_unpack_v2"]
                       and rec1.get("binary_sha256") != rec2.get("binary_sha256"),
                       "dedicated out-dirs avoid 1s timestamp receipt races across sequential main() runs")

                    g_ns["run_golden_section"] = lambda a, ld: {"pass": False}
                    od_fail = _dedicated_out("main_fail")
                    with contextlib.redirect_stdout(io.StringIO()):
                        rc_f = main(["--binary", str(fake_bin), "--out-dir", str(od_fail),
                                     "--sections", "iq_prefill,golden", *common_args])
                    ck(rc_f == 1 and _one_receipt(od_fail).get("pass") is False,
                       "main() returns 1 and exit gate fails when a requested section fails")
                    g_ns["run_golden_section"] = lambda a, ld: {"pass": True}

                    g_ns["journal_faults_since_or_raise"] = lambda cur: ["xe: Fault response: -EFAULT"]
                    od_jf = _dedicated_out("main_journal_fault")
                    with contextlib.redirect_stdout(io.StringIO()):
                        rc_jf = main(["--binary", str(fake_bin), "--out-dir", str(od_jf),
                                      "--sections", "iq_prefill", *common_args])
                    rec_jf = _one_receipt(od_jf)
                    ck(rc_jf == 1 and rec_jf.get("total_new_gpu_faults") == 1 and rec_jf.get("pass") is False,
                       "main() returns 1 when post-campaign journal delta reports a fault")
                    g_ns["journal_faults_since_or_raise"] = lambda cur: []

                    def _gpu_fault_runner(a: Any, ld: Any) -> dict[str, Any]:
                        _FAULT_STATS["stderr_faults"] += 3
                        raise GpuFaultError("simulated live stderr DEVICE_LOST", journal_faults=4, stderr_faults=3)
                    g_ns["run_iq_prefill_section"] = _gpu_fault_runner
                    od_gf = _dedicated_out("main_gpu_fault")
                    buf_gf = io.StringIO()
                    with contextlib.redirect_stdout(buf_gf):
                        rc_gf = main(["--binary", str(fake_bin), "--out-dir", str(od_gf),
                                      "--sections", "iq_prefill,golden", *common_args])
                    rec_gf = _one_receipt(od_gf)
                    ck(rc_gf == 1 and "TOTAL_NEW_GPU_FAULTS=0\n" not in buf_gf.getvalue()
                       and rec_gf.get("total_new_gpu_faults") == 7 and rec_gf.get("journal_faults") == 4
                       and rec_gf.get("stderr_faults") == 3 and rec_gf.get("pass") is False,
                       "GPU-fault abort receipt preserves latched faults (j=4, s=3, total=7, no double count)")
                    _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer

                    # Real run_serve_arm unreaped_pid preserved on both CampaignAbort and GpuFault re-raises -> main receipt.
                    real_serve_arm = g_ns["run_serve_arm"]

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
                            if type(self).fault_log:
                                with self.log_path.open("a", encoding="utf-8") as fh:
                                    fh.write("ze result ZE_RESULT_ERROR_DEVICE_LOST\nxe: Fault response: -EFAULT\n")
                            raise RuntimeError("simulated worker stall")

                        def close(self) -> int | None:
                            self.forced_termination = True
                            err_s = CampaignAbortError("Unreaped worker pid=424243 survived SIGKILL")
                            err_s.unreaped_pid = 424243  # type: ignore[attr-defined]
                            raise err_s

                    def _serve_unreap_section(a: Any, ld: Any) -> dict[str, Any]:
                        return real_serve_arm(
                            binary=Path(a.binary), model=Path(a.gsq_model), draft=None, ctx=2048,
                            kv="f16", mode="balanced", env_extra={}, extra_args=[],
                            jobs=[("P", [1, 2, 3], 4)], campaign_cursor=a.cursor,
                            log_path=Path(ld) / "unreap_serve.log", timeout_s=5.0)

                    orig_pf_runner_u = g_ns["run_iq_prefill_section"]
                    try:
                        g_ns["DeadlineBenchServe"] = _UnreapedServeW
                        g_ns["run_iq_prefill_section"] = _serve_unreap_section
                        _UnreapedServeW.fault_log = False
                        od_sa = _dedicated_out("serve_abort_unreap")
                        with contextlib.redirect_stdout(io.StringIO()):
                            rc_sa = main(["--binary", str(fake_bin), "--out-dir", str(od_sa),
                                          "--sections", "iq_prefill", *common_args])
                        rec_sa = _one_receipt(od_sa)
                        ck(rc_sa == 1 and rec_sa.get("unreaped_pid") == 424243
                           and rec_sa.get("campaign_abort") is not None and rec_sa.get("pass") is False,
                           "run_serve_arm campaign-abort re-raise preserves unreaped_pid=424243 in main receipt")

                        _UnreapedServeW.fault_log = True
                        od_sf = _dedicated_out("serve_fault_unreap")
                        with contextlib.redirect_stdout(io.StringIO()):
                            rc_sf = main(["--binary", str(fake_bin), "--out-dir", str(od_sf),
                                          "--sections", "iq_prefill", *common_args])
                        rec_sf = _one_receipt(od_sf)
                        ck(rc_sf == 1 and rec_sf.get("unreaped_pid") == 424243
                           and rec_sf.get("gpu_fault_abort") is not None and rec_sf.get("pass") is False,
                           "run_serve_arm fault re-raise preserves unreaped_pid=424243 in main receipt")
                    finally:
                        _UnreapedServeW.fault_log = False
                        _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer
                        g_ns["DeadlineBenchServe"] = orig_dl_cls
                        g_ns["run_iq_prefill_section"] = orig_pf_runner_u

                    # Real run_oneshot_prof_arm unreaped_pid preserved inside a section runner -> main receipt.
                    class _UnreapProc:
                        pid = 987654
                        returncode = None

                        def poll(self) -> int | None:
                            return None

                        def terminate(self) -> None:
                            pass

                        def kill(self) -> None:
                            pass

                        def wait(self, timeout: float | None = None) -> int:
                            raise subprocess.TimeoutExpired("b70_engine", timeout or 0)

                    orig_prof_u = g_ns["run_oneshot_prof_arm"]

                    def _prof_unreap_section(a: Any, ld: Any) -> dict[str, Any]:
                        def _pp(cmd: Any, **kw: Any) -> _UnreapProc:
                            kw["stderr"].write(b"xe: Fault response: -EFAULT\n")
                            kw["stderr"].flush()
                            return _UnreapProc()
                        old_p = subprocess.Popen
                        try:
                            subprocess.Popen = _pp  # type: ignore[assignment]
                            return orig_prof_u(
                                binary=Path(a.binary), model=Path(a.gsq_model), ctx=4096, env_extra={},
                                prompt_ids=[1, 2, 3, 4], gen_n=1, campaign_cursor=a.cursor,
                                stderr_path=Path(ld) / "prof_unreap.stderr.log", timeout_s=5.0)
                        finally:
                            subprocess.Popen = old_p  # type: ignore[assignment]

                    # Wire main's iq_prefill runner directly to a wrapper invoking our prof section body.
                    g_ns["run_iq_prefill_section"] = _prof_unreap_section
                    od_pu = _dedicated_out("prof_unreap_main")
                    with contextlib.redirect_stdout(io.StringIO()):
                        rc_pu = main(["--binary", str(fake_bin), "--out-dir", str(od_pu),
                                      "--sections", "iq_prefill", *common_args])
                    rec_pu = _one_receipt(od_pu)
                    ck(rc_pu == 1 and rec_pu.get("unreaped_pid") == 987654
                       and (rec_pu.get("gpu_fault_abort") is not None or rec_pu.get("campaign_abort") is not None)
                       and rec_pu.get("pass") is False,
                       "run_oneshot_prof_arm unreaped_pid=987654 propagates through section to main receipt")
                    _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer
                    g_ns["run_iq_prefill_section"] = orig_pf_runner_u
                    g_ns["run_oneshot_prof_arm"] = orig_prof_u
                    ck(subprocess.Popen is orig_popen_m, "subprocess.Popen restored after unreaped prof test")
                finally:
                    subprocess.Popen = orig_popen_m  # type: ignore[assignment]
                    _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer
                    for name, fn in orig_runners.items():
                        g_ns[f"run_{name}_section"] = fn
                    g_ns["journal_faults_since_or_raise"] = orig_jf_main
        finally:
            bms.journal_cursor = orig_jcur  # type: ignore[assignment]
            bms.check_idle = orig_idle_m  # type: ignore[assignment]
            bms.check_health = orig_health_m  # type: ignore[assignment]
            g_ns["journal_faults_since_or_raise"] = orig_jf_outer

        # ------------------------------------------------------------------
        # 10. Section orchestration with mocked runners & C++-fidelity stats gating
        # ------------------------------------------------------------------
        def _fake_banner_for_env(env_extra: dict[str, str], mode: str = "balanced") -> dict[str, Any]:
            q8p = int(env_extra.get("B70_MUSE_IQ_STRIP_Q8P", "1"))
            v2 = int(env_extra.get("B70_MUSE_IQ_STRIP_V2", "1"))
            chain_all = int(env_extra.get("B70_MUSE_IQ_STRIP_CHAIN_ALL", "1"))
            p256 = 1 if v2 == 1 else 0
            active = q8p if mode != "lossless" else 0
            return {"iq_strip_q8p": q8p, "v2": v2, "p256": p256, "chain_all": chain_all if v2 == 1 else 0,
                    "q2k": 1 if v2 == 1 else 0, "min_m": 256, "active": active}

        def _mock_fp4_fmt(ee: dict[str, str]) -> str:
            if ee.get("B70_MUSE_GLOBAL_KV_FP4") == "1":
                return ee.get("B70_MUSE_GLOBAL_KV_FP4_FMT", "f16")
            return "off"

        def _mock_slab_disp_one(ee: dict[str, str], mode: str, p_ids: Sequence[int]) -> int:
            slab_flag = int(ee.get("B70_MUSE_FP4_PF_SLAB", "1"))
            eligible = (slab_flag == 1 and mode != "lossless" and ee.get("B70_MUSE_GLOBAL_KV_FP4") == "1"
                        and len(p_ids) >= 512)
            return 40 if eligible else 0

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
                expected_fp4_pf_slab=kw.get("expected_fp4_pf_slab"),
                expected_fp4_pf_slab_dispatches=kw.get("expected_fp4_pf_slab_dispatches"),
                expected_unpack_v2=kw.get("expected_unpack_v2"),
                expected_fp4_global_fmt=kw.get("expected_fp4_global_fmt"),
            )
            g_kw.update(overrides)
            row["gate_ok"], row["gate_errors"] = evaluate_arm_gate(row, **g_kw)
            return row

        def _mock_stats_log_lines(ee: dict[str, str], iq_disp: int, narrow_disp: int,
                                  m16_disp: int = 0, slab_disp: int = 0) -> str:
            # Mirrors C++ report_iq_strip(): q8p_narrow_stats when IQ_STRIP_STATS || Q8P_NARROW_STATS;
            # iq_strip_stats when IQ_STRIP_STATS; iq_m16_stats when IQ_M16_STATS; fp4_pf_slab_stats when FP4_PF_SLAB_STATS.
            lines: list[str] = []
            if ee.get("B70_MUSE_IQ_STRIP_STATS") == "1":
                lines.append(f"[Muse] iq_strip_stats: dispatches={iq_disp}")
            if (ee.get("B70_MUSE_IQ_STRIP_STATS") == "1"
                    or ee.get("B70_MUSE_Q8P_NARROW_STATS") == "1"):
                lines.append(f"[Muse] q8p_narrow_stats: dispatches={narrow_disp}")
            if ee.get("B70_MUSE_IQ_M16_STATS") == "1":
                lines.append(f"[Muse] iq_m16_stats: dispatches={m16_disp}")
            if ee.get("B70_MUSE_FP4_PF_SLAB_STATS") == "1":
                lines.append(f"[Muse] fp4_pf_slab_stats: dispatches={slab_disp}")
            return "\n".join(lines) + ("\n" if lines else "")

        with tempfile.TemporaryDirectory(prefix="muse_2au_mock_stats_txt_") as td_ms:
            lp_ms = Path(td_ms) / "mock_stats.log"
            flag_sets = [
                {}, {"B70_MUSE_IQ_STRIP_STATS": "1"}, {"B70_MUSE_Q8P_NARROW_STATS": "1"},
                {"B70_MUSE_IQ_M16_STATS": "1"}, {"B70_MUSE_FP4_PF_SLAB_STATS": "1"},
                {"B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_Q8P_NARROW_STATS": "1",
                 "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1"},
            ]
            all_ok_ms = True
            for fs in flag_sets:
                ee_c = {"B70_MUSE_IQ_STRIP_STATS": "0", "B70_MUSE_Q8P_NARROW_STATS": "0",
                        "B70_MUSE_IQ_M16_STATS": "0", "B70_MUSE_FP4_PF_SLAB_STATS": "0", **fs}
                lp_ms.write_text(_mock_stats_log_lines(ee_c, 10, 12, 33, 44), encoding="utf-8")
                dc = parse_log_details(lp_ms)
                want_c = (10 if ee_c["B70_MUSE_IQ_STRIP_STATS"] == "1" else None,
                          12 if (ee_c["B70_MUSE_IQ_STRIP_STATS"] == "1" or ee_c["B70_MUSE_Q8P_NARROW_STATS"] == "1") else None,
                          33 if ee_c["B70_MUSE_IQ_M16_STATS"] == "1" else None,
                          44 if ee_c["B70_MUSE_FP4_PF_SLAB_STATS"] == "1" else None)
                got_c = (dc["iq_strip_dispatches"], dc["q8p_narrow_dispatches"],
                         dc["iq_m16_dispatches"], dc["fp4_pf_slab_dispatches"])
                all_ok_ms = all_ok_ms and (got_c == want_c)
            ck(all_ok_ms, "mock stats log lines match C++ gating across IQ/NARROW/M16/FP4_PF_SLAB STATS flag combinations")

        def _fake_serve_row(kw: dict[str, Any], tps: float, gen_ids_for: Callable[[str, int], list[int]],
                            dec_tps: float = 50.0) -> dict[str, Any]:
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
                disp_list = [(1000 if (banner["active"] and len(p_ids) >= min_m) else 0)
                             for _name, p_ids, _gn in kw["jobs"]]
            else:
                disp_list = []
            row = _make_row(jobs, banner_iq=banner, iq_strip_dispatches=(disp_list[-1] if disp_list else None),
                            iq_strip_dispatches_all=disp_list)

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
                default_m16 = (96 if (m16_flag == 1 and kw.get("draft") is not None
                                      and mode in ("balanced", "speed")) else 0)
                md_list = [default_m16 for _ in kw["jobs"]]
            else:
                md_list = []
            row["iq_m16_dispatches"] = md_list[-1] if md_list else None
            row["iq_m16_dispatches_all"] = md_list

            row["banner_fp4_pf_slab"] = {"fp4_pf_slab": int(ee.get("B70_MUSE_FP4_PF_SLAB", "1"))}
            if ee.get("B70_MUSE_FP4_PF_SLAB_STATS") == "1":
                sd_list = [_mock_slab_disp_one(ee, mode, p_ids) for _n, p_ids, _g in kw["jobs"]]
            else:
                sd_list = []
            row["fp4_pf_slab_dispatches"] = sd_list[-1] if sd_list else None
            row["fp4_pf_slab_dispatches_all"] = sd_list
            row["fp4_global_fmt"] = _mock_fp4_fmt(ee)
            row["banner_unpack_v2"] = {"unpack_v2": int(ee.get("B70_MUSE_IQ_STRIP_UNPACK_V2", "0"))}

            row["banner_narrow"] = narrow_banner(int(ee.get("B70_MUSE_Q8P_NARROW_WK", "13")), 0, 0)
            row["banner_q4k"] = q4k_banner(0, "off")
            g_env = ee.get("B70_MUSE_DF2_GUMBEL")
            if g_env in ("0", "1"):
                row["banner_gumbel"] = "on" if g_env == "1" else "off"
                row["banner_gumbel_env"] = int(g_env)
            row["ready_spec"] = "dflash2" if kw.get("draft") is not None else "none"
            return _regate(row, kw)

        def _fake_prof_ok(**kw: Any) -> dict[str, Any]:
            ee = kw.get("env_extra", {})
            mode = kw.get("mode", "balanced")
            slab_flag = int(ee.get("B70_MUSE_FP4_PF_SLAB", "1"))
            s_val = _mock_slab_disp_one(ee, mode, kw["prompt_ids"])
            # In one-shot prof runs the single prompt IS the prefill workload; when slab is on with FP4 KV it dispatches.
            if slab_flag == 1 and mode != "lossless" and ee.get("B70_MUSE_GLOBAL_KV_FP4") == "1":
                s_val = 40
            sd_list = [s_val]
            exp_disp = kw.get("expected_dispatches", "positive")
            strip_d = (1425 if exp_disp == "positive" else (0 if exp_disp == "zero" else 0))
            if exp_disp is None:
                strip_d = 0
            j_p = _synthetic_job([900 + i for i in range(kw["gen_n"])], kw["gen_n"], prompt_ids=kw["prompt_ids"])
            pb_names = tuple(kw.get("prof_bucket_names") or PROF_BUCKETS_OF_INTEREST)
            pb = {b: {"ms_per_step": ((80.0 if slab_flag == 1 else 100.0) if b == PROF_ATTN_BUCKET else 1.0),
                      "launches_per_step": 1.0, "launches": 8, "gbps": 100.0}
                  for b in pb_names}
            common = _make_row(
                {"P": j_p}, banner_iq=_fake_banner_for_env(ee, mode),
                iq_strip_dispatches=strip_d, iq_strip_dispatches_all=[strip_d],
                q8p_narrow_dispatches=(40 if mode != "lossless" else 0),
                q8p_narrow_dispatches_all=[40 if mode != "lossless" else 0],
                iq_m16_dispatches=0, iq_m16_dispatches_all=[0],
                banner_iq_m16={"iq_m16_fast": int(ee.get("B70_MUSE_IQ_M16_FAST", "1"))},
                banner_gemm_v2={"gemm_v2": int(ee.get("B70_MUSE_IQ_STRIP_GEMM_V2", "1"))},
                banner_fp4_pf_slab={"fp4_pf_slab": slab_flag},
                fp4_pf_slab_dispatches=s_val, fp4_pf_slab_dispatches_all=sd_list,
                fp4_global_fmt=_mock_fp4_fmt(ee),
            )
            g_ok, g_errs = evaluate_arm_gate(
                common, expected_banner=kw.get("expected_banner"), expected_dispatches=exp_disp,
                expected_gen=kw["gen_n"], expected_has_draft=(1 if kw.get("draft") is not None else 0),
                expected_dispatch_records=1, expected_iq_m16_fast=kw.get("expected_iq_m16_fast"),
                expected_gemm_v2=kw.get("expected_gemm_v2"),
                expected_iq_m16_dispatches=kw.get("expected_iq_m16_dispatches"),
                expected_narrow_dispatches=kw.get("expected_narrow_dispatches"),
                expected_fp4_pf_slab=kw.get("expected_fp4_pf_slab"),
                expected_fp4_pf_slab_dispatches=kw.get("expected_fp4_pf_slab_dispatches"),
                expected_fp4_global_fmt=kw.get("expected_fp4_global_fmt"))
            return {
                "gate_ok": bool(g_ok), "gate_errors": g_errs, "prof_tag": kw.get("prof_tag", "muse_prefill"),
                "kv": kw.get("kv", "f16"), "prompt_tokens": len(kw["prompt_ids"]),
                "fp4_pf_slab_dispatches": s_val, "fp4_pf_slab_dispatches_all": sd_list,
                "banner_fp4_pf_slab": {"fp4_pf_slab": slab_flag}, "fp4_global_fmt": _mock_fp4_fmt(ee),
                "iq_m16_dispatches": 0, "iq_m16_dispatches_all": [0],
                "banner_iq": common["banner_iq"], "banner_iq_m16": common["banner_iq_m16"],
                "banner_gemm_v2": common["banner_gemm_v2"],
                "prefill": {"n": len(kw["prompt_ids"]), "ms": 2000.0, "tok_s": 1230.5},
                "decode": {"n": kw["gen_n"], "ms": 200.0, "tok_s": 80.0},
                "prof_found": True, "prof": {"found": True, "steps": 8, "tokens": len(kw["prompt_ids"]), "wall_ms_per_step": 180.0},
                "prof_buckets": pb, "jobs": {"P": {k: v for k, v in j_p.items() if k != "gen_ids"}},
            }

        orig_run_serve = g_ns["run_serve_arm"]
        orig_run_prof = g_ns["run_oneshot_prof_arm"]
        orig_tokenize_jobs = g_ns["tokenize_jobs_prompts"]
        orig_long_ids = g_ns["long_prompt_ids"]
        orig_niah_ids = g_ns["niah_prompt_ids"]
        bms.decode_tokens = lambda b, m, ids, env, eos=False: (  # type: ignore[assignment]
            "Implementation merges sorted intervals in linear time with clear units and checks.")

        fake_models_args = argparse.Namespace(
            binary=Path("/bin/true"), gsq_model=Path("/tmp/gsq.gguf"), q5_model=Path("/tmp/q5.gguf"),
            q4_model=Path("/tmp/q4.gguf"), drafter=Path("/tmp/draft.gguf"),
            ctx=8192, timeout=30.0, cursor="selftest-cursor",
        )
        mock_tok = {"code": [11, 12, 13], "math": [21, 22, 23], "prose": [31, 32, 33]}
        long_stub = {k: [500 + i for i in range(420)] for k in QUALITY_PROMPT_KEYS}
        niah_calls_seen: list[int] = []

        def _mock_niah_ids(b: Path, m: Path, min_tokens: int = NIAH_MIN_TOKENS,
                           needle: str = NIAH_NEEDLE) -> list[int]:
            niah_calls_seen.append(min_tokens)
            return [3000 + (i % 50) for i in range(max(min_tokens, 1100))]

        def _shared_tokens(ee: dict[str, str], name: str, gn: int) -> list[int]:
            if name in ("P32768", "niah"):
                return [5000 + i for i in range(gn)]
            m16 = int(ee.get("B70_MUSE_IQ_M16_FAST", "1"))
            gv = int(ee.get("B70_MUSE_IQ_STRIP_GEMM_V2", "1"))
            ca = int(ee.get("B70_MUSE_IQ_STRIP_CHAIN_ALL", "1"))
            base = (10000 + 31 * (1 - m16) + 17 * (1 - gv) + 100 * (1 - ca)
                    + sum(ord(c) for c in name) % 97)
            return [base + i for i in range(gn)]

        try:
            g_ns["tokenize_jobs_prompts"] = lambda b, m: dict(mock_tok)
            g_ns["long_prompt_ids"] = lambda b, m, kind, min_tokens=256: list(long_stub[kind])
            g_ns["niah_prompt_ids"] = _mock_niah_ids

            with tempfile.TemporaryDirectory(prefix="muse_2au_orch_") as ld_s:
                ld = Path(ld_s)

                # (a) fp4_pf_slab ABBA on UD-Q4_K_XL FP4-G32-F16 KV, P32768, ctx 65536, gen 16.
                fp_kwargs_seen: list[dict[str, Any]] = []
                fp_prof_seen: list[dict[str, Any]] = []

                def _decode_fp(b: str, m: str, ids: list[int], env: dict[str, str], eos: bool = False) -> str:
                    if ids and ids[0] == 81000:
                        return "Passcode: ARCANE-KEY-9999-WRONG\n"
                    if ids and (ids[0] in (80000, 5000) and len(ids) <= 256 and ids[0] == 80000):
                        return f"The passcode is {NIAH_NEEDLE}\n"
                    if ids and ids[0] == 777:
                        return "\ufffd" * 30
                    if ids and ids[0] == 20000:
                        return ("Alternative coherent summary of the archived log entries, station throughputs "
                                "and checksum verification steps in plain engineering prose.")
                    return ("Coherent explanation of the archived log entries, throughput measurements and "
                            "firmware verification procedure with clear units and checks.")

                def _fake_fp_serve(kw: dict[str, Any], mut: str | None = None) -> dict[str, Any]:
                    lname = Path(kw["log_path"]).name
                    tps_map = {"A0": 675.0, "B0": 720.0, "B1": 730.0, "A1": 680.0}
                    tps = next((v for k, v in tps_map.items() if f"_{k}_" in lname), 675.0)

                    def _gen(name: str, gn: int) -> list[int]:
                        if mut == "deg_b" and name == "P32768" and ("_B0_" in lname or "_B1_" in lname):
                            return [777] * gn
                        if mut == "niah_b" and name == "niah" and ("_B0_" in lname or "_B1_" in lname):
                            return [81000 + i for i in range(gn)]
                        if mut == "div_b" and name == "P32768" and ("_B0_" in lname or "_B1_" in lname):
                            return [20000 + i for i in range(gn)]
                        if name == "niah":
                            return [80000 + i for i in range(gn)]
                        return _shared_tokens(kw["env_extra"], name, gn)

                    r = _fake_serve_row(kw, tps, _gen)
                    if mut == "b0_slab_zero" and "_B0_" in lname:
                        r["fp4_pf_slab_dispatches"] = 0
                        r["fp4_pf_slab_dispatches_all"] = [0] * len(r["jobs"])
                        _regate(r, kw)
                    elif mut == "a0_slab_pos" and "_A0_" in lname:
                        r["fp4_pf_slab_dispatches"] = 5
                        r["fp4_pf_slab_dispatches_all"] = [5] * len(r["jobs"])
                        _regate(r, kw)
                    elif mut == "slab_list_short" and "_B0_" in lname:
                        r["fp4_pf_slab_dispatches_all"] = [40]
                        _regate(r, kw)
                    elif mut == "missing_slab_stats" and "_B0_" in lname:
                        r["fp4_pf_slab_dispatches"] = None
                        r["fp4_pf_slab_dispatches_all"] = []
                        _regate(r, kw)
                    elif mut == "slab_banner" and "_B0_" in lname:
                        r["banner_fp4_pf_slab"] = {"fp4_pf_slab": 0}
                        _regate(r, kw)
                    elif mut == "fp4_fmt_banner" and "_B0_" in lname:
                        r["fp4_global_fmt"] = "e8m0"
                        _regate(r, kw)
                    elif mut in ("rep_a", "rep_b") and lname in ("fp4_pf_slab_abba_A1_slab_0.log",
                                                               "fp4_pf_slab_abba_B1_slab_1.log"):
                        if (mut == "rep_a") == ("_A1_" in lname):
                            r["jobs"]["P32768"] = _synthetic_job([654321 + i for i in range(16)], 16)
                            r["jobs"]["P32768"]["prefill_tok_s"] = tps
                    elif mut == "slow_b" and ("_B0_" in lname or "_B1_" in lname):
                        for j in r["jobs"].values():
                            j["prefill_tok_s"] = 650.0
                    elif mut == "vram_b" and "_B0_" in lname:
                        r["vram_gib"] = 12.30
                    return r

                def _fp_prof_log_text(slab: str, *, include_attn: bool = True) -> str:
                    attn_ms = 80.0 if slab == "1" else 100.0
                    lines = [
                        f"\n[B70_PROF:muse_prefill] steps=16 tokens=32768 (2048.00 tok/step) | wall=180.000 ms/step",
                    ]
                    if include_attn:
                        lines.append(
                            f"[B70_PROF:muse_prefill] attention                 {attn_ms:6.3f}   0.003   53.06%    104.0      0.92     600.0"
                        )
                    return "\n".join(lines) + "\n"

                def _fp_serve_factory(mut: str | None = None):
                    def _inner(**kw: Any) -> dict[str, Any]:
                        if kw.get("env_extra", {}).get("B70_PROF") == "1":
                            fp_prof_seen.append(kw)
                            lp = Path(kw["log_path"])
                            lp.parent.mkdir(parents=True, exist_ok=True)
                            lp.write_text(_fp_prof_log_text(
                                kw["env_extra"].get("B70_MUSE_FP4_PF_SLAB", "0"),
                                include_attn=(mut != "prof_missing_attn")), encoding="utf-8")
                            r = _fake_fp_serve(kw)
                            if mut == "prof_gate_fail":
                                r["gate_ok"] = False
                            elif mut == "prof_slab_zero" and kw["env_extra"].get("B70_MUSE_FP4_PF_SLAB") == "1":
                                r["fp4_pf_slab_dispatches"] = 0
                                r["fp4_pf_slab_dispatches_all"] = [0]
                            return r
                        fp_kwargs_seen.append(kw)
                        return _fake_fp_serve(kw, mut)
                    return _inner

                g_ns["run_serve_arm"] = _fp_serve_factory()
                g_ns["run_oneshot_prof_arm"] = lambda **kw: (_ for _ in ()).throw(
                    AssertionError("fp4_pf_slab B70_PROF must use run_serve_arm, not run_oneshot_prof_arm"))
                bms.decode_tokens = _decode_fp  # type: ignore[assignment]
                niah_calls_seen.clear()
                r_fp = run_fp4_pf_slab_section(fake_models_args, ld)
                ck(r_fp["pass"] and r_fp["summary"]["mean_a"] == 677.5 and r_fp["summary"]["mean_b"] == 725.0
                   and r_fp["speed_gate_mean_b_gt_a"] and r_fp["repeatability_ok"]
                   and r_fp["fp4_pf_slab_dispatch_gate_ok"] and r_fp["prof_slab_dispatch_gate_ok"]
                   and r_fp["prof_ok"] and r_fp["cross_arm_quality_niah_ok"]
                   and r_fp["quality_vs_control"]["pass"] and r_fp["niah"]["pass"]
                   and r_fp["vram_check"]["ok"] and r_fp["vram_check"]["delta_gib"] == 0.0
                   and r_fp["vram_resolution_gib"] == 0.01
                   and r_fp["prof_attention_ms_delta"]["ms_per_step_0"] == 100.0
                   and r_fp["prof_attention_ms_delta"]["ms_per_step_1"] == 80.0
                   and r_fp["prof_attention_ms_delta"]["delta_ms"] == -20.0,
                   "fp4_pf_slab happy path passes ABBA speed, dispatch, repeatability, VRAM 0.0 GiB, quality/NIAH and prof attention delta")
                ck(len(fp_kwargs_seen) == 4
                   and all(kw["ctx"] == 65536 and kw["kv"] == "q8_0" and kw["mode"] == "balanced"
                           and kw["model"] == fake_models_args.q4_model and kw["draft"] is None
                           and kw["env_extra"]["B70_MUSE_FP4_PF_SLAB_STATS"] == "1"
                           and all(kw["env_extra"].get(k) == v for k, v in FP4_GLOBAL_KV_ENV.items())
                           and kw["expected_dispatch_records"] == 2
                           and kw["expected_fp4_pf_slab_dispatches"] == ("zero" if kw["env_extra"]["B70_MUSE_FP4_PF_SLAB"] == "0" else "positive")
                           for kw in fp_kwargs_seen)
                   and [kw["env_extra"]["B70_MUSE_FP4_PF_SLAB"] for kw in fp_kwargs_seen] == ["0", "1", "1", "0"]
                   and all(next(j for j in kw["jobs"] if j[0] == "P32768")[2] == 16
                           and len(next(j for j in kw["jobs"] if j[0] == "P32768")[1]) == 32768
                           for kw in fp_kwargs_seen)
                   and niah_calls_seen == [FP4_PF_SLAB_PROMPT_TOKENS],
                   "fp4_pf_slab uses exact Wave-2AO FP4 flags, --kv q8_0, ctx 65536, P32768/gen 16, STATS=1 and 0,1,1,0")
                ck(len(fp_prof_seen) == 2 and all(
                    kw.get("kv") == "q8_0" and kw.get("ctx") == 65536
                    and kw.get("env_extra", {}).get("B70_PROF") == "1"
                    and "--tokens" not in kw.get("extra_args", [])
                    and len(kw.get("jobs", [])) == 1 and kw["jobs"][0][0] == "P32768"
                    and len(kw["jobs"][0][1]) == 32768
                    and kw.get("expected_fp4_global_fmt") == "f16"
                    and kw.get("expected_fp4_pf_slab_dispatches") == (
                        "positive" if kw["env_extra"]["B70_MUSE_FP4_PF_SLAB"] == "1" else "zero")
                    for kw in fp_prof_seen),
                   "fp4_pf_slab B70_PROF arms use run_serve_arm on --kv q8_0 with B70_PROF=1 and parse muse_prefill from log_path")

                for mut_f, subf_f in (
                    ("b0_slab_zero", "fp4_pf_slab_dispatch_gate_ok"),
                    ("a0_slab_pos", "fp4_pf_slab_dispatch_gate_ok"),
                    ("slab_list_short", "fp4_pf_slab_dispatch_gate_ok"),
                    ("missing_slab_stats", "pass"),
                    ("slab_banner", "pass"),
                    ("fp4_fmt_banner", "pass"),
                    ("rep_a", "repeat_a0_a1_ok"),
                    ("rep_b", "repeat_b0_b1_ok"),
                    ("slow_b", "speed_gate_mean_b_gt_a"),
                    ("deg_b", "cross_arm_quality_niah_ok"),
                    ("niah_b", "cross_arm_quality_niah_ok"),
                ):
                    g_ns["run_serve_arm"] = _fp_serve_factory(mut_f)
                    rm_f = run_fp4_pf_slab_section(fake_models_args, ld)
                    ck(not rm_f["pass"] and not rm_f[subf_f],
                       f"fp4_pf_slab fails closed on {mut_f} ({subf_f}=False)")
                ck(run_fp4_pf_slab_section.__name__ == "run_fp4_pf_slab_section", "fp4_pf_slab section symbol intact")

                g_ns["run_serve_arm"] = _fp_serve_factory("deg_b")
                r_deg = run_fp4_pf_slab_section(fake_models_args, ld)
                ck(r_deg["repeatability_ok"] and not r_deg["quality_vs_control"]["pass"],
                   "fp4_pf_slab hard-gates degenerate B outputs even when B self-repeatability holds")
                g_ns["run_serve_arm"] = _fp_serve_factory("div_b")
                r_div = run_fp4_pf_slab_section(fake_models_args, ld)
                ck(r_div["pass"] and r_div["quality_vs_control"]["warnings"],
                   "fp4_pf_slab warns on benign cross-arm divergence without failing")
                g_ns["run_serve_arm"] = _fp_serve_factory("vram_b")
                r_vb = run_fp4_pf_slab_section(fake_models_args, ld)
                ck(not r_vb["pass"] and not r_vb["vram_check"]["ok"], "fp4_pf_slab fails on +0.01 GiB VRAM delta")
                g_ns["run_serve_arm"] = _fp_serve_factory()
                for pmut in ("prof_gate_fail", "prof_slab_zero", "prof_missing_attn"):
                    g_ns["run_serve_arm"] = _fp_serve_factory(pmut)
                    ck(not run_fp4_pf_slab_section(fake_models_args, ld)["pass"],
                       f"fp4_pf_slab fails when serve B70_PROF arm fails ({pmut})")
                g_ns["run_serve_arm"] = _fp_serve_factory()
                g_ns["run_oneshot_prof_arm"] = lambda **kw: _fake_prof_ok(**kw)

                # (b) iq_prefill GSQ P2048 non-regression vs 2019.47 baseline, --kv f16, slab disp == 0.
                def _tokens_for_pf(name: str, gn: int) -> list[int]:
                    return [42 + i for i in range(gn)]

                def _fake_pf_serve(kw: dict[str, Any], mut: str | None = None) -> dict[str, Any]:
                    lname = Path(kw["log_path"]).name
                    tps_map = {"A0": 1988.5, "B0": 2025.0, "B1": 2024.0, "A1": 1990.5}
                    if mut == "below_baseline":
                        tps_map = {"A0": 1988.5, "B0": 1995.0, "B1": 1994.0, "A1": 1990.5}
                    tps = next((v for k, v in tps_map.items() if f"_{k}_" in lname), 1988.5)
                    r = _fake_serve_row(kw, tps, lambda name, gn: _tokens_for_pf(name, gn))
                    if mut == "b_rep" and "_B1_" in lname:
                        r["jobs"]["P2048"] = _synthetic_job([999] + [42 + i for i in range(1, 16)], 16,
                                                           prefill_tok_s=tps)
                    elif mut == "vram" and "_B0_" in lname:
                        r["vram_gib"] = 12.30
                    elif mut == "zero_strip" and "_B0_" in lname:
                        r["iq_strip_dispatches"] = 0
                        r["iq_strip_dispatches_all"] = [0]
                        _regate(r, kw)
                    elif mut == "slab_nonzero" and "_B0_" in lname:
                        r["fp4_pf_slab_dispatches"] = 3
                        r["fp4_pf_slab_dispatches_all"] = [3]
                        _regate(r, kw)
                    return r

                ip_fmt_seen: list[Any] = []

                def _pf_serve_factory(mut: str | None = None):
                    def _inner(**kw: Any) -> dict[str, Any]:
                        ip_fmt_seen.append(kw.get("expected_fp4_global_fmt"))
                        return _fake_pf_serve(kw, mut)
                    return _inner

                ip_prof_fmt_seen: list[Any] = []

                def _ip_prof_rec(**kw: Any) -> dict[str, Any]:
                    ip_prof_fmt_seen.append((kw.get("expected_fp4_global_fmt"), kw.get("expected_fp4_pf_slab")))
                    return _fake_prof_ok(**kw)

                g_ns["run_serve_arm"] = _pf_serve_factory()
                g_ns["run_oneshot_prof_arm"] = _ip_prof_rec
                args_ip = argparse.Namespace(**{**vars(fake_models_args)})
                r_ip = run_iq_prefill_section(args_ip, ld)
                ck(ip_fmt_seen and set(ip_fmt_seen) == {"off"}
                   and ip_prof_fmt_seen and set(ip_prof_fmt_seen) == {("off", 1)},
                   "iq_prefill passes expected_fp4_global_fmt='off' (serve + prof) and expected_fp4_pf_slab=1 (prof)")
                ck(r_ip["pass"] and r_ip["wave2at_baseline_tok_s"] == 2019.47
                   and r_ip["non_regression_ok"] and r_ip["fp4_pf_slab_dispatches_zero_ok"]
                   and r_ip["dispatches_positive_ok"] and r_ip["vram_check"]["delta_gib"] == 0.0
                   and r_ip["vram_resolution_gib"] == 0.01 and r_ip["cross_arm_bit_exact_ok"]
                   and r_ip["mean_b_vs_wave2at_baseline_ratio"] == round(r_ip["summary"]["mean_b"] / 2019.47, 6)
                   and hasattr(args_ip, "_iq_prefill_gemm_v2_0_ref"),
                   "iq_prefill non-regression sanity vs Wave-2AT 2019.47 baseline with fp4_pf_slab_dispatches==0 and 0.0 GiB VRAM")
                for mp, fp_key in (("below_baseline", "non_regression_ok"), ("slab_nonzero", "pass"),
                                   ("zero_strip", "dispatches_positive_ok"), ("b_rep", "b_rep_ok")):
                    g_ns["run_serve_arm"] = _pf_serve_factory(mp)
                    rp_bad = run_iq_prefill_section(args_ip, ld)
                    ck(not rp_bad["pass"] and not rp_bad[fp_key], f"iq_prefill fails closed on {mp}")
                g_ns["run_serve_arm"] = _pf_serve_factory("vram")
                r_v_ip = run_iq_prefill_section(args_ip, ld)
                ck(not r_v_ip["pass"] and not r_v_ip["vram_check"]["ok"], "iq_prefill fails on +0.01 GiB VRAM delta")
                g_ns["run_serve_arm"] = _pf_serve_factory()

                # (b2) optional iq_unpack_v2 section orchestration.
                def _fake_u_serve(kw: dict[str, Any], mut: str | None = None) -> dict[str, Any]:
                    lname = Path(kw["log_path"]).name
                    tps_map = {"A0": 2000.0, "B0": 2015.0, "B1": 2016.0, "A1": 2002.0}
                    tps = next((v for k, v in tps_map.items() if f"_{k}_" in lname), 2000.0)
                    ids_fn = (lambda n, gn: [4242 + i for i in range(gn)]) if (mut == "cross_diff" and "_B0_" in lname) else (lambda n, gn: [42 + i for i in range(gn)])
                    r = _fake_serve_row(kw, tps, ids_fn)
                    if mut == "unpack_banner" and "_B0_" in lname:
                        r["banner_unpack_v2"] = {"unpack_v2": 0}
                        _regate(r, kw)
                    elif mut == "missing_unpack_banner" and "_B0_" in lname:
                        r["banner_unpack_v2"] = None
                        _regate(r, kw)
                    return r

                g_ns["run_serve_arm"] = lambda **kw: _fake_u_serve(kw)
                u_envs: list[dict[str, str]] = []
                u_fmt_seen: list[Any] = []

                def _u_rec(**kw: Any) -> dict[str, Any]:
                    u_envs.append(dict(kw["env_extra"]))
                    u_fmt_seen.append(kw.get("expected_fp4_global_fmt"))
                    return _fake_u_serve(kw)
                g_ns["run_serve_arm"] = _u_rec
                r_u = run_iq_unpack_v2_section(fake_models_args, ld)
                ck(r_u["pass"] and r_u["speed_gate_mean_b_ge_a"] and r_u["cross_arm_bit_exact_ok"]
                   and [e["B70_MUSE_IQ_STRIP_UNPACK_V2"] for e in u_envs] == ["0", "1", "1", "0"]
                   and u_fmt_seen and set(u_fmt_seen) == {"off"},
                   "iq_unpack_v2 optional section passes ABBA with banner/dispatch/VRAM gates and fp4_global_fmt='off'")
                for mu in ("unpack_banner", "missing_unpack_banner", "cross_diff"):
                    g_ns["run_serve_arm"] = (lambda m: lambda **kw: _fake_u_serve(kw, m))(mu)
                    ck(not run_iq_unpack_v2_section(fake_models_args, ld)["pass"],
                       f"iq_unpack_v2 fails closed on {mu}")

                # (c) quality section on defaults (--kv f16) + live NIAH.
                q_niah_state = {"legacy_off": "good", "defaults": "good"}
                q_envs: list[dict[str, str]] = []

                def _fake_q_serve(kw: dict[str, Any], slab_bad: bool = False) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    q_envs.append(dict(ee))
                    is_legacy = ee.get("B70_MUSE_FP4_PF_SLAB") == "0"

                    def _gen(name: str, gn: int) -> list[int]:
                        if name == "niah":
                            return [(80000 if is_legacy else 90000) + i for i in range(gn)]
                        return [(1000 + i if is_legacy else 1000 + i // 2) for i in range(gn)]
                    r = _fake_serve_row(kw, 1100.0, _gen)
                    if slab_bad and ee.get("B70_MUSE_FP4_PF_SLAB") == "1":
                        r["fp4_pf_slab_dispatches"] = 7
                        r["fp4_pf_slab_dispatches_all"] = [7] * len(kw["jobs"])
                        _regate(r, kw)
                    return r

                def _decode_q(b: str, m: str, ids: list[int], env: dict[str, str], eos: bool = False) -> str:
                    if ids and ids[0] in (80000, 90000):
                        st = q_niah_state["legacy_off"] if ids[0] == 80000 else q_niah_state["defaults"]
                        return f"Passcode: {NIAH_NEEDLE}\n" if st == "good" else "Passcode: ARCANE-KEY-0000-WRONG\n"
                    return ("Clean coherent explanation of intervals and arithmetic steps with examples and units.")

                bms.decode_tokens = _decode_q  # type: ignore[assignment]
                g_ns["run_serve_arm"] = lambda **kw: _fake_q_serve(kw)
                niah_calls_seen.clear()
                r_q = run_quality_section(fake_models_args, ld)
                ck(r_q["pass"] and r_q["min_prompt_tokens"] >= 256 and r_q["niah"]["pass"]
                   and r_q["niah"]["niah_pass_legacy_off"] and r_q["niah"]["niah_pass_defaults"]
                   and all(v["pass"] for v in r_q["per_prompt"].values())
                   and [(e["B70_MUSE_FP4_PF_SLAB"], e["B70_MUSE_IQ_M16_FAST"], e["B70_MUSE_IQ_STRIP_GEMM_V2"])
                        for e in q_envs] == [("0", "0", "0"), ("1", "1", "1"), ("0", "0", "0"), ("1", "1", "1")]
                   and all(e.get("B70_MUSE_FP4_PF_SLAB_STATS") == "1" for e in q_envs),
                   "quality verifies GSQ Balanced greedy code/math/prose + live NIAH on defaults with slab dispatches==0")
                q_niah_state["defaults"] = "bad"
                r_q_bad = run_quality_section(fake_models_args, ld)
                ck(not r_q_bad["pass"] and not r_q_bad["niah"]["pass"] and not r_q_bad["niah"]["niah_pass_defaults"],
                   "quality fails hard when defaults NIAH misses needle")
                q_niah_state["defaults"] = "good"
                g_ns["run_serve_arm"] = lambda **kw: _fake_q_serve(kw, slab_bad=True)
                ck(not run_quality_section(fake_models_args, ld)["pass"],
                   "quality fails when fp4_pf_slab_dispatches != 0 on --kv f16")
                g_ns["run_serve_arm"] = lambda **kw: _fake_q_serve(kw)
                bms.decode_tokens = lambda b, m, ids, env, eos=False: (  # type: ignore[assignment]
                    "\ufffd" * 12 if not (ids and ids[0] in (80000, 90000)) else f"{NIAH_NEEDLE}\n")
                ck(not run_quality_section(fake_models_args, ld)["pass"],
                   "quality fails on U+FFFD degeneracy even when NIAH passes")

                # (d) ll_parity Lossless FP4_PF_SLAB=0 vs 1 exact SHA + 4 counters zero.
                def _fake_ll_serve(kw: dict[str, Any], mutate: str | None = None) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    is_one = ee.get("B70_MUSE_FP4_PF_SLAB") == "1"
                    base = (1000 if (mutate == "sha" and is_one) else 700)
                    row = _fake_serve_row(kw, 900.0, lambda n, gn: list(range(base, base + gn)))
                    if mutate == "slab_disp":
                        row["fp4_pf_slab_dispatches"] = 5
                        row["fp4_pf_slab_dispatches_all"] = [5] * len(kw["jobs"])
                        _regate(row, kw)
                    elif mutate == "m16_disp":
                        row["iq_m16_dispatches"] = 4
                        row["iq_m16_dispatches_all"] = [4] * len(kw["jobs"])
                        _regate(row, kw)
                    elif mutate == "strip_disp":
                        row["iq_strip_dispatches"] = 6
                        row["iq_strip_dispatches_all"] = [6] * len(kw["jobs"])
                        _regate(row, kw)
                    elif mutate == "narrow_disp":
                        row["q8p_narrow_dispatches"] = 3
                        row["q8p_narrow_dispatches_all"] = [3] * len(kw["jobs"])
                        _regate(row, kw)
                    elif mutate == "slab_banner":
                        row["banner_fp4_pf_slab"] = {"fp4_pf_slab": 0}
                        _regate(row, kw)
                    return row

                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw)
                ll_envs: list[dict[str, str]] = []

                def _ll_rec(**kw: Any) -> dict[str, Any]:
                    ll_envs.append(dict(kw["env_extra"]))
                    return _fake_ll_serve(kw)
                g_ns["run_serve_arm"] = _ll_rec
                r_ll = run_ll_parity_section(fake_models_args, ld)
                ck(r_ll["pass"] and r_ll["sha256_exact_match"] and r_ll["fp4_pf_slab_banners"] == [0, 1]
                   and r_ll["dispatches_values"] == [0, 0] and r_ll["iq_m16_dispatches_values"] == [0, 0]
                   and r_ll["q8p_narrow_dispatches_values"] == [0, 0] and r_ll["fp4_pf_slab_dispatches_values"] == [0, 0]
                   and [e["B70_MUSE_FP4_PF_SLAB"] for e in ll_envs] == ["0", "1"]
                   and all(e.get("B70_MUSE_FP4_PF_SLAB_STATS") == "1" for e in ll_envs),
                   "ll_parity compares FP4_PF_SLAB=0 vs 1 Lossless 0-ULP with all 4 dispatch counters 0")
                for mut_l in ("sha", "slab_disp", "m16_disp", "strip_disp", "narrow_disp", "slab_banner"):
                    g_ns["run_serve_arm"] = (lambda m: lambda **kw: _fake_ll_serve(kw, m))(mut_l)
                    ck(not run_ll_parity_section(fake_models_args, ld)["pass"],
                       f"ll_parity fails closed on {mut_l}")

                # (e) golden UD-Q5_K_XL & UD-Q4_K_XL Lossless SHAs + DF2 parity + slab/m16 zero.
                def _fake_golden_serve(kw: dict[str, Any], bad_code: bool = False,
                                       bad_m16: bool = False, bad_slab: bool = False) -> dict[str, Any]:
                    draft = kw.get("draft")
                    qkey = "UD-Q5_K_XL" if "q5" in str(kw["model"]) else "UD-Q4_K_XL"
                    row = _fake_serve_row(kw, 1000.0, lambda n, gn: [100 + i for i in range(gn)])
                    jobs = {}
                    if draft is not None:
                        jobs = {"math": _synthetic_job([100 + i for i in range(128)], 128,
                                                      sha12_override=EXPECTED_GOLDEN[qkey]["df2_ll_math_g128"])}
                    else:
                        for name, p_ids, gn in kw["jobs"]:
                            eos = name == "P4096_prose"
                            ids = [1111, 2222] if eos else [100 + i for i in range(gn)]
                            jobs[name] = _synthetic_job(ids, gn, eos=eos, sha12_override=EXPECTED_GOLDEN[qkey][name],
                                                        prompt_ids=p_ids)
                        if bad_code:
                            jobs["code"] = _synthetic_job([100 + i for i in range(256)], 256, sha12_override="000000000000")
                    row["jobs"] = jobs
                    if bad_m16:
                        row["iq_m16_dispatches"] = 1
                        row["iq_m16_dispatches_all"] = [1] * len(jobs)
                    if bad_slab:
                        row["fp4_pf_slab_dispatches"] = 2
                        row["fp4_pf_slab_dispatches_all"] = [2] * len(jobs)
                    return _regate(row, kw)

                g_envs_seen: list[dict[str, str]] = []

                def _g_rec(bad_c: bool = False, bad_m: bool = False, bad_s: bool = False):
                    def _inner(**kw: Any) -> dict[str, Any]:
                        g_envs_seen.append(dict(kw["env_extra"]))
                        return _fake_golden_serve(kw, bad_c, bad_m, bad_s)
                    return _inner

                g_ns["run_serve_arm"] = _g_rec()
                r_g = run_golden_section(fake_models_args, ld)
                ck(r_g["pass"] and all(v["pass"] and v["shas_ok"] and v["df2_parity"]
                                       and v["iq_m16_dispatches_zero"] and v["fp4_pf_slab_dispatches_zero"]
                                       for v in r_g["models"].values())
                   and all(e.get("B70_MUSE_FP4_PF_SLAB_STATS") == "1" and e.get("B70_MUSE_FP4_PF_SLAB") == "1"
                           for e in g_envs_seen),
                   "golden UD-Q5/Q4 Lossless SHAs + DF2 parity pass with fp4_pf_slab and iq_m16 dispatches == 0")
                g_ns["run_serve_arm"] = _g_rec(bad_c=True)
                ck(not run_golden_section(fake_models_args, ld)["pass"], "golden fails on corrupted code SHA")
                g_ns["run_serve_arm"] = _g_rec(bad_m=True)
                ck(not run_golden_section(fake_models_args, ld)["pass"], "golden fails when iq_m16_dispatches != 0")
                g_ns["run_serve_arm"] = _g_rec(bad_s=True)
                ck(not run_golden_section(fake_models_args, ld)["pass"], "golden fails when fp4_pf_slab_dispatches != 0")

                golden_launch_calls: list[str] = []
                g_ns["run_serve_arm"] = lambda **kw: (golden_launch_calls.append(str(kw["log_path"])),
                                                     _fake_golden_serve(kw))[1]
                try:
                    run_golden_section(argparse.Namespace(**{**vars(fake_models_args), "ctx": 4099}), ld)
                    ck(False, "golden with ctx < prompt+gen must raise ValueError")
                except ValueError:
                    ck(golden_launch_calls == [], "golden context budget checked before any serve launch")

                # (f) rollback: all 6 rollback levers + TOTAL_NEW_GPU_FAULTS=0 + P1-5 nw0 per-job record count.
                g_ns["journal_faults_since_or_raise"] = lambda cur: []
                _FAULT_STATS["stderr_faults"] = 0

                def _fake_rb_serve(kw: dict[str, Any], diff_kind: str | None = None) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    lname = Path(kw["log_path"]).name

                    def _gen(name: str, gn: int) -> list[int]:
                        gen = (_tokens_for_pf(name, gn)
                               if lname in ("rollback_gemm_v2_0.log", "rollback_gemm_v2_0_ref.log") and name == "P2048"
                               else _shared_tokens(ee, name, gn))
                        tag = None
                        if lname == "rollback_fp4_pf_slab_0.log":
                            tag = "slab"
                        elif lname == "rollback_iq_m16_fast_0.log":
                            tag = "m16"
                        elif lname == "rollback_gemm_v2_0.log":
                            tag = "gemm_v2"
                        elif lname == "rollback_nw_0.log":
                            tag = "nw"
                        elif lname == "rollback_chain_all_0.log":
                            tag = "ca"
                        elif lname == "rollback_q8p_0.log":
                            tag = "q8p"
                        if diff_kind is not None and tag == diff_kind:
                            return [95000 + i for i in range(gn)]
                        return gen
                    return _fake_serve_row(kw, 1000.0, _gen)

                # Build real cached refs via fp4_pf_slab and iq_prefill mocked sections (with FP4-compatible decode mock).
                bms.decode_tokens = _decode_fp  # type: ignore[assignment]
                g_ns["run_serve_arm"] = _fp_serve_factory()
                args_cache = argparse.Namespace(**vars(fake_models_args))
                ck(run_fp4_pf_slab_section(args_cache, ld)["pass"], "cache-builder fp4_pf_slab passes")
                g_ns["run_serve_arm"] = _pf_serve_factory()
                ck(run_iq_prefill_section(args_cache, ld)["pass"], "cache-builder iq_prefill passes")

                rb_names = {"fp4_pf_slab_0_rollback", "iq_m16_fast_0_rollback", "iq_strip_gemm_v2_0_rollback",
                            "narrow_wk_0_rollback", "chain_all_0_rollback", "iq_strip_q8p_0_rollback"}
                rb_fmt_seen: list[tuple[str, Any]] = []

                def _rb_fmt_rec(**kw: Any) -> dict[str, Any]:
                    rb_fmt_seen.append((Path(kw["log_path"]).name, kw.get("expected_fp4_global_fmt")))
                    return _fake_rb_serve(kw)
                g_ns["run_serve_arm"] = _rb_fmt_rec
                r_rb = run_rollback_section(args_cache, ld)
                ck(all(v == "off" for ln, v in rb_fmt_seen if ln != "rollback_fp4_pf_slab_0.log")
                   and any(ln == "rollback_fp4_pf_slab_0.log" and v == "f16" for ln, v in rb_fmt_seen),
                   "rollback checks #2-#6 pass expected_fp4_global_fmt='off' while check #1 keeps 'f16'")
                ck(r_rb["pass"] and set(r_rb["checks"]) == rb_names
                   and all(c["pass"] and c["parity_vs_ref"] for c in r_rb["checks"].values())
                   and r_rb["checks"]["fp4_pf_slab_0_rollback"]["fp4_pf_slab"] == 0
                   and r_rb["checks"]["fp4_pf_slab_0_rollback"]["fp4_pf_slab_dispatches"] == 0
                   and r_rb["checks"]["fp4_pf_slab_0_rollback"]["ref_source"] == "fp4_pf_slab_A0_and_A1"
                   and r_rb["checks"]["iq_strip_gemm_v2_0_rollback"]["ref_source"] == "iq_prefill_GEMM_V2_0_A0_and_A1"
                   and r_rb["checks"]["iq_m16_fast_0_rollback"]["iq_m16_fast"] == 0
                   and r_rb["checks"]["narrow_wk_0_rollback"]["narrow_wk"] == 0
                   and r_rb["checks"]["chain_all_0_rollback"]["chain_all"] == 0
                   and r_rb["checks"]["iq_strip_q8p_0_rollback"]["iq_strip_q8p"] == 0
                   and r_rb["total_new_gpu_faults"] == 0 and r_rb["journal_faults"] == 0
                   and r_rb["cumulative_stderr_faults"] == 0 and r_rb["faults_ok"],
                   "rollback passes all 6 rollback checks using cached refs and reports TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)")

                rb_alone_args = argparse.Namespace(**{k: v for k, v in vars(fake_models_args).items()
                                                      if not k.startswith("_")})
                r_rb_alone = run_rollback_section(rb_alone_args, ld)
                ck(r_rb_alone["pass"]
                   and r_rb_alone["checks"]["fp4_pf_slab_0_rollback"]["ref_source"] == "matched_local_fp4_pf_slab_0_ref"
                   and r_rb_alone["checks"]["iq_m16_fast_0_rollback"]["ref_source"] == "matched_local_iq_m16_fast_0_ref"
                   and r_rb_alone["checks"]["iq_strip_gemm_v2_0_rollback"]["ref_source"] == "matched_local_gemm_v2_0_ref",
                   "standalone rollback runs matched local FP4_PF_SLAB=0, IQ_M16_FAST=0 and GEMM_V2=0 references and passes")

                # P1-5 regression: [0,0] narrow records for 1 job must fail rollback on run arm AND on reference arm.
                def _rb_nw_double(kw: dict[str, Any], which: str) -> dict[str, Any]:
                    r = _fake_rb_serve(kw)
                    lname = Path(kw["log_path"]).name
                    if which == "run" and lname == "rollback_nw_0.log":
                        r["q8p_narrow_dispatches_all"] = [0, 0]
                        _regate(r, kw)
                    elif which == "ref" and lname == "rollback_nw_0_ref.log":
                        r["q8p_narrow_dispatches_all"] = [0, 0]
                        _regate(r, kw)
                    return r

                for which_w in ("run", "ref"):
                    g_ns["run_serve_arm"] = (lambda w: lambda **kw: _rb_nw_double(kw, w))(which_w)
                    r_nwbad = run_rollback_section(args_cache, ld)
                    ck(not r_nwbad["pass"] and not r_nwbad["checks"]["narrow_wk_0_rollback"]["pass"]
                       and r_nwbad["checks"]["narrow_wk_0_rollback"]["nw0_records_ok"] is False,
                       f"nw0 P1-5: [0,0] narrow records for 1 job rejected on {which_w} arm")

                def _rb_banner_mut(kw: dict[str, Any], bad: str) -> dict[str, Any]:
                    r = _fake_rb_serve(kw)
                    lname = Path(kw["log_path"]).name
                    if bad == "fp4_banner1" and lname == "rollback_fp4_pf_slab_0.log":
                        r["banner_fp4_pf_slab"] = {"fp4_pf_slab": 1}
                    elif bad == "m16_banner1" and lname == "rollback_iq_m16_fast_0.log":
                        r["banner_iq_m16"] = {"iq_m16_fast": 1}
                    elif bad == "gemm_v2_banner_missing" and lname == "rollback_gemm_v2_0.log":
                        r["banner_gemm_v2"] = None
                    elif bad == "nw0_wk13" and lname == "rollback_nw_0.log":
                        r["banner_narrow"] = {**r["banner_narrow"], "narrow_wk": 13}
                    elif bad == "ca0_chain_all1" and lname == "rollback_chain_all_0.log":
                        r["banner_iq"] = {**r["banner_iq"], "chain_all": 1}
                    elif bad == "q8p0_active1" and lname == "rollback_q8p_0.log":
                        r["banner_iq"] = {**r["banner_iq"], "active": 1}
                    return _regate(r, kw)

                for bad_rb, chk_rb in (
                    ("fp4_banner1", "fp4_pf_slab_0_rollback"),
                    ("m16_banner1", "iq_m16_fast_0_rollback"),
                    ("gemm_v2_banner_missing", "iq_strip_gemm_v2_0_rollback"),
                    ("nw0_wk13", "narrow_wk_0_rollback"),
                    ("ca0_chain_all1", "chain_all_0_rollback"),
                    ("q8p0_active1", "iq_strip_q8p_0_rollback"),
                ):
                    g_ns["run_serve_arm"] = (lambda b: lambda **kw: _rb_banner_mut(kw, b))(bad_rb)
                    r_b = run_rollback_section(args_cache, ld)
                    ck(not r_b["pass"] and not r_b["checks"][chk_rb]["pass"],
                       f"rollback fails closed on {bad_rb} banner regression ({chk_rb})")

                for diff_k, chk_k in (
                    ("slab", "fp4_pf_slab_0_rollback"), ("m16", "iq_m16_fast_0_rollback"),
                    ("gemm_v2", "iq_strip_gemm_v2_0_rollback"), ("nw", "narrow_wk_0_rollback"),
                    ("ca", "chain_all_0_rollback"), ("q8p", "iq_strip_q8p_0_rollback"),
                ):
                    g_ns["run_serve_arm"] = (lambda d: lambda **kw: _fake_rb_serve(kw, d))(diff_k)
                    r_d = run_rollback_section(args_cache, ld)
                    ck(not r_d["pass"] and not r_d["checks"][chk_k]["pass"] and not r_d["checks"][chk_k]["parity_vs_ref"],
                       f"rollback fails closed when {chk_k} tokens differ from reference")
                g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)

                rb_calls: list[str] = []
                g_ns["run_serve_arm"] = lambda **kw: rb_calls.append("serve")  # type: ignore[assignment]
                try:
                    run_rollback_section(argparse.Namespace(**{**vars(rb_alone_args), "ctx": 2060}), ld)
                    ck(False, "rollback ctx < 2048+16 must raise ValueError")
                except ValueError:
                    ck(rb_calls == [], "rollback context budget checked before any serve launch")
                g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)

                orig_jf_rb = g_ns["journal_faults_since_or_raise"]
                try:
                    g_ns["journal_faults_since_or_raise"] = lambda cur: ["xe: Fault response: -EFAULT"]
                    r_rb_f = run_rollback_section(rb_alone_args, ld)
                    ck(not r_rb_f["pass"] and r_rb_f["total_new_gpu_faults"] > 0 and not r_rb_f["faults_ok"],
                       "rollback fails closed when journal reports new GPU faults")
                    g_ns["journal_faults_since_or_raise"] = lambda cur: []
                    _FAULT_STATS["stderr_faults"] = 2
                    r_rb_s = run_rollback_section(rb_alone_args, ld)
                    ck(not r_rb_s["pass"] and r_rb_s["journal_faults"] == 0
                       and r_rb_s["cumulative_stderr_faults"] == 2 and r_rb_s["total_new_gpu_faults"] == 2
                       and not r_rb_s["faults_ok"],
                       "rollback fails closed on stderr faults (DEVICE_LOST regex tally) with journal=0")
                finally:
                    g_ns["journal_faults_since_or_raise"] = orig_jf_rb
                    _FAULT_STATS["stderr_faults"] = 0
        finally:
            g_ns["run_serve_arm"] = orig_run_serve
            g_ns["run_oneshot_prof_arm"] = orig_run_prof
            g_ns["tokenize_jobs_prompts"] = orig_tokenize_jobs
            g_ns["long_prompt_ids"] = orig_long_ids
            g_ns["niah_prompt_ids"] = orig_niah_ids
            bms.decode_tokens = orig_decode_outer  # type: ignore[assignment]
            _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer

        # ------------------------------------------------------------------
        # 11. Deadline write + DeadlineBenchServe close force-terminate (local child procs only)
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

            with tempfile.TemporaryDirectory(prefix="muse_2au_close_") as td:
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

            with tempfile.TemporaryDirectory(prefix="muse_2au_recv_st_") as td_r:
                # Worker stdout DEVICE_LOST fault line must abort _recv with latched GpuFaultError (no double tally).
                lp_out_fault = Path(td_r) / "stdout_fault.log"
                lp_out_fault.write_text("", encoding="utf-8")
                db_f = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_out_fault, "st-cur",
                                          expected_kv="f16", expected_tp=1, close_timeout_s=0.4,
                                          skip_live_journal=True)
                rfd_f, wfd_f = os.pipe()
                r_pipe, w_pipe = os.fdopen(rfd_f, "rb", closefd=True), os.fdopen(wfd_f, "wb", closefd=True)
                fake_p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                try:
                    class _ShimProc:
                        pid = fake_p.pid
                        stdin = None
                        stdout = r_pipe
                        returncode = None
                        def poll(self) -> int | None:
                            return fake_p.poll()
                    db_f.proc = _ShimProc()
                    w_pipe.write(b"@@TOK 123\nze result ZE_RESULT_ERROR_DEVICE_LOST\n")
                    w_pipe.flush()
                    msg_ok = db_f._recv(time.monotonic() + 2.0)
                    try:
                        db_f._recv(time.monotonic() + 2.0)
                        ck(False, "stdout DEVICE_LOST line must raise GpuFaultError from DeadlineBenchServe._recv")
                    except GpuFaultError as exc_out:
                        ck(msg_ok == "@@TOK 123" and db_f.latched_fault is exc_out
                           and db_f.live_stdout_faults == 1 and exc_out.stderr_faults == 1
                           and db_f.live_stdout_faults + len(count_fault_lines(
                               lp_out_fault.read_text(encoding="utf-8"))) == 1,
                           "DeadlineBenchServe._recv latches GpuFaultError on stdout DEVICE_LOST without double-counting")
                finally:
                    try:
                        r_pipe.close()
                        w_pipe.close()
                    except OSError:
                        pass
                    if fake_p.poll() is None:
                        fake_p.kill()
                    fake_p.wait(timeout=5)

                # D-state unreapable worker: close() must not run a second terminate/wait cycle in finally.
                class _DStateProc:
                    pid = 424244
                    stdin = None
                    stdout = None
                    returncode = None
                    def __init__(self) -> None:
                        self.term_calls = 0
                        self.kill_calls = 0
                        self.wait_calls = 0
                    def poll(self) -> int | None:
                        return None
                    def terminate(self) -> None:
                        self.term_calls += 1
                    def kill(self) -> None:
                        self.kill_calls += 1
                    def wait(self, timeout: float | None = None) -> int:
                        self.wait_calls += 1
                        raise subprocess.TimeoutExpired("d-state", timeout or 0)

                class _FastTime:
                    def __init__(self, real_mod: Any) -> None:
                        self._m = real_mod
                        self.t = real_mod.monotonic()
                    def monotonic(self) -> float:
                        self.t += 0.01
                        return self.t
                    def sleep(self, _s: float) -> None:
                        self.t += 20.0
                    def __getattr__(self, name: str) -> Any:
                        return getattr(self._m, name)

                d_proc = _DStateProc()
                db_d = DeadlineBenchServe(["python3", "-c", "pass"], {}, Path(td_r) / "dstate.log", "st-cur",
                                          expected_kv="f16", expected_tp=1, close_timeout_s=0.05,
                                          skip_live_journal=True)
                db_d.proc = d_proc
                orig_time_mod = g_ns["time"]
                g_ns["time"] = _FastTime(orig_time_mod)  # type: ignore[assignment]
                try:
                    try:
                        db_d.close()
                        ck(False, "unreapable D-state worker must raise CampaignAbortError")
                    except CampaignAbortError as exc_d:
                        ck(getattr(exc_d, "unreaped_pid", None) == 424244
                           and d_proc.term_calls == 1 and d_proc.kill_calls == 1 and d_proc.wait_calls == 1,
                           "close() reap_attempted skips redundant second terminate/wait cycle in finally")
                finally:
                    g_ns["time"] = orig_time_mod  # type: ignore[assignment]

                # Non-OSError exception during SIGTERM wait still runs kill() -> wait(5) via finally.
                class _InterruptProc:
                    pid = 424246
                    stdin = None
                    stdout = None
                    def __init__(self) -> None:
                        self.returncode: int | None = None
                        self.term_calls = 0
                        self.kill_calls = 0
                        self.wait_calls = 0
                    def poll(self) -> int | None:
                        return self.returncode
                    def terminate(self) -> None:
                        self.term_calls += 1
                    def kill(self) -> None:
                        self.kill_calls += 1
                        self.returncode = -9
                    def wait(self, timeout: float | None = None) -> int:
                        self.wait_calls += 1
                        if self.returncode is None:
                            raise subprocess.TimeoutExpired("interrupt", timeout or 0)
                        return self.returncode

                class _InterruptTime:
                    def __init__(self, real_mod: Any) -> None:
                        self._m = real_mod
                        self.raised = False
                    def monotonic(self) -> float:
                        return self._m.monotonic() + (20.0 if self.raised else 0.0)
                    def sleep(self, _s: float) -> None:
                        if not self.raised:
                            self.raised = True
                            raise RuntimeError("non-OSError interrupt during SIGTERM wait")
                    def __getattr__(self, name: str) -> Any:
                        return getattr(self._m, name)

                ip_proc = _InterruptProc()
                db_ip = DeadlineBenchServe(["python3", "-c", "pass"], {}, Path(td_r) / "interrupt.log", "st-cur",
                                           expected_kv="f16", expected_tp=1, close_timeout_s=0.0,
                                           skip_live_journal=True)
                db_ip.proc = ip_proc
                orig_time_ip = g_ns["time"]
                g_ns["time"] = _InterruptTime(orig_time_ip)  # type: ignore[assignment]
                try:
                    try:
                        db_ip.close()
                        ck(False, "interrupt during SIGTERM wait must propagate original RuntimeError")
                    except RuntimeError as exc_ip:
                        ck("non-OSError interrupt" in str(exc_ip) and db_ip._reap_attempted and db_ip._kill_attempted
                           and ip_proc.term_calls == 1 and ip_proc.kill_calls == 1 and ip_proc.wait_calls == 1
                           and ip_proc.poll() == -9 and db_ip.proc is None,
                           "SIGTERM wait non-OSError interrupt runs kill()->wait(5) once and reaps worker")
                finally:
                    g_ns["time"] = orig_time_ip  # type: ignore[assignment]

                # P1-3: trailing DEVICE_LOST left in self.buf after @@DONE must make close() raise GpuFaultError.
                lp_tail = Path(td_r) / "tail_fault.log"
                lp_tail.write_text("", encoding="utf-8")
                db_t = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_tail, "st-cur",
                                          expected_kv="f16", expected_tp=1, close_timeout_s=0.4,
                                          skip_live_journal=True)
                proc_t = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                db_t.proc = proc_t
                db_t.buf.extend(b"@@DONE 1 2.00\nze trailing ZE_RESULT_ERROR_DEVICE_LOST\n")
                try:
                    msg_done = db_t._recv(time.monotonic() + 2.0)
                    ck(msg_done.startswith("@@DONE "), "trailing fault test consumed @@DONE and left tail in self.buf")
                    try:
                        db_t.close()
                        ck(False, "trailing DEVICE_LOST in self.buf after @@DONE must raise GpuFaultError on close")
                    except GpuFaultError as exc_t:
                        ck(db_t.latched_fault is exc_t and db_t.live_stdout_faults == 1
                           and db_t.live_stdout_fault_lines == ["ze trailing ZE_RESULT_ERROR_DEVICE_LOST"]
                           and proc_t.poll() is not None and db_t.proc is None,
                           "close() drains buffered stdout after @@DONE, latches GpuFaultError and reaps worker")
                finally:
                    if proc_t.poll() is None:
                        proc_t.kill()
                    proc_t.wait(timeout=5)

                # Readable OS-pipe trailing fault bytes not yet in self.buf are drained non-blockingly.
                rfd_t, wfd_t = os.pipe()
                r_pipe_t = os.fdopen(rfd_t, "rb", closefd=True)
                w_pipe_t = os.fdopen(wfd_t, "wb", closefd=True)
                lp_os = Path(td_r) / "os_tail.log"
                lp_os.write_text("", encoding="utf-8")
                db_os = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_os, "st-cur",
                                           expected_kv="f16", expected_tp=1, skip_live_journal=True)
                try:
                    class _PipeOnlyProc:
                        pid = 424247
                        stdin = None
                        stdout = r_pipe_t
                        returncode = 0
                        def poll(self) -> int | None:
                            return 0
                    db_os.proc = _PipeOnlyProc()  # type: ignore[assignment]
                    w_pipe_t.write(b"extra trailing line\nCAT error on device 0\n")
                    w_pipe_t.flush()
                    try:
                        db_os._drain_stdout_and_check_faults()
                        ck(False, "OS-pipe trailing CAT error must raise GpuFaultError")
                    except GpuFaultError:
                        ck(db_os.live_stdout_fault_lines == ["CAT error on device 0"],
                           "close/drain helper non-blockingly scans readable stdout bytes for fault lines")
                finally:
                    r_pipe_t.close()
                    w_pipe_t.close()

                # P2-1: ordinary @@ERR wrapped by BenchServe as "Engine error: ..." is not a GPU fault,
                # while a real fault token inside @@ERR still matches.
                lp_err = Path(td_r) / "proto_err.log"
                lp_err.write_text("", encoding="utf-8")
                rfd_e, wfd_e = os.pipe()
                r_pipe_e = os.fdopen(rfd_e, "rb", closefd=True)
                w_pipe_e = os.fdopen(wfd_e, "wb", closefd=True)
                db_err = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_err, "st-cur",
                                            expected_kv="f16", expected_tp=1, skip_live_journal=True)
                db_err.proc = type("_ErrShimProc", (), {
                    "pid": 424248, "stdin": None, "stdout": r_pipe_e, "returncode": None,
                    "poll": lambda self: None,
                })()  # type: ignore[assignment]
                try:
                    w_pipe_e.write(b"@@ERR bad request\n")
                    w_pipe_e.flush()
                    try:
                        db_err._recv(time.monotonic() + 2.0)
                        ck(False, "@@ERR bad request must raise RuntimeError")
                    except GpuFaultError:
                        ck(False, "ordinary @@ERR bad request must NOT raise GpuFaultError")
                    except RuntimeError as exc_err:
                        ck("bad request" in str(exc_err) and db_err.latched_fault is None
                           and db_err.live_stdout_faults == 0,
                           "ordinary @@ERR 'Engine error: bad request' is not misclassified as GPU fault")
                    w_pipe_e.write(b"@@ERR DEVICE_LOST while executing\n")
                    w_pipe_e.flush()
                    try:
                        db_err._recv(time.monotonic() + 2.0)
                        ck(False, "@@ERR DEVICE_LOST must raise GpuFaultError")
                    except GpuFaultError:
                        ck(db_err.latched_fault is not None and db_err.live_stdout_faults == 1,
                           "@@ERR carrying genuine DEVICE_LOST signature still raises GpuFaultError")
                finally:
                    r_pipe_e.close()
                    w_pipe_e.close()

                # P2-2: distinct stdout + stderr faults sum to 2; identical echoed line counts once.
                lp_d1 = Path(td_r) / "distinct1.log"
                lp_d1.write_text("stderr-only Fault response alpha\n", encoding="utf-8")
                db_d1 = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_d1, "st-cur",
                                           expected_kv="f16", expected_tp=1, skip_live_journal=True)
                db_d1.buf.extend(b"stdout DEVICE_LOST beta\n")
                try:
                    db_d1._drain_stdout_and_check_faults()
                    ck(False, "distinct stdout+stderr faults must raise")
                except GpuFaultError as exc_d1:
                    ck(exc_d1.stderr_faults == 2 and db_d1.live_stdout_faults == 1
                       and db_d1.live_stdout_fault_lines == ["stdout DEVICE_LOST beta"],
                       "distinct stdout + stderr faults count as 2 via exact live_stdout_fault_lines")

                lp_d2 = Path(td_r) / "echo.log"
                lp_d2.write_text("xe Fault response echoed-line-42\n", encoding="utf-8")
                db_d2 = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_d2, "st-cur",
                                           expected_kv="f16", expected_tp=1, skip_live_journal=True)
                db_d2.buf.extend(b"xe Fault response echoed-line-42\n")
                try:
                    db_d2._drain_stdout_and_check_faults()
                    ck(False, "echoed stdout fault must raise")
                except GpuFaultError as exc_d2:
                    ck(exc_d2.stderr_faults == 1, "identical stdout/stderr fault line is not double-counted")

                # P2-3: failed __enter__ calls close(), and a later outer close() runs no second reap cycle.
                class _StartupFailProc:
                    pid = 424249
                    stdin = None
                    stdout = None
                    def __init__(self) -> None:
                        self.returncode: int | None = None
                        self.term_calls = 0
                        self.kill_calls = 0
                    def poll(self) -> int | None:
                        return self.returncode
                    def terminate(self) -> None:
                        self.term_calls += 1
                    def kill(self) -> None:
                        self.kill_calls += 1
                        self.returncode = -9
                    def wait(self, timeout: float | None = None) -> int:
                        if self.returncode is None:
                            raise subprocess.TimeoutExpired("startup", timeout or 0)
                        return self.returncode

                su_proc = _StartupFailProc()
                lp_su = Path(td_r) / "startup_fail.log"
                db_su = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_su, "st-cur",
                                           expected_kv="f16", expected_tp=1, close_timeout_s=0.05,
                                           skip_live_journal=True)
                orig_popen_su = subprocess.Popen
                orig_idle_su = bms.check_idle
                orig_health_su = bms.check_health
                try:
                    subprocess.Popen = lambda *a, **kw: su_proc  # type: ignore[assignment]
                    bms.check_idle = lambda: None  # type: ignore[assignment]
                    bms.check_health = lambda *a, **kw: None  # type: ignore[assignment]

                    def _fail_startup_recv(deadline: float) -> str:
                        raise RuntimeError("startup protocol failed")

                    db_su._recv = _fail_startup_recv  # type: ignore[assignment]
                    try:
                        bms.BenchServe.__enter__(db_su)
                        ck(False, "startup __enter__ failure must raise")
                    except RuntimeError:
                        pass
                    # Outer caller finally also calls close() after __enter__ already ran close().
                    db_su.close()
                    ck(db_su._reap_attempted and db_su._kill_attempted and db_su.proc is None
                       and su_proc.term_calls == 1 and su_proc.kill_calls == 1,
                       "startup failure close + outer close execute a single terminate/kill reap cycle")
                finally:
                    subprocess.Popen = orig_popen_su  # type: ignore[assignment]
                    bms.check_idle = orig_idle_su  # type: ignore[assignment]
                    bms.check_health = orig_health_su  # type: ignore[assignment]
        finally:
            g_ns["journal_faults_since_or_raise"] = orig_jf_since
            g_ns["check_idle_and_health"] = orig_health_hook

        # ------------------------------------------------------------------
        # 12. Real run_oneshot_prof_arm evidence, --kv q8_0 + attention bucket, FP4 stats record gates, unreaped_pid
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
                if self.term_timeout and not self.killed:
                    raise subprocess.TimeoutExpired("b70_engine", timeout or 0)
                if self.kill_timeout:
                    raise subprocess.TimeoutExpired("b70_engine", timeout or 0)
                if self.returncode is None:
                    self.returncode = -9
                return self.returncode

        def _prof_stderr_for_env(env: dict[str, str], *, emit_slab_stats: bool = True,
                                 extra_slab_line: bool = False, tokens: int = 2461,
                                 attn_ms: float = 95.5) -> str:
            slab_on = int(env.get("B70_MUSE_FP4_PF_SLAB", "1"))
            fp4_fmt = env.get("B70_MUSE_GLOBAL_KV_FP4_FMT", "f16") if env.get("B70_MUSE_GLOBAL_KV_FP4") == "1" else "off"
            lines = [
                "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=1, q2k=1, min_m=256, active=1)",
                "[Muse] IQ m16: iq_m16_fast=1",
                "[Muse] IQ strip gemm: gemm_v2=1",
                f"[Muse] FP4 prefill slab: fp4_pf_slab={slab_on}",
                f"[Muse] fp4_global_fmt={fp4_fmt}",
                "VRAM = 12.29 GiB",
            ]
            stats_env = dict(env)
            if not emit_slab_stats:
                stats_env["B70_MUSE_FP4_PF_SLAB_STATS"] = "0"
            slab_d = 40 if (slab_on == 1 and env.get("B70_MUSE_GLOBAL_KV_FP4") == "1") else 0
            lines.append(_mock_stats_log_lines(stats_env, 1425, 40, 0, slab_d).rstrip("\n"))
            if extra_slab_line and env.get("B70_MUSE_FP4_PF_SLAB_STATS") == "1":
                lines.append(f"[Muse] fp4_pf_slab_stats: dispatches={slab_d}")
            pf_txt = "\n".join(lines) + "\n" + prof_fixture
            pf_txt = pf_txt.replace("tokens=2461", f"tokens={tokens}").replace("95.500", f"{attn_ms:.3f}")
            return pf_txt

        good_oneshot_out = (
            "PREFILL 2461 tok in 2000.00 ms (1230.5 tok/s)\n"
            "DECODE  1 tok in 5.00 ms (0.00 tok/s) [kv=f16, tp=1, slots=1, mtp=0, mode=balanced]\n"
            "TOKENS 424242\n"
        )
        pids_2461 = [1000 + (i % 97) for i in range(2461)]
        orig_popen = subprocess.Popen
        orig_idle_os = bms.check_idle
        orig_jf_12 = g_ns["journal_faults_since_or_raise"]
        popen_state: dict[str, Any] = {"procs": [], "proc_opts": {}, "cmds": [], "envs": [],
                                       "out_bytes": b"", "err_mode": {}}

        def _fake_popen_oneshot(cmd: Any, **kw: Any) -> _FakeOneshotProc:
            p = _FakeOneshotProc(**popen_state["proc_opts"])
            popen_state["procs"].append(p)
            popen_state["cmds"].append(list(cmd))
            popen_state["envs"].append(dict(kw.get("env") or {}))
            err_txt = popen_state["err_mode"].get("override_txt")
            if err_txt is None:
                err_txt = _prof_stderr_for_env(
                    kw.get("env") or {},
                    emit_slab_stats=popen_state["err_mode"].get("emit_slab_stats", True),
                    extra_slab_line=popen_state["err_mode"].get("extra_slab_line", False),
                    tokens=len(popen_state.get("prompt_ids") or pids_2461))
            kw["stdout"].write(popen_state["out_bytes"])
            kw["stdout"].flush()
            kw["stderr"].write(err_txt.encode("utf-8"))
            kw["stderr"].flush()
            return p

        with tempfile.TemporaryDirectory(prefix="muse_2au_oneshot_st_") as td12:
            prof_tmp = Path(td12)
            try:
                bms.check_idle = lambda: None  # type: ignore[assignment]
                g_ns["journal_faults_since_or_raise"] = lambda cur: []
                subprocess.Popen = _fake_popen_oneshot  # type: ignore[assignment]

                popen_state["out_bytes"] = good_oneshot_out.encode("utf-8")
                popen_state["err_mode"] = {}
                popen_state["prompt_ids"] = pids_2461
                r1 = run_oneshot_prof_arm(
                    binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                    prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                    stderr_path=prof_tmp / "oneshot_f16.stderr.log", timeout_s=30.0,
                    expected_banner=BANNER_CHAIN_1, expected_fp4_pf_slab=1,
                    expected_fp4_pf_slab_dispatches="zero")
                cmd1 = popen_state["cmds"][-1]
                ck(r1["gate_ok"] is True and r1["prof_found"] is True
                   and r1["fp4_pf_slab_dispatches"] == 0 and r1["fp4_pf_slab_dispatches_all"] == [0]
                   and r1["fp4_global_fmt"] == "off" and cmd1[cmd1.index("--kv") + 1] == "f16"
                   and popen_state["envs"][-1].get("B70_MUSE_FP4_PF_SLAB_STATS") == "1",
                   "run_oneshot_prof_arm defaults to --kv f16, sets FP4_PF_SLAB_STATS=1 and passes slab==0 gate")

                # Simulate binary not emitting fp4_pf_slab_stats despite STATS=1 -> record count gate fails.
                popen_state["err_mode"] = {"emit_slab_stats": False}
                r_no_s = run_oneshot_prof_arm(
                    binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                    prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                    stderr_path=prof_tmp / "oneshot_noslab.stderr.log", timeout_s=30.0,
                    expected_banner=BANNER_CHAIN_1, expected_fp4_pf_slab_dispatches="zero")
                popen_state["err_mode"] = {"extra_slab_line": True}
                r_2s = run_oneshot_prof_arm(
                    binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                    prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                    stderr_path=prof_tmp / "oneshot_2slab.stderr.log", timeout_s=30.0,
                    expected_banner=BANNER_CHAIN_1, expected_fp4_pf_slab_dispatches="zero")
                ck(not r_no_s["gate_ok"] and not r_2s["gate_ok"],
                   "prof arm rejects missing and extra fp4_pf_slab_stats records (len != len(jobs))")

                # MAX_ARG_STRLEN guard: P32768 (~161 KB CSV) and any CSV >= 120,000 B must raise ValueError pre-exec.
                p32768_ids = [2000 + (i % 211) for i in range(FP4_PF_SLAB_PROMPT_TOKENS)]
                csv32768_bytes = len(",".join(str(x) for x in p32768_ids).encode("utf-8"))
                n_procs_before = len(popen_state["procs"])
                n_idle_before = len(popen_state["cmds"])
                rejected_p32768 = False
                try:
                    run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/q4.gguf"), ctx=65536, kv="q8_0", mode="balanced",
                        env_extra={**FP4_GLOBAL_KV_ENV, "B70_MUSE_FP4_PF_SLAB": "1"},
                        prompt_ids=p32768_ids, gen_n=16, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "oneshot_fp4.stderr.log", timeout_s=30.0,
                        expected_banner=None, expected_dispatches=None,
                        expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="positive",
                        expected_fp4_global_fmt="f16", prof_bucket_names=PROF_ATTN_BUCKETS)
                except ValueError as exc_big:
                    rejected_p32768 = "MAX_ARG_STRLEN" in str(exc_big)
                # Exact boundary: 5-digit tokens '10000' -> each token is 6 bytes except last (5 bytes).
                # n tokens -> 6*n - 1 bytes; n=20000 -> 119,999 B (<120k); add one token to cross cap.
                ids_119999 = [10000] * 20000  # 6*20000 - 1 = 119,999 B
                n_boundary_before = len(popen_state["procs"])
                try:
                    run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=32768, env_extra={},
                        prompt_ids=[10000] * 20000 + [10000], gen_n=1, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "boundary120k.stderr.log", timeout_s=30.0)
                    boundary_rejected = False
                except ValueError as exc_b:
                    boundary_rejected = "MAX_ARG_STRLEN" in str(exc_b)
                ck(csv32768_bytes >= MAX_TOKENS_CSV_BYTES and rejected_p32768
                   and boundary_rejected and len(ids_119999) > 0
                   and len(",".join(str(x) for x in ids_119999).encode("utf-8")) == 119_999
                   and len(popen_state["procs"]) == n_procs_before == n_boundary_before
                   and len(popen_state["cmds"]) == n_idle_before,
                   "run_oneshot_prof_arm fails fast with ValueError on P32768 and CSV >=120,000 B before Popen/journal")

                # Sub-cap q8_0 FP4 prompt (P4096 ~20 KB CSV) still runs one-shot prof with attention bucket.
                p4096_ids = [2000 + (i % 211) for i in range(4096)]
                popen_state["out_bytes"] = (
                    "PREFILL 4096 tok in 5600.00 ms (731.4 tok/s)\n"
                    "DECODE  16 tok in 500.00 ms (32.0 tok/s)\n"
                    "TOKENS " + ",".join(str(3000 + i) for i in range(16)) + "\n"
                ).encode("utf-8")
                popen_state["prompt_ids"] = p4096_ids
                popen_state["err_mode"] = {}
                r_fp_p = run_oneshot_prof_arm(
                    binary=Path("/bin/true"), model=Path("/tmp/q4.gguf"), ctx=65536, kv="q8_0", mode="balanced",
                    env_extra={**FP4_GLOBAL_KV_ENV, "B70_MUSE_FP4_PF_SLAB": "1"},
                    prompt_ids=p4096_ids, gen_n=16, campaign_cursor="st-cur",
                    stderr_path=prof_tmp / "oneshot_fp4_4096.stderr.log", timeout_s=30.0,
                    expected_banner=None, expected_dispatches=None,
                    expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="positive",
                    expected_fp4_global_fmt="f16", prof_bucket_names=PROF_ATTN_BUCKETS)
                cmd_fp_p = popen_state["cmds"][-1]
                ck(r_fp_p["gate_ok"] is True and cmd_fp_p[cmd_fp_p.index("--kv") + 1] == "q8_0"
                   and r_fp_p["fp4_global_fmt"] == "f16" and r_fp_p["fp4_pf_slab_dispatches"] == 40
                   and (r_fp_p["prof_buckets"].get("attention") or {}).get("ms_per_step") == 95.5
                   and set(r_fp_p["prof_buckets"].keys()) == {"attention"},
                   "run_oneshot_prof_arm sub-cap --kv q8_0 FP4 KV prof run parses attention ms/step and gates slab dispatches")

                # Unreaped pid preserved on GpuFaultError and CampaignAbortError from run_oneshot_prof_arm.
                popen_state["out_bytes"] = b""
                popen_state["err_mode"] = {"override_txt": "xe: Fault response: -EFAULT\n"}
                popen_state["proc_opts"] = {"immediate_rc": None, "term_timeout": True, "kill_timeout": True}
                before_st = _FAULT_STATS["stderr_faults"]
                try:
                    with contextlib.redirect_stderr(io.StringIO()):
                        run_oneshot_prof_arm(
                            binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                            prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                            stderr_path=prof_tmp / "st_fault.stderr.log", timeout_s=30.0)
                    ck(False, "unreapable live stderr fault must raise GpuFaultError")
                except GpuFaultError as exc_st:
                    ck(_FAULT_STATS["stderr_faults"] - before_st == 1
                       and getattr(exc_st, "unreaped_pid", None) == 987654,
                       "run_oneshot_prof_arm preserves unreaped_pid on GpuFaultError and tallies stderr once")
                _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer

                popen_state["err_mode"] = {"override_txt": ""}
                popen_state["proc_opts"] = {"immediate_rc": None, "term_timeout": True, "kill_timeout": True}
                orig_eag_prof = g_ns["evaluate_arm_gate"]
                captured_gate_rows: list[dict[str, Any]] = []

                def _spy_evaluate_arm_gate(rw: dict[str, Any], **kw: Any) -> tuple[bool, list[str]]:
                    captured_gate_rows.append(dict(rw))
                    return orig_eag_prof(rw, **kw)

                g_ns["evaluate_arm_gate"] = _spy_evaluate_arm_gate
                try:
                    try:
                        run_oneshot_prof_arm(
                            binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                            prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                            stderr_path=prof_tmp / "st_timeout.stderr.log", timeout_s=0.0)
                        ck(False, "timeout with unreapable process must raise CampaignAbortError")
                    except CampaignAbortError as exc_to:
                        ck(getattr(exc_to, "unreaped_pid", None) == 987654,
                           "run_oneshot_prof_arm preserves unreaped_pid on timeout CampaignAbortError")
                finally:
                    g_ns["evaluate_arm_gate"] = orig_eag_prof
                ck(captured_gate_rows and all("unreaped_pid" in r and r["unreaped_pid"] == 987654
                                              for r in captured_gate_rows),
                   "run_oneshot_prof_arm includes unreaped_pid in common_row passed to evaluate_arm_gate")
            finally:
                subprocess.Popen = orig_popen  # type: ignore[assignment]
                bms.check_idle = orig_idle_os  # type: ignore[assignment]
                g_ns["journal_faults_since_or_raise"] = orig_jf_12
                _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer
    finally:
        bms.journal = orig_journal  # type: ignore[assignment]
        bms.journal_cursor = orig_jcur  # type: ignore[assignment]
        bms.check_idle = orig_idle_outer  # type: ignore[assignment]
        bms.check_health = orig_health_outer  # type: ignore[assignment]
        bms.decode_tokens = orig_decode_outer  # type: ignore[assignment]
        g_ns["journal_faults_since_or_raise"] = orig_jf_outer
        _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer
        os.environ.clear()
        os.environ.update(saved_env)

    print(f"SELF_TEST checks={checks} failures={failures}")
    return 0 if (failures == 0 and checks > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
