#!/usr/bin/env python3
"""Wave-2AV Track A (IQ m16 dual-pack v2) + optional Track B (GQA16 M16 fast) ABBA harness for Muse Glimmer 1.5.

Wave-2AV levers:
  B70_MUSE_IQ_M16_V2=1           (default; 0=rollback) Track A dual pack in qkv for IQ m16 DF2 verify (bit-identical to v1)
  B70_MUSE_GQA16_M16_FAST=1      (default; 0=rollback) optional Track B GQA16 M16 fast (not in default ALL_SECTIONS until WIRED — request via --sections ...,gqa16_m16)

Banners/stats verified (last banner wins, plus IQ strip / Q8P narrow / Q4K_raw / IQ m16 banners and stats):
  [Muse] IQ m16 v2: iq_m16_v2=%d
  [Muse] iq_m16_v2_stats: dispatches=%d packs_saved=%d   (B70_MUSE_IQ_M16_V2_STATS=1 on every gated Track A / ll_parity / golden arm)
  [Muse] GQA16 M16 fast: gqa16_m16_fast=%d               (optional Track B banner)
  [Muse] gqa16_m16_stats: dispatches=%d                  (B70_MUSE_GQA16_M16_STATS=1 on gated Track B arms)
  [Muse] fp4_global_fmt=off                             (B70_MUSE_GLOBAL_KV_FP4 != 1; expected_fp4_global_fmt="off" on every non-FP4 KV arm)

Every serve arm is a fresh uncached single-card (--cards 0, ZE_AFFINITY_MASK=0) --serve worker, gated fail-closed on
rc == 0, 0 new journal/stderr GPU faults (incl. DEVICE_LOST), VRAM <= 30.1 GiB, generation length (only explicitly
allowlisted natural-EOS jobs), expected banners and per-job dispatch record counts (len == len(jobs)).
Overall exit code is 0 ONLY when every requested section PASSes and TOTAL_NEW_GPU_FAULTS == 0.

Sections (default `all`: iq_m16_v2, iq_prefill, quality, ll_parity, golden, rollback):
  iq_m16_v2      GSQ-RCO-IQ3_XXS DF2 Balanced (--draft --spec 15, --kv f16) ABBA IQ_M16_V2=0 vs 1:
                 packs_saved>0 on B / ==0 on A (per-job len==len(jobs)), 0.0 GiB VRAM delta, repeatability,
                 code/math/prose quality + cross-arm sha_exact (bit-identical to v1), plus B70_PROF=1 qkv_gate launch/ms check.
  iq_prefill     GSQ-RCO-IQ3_XXS P2048 Balanced non-regression sanity vs Wave-2AT 2019.47 tok/s baseline (--kv f16,
                 >= 0.99*2019.47 tok/s, fp4_pf_slab_dispatches == 0, iq_strip_dispatches > 0, 0.0 GiB VRAM delta).
  gqa16_m16      (optional; --sections ...,gqa16_m16) UD-Q4_K_XL --kv q8_0 + B70_MUSE_HYBRID_KV=1 + B70_MUSE_HOST_EMBED=1
                 + --draft --spec 15 (P32768, --ctx 65536, --gen 64) ABBA GQA16_M16_FAST=0 vs 1:
                 gqa16_m16_dispatches>0 on B / ==0 on A (len==len(jobs)), 0.0 GiB delta, decode mean_b > mean_a,
                 plus stdin-serve B70_PROF=1 attention ms/step delta.
  quality        GSQ-RCO-IQ3_XXS Balanced greedy code/math/prose (>=256-token prompts) + live NIAH gen=256 (--kv f16).
  ll_parity      GSQ Lossless 0-ULP IQ_M16_V2=0 vs 1 (--kv f16): exact SHA-256 match and iq_m16_v2 dispatches/packs_saved,
                 iq_m16/iq_strip/q8p_narrow/fp4_pf_slab dispatches all == 0.
  golden         UD-Q5_K_XL and UD-Q4_K_XL golden Lossless SHAs + DF2 parity (all fast counters == 0).
  rollback       IQ_M16_V2=0, IQ_M16_FAST=0, IQ_STRIP_GEMM_V2=0, NARROW_WK=0, CHAIN_ALL=0, IQ_STRIP_Q8P=0 + TOTAL_NEW_GPU_FAULTS=0.

Optional Track B2 section (request via --sections shadow_head; requires Wave-2AV Track B2 binary markers):
  shadow_head    B70_MUSE_DF2_SHADOW_HEAD=0 (sh0, default) vs opt-in =2 (sh2, 1-bit, 64 bands, +170.3 MiB) on --binary with
                 B70_MUSE_DF2_SHADOW_STATS=1 and matched env-unset default reference (def_ref):
                 - GSQ (IQ4_XS head, GSQ-RCO-IQ3_XXS) Balanced DF2 (code+math): dispatches>0 on sh2 / ==0 on sh0,
                   B70_PROF=1 muse_decode df2_head ms/step speedup recorded, sh2 vram_delta<=0.25 GiB, sh0<=0.05 GiB.
                 - GSQ Lossless 0-ULP DF2 (code): 100% exact SHA-256 parity sh0==sh2 + dispatches gates.
                 - UD-Q4_K_XL (Q4_K-VNNI head) Balanced DF2 (code): dispatches + VRAM gates.
                 - Sampled chat (--temp 1.0 --top-p 0.95 --top-k 64 --seed 42) Balanced DF2 on GSQ and UD-Q5_K_XL:
                   pool_dispatches>0 on sh2 / ==0 on sh0, VRAM gates. All arms: 0 faults, fp4_global_fmt=off.
                 Existing baseline/default sections pin B70_MUSE_DF2_SHADOW_HEAD=0 explicitly against env bleed.

CPU-only self-test (no GPU, journal or model access):
  python3 -B arcane/tests/bench_muse_2av_abba.py --self-test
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
IQ_M16_V2_GEN = 64
GQA16_M16_CTX = 65536
GQA16_M16_PROMPT_TOKENS = 32768
GQA16_M16_GEN = 64
# Exact Wave-2AV Track B q8_0 hybrid KV + host-embed flags (no FP4 global KV: fp4_global_fmt stays off).
GQA16_M16_KV_ENV = {
    "B70_MUSE_HYBRID_KV": "1",
    "B70_MUSE_HOST_EMBED": "1",
}
PROF_QKV_GATE_BUCKET = "qkv_gate"
PROF_QKV_GATE_BUCKETS = (PROF_QKV_GATE_BUCKET,)
NIAH_NEEDLE = "ARCANE-KEY-7391-DELTA"
NIAH_MIN_TOKENS = 1024
NIAH_QUESTION = (
    "Question: What is the exact calibration batch ID recorded in the maintenance log archive above? "
    "Output that exact identifier verbatim and nothing else."
)

ALL_SECTIONS = ("iq_m16_v2", "iq_prefill", "quality", "ll_parity", "golden", "rollback")
OPTIONAL_SECTIONS = ("gqa16_m16", "shadow_head")
KNOWN_SECTIONS = ALL_SECTIONS + OPTIONAL_SECTIONS
SHADOW_DEFAULT_VRAM_TOL_GIB = 0.05
SHADOW_OPT_IN_VRAM_TOL_GIB = 0.25
SHADOW_HEAD_GEN = 64
SHADOW_PROF_BUCKET = "df2_head"
SHADOW_PROF_BUCKETS = (SHADOW_PROF_BUCKET,)
SHADOW_PROF_TAG = "muse_decode"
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
    "B70_MUSE_IQ_M16_V2", "B70_MUSE_IQ_M16_V2_STATS",
    "B70_MUSE_GQA16_M16_FAST", "B70_MUSE_GQA16_M16_STATS",
    "B70_MUSE_DF2_SHADOW_HEAD", "B70_MUSE_DF2_SHADOW_STATS",
    "B70_PROMPT_LOOKUP", "B70_PROF", "B70_PREFILL_CHUNK",
    "B70_VERIFY_CHUNK", "B70_XMX_PREFILL", "B70_FA_XMX", "B70_FA_XMX_EXT",
)

# engine.hpp prints VRAM=%.2f GiB: one last-digit step is 0.01 GiB (~10.7374 MiB).
VRAM_LOG_RESOLUTION_GIB = 0.01
VRAM_LOG_RESOLUTION_NOTE = (
    "VRAM log has 0.01 GiB (~10.74 MiB) resolution; delta_gib == 0.0 means no >=10.74 MiB jump "
    "was detected in the log text (sub-10.74 MiB changes are not resolved)"
)

# Inherited Wave-2AU baseline strings required in a Wave-2AV binary.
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
# Track A IQ_M16_V2 markers: wired, required in every Wave-2AV binary.
WAVE2AV_IQ_M16_V2_BINARY_MARKERS = (
    b"B70_MUSE_IQ_M16_V2", b"B70_MUSE_IQ_M16_V2_STATS",
    b"IQ m16 v2: iq_m16_v2=", b"iq_m16_v2_stats:", b"packs_saved=",
)
# Optional Track B GQA16_M16_FAST markers: required only when gqa16_m16 is explicitly requested via --sections.
WAVE2AV_GQA16_M16_BINARY_MARKERS = (
    b"B70_MUSE_GQA16_M16_FAST", b"B70_MUSE_GQA16_M16_STATS",
    b"GQA16 M16 fast: gqa16_m16_fast=", b"gqa16_m16_stats:",
)
WAVE2AV_SHADOW_HEAD_BINARY_MARKERS = (
    b"B70_MUSE_DF2_SHADOW_HEAD", b"B70_MUSE_DF2_SHADOW_STATS",
    b"DFlash-2 shadow head:", b"df2_shadow_stats:",
)
WAVE2AV_BINARY_MARKERS = WAVE2AU_BINARY_MARKERS + WAVE2AV_IQ_M16_V2_BINARY_MARKERS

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
RE_IQ_M16_V2_BANNER = re.compile(r"\[Muse\] IQ m16 v2: iq_m16_v2=(\d+)")
RE_IQ_M16_V2_STATS = re.compile(r"\[Muse\] iq_m16_v2_stats:[^\n]*?\bdispatches=(\d+)\s+packs_saved=(\d+)")
RE_GQA16_M16_BANNER = re.compile(r"\[Muse\] GQA16 M16 fast: gqa16_m16_fast=(\d+)")
RE_GQA16_M16_STATS = re.compile(r"\[Muse\] gqa16_m16_stats:[^\n]*?\bdispatches=(\d+)")
RE_DF2_SHADOW_STATS = re.compile(
    r"^\[Muse\] df2_shadow_stats: dispatches=(\d+) pool_dispatches=(\d+)[ \t]*\r?$", re.M)
RE_DF2_SHADOW_BANNER = re.compile(
    r"^\[Muse\] DFlash-2 shadow head: (1-bit|2-bit) of (IQ4_XS|Q5_K|Q4_K-VNNI), "
    r"(\d+) bands per row, at most (\d+), \+([0-9]+\.[0-9]) MiB VRAM"
    r"(?:\. B70_MUSE_DF2_HEAD_TOPK=1 is ignored)?[ \t]*\r?$",
    re.M,
)
RE_DF2_SPEC_STATS = re.compile(r"\[Muse\] DFlash-2 steps=(\d+) guessed=(\d+) kept=(\d+) prefix=(\d+)")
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

    def __init__(self, msg: str, *, journal_faults: int = 0, stderr_faults: int = 0,
                 fault_lines: tuple[Sequence[str], Sequence[str], Sequence[str]] | None = None) -> None:
        super().__init__(msg)
        self.journal_faults = journal_faults
        self.stderr_faults = stderr_faults
        # Optional (stdout_lines, stderr_lines, journal_lines) for per-line cross-source dedup.
        self.fault_lines = fault_lines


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


def parse_iq_m16_v2_banner_text(txt: str) -> dict[str, int] | None:
    """Last `[Muse] IQ m16 v2: iq_m16_v2=%d` banner -> {'iq_m16_v2': int} (fail-closed None if absent)."""
    matches = list(RE_IQ_M16_V2_BANNER.finditer(txt or ""))
    if not matches:
        return None
    return {"iq_m16_v2": int(matches[-1].group(1))}


def parse_iq_m16_v2_dispatches(txt: str) -> list[int]:
    return [int(m.group(1)) for m in RE_IQ_M16_V2_STATS.finditer(txt or "")]


def parse_iq_m16_v2_packs_saved(txt: str) -> list[int]:
    return [int(m.group(2)) for m in RE_IQ_M16_V2_STATS.finditer(txt or "")]


def parse_gqa16_m16_banner_text(txt: str) -> dict[str, int] | None:
    """Last `[Muse] GQA16 M16 fast: gqa16_m16_fast=%d` banner -> {'gqa16_m16_fast': int} (fail-closed None if absent)."""
    matches = list(RE_GQA16_M16_BANNER.finditer(txt or ""))
    if not matches:
        return None
    return {"gqa16_m16_fast": int(matches[-1].group(1))}


def parse_gqa16_m16_dispatches(txt: str) -> list[int]:
    return [int(m.group(1)) for m in RE_GQA16_M16_STATS.finditer(txt or "")]


def parse_df2_shadow_stats(txt: str) -> dict[str, int] | None:
    """Last `[Muse] df2_shadow_stats: dispatches=N pool_dispatches=M` -> {'dispatches', 'pool_dispatches'} (None if absent)."""
    ms = list(RE_DF2_SHADOW_STATS.finditer(txt or ""))
    if not ms:
        return None
    return {"dispatches": int(ms[-1].group(1)), "pool_dispatches": int(ms[-1].group(2))}


def parse_df2_shadow_stats_all(txt: str) -> list[dict[str, int]]:
    """All `[Muse] df2_shadow_stats:` records in log order."""
    return [{"dispatches": int(m.group(1)), "pool_dispatches": int(m.group(2))}
            for m in RE_DF2_SHADOW_STATS.finditer(txt or "")]


def parse_df2_shadow_banner_text(txt: str) -> dict[str, Any] | None:
    """Last exact `[Muse] DFlash-2 shadow head: <kind> of <src_fmt>, <bm> bands per row, at most <cap>, +<MiB> MiB VRAM` banner.

    Matches muse_glimmer_graph.hpp's exact format (`kind` in 1-bit/2-bit, `src_name` in IQ4_XS/Q5_K/Q4_K-VNNI),
    returning bit_depth (1 or 2), kind, src_fmt, bands_per_row, cap/at_most and mib (None if absent/WARN/malformed).
    """
    ms = list(RE_DF2_SHADOW_BANNER.finditer(txt or ""))
    if not ms:
        return None
    m = ms[-1]
    line = m.group(0)
    rest = line.split("shadow head:", 1)[1].strip()
    kind = m.group(1)
    mib = float(m.group(5))
    cap = int(m.group(4))
    return {
        "present": True, "text": rest, "line": line.strip(),
        "kind": kind, "bit_depth": (2 if kind == "2-bit" else 1),
        "src_fmt": m.group(2), "bands_per_row": int(m.group(3)),
        "cap": cap, "at_most": cap, "mib": mib,
    }


def has_df2_shadow_banner(txt: str) -> bool:
    return RE_DF2_SHADOW_BANNER.search(txt or "") is not None


def parse_df2_spec_stats(txt: str) -> dict[str, Any] | None:
    """Aggregate `[Muse] DFlash-2 steps=.. guessed=.. kept=..` lines -> acceptance/yield metrics (None if not logged)."""
    ms = list(RE_DF2_SPEC_STATS.finditer(txt or ""))
    if not ms:
        return None
    steps = sum(int(m.group(1)) for m in ms)
    guessed = sum(int(m.group(2)) for m in ms)
    kept = sum(int(m.group(3)) for m in ms)
    return {
        "records": len(ms), "steps": steps, "guessed": guessed, "kept": kept,
        "acceptance_rate": round(kept / guessed, 6) if guessed > 0 else None,
        "kept_per_step": round(kept / steps, 6) if steps > 0 else None,
    }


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


def binary_wave2av_marker_errors(blob: bytes, *, require_gqa16_m16: bool = False,
                                 require_shadow_head: bool = False) -> list[str]:
    """Return missing Wave-2AV markers (optionally also requiring optional Track B / Track B2 strings)."""
    markers = (WAVE2AV_BINARY_MARKERS
               + (WAVE2AV_GQA16_M16_BINARY_MARKERS if require_gqa16_m16 else ())
               + (WAVE2AV_SHADOW_HEAD_BINARY_MARKERS if require_shadow_head else ()))
    return [f"missing {m.decode('ascii')!r} string" for m in markers if m not in (blob or b"")]


def check_wave2av_binary(binary: Path | str, *, require_gqa16_m16: bool = False,
                         require_shadow_head: bool = False) -> None:
    """Fail closed during live preflight if `binary` lacks Wave-2AV Track A (or optional Track B/B2) markers."""
    p = Path(binary)
    missing = binary_wave2av_marker_errors(
        p.read_bytes(), require_gqa16_m16=require_gqa16_m16, require_shadow_head=require_shadow_head)
    if missing:
        raise RuntimeError(
            f"Binary {p} is not a Wave-2AV b70_engine with required markers ({'; '.join(missing)}); "
            "point --binary at the rebuilt Wave-2AV binary"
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


def merge_fault_counts_by_line(
    stdout_lines: Sequence[str] = (),
    stderr_lines: Sequence[str] = (),
    journal_lines: Sequence[str] = (),
) -> dict[str, int]:
    """Per-line fault occurrence counts merged across stdout/stderr/journal via max per line.

    One fault echoed on all three streams counts as 1; unequal duplicate counts (e.g. 2 on stdout
    and 1 on stderr for the same line text) count max(2, 1)=2 rather than undercounting.
    """
    c_out: dict[str, int] = {}
    c_err: dict[str, int] = {}
    c_jou: dict[str, int] = {}
    for cnt, lines in ((c_out, stdout_lines), (c_err, stderr_lines), (c_jou, journal_lines)):
        for ln in lines or ():
            cnt[ln] = cnt.get(ln, 0) + 1
    return {ln: max(c_out.get(ln, 0), c_err.get(ln, 0), c_jou.get(ln, 0))
            for ln in (set(c_out) | set(c_err) | set(c_jou))}


def combine_fault_totals(
    journal_faults: int, stderr_faults: int, journal_ok: bool = True, *,
    journal_lines: Sequence[str] | None = None,
    stderr_lines: Sequence[str] | None = None,
    stdout_lines: Sequence[str] | None = None,
) -> tuple[int, bool]:
    """Total new GPU faults and clean-fault bool; fail closed on failed journal reads or stderr faults.

    When per-line lists are supplied, merges occurrences via max(stdout_cnt, stderr_cnt, journal_cnt)
    so a single fault echoed on multiple streams counts once; numeric-only latched counts not backed
    by line lists still count additively.
    """
    if not journal_ok or journal_faults < 0:
        return -1, False
    if journal_lines is None and stderr_lines is None and stdout_lines is None:
        total = int(journal_faults) + max(0, int(stderr_faults))
        return total, total == 0
    j_lines = list(journal_lines or ())
    s_lines = list(stderr_lines or ())
    o_lines = list(stdout_lines or ())
    merged = sum(merge_fault_counts_by_line(o_lines, s_lines, j_lines).values())
    extra_j = max(0, int(journal_faults) - len(j_lines))
    if stderr_lines is not None or stdout_lines is not None:
        log_merged = sum(merge_fault_counts_by_line(o_lines, s_lines, ()).values())
        extra_s = max(0, int(stderr_faults) - log_merged)
    else:
        extra_s = max(0, int(stderr_faults))
    total = merged + extra_j + extra_s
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
    m16v2s = parse_iq_m16_v2_dispatches(txt)
    m16v2p = parse_iq_m16_v2_packs_saved(txt)
    g16s = parse_gqa16_m16_dispatches(txt)
    sh_all = parse_df2_shadow_stats_all(txt)
    sh_last = sh_all[-1] if sh_all else None
    sh_banner = parse_df2_shadow_banner_text(txt)
    fg = RE_FP4_GLOBAL_BANNER.findall(txt)
    return {
        "df2_shadow_stats": sh_last,
        "df2_shadow_stats_all": sh_all,
        "df2_shadow_dispatches": (sh_last["dispatches"] if sh_last else None),
        "df2_shadow_pool_dispatches": (sh_last["pool_dispatches"] if sh_last else None),
        "df2_shadow_dispatches_all": [s["dispatches"] for s in sh_all],
        "df2_shadow_pool_dispatches_all": [s["pool_dispatches"] for s in sh_all],
        "banner_df2_shadow": sh_banner,
        "df2_shadow_banner_present": bool(sh_banner),
        "df2_spec_stats": parse_df2_spec_stats(txt),
        "vram_gib": max(vram_vals) if vram_vals else None,
        "banner_iq": banner_iq,
        "banner_iq_strip": banner_iq["iq_strip_q8p"] if banner_iq else None,
        "banner_q4k": parse_q4k_raw_banner_text(txt),
        "banner_narrow": parse_q8p_narrow_banner_text(txt),
        "banner_iq_m16": parse_iq_m16_banner_text(txt),
        "banner_gemm_v2": parse_strip_gemm_v2_banner_text(txt),
        "banner_fp4_pf_slab": parse_fp4_pf_slab_banner_text(txt),
        "banner_iq_m16_v2": parse_iq_m16_v2_banner_text(txt),
        "banner_gqa16_m16": parse_gqa16_m16_banner_text(txt),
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
        "iq_m16_v2_dispatches": m16v2s[-1] if m16v2s else None,
        "iq_m16_v2_dispatches_all": m16v2s,
        "iq_m16_v2_packs_saved": m16v2p[-1] if m16v2p else None,
        "iq_m16_v2_packs_saved_all": m16v2p,
        "gqa16_m16_dispatches": g16s[-1] if g16s else None,
        "gqa16_m16_dispatches_all": g16s,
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
                "ok": False, "vram_ok": False, "within_vram_budget": False, "zero_extra_vram": False,
                "vram_resolution_gib": VRAM_LOG_RESOLUTION_GIB, "note": VRAM_LOG_RESOLUTION_NOTE}
    d = float(vram_b) - float(vram_a)
    ok = float(vram_b) <= float(vram_a) + tol_gib
    zero_extra = abs(round(d, 6)) < VRAM_LOG_RESOLUTION_GIB
    return {
        "vram_a": round(float(vram_a), 6), "vram_b": round(float(vram_b), 6),
        "delta_gib": round(d, 6), "delta_bytes": int(round(d * (1024 ** 3))),
        "ok": bool(ok), "vram_ok": bool(ok), "within_vram_budget": bool(ok),
        "zero_extra_vram": bool(zero_extra),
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


def _shadow_metric(row: dict[str, Any], key: str) -> Any:
    v = row.get(key)
    if v is not None:
        return v
    st = row.get("df2_shadow_stats")
    if isinstance(st, dict):
        return st.get("pool_dispatches" if key.endswith("pool_dispatches") else "dispatches")
    return None


def _is_pos_finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def _shadow_pair_errors(row: dict[str, Any]) -> list[str]:
    """Every shadow stats record must satisfy integer 0 <= pool_dispatches <= dispatches."""
    errs: list[str] = []
    sd_all = row.get("df2_shadow_dispatches_all")
    pd_all = row.get("df2_shadow_pool_dispatches_all")
    pairs: list[tuple[Any, Any]] = []
    if (isinstance(sd_all, list) and sd_all) or (isinstance(pd_all, list) and pd_all):
        if not isinstance(sd_all, list) or not isinstance(pd_all, list) or len(sd_all) != len(pd_all):
            errs.append(f"df2_shadow dispatches/pool record lists mismatch ({sd_all!r} vs {pd_all!r})")
        else:
            pairs.extend(zip(sd_all, pd_all))
    else:
        st_all = row.get("df2_shadow_stats_all")
        if isinstance(st_all, list) and st_all:
            for st in st_all:
                pairs.append((st.get("dispatches"), st.get("pool_dispatches")) if isinstance(st, dict) else (None, None))
        else:
            d0 = _shadow_metric(row, "df2_shadow_dispatches")
            p0 = _shadow_metric(row, "df2_shadow_pool_dispatches")
            if d0 is not None or p0 is not None:
                pairs.append((d0, p0))
    for dv, pv in pairs:
        if not (isinstance(dv, int) and not isinstance(dv, bool)
                and isinstance(pv, int) and not isinstance(pv, bool)
                and 0 <= pv <= dv):
            errs.append(
                f"df2_shadow record violates 0 <= pool_dispatches <= dispatches "
                f"(dispatches={dv!r}, pool_dispatches={pv!r})")
    return errs


def _normalize_src_fmts(expected_src_fmt: str | Sequence[str] | None) -> tuple[str, ...] | None:
    if expected_src_fmt is None:
        return None
    if isinstance(expected_src_fmt, str):
        return (expected_src_fmt,)
    return tuple(str(s) for s in expected_src_fmt)


def _canonical_arm_tag(arm: str) -> str:
    s = str(arm).strip()
    m = re.fullmatch(r"([A-Za-z]+)\d+", s)
    if m and m.group(1).upper() in ("A", "B"):
        return m.group(1).upper()
    return s


def classify_arm_sequence(arm_sequence: Sequence[str]) -> dict[str, Any]:
    """Classify an actual executed arm order so an ordered off/on pair can never be labeled ABBA (#739)."""
    seq = [str(x).strip() for x in arm_sequence if str(x).strip()]
    canon = [_canonical_arm_tag(x) for x in seq]
    unique_canon = list(dict.fromkeys(canon))
    n = len(canon)
    is_abba = False
    is_repeated_ab = False
    if n >= 4 and n % 4 == 0 and len(unique_canon) == 2:
        a, b = unique_canon[0], unique_canon[1]
        is_abba = all(canon[i:i + 4] == [a, b, b, a] for i in range(0, n, 4))
        is_repeated_ab = all(canon[i:i + 4] == [a, b, a, b] for i in range(0, n, 4))
    if is_abba:
        design = "repeated_abba"
    elif is_repeated_ab:
        design = "repeated_ab"
    elif n >= 2 and len(unique_canon) >= 2:
        design = "ordered_paired_pilot"
    else:
        design = "single_or_degenerate"
    return {
        "arm_sequence": seq,
        "canonical_sequence": canon,
        "arm_count": n,
        "design": design,
        "is_abba": is_abba,
        "reversed_order": is_abba,
    }


def validate_experiment_label(label: str, arm_sequence: Sequence[str]) -> tuple[bool, list[str]]:
    """Fail-closed guard ensuring a non-ABBA arm sequence is never labeled ABBA (#739)."""
    info = classify_arm_sequence(arm_sequence)
    errs: list[str] = []
    txt = str(label or "")
    claims_abba = bool(re.search(r"\babba\b", txt, re.IGNORECASE)) or ("abba" in txt.lower())
    if claims_abba and not info["is_abba"]:
        errs.append(
            f"label {txt!r} claims ABBA but arm_sequence={info['arm_sequence']!r} "
            f"classifies as {info['design']!r} (is_abba=False)")
    if not txt.strip():
        errs.append("experiment label must be non-empty")
    return (not errs), errs


def summarize_length_aware_timing(
    jobs_a: dict[str, Any], jobs_b: dict[str, Any], labels: Sequence[str], *, gen_cap: int,
) -> dict[str, Any]:
    """Compute per-job and token-weighted decode timing with explicit length-match / early-EOS flags (#739)."""
    def _job_gen(j: dict[str, Any] | None) -> int | None:
        if not isinstance(j, dict):
            return None
        for key in ("gen_tokens", "n_tokens", "generated_tokens"):
            v = j.get(key)
            if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                return v
        toks = j.get("tokens")
        if isinstance(toks, list):
            return len(toks)
        return None

    per_job: dict[str, dict[str, Any]] = {}
    total_gen_a = 0
    total_gen_b = 0
    total_ms_a = 0.0
    total_ms_b = 0.0
    have_all_totals = bool(labels)
    all_lengths_matched = bool(labels)
    any_early_eos = False

    for k in labels:
        ja = (jobs_a or {}).get(k) or {}
        jb = (jobs_b or {}).get(k) or {}
        ga, gb = _job_gen(ja), _job_gen(jb)
        ma, mb = ja.get("decode_ms"), jb.get("decode_ms")
        ta, tb = ja.get("decode_tok_s"), jb.get("decode_tok_s")
        # Derive decode_ms from gen / tok_s only if missing while both are positive finite.
        if not _is_pos_finite(ma) and ga and _is_pos_finite(ta):
            ma = (float(ga) / float(ta)) * 1000.0
        if not _is_pos_finite(mb) and gb and _is_pos_finite(tb):
            mb = (float(gb) / float(tb)) * 1000.0
        ea = (ga is not None and ga < gen_cap)
        eb = (gb is not None and gb < gen_cap)
        if ea or eb:
            any_early_eos = True
        lmatch = (ga is not None and gb is not None and ga > 0 and ga == gb)
        if not lmatch:
            all_lengths_matched = False
        if ga is not None and gb is not None and ga > 0 and gb > 0 and _is_pos_finite(ma) and _is_pos_finite(mb):
            total_gen_a += ga
            total_gen_b += gb
            total_ms_a += float(ma)
            total_ms_b += float(mb)
        else:
            have_all_totals = False
        per_job[k] = {
            "gen_a": ga, "gen_b": gb, "gen_cap": int(gen_cap),
            "length_matched": lmatch, "early_eos_a": ea, "early_eos_b": eb,
            "hit_cap_a": (ga == gen_cap if ga is not None else None),
            "hit_cap_b": (gb == gen_cap if gb is not None else None),
            "decode_ms_a": (round(float(ma), 3) if _is_pos_finite(ma) else None),
            "decode_ms_b": (round(float(mb), 3) if _is_pos_finite(mb) else None),
            "tok_s_a": (round(float(ta), 6) if _is_pos_finite(ta) else None),
            "tok_s_b": (round(float(tb), 6) if _is_pos_finite(tb) else None),
            "speedup_tok_s": (round(float(tb) / float(ta), 6) if (_is_pos_finite(ta) and _is_pos_finite(tb)) else None),
        }

    w_tok_s_a = round(total_gen_a / (total_ms_a / 1000.0), 6) if (have_all_totals and total_ms_a > 0.0) else None
    w_tok_s_b = round(total_gen_b / (total_ms_b / 1000.0), 6) if (have_all_totals and total_ms_b > 0.0) else None
    w_speedup = round(w_tok_s_b / w_tok_s_a, 6) if (_is_pos_finite(w_tok_s_a) and _is_pos_finite(w_tok_s_b)) else None
    return {
        "gen_cap": int(gen_cap),
        "per_job": per_job,
        "total_gen_a": (total_gen_a if have_all_totals else None),
        "total_gen_b": (total_gen_b if have_all_totals else None),
        "total_decode_ms_a": (round(total_ms_a, 3) if have_all_totals else None),
        "total_decode_ms_b": (round(total_ms_b, 3) if have_all_totals else None),
        "weighted_tok_s_a": w_tok_s_a,
        "weighted_tok_s_b": w_tok_s_b,
        "weighted_speedup": w_speedup,
        "all_lengths_matched": bool(all_lengths_matched),
        "any_early_eos": bool(any_early_eos),
        "matched_length_comparable": bool(all_lengths_matched and have_all_totals),
    }


def evaluate_shadow_pair_gate(
    sh0: dict[str, Any], sh2: dict[str, Any], *,
    sampled: bool = False, require_dispatches: bool = True,
    require_lossless_parity: bool = False,
    vram_ref_row: dict[str, Any] | None = None,
    df2_head_ms_sh0: float | None = None, df2_head_ms_sh2: float | None = None,
    require_df2_head_prof: bool = False,
    total_new_gpu_faults: int | None = None,
    allow_early_eos_jobs: set[str] | frozenset[str] | None = None,
    expected_dispatch_records: int | None = None,
    sh2_bit_depth: int = 1,
    expected_src_fmt: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed SHADOW_HEAD=0 (sh0, or def_ref) vs SHADOW_HEAD=2 (sh2, q1 -> 1-bit) gate for Track B2.

    - Requires gate_ok is True AND passing common arm gate for sh0, sh2 AND def_ref (when supplied/missing fails),
      preserving each arm's gate_errors and applying identical allow_early_eos_jobs / gen_limit EOS policy.
    - sh0/def_ref: banner absent, dispatches==0, pool_dispatches==0, VRAM delta vs def_ref <= 0.05 GiB.
    - sh2: exact runtime banner with expected bit depth (`1-bit` for SHADOW_HEAD=2; pass sh2_bit_depth=2 for `sh1`
      SHADOW_HEAD=1) and expected head source format (IQ4_XS for GSQ, Q4_K-VNNI for UD-Q4_K_XL, Q5_K for UD-Q5_K_XL);
      dispatches>0 (unless require_dispatches=False); every record satisfies 0 <= pool_dispatches <= dispatches;
      pool_dispatches>0 on sampled arms and ==0 on greedy arms; opt-in VRAM delta vs sh0 <= 0.25 GiB.
    """
    errors: list[str] = []
    exp_fmts = _normalize_src_fmts(expected_src_fmt)
    want_kind = f"{int(sh2_bit_depth)}-bit"

    def _rec_exp(r: dict[str, Any]) -> int | None:
        return expected_dispatch_records if expected_dispatch_records is not None else (len(r.get("jobs") or {}) or None)

    gate0_flag = sh0.get("gate_ok") is True
    ok0, err0 = evaluate_arm_gate(
        sh0, allow_early_eos_jobs=allow_early_eos_jobs, expected_dispatch_records=_rec_exp(sh0),
        expected_shadow_banner=False, expected_shadow_dispatches="zero",
        expected_shadow_pool_dispatches="zero", expected_fp4_global_fmt="off")
    errors.extend(f"sh0: {e}" for e in err0)
    if not gate0_flag:
        errors.append(f"sh0 gate_ok={sh0.get('gate_ok')!r} is not True")
        errors.extend(f"sh0 gate_error: {e}" for e in (sh0.get("gate_errors") or []))

    gate2_flag = sh2.get("gate_ok") is True
    ok2, err2 = evaluate_arm_gate(
        sh2, allow_early_eos_jobs=allow_early_eos_jobs, expected_dispatch_records=_rec_exp(sh2),
        expected_shadow_banner=True,
        expected_shadow_dispatches=("positive" if require_dispatches else None),
        expected_shadow_pool_dispatches=("positive" if sampled else "zero"),
        expected_fp4_global_fmt="off")
    errors.extend(f"sh2: {e}" for e in err2)
    if not gate2_flag:
        errors.append(f"sh2 gate_ok={sh2.get('gate_ok')!r} is not True")
        errors.extend(f"sh2 gate_error: {e}" for e in (sh2.get("gate_errors") or []))

    # Explicit banner format/bit-depth/source-format validation on sh2's parsed banner.
    b2 = sh2.get("banner_df2_shadow")
    banner_fmt_ok = False
    if not isinstance(b2, dict) or b2.get("present") is not True:
        errors.append("sh2 banner_df2_shadow missing or present is not True")
    else:
        b_kind = b2.get("kind")
        b_bd = b2.get("bit_depth")
        b_src = b2.get("src_fmt")
        bit_ok = (b_bd == int(sh2_bit_depth) and b_kind == want_kind)
        src_ok = (exp_fmts is None or b_src in exp_fmts)
        banner_fmt_ok = bool(bit_ok and src_ok)
        if not bit_ok:
            errors.append(f"sh2 banner bit depth {b_kind!r}/{b_bd!r} != expected {want_kind!r}/{int(sh2_bit_depth)}")
        if not src_ok:
            errors.append(f"sh2 banner head source format {b_src!r} != expected {exp_fmts!r}")

    d0 = _shadow_metric(sh0, "df2_shadow_dispatches")
    d2 = _shadow_metric(sh2, "df2_shadow_dispatches")
    p0 = _shadow_metric(sh0, "df2_shadow_pool_dispatches")
    p2 = _shadow_metric(sh2, "df2_shadow_pool_dispatches")
    disp_ok = bool(_dispatch_value_ok(d0, "zero") and (_dispatch_value_ok(d2, "positive") if require_dispatches else (isinstance(d2, int) and not isinstance(d2, bool) and d2 >= 0)))
    if not disp_ok:
        errors.append(f"sh0/sh2 df2_shadow dispatches invalid: sh0={d0!r} (want 0), sh2={d2!r} (want {'positive' if require_dispatches else 'int>=0'})")
    pool_ok = bool(_dispatch_value_ok(p0, "zero") and _dispatch_value_ok(p2, ("positive" if sampled else "zero")))
    if not pool_ok:
        errors.append(f"sh0/sh2 df2_shadow pool_dispatches invalid: sh0={p0!r} (want 0), sh2={p2!r} (want {'positive' if sampled else '0'})")

    sha_exact = None
    parity_errors: list[str] = []
    if require_lossless_parity:
        sha_exact, parity_errors = check_token_parity(sh0.get("jobs") or {}, sh2.get("jobs") or {})
        if not sha_exact:
            errors.extend(f"lossless SHA-256 parity: {e}" for e in parity_errors)

    v0, v2 = sh0.get("vram_gib"), sh2.get("vram_gib")
    vr2 = vram_delta(v0 if isinstance(v0, (int, float)) else None,
                     v2 if isinstance(v2, (int, float)) else None,
                     tol_gib=SHADOW_OPT_IN_VRAM_TOL_GIB)
    sh2_vram_ok = bool(vr2["ok"] and vr2["delta_gib"] is not None
                       and vr2["delta_gib"] <= SHADOW_OPT_IN_VRAM_TOL_GIB)
    if not sh2_vram_ok:
        errors.append(f"sh2 opt-in vram_delta={vr2['delta_gib']} GiB exceeds <= {SHADOW_OPT_IN_VRAM_TOL_GIB} GiB (or missing VRAM)")

    ref_v = vram_ref_row.get("vram_gib") if isinstance(vram_ref_row, dict) else None
    vr0 = vram_delta(ref_v if isinstance(ref_v, (int, float)) else None,
                     v0 if isinstance(v0, (int, float)) else None,
                     tol_gib=SHADOW_DEFAULT_VRAM_TOL_GIB)
    sh0_vram_ok = bool(vr0["delta_gib"] is not None and abs(vr0["delta_gib"]) <= SHADOW_DEFAULT_VRAM_TOL_GIB)
    def_ref_ok = False
    if isinstance(vram_ref_row, dict):
        ref_gate_flag = vram_ref_row.get("gate_ok") is True
        rok, rerrs = evaluate_arm_gate(
            vram_ref_row, allow_early_eos_jobs=allow_early_eos_jobs,
            expected_dispatch_records=_rec_exp(vram_ref_row),
            expected_shadow_banner=False, expected_shadow_dispatches="zero",
            expected_shadow_pool_dispatches="zero", expected_fp4_global_fmt="off")
        def_ref_ok = bool(rok and ref_gate_flag and sh0_vram_ok)
        errors.extend(f"def_ref: {e}" for e in rerrs)
        if not ref_gate_flag:
            errors.append(f"def_ref gate_ok={vram_ref_row.get('gate_ok')!r} is not True")
            errors.extend(f"def_ref gate_error: {e}" for e in (vram_ref_row.get("gate_errors") or []))
        if not def_ref_ok:
            sh0_vram_ok = False
    else:
        errors.append("def_ref (vram_ref_row) missing or not a dict")
    if vr0["delta_gib"] is None or abs(vr0["delta_gib"] or 0.0) > SHADOW_DEFAULT_VRAM_TOL_GIB:
        errors.append(
            f"sh0 default vram_delta={vr0['delta_gib']} GiB exceeds <= {SHADOW_DEFAULT_VRAM_TOL_GIB} GiB vs default ref (or missing ref)")

    if total_new_gpu_faults is not None and (not isinstance(total_new_gpu_faults, int)
                                            or isinstance(total_new_gpu_faults, bool) or total_new_gpu_faults != 0):
        errors.append(f"TOTAL_NEW_GPU_FAULTS={total_new_gpu_faults!r} != 0")

    prof_ms_ok = _is_pos_finite(df2_head_ms_sh0) and _is_pos_finite(df2_head_ms_sh2)
    df2_speedup = round(float(df2_head_ms_sh0) / float(df2_head_ms_sh2), 6) if prof_ms_ok else None
    if require_df2_head_prof and not prof_ms_ok:
        errors.append(f"df2_head prof ms/step invalid: sh0={df2_head_ms_sh0!r} sh2={df2_head_ms_sh2!r}")

    ok = bool(ok0 and ok2 and gate0_flag and gate2_flag and def_ref_ok and disp_ok and pool_ok and banner_fmt_ok
              and sh0_vram_ok and sh2_vram_ok
              and (sha_exact is not False) and (prof_ms_ok if require_df2_head_prof else True) and not errors)
    return {
        "pass": ok, "errors": errors, "arm0_gate_ok": bool(ok0 and gate0_flag), "arm2_gate_ok": bool(ok2 and gate2_flag),
        "def_ref_gate_ok": bool(def_ref_ok), "sh2_banner_fmt_ok": bool(banner_fmt_ok),
        "dispatches_ok": bool(disp_ok), "pool_dispatches_ok": bool(pool_ok),
        "sh0_dispatches": d0, "sh2_dispatches": d2, "sh0_pool_dispatches": p0, "sh2_pool_dispatches": p2,
        "sh0_banner_present": sh0.get("df2_shadow_banner_present"),
        "sh2_banner_present": sh2.get("df2_shadow_banner_present"),
        "vram_sh2_vs_sh0": vr2, "vram_sh0_vs_default": vr0,
        "sh0_vram_ok": sh0_vram_ok, "sh2_vram_ok": sh2_vram_ok,
        "vram_delta_ok": bool(sh0_vram_ok and sh2_vram_ok),
        "sha_exact": sha_exact, "parity_errors": parity_errors,
        "df2_head": {
            "sh0_ms_per_step": (float(df2_head_ms_sh0) if prof_ms_ok else None),
            "sh2_ms_per_step": (float(df2_head_ms_sh2) if prof_ms_ok else None),
            "speedup": df2_speedup, "prof_ms_ok": bool(prof_ms_ok),
        },
        "total_new_gpu_faults": total_new_gpu_faults,
    }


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
    expected_fp4_global_fmt: str | None = None,
    expected_iq_m16_v2: int | None = None,
    expected_iq_m16_v2_dispatches: str | int | None = None,
    expected_iq_m16_v2_packs_saved: str | int | None = None,
    expected_gqa16_m16: int | None = None,
    expected_gqa16_m16_dispatches: str | int | None = None,
    expected_shadow_banner: bool | None = None,
    expected_shadow_dispatches: str | int | None = None,
    expected_shadow_pool_dispatches: str | int | None = None,
) -> tuple[bool, list[str]]:
    """Fail-closed common arm gate plus optional Wave-2AV banners, per-job stats record counts and FP4 KV format checks."""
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
            ("iq_m16_v2_dispatches_stats", "iq_m16_v2_dispatches_all", expected_iq_m16_v2_dispatches),
            ("iq_m16_v2_packs_saved_stats", "iq_m16_v2_packs_saved_all", expected_iq_m16_v2_packs_saved),
            ("gqa16_m16_stats", "gqa16_m16_dispatches_all", expected_gqa16_m16_dispatches),
            ("df2_shadow_stats", "df2_shadow_dispatches_all", expected_shadow_dispatches),
            ("df2_shadow_pool_stats", "df2_shadow_pool_dispatches_all", expected_shadow_pool_dispatches),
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
        ("iq_m16_v2", "banner_iq_m16_v2", expected_iq_m16_v2, "iq_m16_v2"),
        ("gqa16_m16", "banner_gqa16_m16", expected_gqa16_m16, "gqa16_m16_fast"),
    ):
        if exp_val is None:
            continue
        bv = row.get(field)
        if not isinstance(bv, dict) or bv.get(bkey) != exp_val:
            errors.append(f"{label} banner {bkey}={bv.get(bkey) if isinstance(bv, dict) else None!r} != expected {exp_val!r}")

    for label, dfield, afield, spec in (
        ("iq_m16", "iq_m16_dispatches", "iq_m16_dispatches_all", expected_iq_m16_dispatches),
        ("iq_m16_v2", "iq_m16_v2_dispatches", "iq_m16_v2_dispatches_all", expected_iq_m16_v2_dispatches),
        ("iq_m16_v2 packs_saved", "iq_m16_v2_packs_saved", "iq_m16_v2_packs_saved_all", expected_iq_m16_v2_packs_saved),
        ("gqa16_m16", "gqa16_m16_dispatches", "gqa16_m16_dispatches_all", expected_gqa16_m16_dispatches),
    ):
        if spec is None:
            continue
        mdisp = row.get(dfield)
        md_all = row.get(afield)
        m_ok = _dispatch_value_ok(mdisp, spec)
        if isinstance(md_all, list) and md_all and not all(_dispatch_value_ok(x, spec) for x in md_all):
            m_ok = False
        if not m_ok:
            errors.append(f"{label} dispatches={mdisp!r} (all={md_all!r}) inconsistent with expected {spec!r}")

    errors.extend(_shadow_pair_errors(row))

    if expected_shadow_banner is not None:
        got_sb = row.get("df2_shadow_banner_present")
        if got_sb is None and isinstance(row.get("banner_df2_shadow"), dict):
            got_sb = row["banner_df2_shadow"].get("present")
        if got_sb is not expected_shadow_banner:
            errors.append(f"df2_shadow banner_present={got_sb!r} != expected {expected_shadow_banner!r}")

    if expected_shadow_dispatches is not None:
        sdisp = _shadow_metric(row, "df2_shadow_dispatches")
        sd_all = row.get("df2_shadow_dispatches_all")
        s_ok = _dispatch_value_ok(sdisp, expected_shadow_dispatches)
        if isinstance(sd_all, list) and sd_all and not all(_dispatch_value_ok(x, expected_shadow_dispatches) for x in sd_all):
            s_ok = False
        if not s_ok:
            errors.append(
                f"df2_shadow dispatches={sdisp!r} (all={sd_all!r}) inconsistent with expected {expected_shadow_dispatches!r}")

    if expected_shadow_pool_dispatches is not None:
        pdisp = _shadow_metric(row, "df2_shadow_pool_dispatches")
        pd_all = row.get("df2_shadow_pool_dispatches_all")
        p_ok = _dispatch_value_ok(pdisp, expected_shadow_pool_dispatches)
        if isinstance(pd_all, list) and pd_all and not all(_dispatch_value_ok(x, expected_shadow_pool_dispatches) for x in pd_all):
            p_ok = False
        if not p_ok:
            errors.append(
                f"df2_shadow pool_dispatches={pdisp!r} (all={pd_all!r}) inconsistent with expected {expected_shadow_pool_dispatches!r}")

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
    # Never inherit or override prefill/FA chunking or XMX prefill toggles: defaults are part of the A/B contract.
    for k in ("B70_PREFILL_CHUNK", "B70_VERIFY_CHUNK", "B70_XMX_PREFILL", "B70_FA_XMX", "B70_FA_XMX_EXT"):
        env.pop(k, None)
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
        self._stdout_partial: bytes = b""
        self._stdout_partial_saw_guc: bool = False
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
        """Deadline-bounded line receive sharing self._stdout_partial with stdout drains.

        Incomplete bytes retained by a drain (e.g. `DEVICE_`) are joined here with subsequent
        bytes (`LOST\\n`), and any unconsumed bytes are returned to self._stdout_partial on every
        exit path so a drain and a following _recv never split a fault line between them.
        """
        work = bytearray(self._stdout_partial)
        if self.buf:
            work.extend(self.buf)
            self.buf.clear()
        self._stdout_partial = b""
        try:
            while True:
                now = time.monotonic()
                if now >= deadline:
                    raise TimeoutError(f"Timed out waiting for engine response, see {self.log_path}")
                self._poll_health(now)
                nl = work.find(b"\n")
                if nl >= 0:
                    raw = bytes(work[:nl]).rstrip(b"\r")
                    del work[: nl + 1]
                    line = raw.decode("utf-8", "replace").strip()
                    # Check raw line first so genuine faults inside @@ERR lines still latch GpuFaultError,
                    # while ordinary protocol @@ERR (BenchServe's "Engine error: " wrapper) stays RuntimeError.
                    hits = count_fault_lines(line)
                    if hits:
                        self._raise_stdout_fault(hits)
                    if line.startswith("@@ERR"):
                        raise RuntimeError(f"Engine error: {line}")
                    return line
                assert self.proc is not None and self.proc.stdout is not None
                fd = self.proc.stdout.fileno()
                rlist, _, _ = select.select([fd], [], [], min(3.0, max(0.0, deadline - now)))
                if rlist:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        raise RuntimeError(f"Worker exited unexpectedly rc={self.proc.poll()}, see {self.log_path}")
                    work.extend(chunk)
                elif self.proc.poll() is not None:
                    raise RuntimeError(f"Worker exited early rc={self.proc.returncode}, see {self.log_path}")
        finally:
            self._stdout_partial = bytes(work)

    def _stderr_fault_lines_now(self) -> list[str]:
        lp = Path(self.log_path)
        if not lp.exists():
            return []
        return count_fault_lines(lp.read_text(encoding="utf-8", errors="replace"))

    def _stderr_faults_now(self) -> int:
        return len(self._stderr_fault_lines_now())

    def _drain_stdout_and_check_faults(self, max_bytes: int = 4 * 1024 * 1024, *, final: bool = False) -> None:
        """Non-blocking bounded drain of self._stdout_partial, self.buf and readable stdout bytes.

        Limits NEWLY read OS bytes per non-final call to max_bytes (never refuses to read merely
        because retained partial already reached max_bytes). Incomplete tail is shared in
        self._stdout_partial with _recv; oversized newline-less tails are fault-scanned before
        capping to a >=256-byte sliding overlap so boundary-split tokens still complete and match.
        `final=True` drains through EOF (or EAGAIN) and flushes the trailing partial tail.
        """
        max_bytes = max(1, int(max_bytes))
        overlap = max(256, min(65536, max_bytes))
        cap_limit = max(max_bytes, overlap)
        buf = bytearray(self._stdout_partial)
        if self.buf:
            buf.extend(self.buf)
            self.buf.clear()
        self._stdout_partial = b""

        def _check_complete_lines() -> None:
            nl = buf.rfind(b"\n")
            if nl < 0:
                return
            complete = bytes(buf[: nl + 1])
            del buf[: nl + 1]
            saw_guc_prev = self._stdout_partial_saw_guc
            self._stdout_partial_saw_guc = False
            hits = count_fault_lines(complete.decode("utf-8", "replace"))
            if not hits and saw_guc_prev and re.search(rb"(?i)reset", complete.split(b"\n", 1)[0]):
                tail_txt = complete.split(b"\n", 1)[0].decode("utf-8", "replace")[-200:]
                hits = [f"GuC ... {tail_txt}"]
            if hits:
                self._stdout_partial = bytes(buf)
                self._raise_stdout_fault(hits)

        _check_complete_lines()
        proc = self.proc
        stream = proc.stdout if proc is not None else None
        fd: int | None = None
        was_blocking: bool | None = None
        new_read = 0
        if stream is not None:
            try:
                fd = stream.fileno()
                was_blocking = os.get_blocking(fd)
                os.set_blocking(fd, False)
            except (OSError, ValueError):
                fd = None
        try:
            if fd is not None:
                while final or new_read < max_bytes:
                    try:
                        rlist, _, _ = select.select([fd], [], [], 0)
                    except (OSError, ValueError):
                        break
                    if not rlist:
                        break
                    to_read = 65536 if final else min(65536, max_bytes - new_read)
                    try:
                        chunk = os.read(fd, to_read)
                    except BlockingIOError:
                        break
                    except InterruptedError:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break  # EOF
                    new_read += len(chunk)
                    buf.extend(chunk)
                    _check_complete_lines()
                    if len(buf) > cap_limit:
                        hits = count_fault_lines(bytes(buf).decode("utf-8", "replace"))
                        if not hits and self._stdout_partial_saw_guc and re.search(rb"(?i)reset", buf):
                            tail_txt = bytes(buf[-200:]).decode("utf-8", "replace")
                            hits = [f"GuC ... {tail_txt}"]
                        if hits:
                            self._stdout_partial = bytes(buf[-overlap:])
                            self._stdout_partial_saw_guc = False
                            self._raise_stdout_fault(hits)
                        if re.search(rb"(?i)guc", buf):
                            self._stdout_partial_saw_guc = True
                        # Retain >=256B (up to 64 KiB) boundary overlap; GuC prefix latched across trim.
                        del buf[: len(buf) - overlap]
        finally:
            if fd is not None and was_blocking is not None:
                try:
                    os.set_blocking(fd, was_blocking)
                except OSError:
                    pass
        if final:
            tail = bytes(buf)
            saw_guc_prev = self._stdout_partial_saw_guc
            self._stdout_partial = b""
            self._stdout_partial_saw_guc = False
            if tail:
                hits = count_fault_lines(tail.decode("utf-8", "replace"))
                if not hits and saw_guc_prev and re.search(rb"(?i)reset", tail):
                    tail_txt = tail[-200:].decode("utf-8", "replace")
                    hits = [f"GuC ... {tail_txt}"]
                if hits:
                    self._raise_stdout_fault(hits)
        else:
            self._stdout_partial = bytes(buf)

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

        def _drain_close(final: bool = False) -> None:
            nonlocal pending_fault
            try:
                self._drain_stdout_and_check_faults(final=final)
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
            _drain_close(final=True)  # final drain + EOF flush of incomplete stdout line before closing streams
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
                  expected_fp4_global_fmt: str | None = None,
                  expected_iq_m16_v2: int | None = None,
                  expected_iq_m16_v2_dispatches: str | int | None = None,
                  expected_iq_m16_v2_packs_saved: str | int | None = None,
                  expected_gqa16_m16: int | None = None,
                  expected_gqa16_m16_dispatches: str | int | None = None,
                  expected_shadow_banner: bool | None = None,
                  expected_shadow_dispatches: str | int | None = None,
                  expected_shadow_pool_dispatches: str | int | None = None) -> dict[str, Any]:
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
            "banner_iq_m16_v2": details["banner_iq_m16_v2"],
            "iq_m16_v2_dispatches": details["iq_m16_v2_dispatches"],
            "iq_m16_v2_dispatches_all": details["iq_m16_v2_dispatches_all"],
            "iq_m16_v2_dispatches_total": (sum(details["iq_m16_v2_dispatches_all"])
                                           if details["iq_m16_v2_dispatches_all"] else details["iq_m16_v2_dispatches"]),
            "iq_m16_v2_packs_saved": details["iq_m16_v2_packs_saved"],
            "iq_m16_v2_packs_saved_all": details["iq_m16_v2_packs_saved_all"],
            "iq_m16_v2_packs_saved_total": (sum(details["iq_m16_v2_packs_saved_all"])
                                            if details["iq_m16_v2_packs_saved_all"] else details["iq_m16_v2_packs_saved"]),
            "banner_gqa16_m16": details["banner_gqa16_m16"],
            "gqa16_m16_dispatches": details["gqa16_m16_dispatches"],
            "gqa16_m16_dispatches_all": details["gqa16_m16_dispatches_all"],
            "gqa16_m16_dispatches_total": (sum(details["gqa16_m16_dispatches_all"])
                                           if details["gqa16_m16_dispatches_all"] else details["gqa16_m16_dispatches"]),
            "fp4_global_fmt": details["fp4_global_fmt"],
            "df2_shadow_stats": details["df2_shadow_stats"], "df2_shadow_stats_all": details["df2_shadow_stats_all"],
            "df2_shadow_dispatches": details["df2_shadow_dispatches"],
            "df2_shadow_pool_dispatches": details["df2_shadow_pool_dispatches"],
            "df2_shadow_dispatches_all": details["df2_shadow_dispatches_all"],
            "df2_shadow_pool_dispatches_all": details["df2_shadow_pool_dispatches_all"],
            "banner_df2_shadow": details["banner_df2_shadow"],
            "df2_shadow_banner_present": details["df2_shadow_banner_present"],
            "df2_spec_stats": details["df2_spec_stats"],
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
            expected_fp4_global_fmt=expected_fp4_global_fmt,
            expected_iq_m16_v2=expected_iq_m16_v2,
            expected_iq_m16_v2_dispatches=expected_iq_m16_v2_dispatches,
            expected_iq_m16_v2_packs_saved=expected_iq_m16_v2_packs_saved,
            expected_gqa16_m16=expected_gqa16_m16,
            expected_gqa16_m16_dispatches=expected_gqa16_m16_dispatches,
            expected_shadow_banner=expected_shadow_banner,
            expected_shadow_dispatches=expected_shadow_dispatches,
            expected_shadow_pool_dispatches=expected_shadow_pool_dispatches,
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
                         expected_fp4_global_fmt: str | None = None,
                         expected_iq_m16_v2: int | None = None,
                         expected_iq_m16_v2_dispatches: str | int | None = None,
                         expected_iq_m16_v2_packs_saved: str | int | None = None,
                         expected_gqa16_m16: int | None = None,
                         expected_gqa16_m16_dispatches: str | int | None = None) -> dict[str, Any]:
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
                          "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_IQ_M16_V2_STATS": "1",
                          "B70_MUSE_DF2_SHADOW_HEAD": "0", **env_extra})
    t0 = time.monotonic()
    rc: int | None = None
    timed_out = False
    forced = False
    stderr_tallied = False
    stderr_faults = 0
    unreaped_pid: int | None = None
    unreap_detail: str | None = None

    def _read_log_fault_lines() -> tuple[list[str], list[str]]:
        txt_now = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
        out_now = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.exists() else ""
        return count_fault_lines(txt_now), count_fault_lines(out_now)

    def _tally_stderr_once() -> int:
        nonlocal stderr_tallied, stderr_faults
        if not stderr_tallied:
            # Scan BOTH stderr and stdout, merging per-line counts via max(stderr_cnt, stdout_cnt).
            sf_lines, so_lines = _read_log_fault_lines()
            stderr_faults = sum(merge_fault_counts_by_line(so_lines, sf_lines, ()).values())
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
                        sf_lines, so_lines = _read_log_fault_lines()
                        sf = sum(merge_fault_counts_by_line(so_lines, sf_lines, ()).values())
                        merged_live = sum(merge_fault_counts_by_line(so_lines, sf_lines, fault_hits).values())
                        if fault_hits or sf:
                            forced = True
                            raise GpuFaultError(
                                f"Live fault in B70_PROF arm (journal={len(fault_hits)}, log_faults={sf}, "
                                f"merged_faults={merged_live}, stderr={len(sf_lines)}, stdout={len(so_lines)})",
                                journal_faults=len(fault_hits), stderr_faults=sf,
                                fault_lines=(so_lines, sf_lines, list(fault_hits)))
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
        err_lines_final, out_lines_final = _read_log_fault_lines()
        # Merge per-line fault counts across stdout, stderr AND journal via max-per-line so a
        # single fault echoed on all three streams counts once (and unequal duplicates never undercount).
        merged_faults_all = (
            sum(merge_fault_counts_by_line(out_lines_final, err_lines_final, j_hits).values())
            + (0 if j_ok else 1)
        )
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
            "fp4_global_fmt": details["fp4_global_fmt"],
            "banner_iq_m16_v2": details["banner_iq_m16_v2"],
            "iq_m16_v2_dispatches": details["iq_m16_v2_dispatches"],
            "iq_m16_v2_dispatches_all": details["iq_m16_v2_dispatches_all"],
            "iq_m16_v2_packs_saved": details["iq_m16_v2_packs_saved"],
            "iq_m16_v2_packs_saved_all": details["iq_m16_v2_packs_saved_all"],
            "banner_gqa16_m16": details["banner_gqa16_m16"],
            "gqa16_m16_dispatches": details["gqa16_m16_dispatches"],
            "gqa16_m16_dispatches_all": details["gqa16_m16_dispatches_all"],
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
            "new_faults": merged_faults_all, "journal_faults": journal_faults,
            "stderr_faults": stderr_faults, "stdout_faults": len(out_lines_final),
            "timed_out": timed_out, "forced_termination": forced,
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
            "banner_iq_m16_v2": row["banner_iq_m16_v2"],
            "iq_m16_v2_dispatches": row["iq_m16_v2_dispatches"],
            "iq_m16_v2_dispatches_all": row["iq_m16_v2_dispatches_all"],
            "iq_m16_v2_packs_saved": row["iq_m16_v2_packs_saved"],
            "iq_m16_v2_packs_saved_all": row["iq_m16_v2_packs_saved_all"],
            "banner_gqa16_m16": row["banner_gqa16_m16"],
            "gqa16_m16_dispatches": row["gqa16_m16_dispatches"],
            "gqa16_m16_dispatches_all": row["gqa16_m16_dispatches_all"],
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
            expected_fp4_global_fmt=expected_fp4_global_fmt,
            expected_iq_m16_v2=expected_iq_m16_v2,
            expected_iq_m16_v2_dispatches=expected_iq_m16_v2_dispatches,
            expected_iq_m16_v2_packs_saved=expected_iq_m16_v2_packs_saved,
            expected_gqa16_m16=expected_gqa16_m16,
            expected_gqa16_m16_dispatches=expected_gqa16_m16_dispatches)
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
        if merged_faults_all or journal_faults or stderr_faults:
            raise GpuFaultError(
                f"GPU fault in prof arm (journal={journal_faults}, stderr={stderr_faults}, merged={merged_faults_all}"
                + (f"; {unreap_detail}" if unreap_detail else "") + ")",
                journal_faults=journal_faults, stderr_faults=stderr_faults,
                fault_lines=(out_lines_final, err_lines_final, j_hits))
        if timed_out or forced or unreap_detail is not None:
            raise CampaignAbortError(
                f"Prof arm timed out or forced termination (log={stderr_path}"
                + (f"; {unreap_detail}" if unreap_detail else "") + ")",
                journal_faults=journal_faults, stderr_faults=stderr_faults)
        return row
    except BaseException as exc:
        _tally_stderr_once()
        if isinstance(exc, GpuFaultError):
            sf_post, so_post = _read_log_fault_lines()
            prev_o, prev_s, prev_j = exc.fault_lines if getattr(exc, "fault_lines", None) is not None else ([], [], [])
            # Post-termination logs supersede pre-termination snapshots; merge via max-per-line if needed.
            o_merged = list(so_post) if len(so_post) >= len(prev_o) else list(prev_o)
            s_merged = list(sf_post) if len(sf_post) >= len(prev_s) else list(prev_s)
            j_merged = list(prev_j)
            try:
                j_post_now = journal_faults_since_or_raise(campaign_cursor)
                if len(j_post_now) >= len(j_merged):
                    j_merged = list(j_post_now)
            except Exception:  # noqa: BLE001
                pass
            exc.fault_lines = (o_merged, s_merged, j_merged)
            exc.stderr_faults = max(int(exc.stderr_faults or 0), stderr_faults)
            exc.journal_faults = max(int(exc.journal_faults or 0), len(j_merged))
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


def run_iq_m16_v2_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    """Track A IQ_M16_V2: GSQ DF2 Balanced ABBA (0,1,1,0), bit-identical dual pack vs v1."""
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    drafter = Path(args.drafter)
    prompt_ids = {k: long_prompt_ids(binary, model, k, min_tokens=320) for k in QUALITY_PROMPT_KEYS}
    for k, ids in prompt_ids.items():
        if len(ids) < 256:
            raise RuntimeError(f"iq_m16_v2 {k} prompt has {len(ids)} < 256 tokens")
    jobs = [(k, prompt_ids[k], IQ_M16_V2_GEN) for k in QUALITY_PROMPT_KEYS]
    ctx_errs = context_budget_errors(args.ctx, jobs + [("prof_code", prompt_ids["code"], IQ_M16_V2_GEN)])
    if ctx_errs:
        raise ValueError(f"iq_m16_v2 context budget exceeded before launch: {'; '.join(ctx_errs)}")

    common_env = {
        "B70_MUSE_IQ_M16_V2_STATS": "1",
        "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
        "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_M16_FAST": "1",
        "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_Q8P_NARROW_WK": "13",
        "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0",
    }
    early_eos = set(QUALITY_PROMPT_KEYS)

    def _packs_and_v2_disp_kw(seq_arm: str) -> dict[str, Any]:
        want = "positive" if seq_arm == "1" else "zero"
        return {
            "expected_iq_m16_v2": int(seq_arm),
            "expected_iq_m16_v2_dispatches": want,
            "expected_iq_m16_v2_packs_saved": want,
        }

    rows: list[dict[str, Any]] = []
    for label, seq_arm in zip(ABBA_LABELS, ABBA_SEQ):
        r = run_serve_arm(
            binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, "B70_MUSE_IQ_M16_V2": seq_arm}, extra_args=["--temp", "0", "--spec", "15"],
            jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"iq_m16_v2_abba_{label}_v2_{seq_arm}.log", timeout_s=args.timeout,
            allow_early_eos_jobs=early_eos, expected_banner=BANNER_CHAIN_1,
            expected_dispatches="positive", expected_dispatch_records=len(jobs),
            expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
            expected_iq_m16_fast=1, expected_iq_m16_dispatches="positive", expected_gemm_v2=1,
            expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
            expected_fp4_global_fmt="off", **_packs_and_v2_disp_kw(seq_arm))
        r["abba_label"] = label
        r["iq_m16_v2"] = int(seq_arm)
        rows.append(r)
        print(f"[iq_m16_v2] {label} IQ_M16_V2={seq_arm} gate_ok={r['gate_ok']} "
              f"v2_packs_saved={r.get('iq_m16_v2_packs_saved')} "
              f"v2_disp={r.get('iq_m16_v2_dispatches')} dec_tok_s={[r['jobs'].get(k, {}).get('decode_tok_s') for k in QUALITY_PROMPT_KEYS]} "
              f"vram={r.get('vram_gib')}", flush=True)

    dec_means = [_mean_job_metric(r["jobs"], QUALITY_PROMPT_KEYS, "decode_tok_s") for r in rows]
    summary = _abba_or_none(dec_means)
    vr = _mean_vram([rows[0], rows[3]], [rows[1], rows[2]])
    vram_ok = bool(vr["ok"] and vr["delta_gib"] == 0.0 and vr["vram_resolution_gib"] == VRAM_LOG_RESOLUTION_GIB)

    def _row_v2_zero(r: dict[str, Any]) -> bool:
        d_all = r.get("iq_m16_v2_dispatches_all")
        p_all = r.get("iq_m16_v2_packs_saved_all")
        return bool(
            isinstance(r.get("iq_m16_v2_packs_saved"), int) and not isinstance(r.get("iq_m16_v2_packs_saved"), bool)
            and r["iq_m16_v2_packs_saved"] == 0
            and isinstance(r.get("iq_m16_v2_dispatches"), int) and not isinstance(r.get("iq_m16_v2_dispatches"), bool)
            and r["iq_m16_v2_dispatches"] == 0
            and isinstance(d_all, list) and len(d_all) == len(jobs) and all(x == 0 for x in d_all)
            and isinstance(p_all, list) and len(p_all) == len(jobs) and all(x == 0 for x in p_all)
            and (r.get("banner_iq_m16_v2") or {}).get("iq_m16_v2") == 0
        )

    def _row_v2_pos(r: dict[str, Any]) -> bool:
        d_all = r.get("iq_m16_v2_dispatches_all")
        p_all = r.get("iq_m16_v2_packs_saved_all")
        return bool(
            isinstance(r.get("iq_m16_v2_packs_saved"), int) and not isinstance(r.get("iq_m16_v2_packs_saved"), bool)
            and r["iq_m16_v2_packs_saved"] > 0
            and isinstance(p_all, list) and len(p_all) == len(jobs)
            and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in p_all)
            and isinstance(d_all, list) and len(d_all) == len(jobs)
            and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in d_all)
            and (r.get("banner_iq_m16_v2") or {}).get("iq_m16_v2") == 1
        )

    a_zero_ok = all(_row_v2_zero(rows[i]) for i in (0, 3))
    b_pos_ok = all(_row_v2_pos(rows[i]) for i in (1, 2))
    packs_saved_gate_ok = bool(a_zero_ok and b_pos_ok)

    rep_a_ok, rep_a_errs = check_token_parity(rows[0]["jobs"], rows[3]["jobs"])
    rep_b_ok, rep_b_errs = check_token_parity(rows[1]["jobs"], rows[2]["jobs"])
    repeatability_ok = bool(rep_a_ok and rep_b_ok)

    texts: dict[int, dict[str, str]] = {}
    for ri, r in enumerate(rows):
        texts[ri] = {}
        for k in QUALITY_PROMPT_KEYS:
            j = r["jobs"].get(k) or {}
            ids = j.get("gen_ids") or []
            texts[ri][k] = (bms.decode_tokens(str(binary), str(model), ids, make_clean_env(),
                                             eos=bool(j.get("eos", False))) if ids else "")

    pairs: dict[str, Any] = {}
    sha_errs: list[str] = []
    q_warnings: list[str] = []
    for ia, ib, pname in ((0, 1, "A0_vs_B0"), (0, 2, "A0_vs_B1"), (3, 1, "A1_vs_B0"), (3, 2, "A1_vs_B1")):
        per_k: dict[str, Any] = {}
        pair_ok = True
        for k in QUALITY_PROMPT_KEYS:
            ja, jb = rows[ia]["jobs"].get(k) or {}, rows[ib]["jobs"].get(k) or {}
            c = compare_quality_outputs(ja, texts[ia][k], jb, texts[ib][k],
                                        label_a=f"IQ_M16_V2=0_{ABBA_LABELS[ia]}",
                                        label_b=f"IQ_M16_V2=1_{ABBA_LABELS[ib]}")
            per_k[k] = c
            pair_ok = pair_ok and bool(c["pass"])
            if c["warning"]:
                q_warnings.append(f"{k} {pname}: {c['warning']}")
            _, perr = check_token_parity({k: ja}, {k: jb})
            sha_errs.extend(f"{k} {pname}: {e}" for e in perr)
        pairs[pname] = {"pass": pair_ok, "per_prompt": per_k}
    sha_exact_ok = not sha_errs
    for (ia, ib, pname) in ((0, 1, "A0_vs_B0"), (0, 2, "A0_vs_B1"), (3, 1, "A1_vs_B0"), (3, 2, "A1_vs_B1")):
        pairs[pname]["sha_exact"] = all(
            check_token_parity({k: rows[ia]["jobs"].get(k) or {}}, {k: rows[ib]["jobs"].get(k) or {}})[0]
            for k in QUALITY_PROMPT_KEYS
        )
        pairs[pname]["pass"] = bool(
            all(pairs[pname]["per_prompt"][k]["pass"] for k in QUALITY_PROMPT_KEYS) and pairs[pname]["sha_exact"])
    quality_ok = bool(pairs) and all(p["pass"] for p in pairs.values())
    for wmsg in q_warnings:
        print(f"[iq_m16_v2] WARNING {wmsg}", flush=True)

    # B70_PROF=1 stdin-serve DF2 verify check on qkv_gate (launch/step + ms/step) under muse_decode
    # (DFlash verification executes under prof_decode_, not muse_prefill).
    prof_runs: dict[str, Any] = {}
    for v2 in ("0", "1"):
        tag = f"iq_m16_v2_{v2}"
        prof_log_path = log_dir / f"iq_m16_v2_prof_{tag}.stderr.log"
        pr = run_serve_arm(
            binary=binary, model=model, draft=drafter, mode="balanced", ctx=args.ctx, kv="f16", cards="0",
            env_extra={**common_env, "B70_MUSE_IQ_M16_V2": v2, "B70_PROF": "1"},
            extra_args=["--temp", "0", "--spec", "15"],
            jobs=[("code", prompt_ids["code"], IQ_M16_V2_GEN)], campaign_cursor=args.cursor,
            log_path=prof_log_path, timeout_s=args.timeout, allow_early_eos_jobs={"code"},
            expected_banner=BANNER_CHAIN_1, expected_dispatches="positive",
            expected_dispatch_records=1, expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
            expected_iq_m16_fast=1, expected_iq_m16_dispatches="positive", expected_gemm_v2=1,
            expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
            expected_fp4_global_fmt="off", **_packs_and_v2_disp_kw(v2))
        prof_log_txt = (prof_log_path.read_text(encoding="utf-8", errors="replace")
                        if prof_log_path.exists() else "")
        prof = parse_prof_report(prof_log_txt, "muse_decode")
        prof_buckets = summarize_prof_buckets(prof, PROF_QKV_GATE_BUCKETS)
        pr["prof_tag"] = "muse_decode"
        pr["prof_required"] = True
        pr["prof_found"] = prof["found"]
        pr["prof"] = {k: v for k, v in prof.items() if k != "buckets"}
        pr["prof_buckets"] = prof_buckets
        prof_errs = list(pr.get("gate_errors") or [])
        if not prof.get("found"):
            prof_errs.append("B70_PROF:muse_decode report missing from serve log")
        else:
            steps = prof.get("steps")
            if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
                prof_errs.append(f"prof muse_decode steps={steps!r} must be positive int")
        qg = prof_buckets.get(PROF_QKV_GATE_BUCKET)
        if qg is None or not (
                isinstance(qg.get("ms_per_step"), (int, float)) and not isinstance(qg.get("ms_per_step"), bool)
                and math.isfinite(qg["ms_per_step"]) and qg["ms_per_step"] > 0):
            prof_errs.append("B70_PROF:muse_decode qkv_gate bucket missing or non-positive ms/step")
        if qg is None or not (
                isinstance(qg.get("launches_per_step"), (int, float)) and not isinstance(qg.get("launches_per_step"), bool)
                and math.isfinite(qg["launches_per_step"]) and qg["launches_per_step"] > 0):
            prof_errs.append("B70_PROF:muse_decode qkv_gate launches_per_step missing or non-positive")
        if qg is None or not (isinstance(qg.get("launches"), int) and not isinstance(qg["launches"], bool)
                              and qg["launches"] > 0):
            prof_errs.append("B70_PROF:muse_decode qkv_gate launches missing or non-positive")
        pr["gate_errors"] = prof_errs
        pr["gate_ok"] = bool(pr.get("gate_ok")) and not prof_errs
        prof_runs[tag] = pr
        print(f"[iq_m16_v2] PROF {tag} gate_ok={pr['gate_ok']} qkv_gate={qg}", flush=True)

    qkv_ms_delta = _prof_bucket_ms_delta(prof_runs["iq_m16_v2_0"].get("prof_buckets") or {},
                                         prof_runs["iq_m16_v2_1"].get("prof_buckets") or {},
                                         PROF_QKV_GATE_BUCKET)
    qg0 = (prof_runs["iq_m16_v2_0"].get("prof_buckets") or {}).get(PROF_QKV_GATE_BUCKET) or {}
    qg1 = (prof_runs["iq_m16_v2_1"].get("prof_buckets") or {}).get(PROF_QKV_GATE_BUCKET) or {}
    l_a, l_b = qg0.get("launches_per_step"), qg1.get("launches_per_step")
    launches_non_increase_ok = bool(
        isinstance(l_a, (int, float)) and not isinstance(l_a, bool) and math.isfinite(l_a) and l_a > 0
        and isinstance(l_b, (int, float)) and not isinstance(l_b, bool) and math.isfinite(l_b) and l_b > 0
        and l_b <= l_a
    )
    qkv_launch_check = {
        "launches_per_step_a": l_a, "launches_per_step_b": l_b,
        "delta_launches_per_step": (round(l_b - l_a, 6) if isinstance(l_a, (int, float)) and isinstance(l_b, (int, float)) else None),
        "launches_a": qg0.get("launches"), "launches_b": qg1.get("launches"),
        "non_increasing_ok": launches_non_increase_ok,
    }
    prof_ok = bool(all(bool(pr.get("gate_ok")) for pr in prof_runs.values())
                   and qkv_ms_delta["ms_per_step_0"] is not None and qkv_ms_delta["ms_per_step_1"] is not None
                   and launches_non_increase_ok)

    ok = bool(all(r["gate_ok"] for r in rows) and packs_saved_gate_ok and repeatability_ok
              and sha_exact_ok and vram_ok and quality_ok and prof_ok)
    return {
        "pass": ok,
        "arithmetic": "df2_balanced_gsq_abba(iq_m16_v2_0 vs iq_m16_v2_1, --draft --spec 15 --kv f16; dual pack bit-identical to v1)",
        "kv": "f16", "mode": "balanced", "ctx": args.ctx, "gen": IQ_M16_V2_GEN, "spec": 15,
        "abba_order": list(ABBA_SEQ), "abba_labels": list(ABBA_LABELS),
        "summary": summary, "speedup": summary.get("speedup"), "gain_pct": summary.get("gain_pct"),
        "mean_decode_tok_s_a0_b0_b1_a1": dec_means,
        "packs_saved_gate_ok": packs_saved_gate_ok,
        "a_zero_packs_saved_ok": a_zero_ok, "b_positive_packs_saved_ok": b_pos_ok,
        "a_arms_packs_saved": [rows[i].get("iq_m16_v2_packs_saved") for i in (0, 3)],
        "b_arms_packs_saved": [rows[i].get("iq_m16_v2_packs_saved") for i in (1, 2)],
        "a_arms_v2_dispatches": [rows[i].get("iq_m16_v2_dispatches") for i in (0, 3)],
        "b_arms_v2_dispatches": [rows[i].get("iq_m16_v2_dispatches") for i in (1, 2)],
        "repeatability_ok": repeatability_ok,
        "repeat_a0_a1_ok": rep_a_ok, "repeat_a0_a1_errors": rep_a_errs,
        "repeat_b0_b1_ok": rep_b_ok, "repeat_b0_b1_errors": rep_b_errs,
        "sha_exact": sha_exact_ok, "sha_exact_errors": sha_errs,
        "quality_ok": quality_ok,
        "quality_vs_control": {"pass": quality_ok, "warnings": q_warnings, "pairs": pairs},
        "vram_check": vr, "vram_resolution_gib": VRAM_LOG_RESOLUTION_GIB,
        "prof_qkv_gate_ms_delta": qkv_ms_delta,
        "prof_qkv_gate_launch_check": qkv_launch_check,
        "prof_ok": prof_ok,
        "prof_summary": {
            tag: {"gate_ok": pr["gate_ok"], "iq_m16_v2_packs_saved": pr.get("iq_m16_v2_packs_saved"),
                  "iq_m16_v2_dispatches": pr.get("iq_m16_v2_dispatches"),
                  "qkv_gate": (pr.get("prof_buckets") or {}).get(PROF_QKV_GATE_BUCKET),
                  "wall_ms_per_step": (pr.get("prof") or {}).get("wall_ms_per_step")}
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
        "B70_MUSE_IQ_M16_V2": "1", "B70_MUSE_IQ_M16_V2_STATS": "1",
        "B70_MUSE_Q8P_NARROW_WK": "13",
        "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0",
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
            expected_iq_m16_v2=1, expected_iq_m16_v2_dispatches="zero", expected_iq_m16_v2_packs_saved="zero",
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
            expected_iq_m16_v2=1, expected_iq_m16_v2_dispatches="zero", expected_iq_m16_v2_packs_saved="zero",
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
    v2_zero_ok = all(r.get("iq_m16_v2_packs_saved") == 0 and r.get("iq_m16_v2_dispatches") == 0 for r in rows)
    ok = (all(r["gate_ok"] for r in rows) and disp_pos_all and fp4_zero_ok and v2_zero_ok and non_regression_ok and vram_ok
          and rb_ok and b_rep_ok and cross_bit_exact_ok and all(pr["gate_ok"] for pr in prof_runs.values()))
    return {
        "pass": bool(ok),
        "arithmetic": "balanced_abba(gemm_v2_0 vs gemm_v2_1 non-regression sanity vs Wave-2AT 2019.47 tok/s baseline >=0.99x; --kv f16; 0.0 GiB)",
        "wave2at_baseline_tok_s": base_tps,
        "mean_b_vs_wave2at_baseline_ratio": vs_w2at,
        "non_regression_ok": non_regression_ok,
        "fp4_pf_slab_dispatches_zero_ok": fp4_zero_ok,
        "iq_m16_v2_zero_ok": v2_zero_ok,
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


def run_gqa16_m16_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    """Optional Track B GQA16_M16_FAST section (only run when explicitly listed in --sections).

    Track B is optional until it reports WIRED; not in default ALL_SECTIONS.
    """
    binary = Path(args.binary)
    model = Path(args.q4_model)
    drafter = Path(args.drafter)
    ctx = GQA16_M16_CTX
    tok = tokenize_jobs_prompts(binary, model)
    p32768 = bms.unique_long(tok["prose"], GQA16_M16_PROMPT_TOKENS, GQA16_M16_PROMPT_TOKENS)
    if len(p32768) != GQA16_M16_PROMPT_TOKENS:
        raise RuntimeError(f"P32768 prompt has {len(p32768)} != {GQA16_M16_PROMPT_TOKENS} tokens")
    jobs = [("P32768", p32768, GQA16_M16_GEN)]
    ctx_errs = context_budget_errors(ctx, jobs)
    if ctx_errs:
        raise ValueError(f"gqa16_m16 context budget exceeded before launch: {'; '.join(ctx_errs)}")

    common_env = {
        **GQA16_M16_KV_ENV, "B70_MUSE_GLOBAL_KV_FP4": "0",
        "B70_MUSE_GQA16_M16_STATS": "1",
        "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0",
    }

    def _g16_disp_kw(seq_arm: str) -> dict[str, Any]:
        return {
            "expected_gqa16_m16": int(seq_arm),
            "expected_gqa16_m16_dispatches": ("positive" if seq_arm == "1" else "zero"),
        }

    rows: list[dict[str, Any]] = []
    for label, seq_arm in zip(ABBA_LABELS, ABBA_SEQ):
        r = run_serve_arm(
            binary=binary, model=model, draft=drafter, ctx=ctx, kv="q8_0", mode="balanced", cards="0",
            env_extra={**common_env, "B70_MUSE_GQA16_M16_FAST": seq_arm},
            extra_args=["--temp", "0", "--spec", "15"], jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"gqa16_m16_abba_{label}_fast_{seq_arm}.log", timeout_s=args.timeout,
            allow_early_eos_jobs={"P32768"}, expected_banner=None, expected_dispatches=None,
            expected_dispatch_records=len(jobs), expected_fp4_pf_slab=1,
            expected_fp4_pf_slab_dispatches="zero", expected_fp4_global_fmt="off",
            **_g16_disp_kw(seq_arm))
        r["abba_label"] = label
        r["gqa16_m16_fast"] = int(seq_arm)
        rows.append(r)
        print(f"[gqa16_m16] {label} GQA16_M16_FAST={seq_arm} gate_ok={r['gate_ok']} "
              f"g16_disp={r.get('gqa16_m16_dispatches')} "
              f"dec_tok_s={(r['jobs'].get('P32768') or {}).get('decode_tok_s')} vram={r.get('vram_gib')}", flush=True)

    dec_vals = [(r["jobs"].get("P32768") or {}).get("decode_tok_s") for r in rows]
    summary = _abba_or_none(dec_vals)
    mean_a, mean_b = summary["mean_a"], summary["mean_b"]
    speed_ok = bool(mean_a is not None and mean_b is not None and mean_b > mean_a)

    def _g16_ok_row(r: dict[str, Any], positive: bool) -> bool:
        vals = r.get("gqa16_m16_dispatches_all")
        scalar = r.get("gqa16_m16_dispatches")
        want_banner = 1 if positive else 0
        return bool(
            isinstance(vals, list) and len(vals) == len(jobs)
            and all(isinstance(x, int) and not isinstance(x, bool) and (x > 0 if positive else x == 0) for x in vals)
            and isinstance(scalar, int) and not isinstance(scalar, bool) and (scalar > 0 if positive else scalar == 0)
            and (r.get("banner_gqa16_m16") or {}).get("gqa16_m16_fast") == want_banner
        )

    g16_disp_ok = bool(
        all(_g16_ok_row(rows[i], False) for i in (0, 3))
        and all(_g16_ok_row(rows[i], True) for i in (1, 2))
    )
    vr = _mean_vram([rows[0], rows[3]], [rows[1], rows[2]])
    vram_ok = bool(vr["ok"] and vr["delta_gib"] == 0.0 and vr["vram_resolution_gib"] == VRAM_LOG_RESOLUTION_GIB)

    texts: dict[int, str] = {}
    for ri, r in enumerate(rows):
        j = r["jobs"].get("P32768") or {}
        ids = j.get("gen_ids") or []
        texts[ri] = (bms.decode_tokens(str(binary), str(model), ids, make_clean_env(),
                                      eos=bool(j.get("eos", False))) if ids else "")
    pairs: dict[str, Any] = {}
    q_warnings: list[str] = []
    for ia, ib, pname in ((0, 1, "A0_vs_B0"), (0, 2, "A0_vs_B1"), (3, 1, "A1_vs_B0"), (3, 2, "A1_vs_B1")):
        ja, jb = rows[ia]["jobs"].get("P32768") or {}, rows[ib]["jobs"].get("P32768") or {}
        c = compare_quality_outputs(ja, texts[ia], jb, texts[ib],
                                    label_a=f"GQA16_M16_FAST=0_{ABBA_LABELS[ia]}",
                                    label_b=f"GQA16_M16_FAST=1_{ABBA_LABELS[ib]}")
        pairs[pname] = c
        if c["warning"]:
            q_warnings.append(f"P32768 {pname}: {c['warning']}")
    quality_ok = bool(pairs) and all(p["pass"] for p in pairs.values())
    for wmsg in q_warnings:
        print(f"[gqa16_m16] WARNING {wmsg}", flush=True)

    # Stdin-serve B70_PROF=1 (tokens over stdin avoids MAX_ARG_STRLEN E2BIG on P32768 CSV).
    prof_runs: dict[str, Any] = {}
    for tag, fast in (("fast_0", "0"), ("fast_1", "1")):
        prof_log_path = log_dir / f"gqa16_m16_prof_{tag}.stderr.log"
        pr = run_serve_arm(
            binary=binary, model=model, draft=drafter, mode="balanced", ctx=ctx, kv="q8_0", cards="0",
            env_extra={**common_env, "B70_MUSE_GQA16_M16_FAST": fast, "B70_PROF": "1"},
            extra_args=["--temp", "0", "--spec", "15"],
            jobs=[("P32768", p32768, GQA16_M16_GEN)], campaign_cursor=args.cursor,
            log_path=prof_log_path, timeout_s=args.timeout, allow_early_eos_jobs={"P32768"},
            expected_banner=None, expected_dispatches=None,
            expected_dispatch_records=1, expected_fp4_pf_slab=1,
            expected_fp4_pf_slab_dispatches="zero", expected_fp4_global_fmt="off",
            **_g16_disp_kw(fast))
        prof_log_txt = (prof_log_path.read_text(encoding="utf-8", errors="replace")
                        if prof_log_path.exists() else "")
        prof = parse_prof_report(prof_log_txt, "muse_prefill")
        prof_buckets = summarize_prof_buckets(prof, PROF_ATTN_BUCKETS)
        pr["prof_tag"] = "muse_prefill"
        pr["prof_required"] = True
        pr["prof_found"] = prof["found"]
        pr["prof"] = {k: v for k, v in prof.items() if k != "buckets"}
        pr["prof_buckets"] = prof_buckets
        prof_errs = list(pr.get("gate_errors") or [])
        if not prof.get("found"):
            prof_errs.append("B70_PROF:muse_prefill report missing from serve log")
        else:
            steps = prof.get("steps")
            if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
                prof_errs.append(f"prof steps={steps!r} must be positive int")
        attn_b = prof_buckets.get(PROF_ATTN_BUCKET)
        if attn_b is None or not (
                isinstance(attn_b.get("ms_per_step"), (int, float)) and not isinstance(attn_b.get("ms_per_step"), bool)
                and math.isfinite(attn_b["ms_per_step"]) and attn_b["ms_per_step"] > 0):
            prof_errs.append("B70_PROF:muse_prefill attention bucket missing or non-positive ms/step")
        pr["gate_errors"] = prof_errs
        pr["gate_ok"] = bool(pr.get("gate_ok")) and not prof_errs
        prof_runs[tag] = pr
        print(f"[gqa16_m16] PROF {tag} gate_ok={pr['gate_ok']} g16_disp={pr.get('gqa16_m16_dispatches')} "
              f"attn_ms={((pr.get('prof_buckets') or {}).get(PROF_ATTN_BUCKET) or {}).get('ms_per_step')}", flush=True)

    prof_attn_delta = _prof_bucket_ms_delta(prof_runs["fast_0"].get("prof_buckets") or {},
                                            prof_runs["fast_1"].get("prof_buckets") or {}, PROF_ATTN_BUCKET)
    prof_g16_disp_ok = all(
        _g16_ok_row(pr, tag == "fast_1") for tag, pr in prof_runs.items()
    )
    prof_ok = bool(all(bool(pr.get("gate_ok")) for pr in prof_runs.values()) and prof_g16_disp_ok
                   and prof_attn_delta["ms_per_step_0"] is not None and prof_attn_delta["ms_per_step_1"] is not None)

    ok = bool(all(r["gate_ok"] for r in rows) and g16_disp_ok and vram_ok and speed_ok and quality_ok and prof_ok)
    return {
        "pass": ok,
        "label": "q8_0-hybrid-kv-gqa16-m16",
        "kv": "q8_0", "mode": "balanced", "ctx": ctx, "gen": GQA16_M16_GEN, "spec": 15,
        "env_kv": {**GQA16_M16_KV_ENV, "B70_MUSE_GLOBAL_KV_FP4": "0"},
        "arithmetic": "df2_balanced_q8_0_hybrid_kv_abba(gqa16_m16_fast_0 vs gqa16_m16_fast_1, P32768 decode tok/s, ctx 65536, gen 64)",
        "abba_order": list(ABBA_SEQ), "abba_labels": list(ABBA_LABELS),
        "summary": summary, "speedup": summary.get("speedup"), "gain_pct": summary.get("gain_pct"),
        "mean_decode_tok_s_a0_b0_b1_a1": dec_vals,
        "speed_gate_mean_b_gt_a": speed_ok,
        "gqa16_m16_dispatch_gate_ok": g16_disp_ok,
        "a_arms_gqa16_m16_dispatches": [rows[i].get("gqa16_m16_dispatches") for i in (0, 3)],
        "b_arms_gqa16_m16_dispatches": [rows[i].get("gqa16_m16_dispatches") for i in (1, 2)],
        "quality_vs_control": {"pass": quality_ok, "warnings": q_warnings, "pairs": pairs},
        "vram_check": vr, "vram_resolution_gib": VRAM_LOG_RESOLUTION_GIB,
        "prof_attention_ms_delta": prof_attn_delta,
        "prof_gqa16_m16_dispatch_gate_ok": prof_g16_disp_ok,
        "prof_ok": prof_ok,
        "prof_summary": {
            tag: {"gate_ok": pr["gate_ok"], "gqa16_m16_dispatches": pr.get("gqa16_m16_dispatches"),
                  "attention_ms_per_step": ((pr.get("prof_buckets") or {}).get(PROF_ATTN_BUCKET) or {}).get("ms_per_step"),
                  "wall_ms_per_step": (pr.get("prof") or {}).get("wall_ms_per_step")}
            for tag, pr in prof_runs.items()
        },
        "prof_runs": {tag: strip_jobs(pr) for tag, pr in prof_runs.items()},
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
    niah_jobs = [("niah", niah_ids, 256)]
    ctx_errs = context_budget_errors(args.ctx, jobs_a + niah_jobs)
    if ctx_errs:
        raise ValueError(f"quality context budget exceeded before launch: {'; '.join(ctx_errs)}")

    early_eos = set(QUALITY_PROMPT_KEYS)
    arm_cfgs = [
        ("legacy_off", {"B70_MUSE_FP4_PF_SLAB": "0", "B70_MUSE_IQ_M16_V2": "0", "B70_MUSE_IQ_M16_FAST": "0",
                        "B70_MUSE_IQ_STRIP_GEMM_V2": "0"}, 0, 0, 0, 0),
        ("defaults", {"B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_IQ_M16_V2": "1", "B70_MUSE_IQ_M16_FAST": "1",
                      "B70_MUSE_IQ_STRIP_GEMM_V2": "1"}, 1, 1, 1, 1),
    ]
    common_env = {
        "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
        "B70_MUSE_IQ_M16_V2_STATS": "1",
        "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
        "B70_MUSE_Q8P_NARROW_WK": "13", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0",
    }

    arms: dict[str, dict[str, Any]] = {}
    for tag, env, m16_v, gv_v, slab_v, v2_v in arm_cfgs:
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, **env}, extra_args=["--temp", "0"], jobs=jobs_a, campaign_cursor=args.cursor,
            log_path=log_dir / f"quality_{tag}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1, expected_dispatches="positive", allow_early_eos_jobs=early_eos,
            expected_dispatch_records=len(jobs_a), expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
            expected_iq_m16_fast=m16_v, expected_gemm_v2=gv_v,
            expected_iq_m16_v2=v2_v, expected_iq_m16_v2_dispatches="zero", expected_iq_m16_v2_packs_saved="zero",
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
    for tag, env, m16_v, gv_v, slab_v, v2_v in arm_cfgs:
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, **env}, extra_args=["--temp", "0"], jobs=niah_jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"niah_{tag}.log", timeout_s=args.timeout,
            expected_banner=BANNER_CHAIN_1, expected_dispatches="positive", allow_early_eos_jobs={"niah"},
            expected_dispatch_records=len(niah_jobs), expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
            expected_iq_m16_fast=m16_v, expected_gemm_v2=gv_v,
            expected_iq_m16_v2=v2_v, expected_iq_m16_v2_dispatches="zero", expected_iq_m16_v2_packs_saved="zero",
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
        "arithmetic": "balanced_greedy_temp0 --kv f16 (legacy (IQ_M16_V2=0, IQ_M16_FAST=0, GEMM_V2=0, FP4_PF_SLAB=0) vs Wave-2AV defaults (1,1,1,1); fp4_pf_slab and iq_m16_v2 counters==0; divergence warned, degeneracy/NIAH gen=256 hard-gated)",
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
    for tag, v2 in (("iq_m16_v2_0", "0"), ("iq_m16_v2_1", "1")):
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="lossless", cards="0",
            env_extra={"B70_MUSE_IQ_M16_V2": v2, "B70_MUSE_IQ_M16_V2_STATS": "1",
                       "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0",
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
            expected_iq_m16_v2=int(v2), expected_iq_m16_v2_dispatches="zero",
            expected_iq_m16_v2_packs_saved="zero",
            expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
            expected_fp4_global_fmt="off")
        arms[tag] = r
    a0, a1 = arms["iq_m16_v2_0"], arms["iq_m16_v2_1"]
    p_ok, p_errs = check_token_parity(a0["jobs"], a1["jobs"])
    gates_ok = bool(a0["gate_ok"] and a1["gate_ok"])
    active_vals = [(a.get("banner_iq") or {}).get("active") for a in arms.values()]
    disp_vals = [a.get("iq_strip_dispatches") for a in arms.values()]
    m16_disp_vals = [a.get("iq_m16_dispatches") for a in arms.values()]
    m16v2_disp_vals = [a.get("iq_m16_v2_dispatches") for a in arms.values()]
    m16v2_packs_vals = [a.get("iq_m16_v2_packs_saved") for a in arms.values()]
    ndisp_vals = [a.get("q8p_narrow_dispatches") for a in arms.values()]
    slab_disp_vals = [a.get("fp4_pf_slab_dispatches") for a in arms.values()]
    v2_banners = [(a.get("banner_iq_m16_v2") or {}).get("iq_m16_v2") for a in arms.values()]

    def _all_zero_per_job(key: str) -> bool:
        return all(isinstance(a.get(key), list) and len(a[key]) == len(jobs) and all(x == 0 for x in a[key])
                   for a in arms.values())

    all_counters_zero = bool(
        all(v == 0 for v in disp_vals + m16_disp_vals + m16v2_disp_vals + m16v2_packs_vals + ndisp_vals + slab_disp_vals)
        and all(_all_zero_per_job(k) for k in (
            "iq_strip_dispatches_all", "iq_m16_dispatches_all", "iq_m16_v2_dispatches_all",
            "iq_m16_v2_packs_saved_all", "q8p_narrow_dispatches_all", "fp4_pf_slab_dispatches_all"))
    )
    ok = bool(gates_ok and p_ok and all_counters_zero and v2_banners == [0, 1]
              and all(a == 0 for a in active_vals))
    res = {
        "pass": ok, "arithmetic": "exact_lossless_iq_m16_v2_0_vs_1_all_fast_counters_zero", "gates_ok": gates_ok,
        "sha256_exact_match": p_ok, "sha_exact": p_ok, "parity_errors": p_errs,
        "active_values": active_vals, "dispatches_values": disp_vals,
        "iq_strip_dispatches_values": disp_vals,
        "iq_m16_dispatches_values": m16_disp_vals,
        "iq_m16_v2_dispatches_values": m16v2_disp_vals,
        "iq_m16_v2_packs_saved_values": m16v2_packs_vals,
        "q8p_narrow_dispatches_values": ndisp_vals,
        "fp4_pf_slab_dispatches_values": slab_disp_vals,
        "iq_m16_v2_banners": v2_banners,
        "all_counters_zero": all_counters_zero,
        "sha_iq_m16_v2_0": {k: v["sha256"] for k, v in a0["jobs"].items()},
        "sha_iq_m16_v2_1": {k: v["sha256"] for k, v in a1["jobs"].items()},
        "prompt_tokens": len(ids_long),
        "runs": {tag: strip_jobs(a) for tag, a in arms.items()},
    }
    print(f"[ll_parity] pass={ok} sha_exact={p_ok} active={active_vals} strip_disp={disp_vals} "
          f"m16_disp={m16_disp_vals} v2_disp={m16v2_disp_vals} v2_packs={m16v2_packs_vals} "
          f"narrow_disp={ndisp_vals} slab_disp={slab_disp_vals}", flush=True)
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
                     "B70_MUSE_IQ_M16_V2": "1", "B70_MUSE_IQ_M16_V2_STATS": "1",
                     "B70_MUSE_IQ_STRIP_GEMM_V2": "1",
                     "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0"}
        df2_env = {"B70_MUSE_DF2_GUMBEL": "1", "B70_MUSE_IQ_STRIP_STATS": "1",
                   "B70_MUSE_Q8P_NARROW_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
                   "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_M16_FAST": "1",
                   "B70_MUSE_IQ_M16_V2": "1", "B70_MUSE_IQ_M16_V2_STATS": "1",
                   "B70_MUSE_IQ_STRIP_GEMM_V2": "1",
                   "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0"}
        plain = run_serve_arm(
            draft=None, env_extra=plain_env,
            extra_args=["--temp", "0"], jobs=jobs,
            log_path=log_dir / f"golden_plain_{qkey}.log",
            allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS),
            expected_banner=exp_banner_ll, expected_dispatches="zero",
            expected_dispatch_records=len(jobs), expected_narrow=exp_n_ud, expected_q4k=exp_q_ud,
            expected_narrow_dispatches="zero",
            expected_iq_m16_fast=1, expected_gemm_v2=1, expected_iq_m16_dispatches="zero",
            expected_iq_m16_v2=1, expected_iq_m16_v2_dispatches="zero",
            expected_iq_m16_v2_packs_saved="zero",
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
            expected_iq_m16_v2=1, expected_iq_m16_v2_dispatches="zero",
            expected_iq_m16_v2_packs_saved="zero",
            expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
            expected_fp4_global_fmt="off", **common)
        shas_ok, shas_info = compare_golden_shas(plain["jobs"], exp_golden[qkey], GOLDEN_KEYS)
        df2_sha_ok, df2_info = compare_golden_shas(df2["jobs"], {"math": exp_golden[qkey]["df2_ll_math_g128"]}, ["math"])
        df2_parity = ("math" in df2["jobs"] and "math" in plain["jobs"]
                      and df2["jobs"]["math"]["gen_ids"] == plain["jobs"]["math"]["gen_ids"][:128])

        def _all_zero(r: dict[str, Any], skey: str, akey: str, n_jobs: int) -> bool:
            vals = r.get(akey)
            return bool(r.get(skey) == 0 and isinstance(vals, list) and len(vals) == n_jobs
                        and all(x == 0 for x in vals))

        m16_zero = bool(_all_zero(plain, "iq_m16_dispatches", "iq_m16_dispatches_all", len(jobs))
                        and _all_zero(df2, "iq_m16_dispatches", "iq_m16_dispatches_all", len(df2_jobs)))
        slab_zero = bool(_all_zero(plain, "fp4_pf_slab_dispatches", "fp4_pf_slab_dispatches_all", len(jobs))
                         and _all_zero(df2, "fp4_pf_slab_dispatches", "fp4_pf_slab_dispatches_all", len(df2_jobs)))
        strip_zero = bool(_all_zero(plain, "iq_strip_dispatches", "iq_strip_dispatches_all", len(jobs))
                          and _all_zero(df2, "iq_strip_dispatches", "iq_strip_dispatches_all", len(df2_jobs)))
        narrow_zero = bool(_all_zero(plain, "q8p_narrow_dispatches", "q8p_narrow_dispatches_all", len(jobs))
                           and _all_zero(df2, "q8p_narrow_dispatches", "q8p_narrow_dispatches_all", len(df2_jobs)))
        v2_zero = bool(_all_zero(plain, "iq_m16_v2_dispatches", "iq_m16_v2_dispatches_all", len(jobs))
                       and _all_zero(df2, "iq_m16_v2_dispatches", "iq_m16_v2_dispatches_all", len(df2_jobs))
                       and _all_zero(plain, "iq_m16_v2_packs_saved", "iq_m16_v2_packs_saved_all", len(jobs))
                       and _all_zero(df2, "iq_m16_v2_packs_saved", "iq_m16_v2_packs_saved_all", len(df2_jobs)))
        all_fast_zero = bool(m16_zero and slab_zero and strip_zero and narrow_zero and v2_zero)
        ok = bool(plain["gate_ok"] and df2["gate_ok"] and shas_ok and df2_sha_ok and df2_parity and all_fast_zero)
        res["models"][qkey] = {
            "pass": ok, "shas_ok": shas_ok, "shas_info": shas_info, "df2_sha_ok": df2_sha_ok, "df2_info": df2_info,
            "df2_parity": df2_parity, "iq_m16_dispatches_zero": m16_zero,
            "fp4_pf_slab_dispatches_zero": slab_zero,
            "iq_strip_dispatches_zero": strip_zero, "q8p_narrow_dispatches_zero": narrow_zero,
            "iq_m16_v2_zero": v2_zero, "all_fast_counters_zero": all_fast_zero,
            "plain_iq_m16_dispatches": plain.get("iq_m16_dispatches"),
            "df2_iq_m16_dispatches": df2.get("iq_m16_dispatches"),
            "plain_fp4_pf_slab_dispatches": plain.get("fp4_pf_slab_dispatches"),
            "df2_fp4_pf_slab_dispatches": df2.get("fp4_pf_slab_dispatches"),
            "plain_gate_errors": plain["gate_errors"], "df2_gate_errors": df2["gate_errors"],
            "plain": strip_jobs(plain), "df2": strip_jobs(df2),
        }
        res["pass"] = res["pass"] and ok
        print(f"[golden] {qkey} pass={ok} shas_ok={shas_ok} df2_sha_ok={df2_sha_ok} "
              f"df2_parity={df2_parity} all_fast_zero={all_fast_zero}", flush=True)
    return res


def run_rollback_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    candidate_sha256 = sha256_file(binary) if binary.is_file() else None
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
    res: dict[str, Any] = {
        "pass": True,
        "arithmetic": "rollback_iq_m16_v2_0_iq_m16_fast_0_gemm_v2_0_narrow_wk_0_chain_all_0_iq_strip_q8p_0",
        "baseline_sha256": None,
        "candidate_sha256": candidate_sha256,
        "checks": {},
    }

    def _record(key: str, ok: bool, detail: dict[str, Any]) -> None:
        res["checks"][key] = {"pass": bool(ok), **detail}
        res["pass"] = bool(res["pass"] and ok)

    # 1. B70_MUSE_IQ_M16_V2=0 rollback on GSQ DF2 Balanced (--draft --spec 15 --kv f16), matched local reference.
    v2_0_env = {"B70_MUSE_IQ_M16_V2": "0", "B70_MUSE_IQ_M16_V2_STATS": "1",
                "B70_MUSE_IQ_M16_FAST": "1", "B70_MUSE_IQ_M16_STATS": "1",
                "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_STRIP_Q8P": "1",
                "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_Q8P_NARROW_WK": "13",
                "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0"}
    v2_0_kw = dict(
        binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=v2_0_env, extra_args=["--temp", "0", "--spec", "15"], jobs=m16_jobs,
        campaign_cursor=args.cursor, timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="zero", expected_dispatch_records=len(m16_jobs),
        expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
        expected_iq_m16_fast=1, expected_iq_m16_dispatches="positive", expected_gemm_v2=1,
        expected_iq_m16_v2=0, expected_iq_m16_v2_dispatches="zero", expected_iq_m16_v2_packs_saved="zero",
        expected_fp4_pf_slab=1, expected_fp4_pf_slab_dispatches="zero",
        expected_fp4_global_fmt="off",
    )
    # Rollback keeps v2=1 vs v2=0 (and v2=0 repeatability) checks intact; when --baseline-binary is supplied,
    # ALSO compare v2=0 rollback tokens against the pre-change baseline binary (fail-closed on mismatch).
    baseline_bin = getattr(args, "baseline_binary", None) or getattr(args, "baseline_bin", None)
    baseline_bin_sha = getattr(args, "baseline_sha256", None) or getattr(args, "baseline_binary_sha256", None)
    baseline_sha256: str | None = None
    v2_0_ref = run_serve_arm(log_path=log_dir / "rollback_iq_m16_v2_0_ref.log", **v2_0_kw)
    v2_0 = run_serve_arm(log_path=log_dir / "rollback_iq_m16_v2_0.log", **v2_0_kw)
    v2_par, v2_errs = check_token_parity(v2_0["jobs"], v2_0_ref["jobs"])
    v2_recs_ok = bool(
        v2_0.get("iq_m16_v2_packs_saved_all") == [0] * len(m16_jobs)
        and v2_0.get("iq_m16_v2_dispatches_all") == [0] * len(m16_jobs)
        and v2_0_ref.get("iq_m16_v2_packs_saved_all") == [0] * len(m16_jobs)
    )
    v2_base_ok = True
    v2_base_par: bool | None = None
    v2_base_errs: list[str] = []
    v2_base_run: dict[str, Any] | None = None
    baseline_sha_ok = True
    if baseline_bin is not None:
        bpath = Path(baseline_bin)
        baseline_sha256 = sha256_file(bpath) if bpath.is_file() else None
        res["baseline_sha256"] = baseline_sha256
        if baseline_sha256 is None:
            baseline_sha_ok = False
            v2_base_ok = False
            v2_base_errs.append(f"baseline binary missing or unreadable: {bpath}")
        elif baseline_bin_sha is not None and baseline_sha256 != baseline_bin_sha:
            baseline_sha_ok = False
            v2_base_ok = False
            v2_base_errs.append(f"baseline binary SHA-256 mismatch vs pinned {baseline_bin_sha}")
        if baseline_sha256 is not None and candidate_sha256 is not None and baseline_sha256 == candidate_sha256:
            baseline_sha_ok = False
            v2_base_ok = False
            v2_base_errs.append(
                f"baseline binary SHA-256 {baseline_sha256} is identical to candidate binary SHA-256 "
                "(refusing cross-binary self-certification)")
        base_kw = dict(
            v2_0_kw, binary=bpath,
            expected_iq_m16_v2=None, expected_iq_m16_v2_dispatches=None, expected_iq_m16_v2_packs_saved=None,
        )
        v2_0_base = run_serve_arm(log_path=log_dir / "rollback_iq_m16_v2_0_baseline_bin.log", **base_kw)
        v2_base_par, b_errs = check_token_parity(v2_0["jobs"], v2_0_base["jobs"])
        v2_base_ok = bool(v2_base_ok and baseline_sha_ok and v2_0_base.get("gate_ok") and v2_base_par)
        v2_base_errs.extend(b_errs)
        if not v2_0_base.get("gate_ok"):
            v2_base_errs.extend(f"baseline arm gate: {e}" for e in (v2_0_base.get("gate_errors") or []))
        v2_base_run = strip_jobs(v2_0_base)
    _record("iq_m16_v2_0_rollback", bool(v2_0["gate_ok"] and v2_0_ref["gate_ok"] and v2_par and v2_recs_ok
                                        and v2_base_ok and baseline_sha_ok
                                        and v2_0.get("iq_m16_v2_packs_saved") == 0
                                        and v2_0.get("iq_m16_v2_dispatches") == 0
                                        and (v2_0.get("banner_iq_m16_v2") or {}).get("iq_m16_v2") == 0), {
        "iq_m16_v2": (v2_0.get("banner_iq_m16_v2") or {}).get("iq_m16_v2"),
        "iq_m16_v2_dispatches": v2_0.get("iq_m16_v2_dispatches"),
        "iq_m16_v2_packs_saved": v2_0.get("iq_m16_v2_packs_saved"),
        "v2_0_records_ok": v2_recs_ok, "parity_vs_ref": v2_par, "parity_errors": v2_errs,
        "ref_source": "matched_local_iq_m16_v2_0_ref", "run": strip_jobs(v2_0), "ref": strip_jobs(v2_0_ref),
        "baseline_binary": (str(baseline_bin) if baseline_bin is not None else None),
        "baseline_sha256": baseline_sha256, "candidate_sha256": candidate_sha256,
        "parity_vs_baseline_binary": v2_base_par, "baseline_parity_ok": bool(v2_base_ok),
        "baseline_parity_errors": v2_base_errs, "baseline_sha_ok": bool(baseline_sha_ok),
        "baseline_ref_note": ("compared v2=0 rollback tokens against --baseline-binary" if baseline_bin is not None
                              else "matched local v2=0 same-binary ref; pass --baseline-binary for cross-binary v2=0 parity"),
        **({"baseline_run": v2_base_run} if v2_base_run is not None else {}),
    })

    # 2. B70_MUSE_IQ_M16_FAST=0 rollback (DF2 Balanced, matched local reference).
    m16_0_env = {"B70_MUSE_IQ_M16_FAST": "0", "B70_MUSE_IQ_M16_STATS": "1",
                 "B70_MUSE_IQ_M16_V2": "1", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_STRIP_Q8P": "1",
                 "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1",
                 "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_Q8P_NARROW_WK": "13",
                 "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0"}
    m16_kw = dict(
        binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=m16_0_env, extra_args=["--temp", "0", "--spec", "15"], jobs=m16_jobs,
        campaign_cursor=args.cursor, timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="zero", expected_dispatch_records=len(m16_jobs),
        expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
        expected_iq_m16_fast=0, expected_gemm_v2=1, expected_iq_m16_dispatches="zero",
        expected_iq_m16_v2=1,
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
                 "B70_MUSE_IQ_M16_V2": "1",
                 "B70_MUSE_Q8P_NARROW_WK": "13", "B70_MUSE_IQ_STRIP_GEMM_V2": "0",
                 "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0"}
    gv2_0_kw = dict(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=gv2_0_env, extra_args=["--temp", "0"], jobs=p_jobs,
        campaign_cursor=args.cursor, timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="positive", expected_dispatch_records=len(p_jobs),
        expected_narrow=GSQ_DEFAULT_NARROW, expected_q4k=GSQ_DEFAULT_Q4K,
        expected_gemm_v2=0, expected_iq_m16_fast=1, expected_iq_m16_v2=1,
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

    # 4. B70_MUSE_Q8P_NARROW_WK=0 rollback (DF2 Balanced) — per-job record count enforced on BOTH arms.
    nw0_env = {"B70_MUSE_Q8P_NARROW_WK": "0", "B70_MUSE_Q4K_RAW_DPAS": "0",
               "B70_MUSE_Q8P_NARROW_STATS": "1", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
               "B70_MUSE_IQ_M16_FAST": "1", "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_IQ_M16_V2": "1",
               "B70_MUSE_IQ_STRIP_CHAIN_ALL": "1", "B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_V2": "1",
               "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0"}
    nw0_kw = dict(
        binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=nw0_env, extra_args=["--temp", "0", "--spec", "15"], jobs=df2_jobs,
        campaign_cursor=args.cursor, timeout_s=args.timeout,
        expected_banner=BANNER_CHAIN_1, expected_dispatches="zero",
        expected_narrow=narrow_banner(0, 0, 0), expected_q4k=GSQ_DEFAULT_Q4K,
        expected_narrow_dispatches="zero",
        expected_iq_m16_fast=1, expected_gemm_v2=1, expected_iq_m16_v2=1,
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
               "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_IQ_M16_FAST": "1", "B70_MUSE_IQ_M16_V2": "1",
               "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0"}
    ca0_kw = dict(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=ca0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
        timeout_s=args.timeout, expected_banner=BANNER_CHAIN_0, expected_dispatches="positive",
        expected_dispatch_records=len(p_jobs), expected_iq_m16_fast=1, expected_gemm_v2=1,
        expected_iq_m16_v2=1,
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
                "B70_MUSE_IQ_STRIP_GEMM_V2": "1", "B70_MUSE_IQ_M16_FAST": "1", "B70_MUSE_IQ_M16_V2": "1",
                "B70_MUSE_FP4_PF_SLAB": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_DF2_SHADOW_HEAD": "0"}
    q8p0_kw = dict(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=q8p0_env, extra_args=["--temp", "0"], jobs=p_jobs, campaign_cursor=args.cursor,
        timeout_s=args.timeout, expected_banner=BANNER_Q8P_0, expected_dispatches="zero",
        expected_dispatch_records=len(p_jobs), expected_iq_m16_fast=1, expected_gemm_v2=1,
        expected_iq_m16_v2=1,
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


def run_shadow_head_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    """Track B2 opt-in SHADOW_HEAD ordered paired pilot section on --binary (candidate Wave-2AV binary).

    Runs one fresh server arm per mode in fixed insertion order def_ref -> sh0 (=0 default) -> sh2 (=2 opt-in
    1-bit, 64 bands, +170.3 MiB) with B70_MUSE_DF2_SHADOW_STATS=1 (NOT repeated ABBA).
    """
    binary = Path(args.binary)
    drafter = Path(args.drafter)
    common_env = {
        "B70_MUSE_DF2_SHADOW_STATS": "1",
        "B70_MUSE_DF2_GUMBEL": "1", "B70_MUSE_DF2_GUMBEL_POOL": "64",
        "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1",
        "B70_MUSE_FP4_PF_SLAB_STATS": "1", "B70_MUSE_Q8P_NARROW_STATS": "1",
    }
    greedy_args = ["--temp", "0", "--spec", "15"]
    sampled_args = ["--temp", "1.0", "--top-p", "0.95", "--top-k", "64", "--seed", "42", "--spec", "15"]
    specs = [
        ("gsq_balanced", Path(args.gsq_model), "IQ4_XS (GSQ-RCO-IQ3_XXS)", "balanced", ("code", "math"),
         greedy_args, False, True, False, True),
        ("gsq_lossless", Path(args.gsq_model), "IQ4_XS (GSQ-RCO-IQ3_XXS)", "lossless", ("code",),
         greedy_args, False, True, True, False),
        ("q4_balanced", Path(args.q4_model), "Q4_K-VNNI (UD-Q4_K_XL)", "balanced", ("code",),
         greedy_args, False, True, False, False),
        ("gsq_sampled", Path(args.gsq_model), "IQ4_XS (GSQ-RCO-IQ3_XXS)", "balanced", ("code",),
         sampled_args, True, False, False, False),
        ("q5_sampled", Path(args.q5_model), "Q5_K (UD-Q5_K_XL)", "balanced", ("code",),
         sampled_args, True, False, False, False),
    ]

    pids_cache: dict[tuple[str, str], list[int]] = {}

    def _pids(model: Path, kind: str) -> list[int]:
        ck_key = (str(model), kind)
        if ck_key not in pids_cache:
            pids_cache[ck_key] = long_prompt_ids(binary, model, kind, min_tokens=256)
        return pids_cache[ck_key]

    pair_jobs: dict[str, list[tuple[str, list[int], int]]] = {}
    for key, model, _ql, _mode, labels, _ea, _s, _rd, _ll, _pf in specs:
        jobs = [(k, _pids(model, k), SHADOW_HEAD_GEN) for k in labels]
        ctx_errs = context_budget_errors(args.ctx, jobs)
        if ctx_errs:
            raise ValueError(f"shadow_head {key} context budget exceeded before launch: {'; '.join(ctx_errs)}")
        pair_jobs[key] = jobs

    raw: dict[str, dict[str, Any]] = {}
    prof_rows_by_pair: dict[str, dict[str, dict[str, Any]]] = {}
    for key, model, _ql, mode, labels, extra_args, sampled, require_disp, _ll, do_prof in specs:
        jobs = pair_jobs[key]
        early_eos = set(labels)
        expected_prof_src_fmt = _ql.split()[0] if _ql else None
        pair_prof_rows: dict[str, Any] = {}
        prof_rows_by_pair[key] = pair_prof_rows
        arm_envs = {
            "def_ref": {**common_env},
            "sh0": {**common_env, "B70_MUSE_DF2_SHADOW_HEAD": "0"},
            "sh2": {**common_env, "B70_MUSE_DF2_SHADOW_HEAD": "2"},
        }
        rows_for_pair: dict[str, Any] = {}
        for arm_name, env in arm_envs.items():
            is_sh2 = arm_name == "sh2"
            is_off = not is_sh2
            r = run_serve_arm(
                binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode=mode, cards="0",
                env_extra=env, extra_args=list(extra_args), jobs=jobs,
                campaign_cursor=args.cursor, log_path=log_dir / f"shadow_head_{key}_{arm_name}.log",
                timeout_s=args.timeout, allow_early_eos_jobs=early_eos,
                expected_banner=None, expected_dispatches=None,
                expected_gumbel_flag="1", expected_fp4_global_fmt="off",
                expected_dispatch_records=len(jobs),
                expected_shadow_banner=(True if is_sh2 else False),
                expected_shadow_dispatches=("zero" if is_off else ("positive" if require_disp else None)),
                expected_shadow_pool_dispatches=("positive" if (is_sh2 and sampled) else "zero"),
            )
            rows_for_pair[arm_name] = r
            print(f"[shadow_head] {key} {arm_name} gate_ok={r['gate_ok']} "
                  f"tok/s={ {k: (r['jobs'].get(k) or {}).get('decode_tok_s') for k in labels} } "
                  f"disp={r.get('df2_shadow_dispatches')} pool={r.get('df2_shadow_pool_dispatches')} "
                  f"vram={r.get('vram_gib')}", flush=True)
        raw[key] = rows_for_pair

        if do_prof:
            code_jobs = [("code", _pids(model, "code"), SHADOW_HEAD_GEN)]
            for tag_v, sh_v in (("sh0_prof", "0"), ("sh2_prof", "2")):
                prof_lp = log_dir / f"shadow_head_{key}_{tag_v}.log"
                pr = run_serve_arm(
                    binary=binary, model=model, draft=drafter, ctx=args.ctx, kv="f16", mode=mode, cards="0",
                    env_extra={**common_env, "B70_PROF": "1", "B70_MUSE_DF2_SHADOW_HEAD": sh_v},
                    extra_args=list(extra_args), jobs=code_jobs,
                    campaign_cursor=args.cursor, log_path=prof_lp,
                    timeout_s=args.timeout, allow_early_eos_jobs={"code"},
                    expected_banner=None, expected_dispatches=None,
                    expected_gumbel_flag="1", expected_fp4_global_fmt="off",
                    expected_dispatch_records=len(code_jobs),
                    expected_shadow_banner=(sh_v == "2"),
                    expected_shadow_dispatches=("positive" if sh_v == "2" else "zero"),
                    expected_shadow_pool_dispatches=("positive" if (sh_v == "2" and sampled) else "zero"))
                ptxt = (prof_lp.read_text(encoding="utf-8", errors="replace")
                        if prof_lp.exists() else "")
                prof = parse_prof_report(ptxt, SHADOW_PROF_TAG)
                pb = summarize_prof_buckets(prof, SHADOW_PROF_BUCKETS)
                dh = pb.get(SHADOW_PROF_BUCKET) or {}
                p_errs = list(pr.get("gate_errors") or [])
                if sh_v == "2":
                    # Profiling arms must emit the exact same 1-bit shadow head banner + source format as sh2.
                    bp = pr.get("banner_df2_shadow")
                    if not isinstance(bp, dict) or bp.get("present") is not True:
                        p_errs.append(f"{tag_v} banner_df2_shadow missing or present is not True")
                    else:
                        if bp.get("bit_depth") != 1 or bp.get("kind") != "1-bit":
                            p_errs.append(
                                f"{tag_v} banner bit depth {bp.get('kind')!r}/{bp.get('bit_depth')!r} "
                                "!= expected '1-bit'/1")
                        if expected_prof_src_fmt is not None and bp.get("src_fmt") != expected_prof_src_fmt:
                            p_errs.append(
                                f"{tag_v} banner head source format {bp.get('src_fmt')!r} "
                                f"!= expected {expected_prof_src_fmt!r}")
                if not prof.get("found"):
                    p_errs.append(f"B70_PROF:{SHADOW_PROF_TAG} report missing from serve log")
                if not _is_pos_finite(dh.get("ms_per_step")):
                    p_errs.append(f"df2_head prof bucket ms/step missing or non-positive: {dh!r}")
                pr["prof_buckets"] = pb
                pr["prof_wall_ms_per_step"] = prof.get("wall_ms_per_step")
                pr["df2_head_ms_per_step"] = (float(dh["ms_per_step"]) if _is_pos_finite(dh.get("ms_per_step")) else None)
                pr["gate_errors"] = p_errs
                pr["gate_ok"] = bool(pr.get("gate_ok")) and not p_errs
                pair_prof_rows[tag_v] = pr
                print(f"[shadow_head] PROF {tag_v} gate_ok={pr['gate_ok']} df2_head_ms={pr['df2_head_ms_per_step']}", flush=True)

    j_hits: list[str] = []
    j_ok = True
    try:
        j_hits = journal_faults_since_or_raise(args.cursor)
    except Exception as exc:  # noqa: BLE001
        j_ok = False
    tot_f, faults_ok = combine_fault_totals(
        len(j_hits) if j_ok else -1, int(_FAULT_STATS["stderr_faults"]), journal_ok=j_ok)

    pairs_out: dict[str, Any] = {}
    for key, model, qlabel, mode, labels, extra_args, sampled, require_disp, ll_parity, do_prof in specs:
        rmap = raw[key]
        pair_prof_rows = prof_rows_by_pair.get(key, {})
        d_ref, s0, s2 = rmap["def_ref"], rmap["sh0"], rmap["sh2"]
        dh0 = pair_prof_rows.get("sh0_prof", {}).get("df2_head_ms_per_step") if do_prof else None
        dh2 = pair_prof_rows.get("sh2_prof", {}).get("df2_head_ms_per_step") if do_prof else None
        src_fmt = qlabel.split()[0] if qlabel else None
        g = evaluate_shadow_pair_gate(
            s0, s2, sampled=sampled, require_dispatches=require_disp,
            require_lossless_parity=ll_parity, vram_ref_row=d_ref,
            df2_head_ms_sh0=dh0, df2_head_ms_sh2=dh2, require_df2_head_prof=do_prof,
            total_new_gpu_faults=tot_f, allow_early_eos_jobs=set(labels),
            expected_dispatch_records=len(pair_jobs[key]),
            sh2_bit_depth=1, expected_src_fmt=src_fmt)
        if do_prof and not all(pr.get("gate_ok") for pr in pair_prof_rows.values()):
            g["pass"] = False
            g["errors"].append("one or both B70_PROF=1 df2_head profiling arms failed gate")

        def _arm_info(r: dict[str, Any]) -> dict[str, Any]:
            tps_job = {k: (r["jobs"].get(k) or {}).get("decode_tok_s") for k in labels}
            dec_ms_job = {k: (r["jobs"].get(k) or {}).get("decode_ms") for k in labels}
            gen_job = {
                k: ((r["jobs"].get(k) or {}).get("gen_tokens")
                    if isinstance((r["jobs"].get(k) or {}).get("gen_tokens"), int)
                    else (len((r["jobs"].get(k) or {}).get("tokens") or [])
                          if isinstance((r["jobs"].get(k) or {}).get("tokens"), list) else None))
                for k in labels
            }
            return {
                "tok_s_per_job": tps_job, "decode_ms_per_job": dec_ms_job,
                "gen_tokens_per_job": gen_job,
                "mean_tok_s": _mean_job_metric(r["jobs"], labels, "decode_tok_s"),
                "vram_gib": r.get("vram_gib"), "gate_ok": r.get("gate_ok"),
                "dispatches": r.get("df2_shadow_dispatches"),
                "pool_dispatches": r.get("df2_shadow_pool_dispatches"),
                "banner_present": r.get("df2_shadow_banner_present"),
                "banner": r.get("banner_df2_shadow"),
                "spec_stats": r.get("df2_spec_stats"),
                "sha256": {k: (r["jobs"].get(k) or {}).get("sha256") for k in labels},
                "gate_errors": r.get("gate_errors") or [],
            }

        a0, a2 = _arm_info(s0), _arm_info(s2)
        m0, m2 = a0["mean_tok_s"], a2["mean_tok_s"]
        e2e_speedup = round(m2 / m0, 6) if (_is_pos_finite(m0) and _is_pos_finite(m2)) else None
        len_timing = summarize_length_aware_timing(s0.get("jobs") or {}, s2.get("jobs") or {}, labels, gen_cap=SHADOW_HEAD_GEN)
        pairs_out[key] = {
            **g,
            "model": str(model), "quant_head": qlabel, "mode": mode, "sampled": sampled,
            "extra_args": list(extra_args), "kv": "f16", "gen": SHADOW_HEAD_GEN,
            "allow_early_eos": True, "arm_sequence": ["def_ref", "sh0", "sh2"],
            "design": "ordered_paired_pilot", "is_abba": False,
            "prompt_tokens": {k: len(pair_jobs[key][i][1]) for i, k in enumerate(labels)},
            "sh0": a0, "sh2": a2,
            "e2e_tok_s_sh0": m0, "e2e_tok_s_sh2": m2, "e2e_speedup_sh2_vs_sh0": e2e_speedup,
            "timing_length_aware": len_timing,
            "prof_runs": ({t: strip_jobs(pr) for t, pr in pair_prof_rows.items()} if do_prof else {}),
            "runs": {k: strip_jobs(v) for k, v in rmap.items()},
        }
        print(f"[shadow_head] PAIR {key} pass={g['pass']} e2e tok/s sh0={m0} -> sh2={m2} (speedup={e2e_speedup}) "
              f"df2_head={g['df2_head']} disp sh0={g['sh0_dispatches']} sh2={g['sh2_dispatches']} "
              f"pool sh0={g['sh0_pool_dispatches']} sh2={g['sh2_pool_dispatches']} "
              f"dVRAM sh0={g['vram_sh0_vs_default']['delta_gib']} sh2={g['vram_sh2_vs_sh0']['delta_gib']} "
              f"TOTAL_NEW_GPU_FAULTS={tot_f}", flush=True)

    all_pairs_ok = all(p["pass"] for p in pairs_out.values())
    ok_all = bool(all_pairs_ok and faults_ok and tot_f == 0)
    arm_seq = ["def_ref", "sh0", "sh2"]
    seq_meta = classify_arm_sequence(arm_seq)
    section_label = "Track B2 Opt-In Ordered Paired Pilot (def_ref -> sh0 -> sh2)"
    label_ok, label_errs = validate_experiment_label(section_label, arm_seq)
    if not label_ok:
        raise AssertionError(f"shadow_head section label violated sequence guard: {label_errs}")
    return {
        "pass": ok_all,
        "design": seq_meta["design"],
        "is_abba": seq_meta["is_abba"],
        "arm_sequence": arm_seq,
        "prof_arm_sequence": ["sh0_prof", "sh2_prof"],
        "section_label": section_label,
        "allow_early_eos": True,
        "prompt_min_tokens": 256,
        "arithmetic": "df2_shadow_head_sh0(=0 default) vs opt-in sh2(=2 1-bit, 64 bands, +170.3 MiB) ordered paired pilot on --binary; SHADOW_STATS=1; fp4_global_fmt=off",
        "kv": "f16", "gen": SHADOW_HEAD_GEN,
        "default_vram_tol_gib": SHADOW_DEFAULT_VRAM_TOL_GIB, "opt_in_vram_tol_gib": SHADOW_OPT_IN_VRAM_TOL_GIB,
        "total_new_gpu_faults": tot_f, "journal_faults": (len(j_hits) if j_ok else None),
        "cumulative_stderr_faults": int(_FAULT_STATS["stderr_faults"]), "faults_ok": bool(faults_ok and tot_f == 0),
        "all_pairs_ok": all_pairs_ok, "pairs": pairs_out,
    }


def render_summary_md(r: dict[str, Any]) -> str:
    lines = [
        "# Wave-2AV Track A IQ m16 v2 (+ optional Track B GQA16 M16 fast) ABBA, quality/NIAH, lossless parity & rollback receipt", "",
        f"- Binary: `{r.get('binary')}` (SHA-256 `{r.get('binary_sha256')}`)",
        f"- Total new GPU faults: `{r.get('total_new_gpu_faults')}` (journal={r.get('journal_faults')}, stderr={r.get('stderr_faults')})",
        f"- PASS: `{r.get('pass')}` (overall_ok=`{r.get('overall_ok')}`)", "",
        "| Section | Pass | Headline |", "|---|---|---|",
    ]
    for name, sec in r.get("sections", {}).items():
        detail = ""
        if name == "iq_m16_v2":
            s = sec.get("summary") or {}
            detail = (f"decode {s.get('mean_a')} -> {s.get('mean_b')} tok/s ({s.get('speedup')}x), "
                      f"packs_saved A={sec.get('a_arms_packs_saved')} B={sec.get('b_arms_packs_saved')}, "
                      f"sha_exact={sec.get('sha_exact')}, repeatability_ok={sec.get('repeatability_ok')}, "
                      f"qkv_launch_check={(sec.get('prof_qkv_gate_launch_check') or {}).get('non_increasing_ok')}")
        elif name == "iq_prefill":
            s = sec.get("summary") or {}
            detail = (f"prefill mean_b={s.get('mean_b')} tok/s vs W2AT {sec.get('wave2at_baseline_tok_s')} "
                      f"(ratio {sec.get('mean_b_vs_wave2at_baseline_ratio')}), non_regression_ok={sec.get('non_regression_ok')}, "
                      f"fp4_slab_disp={sec.get('fp4_pf_slab_dispatches_values')}")
        elif name == "gqa16_m16":
            s = sec.get("summary") or {}
            detail = (f"decode {s.get('mean_a')} -> {s.get('mean_b')} tok/s ({s.get('speedup')}x), "
                      f"g16_disp A={sec.get('a_arms_gqa16_m16_dispatches')} B={sec.get('b_arms_gqa16_m16_dispatches')}, "
                      f"attn_ms_delta={(sec.get('prof_attention_ms_delta') or {}).get('delta_ms')}")
        elif name == "quality":
            niah = sec.get("niah") or {}
            detail = (f"niah_pass={niah.get('pass')}, warnings={len(sec.get('warnings') or [])}, "
                      + ", ".join(f"{k}:{v.get('pass')}" for k, v in (sec.get("per_prompt") or {}).items()))
        elif name == "ll_parity":
            detail = (f"sha256_exact_match={sec.get('sha256_exact_match')}, strip_disp={sec.get('dispatches_values')}, "
                      f"v2_disp={sec.get('iq_m16_v2_dispatches_values')}, v2_packs={sec.get('iq_m16_v2_packs_saved_values')}, "
                      f"m16_disp={sec.get('iq_m16_dispatches_values')}, narrow_disp={sec.get('q8p_narrow_dispatches_values')}, "
                      f"slab_disp={sec.get('fp4_pf_slab_dispatches_values')}")
        elif name == "golden":
            detail = ", ".join(f"{k}: pass={v.get('pass')}" for k, v in (sec.get("models") or {}).items())
        elif name == "rollback":
            detail = ", ".join(f"{k}: pass={v.get('pass')}" for k, v in (sec.get("checks") or {}).items())
        elif name == "shadow_head":
            design = sec.get("design") or "ordered_paired_pilot"
            detail = f"[{design}] " + ", ".join(
                f"{k}: pass={p.get('pass')} tok/s {p.get('e2e_tok_s_sh0')}->{p.get('e2e_tok_s_sh2')} "
                f"(x{p.get('e2e_speedup_sh2_vs_sh0')}, len_matched={(p.get('timing_length_aware') or {}).get('all_lengths_matched')}) "
                f"df2_head_x={(p.get('df2_head') or {}).get('speedup')} "
                f"disp {p.get('sh0_dispatches')}->{p.get('sh2_dispatches')}"
                for k, p in (sec.get("pairs") or {}).items())
        lines.append(f"| {name} | {sec.get('pass')} | {detail} |")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY, help="b70_engine binary (default: arcane/build/b70_engine)")
    ap.add_argument("--installed-binary", type=Path, default=None,
                    help="Optional second binary path that must have the same SHA-256 as --binary")
    ap.add_argument("--baseline-binary", type=Path, default=None,
                    help="Optional pre-change baseline binary for cross-binary IQ_M16_V2=0 rollback token parity")
    ap.add_argument("--baseline-sha256", "--baseline-binary-sha256", dest="baseline_sha256", default=None,
                    help="Optional expected SHA-256 pin for --baseline-binary")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/muse_2av/abba_2av"))
    ap.add_argument("--sections", default=DEFAULT_SECTIONS,
                    help=f"Comma-separated subset of {KNOWN_SECTIONS} (incl. optional gqa16_m16, shadow_head) or 'all' (default: all -> {','.join(ALL_SECTIONS)})")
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
    # Live-only preflight (never runs under --self-test): Track A markers always required; Track B markers only when gqa16_m16 requested.
    check_wave2av_binary(args.binary, require_gqa16_m16=("gqa16_m16" in sections),
                         require_shadow_head=("shadow_head" in sections))
    binary_sha = sha256_file(args.binary)
    if args.installed_binary is not None and sha256_file(args.installed_binary) != binary_sha:
        raise RuntimeError(f"Binary SHA-256 mismatch: {args.binary} != {args.installed_binary}")
    args.baseline_sha256 = args.baseline_sha256 or getattr(args, "baseline_binary_sha256", None)
    args.baseline_binary_sha256 = args.baseline_sha256
    if args.baseline_sha256 is not None and args.baseline_binary is None:
        raise RuntimeError("--baseline-sha256 requires --baseline-binary")
    if args.baseline_binary is not None:
        args.baseline_binary = args.baseline_binary.resolve()
        if not args.baseline_binary.is_file():
            raise FileNotFoundError(f"Baseline binary missing: {args.baseline_binary}")
        baseline_sha256 = sha256_file(args.baseline_binary)
        if args.baseline_sha256 is not None and baseline_sha256 != args.baseline_sha256:
            raise RuntimeError(
                f"Baseline binary SHA-256 mismatch: {args.baseline_binary} sha256={baseline_sha256} "
                f"!= pinned --baseline-sha256 {args.baseline_sha256}")
        if baseline_sha256 == binary_sha:
            raise RuntimeError(
                f"Baseline binary SHA-256 {baseline_sha256} equals candidate --binary SHA-256; "
                "cross-binary certification refuses identical candidate and baseline binaries")
    for label, p in (("gsq-model", args.gsq_model), ("q5-model", args.q5_model), ("q4-model", args.q4_model)):
        needed = {"gsq-model": {"iq_m16_v2", "iq_prefill", "quality", "ll_parity", "rollback", "shadow_head"},
                  "q5-model": {"golden", "shadow_head"}, "q4-model": {"gqa16_m16", "golden", "shadow_head"}}[label]
        if set(sections) & needed and not Path(p).is_file():
            raise FileNotFoundError(f"Model missing for --{label}: {p}")
    if ({"iq_m16_v2", "golden", "rollback", "gqa16_m16", "shadow_head"} & set(sections)) and not Path(args.drafter).is_file():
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
    latched_o_fault_lines: list[str] = []
    latched_s_fault_lines: list[str] = []
    latched_has_fault_lines = False
    unreaped_pid_latched: int | None = None
    try:
        runners = {
            "iq_m16_v2": lambda: run_iq_m16_v2_section(args, log_dir),
            "iq_prefill": lambda: run_iq_prefill_section(args, log_dir),
            "gqa16_m16": lambda: run_gqa16_m16_section(args, log_dir),
            "shadow_head": lambda: run_shadow_head_section(args, log_dir),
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
        if getattr(exc, "fault_lines", None) is not None:
            latched_has_fault_lines = True
            latched_o_fault_lines.extend(exc.fault_lines[0])
            latched_s_fault_lines.extend(exc.fault_lines[1])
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
        j_post_lines: list[str] = []
        try:
            j_post_lines = journal_faults_since_or_raise(cursor)
            j_post = len(j_post_lines)
        except Exception as exc:  # noqa: BLE001
            journal_ok = False
            receipt["journal_error"] = str(exc)
        if journal_ok:
            j_post = max(j_post, latched_journal_faults)
        stderr_tot = max(int(_FAULT_STATS["stderr_faults"]), latched_stderr_faults)
        have_log_lines = latched_has_fault_lines or bool(latched_s_fault_lines or latched_o_fault_lines)
        tot_faults, faults_ok = combine_fault_totals(
            j_post, stderr_tot, journal_ok=journal_ok,
            journal_lines=(j_post_lines if journal_ok else None),
            stderr_lines=(latched_s_fault_lines if have_log_lines else None),
            stdout_lines=(latched_o_fault_lines if have_log_lines else None))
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
    print(f"WAVE_2AV_ABBA_PASS={int(receipt['pass'])} receipt={log_dir / 'receipt.json'}")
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
            "error": None, "close_error": None, "close_poll_error": None, "unreaped_pid": None,
            "banner_iq": dict(BANNER_CHAIN_1), "iq_strip_dispatches": (10 if n else None),
            "iq_strip_dispatches_all": ([10] * n),
            "q8p_narrow_dispatches": (0 if n else None), "q8p_narrow_dispatches_all": [0] * n,
            "banner_iq_m16": {"iq_m16_fast": 1}, "banner_gemm_v2": {"gemm_v2": 1},
            "iq_m16_dispatches": (0 if n else None), "iq_m16_dispatches_all": [0] * n,
            "banner_fp4_pf_slab": {"fp4_pf_slab": 1},
            "fp4_pf_slab_dispatches": (0 if n else None), "fp4_pf_slab_dispatches_all": [0] * n,
            "banner_iq_m16_v2": {"iq_m16_v2": 1},
            "iq_m16_v2_dispatches": (0 if n else None), "iq_m16_v2_dispatches_all": [0] * n,
            "iq_m16_v2_packs_saved": (0 if n else None), "iq_m16_v2_packs_saved_all": [0] * n,
            "banner_gqa16_m16": {"gqa16_m16_fast": 1},
            "gqa16_m16_dispatches": (0 if n else None), "gqa16_m16_dispatches_all": [0] * n,
            "fp4_global_fmt": "off",
            "banner_narrow": narrow_banner(13, 0, 0), "banner_q4k": q4k_banner(0, "off"),
            "banner_gumbel": None, "banner_gumbel_env": None, "ready_spec": "none",
            "jobs": jobs, "gate_ok": True, "gate_errors": [],
        }
        base.update(over)
        return base

    try:
        # ------------------------------------------------------------------
        # 1. Constants, parser defaults, ALL_SECTIONS vs optional gqa16_m16, strict CLI
        # ------------------------------------------------------------------
        ck(ALL_SECTIONS == ("iq_m16_v2", "iq_prefill", "quality", "ll_parity", "golden", "rollback"),
           "ALL_SECTIONS Wave-2AV default order exact")
        ck(OPTIONAL_SECTIONS == ("gqa16_m16", "shadow_head") and KNOWN_SECTIONS == ALL_SECTIONS + OPTIONAL_SECTIONS,
           "OPTIONAL_SECTIONS = ('gqa16_m16', 'shadow_head') appended to KNOWN_SECTIONS")
        ck(DEFAULT_SECTIONS == "all", "DEFAULT_SECTIONS exact string 'all'")
        ck(WAVE2AT_BASELINE_TOK_S == 2019.47, "Wave-2AT prefill baseline 2019.47 tok/s exact")
        ck(GQA16_M16_CTX == 65536 and GQA16_M16_PROMPT_TOKENS == 32768 and GQA16_M16_GEN == 64,
           "gqa16_m16 P32768 / ctx 65536 / gen 64 constants")
        ck(MAX_TOKENS_CSV_BYTES == 120000 and MAX_TOKENS_CSV_BYTES < MAX_ARG_STRLEN_LIMIT,
           "MAX_TOKENS_CSV_BYTES == 120000 and below Linux MAX_ARG_STRLEN")
        ck(GQA16_M16_KV_ENV == {"B70_MUSE_HYBRID_KV": "1", "B70_MUSE_HOST_EMBED": "1"},
           "Exact Wave-2AV Track B q8_0 hybrid KV + host embed env flags")
        ck(VRAM_LOG_RESOLUTION_GIB == 0.01, "VRAM log resolution constant 0.01 GiB")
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
        ck(ns_def.out_dir == Path("/tmp/muse_2av/abba_2av"), "CLI default --out-dir is /tmp/muse_2av/abba_2av")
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
                        ["--sections", ""], ["--sections", "golden,"], ["--sections", "fp4_pf_slab"],
                        ["--sections", "iq_unpack_v2"], ["--sections", "gqa16_m16,"], ["--sections", "all,gqa16_m16"],
                        ["--ctx", "1024"], ["--narrow-wk-cand", "13"]):
            ck(_cli_exit(bad_cli) == 2, f"CLI rejects {bad_cli} with exit 2 before any GPU/journal access")

        ck(parse_sections_arg("all") == list(ALL_SECTIONS) and "gqa16_m16" not in parse_sections_arg("all"),
           "parse_sections_arg('all') excludes optional gqa16_m16")
        ck(parse_sections_arg("quality, iq_m16_v2,quality") == ["quality", "iq_m16_v2"], "sections trim + dedup")
        ck(parse_sections_arg("gqa16_m16") == ["gqa16_m16"]
           and parse_sections_arg("iq_m16_v2,gqa16_m16") == ["iq_m16_v2", "gqa16_m16"],
           "gqa16_m16 accepted when explicitly requested")
        for bad_s in ("", "  ", ",", ",golden", "golden,", "golden,,rollback", "all,golden", "fp4_pf_slab", "iq_unpack_v2"):
            try:
                parse_sections_arg(bad_s)
                ck(False, f"bad sections {bad_s!r} must raise")
            except ValueError:
                ck(True, f"bad sections {bad_s!r} raises ValueError")

        # ------------------------------------------------------------------
        # 2. Exact Wave-2AV regexes, banners, stats, log details, arm gate
        # ------------------------------------------------------------------
        ck(RE_IQ_M16_V2_BANNER.pattern == r"\[Muse\] IQ m16 v2: iq_m16_v2=(\d+)"
           and RE_IQ_M16_V2_STATS.pattern == r"\[Muse\] iq_m16_v2_stats:[^\n]*?\bdispatches=(\d+)\s+packs_saved=(\d+)"
           and RE_GQA16_M16_BANNER.pattern == r"\[Muse\] GQA16 M16 fast: gqa16_m16_fast=(\d+)"
           and RE_GQA16_M16_STATS.pattern == r"\[Muse\] gqa16_m16_stats:[^\n]*?\bdispatches=(\d+)",
           "exact Wave-2AV IQ_M16_V2 and GQA16_M16 regex patterns")
        v2_b_txt = "[Muse] IQ m16 v2: iq_m16_v2=1\n[Muse] IQ m16: iq_m16_fast=1\n"
        ck(parse_iq_m16_v2_banner_text(v2_b_txt) == {"iq_m16_v2": 1}
           and parse_iq_m16_v2_banner_text(v2_b_txt + "[Muse] IQ m16 v2: iq_m16_v2=0\n") == {"iq_m16_v2": 0}
           and parse_iq_m16_v2_banner_text("missing") is None
           and parse_iq_m16_v2_banner_text("[Muse] IQ m16: iq_m16_fast=1 iq_m16_v2=1\n") is None,
           "parse_iq_m16_v2_banner_text last-wins and fails closed on missing/decoy")
        ck(parse_gqa16_m16_banner_text("[Muse] GQA16 M16 fast: gqa16_m16_fast=1\n") == {"gqa16_m16_fast": 1}
           and parse_gqa16_m16_banner_text("[Muse] GQA16 M16 fast: gqa16_m16_fast=1\n[Muse] GQA16 M16 fast: gqa16_m16_fast=0\n") == {"gqa16_m16_fast": 0}
           and parse_gqa16_m16_banner_text("missing") is None,
           "parse_gqa16_m16_banner_text last-wins and fails closed")
        v2_s_txt = ("[Muse] iq_m16_v2_stats: dispatches=96 packs_saved=24\n"
                    "[Muse] iq_m16_v2_stats: dispatches=0 packs_saved=0\n")
        ck(parse_iq_m16_v2_dispatches(v2_s_txt) == [96, 0]
           and parse_iq_m16_v2_packs_saved(v2_s_txt) == [24, 0]
           and parse_gqa16_m16_dispatches(
               "[Muse] gqa16_m16_stats: dispatches=40\n[Muse] gqa16_m16_stats: dispatches=0\n") == [40, 0],
           "Wave-2AV stats parsers extract dispatches and packs_saved lists")

        with tempfile.TemporaryDirectory(prefix="muse_2av_st_log_") as td:
            lp = Path(td) / "arm.log"
            lp.write_text(
                "[Muse] fp4_global_fmt=off\n"
                "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=1, q2k=1, min_m=256, active=1)\n"
                "[Muse] IQ m16 v2: iq_m16_v2=1\n"
                "[Muse] iq_m16_v2_stats: dispatches=96 packs_saved=24\n"
                "[Muse] iq_m16_v2_stats: dispatches=92 packs_saved=22\n"
                "[Muse] GQA16 M16 fast: gqa16_m16_fast=1\n"
                "[Muse] gqa16_m16_stats: dispatches=64\n[Muse] gqa16_m16_stats: dispatches=60\n"
                "VRAM = 14.20 GiB\nVRAM = 14.21 GiB\n", encoding="utf-8")
            det = parse_log_details(lp)
            ck(det["vram_gib"] == 14.21 and det["banner_iq_m16_v2"] == {"iq_m16_v2": 1}
               and det["iq_m16_v2_dispatches"] == 92 and det["iq_m16_v2_dispatches_all"] == [96, 92]
               and det["iq_m16_v2_packs_saved"] == 22 and det["iq_m16_v2_packs_saved_all"] == [24, 22]
               and det["banner_gqa16_m16"] == {"gqa16_m16_fast": 1}
               and det["gqa16_m16_dispatches"] == 60 and det["gqa16_m16_dispatches_all"] == [64, 60]
               and det["fp4_global_fmt"] == "off" and det["stderr_faults"] == 0 and not det["oom"],
               "parse_log_details extracts IQ m16 v2 + GQA16 M16 banners/stats, fp4_global_fmt and VRAM")

        g1 = _synthetic_job([11, 12, 13, 14], 4)
        g2 = _synthetic_job([21, 22, 23, 24], 4)
        row2 = _make_row({"j0": dict(g1), "j1": dict(g2)},
                         banner_iq_m16_v2={"iq_m16_v2": 1}, iq_m16_v2_dispatches=60,
                         iq_m16_v2_dispatches_all=[50, 60], iq_m16_v2_packs_saved=20,
                         iq_m16_v2_packs_saved_all=[18, 20])
        ck(evaluate_arm_gate(row2, expected_iq_m16_v2=1, expected_iq_m16_v2_dispatches="positive",
                             expected_iq_m16_v2_packs_saved="positive", expected_dispatch_records=2,
                             expected_fp4_global_fmt="off")[0]
           and not evaluate_arm_gate(row2, expected_iq_m16_v2=0)[0]
           and not evaluate_arm_gate({**row2, "banner_iq_m16_v2": None}, expected_iq_m16_v2=1)[0]
           and not evaluate_arm_gate({**row2, "iq_m16_v2_packs_saved_all": [18, 0]},
                                     expected_iq_m16_v2_packs_saved="positive", expected_dispatch_records=2)[0],
           "arm gate iq_m16_v2 banner + per-job packs_saved/dispatch positive checks")
        ck(not evaluate_arm_gate({**row2, "iq_m16_v2_packs_saved_all": [18]},
                                 expected_iq_m16_v2_packs_saved="positive", expected_dispatch_records=2)[0]
           and not evaluate_arm_gate({**row2, "iq_m16_v2_packs_saved_all": [18, 20, 20]},
                                     expected_iq_m16_v2_packs_saved="positive", expected_dispatch_records=2)[0]
           and not evaluate_arm_gate({**row2, "iq_m16_v2_packs_saved_all": [18, True]},
                                     expected_iq_m16_v2_packs_saved="positive", expected_dispatch_records=2)[0]
           and not evaluate_arm_gate(row2, expected_iq_m16_v2_packs_saved="zero")[0],
           "iq_m16_v2 expected_dispatch_records enforces len==len(jobs), int values, and zero vs positive")
        row_a = _make_row({"j0": dict(g1), "j1": dict(g2)}, banner_iq_m16_v2={"iq_m16_v2": 0})
        ck(evaluate_arm_gate(row_a, expected_iq_m16_v2=0, expected_iq_m16_v2_dispatches="zero",
                             expected_iq_m16_v2_packs_saved="zero", expected_dispatch_records=2)[0],
           "arm gate IQ_M16_V2=0 arm accepts zero packs_saved/dispatches")

        g16_row = _make_row({"P32768": dict(g1)}, banner_gqa16_m16={"gqa16_m16_fast": 1},
                            gqa16_m16_dispatches=40, gqa16_m16_dispatches_all=[40])
        ck(evaluate_arm_gate(g16_row, expected_gqa16_m16=1, expected_gqa16_m16_dispatches="positive",
                             expected_dispatch_records=1, expected_fp4_global_fmt="off")[0]
           and not evaluate_arm_gate(g16_row, expected_gqa16_m16=0)[0]
           and not evaluate_arm_gate({**g16_row, "banner_gqa16_m16": None}, expected_gqa16_m16=1)[0]
           and not evaluate_arm_gate({**g16_row, "gqa16_m16_dispatches_all": []},
                                     expected_gqa16_m16_dispatches="positive", expected_dispatch_records=1)[0]
           and not evaluate_arm_gate({**g16_row, "gqa16_m16_dispatches_all": [40, 40]},
                                     expected_gqa16_m16_dispatches="positive", expected_dispatch_records=1)[0]
           and not evaluate_arm_gate(g16_row, expected_fp4_global_fmt="f16")[0],
           "arm gate gqa16_m16 banner/dispatches and expected_fp4_global_fmt='off' fail closed")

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
           and vd0["zero_extra_vram"] is True and vd0["vram_ok"] is True
           and not vram_delta(12.29, 12.30)["ok"] and not vram_delta(12.29, None)["ok"]
           and vram_delta(12.29, 12.30)["zero_extra_vram"] is False,
           "vram_delta exact 0.0 GiB at 0.01 resolution and rejects +0.01/None")
        vd_opt = vram_delta(20.00, 20.17, tol_gib=SHADOW_OPT_IN_VRAM_TOL_GIB)
        ck(vd_opt["ok"] is True and vd_opt["vram_ok"] is True and vd_opt["within_vram_budget"] is True
           and vd_opt["zero_extra_vram"] is False,
           "vram_delta opt-in +0.17 GiB passes vram_ok budget but reports zero_extra_vram=False")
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
           and "calibration batch ID" in NIAH_QUESTION and NIAH_NEEDLE not in NIAH_QUESTION,
           "niah_prompt_ids uses small constant pieces, neutral calibration wording, needle near depth 0.4")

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
        # 4. Golden early-EOS + per-job dispatch record lists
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
        all7_base = _make_row(
            q3_jobs, iq_strip_dispatches=30, iq_strip_dispatches_all=[10, 20, 30],
            iq_m16_dispatches=0, iq_m16_dispatches_all=[0, 0, 0],
            q8p_narrow_dispatches=40, q8p_narrow_dispatches_all=[40, 40, 40],
            fp4_pf_slab_dispatches=0, fp4_pf_slab_dispatches_all=[0, 0, 0],
            iq_m16_v2_dispatches=0, iq_m16_v2_dispatches_all=[0, 0, 0],
            iq_m16_v2_packs_saved=0, iq_m16_v2_packs_saved_all=[0, 0, 0])
        all7_kw = dict(expected_dispatches="positive", expected_iq_m16_dispatches="zero",
                       expected_narrow_dispatches="positive", expected_fp4_pf_slab_dispatches="zero",
                       expected_iq_m16_v2_dispatches="zero", expected_iq_m16_v2_packs_saved="zero",
                       expected_dispatch_records=3)
        ck(evaluate_arm_gate(all7_base, **all7_kw)[0]
           and not evaluate_arm_gate({**all7_base, "iq_strip_dispatches_all": [10, 20]}, **all7_kw)[0]
           and not evaluate_arm_gate({**all7_base, "iq_m16_dispatches_all": [0, 0]}, **all7_kw)[0]
           and not evaluate_arm_gate({**all7_base, "q8p_narrow_dispatches_all": [40, 40]}, **all7_kw)[0]
           and not evaluate_arm_gate({**all7_base, "fp4_pf_slab_dispatches_all": [0]}, **all7_kw)[0]
           and not evaluate_arm_gate({**all7_base, "iq_m16_v2_dispatches_all": [0, 0]}, **all7_kw)[0]
           and not evaluate_arm_gate({**all7_base, "iq_m16_v2_packs_saved_all": [0]}, **all7_kw)[0]
           and not evaluate_arm_gate({**all7_base, "iq_strip_dispatches_all": [10, True, 30]}, **all7_kw)[0],
           "expected_dispatch_records validates length & values of all 7 counter lists")

        # ------------------------------------------------------------------
        # 5. GPU fault delta regex incl DEVICE_LOST & fault totals
        # ------------------------------------------------------------------
        fault_txt = (
            "Dec 29 12:00:01 host kernel: xe 0000:43:00.0: Fault response: -EFAULT\n"
            "Dec 29 12:00:02 host kernel: Engine memory CAT error [18]\n"
            "Dec 29 12:00:03 host kernel: Engine reset requested\n"
            "Dec 29 12:00:04 host kernel: Timedout job 991 on ring 0\n"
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
        # 6. B70_PROF attention / qkv_gate bucket & PREFILL/DECODE/TOKENS parsing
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
        psum_qkv = summarize_prof_buckets(prof, PROF_QKV_GATE_BUCKETS)
        ck(prof["found"] and psum_attn["attention"]["ms_per_step"] == 95.5 and psum_attn["attention"]["launches"] == 832
           and psum_qkv["qkv_gate"]["ms_per_step"] == 22.125 and psum_qkv["qkv_gate"]["launches_per_step"] == 104.0
           and _prof_bucket_ms_delta({"attention": {"ms_per_step": 100.0}}, {"attention": {"ms_per_step": 80.0}})["delta_ms"] == -20.0,
           "B70_PROF attention and qkv_gate buckets parsed and ms/step delta computed")
        ck(parse_prefill_line("PREFILL 2461 tok in 2000.00 ms (1230.5 tok/s)\n")["tok_s"] == 1230.5
           and parse_decode_line("DECODE  16 tok in 200.00 ms (80.0 tok/s)\n")["tok_s"] == 80.0
           and parse_tokens_line("TOKENS 424242\n") == [424242] and parse_tokens_line("TOKENS \n") is None,
           "PREFILL/DECODE/TOKENS line parsers")

        # ------------------------------------------------------------------
        # 7. Wave-2AV binary preflight markers (Track A required, Track B optional)
        # ------------------------------------------------------------------
        full_blob = b" ".join(WAVE2AV_BINARY_MARKERS)
        g16_blob = full_blob + b" " + b" ".join(WAVE2AV_GQA16_M16_BINARY_MARKERS)
        pre_2av_blob = b" ".join(
            m for m in WAVE2AV_BINARY_MARKERS
            if b"IQ_M16_V2" not in m and b"IQ m16 v2" not in m and b"iq_m16_v2_stats" not in m and b"packs_saved" not in m)
        ck(WAVE2AV_BINARY_MARKERS == WAVE2AU_BINARY_MARKERS + WAVE2AV_IQ_M16_V2_BINARY_MARKERS
           and binary_wave2av_marker_errors(full_blob) == []
           and binary_wave2av_marker_errors(pre_2av_blob) != []
           and binary_wave2av_marker_errors(full_blob, require_gqa16_m16=True) != []
           and binary_wave2av_marker_errors(g16_blob, require_gqa16_m16=True) == [],
           "binary_wave2av_marker_errors requires Track A markers always and GQA16 markers only when required")
        ck(compute_overall_pass({"golden": {"pass": True}}, ["golden"], 0, True, True, None)
           and not compute_overall_pass({"golden": {"pass": True}}, ["golden"], 1, False, True, None)
           and not compute_overall_pass({"golden": {"pass": True}}, ["golden"], 0, True, True, "abort"),
           "compute_overall_pass clean subset True, faults/abort False")

        # ------------------------------------------------------------------
        # 8. Environment sanitization of Wave-2AV knobs
        # ------------------------------------------------------------------
        try:
            for k in SANITIZED_ENV_KEYS:
                os.environ[k] = "7"
            os.environ["B70_MUSE_IQ_M16_V2"] = "0"
            os.environ["B70_MUSE_IQ_M16_V2_STATS"] = "1"
            os.environ["B70_MUSE_GQA16_M16_FAST"] = "0"
            os.environ["B70_MUSE_GQA16_M16_STATS"] = "1"
            os.environ["B70_MUSE_GLOBAL_KV_FP4_FMT"] = "e8m0"
            os.environ["B70_PREFILL_CHUNK"] = "128"
            for ek in ("B70_VERIFY_CHUNK", "B70_XMX_PREFILL", "B70_FA_XMX", "B70_FA_XMX_EXT"):
                os.environ[ek] = "1"
            env_none = make_clean_env()
            ck(all(k not in env_none for k in ("B70_MUSE_IQ_M16_V2", "B70_MUSE_IQ_M16_V2_STATS",
                                              "B70_MUSE_GQA16_M16_FAST", "B70_MUSE_GQA16_M16_STATS",
                                              "B70_MUSE_GLOBAL_KV_FP4_FMT", "B70_PREFILL_CHUNK",
                                              "B70_VERIFY_CHUNK", "B70_XMX_PREFILL", "B70_FA_XMX", "B70_FA_XMX_EXT"))
               and env_none["B70_MUSE_GLOBAL_KV_FP4"] == "0" and env_none["B70_MUSE_HYBRID_KV"] == "0",
               "make_clean_env strips Wave-2AV knobs from inherited env")
            ck(all(ek in SANITIZED_ENV_KEYS for ek in
                   ("B70_VERIFY_CHUNK", "B70_XMX_PREFILL", "B70_FA_XMX", "B70_FA_XMX_EXT"))
               and all(ek not in make_clean_env({ek: "0"}) for ek in
                       ("B70_VERIFY_CHUNK", "B70_XMX_PREFILL", "B70_FA_XMX", "B70_FA_XMX_EXT")),
               "SANITIZED_ENV_KEYS includes B70_VERIFY_CHUNK/XMX_PREFILL/FA_XMX/FA_XMX_EXT and make_clean_env pins them unset")
            env_ov = make_clean_env({"B70_MUSE_IQ_M16_V2": "0", "B70_MUSE_IQ_M16_V2_STATS": "1",
                                     "B70_MUSE_HYBRID_KV": "1", "B70_MUSE_HOST_EMBED": "1"})
            ck(env_ov["B70_MUSE_IQ_M16_V2"] == "0" and env_ov["B70_MUSE_IQ_M16_V2_STATS"] == "1"
               and env_ov["B70_MUSE_HYBRID_KV"] == "1" and env_ov["B70_MUSE_HOST_EMBED"] == "1"
               and env_ov["ZE_AFFINITY_MASK"] == "0" and env_ov["B70_PROF"] == "0",
               "make_clean_env applies explicit rollback + hybrid KV overrides")
        finally:
            os.environ.clear()
            os.environ.update(saved_env)

        # ------------------------------------------------------------------
        # 9. main() exit codes, preflight gating, dedicated out-dirs, unreaped_pid receipts
        # ------------------------------------------------------------------
        orig_idle_m = bms.check_idle
        orig_health_m = bms.check_health
        try:
            bms.journal_cursor = lambda: "fake-cursor"  # type: ignore[assignment]
            bms.check_idle = lambda: None  # type: ignore[assignment]
            bms.check_health = lambda cur: None  # type: ignore[assignment]
            g_ns["journal_faults_since_or_raise"] = lambda cur: []

            with tempfile.TemporaryDirectory(prefix="muse_2av_main_st_") as td:
                fake_bin = Path(td) / "b70_engine_2av"
                fake_bin.write_bytes(b"fake " + full_blob)
                g16_bin = Path(td) / "b70_engine_2av_g16"
                g16_bin.write_bytes(b"fake " + g16_blob)
                old_bin = Path(td) / "b70_engine_2au_only"
                old_bin.write_bytes(pre_2av_blob)
                fake_gguf = Path(td) / "model.gguf"
                fake_gguf.write_bytes(b"fake-gguf")

                out_pre = Path(td) / "preflight_should_not_exist"
                try:
                    main(["--binary", str(old_bin), "--out-dir", str(out_pre)])
                    ck(False, "live main() must reject pre-2AV binary lacking IQ_M16_V2 markers")
                except RuntimeError as exc:
                    ck("Wave-2AV" in str(exc) and not out_pre.exists(),
                       "main() rejects pre-2AV binary before journal/GPU/out-dir creation")
                out_g16_pre = Path(td) / "preflight_g16_should_not_exist"
                try:
                    main(["--binary", str(fake_bin), "--sections", "gqa16_m16", "--out-dir", str(out_g16_pre)])
                    ck(False, "live main() must reject binary missing GQA16 strings when gqa16_m16 requested")
                except RuntimeError as exc:
                    ck("GQA16_M16_FAST" in str(exc) and not out_g16_pre.exists(),
                       "main() rejects missing Track B GQA16 markers only when gqa16_m16 explicitly requested")

                # Astra P2-7: CLI preflight rejects identical --baseline-binary/--binary and --baseline-sha256 mismatch.
                out_same_base = Path(td) / "preflight_same_base_should_not_exist"
                try:
                    main(["--binary", str(fake_bin), "--baseline-binary", str(fake_bin),
                          "--out-dir", str(out_same_base)])
                    ck(False, "main() must reject identical --baseline-binary and --binary")
                except RuntimeError as exc_same_b:
                    ck("SHA-256" in str(exc_same_b) and not out_same_base.exists(),
                       "main() rejects identical candidate and baseline binary SHA-256 before launch/out-dir")
                base_copy_bin = Path(td) / "b70_engine_base_copy"
                base_copy_bin.write_bytes(fake_bin.read_bytes())
                try:
                    main(["--binary", str(fake_bin), "--baseline-binary", str(base_copy_bin),
                          "--out-dir", str(out_same_base)])
                    ck(False, "main() must reject distinct-path baseline with identical content")
                except RuntimeError:
                    ck(not out_same_base.exists(),
                       "main() rejects same-content baseline copy before out-dir creation")
                distinct_base_bin = Path(td) / "b70_engine_base_distinct"
                distinct_base_bin.write_bytes(b"different pre-change binary bytes")
                try:
                    main(["--binary", str(fake_bin), "--baseline-binary", str(distinct_base_bin),
                          "--baseline-sha256", "0" * 64, "--out-dir", str(out_same_base)])
                    ck(False, "main() must reject --baseline-sha256 pin mismatch")
                except RuntimeError as exc_pin_m:
                    ck("SHA-256" in str(exc_pin_m) and not out_same_base.exists(),
                       "main() rejects --baseline-sha256 pin mismatch before out-dir creation")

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
                       and called == list(ALL_SECTIONS) and "WAVE_2AV_ABBA_PASS=1" in buf_all.getvalue()
                       and "TOTAL_NEW_GPU_FAULTS=0 (journal=0, stderr=0)" in buf_all.getvalue(),
                       "main() --sections all runs the 6 ALL_SECTIONS (skipping gqa16_m16) without GQA16 binary markers, exit 0, 0 faults")

                    called.clear()
                    od_g = _dedicated_out("main_g16")
                    buf_g = io.StringIO()
                    with contextlib.redirect_stdout(buf_g):
                        rc_g16 = main(["--binary", str(g16_bin), "--out-dir", str(od_g),
                                       "--sections", "iq_prefill,gqa16_m16", *common_args])
                    ck(rc_g16 == 0 and called == ["iq_prefill", "gqa16_m16"] and "WAVE_2AV_ABBA_PASS=1" in buf_g.getvalue(),
                       "main() runs optional gqa16_m16 explicitly when GQA16 binary markers present")

                    od1 = _dedicated_out("main_t1")
                    od2 = _dedicated_out("main_t2")
                    with contextlib.redirect_stdout(io.StringIO()):
                        r_a = main(["--binary", str(fake_bin), "--out-dir", str(od1),
                                    "--sections", "iq_m16_v2,ll_parity", *common_args])
                        r_b = main(["--binary", str(g16_bin), "--out-dir", str(od2),
                                    "--sections", "iq_prefill,gqa16_m16", *common_args])
                    rec1, rec2 = _one_receipt(od1), _one_receipt(od2)
                    ck(r_a == 0 and r_b == 0 and od1 != od2
                       and rec1.get("sections_requested") == ["iq_m16_v2", "ll_parity"]
                       and rec2.get("sections_requested") == ["iq_prefill", "gqa16_m16"]
                       and rec1.get("binary_sha256") != rec2.get("binary_sha256"),
                       "dedicated out-dirs avoid 1s timestamp receipt races across sequential main() runs")

                    g_ns["run_golden_section"] = lambda a, ld: {"pass": False}
                    od_fail = _dedicated_out("main_fail")
                    with contextlib.redirect_stdout(io.StringIO()):
                        rc_f = main(["--binary", str(fake_bin), "--out-dir", str(od_fail),
                                     "--sections", "iq_prefill,golden", *common_args])
                    ck(rc_f == 1 and _one_receipt(od_fail).get("pass") is False,
                       "main() returns 1 and exit gate fails when a requested section fails")
                    g_ns["run_golden_section"] = lambda a, ld: {"pass": True, "tag": "golden"}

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

                    # Astra P2-6: campaign receipt deduplicates one fault echoed across stdout+stderr+journal to 1.
                    echo_line_p26 = "xe 0000:03:00.0: Fault response P2-6 campaign echo"
                    prev_pf_runner_p26 = g_ns["run_iq_prefill_section"]
                    try:
                        def _echo_fault_runner(a: Any, ld: Any) -> dict[str, Any]:
                            _FAULT_STATS["stderr_faults"] += 1
                            raise GpuFaultError(
                                "simulated echoed fault", journal_faults=1, stderr_faults=1,
                                fault_lines=([echo_line_p26], [echo_line_p26], [echo_line_p26]))
                        g_ns["run_iq_prefill_section"] = _echo_fault_runner
                        g_ns["journal_faults_since_or_raise"] = lambda cur: [echo_line_p26]
                        od_echo = _dedicated_out("main_echo_fault")
                        with contextlib.redirect_stdout(io.StringIO()):
                            rc_echo = main(["--binary", str(fake_bin), "--out-dir", str(od_echo),
                                            "--sections", "iq_prefill", *common_args])
                        rec_echo = _one_receipt(od_echo)
                        ck(rc_echo == 1 and rec_echo.get("total_new_gpu_faults") == 1
                           and rec_echo.get("journal_faults") == 1 and rec_echo.get("stderr_faults") == 1
                           and rec_echo.get("pass") is False,
                           "main() combines stdout/stderr/journal fault lines via max-per-line (1 echoed fault == 1)")
                    finally:
                        g_ns["run_iq_prefill_section"] = prev_pf_runner_p26
                        g_ns["journal_faults_since_or_raise"] = lambda cur: []
                        _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer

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
                            kw["stderr"].write(b"VRAM = 12.29 GiB\n")
                            kw["stderr"].flush()
                            return _UnreapProc()
                        old_p = subprocess.Popen
                        try:
                            subprocess.Popen = _pp  # type: ignore[assignment]
                            return orig_prof_u(
                                binary=Path(a.binary), model=Path(a.gsq_model), ctx=4096, env_extra={},
                                prompt_ids=[1, 2, 3, 4], gen_n=1, campaign_cursor=a.cursor,
                                stderr_path=Path(ld) / "prof_unreap.stderr.log", timeout_s=0.2)
                        finally:
                            subprocess.Popen = old_p  # type: ignore[assignment]

                    orig_eag_u = g_ns["evaluate_arm_gate"]
                    cap_rows_u: list[dict[str, Any]] = []

                    def _spy_eag_u(rw: dict[str, Any], **kw: Any) -> tuple[bool, list[str]]:
                        cap_rows_u.append(dict(rw))
                        return orig_eag_u(rw, **kw)

                    g_ns["evaluate_arm_gate"] = _spy_eag_u
                    try:
                        g_ns["run_iq_prefill_section"] = _prof_unreap_section
                        od_pu = _dedicated_out("prof_unreap_main")
                        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                            rc_pu = main(["--binary", str(fake_bin), "--out-dir", str(od_pu),
                                          "--sections", "iq_prefill", *common_args])
                        rec_pu = _one_receipt(od_pu)
                        ck(rc_pu == 1 and rec_pu.get("unreaped_pid") == 987654
                           and (rec_pu.get("gpu_fault_abort") is not None or rec_pu.get("campaign_abort") is not None)
                           and rec_pu.get("pass") is False,
                           "run_oneshot_prof_arm unreaped_pid=987654 propagates through section to main receipt")
                    finally:
                        g_ns["evaluate_arm_gate"] = orig_eag_u
                        _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer
                        g_ns["run_iq_prefill_section"] = orig_pf_runner_u
                        g_ns["run_oneshot_prof_arm"] = orig_prof_u
                    ck(cap_rows_u and all(r.get("unreaped_pid") == 987654 for r in cap_rows_u)
                       and all("iq_m16_v2_packs_saved_all" in r and "gqa16_m16_dispatches_all" in r for r in cap_rows_u),
                       "run_oneshot_prof_arm includes unreaped_pid and Wave-2AV counters in common_row passed to gate")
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
                expected_fp4_global_fmt=kw.get("expected_fp4_global_fmt"),
                expected_iq_m16_v2=kw.get("expected_iq_m16_v2"),
                expected_iq_m16_v2_dispatches=kw.get("expected_iq_m16_v2_dispatches"),
                expected_iq_m16_v2_packs_saved=kw.get("expected_iq_m16_v2_packs_saved"),
                expected_gqa16_m16=kw.get("expected_gqa16_m16"),
                expected_gqa16_m16_dispatches=kw.get("expected_gqa16_m16_dispatches"),
            )
            g_kw.update(overrides)
            row["gate_ok"], row["gate_errors"] = evaluate_arm_gate(row, **g_kw)
            return row

        def _mock_stats_log_lines(ee: dict[str, str], iq_disp: int, narrow_disp: int,
                                  m16_disp: int = 0, slab_disp: int = 0,
                                  v2_disp: int = 0, v2_packs: int = 0, g16_disp: int = 0) -> str:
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
            if ee.get("B70_MUSE_IQ_M16_V2_STATS") == "1":
                lines.append(f"[Muse] iq_m16_v2_stats: dispatches={v2_disp} packs_saved={v2_packs}")
            if ee.get("B70_MUSE_GQA16_M16_STATS") == "1":
                lines.append(f"[Muse] gqa16_m16_stats: dispatches={g16_disp}")
            return "\n".join(lines) + ("\n" if lines else "")

        with tempfile.TemporaryDirectory(prefix="muse_2av_mock_stats_txt_") as td_ms:
            lp_ms = Path(td_ms) / "mock_stats.log"
            flag_sets = [
                {}, {"B70_MUSE_IQ_M16_V2_STATS": "1"}, {"B70_MUSE_GQA16_M16_STATS": "1"},
                {"B70_MUSE_IQ_M16_V2_STATS": "1", "B70_MUSE_GQA16_M16_STATS": "1"},
            ]
            all_ok_ms = True
            for fs in flag_sets:
                ee_c = {"B70_MUSE_IQ_STRIP_STATS": "0", "B70_MUSE_Q8P_NARROW_STATS": "0",
                        "B70_MUSE_IQ_M16_STATS": "0", "B70_MUSE_FP4_PF_SLAB_STATS": "0",
                        "B70_MUSE_IQ_M16_V2_STATS": "0", "B70_MUSE_GQA16_M16_STATS": "0", **fs}
                lp_ms.write_text(_mock_stats_log_lines(ee_c, 10, 12, 33, 44, 96, 24, 60), encoding="utf-8")
                dc = parse_log_details(lp_ms)
                want_v2 = 96 if ee_c["B70_MUSE_IQ_M16_V2_STATS"] == "1" else None
                want_vp = 24 if ee_c["B70_MUSE_IQ_M16_V2_STATS"] == "1" else None
                want_g = 60 if ee_c["B70_MUSE_GQA16_M16_STATS"] == "1" else None
                all_ok_ms = all_ok_ms and (dc["iq_m16_v2_dispatches"] == want_v2
                                           and dc["iq_m16_v2_packs_saved"] == want_vp
                                           and dc["gqa16_m16_dispatches"] == want_g)
            ck(all_ok_ms, "mock stats log lines match expected gating for IQ_M16_V2_STATS and GQA16_M16_STATS")

        def _fake_serve_row(kw: dict[str, Any], tps: float, gen_ids_for: Callable[[str, int], list[int]],
                            dec_tps: float = 50.0) -> dict[str, Any]:
            ee = kw["env_extra"]
            mode = kw.get("mode", "balanced")
            kv = kw.get("kv", "f16")
            m16_flag = int(ee.get("B70_MUSE_IQ_M16_FAST", "1"))
            m16_v2_flag = int(ee.get("B70_MUSE_IQ_M16_V2", "1"))
            g16_flag = int(ee.get("B70_MUSE_GQA16_M16_FAST", "1"))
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

            row["banner_iq_m16_v2"] = {"iq_m16_v2": m16_v2_flag}
            if ee.get("B70_MUSE_IQ_M16_V2_STATS") == "1":
                v2_elig = (m16_v2_flag == 1 and m16_flag == 1 and kw.get("draft") is not None
                           and mode in ("balanced", "speed"))
                v2d_list = [96 if v2_elig else 0 for _ in kw["jobs"]]
                v2p_list = [48 if v2_elig else 0 for _ in kw["jobs"]]
            else:
                v2d_list, v2p_list = [], []
            row["iq_m16_v2_dispatches"] = v2d_list[-1] if v2d_list else None
            row["iq_m16_v2_dispatches_all"] = v2d_list
            row["iq_m16_v2_packs_saved"] = v2p_list[-1] if v2p_list else None
            row["iq_m16_v2_packs_saved_all"] = v2p_list

            row["banner_gqa16_m16"] = {"gqa16_m16_fast": g16_flag}
            if ee.get("B70_MUSE_GQA16_M16_STATS") == "1":
                g16_elig = (g16_flag == 1 and kv == "q8_0" and kw.get("draft") is not None
                            and mode in ("balanced", "speed"))
                g16_list = [64 if g16_elig else 0 for _ in kw["jobs"]]
            else:
                g16_list = []
            row["gqa16_m16_dispatches"] = g16_list[-1] if g16_list else None
            row["gqa16_m16_dispatches_all"] = g16_list

            row["banner_fp4_pf_slab"] = {"fp4_pf_slab": int(ee.get("B70_MUSE_FP4_PF_SLAB", "1"))}
            if ee.get("B70_MUSE_FP4_PF_SLAB_STATS") == "1":
                sd_list = [_mock_slab_disp_one(ee, mode, p_ids) for _n, p_ids, _g in kw["jobs"]]
            else:
                sd_list = []
            row["fp4_pf_slab_dispatches"] = sd_list[-1] if sd_list else None
            row["fp4_pf_slab_dispatches_all"] = sd_list
            row["fp4_global_fmt"] = _mock_fp4_fmt(ee)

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
            exp_disp = kw.get("expected_dispatches", "positive")
            strip_d = (1425 if exp_disp == "positive" else 0)
            j_p = _synthetic_job([900 + i for i in range(kw["gen_n"])], kw["gen_n"], prompt_ids=kw["prompt_ids"])
            pb_names = tuple(kw.get("prof_bucket_names") or PROF_BUCKETS_OF_INTEREST)
            pb = {b: {"ms_per_step": 1.0, "launches_per_step": 1.0, "launches": 8, "gbps": 100.0}
                  for b in pb_names}
            common = _make_row(
                {"P": j_p}, banner_iq=_fake_banner_for_env(ee, mode),
                iq_strip_dispatches=strip_d, iq_strip_dispatches_all=[strip_d],
                q8p_narrow_dispatches=(40 if mode != "lossless" else 0),
                q8p_narrow_dispatches_all=[40 if mode != "lossless" else 0],
                iq_m16_dispatches=0, iq_m16_dispatches_all=[0],
                banner_iq_m16={"iq_m16_fast": int(ee.get("B70_MUSE_IQ_M16_FAST", "1"))},
                banner_gemm_v2={"gemm_v2": int(ee.get("B70_MUSE_IQ_STRIP_GEMM_V2", "1"))},
                banner_fp4_pf_slab={"fp4_pf_slab": int(ee.get("B70_MUSE_FP4_PF_SLAB", "1"))},
                fp4_pf_slab_dispatches=0, fp4_pf_slab_dispatches_all=[0],
                banner_iq_m16_v2={"iq_m16_v2": int(ee.get("B70_MUSE_IQ_M16_V2", "1"))},
                iq_m16_v2_dispatches=0, iq_m16_v2_dispatches_all=[0],
                iq_m16_v2_packs_saved=0, iq_m16_v2_packs_saved_all=[0],
                banner_gqa16_m16={"gqa16_m16_fast": int(ee.get("B70_MUSE_GQA16_M16_FAST", "1"))},
                gqa16_m16_dispatches=0, gqa16_m16_dispatches_all=[0],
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
                expected_fp4_global_fmt=kw.get("expected_fp4_global_fmt"),
                expected_iq_m16_v2=kw.get("expected_iq_m16_v2"),
                expected_iq_m16_v2_dispatches=kw.get("expected_iq_m16_v2_dispatches"),
                expected_iq_m16_v2_packs_saved=kw.get("expected_iq_m16_v2_packs_saved"),
                expected_gqa16_m16=kw.get("expected_gqa16_m16"),
                expected_gqa16_m16_dispatches=kw.get("expected_gqa16_m16_dispatches"))
            return {
                "gate_ok": bool(g_ok), "gate_errors": g_errs, "prof_tag": kw.get("prof_tag", "muse_prefill"),
                "kv": kw.get("kv", "f16"), "prompt_tokens": len(kw["prompt_ids"]),
                "fp4_pf_slab_dispatches": 0, "fp4_pf_slab_dispatches_all": [0],
                "banner_fp4_pf_slab": common["banner_fp4_pf_slab"], "fp4_global_fmt": _mock_fp4_fmt(ee),
                "iq_m16_dispatches": 0, "iq_m16_dispatches_all": [0],
                "iq_m16_v2_dispatches": 0, "iq_m16_v2_dispatches_all": [0],
                "iq_m16_v2_packs_saved": 0, "iq_m16_v2_packs_saved_all": [0],
                "banner_iq_m16_v2": common["banner_iq_m16_v2"],
                "gqa16_m16_dispatches": 0, "gqa16_m16_dispatches_all": [0],
                "banner_gqa16_m16": common["banner_gqa16_m16"],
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

        try:
            g_ns["tokenize_jobs_prompts"] = lambda b, m: dict(mock_tok)
            g_ns["long_prompt_ids"] = lambda b, m, kind, min_tokens=256: list(long_stub[kind])
            g_ns["niah_prompt_ids"] = _mock_niah_ids

            with tempfile.TemporaryDirectory(prefix="muse_2av_orch_") as ld_s:
                ld = Path(ld_s)

                # (a) Track A iq_m16_v2 DF2 Balanced ABBA, packs_saved, sha_exact, quality, qkv_gate prof.
                v2_kwargs_seen: list[dict[str, Any]] = []
                v2_prof_seen: list[dict[str, Any]] = []

                def _v2_prof_log_text(v2: str, *, include_qkv: bool = True, inc_l: bool = False,
                                      tag: str = "muse_decode") -> str:
                    ms = "22.000" if v2 == "1" else "22.500"
                    lnch = (110.0 if inc_l else 100.0) if v2 == "1" else 104.0
                    lines = [f"\n[B70_PROF:{tag}] steps=16 tokens=1200 (75.00 tok/step) | wall=30.000 ms/step"]
                    if include_qkv:
                        lines.append(
                            f"[B70_PROF:{tag}] qkv_gate                   {ms}   0.009   12.29%    {lnch:.1f}      0.21     750.0")
                    return "\n".join(lines) + "\n"

                def _fake_v2_serve(kw: dict[str, Any], mut: str | None = None) -> dict[str, Any]:
                    lname = Path(kw["log_path"]).name
                    is_prof = kw.get("env_extra", {}).get("B70_PROF") == "1"
                    if is_prof:
                        v2 = kw["env_extra"].get("B70_MUSE_IQ_M16_V2", "0")
                        lp = Path(kw["log_path"])
                        lp.parent.mkdir(parents=True, exist_ok=True)
                        lp.write_text(_v2_prof_log_text(
                            v2, include_qkv=(mut != "prof_missing_qkv"), inc_l=(mut == "prof_launch_increase"),
                            tag=("muse_prefill" if mut == "prof_prefill_only" else "muse_decode")),
                            encoding="utf-8")

                    def _gen(name: str, gn: int) -> list[int]:
                        if mut == "deg_b" and name == "code" and ("_B0_" in lname or "_B1_" in lname):
                            return [777] * gn
                        if mut == "sha_diff_b" and name == "code" and ("_B0_" in lname or "_B1_" in lname):
                            return [55555 + i for i in range(gn)]
                        return [100 + ord(name[0]) + i for i in range(gn)]

                    r = _fake_serve_row(kw, 100.0, _gen, dec_tps=55.0)
                    if is_prof:
                        if mut == "prof_gate_fail":
                            r["gate_ok"] = False
                        return r
                    if mut == "b0_packs_zero" and "_B0_" in lname:
                        r["iq_m16_v2_packs_saved"] = 0
                        r["iq_m16_v2_packs_saved_all"] = [0] * len(r["jobs"])
                        _regate(r, kw)
                    elif mut == "a0_packs_pos" and "_A0_" in lname:
                        r["iq_m16_v2_packs_saved"] = 9
                        r["iq_m16_v2_packs_saved_all"] = [9] * len(r["jobs"])
                        r["iq_m16_v2_dispatches"] = 9
                        r["iq_m16_v2_dispatches_all"] = [9] * len(r["jobs"])
                        _regate(r, kw)
                    elif mut == "packs_list_short" and "_B0_" in lname:
                        # Keep row gate_ok=True to prove section-level len==len(jobs) gate catches it.
                        r["iq_m16_v2_packs_saved_all"] = [48]
                    elif mut == "missing_v2_stats" and "_B0_" in lname:
                        r["iq_m16_v2_packs_saved"] = None
                        r["iq_m16_v2_packs_saved_all"] = []
                    elif mut == "v2_banner_bad" and "_B0_" in lname:
                        r["banner_iq_m16_v2"] = {"iq_m16_v2": 0}
                    elif mut == "rep_b" and "_B1_" in lname:
                        r["jobs"]["math"] = _synthetic_job([987654 + i for i in range(IQ_M16_V2_GEN)], IQ_M16_V2_GEN)
                    elif mut == "vram_b" and "_B0_" in lname:
                        r["vram_gib"] = 12.30
                    return r

                def _v2_serve_factory(mut: str | None = None):
                    def _inner(**kw: Any) -> dict[str, Any]:
                        if kw.get("env_extra", {}).get("B70_PROF") == "1":
                            v2_prof_seen.append(kw)
                        else:
                            v2_kwargs_seen.append(kw)
                        return _fake_v2_serve(kw, mut)
                    return _inner

                def _decode_v2(b: str, m: str, ids: list[int], env: dict[str, str], eos: bool = False) -> str:
                    if ids and ids[0] == 777:
                        return "\ufffd" * 30
                    return ("Coherent implementation with sorted intervals, linear time complexity, "
                            "clear units and verified arithmetic steps.")

                g_ns["run_serve_arm"] = _v2_serve_factory()
                g_ns["run_oneshot_prof_arm"] = lambda **kw: (_ for _ in ()).throw(
                    AssertionError("iq_m16_v2 B70_PROF must use stdin run_serve_arm, not run_oneshot_prof_arm"))
                bms.decode_tokens = _decode_v2  # type: ignore[assignment]
                r_v2 = run_iq_m16_v2_section(fake_models_args, ld)
                ck(r_v2["pass"] and r_v2["packs_saved_gate_ok"] and r_v2["repeatability_ok"]
                   and r_v2["sha_exact"] and r_v2["quality_ok"] and r_v2["prof_ok"]
                   and r_v2["vram_check"]["delta_gib"] == 0.0 and r_v2["vram_check"]["ok"]
                   and r_v2["a_arms_packs_saved"] == [0, 0] and all(p > 0 for p in r_v2["b_arms_packs_saved"])
                   and r_v2["prof_qkv_gate_ms_delta"]["ms_per_step_0"] == 22.5
                   and r_v2["prof_qkv_gate_ms_delta"]["ms_per_step_1"] == 22.0
                   and r_v2["prof_qkv_gate_launch_check"]["launches_per_step_a"] == 104.0
                   and r_v2["prof_qkv_gate_launch_check"]["launches_per_step_b"] == 100.0
                   and r_v2["prof_qkv_gate_launch_check"]["non_increasing_ok"]
                   and all(pr.get("prof_tag") == "muse_decode" and pr.get("prof_found") is True
                           for pr in r_v2["prof_runs"].values()),
                   "iq_m16_v2 happy path passes packs_saved, sha_exact, repeatability, quality, VRAM 0.0 and muse_decode qkv_gate prof")
                ck(len(v2_kwargs_seen) == 4
                   and all(kw["kv"] == "f16" and kw["mode"] == "balanced"
                           and kw["model"] == fake_models_args.gsq_model and kw["draft"] == fake_models_args.drafter
                           and "--spec" in kw["extra_args"] and "15" in kw["extra_args"]
                           and kw["env_extra"]["B70_MUSE_IQ_M16_V2_STATS"] == "1"
                           and kw.get("expected_fp4_global_fmt") == "off"
                           and kw.get("expected_dispatch_records") == 3
                           and kw.get("expected_iq_m16_v2_packs_saved") == ("positive" if kw["env_extra"]["B70_MUSE_IQ_M16_V2"] == "1" else "zero")
                           for kw in v2_kwargs_seen)
                   and [kw["env_extra"]["B70_MUSE_IQ_M16_V2"] for kw in v2_kwargs_seen] == ["0", "1", "1", "0"]
                   and [j[0] for j in v2_kwargs_seen[0]["jobs"]] == list(QUALITY_PROMPT_KEYS)
                   and all(j[2] == IQ_M16_V2_GEN for j in v2_kwargs_seen[0]["jobs"])
                   and len(v2_prof_seen) == 2 and all(kw.get("kv") == "f16" and kw["env_extra"]["B70_PROF"] == "1"
                                                    and kw.get("expected_fp4_global_fmt") == "off"
                                                    and kw.get("expected_dispatch_records") == 1 for kw in v2_prof_seen),
                   "iq_m16_v2 uses DF2 --draft --spec 15 --kv f16 ABBA 0,1,1,0, STATS=1, expected_fp4_global_fmt='off', stdin-serve prof")

                for mut_v, key_v in (
                    ("b0_packs_zero", "packs_saved_gate_ok"),
                    ("a0_packs_pos", "packs_saved_gate_ok"),
                    ("packs_list_short", "packs_saved_gate_ok"),
                    ("missing_v2_stats", "packs_saved_gate_ok"),
                    ("v2_banner_bad", "packs_saved_gate_ok"),
                    ("rep_b", "repeat_b0_b1_ok"),
                    ("vram_b", "vram_check"),
                ):
                    g_ns["run_serve_arm"] = _v2_serve_factory(mut_v)
                    rm_v = run_iq_m16_v2_section(fake_models_args, ld)
                    ck(not rm_v["pass"] and (not rm_v[key_v]["ok"] if key_v == "vram_check" else not rm_v[key_v]),
                       f"iq_m16_v2 fails closed on {mut_v} ({key_v} False)")
                g_ns["run_serve_arm"] = _v2_serve_factory("sha_diff_b")
                r_shad = run_iq_m16_v2_section(fake_models_args, ld)
                ck(not r_shad["pass"] and not r_shad["sha_exact"] and r_shad["repeatability_ok"],
                   "iq_m16_v2 hard-gates cross-arm sha_exact separately from A/B self-repeatability")
                g_ns["run_serve_arm"] = _v2_serve_factory("deg_b")
                r_degb = run_iq_m16_v2_section(fake_models_args, ld)
                ck(not r_degb["pass"] and not r_degb["quality_ok"] and r_degb["repeatability_ok"],
                   "iq_m16_v2 hard-gates degenerate B quality even when B self-repeatability holds")
                for pmv in ("prof_missing_qkv", "prof_launch_increase", "prof_gate_fail", "prof_prefill_only"):
                    g_ns["run_serve_arm"] = _v2_serve_factory(pmv)
                    rmv = run_iq_m16_v2_section(fake_models_args, ld)
                    ck(not rmv["pass"] and not rmv["prof_ok"], f"iq_m16_v2 fails on prof {pmv}")
                g_ns["run_serve_arm"] = lambda **kw: _fake_serve_row(kw, 1000.0, lambda n, gn: [1] * gn)
                g_ns["run_oneshot_prof_arm"] = lambda **kw: _fake_prof_ok(**kw)

                # (b) iq_prefill GSQ P2048 non-regression vs 2019.47 baseline, --kv f16, 0.0 GiB.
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
                    elif mut == "v2_packs_nonzero" and "_B0_" in lname:
                        r["iq_m16_v2_packs_saved"] = 5
                        r["iq_m16_v2_packs_saved_all"] = [5]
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
                    ip_prof_fmt_seen.append((kw.get("expected_fp4_global_fmt"), kw.get("expected_iq_m16_v2")))
                    return _fake_prof_ok(**kw)

                g_ns["run_serve_arm"] = _pf_serve_factory()
                g_ns["run_oneshot_prof_arm"] = _ip_prof_rec
                args_ip = argparse.Namespace(**{**vars(fake_models_args)})
                r_ip = run_iq_prefill_section(args_ip, ld)
                ck(ip_fmt_seen and set(ip_fmt_seen) == {"off"}
                   and ip_prof_fmt_seen and set(ip_prof_fmt_seen) == {("off", 1)},
                   "iq_prefill passes expected_fp4_global_fmt='off' and expected_iq_m16_v2=1 (serve + prof)")
                ck(r_ip["pass"] and r_ip["wave2at_baseline_tok_s"] == 2019.47
                   and r_ip["non_regression_ok"] and r_ip["fp4_pf_slab_dispatches_zero_ok"] and r_ip["iq_m16_v2_zero_ok"]
                   and r_ip["dispatches_positive_ok"] and r_ip["vram_check"]["delta_gib"] == 0.0
                   and r_ip["cross_arm_bit_exact_ok"] and hasattr(args_ip, "_iq_prefill_gemm_v2_0_ref"),
                   "iq_prefill non-regression sanity >=0.99*2019.47 tok/s with --kv f16, zero counters, 0.0 GiB VRAM")
                for mp, fp_key in (("below_baseline", "non_regression_ok"), ("slab_nonzero", "pass"),
                                   ("v2_packs_nonzero", "pass"), ("zero_strip", "dispatches_positive_ok"),
                                   ("b_rep", "b_rep_ok")):
                    g_ns["run_serve_arm"] = _pf_serve_factory(mp)
                    rp_bad = run_iq_prefill_section(args_ip, ld)
                    ck(not rp_bad["pass"] and not rp_bad[fp_key], f"iq_prefill fails closed on {mp}")
                g_ns["run_serve_arm"] = _pf_serve_factory("vram")
                r_v_ip = run_iq_prefill_section(args_ip, ld)
                ck(not r_v_ip["pass"] and not r_v_ip["vram_check"]["ok"], "iq_prefill fails on +0.01 GiB VRAM delta")
                g_ns["run_serve_arm"] = _pf_serve_factory()

                # (b2) Optional Track B gqa16_m16 section orchestration (stdin-serve, --kv q8_0, hybrid KV).
                g16_kwargs_seen: list[dict[str, Any]] = []
                g16_prof_seen: list[dict[str, Any]] = []

                def _g16_prof_log_text(fast: str, *, include_attn: bool = True) -> str:
                    attn_ms = 80.0 if fast == "1" else 100.0
                    lines = ["\n[B70_PROF:muse_prefill] steps=64 tokens=32768 (512.00 tok/step) | wall=80.000 ms/step"]
                    if include_attn:
                        lines.append(
                            f"[B70_PROF:muse_prefill] attention                 {attn_ms:6.3f}   0.003   53.06%    104.0      0.92     600.0")
                    return "\n".join(lines) + "\n"

                def _fake_g16_serve(kw: dict[str, Any], mut: str | None = None) -> dict[str, Any]:
                    lname = Path(kw["log_path"]).name
                    is_prof = kw.get("env_extra", {}).get("B70_PROF") == "1"
                    if is_prof:
                        fast = kw["env_extra"].get("B70_MUSE_GQA16_M16_FAST", "0")
                        lp = Path(kw["log_path"])
                        lp.parent.mkdir(parents=True, exist_ok=True)
                        lp.write_text(_g16_prof_log_text(fast, include_attn=(mut != "prof_missing_attn")), encoding="utf-8")
                    dec_map = {"A0": 40.0, "B0": 45.0, "B1": 46.0, "A1": 40.5}
                    if mut == "slow_b":
                        dec_map = {"A0": 40.0, "B0": 38.0, "B1": 38.5, "A1": 40.5}
                    dec_tps = next((v for k, v in dec_map.items() if f"_{k}_" in lname), 40.0)
                    r = _fake_serve_row(kw, 700.0, lambda name, gn: [4242 + i for i in range(gn)], dec_tps=dec_tps)
                    if is_prof:
                        if mut == "prof_gate_fail":
                            r["gate_ok"] = False
                        return r
                    if mut == "b0_g16_zero" and "_B0_" in lname:
                        r["gqa16_m16_dispatches"] = 0
                        r["gqa16_m16_dispatches_all"] = [0]
                        _regate(r, kw)
                    elif mut == "a0_g16_pos" and "_A0_" in lname:
                        r["gqa16_m16_dispatches"] = 7
                        r["gqa16_m16_dispatches_all"] = [7]
                        _regate(r, kw)
                    elif mut == "g16_list_short" and "_B0_" in lname:
                        r["gqa16_m16_dispatches_all"] = []  # row gate_ok left True: section gate must catch len!=jobs
                    elif mut == "missing_g16_stats" and "_B0_" in lname:
                        r["gqa16_m16_dispatches"] = None
                        r["gqa16_m16_dispatches_all"] = []
                    elif mut == "g16_banner" and "_B0_" in lname:
                        r["banner_gqa16_m16"] = {"gqa16_m16_fast": 0}
                    elif mut == "vram_b" and "_B0_" in lname:
                        r["vram_gib"] = 12.30
                    elif mut == "deg_b" and ("_B0_" in lname or "_B1_" in lname):
                        r["jobs"]["P32768"] = _synthetic_job([777] * 64, 64)
                    return r

                def _g16_serve_factory(mut: str | None = None):
                    def _inner(**kw: Any) -> dict[str, Any]:
                        if kw.get("env_extra", {}).get("B70_PROF") == "1":
                            g16_prof_seen.append(kw)
                        else:
                            g16_kwargs_seen.append(kw)
                        return _fake_g16_serve(kw, mut)
                    return _inner

                g_ns["run_serve_arm"] = _g16_serve_factory()
                g_ns["run_oneshot_prof_arm"] = lambda **kw: (_ for _ in ()).throw(
                    AssertionError("gqa16_m16 B70_PROF must use stdin run_serve_arm, not run_oneshot_prof_arm"))
                bms.decode_tokens = _decode_v2  # type: ignore[assignment]
                r_g16 = run_gqa16_m16_section(fake_models_args, ld)
                ck(r_g16["pass"] and r_g16["speed_gate_mean_b_gt_a"] and r_g16["gqa16_m16_dispatch_gate_ok"]
                   and r_g16["summary"]["mean_a"] == 40.25 and r_g16["summary"]["mean_b"] == 45.5
                   and r_g16["vram_check"]["ok"] and r_g16["vram_check"]["delta_gib"] == 0.0
                   and r_g16["quality_vs_control"]["pass"] and r_g16["prof_ok"]
                   and r_g16["prof_attention_ms_delta"]["ms_per_step_0"] == 100.0
                   and r_g16["prof_attention_ms_delta"]["ms_per_step_1"] == 80.0
                   and r_g16["prof_attention_ms_delta"]["delta_ms"] == -20.0
                   and r_g16["prof_gqa16_m16_dispatch_gate_ok"],
                   "gqa16_m16 happy path passes decode speed, dispatches, VRAM 0.0, quality and stdin-serve prof attention delta")
                ck(len(g16_kwargs_seen) == 4
                   and all(kw["kv"] == "q8_0" and kw["ctx"] == 65536 and kw["mode"] == "balanced"
                           and kw["model"] == fake_models_args.q4_model and kw["draft"] == fake_models_args.drafter
                           and "--spec" in kw["extra_args"] and "15" in kw["extra_args"]
                           and kw["env_extra"]["B70_MUSE_HYBRID_KV"] == "1"
                           and kw["env_extra"]["B70_MUSE_HOST_EMBED"] == "1"
                           and kw["env_extra"]["B70_MUSE_GLOBAL_KV_FP4"] == "0"
                           and kw["env_extra"]["B70_MUSE_GQA16_M16_STATS"] == "1"
                           and kw.get("expected_fp4_global_fmt") == "off"
                           and kw.get("expected_dispatch_records") == 1
                           and kw.get("expected_gqa16_m16_dispatches") == ("positive" if kw["env_extra"]["B70_MUSE_GQA16_M16_FAST"] == "1" else "zero")
                           and len(kw["jobs"]) == 1 and kw["jobs"][0][0] == "P32768"
                           and len(kw["jobs"][0][1]) == 32768 and kw["jobs"][0][2] == 64
                           for kw in g16_kwargs_seen)
                   and [kw["env_extra"]["B70_MUSE_GQA16_M16_FAST"] for kw in g16_kwargs_seen] == ["0", "1", "1", "0"]
                   and len(g16_prof_seen) == 2 and all(kw.get("kv") == "q8_0" and kw.get("ctx") == 65536
                                                     and kw.get("env_extra", {}).get("B70_PROF") == "1"
                                                     and "--tokens" not in kw.get("extra_args", [])
                                                     and kw.get("expected_fp4_global_fmt") == "off"
                                                     for kw in g16_prof_seen),
                   "gqa16_m16 uses UD-Q4_K_XL --kv q8_0, HYBRID_KV=1, HOST_EMBED=1, --draft --spec 15, P32768/ctx65536/gen64, ABBA 0,1,1,0")

                for mut_g, key_g in (
                    ("b0_g16_zero", "gqa16_m16_dispatch_gate_ok"),
                    ("a0_g16_pos", "gqa16_m16_dispatch_gate_ok"),
                    ("g16_list_short", "gqa16_m16_dispatch_gate_ok"),
                    ("missing_g16_stats", "gqa16_m16_dispatch_gate_ok"),
                    ("g16_banner", "gqa16_m16_dispatch_gate_ok"),
                    ("vram_b", "vram_check"),
                ):
                    g_ns["run_serve_arm"] = _g16_serve_factory(mut_g)
                    rmg = run_gqa16_m16_section(fake_models_args, ld)
                    ck(not rmg["pass"] and (not rmg[key_g]["ok"] if key_g == "vram_check" else not rmg[key_g]),
                       f"gqa16_m16 fails closed on {mut_g} ({key_g} False)")
                g_ns["run_serve_arm"] = _g16_serve_factory("slow_b")
                ck(not run_gqa16_m16_section(fake_models_args, ld)["speed_gate_mean_b_gt_a"]
                   and not run_gqa16_m16_section(fake_models_args, ld)["pass"],
                   "gqa16_m16 fails when mean_b <= mean_a decode tok/s")
                for pmut_g in ("prof_missing_attn", "prof_gate_fail"):
                    g_ns["run_serve_arm"] = _g16_serve_factory(pmut_g)
                    ck(not run_gqa16_m16_section(fake_models_args, ld)["pass"],
                       f"gqa16_m16 fails when serve B70_PROF arm fails ({pmut_g})")
                g_ns["run_serve_arm"] = _g16_serve_factory()
                g_ns["run_oneshot_prof_arm"] = lambda **kw: _fake_prof_ok(**kw)

                # (c) quality section on GSQ defaults (--kv f16) + live NIAH gen=256.
                q_niah_state = {"legacy_off": "good", "defaults": "good"}
                q_envs: list[dict[str, str]] = []
                q_niah_gens: list[int] = []

                def _fake_q_serve(kw: dict[str, Any], slab_bad: bool = False) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    q_envs.append(dict(ee))
                    for nm, _ids, gn in kw["jobs"]:
                        if nm == "niah":
                            q_niah_gens.append(gn)
                    is_legacy = ee.get("B70_MUSE_IQ_M16_V2") == "0"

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
                           and q_niah_gens == [256, 256] and niah_calls_seen == [NIAH_MIN_TOKENS]
                           and all(e.get("B70_MUSE_FP4_PF_SLAB_STATS") == "1" for e in q_envs),
                   "quality verifies GSQ Balanced greedy code/math/prose + live NIAH gen=256 on defaults")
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

                # (d) ll_parity Lossless IQ_M16_V2=0 vs 1 exact SHA + all 6 fast counters zero.
                def _fake_ll_serve(kw: dict[str, Any], mutate: str | None = None) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    is_one = ee.get("B70_MUSE_IQ_M16_V2") == "1"
                    base = (1000 if (mutate == "sha" and is_one) else 700)
                    row = _fake_serve_row(kw, 900.0, lambda n, gn: list(range(base, base + gn)))
                    if mutate == "v2_packs":
                        row["iq_m16_v2_packs_saved"] = 5
                        row["iq_m16_v2_packs_saved_all"] = [5] * len(kw["jobs"])
                    elif mutate == "v2_disp":
                        row["iq_m16_v2_dispatches"] = 3
                        row["iq_m16_v2_dispatches_all"] = [3] * len(kw["jobs"])
                    elif mutate == "slab_disp":
                        row["fp4_pf_slab_dispatches"] = 5
                        row["fp4_pf_slab_dispatches_all"] = [5] * len(kw["jobs"])
                    elif mutate == "m16_disp":
                        row["iq_m16_dispatches"] = 4
                        row["iq_m16_dispatches_all"] = [4] * len(kw["jobs"])
                    elif mutate == "strip_disp":
                        row["iq_strip_dispatches"] = 6
                        row["iq_strip_dispatches_all"] = [6] * len(kw["jobs"])
                    elif mutate == "narrow_disp":
                        row["q8p_narrow_dispatches"] = 3
                        row["q8p_narrow_dispatches_all"] = [3] * len(kw["jobs"])
                    elif mutate == "v2_banner":
                        row["banner_iq_m16_v2"] = {"iq_m16_v2": 1}
                    return row

                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw)
                ll_envs: list[dict[str, str]] = []

                def _ll_rec(**kw: Any) -> dict[str, Any]:
                    ll_envs.append(dict(kw["env_extra"]))
                    return _fake_ll_serve(kw)
                g_ns["run_serve_arm"] = _ll_rec
                r_ll = run_ll_parity_section(fake_models_args, ld)
                ck(r_ll["pass"] and r_ll["sha256_exact_match"] and r_ll["iq_m16_v2_banners"] == [0, 1]
                   and r_ll["all_counters_zero"] and r_ll["dispatches_values"] == [0, 0]
                   and r_ll["iq_m16_dispatches_values"] == [0, 0] and r_ll["iq_m16_v2_dispatches_values"] == [0, 0]
                   and r_ll["iq_m16_v2_packs_saved_values"] == [0, 0]
                   and r_ll["q8p_narrow_dispatches_values"] == [0, 0] and r_ll["fp4_pf_slab_dispatches_values"] == [0, 0]
                   and [e["B70_MUSE_IQ_M16_V2"] for e in ll_envs] == ["0", "1"]
                   and all(e.get("B70_MUSE_IQ_M16_V2_STATS") == "1" for e in ll_envs),
                   "ll_parity compares IQ_M16_V2=0 vs 1 Lossless 0-ULP with exact SHA and all 6 fast counters 0")
                for mut_l in ("sha", "v2_packs", "v2_disp", "slab_disp", "m16_disp", "strip_disp", "narrow_disp", "v2_banner"):
                    g_ns["run_serve_arm"] = (lambda m: lambda **kw: _fake_ll_serve(kw, m))(mut_l)
                    ck(not run_ll_parity_section(fake_models_args, ld)["pass"],
                       f"ll_parity fails closed on {mut_l}")

                # (e) golden UD-Q5_K_XL & UD-Q4_K_XL Lossless SHAs + DF2 parity + all fast counters zero.
                def _fake_golden_serve(kw: dict[str, Any], bad_code: bool = False,
                                       bad_m16: bool = False, bad_slab: bool = False,
                                       bad_v2: bool = False, bad_strip: bool = False) -> dict[str, Any]:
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
                    if bad_v2:
                        row["iq_m16_v2_packs_saved"] = 1
                        row["iq_m16_v2_packs_saved_all"] = [1] * len(jobs)
                    if bad_strip:
                        row["iq_strip_dispatches"] = 4
                        row["iq_strip_dispatches_all"] = [4] * len(jobs)
                    return row

                def _g_rec(**flags: bool):
                    def _inner(**kw: Any) -> dict[str, Any]:
                        r = _fake_golden_serve(kw, **flags)
                        if any(flags.values()):
                            _regate(r, kw)
                        return r
                    return _inner

                g_ns["run_serve_arm"] = _g_rec()
                r_g = run_golden_section(fake_models_args, ld)
                ck(r_g["pass"] and all(v["pass"] and v["shas_ok"] and v["df2_parity"] and v["all_fast_counters_zero"]
                                       and v["iq_m16_dispatches_zero"] and v["fp4_pf_slab_dispatches_zero"] and v["iq_m16_v2_zero"]
                                       for v in r_g["models"].values()),
                   "golden UD-Q5/Q4 Lossless SHAs + DF2 parity pass with all fast counters == 0")
                for fkw in ({"bad_code": True}, {"bad_m16": True}, {"bad_slab": True}, {"bad_v2": True}, {"bad_strip": True}):
                    g_ns["run_serve_arm"] = _g_rec(**fkw)
                    ck(not run_golden_section(fake_models_args, ld)["pass"], f"golden fails on {fkw}")

                golden_launch_calls: list[str] = []
                g_ns["run_serve_arm"] = lambda **kw: (golden_launch_calls.append(str(kw["log_path"])),
                                                     _fake_golden_serve(kw))[1]
                try:
                    run_golden_section(argparse.Namespace(**{**vars(fake_models_args), "ctx": 4099}), ld)
                    ck(False, "golden with ctx < prompt+gen must raise ValueError")
                except ValueError:
                    ck(golden_launch_calls == [], "golden context budget checked before any serve launch")

                # (f) rollback: 6 rollback levers + TOTAL_NEW_GPU_FAULTS=0 + per-job record counts.
                g_ns["journal_faults_since_or_raise"] = lambda cur: []
                _FAULT_STATS["stderr_faults"] = 0

                def _fake_rb_serve(kw: dict[str, Any], diff_kind: str | None = None) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    lname = Path(kw["log_path"]).name

                    def _gen(name: str, gn: int) -> list[int]:
                        gen = (_tokens_for_pf(name, gn)
                               if lname in ("rollback_gemm_v2_0.log", "rollback_gemm_v2_0_ref.log") and name == "P2048"
                               else [10000 + i for i in range(gn)])
                        tag = None
                        if lname == "rollback_iq_m16_v2_0.log":
                            tag = "iq_m16_v2"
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

                g_ns["run_serve_arm"] = _pf_serve_factory()
                args_cache = argparse.Namespace(**vars(fake_models_args))
                ck(run_iq_prefill_section(args_cache, ld)["pass"], "cache-builder iq_prefill passes")

                rb_names = {"iq_m16_v2_0_rollback", "iq_m16_fast_0_rollback", "iq_strip_gemm_v2_0_rollback",
                            "narrow_wk_0_rollback", "chain_all_0_rollback", "iq_strip_q8p_0_rollback"}
                rb_fmt_seen: list[tuple[str, Any]] = []

                def _rb_fmt_rec(**kw: Any) -> dict[str, Any]:
                    rb_fmt_seen.append((Path(kw["log_path"]).name, kw.get("expected_fp4_global_fmt")))
                    return _fake_rb_serve(kw)
                g_ns["run_serve_arm"] = _rb_fmt_rec
                r_rb = run_rollback_section(args_cache, ld)
                ck(rb_fmt_seen and all(v == "off" for _ln, v in rb_fmt_seen),
                   "rollback passes expected_fp4_global_fmt='off' symmetrically on all rollback arms and refs")
                ck(r_rb["pass"] and set(r_rb["checks"]) == rb_names
                   and all(c["pass"] and c["parity_vs_ref"] for c in r_rb["checks"].values())
                   and r_rb["checks"]["iq_m16_v2_0_rollback"]["iq_m16_v2"] == 0
                   and r_rb["checks"]["iq_m16_v2_0_rollback"]["iq_m16_v2_packs_saved"] == 0
                   and r_rb["checks"]["iq_m16_v2_0_rollback"]["iq_m16_v2_dispatches"] == 0
                   and r_rb["checks"]["iq_m16_v2_0_rollback"]["v2_0_records_ok"]
                   and r_rb["checks"]["iq_strip_gemm_v2_0_rollback"]["ref_source"] == "iq_prefill_GEMM_V2_0_A0_and_A1"
                   and r_rb["checks"]["iq_m16_fast_0_rollback"]["iq_m16_fast"] == 0
                   and r_rb["checks"]["narrow_wk_0_rollback"]["narrow_wk"] == 0
                   and r_rb["checks"]["chain_all_0_rollback"]["chain_all"] == 0
                   and r_rb["checks"]["iq_strip_q8p_0_rollback"]["iq_strip_q8p"] == 0
                   and r_rb["total_new_gpu_faults"] == 0 and r_rb["journal_faults"] == 0
                   and r_rb["cumulative_stderr_faults"] == 0 and r_rb["faults_ok"],
                   "rollback passes all 6 checks (IQ_M16_V2=0, IQ_M16_FAST=0, GEMM_V2=0, NARROW_WK=0, CHAIN_ALL=0, IQ_STRIP_Q8P=0) + 0 faults")

                rb_alone_args = argparse.Namespace(**{k: v for k, v in vars(fake_models_args).items()
                                                      if not k.startswith("_")})
                r_rb_alone = run_rollback_section(rb_alone_args, ld)
                ck(r_rb_alone["pass"]
                   and r_rb_alone["checks"]["iq_m16_v2_0_rollback"]["ref_source"] == "matched_local_iq_m16_v2_0_ref"
                   and r_rb_alone["checks"]["iq_m16_fast_0_rollback"]["ref_source"] == "matched_local_iq_m16_fast_0_ref"
                   and r_rb_alone["checks"]["iq_strip_gemm_v2_0_rollback"]["ref_source"] == "matched_local_gemm_v2_0_ref",
                   "standalone rollback runs matched local IQ_M16_V2=0, IQ_M16_FAST=0 and GEMM_V2=0 references and passes")

                # Astra P2-6: v2=0 rollback also compared against --baseline-binary when supplied (+ pinned SHA).
                base_file = Path(ld) / "baseline_engine_st"
                base_file.write_bytes(b"wave2au-baseline-binary-stub")
                base_sha = sha256_file(base_file)
                rb_base_args = argparse.Namespace(**{
                    **vars(rb_alone_args), "baseline_binary": base_file, "baseline_binary_sha256": base_sha})
                g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)
                r_rb_base = run_rollback_section(rb_base_args, ld)
                ck(r_rb_base["pass"]
                   and r_rb_base["checks"]["iq_m16_v2_0_rollback"]["parity_vs_baseline_binary"] is True
                   and r_rb_base["checks"]["iq_m16_v2_0_rollback"]["baseline_parity_ok"] is True
                   and r_rb_base["checks"]["iq_m16_v2_0_rollback"]["baseline_sha_ok"] is True
                   and r_rb_base["checks"]["iq_m16_v2_0_rollback"]["baseline_binary"] == str(base_file),
                   "rollback compares v2=0 against baseline_binary when supplied and passes on matching tokens")

                def _rb_base_diff(**kw: Any) -> dict[str, Any]:
                    row = _fake_rb_serve(kw)
                    if Path(kw["log_path"]).name == "rollback_iq_m16_v2_0_baseline_bin.log":
                        for j in row["jobs"].values():
                            ids = list(j["gen_ids"])
                            ids[0] += 1
                            j["gen_ids"] = ids
                            j["sha256"] = sha_ids(ids)
                            j["sha12"] = j["sha256"][:12]
                    return row
                g_ns["run_serve_arm"] = _rb_base_diff
                r_rb_base_bad = run_rollback_section(rb_base_args, ld)
                ck(not r_rb_base_bad["pass"]
                   and not r_rb_base_bad["checks"]["iq_m16_v2_0_rollback"]["pass"]
                   and r_rb_base_bad["checks"]["iq_m16_v2_0_rollback"]["parity_vs_ref"] is True
                   and r_rb_base_bad["checks"]["iq_m16_v2_0_rollback"]["parity_vs_baseline_binary"] is False,
                   "rollback fails closed when v2=0 differs from baseline_binary even with same-binary parity")
                rb_badsha_args = argparse.Namespace(**{**vars(rb_base_args), "baseline_binary_sha256": "0" * 64})
                g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)
                r_rb_badsha = run_rollback_section(rb_badsha_args, ld)
                ck(not r_rb_badsha["pass"] and r_rb_badsha["checks"]["iq_m16_v2_0_rollback"]["baseline_sha_ok"] is False,
                   "rollback fails closed on baseline binary SHA-256 mismatch")

                # Astra P2-7: record baseline_sha256; reject self-certifying identical candidate/baseline SHA;
                # honor baseline_sha256 pin on run_rollback_section and expose --baseline-sha256 on CLI.
                cand_p27 = Path(ld) / "cand_engine_p27"
                cand_p27.write_bytes(b"candidate-wave2av-binary-bytes-p27")
                copy_p27 = Path(ld) / "cand_engine_p27_copy"
                copy_p27.write_bytes(cand_p27.read_bytes())
                rb_ident_args = argparse.Namespace(**{
                    **vars(rb_alone_args), "binary": cand_p27, "baseline_binary": copy_p27})
                r_rb_ident = run_rollback_section(rb_ident_args, ld)
                ck(not r_rb_ident["pass"] and r_rb_ident["baseline_sha256"] == sha256_file(cand_p27)
                   and r_rb_ident["checks"]["iq_m16_v2_0_rollback"]["baseline_sha256"] == sha256_file(cand_p27)
                   and r_rb_ident["checks"]["iq_m16_v2_0_rollback"]["baseline_sha_ok"] is False
                   and not r_rb_ident["checks"]["iq_m16_v2_0_rollback"]["pass"],
                   "rollback records baseline_sha256 and rejects identical candidate/baseline SHA-256")
                rb_pin_p27_args = argparse.Namespace(**{**vars(rb_base_args), "baseline_sha256": "e" * 64})
                r_rb_pin_p27 = run_rollback_section(rb_pin_p27_args, ld)
                ck(not r_rb_pin_p27["pass"]
                   and r_rb_pin_p27["checks"]["iq_m16_v2_0_rollback"]["baseline_sha_ok"] is False
                   and build_parser().parse_args(["--baseline-sha256", "a" * 64]).baseline_sha256 == "a" * 64,
                   "rollback rejects baseline_sha256 pin mismatch and CLI exposes --baseline-sha256")
                g_ns["run_serve_arm"] = _rb_fmt_rec

                for which_w in ("run", "ref"):
                    def _make_rb_recs_bad(w: str):
                        def _inner(**kw: Any) -> dict[str, Any]:
                            r = _fake_rb_serve(kw)
                            lname = Path(kw["log_path"]).name
                            if (w == "run" and lname == "rollback_nw_0.log") or (w == "ref" and lname == "rollback_nw_0_ref.log"):
                                r["q8p_narrow_dispatches_all"] = [0, 0]
                            if (w == "run" and lname == "rollback_iq_m16_v2_0.log") or (w == "ref" and lname == "rollback_iq_m16_v2_0_ref.log"):
                                r["iq_m16_v2_packs_saved_all"] = [0, 0, 0, 0]
                            return r
                        return _inner
                    g_ns["run_serve_arm"] = _make_rb_recs_bad(which_w)
                    r_recs_bad = run_rollback_section(args_cache, ld)
                    ck(not r_recs_bad["pass"]
                       and not r_recs_bad["checks"]["narrow_wk_0_rollback"]["pass"]
                       and r_recs_bad["checks"]["narrow_wk_0_rollback"]["nw0_records_ok"] is False
                       and not r_recs_bad["checks"]["iq_m16_v2_0_rollback"]["pass"]
                       and r_recs_bad["checks"]["iq_m16_v2_0_rollback"]["v2_0_records_ok"] is False,
                       f"rollback per-job record count gate rejects wrong-length zero lists on {which_w}")

                def _rb_banner_mut(kw: dict[str, Any], bad: str) -> dict[str, Any]:
                    r = _fake_rb_serve(kw)
                    lname = Path(kw["log_path"]).name
                    if bad == "v2_banner1" and lname == "rollback_iq_m16_v2_0.log":
                        r["banner_iq_m16_v2"] = {"iq_m16_v2": 1}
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
                    ("v2_banner1", "iq_m16_v2_0_rollback"),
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
                    ("iq_m16_v2", "iq_m16_v2_0_rollback"), ("m16", "iq_m16_fast_0_rollback"),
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
                       "rollback fails closed on stderr faults with journal=0, stderr=2")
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

            with tempfile.TemporaryDirectory(prefix="muse_2av_close_") as td:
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

            with tempfile.TemporaryDirectory(prefix="muse_2av_recv_st_") as td_r:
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
                           "close() _reap_attempted skips redundant second terminate/wait cycle in finally")
                finally:
                    g_ns["time"] = orig_time_mod  # type: ignore[assignment]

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

                # Ordinary @@ERR wrapped by BenchServe as "Engine error: ..." is not a GPU fault.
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
                           "ordinary @@ERR 'Engine error: bad request' wrapper stripped, not misclassified as GPU fault")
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

                # Astra P1-6: incomplete `DEVICE_` + `LOST\n` split across separate shutdown drains.
                lp_sp = Path(td_r) / "split_fault.log"
                lp_sp.write_text("", encoding="utf-8")
                rfd_sp, wfd_sp = os.pipe()
                r_pipe_sp = os.fdopen(rfd_sp, "rb", closefd=True)
                w_pipe_sp = os.fdopen(wfd_sp, "wb", closefd=True)
                db_sp = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_sp, "st-cur",
                                           expected_kv="f16", expected_tp=1, skip_live_journal=True)
                db_sp.proc = type("_SplitShimProc", (), {
                    "pid": 424250, "stdin": None, "stdout": r_pipe_sp, "returncode": None,
                    "poll": lambda self: None,
                })()  # type: ignore[assignment]
                try:
                    w_pipe_sp.write(b"nonfault prefix DEVICE_")
                    w_pipe_sp.flush()
                    db_sp._drain_stdout_and_check_faults()  # must NOT raise on incomplete line yet
                    partial_kept = db_sp._stdout_partial == b"nonfault prefix DEVICE_" and db_sp.live_stdout_faults == 0
                    w_pipe_sp.write(b"LOST\n")
                    w_pipe_sp.flush()
                    try:
                        db_sp._drain_stdout_and_check_faults()
                        ck(False, "split DEVICE_ + LOST\\n across drains must raise GpuFaultError")
                    except GpuFaultError:
                        ck(partial_kept and db_sp._stdout_partial == b""
                           and db_sp.live_stdout_fault_lines[-1] == "nonfault prefix DEVICE_LOST",
                           "incomplete stdout line retained across drains and matched once DEVICE_LOST completes")
                finally:
                    r_pipe_sp.close()
                    w_pipe_sp.close()

                # EOF flush: trailing `...DEVICE_LOST` with NO newline at process exit caught by close() final drain.
                lp_eof = Path(td_r) / "eof_fault.log"
                lp_eof.write_text("", encoding="utf-8")
                rfd_eof, wfd_eof = os.pipe()
                r_pipe_eof = os.fdopen(rfd_eof, "rb", closefd=True)
                w_pipe_eof = os.fdopen(wfd_eof, "wb", closefd=True)
                db_eof = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_eof, "st-cur",
                                            expected_kv="f16", expected_tp=1, close_timeout_s=0.05,
                                            skip_live_journal=True)
                db_eof.proc = type("_EofShimProc", (), {
                    "pid": 424251, "stdin": None, "stdout": r_pipe_eof, "returncode": 0,
                    "poll": lambda self: 0,
                })()  # type: ignore[assignment]
                try:
                    w_pipe_eof.write(b"ZE_RESULT_ERROR_DEVICE_")
                    w_pipe_eof.flush()
                    db_eof._drain_stdout_and_check_faults()  # buffered incomplete fragment
                    w_pipe_eof.write(b"LOST")
                    w_pipe_eof.flush()
                    w_pipe_eof.close()  # EOF, still no trailing newline
                    try:
                        db_eof.close()
                        ck(False, "EOF trailing partial DEVICE_LOST without newline must raise in close()")
                    except GpuFaultError:
                        ck(db_eof.proc is None and db_eof.latched_fault is not None
                           and any("ZE_RESULT_ERROR_DEVICE_LOST" in ln for ln in db_eof.live_stdout_fault_lines),
                           "close() flushes incomplete stdout tail at EOF and raises latched GpuFaultError")
                finally:
                    try:
                        w_pipe_eof.close()
                    except OSError:
                        pass
                    try:
                        r_pipe_eof.close()
                    except OSError:
                        pass

                # Astra P1-1a: `DEVICE_` retained by drain joined with `LOST\n` read by _recv (and reverse).
                rfd_s1, wfd_s1 = os.pipe()
                r_pipe_s1 = os.fdopen(rfd_s1, "rb", closefd=True)
                w_pipe_s1 = os.fdopen(wfd_s1, "wb", closefd=True)
                lp_s1 = Path(td_r) / "split_drain_recv.log"
                lp_s1.write_text("", encoding="utf-8")
                db_s1 = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_s1, "st-cur",
                                           expected_kv="f16", expected_tp=1, skip_live_journal=True)
                db_s1.proc = type("_S1Proc", (), {
                    "pid": 424252, "stdin": None, "stdout": r_pipe_s1, "returncode": None,
                    "poll": lambda self: None,
                })()  # type: ignore[assignment]
                try:
                    w_pipe_s1.write(b"ze nonfault tail DEVICE_")
                    w_pipe_s1.flush()
                    db_s1._drain_stdout_and_check_faults()
                    kept_s1 = db_s1._stdout_partial == b"ze nonfault tail DEVICE_" and db_s1.live_stdout_faults == 0
                    w_pipe_s1.write(b"LOST\n")
                    w_pipe_s1.flush()
                    try:
                        got_s1 = db_s1._recv(time.monotonic() + 2.0)
                        ck(False, f"DEVICE_ from drain + LOST\\n from _recv must raise, got {got_s1!r}")
                    except GpuFaultError:
                        ck(kept_s1 and db_s1.live_stdout_fault_lines[-1] == "ze nonfault tail DEVICE_LOST",
                           "stdout fault DEVICE_ in drain + LOST\\n in _recv joins and raises GpuFaultError")
                    # Reverse boundary: partial `DEVICE_` left by a _recv timeout joined by a later drain.
                    w_pipe_s1.write(b"timeout tail DEVICE_")
                    w_pipe_s1.flush()
                    try:
                        db_s1._recv(time.monotonic() + 0.05)
                        ck(False, "incomplete DEVICE_ without newline must time out in _recv")
                    except TimeoutError:
                        pass
                    w_pipe_s1.write(b"LOST\n")
                    w_pipe_s1.flush()
                    try:
                        db_s1._drain_stdout_and_check_faults()
                        ck(False, "partial left by _recv timeout + LOST\\n in drain must raise")
                    except GpuFaultError:
                        ck(any("timeout tail DEVICE_LOST" in ln for ln in db_s1.live_stdout_fault_lines),
                           "partial stdout fragment from _recv timeout is completed and caught by drain")
                finally:
                    r_pipe_s1.close()
                    w_pipe_s1.close()

                # Astra P1-1b: 4 MiB+ newline-less partial line followed by DEVICE_LOST\n, plus oversized
                # tail capping that still catches boundary-straddling DEVICE_LOST.
                big_file = Path(td_r) / "big_partial_stdout.bin"
                big_head = b"Q" * (4 * 1024 * 1024 + 8192)
                big_file.write_bytes(big_head)
                f_big = open(big_file, "rb", buffering=0)
                db_big = DeadlineBenchServe(["python3", "-c", "pass"], {}, Path(td_r) / "big_partial.log",
                                            "st-cur", expected_kv="f16", expected_tp=1, skip_live_journal=True)
                db_big.proc = type("_BigProc", (), {
                    "pid": 424253, "stdin": None, "stdout": f_big, "returncode": None,
                    "poll": lambda self: None,
                })()  # type: ignore[assignment]
                try:
                    db_big._drain_stdout_and_check_faults(max_bytes=4 * 1024 * 1024)
                    kept_big = 0 < len(db_big._stdout_partial) <= 4 * 1024 * 1024 and db_big.live_stdout_faults == 0
                    with open(big_file, "ab", buffering=0) as f_app:
                        f_app.write(b" DEVICE_LOST\n")
                    try:
                        db_big._drain_stdout_and_check_faults(max_bytes=4 * 1024 * 1024)
                        ck(False, "4 MiB+ newline-less partial + DEVICE_LOST\\n must raise on next drain")
                    except GpuFaultError:
                        ck(kept_big and db_big.live_stdout_fault_lines[-1].endswith("DEVICE_LOST"),
                           "4 MiB+ newline-less partial line followed by DEVICE_LOST\\n raises GpuFaultError")
                finally:
                    f_big.close()

                # Oversized tail cap with small max_bytes retains bounded tail and >=256B sliding overlap.
                rfd_cap, wfd_cap = os.pipe()
                r_pipe_cap = os.fdopen(rfd_cap, "rb", closefd=True)
                w_pipe_cap = os.fdopen(wfd_cap, "wb", closefd=True)
                db_cap = DeadlineBenchServe(["python3", "-c", "pass"], {}, Path(td_r) / "cap.log",
                                            "st-cur", expected_kv="f16", expected_tp=1, skip_live_journal=True)
                db_cap.proc = type("_CapProc", (), {
                    "pid": 424254, "stdin": None, "stdout": r_pipe_cap, "returncode": None,
                    "poll": lambda self: None,
                })()  # type: ignore[assignment]
                try:
                    w_pipe_cap.write(b"A" * 8192)
                    w_pipe_cap.flush()
                    caps_ok = True
                    for _ in range(12):
                        db_cap._drain_stdout_and_check_faults(max_bytes=1024)
                        if len(db_cap._stdout_partial) > 1024:
                            caps_ok = False
                    # Also seed partial exactly at max_bytes (old code refused to read further).
                    db_cap._stdout_partial = b"A" * 1024
                    w_pipe_cap.write(b" DEVICE_")
                    w_pipe_cap.flush()
                    db_cap._drain_stdout_and_check_faults(max_bytes=1024)
                    w_pipe_cap.write(b"LOST\n")
                    w_pipe_cap.flush()
                    try:
                        db_cap._drain_stdout_and_check_faults(max_bytes=1024)
                        ck(False, "DEVICE_LOST across capped oversized tail boundary must raise")
                    except GpuFaultError:
                        ck(caps_ok and any(ln.endswith("DEVICE_LOST") for ln in db_cap.live_stdout_fault_lines),
                           "oversized tail cap bounds retained tail and catches boundary-split DEVICE_LOST")
                finally:
                    r_pipe_cap.close()
                    w_pipe_cap.close()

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
        # 12. Real run_oneshot_prof_arm evidence, MAX_TOKENS_CSV_BYTES=120000, stats gates, unreaped_pid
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
                                 emit_v2_stats: bool = True, extra_slab_line: bool = False,
                                 tokens: int = 2461, attn_ms: float = 95.5) -> str:
            slab_on = int(env.get("B70_MUSE_FP4_PF_SLAB", "1"))
            v2_on = int(env.get("B70_MUSE_IQ_M16_V2", "1"))
            lines = [
                "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=1, q2k=1, min_m=256, active=1)",
                "[Muse] IQ m16: iq_m16_fast=1",
                f"[Muse] IQ m16 v2: iq_m16_v2={v2_on}",
                "[Muse] IQ strip gemm: gemm_v2=1",
                f"[Muse] FP4 prefill slab: fp4_pf_slab={slab_on}",
                f"[Muse] fp4_global_fmt={_mock_fp4_fmt(env)}",
                "VRAM = 12.29 GiB",
            ]
            stats_env = dict(env)
            if not emit_slab_stats:
                stats_env["B70_MUSE_FP4_PF_SLAB_STATS"] = "0"
            if not emit_v2_stats:
                stats_env["B70_MUSE_IQ_M16_V2_STATS"] = "0"
            slab_d = 40 if (slab_on == 1 and env.get("B70_MUSE_GLOBAL_KV_FP4") == "1") else 0
            lines.append(_mock_stats_log_lines(stats_env, 1425, 40, 0, slab_d, 0, 0, 0).rstrip("\n"))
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
                    emit_v2_stats=popen_state["err_mode"].get("emit_v2_stats", True),
                    extra_slab_line=popen_state["err_mode"].get("extra_slab_line", False),
                    tokens=len(popen_state.get("prompt_ids") or pids_2461))
            kw["stdout"].write(popen_state["out_bytes"])
            kw["stdout"].flush()
            kw["stderr"].write(err_txt.encode("utf-8"))
            kw["stderr"].flush()
            return p

        with tempfile.TemporaryDirectory(prefix="muse_2av_oneshot_st_") as td12:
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
                    expected_fp4_pf_slab_dispatches="zero",
                    expected_iq_m16_v2=1, expected_iq_m16_v2_dispatches="zero",
                    expected_iq_m16_v2_packs_saved="zero", expected_fp4_global_fmt="off")
                cmd1 = popen_state["cmds"][-1]
                ck(r1["gate_ok"] is True and r1["prof_found"] is True
                   and r1["fp4_pf_slab_dispatches"] == 0 and r1["fp4_pf_slab_dispatches_all"] == [0]
                   and r1["iq_m16_v2_packs_saved"] == 0 and r1["iq_m16_v2_packs_saved_all"] == [0]
                   and r1["fp4_global_fmt"] == "off" and cmd1[cmd1.index("--kv") + 1] == "f16"
                   and popen_state["envs"][-1].get("B70_MUSE_FP4_PF_SLAB_STATS") == "1"
                   and popen_state["envs"][-1].get("B70_MUSE_IQ_M16_V2_STATS") == "1",
                   "run_oneshot_prof_arm defaults to --kv f16, sets V2/FP4 stats=1 and passes zero counters gate")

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
                popen_state["err_mode"] = {"emit_v2_stats": False}
                r_no_v2 = run_oneshot_prof_arm(
                    binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                    prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                    stderr_path=prof_tmp / "oneshot_nov2.stderr.log", timeout_s=30.0,
                    expected_iq_m16_v2_packs_saved="zero")
                ck(not r_no_s["gate_ok"] and not r_2s["gate_ok"] and not r_no_v2["gate_ok"],
                   "prof arm rejects missing/extra fp4_pf_slab_stats and missing iq_m16_v2_stats records")

                p32768_ids = [2000 + (i % 211) for i in range(32768)]
                csv32768_bytes = len(",".join(str(x) for x in p32768_ids).encode("utf-8"))
                n_procs_before = len(popen_state["procs"])
                n_cmds_before = len(popen_state["cmds"])
                rejected_p32768 = False
                try:
                    run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=65536, kv="f16", mode="balanced",
                        env_extra={}, prompt_ids=p32768_ids, gen_n=16, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "oneshot_big.stderr.log", timeout_s=30.0)
                except ValueError as exc_big:
                    rejected_p32768 = "MAX_ARG_STRLEN" in str(exc_big)
                n_before_b2 = len(popen_state["procs"])
                try:
                    run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=32768, env_extra={},
                        prompt_ids=[10000] * 20001, gen_n=1, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "boundary120001.stderr.log", timeout_s=30.0)
                    boundary_rejected = False
                except ValueError as exc_b:
                    boundary_rejected = "MAX_ARG_STRLEN" in str(exc_b)
                # Exactly 119,999 B CSV is below the 120,000 B cap and must NOT raise pre-exec ValueError.
                ids_119999 = [10000] * 20000
                popen_state["out_bytes"] = (
                    "PREFILL 20000 tok in 20000.00 ms (1000.0 tok/s)\n"
                    "DECODE  1 tok in 5.00 ms (0.00 tok/s)\nTOKENS 424242\n"
                ).encode("utf-8")
                popen_state["prompt_ids"] = ids_119999
                popen_state["err_mode"] = {}
                r_119k = run_oneshot_prof_arm(
                    binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=32768, env_extra={},
                    prompt_ids=ids_119999, gen_n=1, campaign_cursor="st-cur",
                    stderr_path=prof_tmp / "boundary119999.stderr.log", timeout_s=30.0)
                ck(csv32768_bytes >= MAX_TOKENS_CSV_BYTES and rejected_p32768
                   and boundary_rejected and len(ids_119999) > 0
                   and len(",".join(str(x) for x in ids_119999).encode("utf-8")) == 119_999
                   and len(popen_state["procs"]) - 1 == n_before_b2 == n_procs_before
                   and len(popen_state["cmds"]) - 1 == n_cmds_before and r_119k["gate_ok"],
                   "run_oneshot_prof_arm enforces 120,000 B CSV cap pre-exec while accepting 119,999 B")

                p4096_ids = [2000 + (i % 211) for i in range(4096)]
                popen_state["out_bytes"] = (
                    "PREFILL 4096 tok in 5600.00 ms (731.4 tok/s)\n"
                    "DECODE  16 tok in 500.00 ms (32.0 tok/s)\n"
                    "TOKENS " + ",".join(str(3000 + i) for i in range(16)) + "\n"
                ).encode("utf-8")
                popen_state["prompt_ids"] = p4096_ids
                popen_state["err_mode"] = {}
                r_q8_p = run_oneshot_prof_arm(
                    binary=Path("/bin/true"), model=Path("/tmp/q4.gguf"), ctx=65536, kv="q8_0", mode="balanced",
                    env_extra={"B70_MUSE_HYBRID_KV": "1", "B70_MUSE_HOST_EMBED": "1"},
                    prompt_ids=p4096_ids, gen_n=16, campaign_cursor="st-cur",
                    stderr_path=prof_tmp / "oneshot_q8_4096.stderr.log", timeout_s=30.0,
                    expected_banner=None, expected_dispatches=None,
                    expected_fp4_global_fmt="off", prof_bucket_names=PROF_ATTN_BUCKETS)
                cmd_q8_p = popen_state["cmds"][-1]
                ck(r_q8_p["gate_ok"] is True and cmd_q8_p[cmd_q8_p.index("--kv") + 1] == "q8_0"
                   and r_q8_p["fp4_global_fmt"] == "off"
                   and (r_q8_p["prof_buckets"].get("attention") or {}).get("ms_per_step") == 95.5
                   and set(r_q8_p["prof_buckets"].keys()) == {"attention"},
                   "run_oneshot_prof_arm sub-cap --kv q8_0 prof run parses attention ms/step with fp4_global_fmt='off'")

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

                # Astra P1-6: one-shot scans BOTH stdout and stderr during and after execution, deduplicating echoes.
                popen_state["proc_opts"] = {"immediate_rc": 0}
                popen_state["err_mode"] = {}
                popen_state["out_bytes"] = good_oneshot_out.encode("utf-8") + b"stdout-only ze CAT error on device 0\n"
                before_st_out = _FAULT_STATS["stderr_faults"]
                try:
                    run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                        prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "st_stdout_only_after.stderr.log", timeout_s=30.0,
                        expected_banner=BANNER_CHAIN_1, expected_fp4_pf_slab=1,
                        expected_fp4_pf_slab_dispatches="zero", expected_fp4_global_fmt="off")
                    ck(False, "one-shot stdout-only fault after exit must raise GpuFaultError")
                except GpuFaultError as exc_so:
                    ck(exc_so.stderr_faults == 1 and _FAULT_STATS["stderr_faults"] - before_st_out == 1,
                       "run_oneshot_prof_arm catches post-exit stdout-only fault and tallies it once")

                # Live (still-running process) stdout-only fault + identical stderr echo counted once.
                popen_state["proc_opts"] = {"immediate_rc": None}
                echo_fault_line = "ze Fault response echoed-oneshot-line-99"
                popen_state["err_mode"] = {"override_txt": echo_fault_line + "\n"}
                popen_state["out_bytes"] = good_oneshot_out.encode("utf-8") + (echo_fault_line + "\n").encode("utf-8")
                before_st_echo = _FAULT_STATS["stderr_faults"]
                try:
                    run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                        prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "st_stdout_echo_live.stderr.log", timeout_s=30.0,
                        expected_banner=BANNER_CHAIN_1, expected_fp4_pf_slab=1,
                        expected_fp4_pf_slab_dispatches="zero", expected_fp4_global_fmt="off")
                    ck(False, "live one-shot stdout+stderr fault must raise GpuFaultError")
                except GpuFaultError as exc_echo:
                    ck(exc_echo.stderr_faults == 1 and _FAULT_STATS["stderr_faults"] - before_st_echo == 1,
                       "live one-shot fault scan checks stdout+stderr, deduplicates echoed line and tallies once")

                popen_state["proc_opts"] = {"immediate_rc": None}
                popen_state["err_mode"] = {"override_txt": ""}
                popen_state["out_bytes"] = (good_oneshot_out.encode("utf-8") + b"live stdout-only DEVICE_LOST\n")
                before_st_lso = _FAULT_STATS["stderr_faults"]
                try:
                    run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                        prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "st_stdout_live_only.stderr.log", timeout_s=30.0)
                    ck(False, "live stdout-only fault must raise GpuFaultError")
                except GpuFaultError as exc_lso:
                    ck(exc_lso.stderr_faults == 1 and _FAULT_STATS["stderr_faults"] - before_st_lso == 1,
                       "run_oneshot_prof_arm catches live stdout-only fault and tallies once")
                popen_state["out_bytes"] = good_oneshot_out.encode("utf-8")
                popen_state["err_mode"] = {}
                popen_state["proc_opts"] = {}

                # Astra P2-6: one-shot fault echoed on stdout+stderr+journal counts once (max-per-line merge).
                p26_line = "xe 0000:03:00.0: Fault response P2-6 oneshot echo"
                p26_jstate: dict[str, Any] = {"lines": [], "procs_before": 0}
                g_ns["journal_faults_since_or_raise"] = (
                    lambda cur: list(p26_jstate["lines"])
                    if len(popen_state["procs"]) > p26_jstate["procs_before"] else [])
                popen_state["proc_opts"] = {"immediate_rc": 0}
                popen_state["err_mode"] = {"override_txt": p26_line + "\n"}
                popen_state["out_bytes"] = good_oneshot_out.encode("utf-8") + (p26_line + "\n").encode("utf-8")
                p26_jstate["lines"] = [p26_line]
                p26_jstate["procs_before"] = len(popen_state["procs"])
                before_st_p26 = _FAULT_STATS["stderr_faults"]
                try:
                    run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                        prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "st_p26_echo3.stderr.log", timeout_s=30.0,
                        expected_banner=BANNER_CHAIN_1, expected_fp4_pf_slab=1,
                        expected_fp4_pf_slab_dispatches="zero", expected_fp4_global_fmt="off")
                    ck(False, "one-shot 3-stream echoed fault must raise GpuFaultError")
                except GpuFaultError as exc_p26_3:
                    j_lines_p26 = p26_jstate["lines"]
                    s_delta_p26 = _FAULT_STATS["stderr_faults"] - before_st_p26
                    comb_p26, _ok_p26 = combine_fault_totals(
                        len(j_lines_p26), s_delta_p26,
                        journal_lines=j_lines_p26,
                        stderr_lines=(exc_p26_3.fault_lines[1] if exc_p26_3.fault_lines else None),
                        stdout_lines=(exc_p26_3.fault_lines[0] if exc_p26_3.fault_lines else None))
                    ck(exc_p26_3.stderr_faults == 1 and s_delta_p26 == 1 and comb_p26 == 1,
                       "one-shot fault echoed on stdout+stderr+journal deduplicates to 1 (row/log/exception)")

                # 2 occurrences on stdout + 1 (identical text) on stderr -> max(2,1)=2, never undercounted to 1.
                p26_2_out = good_oneshot_out.encode("utf-8") + ((p26_line + "\n") * 2).encode("utf-8")
                popen_state["out_bytes"] = p26_2_out
                popen_state["err_mode"] = {"override_txt": p26_line + "\n"}
                p26_jstate["lines"] = []
                before_st_p26b = _FAULT_STATS["stderr_faults"]
                try:
                    run_oneshot_prof_arm(
                        binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192, env_extra={},
                        prompt_ids=pids_2461, gen_n=1, campaign_cursor="st-cur",
                        stderr_path=prof_tmp / "st_p26_unequal.stderr.log", timeout_s=30.0,
                        expected_banner=BANNER_CHAIN_1, expected_fp4_pf_slab=1,
                        expected_fp4_pf_slab_dispatches="zero", expected_fp4_global_fmt="off")
                    ck(False, "one-shot unequal duplicate faults must raise GpuFaultError")
                except GpuFaultError as exc_p26_2:
                    ck(exc_p26_2.stderr_faults == 2 and _FAULT_STATS["stderr_faults"] - before_st_p26b == 2
                       and sum(merge_fault_counts_by_line(
                           exc_p26_2.fault_lines[0], exc_p26_2.fault_lines[1], ()).values()) == 2,
                       "2 fault occurrences on stdout + 1 on stderr count as 2 (no undercounting)")

                two_distinct = merge_fault_counts_by_line(
                    [p26_line, "CAT error distinct-line-2"], [p26_line], [])
                ck(sum(two_distinct.values()) == 2
                   and sum(merge_fault_counts_by_line([p26_line], [p26_line], [p26_line]).values()) == 1,
                   "merge_fault_counts_by_line max-per-line handles 1 echoed -> 1 and 2 distinct -> 2")
                p26_jstate["lines"] = []
                popen_state["out_bytes"] = good_oneshot_out.encode("utf-8")
                popen_state["err_mode"] = {}
                popen_state["proc_opts"] = {}
                g_ns["journal_faults_since_or_raise"] = lambda cur: []
            finally:
                subprocess.Popen = orig_popen  # type: ignore[assignment]
                bms.check_idle = orig_idle_os  # type: ignore[assignment]
                g_ns["journal_faults_since_or_raise"] = orig_jf_12
                _FAULT_STATS["stderr_faults"] = orig_stderr_tally_outer
        # ------------------------------------------------------------------
        # Track B2 shadow_head parsing, gates, VRAM tolerances & section wiring
        # ------------------------------------------------------------------
        ck(SHADOW_DEFAULT_VRAM_TOL_GIB == 0.05 and SHADOW_OPT_IN_VRAM_TOL_GIB == 0.25,
           "shadow head VRAM tolerances: default sh0 <= 0.05 GiB, opt-in sh2 <= 0.25 GiB")
        ck(parse_sections_arg("shadow_head") == ["shadow_head"] and "shadow_head" not in parse_sections_arg("all")
           and "shadow_head" in KNOWN_SECTIONS,
           "shadow_head selectable via --sections shadow_head and optional (not in ALL_SECTIONS)")
        env_sh = make_clean_env({"B70_MUSE_DF2_SHADOW_HEAD": "2"})
        os.environ["B70_MUSE_DF2_SHADOW_HEAD"] = "2"
        os.environ["B70_MUSE_DF2_SHADOW_STATS"] = "1"
        try:
            env_sh_clean = make_clean_env()
        finally:
            os.environ.pop("B70_MUSE_DF2_SHADOW_HEAD", None)
            os.environ.pop("B70_MUSE_DF2_SHADOW_STATS", None)
        ck("B70_MUSE_DF2_SHADOW_HEAD" not in env_sh_clean and "B70_MUSE_DF2_SHADOW_STATS" not in env_sh_clean
           and env_sh["B70_MUSE_DF2_SHADOW_HEAD"] == "2",
           "make_clean_env strips inherited SHADOW_HEAD/STATS and honors explicit override")

        sh_log1 = "[Muse] df2_shadow_stats: dispatches=17 pool_dispatches=0\n"
        ck(parse_df2_shadow_stats(sh_log1) == {"dispatches": 17, "pool_dispatches": 0},
           "parse_df2_shadow_stats parses dispatches/pool_dispatches into dict")
        sh_log2 = sh_log1 + "[Muse] df2_shadow_stats: dispatches=33 pool_dispatches=12\n"
        ck(parse_df2_shadow_stats(sh_log2) == {"dispatches": 33, "pool_dispatches": 12}
           and parse_df2_shadow_stats_all(sh_log2) == [{"dispatches": 17, "pool_dispatches": 0}, {"dispatches": 33, "pool_dispatches": 12}],
           "parse_df2_shadow_stats last-wins and parse_df2_shadow_stats_all returns all records")
        ck(parse_df2_shadow_stats("") is None and parse_df2_shadow_stats("[Muse] iq_strip_stats: dispatches=4\n") is None
           and parse_df2_shadow_stats("[Muse] df2_shadow_stats: dispatches=4\n") is None
           and parse_df2_shadow_stats("[Muse] df2_shadow_stats: dispatches=abc pool_dispatches=2\n") is None
           and parse_df2_shadow_stats("[Muse] df2_shadow_stats: dispatches=4 pool_dispatches=0.5\n") is None
           and parse_df2_shadow_stats("[Muse] df2_shadow_stats: dispatches=4 pool_dispatches=2 trailing\n") is None
           and parse_df2_shadow_stats("[Muse] df2_shadow_stats: dispatches=4.5 pool_dispatches=2\n") is None
           and parse_df2_shadow_stats_all(
               "[Muse] df2_shadow_stats: dispatches=4 pool_dispatches=0.5\n") == []
           and parse_df2_shadow_stats("[Muse] df2_shadow_stats: dispatches=4 pool_dispatches=0.5\r\n") is None,
           "parse_df2_shadow_stats anchored to complete line: rejects pool_dispatches=0.5 and trailing junk")
        ck(parse_df2_shadow_stats("[Muse] df2_shadow_stats: dispatches=4 pool_dispatches=0\r\n")
           == {"dispatches": 4, "pool_dispatches": 0},
           "parse_df2_shadow_stats tolerates CRLF line ending")

        sh_ban_line = "[Muse] DFlash-2 shadow head: 1-bit of IQ4_XS, 64 bands per row, at most 512, +170.3 MiB VRAM\n"
        sh_ban = parse_df2_shadow_banner_text(sh_ban_line)
        ck(sh_ban is not None and sh_ban["present"] is True and sh_ban["mib"] == 170.3 and sh_ban["kind"] == "1-bit"
           and sh_ban["bit_depth"] == 1 and sh_ban["src_fmt"] == "IQ4_XS"
           and sh_ban["bands_per_row"] == 64 and sh_ban["at_most"] == 512
           and has_df2_shadow_banner(sh_ban_line),
           "parse_df2_shadow_banner_text and has_df2_shadow_banner parse exact runtime banner presence/format")
        sh_ban_q4 = parse_df2_shadow_banner_text(
            "[Muse] DFlash-2 shadow head: 1-bit of Q4_K-VNNI, 64 bands per row, at most 512, +170.3 MiB VRAM\n")
        sh_ban_q5 = parse_df2_shadow_banner_text(
            "[Muse] DFlash-2 shadow head: 2-bit of Q5_K, 32 bands per row, at most 512, +340.7 MiB VRAM. B70_MUSE_DF2_HEAD_TOPK=1 is ignored\n")
        ck(sh_ban_q4 is not None and sh_ban_q4["src_fmt"] == "Q4_K-VNNI" and sh_ban_q4["bit_depth"] == 1
           and sh_ban_q5 is not None and sh_ban_q5["src_fmt"] == "Q5_K" and sh_ban_q5["bit_depth"] == 2
           and sh_ban_q5["kind"] == "2-bit" and sh_ban_q5["mib"] == 340.7 and sh_ban_q5["bands_per_row"] == 32,
           "shadow banner parser handles Q4_K-VNNI/Q5_K/2-bit (+340.7 MiB, 32 bands) and head-topk suffix")
        ck(not has_df2_shadow_banner(
               "[Muse] DFlash-2 shadow head: 1-bit of IQ4_XS, 64 bands per row, at most 512, +170 MiB VRAM\n")
           and not has_df2_shadow_banner(
               "[Muse] DFlash-2 shadow head: 1-bit of IQ4_XS, 64 bands per row, at most 512, +170.34 MiB VRAM\n")
           and not has_df2_shadow_banner(
               "[Muse] DFlash-2 shadow head: 2-bit of Q5_K, 32 bands per row, at most 512, +340.69 MiB VRAM\n")
           and has_df2_shadow_banner(sh_ban_line)
           and has_df2_shadow_banner(
               "[Muse] DFlash-2 shadow head: 2-bit of Q5_K, 32 bands per row, at most 512, +340.7 MiB VRAM\n"),
           "RE_DF2_SHADOW_BANNER rejects +170 and +170.34 and accepts exact +170.3 / +340.7 MiB")
        ck(parse_df2_shadow_banner_text("[Muse] DFlash-2 shadow head: 1-bit, 126 bands per row, at most 512, +179.0 MiB VRAM\n") is None
           and parse_df2_shadow_banner_text("[Muse] DFlash-2 shadow head: 1-bit of FP16, 64 bands per row, at most 512, +170.3 MiB VRAM\n") is None
           and not has_df2_shadow_banner("[Muse] DFlash-2 shadow head: 1-bit, 126 bands per row, at most 512, +179.0 MiB VRAM\n"),
           "shadow banner parser rejects legacy/malformed or unsupported-source-format banner strings")
        warn_only = "[Muse] WARN: B70_MUSE_DF2_SHADOW_HEAD (1-bit) is off: it needs an int8 head\n"
        ck(parse_df2_shadow_banner_text("") is None and not has_df2_shadow_banner("")
           and parse_df2_shadow_banner_text(warn_only) is None and not has_df2_shadow_banner(warn_only),
           "WARN shadow head off line is not mistaken for shadow banner presence")

        spec_txt = ("[Muse] DFlash-2 steps=20 guessed=100 kept=80 prefix=30\n"
                    "[Muse] DFlash-2 steps=10 guessed=50 kept=40 prefix=12\n")
        sp = parse_df2_spec_stats(spec_txt)
        ck(sp is not None and sp["steps"] == 30 and sp["guessed"] == 150 and sp["kept"] == 120
           and sp["acceptance_rate"] == 0.8 and sp["kept_per_step"] == 4.0
           and parse_df2_spec_stats("no spec lines") is None,
           "parse_df2_spec_stats aggregates acceptance and yield (kept/step)")

        with tempfile.TemporaryDirectory(prefix="muse_2av_sh_st_") as td_sh:
            lp_sh = Path(td_sh) / "sh.log"
            lp_sh.write_text("VRAM=20.00 GiB\nfp4_global_fmt=off\n" + sh_ban_line + sh_log2 + spec_txt, encoding="utf-8")
            pd_sh = parse_log_details(lp_sh)
            ck(pd_sh["df2_shadow_stats"] == {"dispatches": 33, "pool_dispatches": 12}
               and pd_sh["df2_shadow_dispatches"] == 33 and pd_sh["df2_shadow_pool_dispatches"] == 12
               and pd_sh["df2_shadow_dispatches_all"] == [17, 33]
               and pd_sh["df2_shadow_pool_dispatches_all"] == [0, 12]
               and pd_sh["df2_shadow_banner_present"] is True and pd_sh["banner_df2_shadow"]["mib"] == 170.3
               and pd_sh["df2_spec_stats"]["acceptance_rate"] == 0.8,
               "parse_log_details exposes df2_shadow stats dict, counters, banner presence and spec yield")
            lp_sh2 = Path(td_sh) / "sh0.log"
            lp_sh2.write_text("VRAM=20.00 GiB\nfp4_global_fmt=off\n[Muse] df2_shadow_stats: dispatches=0 pool_dispatches=0\n",
                              encoding="utf-8")
            pd_sh0 = parse_log_details(lp_sh2)
            ck(pd_sh0["df2_shadow_banner_present"] is False and pd_sh0["banner_df2_shadow"] is None
               and pd_sh0["df2_shadow_dispatches"] == 0 and pd_sh0["df2_shadow_pool_dispatches"] == 0,
               "parse_log_details on sh0 arm reports dispatches=0 and banner absent")

        sh_base_blob = b" ".join(WAVE2AV_BINARY_MARKERS + WAVE2AV_SHADOW_HEAD_BINARY_MARKERS)
        ck(binary_wave2av_marker_errors(b" ".join(WAVE2AV_BINARY_MARKERS), require_shadow_head=False) == []
           and binary_wave2av_marker_errors(b" ".join(WAVE2AV_BINARY_MARKERS), require_shadow_head=True)
           and binary_wave2av_marker_errors(sh_base_blob, require_shadow_head=True) == [],
           "require_shadow_head binary marker check is opt-in and checks Track B2 strings")

        def _sh_job_list(gen_n: int = 64, salt: int = 0) -> dict[str, dict[str, Any]]:
            return {"code": _synthetic_job([1000 + salt + i for i in range(gen_n)], gen_n)}

        def _sh_row(*, on: bool, disp: Any = None, pool: Any = None, vram: float = 20.0,
                    banner: bool | None = None, salt: int = 0, n_jobs: int = 1,
                    bit_kind: str = "1-bit", src_fmt: str = "IQ4_XS") -> dict[str, Any]:
            d = (50 if on else 0) if disp is None else disp
            p = (0 if not on else 0) if pool is None else pool
            jobs = {f"j{i}": _synthetic_job([1000 + salt + i * 100 + j for j in range(64)], 64)
                    for i in range(n_jobs)}
            r = _make_row(jobs)
            ban_on = (on if banner is None else banner)
            mib_s = "170.3" if bit_kind == "1-bit" else "340.7"
            bands_s = "64" if bit_kind == "1-bit" else "32"
            b_dict = parse_df2_shadow_banner_text(
                f"[Muse] DFlash-2 shadow head: {bit_kind} of {src_fmt}, {bands_s} bands per row, at most 512, +{mib_s} MiB VRAM\n"
            ) if ban_on else None
            r.update({
                "vram_gib": vram, "df2_shadow_dispatches": d, "df2_shadow_pool_dispatches": p,
                "df2_shadow_dispatches_all": ([d] * n_jobs if isinstance(d, int) and not isinstance(d, bool) else []),
                "df2_shadow_pool_dispatches_all": ([p] * n_jobs if isinstance(p, int) and not isinstance(p, bool) else []),
                "df2_shadow_stats": ({"dispatches": d, "pool_dispatches": p} if isinstance(d, int) and isinstance(p, int) else None),
                "df2_shadow_banner_present": ban_on,
                "banner_df2_shadow": b_dict,
                "fp4_global_fmt": "off", "gate_ok": True,
            })
            return r

        ref_v0 = _sh_row(on=False, vram=20.00)
        g_sh0, e_sh0 = evaluate_arm_gate(ref_v0, expected_shadow_banner=False, expected_shadow_dispatches="zero",
                                         expected_shadow_pool_dispatches="zero", expected_fp4_global_fmt="off")
        ck(g_sh0 and not evaluate_arm_gate(_sh_row(on=True), expected_shadow_banner=True,
                                          expected_shadow_dispatches="zero")[0]
           and not evaluate_arm_gate({**ref_v0, "df2_shadow_dispatches": None, "df2_shadow_dispatches_all": [],
                                      "df2_shadow_stats": None}, expected_shadow_dispatches="zero")[0],
           "evaluate_arm_gate enforces shadow banner and fail-closed zero/positive dispatches (missing fails)")

        clean_sh0, clean_sh2 = _sh_row(on=False, vram=20.00), _sh_row(on=True, vram=20.17)
        gpair_clean = evaluate_shadow_pair_gate(clean_sh0, clean_sh2, vram_ref_row=ref_v0, total_new_gpu_faults=0)
        ck(gpair_clean["pass"] is True and gpair_clean["sh0_dispatches"] == 0 and gpair_clean["sh2_dispatches"] == 50,
           "evaluate_shadow_pair_gate passes clean greedy sh0 vs sh2 (+0.17 GiB opt-in delta)")
        gpair_prof = evaluate_shadow_pair_gate(
            clean_sh0, clean_sh2, vram_ref_row=ref_v0, df2_head_ms_sh0=1.20, df2_head_ms_sh2=0.60,
            require_df2_head_prof=True)
        ck(gpair_prof["pass"] is True and gpair_prof["df2_head"]["speedup"] == 2.0
           and gpair_prof["df2_head"]["sh0_ms_per_step"] == 1.2,
           "evaluate_shadow_pair_gate records df2_head ms/step and speedup (sh0_ms / sh2_ms)")

        s_miss = {**clean_sh2, "df2_shadow_dispatches": None, "df2_shadow_dispatches_all": [], "df2_shadow_stats": None}
        ck(evaluate_shadow_pair_gate(clean_sh0, s_miss, vram_ref_row=ref_v0)["pass"] is False,
           "shadow pair gate fails when sh2 dispatches missing")
        ck(evaluate_shadow_pair_gate(clean_sh2, _sh_row(on=True), vram_ref_row=ref_v0)["pass"] is False,
           "shadow pair gate fails when sh0 dispatches nonzero")
        s_miss0 = {**clean_sh0, "df2_shadow_dispatches": None, "df2_shadow_dispatches_all": [], "df2_shadow_stats": None}
        ck(evaluate_shadow_pair_gate(s_miss0, clean_sh2, vram_ref_row=ref_v0)["pass"] is False,
           "shadow pair gate fails when sh0 dispatches missing (must be present int 0)")

        samp0, samp2 = _sh_row(on=False, pool=0, vram=20.0), _sh_row(on=True, pool=27, vram=20.17)
        ck(evaluate_shadow_pair_gate(samp0, samp2, sampled=True, require_dispatches=False, vram_ref_row=ref_v0)["pass"] is True
           and evaluate_shadow_pair_gate(samp0, {**samp2, "df2_shadow_pool_dispatches": None,
                                                 "df2_shadow_pool_dispatches_all": [], "df2_shadow_stats": None},
                                         sampled=True, require_dispatches=False, vram_ref_row=ref_v0)["pass"] is False
           and evaluate_shadow_pair_gate(samp0, _sh_row(on=True, pool=0), sampled=True, require_dispatches=False,
                                         vram_ref_row=ref_v0)["pass"] is False
           and evaluate_shadow_pair_gate({**samp0, "df2_shadow_pool_dispatches": 3}, samp2, sampled=True,
                                         require_dispatches=False, vram_ref_row=ref_v0)["pass"] is False,
           "sampled shadow gate requires pool_dispatches>0 on sh2, ==0 on sh0, and present (not missing)")

        ll0, ll2 = _sh_row(on=False), _sh_row(on=True, salt=0)
        ll_bad = _sh_row(on=True, salt=9)
        ck(evaluate_shadow_pair_gate(ll0, ll2, require_lossless_parity=True, vram_ref_row=ref_v0)["pass"] is True
           and evaluate_shadow_pair_gate(ll0, ll_bad, require_lossless_parity=True, vram_ref_row=ref_v0)["pass"] is False
           and evaluate_shadow_pair_gate(ll0, ll_bad, require_lossless_parity=False, vram_ref_row=ref_v0)["pass"] is True,
           "lossless shadow gate enforces exact SHA parity only when require_lossless_parity=True")
        ll_tweak = dict(ll2["jobs"])
        jt = dict(ll_tweak["j0"])
        jt["gen_ids"] = list(jt["gen_ids"][:-1]) + [jt["gen_ids"][-1] + 7]
        jt["sha256"] = sha_ids(jt["gen_ids"])
        jt["sha12"] = jt["sha256"][:12]
        ll_tweak["j0"] = jt
        ck(evaluate_shadow_pair_gate(ll0, {**ll2, "jobs": ll_tweak}, require_lossless_parity=True,
                                     vram_ref_row=ref_v0)["pass"] is False,
           "lossless shadow gate catches single-token divergence with recomputed SHA-256")

        ck(evaluate_shadow_pair_gate(clean_sh0, _sh_row(on=True, vram=20.26), vram_ref_row=ref_v0)["pass"] is False
           and evaluate_shadow_pair_gate(clean_sh0, _sh_row(on=True, vram=20.25), vram_ref_row=ref_v0)["pass"] is True
           and evaluate_shadow_pair_gate(_sh_row(on=False, vram=20.06), clean_sh2, vram_ref_row=ref_v0)["pass"] is False
           and evaluate_shadow_pair_gate(_sh_row(on=False, vram=20.05), clean_sh2, vram_ref_row=ref_v0)["pass"] is True
           and evaluate_shadow_pair_gate(_sh_row(on=False, vram=20.20), clean_sh2, vram_ref_row=ref_v0)["pass"] is False,
           "VRAM tolerances: 0.25 GiB allowed only on sh2 opt-in, sh0 default held to <=0.05 GiB")
        ck(evaluate_shadow_pair_gate(clean_sh0, clean_sh2, vram_ref_row=None)["pass"] is False,
           "shadow pair gate fails closed when sh0 default VRAM reference arm missing")

        for fkey, fval in (("new_faults", 1), ("stderr_faults", 1), ("journal_faults", 1),
                           ("unreaped_pid", 4321), ("rc", 1)):
            bad2 = {**clean_sh2, fkey: fval, "gate_ok": True}
            bad0 = {**clean_sh0, fkey: fval, "gate_ok": True}
            ck(evaluate_shadow_pair_gate(clean_sh0, bad2, vram_ref_row=ref_v0)["pass"] is False
               and evaluate_shadow_pair_gate(bad0, clean_sh2, vram_ref_row=ref_v0)["pass"] is False,
               f"shadow pair gate propagates {fkey}={fval} fault/liveness failure even with stale gate_ok=True")
        ck(evaluate_shadow_pair_gate(clean_sh0, clean_sh2, vram_ref_row=ref_v0, total_new_gpu_faults=2)["pass"] is False,
           "shadow pair gate fails when TOTAL_NEW_GPU_FAULTS != 0")
        ck(evaluate_shadow_pair_gate(clean_sh0, {**clean_sh2, "df2_shadow_banner_present": False},
                                     vram_ref_row=ref_v0)["pass"] is False
           and evaluate_shadow_pair_gate({**clean_sh0, "df2_shadow_banner_present": True}, clean_sh2,
                                         vram_ref_row=ref_v0)["pass"] is False,
           "shadow pair gate requires banner present on sh2 and absent on sh0")

        # Astra P1-1: pair gate requires gate_ok is True on def_ref, sh0 AND sh2 and preserves gate_errors.
        for field_name in ("sh0", "sh2", "def_ref"):
            bad_ref = dict(ref_v0, gate_ok=False, gate_errors=["injected def_ref failure"]) if field_name == "def_ref" else ref_v0
            bad_a0 = dict(clean_sh0, gate_ok=False, gate_errors=["injected sh0 failure"]) if field_name == "sh0" else clean_sh0
            bad_a2 = dict(clean_sh2, gate_ok=False, gate_errors=["injected sh2 failure"]) if field_name == "sh2" else clean_sh2
            g_bad_flag = evaluate_shadow_pair_gate(bad_a0, bad_a2, vram_ref_row=bad_ref)
            ck(g_bad_flag["pass"] is False and any("injected" in e for e in g_bad_flag["errors"]),
               f"shadow pair gate fails on {field_name} gate_ok=False and preserves its gate_errors")
        ck(evaluate_shadow_pair_gate(clean_sh0, clean_sh2, vram_ref_row=None)["pass"] is False,
           "shadow pair gate fails closed when def_ref (vram_ref_row) is None")

        # Identical EOS policy during pair validation: early EOS allowed only when opted in on matching job name.
        def _with_eos_job(row: dict[str, Any]) -> dict[str, Any]:
            jobs = dict(row["jobs"])
            jobs["j0"] = _synthetic_job([5000 + k for k in range(12)], 64, eos=True)
            return {**row, "jobs": jobs}
        eos_s0, eos_s2, eos_ref = (_with_eos_job(r) for r in (clean_sh0, clean_sh2, ref_v0))
        ck(evaluate_shadow_pair_gate(eos_s0, eos_s2, vram_ref_row=eos_ref, allow_early_eos_jobs={"j0"})["pass"] is True
           and evaluate_shadow_pair_gate(eos_s0, eos_s2, vram_ref_row=eos_ref)["pass"] is False
           and evaluate_shadow_pair_gate(
               clean_sh0, eos_s2, vram_ref_row=ref_v0, allow_early_eos_jobs={"j0"})["pass"] is True
           and evaluate_shadow_pair_gate(eos_s0, clean_sh2, vram_ref_row=ref_v0, allow_early_eos_jobs={"j1"})["pass"] is False,
           "shadow pair gate applies identical allow_early_eos_jobs policy across sh0, sh2 and def_ref")

        # Astra P1-2 / Carbon P2-1/2: per-record pool<=dispatches and record-count checks in arm & pair gates.
        rec_bad = _make_row({"j0": dict(g1), "j1": dict(g2)},
                            df2_shadow_dispatches=5, df2_shadow_pool_dispatches=2,
                            df2_shadow_dispatches_all=[5, 3], df2_shadow_pool_dispatches_all=[2, 4],
                            df2_shadow_banner_present=True)
        ck(not evaluate_arm_gate(rec_bad, expected_shadow_dispatches="positive",
                                 expected_shadow_pool_dispatches="positive", expected_dispatch_records=2)[0],
           "evaluate_arm_gate rejects a non-last record violating 0 <= pool_dispatches <= dispatches")
        one_rec_d = _make_row({"j0": dict(g1), "j1": dict(g2)},
                              df2_shadow_dispatches=5, df2_shadow_pool_dispatches=2,
                              df2_shadow_dispatches_all=[5], df2_shadow_pool_dispatches_all=[2, 4])
        one_rec_p = _make_row({"j0": dict(g1), "j1": dict(g2)},
                              df2_shadow_dispatches=5, df2_shadow_pool_dispatches=2,
                              df2_shadow_dispatches_all=[5, 5], df2_shadow_pool_dispatches_all=[2])
        ck(not evaluate_arm_gate(one_rec_d, expected_shadow_dispatches="positive",
                                 expected_shadow_pool_dispatches="positive", expected_dispatch_records=2)[0]
           and not evaluate_arm_gate(one_rec_p, expected_shadow_dispatches="positive",
                                     expected_shadow_pool_dispatches="positive", expected_dispatch_records=2)[0],
           "evaluate_arm_gate rejects 1 df2_shadow stats record for 2 jobs on either dispatches or pool list")
        ck(evaluate_shadow_pair_gate(
            clean_sh0, _sh_row(on=True, n_jobs=1, disp=0, pool=1), sampled=True, require_dispatches=False,
            vram_ref_row=ref_v0)["pass"] is False
           and evaluate_arm_gate(
               _sh_row(on=True, disp=0, pool=1), expected_shadow_dispatches=None,
               expected_shadow_pool_dispatches=None)[0] is False,
           "pair and arm gates reject dispatches=0 pool_dispatches=1 even when scalar specs omitted")
        sh2_two_jobs = _sh_row(on=True, n_jobs=2)
        sh2_one_rec = {**sh2_two_jobs, "df2_shadow_dispatches_all": [50], "df2_shadow_pool_dispatches_all": [0]}
        sh0_two_jobs = _sh_row(on=False, n_jobs=2)
        ref_two_jobs = _sh_row(on=False, n_jobs=2, vram=20.0)
        ck(evaluate_shadow_pair_gate(sh0_two_jobs, sh2_one_rec, vram_ref_row=ref_two_jobs)["pass"] is False
           and evaluate_shadow_pair_gate(
               sh0_two_jobs, sh2_two_jobs, vram_ref_row=ref_two_jobs, expected_dispatch_records=2)["pass"] is True,
           "shadow pair gate enforces expected_dispatch_records on df2_shadow stats lists")

        # Astra P2-3: banner bit depth and head source format enforced on sh2 (1-bit for SHADOW_HEAD=2; 2-bit for sh1).
        ck(evaluate_shadow_pair_gate(
            clean_sh0, _sh_row(on=True, bit_kind="2-bit", src_fmt="IQ4_XS"), vram_ref_row=ref_v0,
            expected_src_fmt="IQ4_XS")["pass"] is False
           and evaluate_shadow_pair_gate(
               clean_sh0, _sh_row(on=True, bit_kind="1-bit", src_fmt="Q5_K"), vram_ref_row=ref_v0,
               expected_src_fmt="IQ4_XS")["pass"] is False
           and evaluate_shadow_pair_gate(
               clean_sh0, _sh_row(on=True, bit_kind="1-bit", src_fmt="Q4_K-VNNI"), vram_ref_row=ref_v0,
               expected_src_fmt="Q4_K-VNNI")["pass"] is True
           and evaluate_shadow_pair_gate(
               clean_sh0, _sh_row(on=True, bit_kind="2-bit", src_fmt="Q5_K"), vram_ref_row=ref_v0,
               sh2_bit_depth=2, expected_src_fmt="Q5_K")["pass"] is True,
           "shadow pair gate enforces expected 1-bit (or sh1 2-bit) bit depth and expected head source format")
        ck(gpair_clean["vram_sh2_vs_sh0"]["ok"] is True
           and gpair_clean["vram_sh2_vs_sh0"]["zero_extra_vram"] is False,
           "clean +0.17 GiB opt-in shadow pair passes vram_ok while zero_extra_vram is False")

        # Mocked full section run: real parse_log_details + evaluate_arm_gate + section orchestration.
        sh_mut: dict[str, Any] = {"mode": None}
        sh_seen: list[dict[str, Any]] = []

        def _fake_sh_serve(**kw: Any) -> dict[str, Any]:
            ee = kw["env_extra"]
            sh_seen.append(kw)
            mode = sh_mut.get("mode")
            on = ee.get("B70_MUSE_DF2_SHADOW_HEAD") == "2"
            is_prof = ee.get("B70_PROF") == "1"
            lp = Path(kw["log_path"])
            lp.parent.mkdir(parents=True, exist_ok=True)
            vram = 20.17 if on else 20.00
            if mode == "sh2_vram_big" and on and not is_prof:
                vram = 20.40
            lines = [f"VRAM={vram:.2f} GiB", "fp4_global_fmt=off",
                     "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, chain_all=1, q2k=1, min_m=256, active=1)",
                     "[Muse] df2_gumbel=on (B70_MUSE_DF2_GUMBEL=1, pool=64, tree_temp=1.000, has_draft=1; proposal-only, inactive at temp=0/rep/bans)"]
            if on:
                mname = Path(kw["model"]).name.lower()
                sfmt = "Q4_K-VNNI" if "q4" in mname else ("Q5_K" if "q5" in mname else "IQ4_XS")
                is_sh2_arm = ee.get("B70_MUSE_DF2_SHADOW_HEAD") == "2"
                prof_bad_2bit_q5 = mode == "sh2_prof_2bit_q5_banner" and is_prof and is_sh2_arm
                bkind = "2-bit" if ((mode == "sh2_bad_bit_banner" and not is_prof) or prof_bad_2bit_q5) else "1-bit"
                if (mode == "sh2_bad_src_banner" and not is_prof) or prof_bad_2bit_q5:
                    sfmt = "Q5_K" if sfmt != "Q5_K" else "IQ4_XS"
                if mode == "sh2_prof_bad_src_banner" and is_prof and is_sh2_arm:
                    sfmt = "Q5_K" if sfmt != "Q5_K" else "IQ4_XS"
                bmib = "340.7" if bkind == "2-bit" else "170.3"
                bbands = 32 if bkind == "2-bit" else 64
                lines.append(f"[Muse] DFlash-2 shadow head: {bkind} of {sfmt}, {bbands} bands per row, at most 512, +{bmib} MiB VRAM")
            skip_stats = (mode == "sh2_no_disp" and on and not is_prof)
            jobs_out: dict[str, dict[str, Any]] = {}
            for idx, (name, p_ids, gn) in enumerate(kw["jobs"]):
                salt = 0
                if mode == "lossless_sha" and on and kw.get("mode") == "lossless":
                    salt = 77
                j = _synthetic_job([2000 + salt + idx * 50 + t for t in range(gn)], gn, prompt_ids=p_ids)
                j["decode_tok_s"] = (60.0 if on else 50.0)
                j["decode_ms"] = 1280.0 if on else 1000.0
                jobs_out[name] = j
                if not skip_stats:
                    is_samp = "--temp" in kw["extra_args"] and "1.0" in kw["extra_args"]
                    d_val = (40 if on else 0) if not is_samp else (30 if on else 0)
                    p_val = (25 if on else 0) if is_samp else 0
                    if mode == "sampled_pool_zero" and on and is_samp:
                        p_val = 0
                    if mode == "pool_frac_malformed" and on and not is_prof:
                        lines.append(f"[Muse] df2_shadow_stats: dispatches={d_val} pool_dispatches=0.5")
                    elif mode == "pool_gt_disp" and on and not is_prof and is_samp:
                        lines.append("[Muse] df2_shadow_stats: dispatches=0 pool_dispatches=1")
                    elif mode == "fewer_stats_records" and on and not is_prof and idx > 0:
                        pass  # emit only 1 stats record for a 2-job arm
                    else:
                        lines.append(f"[Muse] df2_shadow_stats: dispatches={d_val} pool_dispatches={p_val}")
                lines.append(f"[Muse] DFlash-2 steps=10 guessed=80 kept={60 if on else 50} prefix=20")
                if is_prof:
                    dh_ms = "0.600" if on else "1.200"
                    lines.append(f"[B70_PROF:muse_decode] steps=8 tokens=0 (0.00 tok/step) | wall=40.000 ms/step")
                    lines.append(f"[B70_PROF:muse_decode] df2_head                     {dh_ms}   0.009   12.29%    10.0      0.21     750.0")
            lp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            det = parse_log_details(lp)
            row = _make_row(jobs_out)
            row.update(det)
            row["cmd"] = ["fake"] + list(kw["extra_args"])
            row["extra_args"] = list(kw["extra_args"])
            row["mode"] = kw["mode"]
            row["model_path"] = str(kw["model"])
            row["log_path"] = str(lp)
            if mode == "arm_fault" and on and not is_prof:
                row["new_faults"] = row["stderr_faults"] = 1
            g_ok, g_errs = evaluate_arm_gate(
                row, expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"),
                allow_early_eos_jobs=kw.get("allow_early_eos_jobs"), expected_gumbel_flag=kw.get("expected_gumbel_flag"),
                expected_fp4_global_fmt=kw.get("expected_fp4_global_fmt"),
                expected_dispatch_records=kw.get("expected_dispatch_records"),
                expected_shadow_banner=kw.get("expected_shadow_banner"),
                expected_shadow_dispatches=kw.get("expected_shadow_dispatches"),
                expected_shadow_pool_dispatches=kw.get("expected_shadow_pool_dispatches"))
            row["gate_ok"] = bool(g_ok)
            row["gate_errors"] = g_errs
            row["unreaped_pid"] = None
            row["timed_out"] = row["forced_termination"] = False
            lname = Path(kw["log_path"]).name
            if not is_prof and ((mode == "sh0_gate_false" and lname.endswith("_sh0.log"))
                               or (mode == "def_ref_gate_false" and lname.endswith("_def_ref.log"))):
                row["gate_ok"] = False
                row["gate_errors"] = list(row["gate_errors"]) + ["injected arm gate_ok=False failure"]
            return row

        orig_rs_sh = g_ns["run_serve_arm"]
        orig_lp_sh = g_ns["long_prompt_ids"]
        orig_jf_sh = g_ns["journal_faults_since_or_raise"]
        sh_jfault: list[str] = []
        saved_ft_stats = int(_FAULT_STATS["stderr_faults"])
        sh_args_ns = argparse.Namespace(
            binary=Path("/bin/true"), gsq_model=Path("/tmp/gsq.gguf"), q5_model=Path("/tmp/q5.gguf"),
            q4_model=Path("/tmp/q4.gguf"), drafter=Path("/tmp/draft.gguf"),
            ctx=8192, timeout=30.0, cursor="selftest-sh-cursor")
        try:
            g_ns["run_serve_arm"] = _fake_sh_serve
            g_ns["long_prompt_ids"] = lambda b, m, kind, min_tokens=256: [700 + i for i in range(420)]
            g_ns["journal_faults_since_or_raise"] = lambda cur: list(sh_jfault)
            _FAULT_STATS["stderr_faults"] = 0
            with tempfile.TemporaryDirectory(prefix="muse_2av_sh_sec_") as td_shs:
                ld_sh = Path(td_shs)
                r_sec = run_shadow_head_section(sh_args_ns, ld_sh)
                ck(r_sec["pass"] is True and r_sec["total_new_gpu_faults"] == 0
                   and set(r_sec["pairs"]) == {"gsq_balanced", "gsq_lossless", "q4_balanced", "gsq_sampled", "q5_sampled"}
                   and all(p["pass"] for p in r_sec["pairs"].values())
                   and r_sec["pairs"]["gsq_balanced"]["df2_head"]["speedup"] == 2.0
                   and r_sec["pairs"]["gsq_balanced"]["e2e_speedup_sh2_vs_sh0"] == 1.2,
                   "run_shadow_head_section mocked baseline passes all 5 pairs with df2_head and E2E speedups")
                # #739: sequence/label guard and length-aware timing checks.
                ck(r_sec["design"] == "ordered_paired_pilot"
                   and r_sec["is_abba"] is False
                   and r_sec["arm_sequence"] == ["def_ref", "sh0", "sh2"]
                   and r_sec["prof_arm_sequence"] == ["sh0_prof", "sh2_prof"]
                   and validate_experiment_label(r_sec["section_label"], r_sec["arm_sequence"])[0] is True
                   and all(p["design"] == "ordered_paired_pilot" and p["is_abba"] is False
                           and p["timing_length_aware"]["all_lengths_matched"] is True
                           and p["timing_length_aware"]["any_early_eos"] is False
                           and p["timing_length_aware"]["matched_length_comparable"] is True
                           for p in r_sec["pairs"].values()),
                   "run_shadow_head_section labels itself as ordered_paired_pilot (not ABBA) with length-aware timing")
                ck(classify_arm_sequence(["sh0", "sh2"])["design"] == "ordered_paired_pilot"
                   and classify_arm_sequence(["sh0", "sh2"])["is_abba"] is False
                   and classify_arm_sequence(["0", "1"])["is_abba"] is False
                   and classify_arm_sequence(["def_ref", "sh0", "sh2"])["is_abba"] is False
                   and classify_arm_sequence(["0", "1", "1", "0"])["is_abba"] is True
                   and classify_arm_sequence(["A0", "B0", "B1", "A1"])["is_abba"] is True
                   and classify_arm_sequence(["0", "1", "0", "1"])["design"] == "repeated_ab"
                   and classify_arm_sequence(["0", "1", "0", "1"])["is_abba"] is False
                   and classify_arm_sequence(["0", "0", "0", "0"])["is_abba"] is False,
                   "classify_arm_sequence distinguishes ordered pairs and repeated AB from true repeated ABBA")
                ck(validate_experiment_label("Live Card-0 Track B2 Opt-In ABBA", ["def_ref", "sh0", "sh2"])[0] is False
                   and validate_experiment_label("shadow_head ABBA", ["sh0", "sh2"])[0] is False
                   and validate_experiment_label("ABBA speed test", ["0", "1"])[0] is False
                   and validate_experiment_label("ABBA speed test", ["0", "1", "0", "1"])[0] is False
                   and validate_experiment_label("Track B2 Ordered Paired Pilot", ["def_ref", "sh0", "sh2"])[0] is True
                   and validate_experiment_label("Track A IQ m16 v2 ABBA", ["0", "1", "1", "0"])[0] is True
                   and validate_experiment_label("Track A IQ m16 v2 ABBA", ["A0", "B0", "B1", "A1"])[0] is True,
                   "validate_experiment_label forbids ABBA labels on ordered off/on pairs and allows them only on ABBA")
                _t_eq = summarize_length_aware_timing(
                    {"code": {"tokens": list(range(64)), "decode_ms": 640.0, "decode_tok_s": 100.0}},
                    {"code": {"tokens": list(range(64)), "decode_ms": 512.0, "decode_tok_s": 125.0}},
                    ("code",), gen_cap=64)
                ck(_t_eq["all_lengths_matched"] is True and _t_eq["any_early_eos"] is False
                   and _t_eq["matched_length_comparable"] is True
                   and _t_eq["weighted_tok_s_a"] == 100.0 and _t_eq["weighted_tok_s_b"] == 125.0
                   and _t_eq["weighted_speedup"] == 1.25,
                   "summarize_length_aware_timing computes exact matched full-cap timing")
                _t_mismatch = summarize_length_aware_timing(
                    {"code": {"tokens": list(range(64)), "decode_ms": 640.0, "decode_tok_s": 100.0}},
                    {"code": {"tokens": list(range(20)), "decode_ms": 160.0, "decode_tok_s": 125.0}},
                    ("code",), gen_cap=64)
                ck(_t_mismatch["all_lengths_matched"] is False and _t_mismatch["any_early_eos"] is True
                   and _t_mismatch["matched_length_comparable"] is False
                   and _t_mismatch["per_job"]["code"]["length_matched"] is False
                   and _t_mismatch["per_job"]["code"]["early_eos_b"] is True,
                   "summarize_length_aware_timing flags unequal early-EOS arm lengths as non-comparable")
                _t_multi = summarize_length_aware_timing(
                    {"code": {"tokens": list(range(64)), "decode_ms": 640.0, "decode_tok_s": 100.0},
                     "math": {"tokens": list(range(16)), "decode_ms": 80.0, "decode_tok_s": 200.0}},
                    {"code": {"tokens": list(range(64)), "decode_ms": 640.0, "decode_tok_s": 100.0},
                     "math": {"tokens": list(range(16)), "decode_ms": 80.0, "decode_tok_s": 200.0}},
                    ("code", "math"), gen_cap=64)
                ck(_t_multi["all_lengths_matched"] is True and _t_multi["any_early_eos"] is True
                   and _t_multi["total_gen_a"] == 80 and _t_multi["total_decode_ms_a"] == 720.0
                   and abs(_t_multi["weighted_tok_s_a"] - (80.0 / 0.72)) < 1e-4
                   and abs(_t_multi["weighted_tok_s_a"] - 150.0) > 30.0,
                   "summarize_length_aware_timing uses token-weighted throughput rather than unweighted short-job mean")
                ck(all("B70_MUSE_DF2_SHADOW_HEAD" not in s["env_extra"] and s["expected_shadow_banner"] is False
                       for s in sh_seen if Path(s["log_path"]).name.endswith("_def_ref.log"))
                   and all(s["env_extra"].get("B70_MUSE_DF2_SHADOW_HEAD") == "0" for s in sh_seen
                           if "_sh0" in Path(s["log_path"]).name and not Path(s["log_path"]).name.endswith("_def_ref.log"))
                   and all(s["env_extra"].get("B70_MUSE_DF2_SHADOW_HEAD") == "2" for s in sh_seen
                           if "_sh2" in Path(s["log_path"]).name)
                   and all(s["env_extra"].get("B70_MUSE_DF2_SHADOW_STATS") == "1" for s in sh_seen),
                   "section passes explicit SHADOW_HEAD=0 on sh0, =2 on sh2, unset on def_ref, STATS=1 on every arm")
                samp_kws = [s for s in sh_seen if "1.0" in s["extra_args"] and "_sh2.log" in Path(s["log_path"]).name]
                ck(len(samp_kws) == 2
                   and all(s["extra_args"][:9] == ["--temp", "1.0", "--top-p", "0.95", "--top-k", "64", "--seed", "42", "--spec"]
                           and s["expected_shadow_pool_dispatches"] == "positive" for s in samp_kws)
                   and {Path(s["model"]).name for s in samp_kws} == {"gsq.gguf", "q5.gguf"}
                   and any(s["model"] == sh_args_ns.q4_model for s in sh_seen),
                   "sampled pairs use exact temp/top-p/top-k/seed flags on GSQ and Q5, plus Q4 balanced pair")
                ck(all(s.get("expected_dispatch_records") == len(s["jobs"]) for s in sh_seen)
                   and all(s.get("expected_shadow_pool_dispatches") == (
                       "positive" if (s["env_extra"].get("B70_MUSE_DF2_SHADOW_HEAD") == "2" and "1.0" in s["extra_args"])
                       else "zero") for s in sh_seen)
                   and set(r_sec["pairs"]["gsq_balanced"]["prof_runs"]) == {"sh0_prof", "sh2_prof"}
                   and all(r_sec["pairs"][pk]["prof_runs"] == {} for pk in r_sec["pairs"] if pk != "gsq_balanced"),
                   "shadow section passes per-job record counts, Carbon P2-3 pool specs and per-pair prof_rows scoping")
                for mtag, desc in (
                    ("lossless_sha", "lossless SHA mismatch"),
                    ("sh2_no_disp", "missing sh2 dispatches lines"),
                    ("sampled_pool_zero", "sampled sh2 pool_dispatches==0"),
                    ("sh2_vram_big", "excessive sh2 VRAM delta 0.40 GiB"),
                    ("arm_fault", "arm stderr fault injection"),
                    ("sh2_bad_bit_banner", "sh2 banner 2-bit instead of expected 1-bit"),
                    ("sh2_bad_src_banner", "sh2 banner wrong head source format"),
                    ("sh2_prof_2bit_q5_banner", "sh2_prof emitting 2-bit of Q5_K banner on GSQ"),
                    ("sh2_prof_bad_src_banner", "sh2_prof emitting wrong head source format banner"),
                    ("pool_frac_malformed", "pool_dispatches=0.5 malformed line"),
                    ("pool_gt_disp", "dispatches=0 pool_dispatches=1"),
                    ("fewer_stats_records", "1 df2_shadow stats record for 2 jobs"),
                    ("sh0_gate_false", "sh0 gate_ok=False with clean metrics"),
                    ("def_ref_gate_false", "def_ref gate_ok=False with clean metrics"),
                ):
                    sh_mut["mode"] = mtag
                    r_m = run_shadow_head_section(sh_args_ns, ld_sh)
                    ck(r_m["pass"] is False and any(not p["pass"] for p in r_m["pairs"].values()),
                       f"run_shadow_head_section fails closed on {desc}")
                    if mtag in ("sh0_gate_false", "def_ref_gate_false"):
                        ck(any("injected arm gate_ok=False failure" in e
                               for e in r_m["pairs"]["gsq_balanced"]["errors"]),
                           f"{mtag} preserves arm gate_errors in pair gate errors")
                    if mtag in ("sh2_prof_2bit_q5_banner", "sh2_prof_bad_src_banner"):
                        pr_g = r_m["pairs"]["gsq_balanced"]
                        ck(pr_g["sh2"]["gate_ok"] is True
                           and pr_g["prof_runs"]["sh2_prof"]["gate_ok"] is False
                           and pr_g["prof_runs"]["sh2_prof"]["banner_df2_shadow"]["bit_depth"] in (1, 2)
                           and any("sh2_prof banner" in e for e in pr_g["prof_runs"]["sh2_prof"]["gate_errors"]),
                           f"{mtag} fails closed specifically on sh2_prof banner validation while sh2 passes")
                sh_mut["mode"] = None
                sh_jfault.append("xe 0000:03:00.0: Fault response")
                r_jf = run_shadow_head_section(sh_args_ns, ld_sh)
                ck(r_jf["pass"] is False and r_jf["total_new_gpu_faults"] == 1 and r_jf["faults_ok"] is False,
                   "run_shadow_head_section fails closed on campaign journal fault (TOTAL_NEW_GPU_FAULTS=1)")
                sh_jfault.clear()
        finally:
            g_ns["run_serve_arm"] = orig_rs_sh
            g_ns["long_prompt_ids"] = orig_lp_sh
            g_ns["journal_faults_since_or_raise"] = orig_jf_sh
            _FAULT_STATS["stderr_faults"] = saved_ft_stats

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

    # Final Astra delta regression checks (P1-1 GuC..reset across 4 MiB trim, P2-6 post-term echo dedup, P2-7 pin w/o baseline)
    from collections import deque as _deque
    import types as _types
    from unittest.mock import patch as _patch
    _rf, _wf = os.pipe()
    try:
        _s_guc = DeadlineBenchServe.__new__(DeadlineBenchServe)
        _s_guc.buf = bytearray()
        _s_guc._stdout_partial = b""
        _s_guc._stdout_partial_saw_guc = False
        _s_guc.live_stdout_faults = 0
        _s_guc.live_stdout_fault_lines = []
        _s_guc.live_stderr_faults = 0
        _s_guc.live_journal_faults = 0
        _s_guc.log_path = Path("/nonexistent_2av_stderr")
        _s_guc.latched_fault = None
        _s_guc.proc = _types.SimpleNamespace(stdout=os.fdopen(_rf, "rb", buffering=0))
        _chunks = _deque([b"." * 65536] * 64 + [b" GuC " + b"." * 4096, b" reset\n", b""])
        _raised_guc = False
        with _patch.object(select, "select", lambda *a: ([_rf], [], [])), _patch.object(os, "read", lambda fd, n: _chunks.popleft()):
            _s_guc._drain_stdout_and_check_faults()
            try:
                _s_guc._drain_stdout_and_check_faults(final=True)
            except GpuFaultError:
                _raised_guc = True
        ck(_raised_guc and _s_guc.live_stdout_faults >= 1,
           "4 MiB partial line followed by GuC + 4096 dots + reset\\n triggers GpuFaultError")
        try:
            _s_guc.proc.stdout.close()
        except OSError:
            pass
    finally:
        try:
            os.close(_wf)
        except OSError:
            pass
    _tot_p26, _ok_p26 = combine_fault_totals(
        1, 1, journal_ok=True,
        journal_lines=["xe 0000:43:00.0: Fault response"],
        stderr_lines=["xe 0000:43:00.0: Fault response"],
        stdout_lines=["xe 0000:43:00.0: Fault response"])
    ck(_tot_p26 == 1 and _ok_p26 is False,
       "post-termination echoed journal+stdout+stderr fault merges to TOTAL_NEW_GPU_FAULTS=1")
    _pin_err = ""
    _argv_saved = sys.argv[:]
    _chk_saved = g_ns["check_wave2av_binary"]
    try:
        g_ns["check_wave2av_binary"] = lambda *a, **kw: None
        sys.argv = ["bench_muse_2av_abba.py", "--binary", __file__, "--baseline-sha256", "0" * 64,
                    "--out-dir", "/tmp/unused_2av_pin_test"]
        main()
    except RuntimeError as _exc:
        _pin_err = str(_exc)
    finally:
        g_ns["check_wave2av_binary"] = _chk_saved
        sys.argv = _argv_saved
    ck("requires --baseline-binary" in _pin_err,
       "main() rejects --baseline-sha256 without --baseline-binary")
    print(f"SELF_TEST checks={checks} failures={failures}")
    return 0 if (failures == 0 and checks > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
