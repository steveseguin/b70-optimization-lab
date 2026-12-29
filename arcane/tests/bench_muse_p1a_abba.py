#!/usr/bin/env python3
"""Wave-P1A Muse Glimmer 1.5 live Card-0 ABBA benchmark & parity harness (stdlib only).

Fresh-process B70_PROF=0 comparisons (baseline binary/env vs candidate binary/env) on Card 0 only:
  Track 1 (t1_cliff)     UD-Q5_K_XL S=1,2,3,4 Balanced f16 ctx=8192 --wide-bench ABBA
                         (A env rollback B70_MUSE_KQ_MIN_M=5,B70_MUSE_Q8P_MIN_M=5 vs B candidate default KQ=4,Q8P=4;
                         stderr must show int8 min_M=5 on A and min_M=4 on B). S=1 wide-bench runs B=1 on --slots 2
                         because Muse supports_wide_batch() requires slots_ > 1 (labeled S=2-alloc B=1 wide control).
                         Plus DFlash-2 (dflash-...-Q4_K_M.gguf) --spec 3 and --spec 7 Balanced & Lossless sanity on
                         --slots 1 with ONE shared prompt seed and full requested gen token count; Lossless DF2 token
                         list must equal plain Lossless token list and arms must carry the dflash2=<k> decode marker.
  Track 2 (t2_gsq_wide)  GSQ-RCO-IQ3_XXS lifted slots_>1 fast paths (B70_MUSE_WIDE_FAST_PATHS=0 vs =1):
                         S=4,8,16 Balanced f16 ctx=8192 and hyb_fp4 (--kv q8_0 + B70_MUSE_GLOBAL_KV_FP4=1) ctx=16384.
                         Each (KV config, S) runs --wide-bench ABBA (decode agg tok/s, VRAM) AND --serve WC+WN ABBA
                         (WC chunk prefill at P=512 tokens/slot in 256-row WC chunks, WN decode agg tok/s at need=1,
                         VRAM footprint, and IQ strip / IQ m16 / FP4 slab dispatch gates).
  Track 3 (t3_q4_vram)   UD-Q4_K_XL S=8,16 hyb_fp4 ctx=16384 --wide-bench clean-fit checks: < 32 GiB VRAM, no OOM,
                         and TOTAL_NEW_GPU_FAULTS=0.
  Track 4 (t4_lossless)  Lossless f16 engine token-ID parity vs single-sequence greedy reference
                         (B70_WIDE_PARITY_STEPS=gen, full parity steps; NOT a direct FP32 arithmetic 0-ULP proof):
                         B=8, B=15, B=16 short arms check token-ID parity only; ONLY B=16 long (B16_long, P >= 2048,
                         default P=2112) is labeled full 32-split coverage (16 * 32 = 512 total splits with
                         kWideScratchFloats = 2,129,920 reserved for slots_ == 16). B70_GQA_SPLITK is stripped so
                         split-K cannot be disabled. Every arm must have an explicit WIDE_PARITY EXACT PASS summary,
                         0 token-ID diffs, no WIDE_PARITY_FIRST_DIFF, and rc=0 (rc=0 alone FAILS).

Safety & gating:
  - Card 0 only (--cards 0 + ZE_AFFINITY_MASK=0); B70_PROF=0 hard-pinned on every arm.
  - Fresh process per arm; campaign-wide journalctl -k cursor initialized once at campaign start and advanced
    monotonically across polls/arms (never reset per arm, so inter-arm faults are caught before the next launch).
  - Stdout and stderr fault lines tallied exactly once per arm (in finally before any raise). TOTAL_NEW_GPU_FAULTS =
    journal_faults + stderr_faults + stdout_faults. Journal failure / journal_checked=False are sticky for the campaign.
  - Any new GPU fault, timeout, unreaped process, or journal read failure aborts all further launches and still
    writes JSON/MD receipts preserving completed sections and partial-section arm summaries.
  - Bounded teardown: Q (for --serve) -> leader SIGTERM -> SIGKILL (never killpg SIGTERM first).
  - Incremental JSON + Markdown receipts after every arm; exit code 0 only when all selected tracks PASS and
    TOTAL_NEW_GPU_FAULTS == 0 and journal tracking was available and no process was left unreaped.

CPU-only self-test (no GPU, journal, network or model-file access):
  python3 -B arcane/tests/bench_muse_p1a_abba.py --self-test
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import re
import select
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
DEFAULT_BINARY = REPO_ROOT / "arcane" / "build" / "b70_engine"
MODELS_ROOT = Path("/home/steve/.local/share/b70/models")
DEFAULT_Q5_MODEL = MODELS_ROOT / "unsloth--Muse-Glimmer-1.5-30B-GGUF" / "Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf"
DEFAULT_Q4_MODEL = MODELS_ROOT / "unsloth--Muse-Glimmer-1.5-30B-GGUF" / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
DEFAULT_GSQ_MODEL = (
    MODELS_ROOT / "ISTA-DASLab--Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF" / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
)
DEFAULT_DF2_DRAFTER = MODELS_ROOT / "unsloth--Muse-Glimmer-1.5-30B-GGUF" / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"

CARD_INDEX = "0"
VRAM_LIMIT_GIB = 32.0
VRM_DELTA_DEFAULT_TOL_GIB = 0.5
MAX_PROMPT_CSV_BYTES = 120_000  # Linux MAX_ARG_STRLEN is 131,072 per single argv string.

ABBA_SEQ = (0, 1, 1, 0)              # 0 -> A (baseline / rollback env), 1 -> B (candidate / fast-path env)
ABBA_LABELS = ("A0", "B0", "B1", "A1")

ALL_TRACKS = ("t1_cliff", "t2_gsq_wide", "t3_q4_vram", "t4_lossless")
TRACK_ALIASES = {
    "all": ALL_TRACKS,
    "t1_cliff": ("t1_cliff",), "track1": ("t1_cliff",), "t1": ("t1_cliff",),
    "t2_gsq_wide": ("t2_gsq_wide",), "track2": ("t2_gsq_wide",), "t2": ("t2_gsq_wide",),
    "t3_q4_vram": ("t3_q4_vram",), "track3": ("t3_q4_vram",), "t3": ("t3_q4_vram",),
    "t4_lossless": ("t4_lossless",), "track4": ("t4_lossless",), "t4": ("t4_lossless",),
}

GPU_FAULT_RE = re.compile(
    r"ZE_RESULT_ERROR_DEVICE_LOST|Fault response|CAT error|engine reset|job timed out|Timedout job|GPU HANG|GPU coredump|GuC.*reset|"
    r"catastrophic error|Engine error|DEVICE_LOST|Xe device coredump|XE_EXEC_QUEUE|DRM_IOCTL|\bpage fault\b",
    re.IGNORECASE,
)
FAULT_RE = GPU_FAULT_RE
OOM_RE = re.compile(
    r"\boom\b|out of memory|insufficient vram|vram reserve|cannot allocate memory|"
    r"need\s+\d+\s+mib\s+(?:on rank \d+|after reserve)",
    re.IGNORECASE,
)
RE_VRAM = re.compile(r"VRAM[=: ]+([0-9.]+)\s*GiB", re.IGNORECASE)
RE_LOADED = re.compile(
    r"\[b70_engine\] Loaded .*?\(arch=([^,\s)]+).*?\| ctx=(\d+) slots=(\d+) kv=(\S+).*?\| "
    r"VRAM=([0-9.]+) GiB \| ([0-9.]+)s"
)
RE_WIDE_FAST_PATHS = re.compile(r"\bwide_fast_paths=(\d)\b")
RE_FP4_FMT = re.compile(r"\bfp4_global_fmt=(off|f16|e8m0)\b")
RE_IQ_STRIP_BANNER = re.compile(r"\[Muse\] IQ strip:[^\n]*?\bactive=(\d+)")
RE_IQ_STRIP_STATS = re.compile(r"\[Muse\] iq_strip_stats:[^\n]*?\bdispatches=(\d+)")
RE_IQ_M16_STATS = re.compile(r"\[Muse\] iq_m16_stats:[^\n]*?\bdispatches=(\d+)")
RE_FP4_SLAB_STATS = re.compile(r"\[Muse\] fp4_pf_slab_stats:[^\n]*?\bdispatches=(\d+)")

RE_WIDE_PREFILL = re.compile(
    r"^WIDE_PREFILL\s+B=(\d+)\s+P=(\d+)\s+\((\d+)\s+tok\)\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+agg\s+tok/s\)",
    re.M,
)
RE_WIDE_DECODE = re.compile(
    r"^WIDE_DECODE\s+B=(\d+)\s+gen=(\d+)\s+\((\d+)\s+tok\)\s+in\s+([0-9.]+)\s+ms\s*\|\s*"
    r"([0-9.]+)\s+agg\s+tok/s\s*\|\s*([0-9.]+)\s+tok/s/slot\s*\|\s*([0-9.]+)\s+ms/step\s*\[([^\]]*)\]([^\n]*)$",
    re.M,
)
# Anchored with \s+slots= so WIDE_PARITY_FIRST_DIFF never matches this pattern.
RE_WIDE_PARITY = re.compile(
    r"^WIDE_PARITY\s+slots=0\.\.(\d+)\s+steps=(\d+)/(\d+)\s*\|\s*"
    r"tokens=(\d+)/(\d+)\s*\(([0-9.]+)%\)\s*\|\s*exact_slots=(\d+)/(\d+)\s*\[([^\]]+)\]\s*$",
    re.M,
)
RE_WIDE_FIRST_DIFF = re.compile(
    r"^WIDE_PARITY_FIRST_DIFF\s+slot=(-?\d+)\s+step=(-?\d+)\s+wide=(-?\d+)\s+ref=(-?\d+)\s*$",
    re.M,
)
RE_SLOT0_TOKENS = re.compile(r"^SLOT0_TOKENS\s+(-?\d+(?:,-?\d+)*)\s*$", re.M)

RE_SINGLE_PREFILL = re.compile(r"^PREFILL\s+(\d+)\s+tok\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)", re.M)
RE_SINGLE_DECODE = re.compile(
    r"^DECODE\s+(\d+)\s+tok\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)\s*\[([^\]]*)\]\s*$", re.M
)
RE_SINGLE_TOKENS = re.compile(r"^TOKENS\s+(-?\d+(?:,-?\d+)*)\s*$", re.M)
RE_ACCEPT = re.compile(r"accept=(\d+)/(\d+)\s*\(([0-9.]+)%\)")
RE_STEPS = re.compile(r"\bsteps=(\d+)")
RE_SPEC = re.compile(r"\b(dflash2|mtp)=(\d+)")
RE_DFLASH2_MARKER = re.compile(r"\bdflash2=(\d+)\b")
RE_MODE = re.compile(r"\bmode=(lossless|balanced|speed)\b")
RE_KQ_MIN_M = re.compile(r"\[Muse\] KQ XMX tiles:[^\n]*?\bint8 min_M=(-?\d+)\b")
RE_Q8P_MIN_M = re.compile(r"\[Muse\] Q8_0_P XMX:[^\n]*?\bint8 min_M=(-?\d+)\b")

RE_WCOK = re.compile(r"^@@WCOK\s+(-?\d+)\s+([0-9.]+)\s*$")
RE_WOK = re.compile(r"^@@WOK\s+(\S+)\s+([0-9.]+)\s*$")
RE_OK = re.compile(r"^@@OK\s*$")

SANITIZED_PREFIXES = ("B70_MUSE_",)
SANITIZED_KEYS = {
    "B70_PROF", "B70_WIDE_PARITY_STEPS", "B70_HOST_CACHE", "B70_PROMPT_LOOKUP",
    "B70_PREFILL_CHUNK", "B70_VERIFY_CHUNK", "B70_XMX_PREFILL", "B70_FA_XMX", "B70_FA_XMX_EXT",
    "B70_GQA_SPLITK",
}

_ACTIVE_PROCS: set[subprocess.Popen[Any]] = set()
_ACTIVE_LOCK = threading.Lock()


class GpuFaultError(RuntimeError):
    """New kernel or runtime GPU fault: abort all further launches immediately."""


class CampaignAbortError(RuntimeError):
    """Fail-closed campaign abort (journal unreadable, timeout, unreaped process, or startup/preflight failure)."""


class StdoutEOFError(EOFError):
    """Process stdout hit EOF / process exited (distinct from a per-read timeout)."""


# ---------------------------------------------------------------------------
# Pure helpers: tokens, env, regex parsers, ABBA stats, arm gates


def parse_sections(raw: str) -> list[str]:
    if not raw or not raw.strip():
        raise ValueError("--sections must not be empty")
    out: list[str] = []
    for part in raw.split(","):
        key = part.strip().lower()
        if key not in TRACK_ALIASES:
            raise ValueError(f"Unknown section {part!r}; known: {sorted(TRACK_ALIASES)}")
        for name in TRACK_ALIASES[key]:
            if name not in out:
                out.append(name)
    return out


def make_prompt_tokens(n: int, seed: int = 1) -> list[int]:
    """Deterministic ordinary token IDs in [1000, 60000) (below vocab, away from BOS/EOS)."""
    if n < 0:
        raise ValueError(f"prompt token count must be >= 0 (got {n})")
    out: list[int] = []
    x = (seed * 2654435761 + 12345) & 0xFFFFFFFF
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(1000 + (x % 59000))
    return out


def prompt_csv(tokens: Sequence[int]) -> str:
    csv = ",".join(str(int(t)) for t in tokens)
    if len(csv.encode("utf-8")) > MAX_PROMPT_CSV_BYTES:
        raise ValueError("prompt --tokens CSV exceeds safe argv size limit")
    return csv


def context_budget_errors(ctx: int, items: Sequence[tuple[str, int, int]]) -> list[str]:
    """items: (label, prompt_tokens, gen_tokens). Every token index must stay inside [0, ctx)."""
    errs: list[str] = []
    if ctx < 1:
        return [f"ctx must be >= 1 (got {ctx})"]
    for label, p, g in items:
        if p < 1 or g < 1:
            errs.append(f"{label}: prompt ({p}) and gen ({g}) must be >= 1")
        elif p + g >= ctx:
            errs.append(f"{label}: prompt({p}) + gen({g}) = {p + g} reaches/exceeds ctx={ctx}")
    return errs


def make_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for k in list(env.keys()):
        if k in SANITIZED_KEYS or any(k.startswith(p) for p in SANITIZED_PREFIXES):
            env.pop(k, None)
    env.update({
        "ZE_ENABLE_PCI_ID_DEVICE_ORDER": "1",
        "ZES_ENABLE_SYSMAN": "1",
        "B70_MUSE_FAST_LOAD": "1",
        "B70_MUSE_HYBRID_KV": "0",
        "B70_MUSE_GLOBAL_KV_FP4": "0",
    })
    if extra:
        for k, v in extra.items():
            env[str(k)] = str(v)
    # Hard-pinned measurement & Card-0 contract: never overridable by arm extra env or caller env.
    env.pop("B70_GQA_SPLITK", None)  # never allow B70_GQA_SPLITK=0 to bypass split-K
    env["B70_PROF"] = "0"
    env["ZE_AFFINITY_MASK"] = "0"
    env["B70_HOST_CACHE"] = "0"
    env["B70_PROMPT_LOOKUP"] = "0"
    return env


def t1_baseline_env(baseline_min_m: int = 5) -> dict[str, str]:
    """Env rollback arm A: KQ=baseline_min_m, Q8P=baseline_min_m (default 5, pre-P1A default above the S=4 cliff)."""
    return {"B70_MUSE_KQ_MIN_M": str(baseline_min_m), "B70_MUSE_Q8P_MIN_M": str(baseline_min_m), "B70_WIDE_PARITY_STEPS": "0"}


def t1_candidate_env(candidate_min_m: int | None = None) -> dict[str, str]:
    """Candidate arm B: default candidate (KQ/Q8P compiled default 4) unless explicitly pinned."""
    env: dict[str, str] = {"B70_WIDE_PARITY_STEPS": "0"}
    if candidate_min_m is not None:
        env["B70_MUSE_KQ_MIN_M"] = str(candidate_min_m)
        env["B70_MUSE_Q8P_MIN_M"] = str(candidate_min_m)
    return env


def fp4_kv_env(fp4_on: bool) -> dict[str, str]:
    if fp4_on:
        return {
            "B70_MUSE_GLOBAL_KV_FP4": "1",
            "B70_MUSE_GLOBAL_KV_FP4_FMT": "f16",
            "B70_MUSE_HYBRID_KV": "1",
        }
    return {"B70_MUSE_GLOBAL_KV_FP4": "0", "B70_MUSE_HYBRID_KV": "0"}


def parse_kv_fields(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k and k not in out:
                out[k] = v
    return out


def _kv_int(fields: dict[str, str], key: str) -> int | None:
    v = fields.get(key)
    if v is None or not re.fullmatch(r"-?\d+", v):
        return None
    return int(v)


def parse_ready_line(line: str) -> dict[str, Any]:
    f = parse_kv_fields(line)
    return {
        "arch": f.get("arch"),
        "ctx": _kv_int(f, "ctx"),
        "kv": f.get("kv"),
        "slots": _kv_int(f, "slots"),
        "tp": _kv_int(f, "tp"),
        "spec": f.get("spec"),
        "mtp": _kv_int(f, "mtp"),
    }


def parse_cap_line(line: str) -> dict[str, Any]:
    f = parse_kv_fields(line)
    return {
        "wide_mask": _kv_int(f, "wide_mask"),
        "slot_chunk": _kv_int(f, "slot_chunk"),
        "host_cache": _kv_int(f, "host_cache"),
    }


def _parse_bracket_kv(bracket: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in bracket.split(","):
        tok = tok.strip()
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def count_fault_lines(text: str) -> int:
    return sum(1 for line in text.splitlines() if FAULT_RE.search(line))


def parse_wide_stdout(text: str) -> dict[str, Any]:
    res: dict[str, Any] = {
        "batch_size": None, "prefill_batch_size": None, "prompt_len": None, "prefill_tokens": None, "prefill_ms": None,
        "prefill_agg_tok_s": None, "gen_tokens": None, "decode_tokens": None, "decode_ms": None,
        "decode_agg_tok_s": None, "slot_tok_s": None, "ms_per_step": None,
        "decode_kv": None, "decode_slots": None, "decode_ctx": None, "decode_mtp": None,
        "parity": None, "parity_exact_pass": False, "parity_first_diff": None,
        "slot0_tokens": None, "engine_errors": [],
    }
    for m in RE_WIDE_PREFILL.finditer(text):
        res["prefill_batch_size"] = int(m.group(1))
        if res["batch_size"] is None:
            res["batch_size"] = int(m.group(1))
        res["prompt_len"] = int(m.group(2))
        res["prefill_tokens"] = int(m.group(3))
        res["prefill_ms"] = float(m.group(4))
        res["prefill_agg_tok_s"] = float(m.group(5))
    for m in RE_WIDE_DECODE.finditer(text):
        br = _parse_bracket_kv(m.group(8))
        res["batch_size"] = int(m.group(1))
        res["gen_tokens"] = int(m.group(2))
        res["decode_tokens"] = int(m.group(3))
        res["decode_ms"] = float(m.group(4))
        res["decode_agg_tok_s"] = float(m.group(5))
        res["slot_tok_s"] = float(m.group(6))
        res["ms_per_step"] = float(m.group(7))
        res["decode_kv"] = br.get("kv")
        res["decode_slots"] = int(br["slots"]) if br.get("slots", "").isdigit() else None
        res["decode_ctx"] = int(br["ctx"]) if br.get("ctx", "").isdigit() else None
        res["decode_mtp"] = int(br["mtp"]) if br.get("mtp", "").lstrip("-").isdigit() else None
    for m in RE_WIDE_PARITY.finditer(text):
        exact_slots, expected_slots = int(m.group(7)), int(m.group(8))
        status = m.group(9).strip()
        psteps, gsteps = int(m.group(2)), int(m.group(3))
        matched_toks, total_toks = int(m.group(4)), int(m.group(5))
        exact_pass = (
            status == "EXACT PASS" and exact_slots == expected_slots and expected_slots > 0
            and total_toks > 0 and matched_toks == total_toks and psteps == gsteps and gsteps > 0
        )
        res["parity"] = {
            "slots_hi": int(m.group(1)), "parity_steps": psteps, "gen_steps": gsteps,
            "matched_tokens": matched_toks, "total_tokens": total_toks,
            "match_pct": float(m.group(6)), "exact_slots": exact_slots,
            "expected_slots": expected_slots, "status": status,
            "exact_pass": exact_pass,
        }
        res["parity_exact_pass"] = exact_pass
    dm = RE_WIDE_FIRST_DIFF.search(text)
    if dm:
        res["parity_first_diff"] = {
            "slot": int(dm.group(1)), "step": int(dm.group(2)),
            "wide": int(dm.group(3)), "ref": int(dm.group(4)),
        }
    st = RE_SLOT0_TOKENS.search(text)
    if st:
        res["slot0_tokens"] = [int(x) for x in st.group(1).split(",") if x.strip()]
    res["engine_errors"] = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("@@ERR")]
    return res


def token_sha256(tokens: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(t)) for t in tokens).encode("ascii")).hexdigest()


def parse_single_stdout(text: str) -> dict[str, Any]:
    res: dict[str, Any] = {
        "prefill_tokens": None, "prefill_ms": None, "prefill_tok_s": None,
        "decode_tokens_reported": None, "decode_ms": None, "decode_tok_s": None,
        "decode_kv": None, "decode_mode": None, "decode_slots": None, "decode_mtp": None, "dflash2_spec": None,
        "steps": None, "accept_num": None, "accept_den": None, "accept_pct": None,
        "tokens": None, "token_sha256": None, "engine_errors": [],
    }
    for m in RE_SINGLE_PREFILL.finditer(text):
        res["prefill_tokens"] = int(m.group(1))
        res["prefill_ms"] = float(m.group(2))
        res["prefill_tok_s"] = float(m.group(3))
    for m in RE_SINGLE_DECODE.finditer(text):
        br = _parse_bracket_kv(m.group(4))
        raw_br = m.group(4)
        res["decode_tokens_reported"] = int(m.group(1))
        res["decode_ms"] = float(m.group(2))
        res["decode_tok_s"] = float(m.group(3))
        res["decode_kv"] = br.get("kv")
        mm = RE_MODE.search(raw_br)
        res["decode_mode"] = mm.group(1) if mm else None
        res["decode_slots"] = int(br["slots"]) if br.get("slots", "").isdigit() else None
        ms = RE_SPEC.search(raw_br)
        res["decode_mtp"] = int(ms.group(2)) if ms else None
        md2 = RE_DFLASH2_MARKER.search(raw_br)
        res["dflash2_spec"] = int(md2.group(1)) if md2 else None
        st = RE_STEPS.search(raw_br)
        res["steps"] = int(st.group(1)) if st else None
        ac = RE_ACCEPT.search(raw_br)
        if ac:
            res["accept_num"], res["accept_den"], res["accept_pct"] = int(ac.group(1)), int(ac.group(2)), float(ac.group(3))
    tm = RE_SINGLE_TOKENS.search(text)
    if tm:
        res["tokens"] = [int(x) for x in tm.group(1).split(",") if x.strip()]
        res["token_sha256"] = token_sha256(res["tokens"])
    res["engine_errors"] = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("@@ERR")]
    return res


def parse_stderr_meta(text: str) -> dict[str, Any]:
    vrams = [float(m.group(1)) for m in RE_VRAM.finditer(text)]
    loaded = RE_LOADED.findall(text)
    loaded_kv = loaded_ctx = loaded_slots = None
    if loaded:
        last = loaded[-1]
        loaded_ctx, loaded_slots, loaded_kv = int(last[1]), int(last[2]), last[3]
    wfp_m = RE_WIDE_FAST_PATHS.findall(text)
    fp4_m = RE_FP4_FMT.findall(text)
    iq_b = RE_IQ_STRIP_BANNER.findall(text)
    oom_lines = [ln for ln in text.splitlines() if OOM_RE.search(ln)]
    strip_d = RE_IQ_STRIP_STATS.findall(text)
    m16_d = RE_IQ_M16_STATS.findall(text)
    slab_d = RE_FP4_SLAB_STATS.findall(text)
    kq_mm = RE_KQ_MIN_M.findall(text)
    q8p_mm = RE_Q8P_MIN_M.findall(text)
    return {
        "loaded_kv": loaded_kv, "loaded_ctx": loaded_ctx, "loaded_slots": loaded_slots,
        "vram_gib": max(vrams) if vrams else None,
        "wide_fast_paths": int(wfp_m[-1]) if wfp_m else None,
        "fp4_global_fmt": fp4_m[-1] if fp4_m else None,
        "iq_strip_banner_active": int(iq_b[-1]) if iq_b else None,
        # None (missing stats line) is distinct from 0 (an explicit dispatches=0 line).
        "iq_strip_dispatches": sum(int(x) for x in strip_d) if strip_d else None,
        "iq_m16_dispatches": sum(int(x) for x in m16_d) if m16_d else None,
        "fp4_pf_slab_dispatches": sum(int(x) for x in slab_d) if slab_d else None,
        "kq_min_m": int(kq_mm[-1]) if kq_mm else None,
        "q8p_min_m": int(q8p_mm[-1]) if q8p_mm else None,
        "oom_detected": bool(oom_lines), "oom_lines": oom_lines[:5],
        "stderr_faults": count_fault_lines(text),
        "stderr_tail": text[-2500:],
    }


def abba_summary(values: dict[str, float | None], key: str) -> dict[str, Any]:
    """values maps arm label ('A0','B0','B1','A1') -> metric value for 'key' or direct numeric dict."""
    out: dict[str, Any] = {"metric": key, "a0": None, "b0": None, "b1": None, "a1": None}
    for lbl in ABBA_LABELS:
        v = values.get(lbl)
        out[lbl.lower()] = v
    nums = [out[lbl.lower()] for lbl in ABBA_LABELS]
    if any(v is None or not isinstance(v, (int, float)) or float(v) <= 0 for v in nums):
        return out
    a0, b0, b1, a1 = (float(v) for v in nums)  # type: ignore[misc]
    mean_a, mean_b = (a0 + a1) / 2.0, (b0 + b1) / 2.0
    out.update({
        "mean_a": mean_a, "mean_b": mean_b,
        "ratio_b_over_a": (mean_b / mean_a) if mean_a > 0 else None,
        "delta_pct": ((mean_b / mean_a - 1.0) * 100.0) if mean_a > 0 else None,
        "min_b_over_max_a": (min(b0, b1) / max(a0, a1)) if max(a0, a1) > 0 else None,
        "control_drift_pct": (abs(a1 - a0) / mean_a * 100.0) if mean_a > 0 else None,
    })
    return out


def arm_common_errors(arm: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if arm.get("timed_out"):
        errs.append("timed out")
    if arm.get("gpu_fault_abort"):
        errs.append("GPU fault abort during arm")
    if arm.get("journal_faults", 0) != 0:
        errs.append(f"arm journal GPU faults={arm.get('journal_faults')}")
    if arm.get("stderr_faults", 0) != 0:
        errs.append(f"arm stderr GPU faults={arm.get('stderr_faults')}")
    if arm.get("stdout_faults", 0) != 0:
        errs.append(f"arm stdout GPU faults={arm.get('stdout_faults')}")
    if arm.get("unreaped"):
        errs.append("process unreaped after bounded teardown")
    if arm.get("oom_detected"):
        errs.append("VRAM OOM detected on stderr")
    vram = arm.get("vram_gib")
    if vram is None or not (0.0 < float(vram) < VRAM_LIMIT_GIB):
        errs.append(f"VRAM footprint {vram!r} not within (0, {VRAM_LIMIT_GIB}) GiB")
    return errs


def wide_arm_errors(
    arm: dict[str, Any], *, expect_b: int, slots_alloc: int, ctx: int,
    expect_wfp: int | None = None, expect_fp4_fmt: str | None = None,
    require_exact_parity: bool = False, expect_min_m: int | None = None,
    expect_prompt_tokens: int | None = None, expect_gen: int | None = None,
    expect_kv: str | None = None, expect_parity_steps: int | None = None,
) -> list[str]:
    errs = arm_common_errors(arm)
    rc = arm.get("rc")
    if rc != 0:
        errs.append(f"rc={rc} (want 0)")
    if arm.get("engine_errors"):
        errs.append(f"engine errors: {arm['engine_errors'][:2]}")
    if arm.get("batch_size") != expect_b:
        errs.append(f"batch_size={arm.get('batch_size')} (want {expect_b})")
    if "prefill_batch_size" in arm and arm.get("prefill_batch_size") != expect_b:
        errs.append(f"WIDE_PREFILL B={arm.get('prefill_batch_size')} (want {expect_b})")
    if arm.get("decode_slots") != slots_alloc:
        errs.append(f"decode slots={arm.get('decode_slots')} (want {slots_alloc})")
    if arm.get("decode_ctx") != ctx:
        errs.append(f"decode ctx={arm.get('decode_ctx')} (want {ctx})")
    if expect_kv is not None and arm.get("decode_kv") != expect_kv:
        errs.append(f"WIDE_DECODE kv={arm.get('decode_kv')} (want {expect_kv})")
    p_len = arm.get("prompt_len")
    if expect_prompt_tokens is not None:
        if p_len != expect_prompt_tokens:
            errs.append(f"WIDE_PREFILL P={p_len} (want requested prompt_tokens={expect_prompt_tokens})")
        if arm.get("prefill_tokens") != expect_b * expect_prompt_tokens:
            errs.append(f"WIDE_PREFILL tokens={arm.get('prefill_tokens')} (want {expect_b * expect_prompt_tokens})")
    g_len = arm.get("gen_tokens")
    if expect_gen is not None and g_len != expect_gen:
        errs.append(f"WIDE_DECODE gen={g_len} (want requested gen={expect_gen})")
    if isinstance(p_len, int) and isinstance(arm.get("prefill_tokens"), int) and arm["prefill_tokens"] != expect_b * p_len:
        errs.append(f"WIDE_PREFILL ({arm['prefill_tokens']} tok) != B*P ({expect_b * p_len})")
    if isinstance(g_len, int) and isinstance(arm.get("decode_tokens"), int) and arm["decode_tokens"] != expect_b * g_len:
        errs.append(f"WIDE_DECODE ({arm['decode_tokens']} tok) != B*gen ({expect_b * g_len})")
    tps = arm.get("decode_agg_tok_s")
    if tps is None or float(tps) <= 0:
        errs.append("missing or non-positive decode agg tok/s")
    if expect_wfp is not None and arm.get("wide_fast_paths") != expect_wfp:
        errs.append(f"wide_fast_paths={arm.get('wide_fast_paths')} (want {expect_wfp})")
    if expect_fp4_fmt is not None and arm.get("fp4_global_fmt") != expect_fp4_fmt:
        errs.append(f"fp4_global_fmt={arm.get('fp4_global_fmt')} (want {expect_fp4_fmt})")
    if expect_min_m is not None:
        if arm.get("kq_min_m") != expect_min_m:
            errs.append(f"effective KQ int8 min_M={arm.get('kq_min_m')} (want {expect_min_m}; missing or 'int8 off' banner fails)")
        if arm.get("q8p_min_m") != expect_min_m:
            errs.append(f"effective Q8_0_P int8 min_M={arm.get('q8p_min_m')} (want {expect_min_m}; missing or 'int8 off' banner fails)")
    if require_exact_parity:
        par = arm.get("parity")
        if not isinstance(par, dict):
            errs.append("missing explicit WIDE_PARITY summary line (rc=0 without parity summary is FAIL, not split evidence)")
        else:
            if par.get("expected_slots") != expect_b or par.get("slots_hi") != expect_b - 1:
                errs.append(f"WIDE_PARITY slots range {par.get('slots_hi')} expected_slots={par.get('expected_slots')} (want B={expect_b})")
            if par.get("matched_tokens") != par.get("total_tokens"):
                errs.append(f"WIDE_PARITY token-ID mismatches: matched={par.get('matched_tokens')}/{par.get('total_tokens')}")
            if "exact_slots" in par and par.get("exact_slots") != par.get("expected_slots"):
                errs.append(f"WIDE_PARITY exact_slots={par.get('exact_slots')}/{par.get('expected_slots')} (want all slots exact)")
            psteps = par.get("parity_steps")
            if expect_gen is not None and par.get("gen_steps") != expect_gen:
                errs.append(f"WIDE_PARITY gen_steps={par.get('gen_steps')} (want requested gen={expect_gen})")
            if expect_parity_steps is not None and psteps != expect_parity_steps:
                errs.append(f"WIDE_PARITY parity_steps={psteps} (want requested parity steps={expect_parity_steps})")
            # b70_engine.cpp: per slot 1 prefill token + parity_steps decode tokens => B * (parity_steps + 1).
            if isinstance(psteps, int) and psteps > 0 and par.get("total_tokens") != expect_b * (psteps + 1):
                errs.append(f"WIDE_PARITY total_tokens={par.get('total_tokens')} (want B*(parity_steps+1)={expect_b * (psteps + 1)})")
        if not arm.get("parity_exact_pass") or arm.get("parity_first_diff") is not None:
            errs.append(f"Lossless engine token-ID parity not exact: parity={arm.get('parity')} first_diff={arm.get('parity_first_diff')}")
    return errs


def plain_ref_errors(ref: dict[str, Any], expected_gen: int) -> list[str]:
    """Single-slot plain Lossless reference gates (no speculative drafter, no engine errors, full tokens)."""
    errs = arm_common_errors(ref)
    ref_tokens = ref.get("tokens")
    if ref.get("engine_errors"):
        errs.append(f"plain reference engine errors: {ref['engine_errors'][:2]}")
    if ref.get("dflash2_spec") is not None or (ref.get("decode_mtp") not in (None, 0)):
        errs.append(
            f"plain reference carried speculative markers (dflash2={ref.get('dflash2_spec')}, mtp={ref.get('decode_mtp')})"
        )
    if ref.get("decode_slots") != 1:
        errs.append(f"plain reference decode slots={ref.get('decode_slots')} (want 1)")
    if ref.get("rc") != 0 or not isinstance(ref_tokens, list) or len(ref_tokens) != expected_gen or ref.get("decode_mode") != "lossless":
        errs.append(
            f"Lossless plain reference failed/incomplete (rc={ref.get('rc')}, mode={ref.get('decode_mode')}, "
            f"n_tokens={len(ref_tokens) if isinstance(ref_tokens, list) else None}, want {expected_gen})"
        )
    return errs


def df2_arm_errors(
    arm: dict[str, Any], *, mode: str, spec: int, expected_gen: int,
    expect_lossless_ref_tokens: Sequence[int] | None = None,
) -> list[str]:
    errs = arm_common_errors(arm)
    if arm.get("rc") != 0:
        errs.append(f"rc={arm.get('rc')} (want 0)")
    if arm.get("engine_errors"):
        errs.append(f"engine errors: {arm['engine_errors'][:2]}")
    tps = arm.get("decode_tok_s")
    if tps is None or float(tps) <= 0:
        errs.append("missing or non-positive DF2 decode tok/s")
    if arm.get("decode_mode") != mode:
        errs.append(f"decode mode={arm.get('decode_mode')} (want {mode})")
    # Require the DFlash-specific decode marker `dflash2=<spec>` (generic mtp=<n> is not accepted).
    if arm.get("dflash2_spec") != spec or arm.get("decode_mtp") != spec:
        errs.append(f"DF2 decode marker dflash2={arm.get('dflash2_spec')} (decode_mtp={arm.get('decode_mtp')}, want dflash2={spec})")
    if arm.get("steps") is None or int(arm.get("steps") or 0) <= 0:
        errs.append("no speculative decode steps recorded")
    # Engine format (b70_engine.cpp:2396-2401): steps=<mtp_steps> ... accept=<accepted>/<drafted> (pct).
    # dflash2=7, steps=1..N, accept=0/0 means speculation never drafted: fail closed.
    acc_den = arm.get("accept_den")
    if not (isinstance(acc_den, int) and acc_den > 0):
        errs.append(f"DF2 did not draft (steps={arm.get('steps')}, accept={arm.get('accept_num')}/{acc_den})")
    toks = arm.get("tokens")
    if not isinstance(toks, list) or not toks:
        errs.append("no TOKENS output")
    elif len(toks) != expected_gen:
        errs.append(f"incomplete token list: got {len(toks)} tokens, want exactly requested gen={expected_gen}")
    if arm.get("decode_tokens_reported") is not None and int(arm["decode_tokens_reported"]) != expected_gen:
        errs.append(f"DECODE reported {arm.get('decode_tokens_reported')} tok (want {expected_gen})")
    if mode == "lossless":
        if not expect_lossless_ref_tokens:
            errs.append("Lossless DF2 arm has no complete plain Lossless reference tokens to compare against")
        elif isinstance(toks, list) and toks != list(expect_lossless_ref_tokens):
            errs.append(f"Lossless DF2 tokens differ from plain Lossless reference (engine token-ID mismatch, n={len(toks)} vs {len(expect_lossless_ref_tokens)})")
    return errs


def serve_wc_wn_errors(
    arm: dict[str, Any], *, slots: int, expect_wfp: int, fp4_on: bool,
    expected_wc_chunks: int, expected_wn_steps: int,
) -> list[str]:
    errs = arm_common_errors(arm)
    if arm.get("rc") != 0:
        errs.append(f"rc={arm.get('rc')} (want 0)")
    if arm.get("engine_errors") or arm.get("serve_errors"):
        errs.append(f"serve errors: {(arm.get('engine_errors') or []) + (arm.get('serve_errors') or [])[:2]}")
    if arm.get("ready_slots") != slots:
        errs.append(f"@@READY slots={arm.get('ready_slots')} (want {slots})")
    if arm.get("cap_slot_chunk") != 1 or arm.get("cap_wide_mask") != 1:
        errs.append(f"@@CAP slot_chunk={arm.get('cap_slot_chunk')} wide_mask={arm.get('cap_wide_mask')} (want 1,1)")
    if arm.get("wc_chunks_done") != expected_wc_chunks:
        errs.append(f"WC chunks done={arm.get('wc_chunks_done')} (want {expected_wc_chunks})")
    wc_tps = arm.get("wc_prefill_agg_tok_s")
    if wc_tps is None or float(wc_tps) <= 0:
        errs.append("missing or non-positive WC prefill agg tok/s")
    if arm.get("wn_steps_done") != expected_wn_steps:
        errs.append(f"WN steps done={arm.get('wn_steps_done')} (want {expected_wn_steps})")
    wn_tps = arm.get("wn_decode_agg_tok_s")
    if wn_tps is None or float(wn_tps) <= 0:
        errs.append("missing or non-positive WN decode agg tok/s")
    if arm.get("wn_bad_token_count", 0) != 0:
        errs.append(f"WN returned {arm.get('wn_bad_token_count')} negative/wrong-count tokens despite need=1")
    if arm.get("wide_fast_paths") != expect_wfp:
        errs.append(f"wide_fast_paths={arm.get('wide_fast_paths')} (want {expect_wfp})")
    want_fmt = "f16" if fp4_on else "off"
    if arm.get("fp4_global_fmt") != want_fmt:
        errs.append(f"fp4_global_fmt={arm.get('fp4_global_fmt')} (want {want_fmt})")
    for key in ("iq_strip_dispatches", "iq_m16_dispatches", "fp4_pf_slab_dispatches"):
        if not isinstance(arm.get(key), int):
            errs.append(f"missing required statistics line for {key} (never defaulted to 0)")
    iq_strip = arm.get("iq_strip_dispatches")
    iq_m16 = arm.get("iq_m16_dispatches")
    slab = arm.get("fp4_pf_slab_dispatches")
    if isinstance(iq_strip, int) and isinstance(iq_m16, int) and isinstance(slab, int):
        if expect_wfp == 0:
            if iq_strip != 0:
                errs.append(f"A arm (WIDE_FAST_PATHS=0) ran iq_strip dispatches={iq_strip}")
            if iq_m16 != 0:
                errs.append(f"A arm (WIDE_FAST_PATHS=0) ran iq_m16 dispatches={iq_m16}")
            if slab != 0:
                errs.append(f"A arm (WIDE_FAST_PATHS=0) ran fp4_pf_slab dispatches={slab}")
        else:
            if iq_strip <= 0:
                errs.append("B arm (WIDE_FAST_PATHS=1) had 0 iq_strip WC prefill dispatches")
            if iq_m16 <= 0:
                errs.append("B arm (WIDE_FAST_PATHS=1) had 0 iq_m16 WN decode dispatches")
            if fp4_on and slab <= 0:
                errs.append("hyb_fp4 B arm (WIDE_FAST_PATHS=1) had fp4_pf_slab dispatches <= 0 (want > 0)")
            if not fp4_on and slab != 0:
                errs.append(f"FP16 B arm (fp4_global_fmt=off) had fp4_pf_slab dispatches={slab} (want == 0)")
    return errs


def compute_overall_ok(
    sections: Sequence[dict[str, Any]], *, total_new_gpu_faults: int,
    journal_checked: bool, unreaped_processes: bool,
) -> bool:
    return (
        bool(sections) and all(s.get("ok") is True for s in sections)
        and total_new_gpu_faults == 0 and journal_checked and not unreaped_processes
    )


def exit_code_for(receipt: dict[str, Any]) -> int:
    return 0 if (receipt.get("overall_ok") is True and receipt.get("TOTAL_NEW_GPU_FAULTS") == 0) else 1


# ---------------------------------------------------------------------------
# Journal + bounded process teardown (fail-closed, tally-once)


def journal_cursor(journal_runner: Callable[..., Any] | None = None) -> tuple[str | None, str | None]:
    run = journal_runner or subprocess.run
    try:
        r = run(
            ["journalctl", "-k", "-b", "-o", "cat", "--no-pager", "-n", "1", "--show-cursor"],
            capture_output=True, text=True, timeout=15,
        )
        if r.returncode != 0:
            return None, (r.stderr or r.stdout or f"journalctl rc={r.returncode}").strip()[-400:]
        cursor = r.stdout.partition("-- cursor: ")[2].strip()
        if not cursor:
            return None, f"journalctl kernel cursor missing in output {r.stdout[-200:]!r}"
        return cursor, None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def journal_faults_since(cursor: str | None, journal_runner: Callable[..., Any] | None = None) -> tuple[int, list[str]]:
    if not cursor:
        raise RuntimeError("journal cursor is None (fail-closed)")
    run = journal_runner or subprocess.run
    r = run(
        ["journalctl", "-k", "-b", "-o", "cat", "--no-pager", "--after-cursor=" + cursor],
        capture_output=True, text=True, timeout=20,
    )
    if r.returncode != 0:
        raise RuntimeError(f"journalctl read failed rc={r.returncode}: {r.stderr[-300:]}")
    hits = [ln for ln in r.stdout.splitlines() if FAULT_RE.search(ln)]
    return len(hits), hits


def journal_read_since(cursor: str, journal_runner: Callable[..., Any] | None = None) -> tuple[int, list[str], str]:
    """Read journal delta after `cursor` and return (fault_count, fault_lines, next_cursor). Advances only on rc=0."""
    if not cursor:
        raise RuntimeError("journal cursor is None (fail-closed)")
    run = journal_runner or subprocess.run
    r = run(
        ["journalctl", "-k", "-b", "-o", "cat", "--no-pager", "--after-cursor=" + cursor, "--show-cursor"],
        capture_output=True, text=True, timeout=20,
    )
    if r.returncode != 0:
        raise RuntimeError(f"journalctl read failed rc={r.returncode}: {(r.stderr or '')[-300:]}")
    out = r.stdout or ""
    new_cursor: str | None = None
    idx = out.rfind("-- cursor: ")
    if idx >= 0:
        tail_line = out[idx:].splitlines()[0]
        cand = tail_line[len("-- cursor: "):].strip()
        if cand:
            new_cursor = cand
        out = out[:idx]
    hits = [ln for ln in out.splitlines() if FAULT_RE.search(ln)]
    if not new_cursor:
        # Never retain the old cursor after consuming entries: consecutive reads would re-count the same fault.
        raise RuntimeError(f"journalctl read returned no valid next cursor (fault_hits={len(hits)}, fail-closed)")
    return len(hits), hits, new_cursor


def _wait_proc_deadline(proc: Any, seconds: float, clock: Callable[[], float], sleeper: Callable[[float], None]) -> bool:
    """Returns True once proc.poll() is not None; never sleeps past `seconds`."""
    deadline = clock() + max(0.0, seconds)
    while True:
        if proc.poll() is not None:
            return True
        rem = deadline - clock()
        if rem <= 0:
            return proc.poll() is not None
        try:
            proc.wait(timeout=min(rem, 0.25))
            if proc.poll() is not None:
                return True
        except subprocess.TimeoutExpired:
            sleeper(min(0.05, max(0.0, rem)))


def reap_bounded(
    proc: Any | None, *, send_quit: Callable[[], None] | None = None,
    quit_grace_s: float = 8.0, term_grace_s: float = 8.0, kill_grace_s: float = 5.0,
    clock: Callable[[], float] = time.monotonic, sleeper: Callable[[float], None] = time.sleep,
    killpg: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Bounded graceful -> SIGTERM (leader) -> SIGKILL teardown. Never sends killpg SIGTERM."""
    info = {
        "already_exited": False, "quit_sent": False, "sigterm_sent": False,
        "sigkill_sent": False, "unreaped": False, "rc": None,
    }
    if proc is None:
        return info
    if proc.poll() is not None:
        info["already_exited"] = True
        info["rc"] = proc.poll()
        return info

    if send_quit is not None:
        try:
            send_quit()
            info["quit_sent"] = True
        except Exception:  # noqa: BLE001 - broken pipe means process is exiting anyway
            pass
        if _wait_proc_deadline(proc, quit_grace_s, clock, sleeper):
            info["rc"] = proc.poll()
            return info

    try:
        proc.terminate()   # leader-only SIGTERM (never group SIGTERM first)
        info["sigterm_sent"] = True
    except (ProcessLookupError, PermissionError, OSError):
        pass
    if _wait_proc_deadline(proc, term_grace_s, clock, sleeper):
        info["rc"] = proc.poll()
        return info

    try:
        proc.kill()        # SIGKILL
        info["sigkill_sent"] = True
    except (ProcessLookupError, PermissionError, OSError):
        pass
    if killpg is not None:
        try:
            killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    _wait_proc_deadline(proc, kill_grace_s, clock, sleeper)
    info["rc"] = proc.poll()
    info["unreaped"] = proc.poll() is None
    return info


def _register_proc(proc: subprocess.Popen[Any]) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_PROCS.add(proc)


def _unregister_proc(proc: subprocess.Popen[Any]) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_PROCS.discard(proc)


def _close_streams(proc: subprocess.Popen[Any]) -> None:
    for stream in (proc.stdin, proc.stdout):
        try:
            if stream is not None and not stream.closed:
                stream.close()
        except OSError:
            pass


def _cleanup_active_procs() -> None:
    with _ACTIVE_LOCK:
        procs = list(_ACTIVE_PROCS)
    for p in procs:
        reap_bounded(p, quit_grace_s=1.0, term_grace_s=2.0, kill_grace_s=2.0, killpg=os.killpg)
        _close_streams(p)


atexit.register(_cleanup_active_procs)


# ---------------------------------------------------------------------------
# Live arm runners (injected into track orchestration for clean CPU testing)


class ArmRunner:
    def __init__(
        self, *, log_dir: Path, campaign_cursor: str, timeout_s: float = 600.0,
        fault_poll_s: float = 5.0, journal_runner: Callable[..., Any] | None = None,
    ) -> None:
        self.log_dir = log_dir
        self.campaign_cursor = campaign_cursor
        self.timeout_s = float(timeout_s)
        self.fault_poll_s = float(fault_poll_s)
        self.journal_runner = journal_runner
        self.journal_cursor = campaign_cursor   # campaign-wide cursor, advanced monotonically (never reset per arm)
        self.journal_faults_total = 0
        self.journal_read_failed = False
        self.arm_records: list[dict[str, Any]] = []
        self.current_section: dict[str, Any] | None = None
        self.unreaped_count = 0
        self.teardown_issues = 0
        self.stderr_faults_total = 0
        self.stdout_faults_total = 0
        self.receipt_write_errors: list[str] = []
        self.on_arm_recorded: Callable[[dict[str, Any]], None] | None = None

    def _paths(self, label: str) -> tuple[Path, Path]:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        return self.log_dir / f"{safe}.stdout.log", self.log_dir / f"{safe}.stderr.log"

    def poll_journal_window(self, label: str) -> tuple[int, list[str]]:
        """Advance the campaign journal cursor across one successful read and tally faults once. Never resets cursor."""
        if not self.journal_cursor:
            self.journal_read_failed = True
            raise CampaignAbortError(f"No campaign journal cursor during {label} (fail-closed)")
        try:
            cnt, lines, new_cursor = journal_read_since(self.journal_cursor, self.journal_runner)
        except Exception as exc:  # noqa: BLE001
            self.journal_read_failed = True
            raise CampaignAbortError(f"Journal read failed during {label}: {type(exc).__name__}: {exc}") from exc
        if new_cursor:
            self.journal_cursor = new_cursor
        self.journal_faults_total += int(cnt)
        return int(cnt), lines

    def _poll_journal_or_abort(self, label: str, arm: dict[str, Any] | None = None) -> None:
        cnt, lines = self.poll_journal_window(label)
        if arm is not None and cnt:
            arm["journal_faults"] = int(arm.get("journal_faults", 0) or 0) + cnt
        if cnt > 0:
            raise GpuFaultError(f"New kernel GPU fault(s) during {label}: count={cnt} sample={lines[:2]}")

    def _base_arm(self, label: str, cmd: Sequence[str], binary: Path, env_extra: dict[str, str]) -> dict[str, Any]:
        return {
            "label": label, "binary": str(binary), "cmd": [str(x) for x in cmd],
            "env_extra": dict(env_extra), "b70_prof": "0", "card": CARD_INDEX,
            "rc": None, "timed_out": False, "gpu_fault_abort": False, "unreaped": False,
            "wall_s": None, "journal_faults": 0, "stderr_faults": 0, "stdout_faults": 0,
            "stdout_log": str(self._paths(label)[0]), "stderr_log": str(self._paths(label)[1]),
            "engine_errors": [], "serve_errors": [],
        }

    def _exec_process(
        self, label: str, cmd: Sequence[str], binary: Path, env_extra: dict[str, str],
        *, timeout_s: float | None = None, is_serve: bool = False,
        drive: Callable[[Any, Callable[[], str | None], list[str]], None] | None = None,
        timeout_cap_s: float | None = None,
    ) -> dict[str, Any]:
        """Run one fresh process with absolute-deadline stdout reads, campaign journal cursor, and safe reap."""
        stdout_path, stderr_path = self._paths(label)
        arm = self._base_arm(label, cmd, binary, env_extra)
        arm["serve"] = bool(is_serve)
        env = make_env(env_extra)
        cap_s = timeout_s if timeout_s is not None else self.timeout_s
        if timeout_cap_s is not None:
            cap_s = min(cap_s, timeout_cap_s)
        t0 = time.monotonic()
        deadline = t0 + cap_s

        stdout_lines: list[str] = []
        serve_errors: list[str] = []
        run_error: str | None = None
        gpu_fault_abort = False
        timed_out = False
        fatal_exc: BaseException | None = None
        reap_info: dict[str, Any] = {}
        proc: subprocess.Popen[bytes] | None = None
        fd: int | None = None
        buf = bytearray()
        eof_seen = False

        def _check_stdout_line(ln: str) -> str:
            stdout_lines.append(ln)
            if GPU_FAULT_RE.search(ln):
                raise GpuFaultError(f"GPU fault on stdout in {label}: {ln[:300]}")
            return ln

        stderr_f = stderr_path.open("wb")
        try:
            try:
                # Pre-launch check on the campaign-wide cursor catches inter-arm faults before spawning.
                self._poll_journal_or_abort(f"pre-{label} launch")
                if time.monotonic() >= deadline:
                    timed_out = True
                    run_error = run_error or f"timeout after {cap_s:.1f}s before spawn in {label}"
                    raise TimeoutError(run_error)
                proc = subprocess.Popen(
                    [str(x) for x in cmd], stdin=subprocess.PIPE if is_serve else subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=stderr_f, env=env, bufsize=0, start_new_session=True,
                )
                _register_proc(proc)
                fd = proc.stdout.fileno()  # type: ignore[union-attr]
                last_fault_poll = t0

                def read_line(max_wait_s: float | None = None) -> str | None:
                    nonlocal last_fault_poll, timed_out, run_error, eof_seen
                    t_read = time.monotonic()
                    per_read_cap = max_wait_s is not None and (t_read + max_wait_s) < deadline
                    # Absolute per-read and arm deadlines: never renewed by polling iterations.
                    read_deadline = min(deadline, t_read + max_wait_s) if max_wait_s is not None else deadline
                    while True:
                        now = time.monotonic()
                        if now >= deadline:
                            timed_out = True
                            run_error = run_error or f"timeout after {cap_s:.1f}s in {label}"
                            raise TimeoutError(run_error)
                        if (now - last_fault_poll) >= self.fault_poll_s:
                            last_fault_poll = now
                            self._poll_journal_or_abort(label, arm)
                            now = time.monotonic()
                            if now >= deadline:
                                timed_out = True
                                run_error = run_error or f"timeout after {cap_s:.1f}s in {label}"
                                raise TimeoutError(run_error)
                        # Enforce per-read deadline after journal poll and BEFORE returning buffered lines.
                        if per_read_cap and now >= read_deadline:
                            return None
                        nl = buf.find(b"\n")
                        if nl >= 0:
                            ln = bytes(buf[:nl]).decode("utf-8", errors="replace").rstrip("\r")
                            del buf[:nl + 1]
                            return _check_stdout_line(ln)
                        if eof_seen:
                            if buf:
                                ln = bytes(buf).decode("utf-8", errors="replace").rstrip("\r")
                                buf.clear()
                                return _check_stdout_line(ln)
                            raise StdoutEOFError(f"stdout EOF / process exited (rc={proc.poll()}) in {label}")
                        rem = read_deadline - now
                        if rem <= 0:
                            if per_read_cap and now < deadline:
                                return None  # per-read timeout only; absolute arm deadline not reached
                            timed_out = True
                            run_error = run_error or f"timeout after {cap_s:.1f}s in {label}"
                            raise TimeoutError(run_error)
                        rlist, _, _ = select.select([fd], [], [], min(0.25, rem))
                        if rlist:
                            chunk = os.read(fd, 65536)
                            if not chunk:
                                eof_seen = True
                                continue
                            buf.extend(chunk)
                        elif proc.poll() is not None:
                            # Process exited: drain any bytes still in pipe, then report EOF immediately.
                            r2, _, _ = select.select([fd], [], [], 0)
                            if r2:
                                chunk = os.read(fd, 65536)
                                if chunk:
                                    buf.extend(chunk)
                                    continue
                            eof_seen = True

                if not is_serve:
                    try:
                        while read_line() is not None:
                            pass
                    except StdoutEOFError:
                        pass
                    if proc.poll() is None and not timed_out and not gpu_fault_abort:
                        try:
                            rem_wait = max(0.0, deadline - time.monotonic())
                            proc.wait(timeout=rem_wait)
                        except subprocess.TimeoutExpired as exc:
                            timed_out = True
                            run_error = run_error or f"timeout waiting for process exit after stdout EOF in {label}"
                            raise TimeoutError(run_error) from exc
                elif drive is not None:
                    drive(proc, read_line, serve_errors)
            except (GpuFaultError, CampaignAbortError) as exc:
                fatal_exc = exc
                gpu_fault_abort = isinstance(exc, GpuFaultError)
                run_error = str(exc)
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                timed_out = True
                run_error = run_error or f"timeout in {label}: {exc}"
                fatal_exc = CampaignAbortError(run_error)
            except Exception as exc:  # noqa: BLE001 - non-timeout drive/EOF errors still fail this arm's gates
                run_error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                if proc is not None:
                    def _send_q() -> None:
                        if proc.stdin is not None and proc.poll() is None:
                            proc.stdin.write(b"Q\n")
                            proc.stdin.flush()
                    reap_info = reap_bounded(
                        proc, send_quit=_send_q if is_serve else None,
                        quit_grace_s=10.0, term_grace_s=8.0, kill_grace_s=5.0, killpg=os.killpg,
                    )
                    if reap_info.get("unreaped"):
                        self.unreaped_count += 1
                    if reap_info.get("sigkill_sent") or timed_out or run_error or reap_info.get("unreaped"):
                        self.teardown_issues += 1
                    # Drain trailing stdout bytes (e.g. GPU fault emitted after final @@WOK or during Q shutdown).
                    if fd is not None and not eof_seen:
                        drain_end = time.monotonic() + 2.0
                        while time.monotonic() < drain_end:
                            d_rem = max(0.0, drain_end - time.monotonic())
                            try:
                                rlist, _, _ = select.select([fd], [], [], min(0.1, d_rem))
                            except (OSError, ValueError):
                                break
                            if not rlist:
                                if proc.poll() is not None:
                                    try:
                                        r2, _, _ = select.select([fd], [], [], 0)
                                    except (OSError, ValueError):
                                        break
                                    if not r2:
                                        break
                                else:
                                    continue
                            try:
                                chunk = os.read(fd, 65536)
                            except OSError:
                                break
                            if not chunk:
                                eof_seen = True
                                break
                            buf.extend(chunk)
                            if len(buf) > 4 * 1024 * 1024:
                                break
                    while True:
                        nl = buf.find(b"\n")
                        if nl >= 0:
                            raw = bytes(buf[:nl])
                            del buf[:nl + 1]
                        elif buf:
                            raw = bytes(buf)
                            buf.clear()
                        else:
                            break
                        ln_tail = raw.decode("utf-8", errors="replace").rstrip("\r")
                        try:
                            _check_stdout_line(ln_tail)
                        except GpuFaultError as exc:
                            gpu_fault_abort = True
                            if fatal_exc is None:
                                fatal_exc = exc
                            if run_error is None:
                                run_error = str(exc)
            finally:
                if proc is not None:
                    _close_streams(proc)
                    _unregister_proc(proc)
                stderr_f.close()

            # Tally stderr + stdout fault evidence in finally BEFORE any mid-arm/post-arm journal failure raise.
            wall_s = time.monotonic() - t0
            stderr_text = _read_log(stderr_path)
            stdout_path.write_text("\n".join(stdout_lines) + ("\n" if stdout_lines else ""), encoding="utf-8")
            meta = parse_stderr_meta(stderr_text)
            stderr_n = int(meta["stderr_faults"])
            self.stderr_faults_total += stderr_n
            stdout_n = sum(1 for ln in stdout_lines if GPU_FAULT_RE.search(ln))
            self.stdout_faults_total += stdout_n
            if stdout_n > 0:
                gpu_fault_abort = True
                if run_error is None:
                    run_error = f"stdout GPU fault in {label} ({stdout_n} fault line(s))"
            arm.update({
                "rc": proc.returncode if proc is not None else None,
                "wall_s": wall_s, "timed_out": timed_out, "gpu_fault_abort": gpu_fault_abort,
                "unreaped": bool(reap_info.get("unreaped")), "run_error": run_error,
                "journal_faults": int(arm.get("journal_faults", 0)), "stderr_faults": stderr_n,
                "stdout_faults": stdout_n,
                "reap": reap_info, "serve_errors": serve_errors,
            })
            arm.update(meta)
            arm["stderr_tail"] = str(meta.get("stderr_tail", ""))[-1500:]
            if proc is not None:
                # Skip redundant post-arm poll when pre-launch check failed before Popen (proc is None).
                try:
                    self._poll_journal_or_abort(f"post-{label}", arm)
                except Exception as exc:  # noqa: BLE001 - never drop already-tallied stderr/stdout evidence
                    if fatal_exc is None:
                        fatal_exc = exc if isinstance(exc, (GpuFaultError, CampaignAbortError)) else CampaignAbortError(str(exc))
                        if isinstance(exc, GpuFaultError):
                            gpu_fault_abort = True
                        if run_error is None:
                            run_error = str(exc)
            arm["timed_out"] = timed_out
            arm["gpu_fault_abort"] = gpu_fault_abort
            arm["run_error"] = run_error
            if proc is not None:
                self.arm_records.append(arm)
                if self.on_arm_recorded is not None:
                    try:
                        self.on_arm_recorded(arm)
                    except Exception as exc:  # noqa: BLE001 - record receipt write failure without masking fault/timeout
                        msg = f"receipt write failed after {label}: {type(exc).__name__}: {exc}"
                        self.receipt_write_errors.append(msg)
                        if fatal_exc is None:
                            fatal_exc = CampaignAbortError(msg)
                        if run_error is None:
                            run_error = msg

        if fatal_exc is not None:
            raise fatal_exc
        if (gpu_fault_abort or int(arm.get("journal_faults", 0)) > 0
                or int(arm.get("stderr_faults", 0)) > 0 or int(arm.get("stdout_faults", 0)) > 0):
            raise GpuFaultError(
                f"GPU fault detected in {label} (journal={arm.get('journal_faults')}, "
                f"stderr={arm.get('stderr_faults')}, stdout={arm.get('stdout_faults')}): {run_error or ''}"
            )
        if timed_out:
            raise CampaignAbortError(f"Timeout in {label}: {run_error or 'arm timed out'}")
        if arm.get("unreaped") or reap_info.get("sigkill_sent"):
            raise CampaignAbortError(f"Process teardown failure in {label}: unreaped={arm.get('unreaped')} sigkill={reap_info.get('sigkill_sent')}")
        return arm

    def wide_bench(
        self, *, label: str, binary: Path, model: Path, slots_alloc: int, wide_b: int,
        ctx: int, kv: str, mode: str, gen: int, prompt_tokens: int, env_extra: dict[str, str],
    ) -> dict[str, Any]:
        cmd: list[str] = [
            str(binary), "--cards", CARD_INDEX, "--model", str(model), "--ctx", str(ctx),
            "--kv", kv, "--mode", mode, "--slots", str(slots_alloc), "--wide-bench", str(wide_b),
            "--gen", str(gen),
        ]
        if prompt_tokens > 0:
            cmd += ["--tokens", prompt_csv(make_prompt_tokens(prompt_tokens, seed=wide_b * 31 + ctx))]
        arm = self._exec_process(label, cmd, binary, env_extra, is_serve=False)
        arm.update(parse_wide_stdout(_read_log(stdout_log_path(arm))))
        return arm

    def single(
        self, *, label: str, binary: Path, model: Path, ctx: int, kv: str, mode: str,
        gen: int, prompt_tokens: int, env_extra: dict[str, str],
        draft: Path | None = None, spec: int | None = None, prompt_seed: int = 11,
    ) -> dict[str, Any]:
        cmd: list[str] = [
            str(binary), "--cards", CARD_INDEX, "--model", str(model), "--ctx", str(ctx),
            "--kv", kv, "--mode", mode, "--slots", "1", "--lookup", "0",
            "--gen", str(gen), "--tokens", prompt_csv(make_prompt_tokens(prompt_tokens, seed=prompt_seed)),
        ]
        if draft is not None:
            cmd += ["--draft", str(draft), "--spec", str(spec if spec is not None else 3)]
        arm = self._exec_process(label, cmd, binary, env_extra, is_serve=False)
        arm.update(parse_single_stdout(_read_log(stdout_log_path(arm))))
        return arm

    def serve_wc_wn(
        self, *, label: str, binary: Path, model: Path, slots: int, ctx: int, kv: str,
        mode: str, env_extra: dict[str, str], wc_prompt_tokens: int = 512,
        wc_chunk: int = 256, wn_steps: int = 32,
    ) -> dict[str, Any]:
        cmd: list[str] = [
            str(binary), "--cards", CARD_INDEX, "--model", str(model), "--ctx", str(ctx),
            "--kv", kv, "--mode", mode, "--slots", str(slots), "--lookup", "0", "--serve",
        ]
        state: dict[str, Any] = {
            "ready": None, "cap": None, "wc_chunks_done": 0, "wc_ms_total": 0.0,
            "wc_prompt_tokens_per_slot": wc_prompt_tokens, "wc_chunk": wc_chunk,
            "wn_steps_done": 0, "wn_ms_total": 0.0, "wn_tokens_expected_total": slots * wn_steps,
            "wn_bad_token_count": 0,
        }

        def drive(proc: subprocess.Popen[bytes], read_line: Callable[[float | None], str | None], serve_errors: list[str]) -> None:
            assert proc.stdin is not None

            def send(line: str) -> None:
                proc.stdin.write((line + "\n").encode("utf-8"))
                proc.stdin.flush()

            def expect(prefixes: tuple[str, ...], timeout_s: float) -> str:
                deadline = time.monotonic() + timeout_s
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(f"timeout waiting for {prefixes} (last errors={serve_errors[-2:]})")
                    ln = read_line(rem)
                    if ln is None:
                        if proc.poll() is not None:
                            raise StdoutEOFError(f"process exited rc={proc.returncode} waiting for {prefixes}")
                        continue  # per-read timeout: recompute rem from the SAME absolute deadline
                    s = ln.strip()
                    # Check requested prefixes BEFORE any continue so @@READY/@@CAP matches return immediately.
                    if s.startswith(prefixes):
                        if s.startswith("@@CAP"):
                            state["cap"] = parse_cap_line(s)
                        elif s.startswith("@@READY"):
                            state["ready"] = parse_ready_line(s)
                        return s
                    if s.startswith("@@CAP"):
                        state["cap"] = parse_cap_line(s)
                        continue
                    if s.startswith("@@READY"):
                        state["ready"] = parse_ready_line(s)
                        continue
                    if s.startswith("@@ERR"):
                        serve_errors.append(s)
                        raise RuntimeError(s)
                    # Unrelated non-error line: loop re-checks the absolute deadline (never spins on EOF/exit).

            expect(("@@READY",), 420.0)
            send("R")
            expect(("@@OK",), 30.0)

            # WC prefill: `slots` independent prompts of `wc_prompt_tokens` tokens each, in <=256-row chunks.
            positions: list[int] = []
            next_toks: list[int] = []
            for slot in range(slots):
                pos = 0
                last_next = -1
                while pos < wc_prompt_tokens:
                    n = min(wc_chunk, wc_prompt_tokens - pos)
                    toks = make_prompt_tokens(n, seed=1000 * (slot + 1) + pos)
                    want = 1 if (pos + n == wc_prompt_tokens) else 0
                    send(f"WC {slot} {pos} {want} {prompt_csv(toks)}")
                    reply = expect(("@@WCOK",), 180.0)
                    m = RE_WCOK.match(reply)
                    if not m:
                        raise RuntimeError(f"bad WCOK reply: {reply!r}")
                    last_next = int(m.group(1))
                    state["wc_ms_total"] += float(m.group(2))
                    state["wc_chunks_done"] += 1
                    pos += n
                positions.append(pos)
                next_toks.append(last_next)

            # WN decode: one token per slot per step, all need=1 so every row is scored.
            for _ in range(wn_steps):
                tuples = " ".join(f"{s}:{positions[s]}:{next_toks[s]}:1" for s in range(slots))
                send(f"WN {slots} {tuples}")
                reply = expect(("@@WOK",), 120.0)
                m = RE_WOK.match(reply)
                if not m:
                    raise RuntimeError(f"bad WOK reply: {reply!r}")
                toks = [int(x) for x in m.group(1).split(",") if x != ""]
                if len(toks) < slots:
                    state["wn_bad_token_count"] += (slots - len(toks)) + 1
                elif len(toks) > slots:
                    state["wn_bad_token_count"] += (len(toks) - slots) + 1
                # Always keep next_toks length == slots so a short WOK can never cause IndexError next step.
                new_next: list[int] = []
                for i in range(slots):
                    t = toks[i] if i < len(toks) else -1
                    if t >= 0:
                        new_next.append(t)
                    else:
                        if i < len(toks):
                            state["wn_bad_token_count"] += 1
                        new_next.append(next_toks[i])
                next_toks = new_next
                positions = [p + 1 for p in positions]
                state["wn_ms_total"] += float(m.group(2))
                state["wn_steps_done"] += 1

        def apply_serve_state(arm: dict[str, Any]) -> dict[str, Any]:
            arm["serve"] = True
            ready = state["ready"] or {}
            cap = state["cap"] or {}
            wc_toks = slots * wc_prompt_tokens
            wn_toks = slots * wn_steps
            wc_ms = state["wc_ms_total"]
            wn_ms = state["wn_ms_total"]
            expected_wc_chunks = slots * max(0, (wc_prompt_tokens + wc_chunk - 1) // wc_chunk)
            wc_done = state["wc_chunks_done"]
            wn_done = state["wn_steps_done"]
            wn_bad = state["wn_bad_token_count"]
            # Partial or malformed WC/WN completion never reports throughput over the full planned token count.
            wc_complete = expected_wc_chunks > 0 and wc_done == expected_wc_chunks
            wn_complete = wn_steps > 0 and wn_done == wn_steps and wn_bad == 0
            arm.update({
                "ready_kv": ready.get("kv"), "ready_slots": ready.get("slots"), "ready_ctx": ready.get("ctx"),
                "ready_spec": ready.get("spec"), "ready_mtp": ready.get("mtp"),
                "cap_slot_chunk": cap.get("slot_chunk"), "cap_wide_mask": cap.get("wide_mask"),
                "wc_chunks_done": wc_done, "expected_wc_chunks": expected_wc_chunks, "wc_complete": wc_complete,
                "wc_ms_total": wc_ms, "wc_prompt_tokens_per_slot": wc_prompt_tokens, "wc_total_prompt_tokens": wc_toks,
                "wc_prefill_agg_tok_s": (wc_toks * 1000.0 / wc_ms) if (wc_complete and wc_ms > 0) else None,
                "wn_steps_done": wn_done, "wn_ms_total": wn_ms, "wn_complete": wn_complete,
                "wn_decode_agg_tok_s": (wn_toks * 1000.0 / wn_ms) if (wn_complete and wn_ms > 0) else None,
                "wn_decode_ms_per_step": (wn_ms / wn_done) if (wn_complete and wn_ms > 0) else None,
                "wn_bad_token_count": wn_bad,
            })
            return arm

        try:
            arm = self._exec_process(label, cmd, binary, env_extra, is_serve=True, drive=drive)
        except (GpuFaultError, CampaignAbortError):
            if self.arm_records and self.arm_records[-1].get("label") == label:
                apply_serve_state(self.arm_records[-1])
            raise
        return apply_serve_state(arm)


def _read_log(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def stdout_log_path(arm: dict[str, Any]) -> Path:
    return Path(arm["stdout_log"])



# ---------------------------------------------------------------------------
# Track orchestration (pure over injected `runner`)


class CampaignContext:
    def __init__(
        self, *, candidate_binary: Path, baseline_binary: Path, q5_model: Path, q4_model: Path,
        gsq_model: Path, drafter: Path, candidate_min_m: int | None = None, baseline_min_m: int = 5,
        wide_gen: int = 64, wide_prompt_tokens: int = 128, track2_wide_prompt_tokens: int = 64,
        wc_prompt_tokens: int = 512, wc_chunk: int = 256, wn_steps: int = 32,
        vram_delta_tol_gib: float = VRM_DELTA_DEFAULT_TOL_GIB,
        df2_gen: int = 96, df2_prompt_tokens: int = 128, df2_prompt_seed: int = 20261229,
        parity_model: Path | None = None, parity_ctx: int = 8192, parity_gen: int = 24,
        parity_prompt_tokens: int = 256, parity_long_prompt: int = 2112,
    ) -> None:
        self.candidate_binary = candidate_binary
        self.baseline_binary = baseline_binary
        self.q5_model = q5_model
        self.q4_model = q4_model
        self.gsq_model = gsq_model
        self.drafter = drafter
        self.candidate_min_m = candidate_min_m
        self.baseline_min_m = baseline_min_m
        self.wide_gen = wide_gen
        self.wide_prompt_tokens = wide_prompt_tokens
        self.track2_wide_prompt_tokens = track2_wide_prompt_tokens
        self.wc_prompt_tokens = wc_prompt_tokens
        self.wc_chunk = wc_chunk
        self.wn_steps = wn_steps
        self.vram_delta_tol_gib = vram_delta_tol_gib
        self.df2_gen = df2_gen
        self.df2_prompt_tokens = df2_prompt_tokens
        self.df2_prompt_seed = df2_prompt_seed
        self.parity_model = parity_model if parity_model is not None else q5_model
        self.parity_ctx = parity_ctx
        self.parity_gen = parity_gen
        self.parity_prompt_tokens = parity_prompt_tokens
        self.parity_long_prompt = parity_long_prompt


def _mean_vals(arm_dicts: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [float(a[key]) for a in arm_dicts if isinstance(a.get(key), (int, float))]
    return statistics.mean(vals) if len(vals) == len(arm_dicts) and arm_dicts else None


def _run_abba_wide(
    runner: ArmRunner, ctx: CampaignContext, *, prefix: str, model: Path, mode: str, kv: str,
    S: int, kv_ctx: int, gen: int, prompt_tokens: int, a_env: dict[str, str], b_env: dict[str, str],
    a_binary: Path, b_binary: Path, fp4_on: bool, require_exact_parity: bool = False,
    verify_min_m: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    arms: dict[str, dict[str, Any]] = {}
    envs = {0: a_env, 1: b_env}
    bins = {0: a_binary, 1: b_binary}
    # Muse supports_wide_batch() requires slots_ > 1; S=1 wide-bench uses slots_alloc=2 (B=1) explicitly labeled.
    slots_alloc = max(2, S) if S == 1 else S
    b_min_m = ctx.candidate_min_m if ctx.candidate_min_m is not None else 4
    a_min_m = int(a_env.get("B70_MUSE_KQ_MIN_M", str(ctx.baseline_min_m)))
    setattr(runner, "last_partial_arms", {})
    for seq_i, lbl in zip(ABBA_SEQ, ABBA_LABELS):
        arm = runner.wide_bench(
            label=f"{prefix}_{lbl}", binary=bins[seq_i], model=model, slots_alloc=slots_alloc,
            wide_b=S, ctx=kv_ctx, kv=kv, mode=mode, gen=gen, prompt_tokens=prompt_tokens,
            env_extra=envs[seq_i],
        )
        wfp_expected = None
        if "B70_MUSE_WIDE_FAST_PATHS" in a_env or "B70_MUSE_WIDE_FAST_PATHS" in b_env:
            want_s = envs[seq_i].get("B70_MUSE_WIDE_FAST_PATHS")
            wfp_expected = int(want_s) if want_s in ("0", "1") else None
        arm["ab_group"] = "A" if seq_i == 0 else "B"
        arm["abba_label"] = lbl
        errs = wide_arm_errors(
            arm, expect_b=S, slots_alloc=slots_alloc, ctx=kv_ctx,
            expect_wfp=wfp_expected, expect_fp4_fmt="f16" if fp4_on else "off",
            require_exact_parity=require_exact_parity,
            expect_min_m=((a_min_m if seq_i == 0 else b_min_m) if verify_min_m else None),
            expect_prompt_tokens=prompt_tokens, expect_gen=gen, expect_kv=kv,
        )
        arm["errors"] = errs
        arm["ok"] = not errs
        arms[lbl] = arm
        setattr(runner, "last_partial_arms", dict(arms))
    return arms, [f"{lbl}: {e}" for lbl, a in arms.items() for e in a["errors"]]


def run_track1(runner: ArmRunner, ctx: CampaignContext) -> dict[str, Any]:
    cand_min_m = ctx.candidate_min_m if ctx.candidate_min_m is not None else 4
    section: dict[str, Any] = {
        "name": "t1_cliff",
        "title": f"Track 1: UD-Q5_K_XL S=4 cliff (KQ/Q8P {ctx.baseline_min_m} vs {cand_min_m}) + DF2 candidate min_M={cand_min_m}",
        "cells": [], "df2": {}, "errors": [],
    }
    runner.current_section = section
    for S in (1, 2, 3, 4):
        a_env = t1_baseline_env(ctx.baseline_min_m)
        b_env = t1_candidate_env(ctx.candidate_min_m)
        budget_errs = context_budget_errors(8192, [(f"S{S}", ctx.wide_prompt_tokens, ctx.wide_gen)])
        cell: dict[str, Any] = {
            "S": S, "slots_alloc": max(2, S), "ctx": 8192, "kv": "f16", "mode": "balanced",
            "s1_label": ("S=1 wide-bench B=1 on slots_alloc=2 (--slots 2 --wide-bench 1; Muse wide requires slots_ > 1), "
                         "ABBA-comparable to S=2..4 wide cells") if S == 1 else f"S={S} wide-bench on slots_alloc={S}",
            "decode_abba": {}, "prefill_abba": {}, "arms": {}, "ok": False, "errors": list(budget_errs),
        }
        section["cells"].append(cell)
        try:
            arms, errs = _run_abba_wide(
                runner, ctx, prefix=f"t1_q5_s{S}", model=ctx.q5_model, mode="balanced", kv="f16",
                S=S, kv_ctx=8192, gen=ctx.wide_gen, prompt_tokens=ctx.wide_prompt_tokens,
                a_env=a_env, b_env=b_env, a_binary=ctx.baseline_binary, b_binary=ctx.candidate_binary,
                fp4_on=False, require_exact_parity=False, verify_min_m=True,
            )
        except (GpuFaultError, CampaignAbortError):
            cell["arms"] = {k: _arm_brief(v) for k, v in (getattr(runner, "last_partial_arms", None) or {}).items()}
            raise
        cell["arms"] = {k: _arm_brief(v) for k, v in arms.items()}
        sum_tps = abba_summary({k: a.get("decode_agg_tok_s") for k, a in arms.items()}, "decode_agg_tok_s")
        sum_pf = abba_summary({k: a.get("prefill_agg_tok_s") for k, a in arms.items()}, "prefill_agg_tok_s")
        vram_a = _mean_vals([arms["A0"], arms["A1"]], "vram_gib")
        vram_b = _mean_vals([arms["B0"], arms["B1"]], "vram_gib")
        all_errs = errs + budget_errs
        cell.update({
            "a_desc": f"KQ_MIN_M={ctx.baseline_min_m},Q8P_MIN_M={ctx.baseline_min_m} ({ctx.baseline_binary})",
            "b_desc": f"candidate KQ/Q8P min_M={cand_min_m} (compiled default 4 unless --candidate-min-m pinned)",
            "decode_abba": sum_tps, "prefill_abba": sum_pf, "vram_mean_a_gib": vram_a, "vram_mean_b_gib": vram_b,
            "ok": not all_errs, "errors": all_errs,
        })
        section["errors"].extend(f"S={S}: {e}" for e in all_errs)

    # Cliff ratio S=4 / S=3 for A and B mean aggregate decode tok/s (guarded against missing mean keys).
    c3 = next(c for c in section["cells"] if c["S"] == 3)
    c4 = next(c for c in section["cells"] if c["S"] == 4)

    def _safe_ratio(n: Any, d: Any) -> float | None:
        if isinstance(n, (int, float)) and isinstance(d, (int, float)) and d > 0:
            return float(n) / float(d)
        return None

    c3_ab = c3.get("decode_abba") or {}
    c4_ab = c4.get("decode_abba") or {}
    section["cliff_ratio_s4_over_s3"] = {
        "A_KQ_baseline": _safe_ratio(c4_ab.get("mean_a"), c3_ab.get("mean_a")),
        "B_candidate": _safe_ratio(c4_ab.get("mean_b"), c3_ab.get("mean_b")),
    }

    # DF2 sanity: Lossless target-only reference + DF2 Lossless/Balanced at --spec 3 and --spec 7 (M=4 verify).
    # Plain and spec=3/spec=7 share the EXACT SAME prompt seed and must emit exactly ctx.df2_gen tokens.
    perr = context_budget_errors(8192, [("df2", ctx.df2_prompt_tokens, ctx.df2_gen)])
    df2_res: dict[str, Any] = {
        "budget_errors": perr, "runs": {}, "prompt_seed": ctx.df2_prompt_seed, "expected_gen": ctx.df2_gen,
    }
    section["df2"] = df2_res
    section["errors"].extend(f"DF2: {e}" for e in perr)
    if not perr:
        ref = runner.single(
            label="t1_ll_plain_ref", binary=ctx.candidate_binary, model=ctx.q5_model,
            ctx=8192, kv="f16", mode="lossless", gen=ctx.df2_gen, prompt_tokens=ctx.df2_prompt_tokens,
            env_extra={}, draft=None, spec=None, prompt_seed=ctx.df2_prompt_seed,
        )
        ref_errs = plain_ref_errors(ref, ctx.df2_gen)
        ref["errors"] = list(ref_errs)
        ref["ok"] = not ref_errs
        ref_tokens = ref.get("tokens")
        ref_toks = ref_tokens if not ref_errs and isinstance(ref_tokens, list) else None
        df2_res["plain_lossless_ref"] = {"brief": _arm_brief(ref), "decode_tok_s": ref.get("decode_tok_s"), "errors": ref_errs, "ok": not ref_errs}
        section["errors"].extend(f"DF2 plain ref: {e}" for e in ref_errs)

        for mode, kv in (("lossless", "f16"), ("balanced", "f16")):
            for spec in (3, 7):
                arm = runner.single(
                    label=f"t1_df2_{mode}_s{spec}", binary=ctx.candidate_binary, model=ctx.q5_model,
                    ctx=8192, kv=kv, mode=mode, gen=ctx.df2_gen, prompt_tokens=ctx.df2_prompt_tokens,
                    env_extra={"B70_MUSE_KQ_MIN_M": str(cand_min_m), "B70_MUSE_Q8P_MIN_M": str(cand_min_m)} if mode == "balanced" else {},
                    draft=ctx.drafter, spec=spec, prompt_seed=ctx.df2_prompt_seed,
                )
                errs_d = df2_arm_errors(
                    arm, mode=mode, spec=spec, expected_gen=ctx.df2_gen,
                    expect_lossless_ref_tokens=ref_toks if mode == "lossless" else None,
                )
                arm["errors"] = list(errs_d)
                arm["ok"] = not errs_d
                entry = {
                    "mode": mode, "spec": spec, "kv": kv, "decode_tok_s": arm.get("decode_tok_s"),
                    "steps": arm.get("steps"), "accept_pct": arm.get("accept_pct"),
                    "prompt_seed": ctx.df2_prompt_seed, "token_count": len(arm.get("tokens") or []),
                    "token_sha256": arm.get("token_sha256"),
                    "lossless_exact_vs_plain": (arm.get("tokens") == ref_toks) if (mode == "lossless" and ref_toks is not None) else None,
                    "brief": _arm_brief(arm), "errors": errs_d, "ok": not errs_d,
                }
                df2_res["runs"][f"{mode}_spec{spec}"] = entry
                section["errors"].extend(f"DF2 {mode} spec={spec}: {e}" for e in errs_d)
    section["ok"] = not section["errors"]
    section["status"] = "PASS" if section["ok"] else "FAIL"
    return section


def run_track2(runner: ArmRunner, ctx: CampaignContext) -> dict[str, Any]:
    section: dict[str, Any] = {
        "name": "t2_gsq_wide", "title": "Track 2: GSQ-RCO-IQ3_XXS lifted slots>1 fast paths (WIDE_FAST_PATHS=0 vs 1)",
        "kv_configs": {}, "errors": [],
    }
    runner.current_section = section
    kv_cfgs = [
        ("f16_ctx8192", "f16", 8192, False, 8192),
        ("hyb_fp4_ctx16384", "q8_0", 16384, True, 16384),
    ]
    stats_env = {
        "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_M16_STATS": "1", "B70_MUSE_FP4_PF_SLAB_STATS": "1",
    }
    for cfg_name, kv, kctx, fp4_on, _ in kv_cfgs:
        kv_entry: dict[str, Any] = {"kv": kv, "ctx": kctx, "hyb_fp4": fp4_on, "slots": {}}
        section["kv_configs"][cfg_name] = kv_entry
        base_kv = fp4_kv_env(fp4_on)
        for S in (4, 8, 16):
            # 1. --wide-bench ABBA (FAST_PATHS 0 vs 1)
            a_wb_env = {**base_kv, "B70_MUSE_WIDE_FAST_PATHS": "0", "B70_WIDE_PARITY_STEPS": "0"}
            b_wb_env = {**base_kv, "B70_MUSE_WIDE_FAST_PATHS": "1", "B70_WIDE_PARITY_STEPS": "0"}
            cell: dict[str, Any] = {
                "S": S, "kv": kv, "ctx": kctx, "hyb_fp4": fp4_on,
                "wide_bench": {"decode_abba": {}, "prefill_abba": {}, "arms": {}},
                "wc_wn": {"wc_prefill_abba": {}, "wn_decode_abba": {}, "arms": {}},
                "ok": False, "errors": [],
            }
            kv_entry["slots"][str(S)] = cell
            try:
                wb_arms, wb_errs = _run_abba_wide(
                    runner, ctx, prefix=f"t2_{cfg_name}_s{S}_wb", model=ctx.gsq_model, mode="balanced",
                    kv=kv, S=S, kv_ctx=kctx, gen=ctx.wide_gen, prompt_tokens=ctx.track2_wide_prompt_tokens,
                    a_env=a_wb_env, b_env=b_wb_env, a_binary=ctx.baseline_binary, b_binary=ctx.candidate_binary,
                    fp4_on=fp4_on, require_exact_parity=False,
                )
            except (GpuFaultError, CampaignAbortError):
                cell["wide_bench"]["arms"] = {
                    k: _arm_brief(v) for k, v in (getattr(runner, "last_partial_arms", None) or {}).items()
                }
                raise
            cell["wide_bench"]["arms"] = {k: _arm_brief(v) for k, v in wb_arms.items()}

            # 2. --serve WC + WN ABBA (FAST_PATHS 0 vs 1) with dispatch stats on both.
            sv_arms: dict[str, dict[str, Any]] = {}
            sv_errs: list[str] = []
            budget_errs = context_budget_errors(
                kctx, [(f"wc_wn S{S}", ctx.wc_prompt_tokens, ctx.wn_steps + 2)]
            )
            wc_chunk = max(1, min(ctx.wc_chunk, 256))  # <=256 always fits prefill_rows() and >= IQ strip min_m=256 when 256
            expected_chunks = S * ((ctx.wc_prompt_tokens + wc_chunk - 1) // wc_chunk)
            envs = {
                0: {**base_kv, **stats_env, "B70_MUSE_WIDE_FAST_PATHS": "0"},
                1: {**base_kv, **stats_env, "B70_MUSE_WIDE_FAST_PATHS": "1"},
            }
            if not budget_errs:
                try:
                    for seq_i, lbl in zip(ABBA_SEQ, ABBA_LABELS):
                        arm = runner.serve_wc_wn(
                            label=f"t2_{cfg_name}_s{S}_wcwn_{lbl}", binary=ctx.baseline_binary if seq_i == 0 else ctx.candidate_binary,
                            model=ctx.gsq_model, slots=S, ctx=kctx, kv=kv, mode="balanced",
                            env_extra=envs[seq_i], wc_prompt_tokens=ctx.wc_prompt_tokens,
                            wc_chunk=wc_chunk, wn_steps=ctx.wn_steps,
                        )
                        errs_s = serve_wc_wn_errors(
                            arm, slots=S, expect_wfp=seq_i, fp4_on=fp4_on,
                            expected_wc_chunks=expected_chunks, expected_wn_steps=ctx.wn_steps,
                        )
                        arm["ab_group"] = "A" if seq_i == 0 else "B"
                        arm["abba_label"] = lbl
                        arm["errors"] = errs_s
                        arm["ok"] = not errs_s
                        sv_arms[lbl] = arm
                        cell["wc_wn"]["arms"][lbl] = _arm_brief(arm, serve=True)
                        sv_errs.extend(f"serve {lbl}: {e}" for e in errs_s)
                except (GpuFaultError, CampaignAbortError):
                    cell["errors"] = list(cell.get("errors") or []) + sv_errs
                    raise

            # Only complete, gate-passing wide-bench arms enter ABBA means/ratios (failed wb_arms never skew ratios).
            dec_abba = abba_summary(
                {k: (a.get("decode_agg_tok_s") if a.get("ok") else None) for k, a in wb_arms.items()},
                "decode_agg_tok_s",
            )
            pf_abba = abba_summary(
                {k: (a.get("prefill_agg_tok_s") if a.get("ok") else None) for k, a in wb_arms.items()},
                "prefill_agg_tok_s",
            )
            # Only complete, gate-passing WC/WN arms enter ABBA summaries (never partial arms).
            wc_abba = abba_summary(
                {k: (a.get("wc_prefill_agg_tok_s") if a.get("ok") else None) for k, a in sv_arms.items()},
                "wc_prefill_agg_tok_s",
            )
            wn_abba = abba_summary(
                {k: (a.get("wn_decode_agg_tok_s") if a.get("ok") else None) for k, a in sv_arms.items()},
                "wn_decode_agg_tok_s",
            )
            vram_wb_a = _mean_vals([wb_arms[k] for k in ("A0", "A1")], "vram_gib") if len(wb_arms) == 4 else None
            vram_wb_b = _mean_vals([wb_arms[k] for k in ("B0", "B1")], "vram_gib") if len(wb_arms) == 4 else None
            vram_sv_a = _mean_vals([sv_arms[k] for k in ("A0", "A1")], "vram_gib") if len(sv_arms) == 4 else None
            vram_sv_b = _mean_vals([sv_arms[k] for k in ("B0", "B1")], "vram_gib") if len(sv_arms) == 4 else None

            vram_delta_errs: list[str] = []
            for tag, va, vb in (("wide-bench", vram_wb_a, vram_wb_b), ("serve WC/WN", vram_sv_a, vram_sv_b)):
                if va is None or vb is None:
                    if tag == "wide-bench" or sv_arms:
                        vram_delta_errs.append(f"{tag}: missing VRAM means A={va} B={vb}")
                elif abs(vb - va) > ctx.vram_delta_tol_gib:
                    vram_delta_errs.append(f"{tag}: VRAM mean delta |B-A|={abs(vb - va):.3f} GiB > {ctx.vram_delta_tol_gib} GiB")

            cell_errs = list(wb_errs) + budget_errs + sv_errs + vram_delta_errs
            cell.update({
                "wide_bench": {
                    "decode_abba": dec_abba, "prefill_abba": pf_abba,
                    "vram_mean_a_gib": vram_wb_a, "vram_mean_b_gib": vram_wb_b,
                    "vram_delta_gib": (vram_wb_b - vram_wb_a) if (vram_wb_a is not None and vram_wb_b is not None) else None,
                    "arms": {k: _arm_brief(v) for k, v in wb_arms.items()},
                },
                "wc_wn": {
                    "wc_prompt_per_slot": ctx.wc_prompt_tokens, "wc_chunk": wc_chunk, "wn_steps": ctx.wn_steps,
                    "complete_abba": len(sv_arms) == 4 and all(a.get("ok") for a in sv_arms.values()),
                    "wc_prefill_abba": wc_abba, "wn_decode_abba": wn_abba,
                    "vram_mean_a_gib": vram_sv_a, "vram_mean_b_gib": vram_sv_b,
                    "vram_delta_gib": (vram_sv_b - vram_sv_a) if (vram_sv_a is not None and vram_sv_b is not None) else None,
                    "arms": {k: _arm_brief(v, serve=True) for k, v in sv_arms.items()},
                },
                "vram_errors": vram_delta_errs, "ok": not cell_errs, "errors": cell_errs,
            })
            section["errors"].extend(f"{cfg_name} S={S}: {e}" for e in cell_errs)

    section["ok"] = not section["errors"]
    section["status"] = "PASS" if section["ok"] else "FAIL"
    return section


def run_track3(runner: ArmRunner, ctx: CampaignContext) -> dict[str, Any]:
    section: dict[str, Any] = {
        "name": "t3_q4_vram", "title": "Track 3: UD-Q4_K_XL S=8,16 hyb_fp4 ctx=16384 fit within 32 GiB",
        "runs": {}, "errors": [],
    }
    runner.current_section = section
    base_env = {**fp4_kv_env(True), "B70_MUSE_WIDE_FAST_PATHS": "1", "B70_WIDE_PARITY_STEPS": "0"}
    budget_errs = context_budget_errors(16384, [("t3", ctx.track2_wide_prompt_tokens, ctx.wide_gen)])
    section["errors"].extend(budget_errs)
    for S in (8, 16):
        arm = runner.wide_bench(
            label=f"t3_q4_fp4_s{S}", binary=ctx.candidate_binary, model=ctx.q4_model,
            slots_alloc=S, wide_b=S, ctx=16384, kv="q8_0", mode="balanced",
            gen=ctx.wide_gen, prompt_tokens=ctx.track2_wide_prompt_tokens, env_extra=base_env,
        )
        errs = wide_arm_errors(
            arm, expect_b=S, slots_alloc=S, ctx=16384, expect_wfp=1, expect_fp4_fmt="f16",
            expect_prompt_tokens=ctx.track2_wide_prompt_tokens, expect_gen=ctx.wide_gen, expect_kv="q8_0",
        )
        if S == 16 and (arm.get("vram_gib") is None or not (0.0 < float(arm["vram_gib"]) < 32.0)):
            errs.append(f"S=16 VRAM {arm.get('vram_gib')!r} GiB does not fit inside 32 GiB")
        arm["errors"] = list(errs)
        arm["ok"] = not errs
        arm_brief = _arm_brief(arm)
        arm_brief["errors"] = errs
        arm_brief["within_32gib"] = (arm.get("vram_gib") is not None and 0.0 < float(arm["vram_gib"]) < 32.0)
        section["runs"][f"S{S}"] = {"S": S, "vram_gib": arm.get("vram_gib"), "decode_agg_tok_s": arm.get("decode_agg_tok_s"), "brief": arm_brief, "ok": not errs, "errors": errs}
        section["errors"].extend(f"S={S}: {e}" for e in errs)
    section["s16_within_32gib"] = bool(
        section["runs"].get("S16", {}).get("brief", {}).get("within_32gib") and section["runs"].get("S16", {}).get("ok")
    )
    section["ok"] = not section["errors"]
    section["status"] = "PASS" if section["ok"] else "FAIL"
    return section


def run_track4(runner: ArmRunner, ctx: CampaignContext) -> dict[str, Any]:
    section: dict[str, Any] = {
        "name": "t4_lossless",
        "title": "Track 4: Lossless f16 engine token-ID parity vs single-sequence greedy reference (B16_long P>=2048 exercises full 32-split = 512 total splits; B8/B15/B16 check parity only)",
        "parity_evidence_kind": "engine token-ID parity (not direct FP32 arithmetic 0-ULP proof)",
        "model": str(ctx.parity_model), "ctx": ctx.parity_ctx, "runs": {}, "errors": [],
    }
    runner.current_section = section
    common_env = {"B70_WIDE_PARITY_STEPS": str(ctx.parity_gen)}
    # Only B16_long (slots_ == 16 scratch, P >= 2048) is labeled full 32-split coverage; short arms check parity only.
    plans = [
        ("B8", 8, ctx.parity_prompt_tokens),
        ("B15", 15, ctx.parity_prompt_tokens),
        ("B16", 16, ctx.parity_prompt_tokens),
        ("B16_long", 16, ctx.parity_long_prompt),
    ]
    for tag, B, p_tokens in plans:
        is_32split_arm = tag == "B16_long" and p_tokens >= 2048
        perr = context_budget_errors(ctx.parity_ctx, [(tag, p_tokens, ctx.parity_gen)])
        if p_tokens < 8:
            perr.append(f"{tag}: prompt tokens {p_tokens} < 8 (would trigger fallback prompt)")
        if perr:
            section["errors"].extend(f"{tag}: {e}" for e in perr)
            section["runs"][tag] = {"B": B, "ok": False, "errors": perr, "full_32_splits_expected": is_32split_arm}
            continue
        arm = runner.wide_bench(
            label=f"t4_ll_{tag}", binary=ctx.candidate_binary, model=ctx.parity_model,
            slots_alloc=B, wide_b=B, ctx=ctx.parity_ctx, kv="f16", mode="lossless",
            gen=ctx.parity_gen, prompt_tokens=p_tokens, env_extra=common_env,
        )
        errs = wide_arm_errors(
            arm, expect_b=B, slots_alloc=B, ctx=ctx.parity_ctx,
            require_exact_parity=True, expect_prompt_tokens=p_tokens, expect_gen=ctx.parity_gen,
            expect_kv="f16", expect_parity_steps=ctx.parity_gen,
        )
        arm["errors"] = list(errs)
        arm["ok"] = not errs
        parity = arm.get("parity") if isinstance(arm.get("parity"), dict) else {}
        matches_s1 = bool(
            arm.get("ok") and isinstance(arm.get("parity"), dict)
            and arm.get("parity_exact_pass") and arm.get("parity_first_diff") is None
        )
        entry = {
            "B": B, "prompt_tokens": p_tokens, "gen": ctx.parity_gen,
            "parity_kind": "engine token-ID parity vs single-sequence greedy reference (not FP32 arithmetic 0-ULP proof)",
            "full_32_splits_expected": is_32split_arm,
            "split_coverage_label": "full_32_split_512_total" if is_32split_arm else "parity_only_not_32_split_labeled",
            "parity_summary_present": isinstance(arm.get("parity"), dict),
            "parity_steps": parity.get("parity_steps"), "exact_slots": parity.get("exact_slots"),
            "matched_tokens": parity.get("matched_tokens"), "total_tokens": parity.get("total_tokens"),
            "matches_s1_token_id_exact": matches_s1, "first_diff": arm.get("parity_first_diff"),
            "rc": arm.get("rc"), "vram_gib": arm.get("vram_gib"), "decode_agg_tok_s": arm.get("decode_agg_tok_s"),
            "brief": _arm_brief(arm), "errors": errs, "ok": not errs,
        }
        section["runs"][tag] = entry
        section["errors"].extend(f"{tag}: {e}" for e in errs)

    section["b8_token_id_exact_vs_s1"] = bool(section["runs"].get("B8", {}).get("matches_s1_token_id_exact"))
    section["b15_token_id_exact_vs_s1"] = bool(section["runs"].get("B15", {}).get("matches_s1_token_id_exact"))
    section["b16_token_id_exact_vs_s1"] = bool(section["runs"].get("B16", {}).get("matches_s1_token_id_exact"))
    section["b16_long_token_id_exact_vs_s1"] = bool(section["runs"].get("B16_long", {}).get("matches_s1_token_id_exact"))
    section["ok"] = not section["errors"]
    section["all_engine_token_id_parity_exact"] = bool(
        section["ok"] and section["b8_token_id_exact_vs_s1"] and section["b15_token_id_exact_vs_s1"]
        and section["b16_token_id_exact_vs_s1"] and section["b16_long_token_id_exact_vs_s1"]
    )
    section["status"] = "PASS" if section["ok"] else "FAIL"
    return section


def _arm_brief(a: dict[str, Any], serve: bool = False) -> dict[str, Any]:
    keys = [
        "label", "rc", "wall_s", "vram_gib", "journal_faults", "stderr_faults", "stdout_faults", "timed_out", "unreaped",
        "wide_fast_paths", "fp4_global_fmt", "kq_min_m", "q8p_min_m",
        "iq_strip_dispatches", "iq_m16_dispatches", "fp4_pf_slab_dispatches",
        "batch_size", "prompt_len", "decode_agg_tok_s", "ms_per_step", "parity_exact_pass", "parity_first_diff",
        "token_sha256", "decode_tok_s",
    ]
    if serve or a.get("serve"):
        keys += [
            "wc_prefill_agg_tok_s", "wc_ms_total", "wn_decode_agg_tok_s", "wn_decode_ms_per_step",
            "wc_chunks_done", "wn_steps_done", "wc_complete", "wn_complete",
        ]
    out = {k: a.get(k) for k in keys if k in a}
    out["serve"] = bool(a.get("serve", serve))
    out["errors"] = list(a.get("errors") or [])
    if a.get("ok") is not None:
        out["ok"] = bool(a["ok"])
    elif (out["errors"] or a.get("run_error")
          or (a.get("rc") is not None and a.get("rc") != 0)
          or a.get("timed_out") or a.get("unreaped") or a.get("gpu_fault_abort")
          or a.get("oom_detected") or a.get("engine_errors") or a.get("serve_errors")
          or (a.get("journal_faults") or 0) != 0
          or (a.get("stderr_faults") or 0) != 0
          or (a.get("stdout_faults") or 0) != 0):
        out["ok"] = False
    else:
        # Interim snapshot before track validation assigns arm["ok"]: never claim ok=True prematurely.
        out["ok"] = None
    if a.get("run_error"):
        out["run_error"] = str(a["run_error"])[:300]
    return out


TRACK_FUNCS = {
    "t1_cliff": run_track1,
    "t2_gsq_wide": run_track2,
    "t3_q4_vram": run_track3,
    "t4_lossless": run_track4,
}


# ---------------------------------------------------------------------------
# Receipt rendering & campaign driver


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def render_markdown(receipt: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Wave-P1A Muse Multi-Slot Live Card-0 ABBA Receipt",
        "",
        f"- Status: **{receipt['status']}** (`overall_ok={receipt['overall_ok']}`) · started `{receipt['started_utc']}` · elapsed `{receipt.get('elapsed_s')}` s",
        f"- Candidate binary: `{receipt['candidate_binary']}` · Baseline binary: `{receipt['baseline_binary']}`",
        f"- Card `{receipt['card']}` (`ZE_AFFINITY_MASK=0`, `--cards 0`), `B70_PROF={receipt['b70_prof']}` on every arm; fresh process per arm.",
        f"- **GPU faults: `TOTAL_NEW_GPU_FAULTS={receipt['TOTAL_NEW_GPU_FAULTS']}`** (`journal={receipt['journal_faults']}`, `stderr={receipt['stderr_faults']}`, `stdout={receipt.get('stdout_faults', 0)}`, `journal_checked={receipt['journal_checked']}`)",
        f"- Teardown: `unreaped_processes={receipt['unreaped_processes']}` (`unreaped_count={receipt.get('unreaped_count', 0)}`), `teardown_issues={receipt.get('teardown_issues', 0)}`",
        "",
        "## Summary",
        "",
        "| Track | Status | Key result |",
        "|---|---|---|",
    ]
    for s in receipt.get("sections", []):
        name = s["name"]
        key = ""
        if name == "t1_cliff":
            parts = []
            for c in s.get("cells", []):
                r = (c.get("decode_abba") or {}).get("ratio_b_over_a")
                parts.append(f"S{c.get('S')} {r:.3f}x" if r else f"S{c.get('S')} n/a")
            key = ", ".join(parts) + f"; cliff A/B={s.get('cliff_ratio_s4_over_s3')}"
        elif name == "t2_gsq_wide":
            parts = []
            for cname, kv in s.get("kv_configs", {}).items():
                for sk, cell in kv.get("slots", {}).items():
                    wb = (cell.get("wide_bench", {}).get("decode_abba") or {}).get("ratio_b_over_a")
                    wc = (cell.get("wc_wn", {}).get("wc_prefill_abba") or {}).get("ratio_b_over_a")
                    wn = (cell.get("wc_wn", {}).get("wn_decode_abba") or {}).get("ratio_b_over_a")
                    parts.append(
                        f"{cname} S{sk}: wb={wb:.3f}x wc={wc:.3f}x wn={wn:.3f}x"
                        if all(isinstance(x, (int, float)) for x in (wb, wc, wn))
                        else f"{cname} S{sk}: incomplete"
                    )
            key = "<br>".join(parts)
        elif name == "t3_q4_vram":
            s16 = s.get("runs", {}).get("S16", {})
            key = f"S16 VRAM={s16.get('vram_gib')} GiB (<32 GiB: {s.get('s16_within_32gib')})"
        elif name == "t4_lossless":
            key = (
                f"engine token-ID parity vs single-seq ref (not FP32 0-ULP proof): B8={s.get('b8_token_id_exact_vs_s1')}, "
                f"B15={s.get('b15_token_id_exact_vs_s1')}, B16={s.get('b16_token_id_exact_vs_s1')}, "
                f"B16_long={s.get('b16_long_token_id_exact_vs_s1')}"
            )
        lines.append(f"| `{name}` | **{s.get('status')}** | {key} |")

    # Detail tables for Track 2 WC/WN and Track 4.
    for s in receipt.get("sections", []):
        if s["name"] == "t2_gsq_wide":
            lines += ["", "## Track 2 detail (`WIDE_FAST_PATHS=0` vs `=1`)", "",
                      "| KV config | S | WB decode B/A | WC prefill A→B tok/s | WN decode A→B tok/s | Serve VRAM A→B GiB | PASS |",
                      "|---|---:|---:|---:|---:|---:|---|"]
            for cname, kv in s.get("kv_configs", {}).items():
                for sk, cell in kv.get("slots", {}).items():
                    wb_cell = cell.get("wide_bench") or {}
                    wc_wn_cell = cell.get("wc_wn") or {}
                    wc = wc_wn_cell.get("wc_prefill_abba") or {}
                    wn = wc_wn_cell.get("wn_decode_abba") or {}
                    def _fmt(v: Any) -> str:
                        return f"{v:.2f}" if isinstance(v, (int, float)) else str(v)
                    lines.append(
                        f"| `{cname}` | {sk} | {_fmt((wb_cell.get('decode_abba') or {}).get('ratio_b_over_a'))} | "
                        f"{_fmt(wc.get('mean_a'))} → {_fmt(wc.get('mean_b'))} | "
                        f"{_fmt(wn.get('mean_a'))} → {_fmt(wn.get('mean_b'))} | "
                        f"{_fmt(wc_wn_cell.get('vram_mean_a_gib'))} → {_fmt(wc_wn_cell.get('vram_mean_b_gib'))} | {cell.get('ok')} |"
                    )
        elif s["name"] == "t4_lossless":
            lines += ["", "## Track 4 Lossless engine token-ID parity detail (not direct FP32 0-ULP proof)", "",
                      "| Arm | B | Prompt tokens | Matched/Total | Token-ID exact vs S=1 | First diff | PASS |",
                      "|---|---:|---:|---:|---|---|---|"]
            for tag, r in s.get("runs", {}).items():
                lines.append(
                    f"| `{tag}` | {r.get('B')} | {r.get('prompt_tokens')} | {r.get('matched_tokens')}/{r.get('total_tokens')} | "
                    f"{r.get('matches_s1_token_id_exact')} | `{json.dumps(r.get('first_diff'))}` | {r.get('ok')} |"
                )
        errs = s.get("errors") or []
        if errs:
            lines.append(f"\nErrors in `{s['name']}` (first 20): " + "; ".join(errs[:20]))
    lines += ["", f"TOTAL_NEW_GPU_FAULTS={receipt['TOTAL_NEW_GPU_FAULTS']}", ""]
    return "\n".join(lines)


def write_receipts(out_dir: Path, receipt: dict[str, Any]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "wave_p1a_abba_receipt.json"
    md_path = out_dir / "wave_p1a_abba_receipt.md"
    tmp_j = out_dir / ".wave_p1a_abba_receipt.json.tmp"
    tmp_m = out_dir / ".wave_p1a_abba_receipt.md.tmp"
    tmp_j.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_m.write_text(render_markdown(receipt), encoding="utf-8")
    # Publish Markdown first so a Markdown write/replace failure can never leave a published JSON PASS behind.
    os.replace(tmp_m, md_path)
    os.replace(tmp_j, json_path)
    return json_path, md_path


def run_campaign(
    args: argparse.Namespace, *, runner_factory: Callable[[Path, str], ArmRunner] | None = None,
    journal_runner: Callable[..., Any] | None = None,
) -> tuple[dict[str, Any], int]:
    sections_req = parse_sections(args.sections)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"

    t_start = time.monotonic()
    receipt: dict[str, Any] = {
        "campaign": "wave-p1a-muse-abba", "status": "RUNNING", "overall_ok": False,
        "TOTAL_NEW_GPU_FAULTS": 0, "total_new_gpu_faults": 0,
        "journal_faults": 0, "stderr_faults": 0, "stdout_faults": 0, "journal_checked": False, "journal_error": None,
        "card": 0, "cards_arg": str(args.cards), "ze_affinity_mask": "0", "b70_prof": "0",
        "candidate_binary": str(args.binary), "baseline_binary": str(args.baseline_binary or args.binary),
        "models": {"q5": str(args.q5_model), "q4": str(args.q4_model), "gsq": str(args.gsq_model), "df2_drafter": str(args.drafter)},
        "sections_requested": sections_req, "sections": [], "aborted_early": None,
        "started_utc": _utc_now(), "finished_utc": None, "elapsed_s": None,
        "unreaped_processes": False, "unreaped_count": 0, "teardown_issues": 0,
        "json_path": str(out_dir / "wave_p1a_abba_receipt.json"), "md_path": str(out_dir / "wave_p1a_abba_receipt.md"),
    }

    if str(args.cards) != "0":
        raise ValueError(f"This harness is Card-0 only (got --cards {args.cards!r})")
    validate_cli_args(args)

    cursor, cur_err = journal_cursor(journal_runner)
    if cursor is None:
        receipt["journal_error"] = cur_err
        receipt["status"] = "FAIL"
        receipt["overall_ok"] = False
        receipt["finished_utc"] = _utc_now()
        receipt["elapsed_s"] = round(time.monotonic() - t_start, 3)
        write_receipts(out_dir, receipt)
        print(f"TOTAL_NEW_GPU_FAULTS={receipt['TOTAL_NEW_GPU_FAULTS']}")
        raise CampaignAbortError(f"Cannot open kernel journal cursor at campaign start (fail-closed): {cur_err}")

    receipt["campaign_journal_cursor"] = cursor
    receipt["journal_checked"] = True
    ctx = CampaignContext(
        candidate_binary=args.binary, baseline_binary=args.baseline_binary or args.binary,
        q5_model=args.q5_model, q4_model=args.q4_model, gsq_model=args.gsq_model, drafter=args.drafter,
        candidate_min_m=args.candidate_min_m, baseline_min_m=getattr(args, "baseline_min_m", 5),
        wide_gen=args.wide_gen, wide_prompt_tokens=args.wide_prompt_tokens,
        track2_wide_prompt_tokens=args.track2_wide_prompt_tokens, wc_prompt_tokens=args.wc_prompt_tokens,
        wc_chunk=args.wc_chunk, wn_steps=args.wn_steps, vram_delta_tol_gib=args.vram_delta_tol_gib,
        df2_gen=args.df2_gen, parity_gen=args.parity_gen, parity_long_prompt=args.parity_long_prompt,
    )
    runner = (runner_factory or (lambda ld, cur: ArmRunner(log_dir=ld, campaign_cursor=cur, timeout_s=args.timeout_s)))(log_dir, cursor)

    def _after_arm_recorded(_arm: dict[str, Any]) -> None:
        # Persist an atomic receipt after EVERY arm (including in-progress section + arm summaries so far).
        jn = max(int(receipt.get("journal_faults", 0) or 0), int(getattr(runner, "journal_faults_total", 0) or 0))
        sn = int(getattr(runner, "stderr_faults_total", 0) or 0)
        on = int(getattr(runner, "stdout_faults_total", 0) or 0)
        receipt["journal_faults"] = jn
        receipt["stderr_faults"] = sn
        receipt["stdout_faults"] = on
        tot = jn + sn + on
        receipt["total_new_gpu_faults"] = tot
        receipt["TOTAL_NEW_GPU_FAULTS"] = tot
        if getattr(runner, "journal_read_failed", False):
            receipt["journal_checked"] = False
        unreaped_n = int(getattr(runner, "unreaped_count", 0) or 0)
        receipt["unreaped_count"] = max(int(receipt.get("unreaped_count", 0) or 0), unreaped_n)
        receipt["teardown_issues"] = max(int(receipt.get("teardown_issues", 0) or 0), int(getattr(runner, "teardown_issues", 0) or 0))
        receipt["unreaped_processes"] = bool(receipt.get("unreaped_processes")) or unreaped_n > 0
        snap = dict(receipt)
        secs = list(receipt["sections"])
        cur_sec = getattr(runner, "current_section", None)
        if isinstance(cur_sec, dict) and cur_sec.get("name"):
            sec_snap = dict(cur_sec)
            sec_snap.setdefault("status", "RUNNING")
            recs = getattr(runner, "arm_records", None) or []
            if recs:
                sec_snap["completed_arm_summaries"] = [_arm_brief(a, serve=bool(a.get("serve"))) for a in recs]
            names = [s.get("name") for s in secs]
            if cur_sec["name"] in names:
                secs[names.index(cur_sec["name"])] = sec_snap
            else:
                secs.append(sec_snap)
        snap["sections"] = secs
        write_receipts(out_dir, snap)

    setattr(runner, "on_arm_recorded", _after_arm_recorded)
    aborted: str | None = None
    try:
        for name in sections_req:
            setattr(runner, "current_section", None)
            setattr(runner, "last_partial_arms", {})
            try:
                sec = TRACK_FUNCS[name](runner, ctx)
            except (GpuFaultError, CampaignAbortError) as exc:
                aborted = f"{type(exc).__name__}: {exc}"
                partial = getattr(runner, "current_section", None)
                if not isinstance(partial, dict):
                    partial = {"name": name, "title": name, "errors": []}
                partial["name"] = name
                partial["status"] = "ABORT"
                partial["ok"] = False
                partial["errors"] = list(partial.get("errors") or []) + [aborted]
                recs = getattr(runner, "arm_records", None)
                if recs:
                    partial["completed_arm_summaries"] = [
                        _arm_brief(a, serve=bool(a.get("serve"))) for a in recs
                    ]
                receipt["sections"].append(partial)
                receipt["aborted_early"] = aborted
                _update_fault_totals(receipt, cursor, journal_runner, runner)
                write_receipts(out_dir, receipt)
                break
            receipt["sections"].append(sec)
            _update_fault_totals(receipt, cursor, journal_runner, runner)
            write_receipts(out_dir, receipt)
            print(f"[{sec['status']}] {name} ({time.monotonic() - t_start:.1f}s elapsed)", flush=True)
            abort_reason = _section_abort_reason(sec, receipt)
            if abort_reason:
                aborted = abort_reason
                receipt["aborted_early"] = aborted
                write_receipts(out_dir, receipt)
                break
    except Exception as exc:  # noqa: BLE001 - unexpected errors still produce a receipt and non-zero exit
        aborted = f"{type(exc).__name__}: {exc}"
        receipt["aborted_early"] = aborted
    finally:
        setattr(runner, "on_arm_recorded", None)

    if aborted and not receipt["aborted_early"]:
        receipt["aborted_early"] = aborted
    _update_fault_totals(receipt, cursor, journal_runner, runner)
    rw_errs = list(getattr(runner, "receipt_write_errors", None) or [])
    if rw_errs:
        receipt["receipt_write_errors"] = rw_errs
    receipt["finished_utc"] = _utc_now()
    receipt["elapsed_s"] = round(time.monotonic() - t_start, 3)
    receipt["overall_ok"] = compute_overall_ok(
        receipt["sections"], total_new_gpu_faults=receipt["TOTAL_NEW_GPU_FAULTS"],
        journal_checked=receipt["journal_checked"], unreaped_processes=receipt["unreaped_processes"],
    ) and not receipt["aborted_early"] and not rw_errs and len(receipt["sections"]) == len(sections_req)
    receipt["status"] = "PASS" if receipt["overall_ok"] else "FAIL"
    try:
        jp, mp = write_receipts(out_dir, receipt)
    except OSError as exc:
        rw_errs.append(f"final receipt write failed: {type(exc).__name__}: {exc}")
        receipt["receipt_write_errors"] = rw_errs
        receipt["overall_ok"] = False
        receipt["status"] = "FAIL"
        jp, mp = out_dir / "wave_p1a_abba_receipt.json", out_dir / "wave_p1a_abba_receipt.md"
        print(f"RECEIPT WRITE ERROR: {exc}", file=sys.stderr)
    print(f"TOTAL_NEW_GPU_FAULTS={receipt['TOTAL_NEW_GPU_FAULTS']} (journal={receipt['journal_faults']}, "
          f"stderr={receipt['stderr_faults']}, stdout={receipt['stdout_faults']})")
    print(f"JSON receipt: {jp}")
    print(f"MD receipt:   {mp}")
    print(f"OVERALL: {receipt['status']} overall_ok={receipt['overall_ok']}")
    return receipt, exit_code_for(receipt)


def _section_abort_reason(sec: dict[str, Any], receipt: dict[str, Any]) -> str | None:
    """Post-section fail-closed check: journal failure, new faults, timeouts, or unreaped processes stop new launches."""
    if receipt.get("journal_checked") is not True:
        return f"Journal tracking failed or unavailable after {sec.get('name')} (journal_checked=False)"
    if int(receipt.get("TOTAL_NEW_GPU_FAULTS") or 0) != 0:
        return f"GPU faults detected after {sec.get('name')} (TOTAL_NEW_GPU_FAULTS={receipt.get('TOTAL_NEW_GPU_FAULTS')})"
    if receipt.get("unreaped_processes"):
        return f"Unreaped process detected after {sec.get('name')}"

    def _fatal_flags(obj: Any) -> bool:
        if isinstance(obj, dict):
            if obj.get("timed_out") is True or obj.get("gpu_fault_abort") is True or obj.get("unreaped") is True:
                return True
            return any(_fatal_flags(v) for v in obj.values())
        if isinstance(obj, list):
            return any(_fatal_flags(v) for v in obj)
        return False

    if _fatal_flags(sec.get("cells", [])) or _fatal_flags(sec.get("runs", {})) or _fatal_flags(sec.get("kv_configs", {})):
        return f"Timeout, fault-abort, or unreaped arm recorded in section {sec.get('name')}"
    return None


def _update_fault_totals(
    receipt: dict[str, Any], cursor: str | None,
    journal_runner: Callable[..., Any] | None, runner: Any,
) -> None:
    # stderr_faults_total is accumulated once per executed process inside the runner (never double-counted).
    stderr_sum = int(getattr(runner, "stderr_faults_total", 0))
    stdout_sum = int(getattr(runner, "stdout_faults_total", 0))
    prev_j = int(receipt.get("journal_faults", 0) or 0)
    journal_ok = True
    if hasattr(runner, "poll_journal_window"):
        try:
            runner.poll_journal_window("campaign-fault-totals")
        except Exception as exc:  # noqa: BLE001
            journal_ok = False
            receipt["journal_error"] = f"{type(exc).__name__}: {exc}"
        journal_n = max(prev_j, int(getattr(runner, "journal_faults_total", 0)))
        if getattr(runner, "journal_read_failed", False):
            journal_ok = False
    else:
        try:
            if not cursor:
                raise RuntimeError("journal cursor is None")
            jn, _ = journal_faults_since(cursor, journal_runner)
            journal_n = max(prev_j, jn)
        except Exception as exc:  # noqa: BLE001
            journal_ok = False
            journal_n = prev_j  # never reset journal_faults to 0 on a failed journal read
            receipt["journal_error"] = f"{type(exc).__name__}: {exc}"

    receipt["journal_faults"] = journal_n
    receipt["stderr_faults"] = stderr_sum
    receipt["stdout_faults"] = stdout_sum
    receipt["total_new_gpu_faults"] = journal_n + stderr_sum + stdout_sum
    receipt["TOTAL_NEW_GPU_FAULTS"] = journal_n + stderr_sum + stdout_sum
    # Sticky: an earlier journal_checked=False or journal_error is never overwritten by True.
    receipt["journal_checked"] = bool(receipt.get("journal_checked")) and journal_ok and not receipt.get("journal_error")
    unreaped_n = int(getattr(runner, "unreaped_count", 0))
    receipt["unreaped_count"] = max(int(receipt.get("unreaped_count", 0) or 0), unreaped_n)
    receipt["teardown_issues"] = max(int(receipt.get("teardown_issues", 0) or 0), int(getattr(runner, "teardown_issues", 0)))
    receipt["unreaped_processes"] = bool(receipt.get("unreaped_processes")) or unreaped_n > 0


# ---------------------------------------------------------------------------
# CLI & CPU-only self-test


def validate_cli_args(args: argparse.Namespace) -> None:
    """Fail closed on parameter combinations that invalidate ABBA / parity / drafting evidence."""
    parity_long_prompt = int(getattr(args, "parity_long_prompt", 2112))
    if parity_long_prompt < 2048:
        raise ValueError(f"--parity-long-prompt must be >= 2048 for 32-split coverage (got {parity_long_prompt})")
    wide_prompt = int(getattr(args, "wide_prompt_tokens", 128))
    if wide_prompt < 8:
        raise ValueError(f"--wide-prompt/--wide-prompt-tokens must be >= 8 (got {wide_prompt})")
    df2_gen = int(getattr(args, "df2_gen", 96))
    if df2_gen < 8:
        raise ValueError(f"--df2-gen must be >= 8 (got {df2_gen})")
    baseline_min_m = int(getattr(args, "baseline_min_m", 5))
    cand_min_m = getattr(args, "candidate_min_m", None)
    eff_cand_min_m = int(cand_min_m) if cand_min_m is not None else 4
    if eff_cand_min_m == baseline_min_m:
        raise ValueError(
            f"--candidate-min-m ({eff_cand_min_m}) must differ from baseline min_M ({baseline_min_m}); identical A/B min_M is not an A/B test"
        )


class _HarnessArgumentParser(argparse.ArgumentParser):
    def parse_args(self, args: Sequence[str] | None = None, namespace: argparse.Namespace | None = None) -> argparse.Namespace:
        ns = super().parse_args(args, namespace)
        validate_cli_args(ns)
        return ns


def build_arg_parser() -> argparse.ArgumentParser:
    ap = _HarnessArgumentParser(description="Wave-P1A Muse live Card-0 ABBA harness (or --self-test for CPU-only tests)")
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY, help="Candidate b70_engine binary")
    ap.add_argument("--baseline-binary", type=Path, default=None,
                    help="Baseline binary for A arms (default: same as --binary with A rollback env)")
    ap.add_argument("--q5-model", type=Path, default=DEFAULT_Q5_MODEL)
    ap.add_argument("--q4-model", type=Path, default=DEFAULT_Q4_MODEL)
    ap.add_argument("--gsq-model", type=Path, default=DEFAULT_GSQ_MODEL)
    ap.add_argument("--drafter", type=Path, default=DEFAULT_DF2_DRAFTER, help="DFlash-2 draft GGUF")
    ap.add_argument("--cards", default="0", help="Must be '0' (Card-0 only)")
    ap.add_argument("--sections", default="all", help="Comma list: t1_cliff,t2_gsq_wide,t3_q4_vram,t4_lossless (or all)")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/muse_p1a_abba"), help="Directory for JSON/MD receipts and logs")
    ap.add_argument("--timeout-s", type=float, default=900.0, help="Per-arm wall timeout in seconds (default 900)")
    ap.add_argument("--candidate-min-m", type=int, default=None,
                    help="Optional pin of KQ/Q8P MIN_M on Track 1 candidate arm (default: leave candidate compiled default 4; must differ from baseline min_M)")
    ap.add_argument("--baseline-min-m", type=int, default=5,
                    help="Track 1 rollback baseline KQ/Q8P MIN_M (default 5; must differ from --candidate-min-m)")
    ap.add_argument("--wide-gen", type=int, default=64, help="Decode tokens for --wide-bench arms")
    ap.add_argument("--wide-prompt-tokens", "--wide-prompt", dest="wide_prompt_tokens", type=int, default=128,
                    help="Prompt tokens per slot for Track 1 --wide-bench (must be >= 8)")
    ap.add_argument("--track2-wide-prompt-tokens", type=int, default=64, help="Prompt tokens per slot for Track 2 --wide-bench")
    ap.add_argument("--wc-prompt-tokens", type=int, default=512, help="WC prefill tokens per slot (default 512)")
    ap.add_argument("--wc-chunk", type=int, default=256, help="Max rows per WC chunk (default 256)")
    ap.add_argument("--wn-steps", type=int, default=32, help="WN decode steps per serve WC/WN arm (default 32)")
    ap.add_argument("--vram-delta-tol-gib", type=float, default=VRM_DELTA_DEFAULT_TOL_GIB,
                    help="Max allowed |mean VRAM delta| GiB between FAST_PATHS=0 and =1 in Track 2")
    ap.add_argument("--df2-gen", type=int, default=96, help="Decode token limit for DF2 sanity runs (must be >= 8)")
    ap.add_argument("--parity-gen", type=int, default=24, help="Decode + parity steps for Track 4 Lossless arms")
    ap.add_argument("--parity-long-prompt", type=int, default=2112,
                    help="Long prompt for B=16 Lossless engine token-ID parity arm (rows exceed 2048 keys, full 32 splits)")
    ap.add_argument("--self-test", action="store_true", help="Run pure CPU self-tests and exit (no GPU/journal/model access)")
    return ap


def _run_self_test() -> int:
    checks = 0
    fails: list[str] = []

    def ck(cond: bool, msg: str = "") -> None:
        nonlocal checks
        checks += 1
        if not cond:
            fails.append(msg or f"check #{checks} failed")

    # 1. Sections & prompt & budget & env hygiene
    ck(parse_sections("all") == list(ALL_TRACKS), "parse_sections(all)")
    ck(parse_sections("track2, t4,t1") == ["t2_gsq_wide", "t4_lossless", "t1_cliff"], "aliases & order")
    for bad in ("", "nope", "t1,bogus"):
        try:
            parse_sections(bad)
            ck(False, f"expected ValueError for sections {bad!r}")
        except ValueError:
            ck(True)

    t_a = make_prompt_tokens(64, seed=5)
    t_b = make_prompt_tokens(64, seed=5)
    ck(t_a == t_b and len(t_a) == 64 and all(1000 <= x < 60000 for x in t_a), "prompt determinism/range")
    ck(make_prompt_tokens(0) == [], "zero prompt")
    ck(prompt_csv([1, 2, 3]) == "1,2,3", "csv basic")
    try:
        prompt_csv([1234567890] * 20000)
        ck(False, "oversize CSV must raise")
    except ValueError:
        ck(True, "oversize CSV raises")

    ck(context_budget_errors(8192, [("ok", 128, 64)]) == [], "budget ok")
    ck(bool(context_budget_errors(8192, [("over", 8190, 10)])), "budget over ctx")
    ck(bool(context_budget_errors(8192, [("edge", 8191, 1)])), "p+g==ctx leaves last position at boundary (disallowed)")
    ck(bool(context_budget_errors(8192, [("zero", 0, 1)])), "budget p=0")

    base_env = {"LD_LIBRARY_PATH": "/custom/lib", "B70_PROF": "1", "B70_MUSE_WIDE_FAST_PATHS": "0",
                "B70_MUSE_KQ_MIN_M": "99", "B70_WIDE_PARITY_STEPS": "7"}
    saved_env = os.environ.copy()
    try:
        os.environ.update(base_env)
        e = make_env({"B70_PROF": "1", "B70_MUSE_GLOBAL_KV_FP4": "1"})
        ck(e["B70_PROF"] == "0", "B70_PROF forced 0")
        ck("B70_MUSE_WIDE_FAST_PATHS" not in e, "stale WFP stripped")
        ck("B70_MUSE_KQ_MIN_M" not in e, "stale KQ_MIN_M stripped")
        ck(e["B70_MUSE_GLOBAL_KV_FP4"] == "1", "FP4 override applied")
        ck(e["ZE_AFFINITY_MASK"] == "0" and e["LD_LIBRARY_PATH"] == "/custom/lib", "card0 mask & LD path")
    finally:
        os.environ.clear()
        os.environ.update(saved_env)

    ck(t1_baseline_env()["B70_MUSE_KQ_MIN_M"] == "5" and t1_baseline_env()["B70_MUSE_Q8P_MIN_M"] == "5", "t1 rollback env 5,5")
    ck("B70_MUSE_KQ_MIN_M" not in t1_candidate_env(), "t1 candidate default leaves KQ unset")
    ck(t1_candidate_env(4)["B70_MUSE_KQ_MIN_M"] == "4", "t1 candidate pin 4")
    ck(fp4_kv_env(True)["B70_MUSE_GLOBAL_KV_FP4"] == "1" and fp4_kv_env(True)["B70_MUSE_GLOBAL_KV_FP4_FMT"] == "f16", "fp4 env")
    ck(fp4_kv_env(False)["B70_MUSE_GLOBAL_KV_FP4"] == "0", "non-fp4 env pins 0")

    # 2. Parsers on realistic C output
    wide_exact_txt = (
        "WIDE_PREFILL B=15 P=256 (3840 tok) in 120.50 ms (31867.2 agg tok/s)\n"
        "WIDE_DECODE  B=15 gen=24 (360 tok) in 600.00 ms | 600.00 agg tok/s | 40.00 tok/s/slot | 25.00 ms/step [kv=f16, tp=1, slots=15, ctx=8192, mtp=0]\n"
        "WIDE_PARITY  slots=0..14 steps=24/24 | tokens=375/375 (100.00%) | exact_slots=15/15 [EXACT PASS]\n"
        "SLOT0_TOKENS 10,20,30\n"
    )
    pw = parse_wide_stdout(wide_exact_txt)
    ck(pw["batch_size"] == 15 and pw["prompt_len"] == 256 and pw["decode_agg_tok_s"] == 600.0, "wide parse basic")
    ck(pw["parity_exact_pass"] is True and pw["parity_first_diff"] is None and pw["decode_slots"] == 15, "wide parity exact")
    ck(pw["slot0_tokens"] == [10, 20, 30], "slot0 tokens")

    wide_diff_txt = (
        "WIDE_PREFILL B=16 P=2112 (33792 tok) in 900.00 ms (37546.7 agg tok/s)\n"
        "WIDE_DECODE  B=16 gen=24 (384 tok) in 640.00 ms | 600.00 agg tok/s | 37.50 tok/s/slot | 26.00 ms/step [kv=f16, tp=1, slots=16, ctx=8192, mtp=0]\n"
        "WIDE_PARITY  slots=0..15 steps=24/24 | tokens=399/400 (99.75%) | exact_slots=15/16 [DIFF]\n"
        "WIDE_PARITY_FIRST_DIFF slot=3 step=7 wide=101 ref=202\n"
    )
    pd = parse_wide_stdout(wide_diff_txt)
    ck(pd["batch_size"] == 16 and pd["parity_exact_pass"] is False, "wide diff parity flag")
    ck(pd["parity"]["status"] == "DIFF" and pd["parity"]["exact_slots"] == 15, "DIFF line not skipped or misparsed")
    ck(pd["parity_first_diff"] == {"slot": 3, "step": 7, "wide": 101, "ref": 202}, "first diff parsed, not swallowed by WIDE_PARITY")

    single_ll = (
        "PREFILL 128 tok in 50.00 ms (2560.0 tok/s)\n"
        "DECODE  96 tok in 2000.00 ms (47.50 tok/s) [kv=f16, tp=1, slots=1, mtp=0, mode=lossless]\n"
        "TOKENS 11,12,13\n"
    )
    ps = parse_single_stdout(single_ll)
    ck(ps["decode_tok_s"] == 47.5 and ps["decode_mode"] == "lossless" and ps["tokens"] == [11, 12, 13], "single lossless parse")
    single_df2 = (
        "PREFILL 128 tok in 50.00 ms (2560.0 tok/s)\n"
        "DECODE  3 tok in 30.00 ms (95.00 tok/s) [kv=f16, tp=1, slots=1, dflash2=3, steps=2, tok/step=2.40, accept=60/120 (50.0%), mode=lossless]\n"
        "TOKENS 11,12,13\n"
    )
    psd = parse_single_stdout(single_df2)
    ck(psd["decode_mtp"] == 3 and psd["dflash2_spec"] == 3 and psd["steps"] == 2 and psd["accept_num"] == 60 and psd["accept_pct"] == 50.0, "DF2 bracket parse + dflash2 marker")
    mtp_only_df2 = parse_single_stdout(
        "DECODE  3 tok in 30.00 ms (95.00 tok/s) [kv=f16, tp=1, slots=1, mtp=3, steps=2, tok/step=1.5, mode=lossless]\nTOKENS 11,12,13\n"
    )
    ck(mtp_only_df2["decode_mtp"] == 3 and mtp_only_df2["dflash2_spec"] is None, "mtp=3 does not masquerade as dflash2 marker")
    ck(psd["token_sha256"] == token_sha256([11, 12, 13]) != token_sha256([11, 12, 99]), "token SHA helper")

    stderr_s = (
        "[Muse] slots: 16 of 8192 tokens, K/V 2.50 GiB. Greedy only; host prefix cache and prompt lookup are off; wide_fast_paths=1\n"
        "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, active=1, min_m=256)\n"
        "[b70_engine] Loaded model (arch=muse-glimmer, L=52, E=0, FF=1, H=32/2, HD=128, V=202048) on card(s) 0 (TP=1) | ctx=16384 slots=16 kv=q8_0 mode=balanced | VRAM=24.50 GiB | 12.34s\n"
        "[Muse] fp4_global_fmt=f16\n"
        "[Muse] KQ XMX tiles: 120 (Q5_K=80 Q6_K=40), int8 min_M=4, fuse_gu_down=1 p32_all=0 m32_split=0 (int8 only; lossless exact)\n"
        "[Muse] Q8_0_P XMX: 40 matrices (skipping token_embd), int8 min_M=5, prefill_512=1 (lossless 256)\n"
        "[Muse] iq_strip_stats: dispatches=100\n"
        "[Muse] iq_m16_stats: dispatches=20\n"
        "[Muse] fp4_pf_slab_stats: dispatches=5\n"
        "[Muse] iq_strip_stats: dispatches=30\n"
        "[Muse] iq_m16_stats: dispatches=4\n"
        "[Muse] fp4_pf_slab_stats: dispatches=0\n"
    )
    meta = parse_stderr_meta(stderr_s)
    ck(meta["vram_gib"] == 24.5 and meta["wide_fast_paths"] == 1 and meta["fp4_global_fmt"] == "f16", "stderr vram/banners")
    ck(meta["iq_strip_dispatches"] == 130 and meta["iq_m16_dispatches"] == 24 and meta["fp4_pf_slab_dispatches"] == 5, "stats summed across reports incl 0")
    ck(meta["loaded_kv"] == "q8_0" and meta["loaded_slots"] == 16 and meta["oom_detected"] is False, "loaded fields")
    oom_meta = parse_stderr_meta("ERROR: out of memory while allocating K/V\n")
    ck(oom_meta["oom_detected"] is True, "OOM detection")
    fault_meta = parse_stderr_meta("normal line\nGuC engine reset due to Fault response\n")
    ck(fault_meta["stderr_faults"] == 1, "stderr fault count")
    ck(meta["kq_min_m"] == 4 and meta["q8p_min_m"] == 5, "min_M parsed from KQ and Q8_0_P int8 banners")
    empty_stats = parse_stderr_meta("[b70_engine] normal line\n")
    ck(empty_stats["iq_strip_dispatches"] is None and empty_stats["iq_m16_dispatches"] is None
       and empty_stats["fp4_pf_slab_dispatches"] is None and empty_stats["kq_min_m"] is None
       and empty_stats["q8p_min_m"] is None, "missing stats/min_M lines parse as None, never default 0")
    zero_stats = parse_stderr_meta(
        "[Muse] iq_strip_stats: dispatches=0\n[Muse] iq_m16_stats: dispatches=0\n[Muse] fp4_pf_slab_stats: dispatches=0\n"
        "[Muse] KQ XMX tiles: 10, int8 off, fuse_gu_down=0 p32_all=0 m32_split=0\n"
    )
    ck(zero_stats["iq_strip_dispatches"] == 0 and zero_stats["iq_m16_dispatches"] == 0
       and zero_stats["fp4_pf_slab_dispatches"] == 0 and zero_stats["kq_min_m"] is None,
       "explicit dispatches=0 preserved as int 0; int8 off min_M is None")

    # Ready / CAP line parsers
    r_info = parse_ready_line("@@READY arch=muse-glimmer ctx=8192 kv=f16 vocab=202048 eos=200001 tp=1 slots=8 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0")
    c_info = parse_cap_line("@@CAP g2=1 sampling=0 host_cache=0 vision=0 wide_mask=1 slot_chunk=1 wide_cache=0")
    ck(r_info["slots"] == 8 and r_info["kv"] == "f16" and r_info["spec"] == "none", "ready parse")
    ck(c_info["wide_mask"] == 1 and c_info["slot_chunk"] == 1, "cap parse")

    # 3. ABBA math
    ab = abba_summary({"A0": 100.0, "B0": 110.0, "B1": 120.0, "A1": 102.0}, "tps")
    ck(abs(ab["mean_a"] - 101.0) < 1e-9 and abs(ab["mean_b"] - 115.0) < 1e-9, "abba means")
    ck(abs(ab["ratio_b_over_a"] - 115.0 / 101.0) < 1e-9, "abba ratio")
    ck(abs(ab["min_b_over_max_a"] - 110.0 / 102.0) < 1e-9, "abba min_b/max_a")
    ab_zero = abba_summary({"A0": 0.0, "B0": 1.0, "B1": 1.0, "A1": 1.0}, "tps")
    ck("ratio_b_over_a" not in ab_zero or ab_zero.get("ratio_b_over_a") is None, "abba zero A handled")
    ab_missing = abba_summary({"A0": None, "B0": 1.0, "B1": 1.0, "A1": 1.0}, "tps")
    ck(ab_missing.get("mean_b") is None, "abba missing arm not averaged silently")

    # 4. Bounded reaping with fake procs & fake clock (verifies Q -> SIGTERM -> SIGKILL and no group-SIGTERM)
    class FakeClock:
        def __init__(self) -> None:
            self.t = 1000.0
        def __call__(self) -> float:
            return self.t
        def sleep(self, dt: float) -> None:
            self.t += max(dt, 0.01)

    class FakeProc:
        def __init__(self, exit_after: list[str] | None) -> None:
            self.pid = 555001
            self.exit_after = list(exit_after) if exit_after is not None else None
            self.events: list[str] = []
            self.returncode: int | None = None
            self.kpg: list[tuple[int, int]] = []
        def poll(self) -> int | None:
            return self.returncode
        def wait(self, timeout: float | None = None) -> int:
            if self.returncode is not None:
                return self.returncode
            raise subprocess.TimeoutExpired("fake", timeout or 0.0)
        def _advance_event(self, kind: str) -> None:
            self.events.append(kind)
            if self.exit_after is not None and kind in self.exit_after:
                self.returncode = 0
        def terminate(self) -> None:
            self._advance_event("SIGTERM")
        def kill(self) -> None:
            self._advance_event("SIGKILL")

    # wait() must advance clock on fake timeout to keep _wait_proc_deadline bounded
    def make_wait(p: FakeProc, clk: FakeClock) -> Callable[[float | None], int]:
        def _wait(timeout: float | None = None) -> int:
            if p.returncode is not None:
                return p.returncode
            clk.t += min(timeout or 0.1, 0.25)
            raise subprocess.TimeoutExpired("fake", timeout or 0.0)
        return _wait

    clk = FakeClock()
    p_already = FakeProc([])
    p_already.returncode = 0
    info = reap_bounded(p_already, clock=clk, sleeper=clk.sleep, killpg=lambda pid, sig: p_already.kpg.append((pid, sig)))
    ck(info["already_exited"] and not info["sigterm_sent"] and not p_already.kpg, "reap already exited no signals")

    clk = FakeClock()
    p_q = FakeProc(["Q"])
    p_q.wait = make_wait(p_q, clk)  # type: ignore[method-assign]
    info = reap_bounded(p_q, send_quit=lambda: p_q._advance_event("Q"), clock=clk, sleeper=clk.sleep,
                        killpg=lambda pid, sig: p_q.kpg.append((pid, sig)))
    ck(info["quit_sent"] and not info["sigterm_sent"] and not info["sigkill_sent"] and not p_q.kpg, "reap clean Q never SIGTERM/killpg")

    clk = FakeClock()
    p_term = FakeProc(["SIGTERM"])
    p_term.wait = make_wait(p_term, clk)  # type: ignore[method-assign]
    info = reap_bounded(p_term, send_quit=lambda: p_term._advance_event("Q"), clock=clk, sleeper=clk.sleep,
                        killpg=lambda pid, sig: p_term.kpg.append((pid, sig)))
    ck(p_term.events == ["Q", "SIGTERM"] and not info["sigkill_sent"] and not p_term.kpg and not info["unreaped"],
       "reap SIGTERM fallback without group SIGTERM")

    clk = FakeClock()
    p_k = FakeProc(["SIGKILL"])
    p_k.wait = make_wait(p_k, clk)  # type: ignore[method-assign]
    info = reap_bounded(p_k, send_quit=lambda: p_k._advance_event("Q"), clock=clk, sleeper=clk.sleep,
                        killpg=lambda pid, sig: p_k.kpg.append((pid, sig)))
    ck(p_k.events == ["Q", "SIGTERM", "SIGKILL"] and info["sigkill_sent"] and p_k.kpg == [(p_k.pid, signal.SIGKILL)] and not info["unreaped"],
       "reap SIGKILL + group SIGKILL after SIGTERM fails")

    clk = FakeClock()
    p_stuck = FakeProc(None)
    p_stuck.wait = make_wait(p_stuck, clk)  # type: ignore[method-assign]
    t0_real = time.monotonic()
    info = reap_bounded(p_stuck, send_quit=lambda: p_stuck._advance_event("Q"), quit_grace_s=2.0, term_grace_s=2.0, kill_grace_s=2.0,
                        clock=clk, sleeper=clk.sleep, killpg=lambda pid, sig: p_stuck.kpg.append((pid, sig)))
    ck(info["unreaped"] is True and info["sigterm_sent"] and info["sigkill_sent"], "reap stuck process reported unreaped, bounded")
    ck(time.monotonic() - t0_real < 2.0 and clk.t < 1010.0, "reap bounded loop terminates in bounded fake time")

    # 5. Journal helpers with mocked runner
    def fake_jrun_ok(cmd: Sequence[str], **kw: Any) -> Any:
        class R:
            returncode = 0
            stderr = ""
            if "--show-cursor" in " ".join(cmd):
                stdout = "-- cursor: s=abc1234\n"
            else:
                stdout = "boot message\nkernel: Fault response on engine 0\nnormal line\nGPU HANG: engine reset\n"
        return R()

    cur, err = journal_cursor(fake_jrun_ok)
    ck(cur == "s=abc1234" and err is None, "journal cursor parse")
    jn, jlines = journal_faults_since(cur, fake_jrun_ok)
    ck(jn == 2 and len(jlines) == 2, "journal fault filter")

    def fake_jrun_rc(cmd: Sequence[str], **kw: Any) -> Any:
        class R:
            returncode = 1
            stdout = ""
            stderr = "permission denied"
        return R()

    cur_bad, err_bad = journal_cursor(fake_jrun_rc)
    ck(cur_bad is None and err_bad is not None, "journal cursor failure reported")
    try:
        journal_faults_since(cur_bad, fake_jrun_rc)
        ck(False, "None cursor must raise (fail closed)")
    except RuntimeError:
        ck(True, "None cursor raises")

    # 6. Pure arm verdict gates
    good_wide = {
        "rc": 0, "timed_out": False, "gpu_fault_abort": False, "journal_faults": 0, "stderr_faults": 0,
        "unreaped": False, "oom_detected": False, "vram_gib": 22.0, "engine_errors": [],
        "batch_size": 15, "decode_slots": 15, "decode_ctx": 8192, "decode_agg_tok_s": 600.0,
        "wide_fast_paths": 1, "fp4_global_fmt": "off", "kq_min_m": 5, "q8p_min_m": 5,
        "parity_exact_pass": True, "parity_first_diff": None,
        "parity": {"parity_steps": 24, "gen_steps": 24, "slots_hi": 14, "expected_slots": 15,
                   "matched_tokens": 375, "total_tokens": 375},
    }
    ck(wide_arm_errors(good_wide, expect_b=15, slots_alloc=15, ctx=8192, expect_wfp=1, expect_fp4_fmt="off", require_exact_parity=True) == [],
       "good wide exact passes")
    for mut, desc in [
        ({"vram_gib": 32.5}, "vram over 32"),
        ({"oom_detected": True}, "oom flag"),
        ({"journal_faults": 1}, "journal fault"),
        ({"stderr_faults": 1}, "stderr fault"),
        ({"timed_out": True}, "timeout"),
        ({"parity_exact_pass": False}, "non-exact parity on lossless gate"),
        ({"parity_first_diff": {"slot": 1}}, "first diff on lossless gate"),
        ({"fp4_global_fmt": "f16"}, "unexpected fp4 banner"),
        ({"wide_fast_paths": 0}, "wrong wfp banner"),
    ]:
        g2 = {**good_wide, **mut}
        ck(len(wide_arm_errors(g2, expect_b=15, slots_alloc=15, ctx=8192, expect_wfp=1, expect_fp4_fmt="off", require_exact_parity=True)) > 0, f"wide gate rejects {desc}")

    ck(bool(wide_arm_errors(good_wide, expect_b=15, slots_alloc=15, ctx=8192, expect_min_m=4)),
       "min_M=5,5 arm fails when min_M=4 expected")
    ck(wide_arm_errors(good_wide, expect_b=15, slots_alloc=15, ctx=8192, expect_min_m=5) == [], "min_M=5 expected passes on 5,5")
    ck(wide_arm_errors({**good_wide, "kq_min_m": 4, "q8p_min_m": 4}, expect_b=15, slots_alloc=15, ctx=8192, expect_min_m=4) == [],
       "min_M=4 expected passes on 4,4")
    ck(bool(wide_arm_errors({**good_wide, "kq_min_m": None, "q8p_min_m": None}, expect_b=15, slots_alloc=15, ctx=8192, expect_min_m=5)),
       "missing min_M banners fail expect_min_m gate")

    b16_par = {"slots_hi": 15, "expected_slots": 16, "parity_steps": 24, "gen_steps": 24, "matched_tokens": 400, "total_tokens": 400}
    b16_exact = {**good_wide, "batch_size": 16, "decode_slots": 16, "parity": b16_par}
    ck(wide_arm_errors(b16_exact, expect_b=16, slots_alloc=16, ctx=8192, require_exact_parity=True) == [],
       "B=16 exact WIDE_PARITY with rc=0 passes")
    b16_diff_arm = {
        **b16_exact, "rc": 1, "parity_exact_pass": False,
        "parity": {**b16_par, "matched_tokens": 399}, "parity_first_diff": {"slot": 2, "step": 4, "wide": 1, "ref": 2},
    }
    ck(bool(wide_arm_errors(b16_diff_arm, expect_b=16, slots_alloc=16, ctx=8192, require_exact_parity=True)),
       "B=16 parity diff with rc=1 rejected (all B must be exact)")
    b16_no_summary = {**b16_exact, "rc": 0, "parity": None, "parity_exact_pass": True}
    ck(any("WIDE_PARITY" in e for e in wide_arm_errors(b16_no_summary, expect_b=16, slots_alloc=16, ctx=8192, require_exact_parity=True)),
       "B=16 rc=0 without WIDE_PARITY summary rejected explicitly (not attributed to splits)")
    b16_mismatch_count = {**b16_exact, "parity": {**b16_par, "matched_tokens": 399}}
    ck(bool(wide_arm_errors(b16_mismatch_count, expect_b=16, slots_alloc=16, ctx=8192, require_exact_parity=True)),
       "WIDE_PARITY matched != total rejected")

    # Serve WC/WN dispatch gates
    base_sv = {
        "rc": 0, "timed_out": False, "gpu_fault_abort": False, "journal_faults": 0, "stderr_faults": 0,
        "unreaped": False, "oom_detected": False, "vram_gib": 14.0, "engine_errors": [], "serve_errors": [],
        "ready_slots": 8, "cap_slot_chunk": 1, "cap_wide_mask": 1,
        "wc_chunks_done": 16, "wc_prefill_agg_tok_s": 9000.0, "wn_steps_done": 32, "wn_decode_agg_tok_s": 180.0,
        "wn_bad_token_count": 0, "wide_fast_paths": 1, "fp4_global_fmt": "off",
        "iq_strip_dispatches": 80, "iq_m16_dispatches": 32, "fp4_pf_slab_dispatches": 0,
    }
    ck(serve_wc_wn_errors(base_sv, slots=8, expect_wfp=1, fp4_on=False, expected_wc_chunks=16, expected_wn_steps=32) == [],
       "good B serve passes")
    sv_a_good = {**base_sv, "wide_fast_paths": 0, "iq_strip_dispatches": 0, "iq_m16_dispatches": 0}
    ck(serve_wc_wn_errors(sv_a_good, slots=8, expect_wfp=0, fp4_on=False, expected_wc_chunks=16, expected_wn_steps=32) == [],
       "good A serve passes")
    ck(bool(serve_wc_wn_errors(sv_a_good | {"iq_strip_dispatches": 5}, slots=8, expect_wfp=0, fp4_on=False, expected_wc_chunks=16, expected_wn_steps=32)),
       "A arm with iq_strip>0 rejected")
    ck(bool(serve_wc_wn_errors(base_sv | {"iq_m16_dispatches": 0}, slots=8, expect_wfp=1, fp4_on=False, expected_wc_chunks=16, expected_wn_steps=32)),
       "B arm with iq_m16==0 rejected")
    ck(bool(serve_wc_wn_errors(base_sv | {"iq_strip_dispatches": 0}, slots=8, expect_wfp=1, fp4_on=False, expected_wc_chunks=16, expected_wn_steps=32)),
       "B arm with iq_strip==0 rejected")
    ck(bool(serve_wc_wn_errors(base_sv | {"wn_bad_token_count": 2}, slots=8, expect_wfp=1, fp4_on=False, expected_wc_chunks=16, expected_wn_steps=32)),
       "WN negative tokens rejected")
    ck(bool(serve_wc_wn_errors(base_sv | {"cap_slot_chunk": 0}, slots=8, expect_wfp=1, fp4_on=False, expected_wc_chunks=16, expected_wn_steps=32)),
       "slot_chunk=0 rejected")
    sv_a_missing_stats = {k: v for k, v in sv_a_good.items()
                          if k not in ("iq_strip_dispatches", "iq_m16_dispatches", "fp4_pf_slab_dispatches")}
    missing_errs_a = serve_wc_wn_errors(sv_a_missing_stats, slots=8, expect_wfp=0, fp4_on=False, expected_wc_chunks=16, expected_wn_steps=32)
    ck(sum("missing required statistics line" in e for e in missing_errs_a) == 3,
       "A arm missing all 3 stats lines gets 3 explicit errors (never silent 0)")
    ck(bool(serve_wc_wn_errors(base_sv | {"iq_strip_dispatches": None}, slots=8, expect_wfp=1, fp4_on=False, expected_wc_chunks=16, expected_wn_steps=32)),
       "B arm with None stats line rejected")
    sv_fp4_b_good = {**base_sv, "fp4_global_fmt": "f16", "fp4_pf_slab_dispatches": 64}
    ck(serve_wc_wn_errors(sv_fp4_b_good, slots=8, expect_wfp=1, fp4_on=True, expected_wc_chunks=16, expected_wn_steps=32) == [],
       "hyb_fp4 B arm with fp4_pf_slab > 0 passes")
    ck(bool(serve_wc_wn_errors({**sv_fp4_b_good, "fp4_pf_slab_dispatches": 0}, slots=8, expect_wfp=1, fp4_on=True, expected_wc_chunks=16, expected_wn_steps=32)),
       "hyb_fp4 B arm with fp4_pf_slab == 0 rejected")
    sv_fp4_a_good = {**sv_fp4_b_good, "wide_fast_paths": 0, "iq_strip_dispatches": 0, "iq_m16_dispatches": 0, "fp4_pf_slab_dispatches": 0}
    ck(serve_wc_wn_errors(sv_fp4_a_good, slots=8, expect_wfp=0, fp4_on=True, expected_wc_chunks=16, expected_wn_steps=32) == [],
       "hyb_fp4 A arm with fp4_pf_slab == 0 passes")
    ck(bool(serve_wc_wn_errors({**sv_fp4_a_good, "fp4_pf_slab_dispatches": 3}, slots=8, expect_wfp=0, fp4_on=True, expected_wc_chunks=16, expected_wn_steps=32)),
       "hyb_fp4 A arm with fp4_pf_slab > 0 rejected")
    ck(bool(serve_wc_wn_errors({**sv_fp4_a_good, "fp4_pf_slab_dispatches": None}, slots=8, expect_wfp=0, fp4_on=True, expected_wc_chunks=16, expected_wn_steps=32)),
       "hyb_fp4 A arm with missing fp4_pf_slab stats rejected")

    # DF2 gates: exact requested length, dflash2=<k> marker, Lossless reference required.
    df2_base = psd | {
        "rc": 0, "timed_out": False, "journal_faults": 0, "stderr_faults": 0, "vram_gib": 20.0,
        "oom_detected": False, "engine_errors": [], "tokens": [11, 12, 13], "decode_tokens_reported": 3,
        "dflash2_spec": 3, "decode_mtp": 3,
    }
    ck(df2_arm_errors(df2_base, mode="lossless", spec=3, expected_gen=3, expect_lossless_ref_tokens=[11, 12, 13]) == [],
       "good DF2 LL full length + marker passes")
    ck(bool(df2_arm_errors({**df2_base, "tokens": [11, 12], "decode_tokens_reported": 2}, mode="lossless", spec=3,
                           expected_gen=3, expect_lossless_ref_tokens=[11, 12])),
       "DF2 truncated token list rejected even when it matches a truncated ref")
    ck(bool(df2_arm_errors({**df2_base, "tokens": [11, 12], "decode_tokens_reported": 2}, mode="lossless", spec=3,
                           expected_gen=3, expect_lossless_ref_tokens=[11, 12, 13])),
       "DF2 truncated token list rejected against full ref")
    ck(bool(df2_arm_errors({**df2_base, "dflash2_spec": None, "decode_mtp": 3}, mode="lossless", spec=3, expected_gen=3,
                           expect_lossless_ref_tokens=[11, 12, 13])),
       "DF2 arm with generic mtp=3 but no dflash2 marker rejected")
    ck(bool(df2_arm_errors(mtp_only_df2 | {**df2_base, "dflash2_spec": None}, mode="lossless", spec=3, expected_gen=3,
                           expect_lossless_ref_tokens=[11, 12, 13])),
       "parsed mtp=3-only DECODE output fails DF2 marker gate")
    ck(bool(df2_arm_errors(df2_base, mode="lossless", spec=3, expected_gen=3, expect_lossless_ref_tokens=None)),
       "Lossless DF2 without valid reference tokens fails")
    ck(bool(df2_arm_errors({**df2_base, "tokens": [11, 99, 13]}, mode="lossless", spec=3,
                           expected_gen=3, expect_lossless_ref_tokens=[11, 12, 13])), "DF2 LL mismatch rejected")
    ck(df2_arm_errors({**df2_base, "decode_mode": "balanced", "tokens": [11, 12, 99]}, mode="balanced", spec=3, expected_gen=3) == [],
       "Balanced DF2 full length + dflash2 marker passes")

    # 7. End-to-end orchestration with fake ArmRunner (no GPU, no journal, no files)
    with tempfile.TemporaryDirectory(prefix="p1a_selftest_") as tmpd:
        def fake_journal_ok(cmd: Sequence[str], **kw: Any) -> Any:
            class R:
                returncode = 0
                stderr = ""
                stdout = "-- cursor: s=selftest\n" if "--show-cursor" in " ".join(cmd) else ""
            return R()

        class FakeRunner:
            def __init__(self) -> None:
                self.unreaped_count = 0
                self.teardown_issues = 0
                self.stderr_faults_total = 0
                self.stdout_faults_total = 0
                self.on_arm_recorded: Any = None
                self.current_section: dict[str, Any] | None = None
                self.last_partial_arms: dict[str, dict[str, Any]] = {}
                self.arm_records: list[dict[str, Any]] = []
                self.inject_fault_in_t2 = False
                self.t4_mode = "exact"
                self.df2_truncate_spec: int | None = None
                self.t1_bad_min_m = False
                self.partial_serve_label_substr: str | None = None
                self.abort_at_wide_label: str | None = None
                self.plain_ref_mode: str | None = None
                self.t4_param_mismatch_long = False
                self.t1_s3_no_tps = False
                self.t2_wb_fail_label: str | None = None
                self.wide_calls: list[str] = []
                self.wide_slots_alloc: list[tuple[str, int]] = []
                self.single_calls: list[dict[str, Any]] = []
                self.serve_calls: list[str] = []

            def _common(self, label: str) -> dict[str, Any]:
                sf = 1 if self.inject_fault_in_t2 and "t2_" in label else 0
                self.stderr_faults_total += sf
                a = {
                    "label": label, "rc": 0, "timed_out": False, "gpu_fault_abort": False, "unreaped": False,
                    "wall_s": 1.0, "journal_faults": 0, "stderr_faults": sf, "stdout_faults": 0, "serve": False,
                    "engine_errors": [], "serve_errors": [], "oom_detected": False, "oom_lines": [],
                    "cmd": ["fake"], "stdout_log": "/nonexistent/out.log", "stderr_log": "/nonexistent/err.log",
                }
                self.arm_records.append(a)
                return a

            def wide_bench(self, *, label: str, binary: Path, model: Path, slots_alloc: int, wide_b: int,
                           ctx: int, kv: str, mode: str, gen: int, prompt_tokens: int, env_extra: dict[str, str]) -> dict[str, Any]:
                self.wide_calls.append(label)
                self.wide_slots_alloc.append((label, slots_alloc))
                if self.abort_at_wide_label == label:
                    raise CampaignAbortError(f"simulated campaign abort at {label}")
                a = self._common(label)
                wfp = int(env_extra["B70_MUSE_WIDE_FAST_PATHS"]) if "B70_MUSE_WIDE_FAST_PATHS" in env_extra else (0 if env_extra.get("B70_MUSE_KQ_MIN_M") == "5" else 1)
                wfp_banner = int(env_extra["B70_MUSE_WIDE_FAST_PATHS"]) if "B70_MUSE_WIDE_FAST_PATHS" in env_extra else None
                fp4_fmt = "f16" if env_extra.get("B70_MUSE_GLOBAL_KV_FP4") == "1" else "off"
                tps = 500.0 + wide_b * 100.0 + (40.0 if wfp == 1 and "t2_" in label else 0.0)
                is_ll = mode == "lossless"
                psteps = gen if is_ll else 0
                emit_parity = True
                exact = True
                if is_ll and self.t4_mode == "missing_parity_b16" and label == "t4_ll_B16":
                    emit_parity = False  # rc=0 without WIDE_PARITY summary must FAIL
                elif is_ll and self.t4_mode == "diff_b16_long" and label == "t4_ll_B16_long":
                    exact = False
                lines = [
                    f"WIDE_PREFILL B={wide_b} P={prompt_tokens} ({wide_b * prompt_tokens} tok) in 50.00 ms (5000.0 agg tok/s)",
                    f"WIDE_DECODE  B={wide_b} gen={gen} ({wide_b * gen} tok) in {gen * wide_b / (tps / 1000.0):.2f} ms | {tps:.2f} agg tok/s | {tps / wide_b:.2f} tok/s/slot | 20.00 ms/step [kv={kv}, tp=1, slots={slots_alloc}, ctx={ctx}, mtp=0]",
                ]
                if is_ll and emit_parity:
                    tot = wide_b * (psteps + 1)
                    lines.append(f"WIDE_PARITY  slots=0..{wide_b - 1} steps={psteps}/{gen} | tokens={tot}/{tot} (100.00%) | exact_slots={wide_b}/{wide_b} [EXACT PASS]" if exact else
                                 f"WIDE_PARITY  slots=0..{wide_b - 1} steps={psteps}/{gen} | tokens={tot - 1}/{tot} (99.00%) | exact_slots={wide_b - 1}/{wide_b} [DIFF]")
                    if not exact:
                        lines.append("WIDE_PARITY_FIRST_DIFF slot=0 step=1 wide=10 ref=20")
                        a["rc"] = 1
                lines.append("SLOT0_TOKENS 1,2,3")
                kq_mm = int(env_extra.get("B70_MUSE_KQ_MIN_M", "4"))
                q8p_mm = int(env_extra.get("B70_MUSE_Q8P_MIN_M", "4"))
                if self.t1_bad_min_m and label.startswith("t1_q5_") and kq_mm == 5:
                    kq_mm = 4
                stderr_txt = (
                    f"[b70_engine] Loaded m (arch=muse-glimmer) on card(s) 0 (TP=1) | ctx={ctx} slots={slots_alloc} kv={kv} mode={mode} | VRAM=20.00 GiB | 5.00s\n"
                    f"[Muse] slots: {wide_b} of {ctx} tokens, K/V 0.5 GiB; wide_fast_paths={wfp_banner if wfp_banner is not None else 1}\n"
                    f"[Muse] fp4_global_fmt={fp4_fmt}\n"
                    f"[Muse] KQ XMX tiles: 120 (Q5_K=80 Q6_K=40), int8 min_M={kq_mm}, fuse_gu_down=1 p32_all=0 m32_split=0 (int8 only; lossless exact)\n"
                    f"[Muse] Q8_0_P XMX: 40 matrices (skipping token_embd), int8 min_M={q8p_mm}, prefill_512=1 (lossless 256)\n"
                )
                if self.t4_param_mismatch_long and label == "t4_ll_B16_long":
                    # Internally consistent P=10, gen=1, Q8 output — but caller requested P=2112, gen=24, F16.
                    lines = [
                        f"WIDE_PREFILL B={wide_b} P=10 ({wide_b * 10} tok) in 10.00 ms (50000.0 agg tok/s)",
                        f"WIDE_DECODE  B={wide_b} gen=1 ({wide_b} tok) in 10.00 ms | 1600.00 agg tok/s | 100.00 tok/s/slot | 10.00 ms/step [kv=q8_0, tp=1, slots={slots_alloc}, ctx={ctx}, mtp=0]",
                        f"WIDE_PARITY  slots=0..{wide_b - 1} steps=1/1 | tokens={wide_b * 2}/{wide_b * 2} (100.00%) | exact_slots={wide_b}/{wide_b} [EXACT PASS]",
                        "SLOT0_TOKENS 1",
                    ]
                a.update(parse_wide_stdout("\n".join(lines)))
                a.update(parse_stderr_meta(stderr_txt))
                a["vram_gib"] = 22.0 if kv == "f16" else 18.0
                if self.t1_s3_no_tps and label.startswith("t1_q5_s3_"):
                    a["decode_agg_tok_s"] = None
                if self.t2_wb_fail_label == label:
                    a["wide_fast_paths"] = 0 if a.get("wide_fast_paths") == 1 else 1
                if self.on_arm_recorded is not None:
                    self.on_arm_recorded(a)
                return a

            def single(self, *, label: str, binary: Path, model: Path, ctx: int, kv: str, mode: str,
                       gen: int, prompt_tokens: int, env_extra: dict[str, str],
                       draft: Path | None = None, spec: int | None = None, prompt_seed: int = 11) -> dict[str, Any]:
                self.single_calls.append({
                    "label": label, "prompt_seed": prompt_seed, "mode": mode, "env_extra": dict(env_extra),
                    "prompt_csv": prompt_csv(make_prompt_tokens(prompt_tokens, seed=prompt_seed)),
                })
                a = self._common(label)
                spec_s = f"dflash2={spec}, steps=30, tok/step=2.0, accept=30/60 (50.0%)" if spec else "mtp=0"
                dec_slots = 1
                extra_line = ""
                if draft is None and self.plain_ref_mode == "dflash2":
                    spec_s = "dflash2=7, steps=30, tok/step=2.0, accept=30/60 (50.0%)"
                elif draft is None and self.plain_ref_mode == "mtp":
                    spec_s = "mtp=5, steps=30, tok/step=2.0, accept=30/60 (50.0%)"
                elif draft is None and self.plain_ref_mode == "slots2":
                    dec_slots = 2
                elif draft is None and self.plain_ref_mode == "err":
                    extra_line = "@@ERR failed decode step\n"
                n_toks = gen - 1 if (self.df2_truncate_spec is not None and spec == self.df2_truncate_spec and mode == "lossless") else gen
                toks = [100 + i for i in range(max(0, n_toks))]
                tok_csv = ",".join(str(x) for x in toks)
                text = (
                    f"PREFILL {prompt_tokens} tok in 20.0 ms (6400.0 tok/s)\n"
                    f"DECODE  {n_toks} tok in 1000.0 ms (96.00 tok/s) [kv={kv}, tp=1, slots={dec_slots}, {spec_s}, mode={mode}]\n"
                    f"TOKENS {tok_csv}\n{extra_line}"
                )
                a.update(parse_single_stdout(text))
                a.update(parse_stderr_meta(f"[b70_engine] Loaded m (arch=muse-glimmer) on card(s) 0 | VRAM=20.50 GiB | 5.00s\n"))
                a["vram_gib"] = 20.5
                if self.on_arm_recorded is not None:
                    self.on_arm_recorded(a)
                return a

            def serve_wc_wn(self, *, label: str, binary: Path, model: Path, slots: int, ctx: int, kv: str,
                            mode: str, env_extra: dict[str, str], wc_prompt_tokens: int = 512,
                            wc_chunk: int = 256, wn_steps: int = 32) -> dict[str, Any]:
                self.serve_calls.append(label)
                a = self._common(label)
                a["serve"] = True
                wfp = int(env_extra["B70_MUSE_WIDE_FAST_PATHS"])
                fp4_on = env_extra.get("B70_MUSE_GLOBAL_KV_FP4") == "1"
                iq_strip = 40 * slots if wfp == 1 else 0
                iq_m16 = 2 * slots * wn_steps if wfp == 1 else 0
                slab = 12 * slots if (wfp == 1 and fp4_on) else 0
                wc_tps = 12000.0 if wfp == 1 else 8000.0
                wn_tps = 160.0 if wfp == 1 else 120.0
                full_chunks = slots * ((wc_prompt_tokens + wc_chunk - 1) // wc_chunk)
                is_partial = bool(self.partial_serve_label_substr and self.partial_serve_label_substr in label)
                a.update({
                    "ready_kv": kv, "ready_slots": slots, "ready_ctx": ctx, "ready_spec": "none", "ready_mtp": 0,
                    "cap_slot_chunk": 1, "cap_wide_mask": 1,
                    "wc_chunks_done": full_chunks // 2 if is_partial else full_chunks,
                    "wc_prompt_tokens_per_slot": wc_prompt_tokens, "wc_ms_total": slots * wc_prompt_tokens * 1000.0 / wc_tps,
                    "wc_prefill_agg_tok_s": 99999.0 if is_partial else wc_tps,
                    "wn_steps_done": wn_steps - 1 if is_partial else wn_steps, "wn_ms_total": slots * wn_steps * 1000.0 / wn_tps,
                    "wn_decode_agg_tok_s": 99999.0 if is_partial else wn_tps, "wn_decode_ms_per_step": 1000.0 / (wn_tps / slots),
                    "wn_bad_token_count": 0,
                    "wide_fast_paths": wfp, "fp4_global_fmt": "f16" if fp4_on else "off",
                    "iq_strip_banner_active": 1 if (wfp == 1 and not fp4_on) else 0,
                    "iq_strip_dispatches": iq_strip, "iq_m16_dispatches": iq_m16, "fp4_pf_slab_dispatches": slab,
                    "vram_gib": 14.0 if not fp4_on else 11.5,
                })
                if self.on_arm_recorded is not None:
                    self.on_arm_recorded(a)
                return a

        ns = build_arg_parser().parse_args(["--self-test", "--out-dir", f"{tmpd}/run1"])
        ck(ns.cards == "0" and ns.q5_model == DEFAULT_Q5_MODEL and ns.q4_model == DEFAULT_Q4_MODEL, "default paths 1/2")
        ck(ns.gsq_model == DEFAULT_GSQ_MODEL and ns.drafter == DEFAULT_DF2_DRAFTER, "default model paths exact")
        ck(str(ns.q5_model) == "/home/steve/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf", "Q5 path exact")
        ck(str(ns.gsq_model) == "/home/steve/.local/share/b70/models/ISTA-DASLab--Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", "GSQ path exact")
        ck(str(ns.drafter) == "/home/steve/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "DF2 path exact")

        fake_holder: list[FakeRunner] = []

        def fake_factory(ld: Path, cur: str) -> FakeRunner:
            fr = FakeRunner()
            fake_holder.append(fr)
            return fr

        rec1, rc1 = run_campaign(ns, runner_factory=fake_factory, journal_runner=fake_journal_ok)
        ck(rc1 == 0 and rec1["overall_ok"] is True and rec1["status"] == "PASS", f"fake campaign PASS rc={rc1} errs={[s.get('errors') for s in rec1['sections']]}")
        ck(rec1["TOTAL_NEW_GPU_FAULTS"] == 0 and rec1["journal_checked"] is True, "fake campaign 0 faults")
        ck([s["name"] for s in rec1["sections"]] == list(ALL_TRACKS), "all 4 tracks ran in order")
        ck(Path(rec1["json_path"]).exists() and Path(rec1["md_path"]).exists(), "receipt files written")
        loaded_j = json.loads(Path(rec1["json_path"]).read_text(encoding="utf-8"))
        ck(loaded_j["overall_ok"] is True and loaded_j["TOTAL_NEW_GPU_FAULTS"] == 0, "JSON receipt reload ok")
        md_txt = Path(rec1["md_path"]).read_text(encoding="utf-8")
        ck("TOTAL_NEW_GPU_FAULTS=0" in md_txt and "Track 2" in md_txt or "t2_gsq_wide" in md_txt, "MD receipt content")
        ck(rec1["sections"][1]["kv_configs"]["hyb_fp4_ctx16384"]["slots"]["16"]["ok"], "Track 2 hyb_fp4 S=16 cell passes")
        ck(rec1["sections"][2]["s16_within_32gib"] is True, "Track 3 S=16 within 32 GiB")
        t4_sec = rec1["sections"][3]
        ck(t4_sec["all_engine_token_id_parity_exact"] is True and t4_sec["b16_token_id_exact_vs_s1"] is True
           and t4_sec["b16_long_token_id_exact_vs_s1"] is True, "Track 4 all four B arms engine token-ID exact")
        ck("engine token-ID parity" in t4_sec["parity_evidence_kind"] and "not direct FP32" in t4_sec["parity_evidence_kind"],
           "Track 4 labeled engine token-ID parity, not FP32 0-ULP proof")
        t1_sec = rec1["sections"][0]
        ck(t1_sec["cells"][0]["S"] == 1 and t1_sec["cells"][0]["slots_alloc"] == 2 and "slots_alloc=2" in t1_sec["cells"][0]["s1_label"],
           "Track 1 S=1 clearly labeled wide B=1 on slots_alloc=2")
        df2_calls = [c for c in fake_holder[0].single_calls]
        ck(len(df2_calls) == 5 and len({c["prompt_csv"] for c in df2_calls}) == 1
           and len({c["prompt_seed"] for c in df2_calls}) == 1, "Track 1 plain + spec3 + spec7 all share identical prompt seed/CSV")
        ck(all(r["token_count"] == 96 and r["ok"] for r in t1_sec["df2"]["runs"].values()), "Track 1 DF2 runs all full 96 tokens")
        ck(t1_sec["cells"][0]["arms"]["A0"]["kq_min_m"] == 5 and t1_sec["cells"][0]["arms"]["B0"]["kq_min_m"] == 4,
           "Track 1 fake arms verified min_M=5 A vs min_M=4 B via gate")

        # Track 1 wrong effective min_M on A must FAIL the section.
        bad_mm_factory_holder: list[FakeRunner] = []
        def bad_mm_factory(ld: Path, cur: str) -> FakeRunner:
            fr = FakeRunner()
            fr.t1_bad_min_m = True
            bad_mm_factory_holder.append(fr)
            return fr
        ns_mm = build_arg_parser().parse_args(["--self-test", "--sections", "t1_cliff", "--out-dir", f"{tmpd}/run_mm"])
        rec_mm, rc_mm = run_campaign(ns_mm, runner_factory=bad_mm_factory, journal_runner=fake_journal_ok)
        ck(rc_mm == 1 and rec_mm["sections"][0]["ok"] is False
           and any("min_M" in e for e in rec_mm["sections"][0]["errors"]), "Track 1 fails when A effective min_M != 5")

        # Track 1 DF2 truncated lossless tokens (same prefix as ref) must FAIL.
        trunc_holder: list[FakeRunner] = []
        def trunc_factory(ld: Path, cur: str) -> FakeRunner:
            fr = FakeRunner()
            fr.df2_truncate_spec = 7
            trunc_holder.append(fr)
            return fr
        ns_tr = build_arg_parser().parse_args(["--self-test", "--sections", "t1_cliff", "--out-dir", f"{tmpd}/run_tr"])
        rec_tr, rc_tr = run_campaign(ns_tr, runner_factory=trunc_factory, journal_runner=fake_journal_ok)
        df2_tr = rec_tr["sections"][0]["df2"]["runs"]
        ck(rc_tr == 1 and df2_tr["lossless_spec7"]["ok"] is False and df2_tr["lossless_spec3"]["ok"] is True,
           "Track 1 DF2 spec7 truncated tokens rejected while spec3 full-length passes")

        # Track 4 direct section checks: B=16 missing summary or B16_long diff must FAIL.
        t4_ctx = CampaignContext(
            candidate_binary=ns.binary, baseline_binary=ns.binary, q5_model=ns.q5_model, q4_model=ns.q4_model,
            gsq_model=ns.gsq_model, drafter=ns.drafter,
        )
        for t4m in ("missing_parity_b16", "diff_b16_long"):
            fr4 = FakeRunner()
            fr4.t4_mode = t4m
            sec4 = run_track4(fr4, t4_ctx)
            ck(sec4["ok"] is False and sec4["status"] == "FAIL" and sec4["all_engine_token_id_parity_exact"] is False,
               f"Track 4 rejects {t4m} (never treats missing/diff parity as pass or split story)")
            bad_run_key = "B16" if t4m == "missing_parity_b16" else "B16_long"
            ck(bool(sec4["runs"][bad_run_key]["errors"]) and sec4["runs"][bad_run_key]["ok"] is False,
               f"Track 4 {bad_run_key} arm marked not ok with errors")
            ck(sec4["runs"][bad_run_key]["brief"]["ok"] is False and sec4["runs"][bad_run_key]["brief"]["errors"],
               f"Track 4 {bad_run_key} brief.ok is False and brief.errors populated (never run.ok=False brief.ok=True)")

        # Track 2 partial WC/WN arm: throughput must not enter ABBA summaries (even with a bogus high tok/s value).
        fr_part = FakeRunner()
        fr_part.partial_serve_label_substr = "t2_f16_ctx8192_s4_wcwn_A0"
        sec2_part = run_track2(fr_part, t4_ctx)
        wn_cell = sec2_part["kv_configs"]["f16_ctx8192"]["slots"]["4"]
        wc_ab = wn_cell["wc_wn"]["wc_prefill_abba"]
        wn_ab = wn_cell["wc_wn"]["wn_decode_abba"]
        ck(wn_cell["wc_wn"]["complete_abba"] is False and wc_ab.get("ratio_b_over_a") is None
           and wc_ab.get("mean_a") is None and wn_ab.get("ratio_b_over_a") is None and wn_ab.get("mean_b") is None,
           "partial WC/WN arm excluded from ABBA means/ratios")
        ck(wn_cell["wc_wn"]["arms"]["A0"]["ok"] is False and wn_cell["ok"] is False,
           "partial WC/WN arm brief has ok=False and cell fails")

        # Fault injection -> exit 1 and TOTAL_NEW_GPU_FAULTS > 0.
        def fault_factory(ld: Path, cur: str) -> FakeRunner:
            fr = FakeRunner()
            fr.inject_fault_in_t2 = True
            return fr

        ns2 = build_arg_parser().parse_args(["--self-test", "--out-dir", f"{tmpd}/run2"])
        # Journal returns 0; stderr fault injected in fake arms -> stderr_faults drives TOTAL_NEW_GPU_FAULTS > 0.
        rec2, rc2 = run_campaign(ns2, runner_factory=fault_factory, journal_runner=fake_journal_ok)
        # Note: Track 2 cells also count their arms in `cells` -> `arms` briefs; verify total counts all arm briefs once.
        ck(rc2 == 1 and rec2["overall_ok"] is False, "faulty campaign exit code 1")
        ck(rec2["TOTAL_NEW_GPU_FAULTS"] > 0, f"faulty campaign TOTAL_NEW_GPU_FAULTS>0 got {rec2['TOTAL_NEW_GPU_FAULTS']}")
        ck("TOTAL_NEW_GPU_FAULTS=0\n" not in Path(rec2["md_path"]).read_text(encoding="utf-8").split("**")[-1], "MD does not claim 0 faults")
        ck(bool(rec2["aborted_early"]) and [s["name"] for s in rec2["sections"]] == ["t1_cliff", "t2_gsq_wide"],
           "stderr GPU fault in T2 aborts remaining T3/T4 launches")
        ck(rec2["sections"][0]["ok"] is True and len(rec2["sections"][0]["cells"]) == 4,
           "completed Track 1 summaries preserved in faulty campaign receipt")

        # Mid-section abort: previously completed cells AND partial ABBA arm briefs survive in JSON/MD receipt.
        abort_holder: list[FakeRunner] = []
        def abort_factory(ld: Path, cur: str) -> FakeRunner:
            fr = FakeRunner()
            fr.abort_at_wide_label = "t1_q5_s2_B0"
            abort_holder.append(fr)
            return fr
        ns_ab = build_arg_parser().parse_args(
            ["--self-test", "--sections", "t1_cliff,t3_q4_vram", "--out-dir", f"{tmpd}/run_abort"]
        )
        rec_ab, rc_ab = run_campaign(ns_ab, runner_factory=abort_factory, journal_runner=fake_journal_ok)
        psec = rec_ab["sections"][0]
        ck(rc_ab == 1 and rec_ab["overall_ok"] is False and rec_ab["aborted_early"]
           and psec["status"] == "ABORT" and psec["ok"] is False, "mid-section CampaignAbortError marks campaign FAIL/ABORT")
        ck(len(psec["cells"]) == 2 and psec["cells"][0]["S"] == 1 and psec["cells"][0]["ok"] is True
           and set(psec["cells"][0]["arms"]) == {"A0", "B0", "B1", "A1"},
           "aborted section preserves previously completed S=1 cell summaries")
        ck("A0" in psec["cells"][1]["arms"] and "B0" not in psec["cells"][1]["arms"]
           and psec["cells"][1]["arms"]["A0"]["ok"] is True,
           "aborted ABBA preserves completed A0 arm brief and drops unrun A1")
        ck(not any(lbl.startswith("t3_") for lbl in abort_holder[0].wide_calls) and len(rec_ab["sections"]) == 1,
           "no Track 3 arms launched after Track 1 abort")
        ab_json = json.loads(Path(rec_ab["json_path"]).read_text(encoding="utf-8"))
        ck(ab_json["sections"][0]["cells"][0]["S"] == 1
           and len(ab_json["sections"][0]["cells"][0]["arms"]) == 4,
           "JSON receipt on disk retains completed arm summaries after abort")
        ck("t1_cliff" in Path(rec_ab["md_path"]).read_text(encoding="utf-8"), "MD receipt rendered cleanly for ABORT section")

        # Card != 0 refused before any runner call.
        ns_bad_card = build_arg_parser().parse_args(["--self-test", "--cards", "1", "--out-dir", f"{tmpd}/run3"])
        try:
            run_campaign(ns_bad_card, runner_factory=fake_factory, journal_runner=fake_journal_ok)
            ck(False, "non-card0 must raise ValueError")
        except ValueError:
            ck(True, "non-card0 refused")

        # Journal cursor failure at campaign start fails closed without launching arms.
        calls_before = sum(len(f.wide_calls) for f in fake_holder)
        ns_noj = build_arg_parser().parse_args(["--self-test", "--out-dir", f"{tmpd}/run4"])
        try:
            run_campaign(ns_noj, runner_factory=fake_factory, journal_runner=fake_jrun_rc)
            ck(False, "missing journal must raise CampaignAbortError")
        except CampaignAbortError:
            calls_after = sum(len(f.wide_calls) for f in fake_holder)
            ck(calls_after == calls_before, "no GPU arms launched when journal unavailable")

        # 8. Real ArmRunner over fake pipes/Popen + scripted journal (CPU only: no child exec, no GPU, no model files).
        class FakeJournal:
            def __init__(self) -> None:
                self.entries: list[str] = []
                self.seq = 0
                self.fail_reads = False
                self.after_cursors: list[str] = []
            def append(self, line: str) -> None:
                self.entries.append(line)
                self.seq += 1
            def __call__(self, cmd: Sequence[str], **kw: Any) -> Any:
                cmd_l = list(cmd)
                class R:
                    returncode = 0
                    stderr = ""
                    stdout = ""
                if not any(a.startswith("--after-cursor=") for a in cmd_l):
                    R.stdout = f"-- cursor: s={self.seq}\n"
                    return R()
                after = [a.split("=", 1)[1] for a in cmd_l if a.startswith("--after-cursor=")][0]
                self.after_cursors.append(after)
                if self.fail_reads:
                    R.returncode = 2
                    R.stderr = "simulated journal failure"
                    return R()
                idx = int(after[2:]) if after.startswith("s=") and after[2:].isdigit() else 0
                body = "\n".join(self.entries[idx:])
                R.stdout = (body + "\n" if body else "") + f"-- cursor: s={self.seq}\n"
                return R()

        class _FakeStdout:
            def __init__(self, fd: int) -> None:
                self._fd = fd
                self.closed = False
            def fileno(self) -> int:
                return self._fd
            def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    try:
                        os.close(self._fd)
                    except OSError:
                        pass

        class _FakeStdin:
            def __init__(self, owner: "FakeChild") -> None:
                self.owner = owner
                self.closed = False
            def write(self, data: bytes) -> int:
                if self.closed:
                    raise BrokenPipeError("fake stdin closed")
                self.owner._on_stdin_bytes(data)
                return len(data)
            def flush(self) -> None:
                pass
            def close(self) -> None:
                self.closed = True

        class FakeChild:
            def __init__(self, argv: Sequence[str], on_stdin: Callable[["FakeChild", str], None] | None) -> None:
                self.argv = list(argv)
                self.rfd, self.wfd = os.pipe()
                os.set_blocking(self.rfd, False)
                self.stdout = _FakeStdout(self.rfd)
                self.stdin = _FakeStdin(self)
                self.returncode: int | None = None
                self._wfd_open = True
                self.on_stdin_line = on_stdin
                self.inbox = b""
                self.stderr_stream: Any = None
                self.env: dict[str, str] = {}
            def out(self, text: str) -> None:
                if self._wfd_open:
                    os.write(self.wfd, text.encode("utf-8"))
            def err(self, text: str) -> None:
                if self.stderr_stream is not None:
                    self.stderr_stream.write(text.encode("utf-8"))
                    self.stderr_stream.flush()
            def close_wfd(self) -> None:
                if self._wfd_open:
                    self._wfd_open = False
                    os.close(self.wfd)
            def _exit(self, rc: int) -> None:
                self.returncode = rc
                self.close_wfd()
            def _on_stdin_bytes(self, data: bytes) -> None:
                self.inbox += data
                while b"\n" in self.inbox:
                    line, self.inbox = self.inbox.split(b"\n", 1)
                    if self.on_stdin_line is not None:
                        self.on_stdin_line(self, line.decode("utf-8", errors="replace").strip())
            def poll(self) -> int | None:
                return self.returncode
            def wait(self, timeout: float | None = None) -> int:
                if self.returncode is not None:
                    return self.returncode
                raise subprocess.TimeoutExpired("fake child", timeout or 0.0)
            def terminate(self) -> None:
                self._exit(0)
            def kill(self) -> None:
                self._exit(9)
            def cleanup_fds(self) -> None:
                self.close_wfd()
                self.stdout.close()

        class FakePopenFactory:
            def __init__(self, on_spawn: Callable[[FakeChild], None],
                         on_stdin: Callable[[FakeChild, str], None] | None = None) -> None:
                self.on_spawn = on_spawn
                self.on_stdin = on_stdin
                self.children: list[FakeChild] = []
            def __call__(self, argv: Sequence[str], **kw: Any) -> FakeChild:
                ch = FakeChild(argv, self.on_stdin)
                ch.stderr_stream = kw.get("stderr")
                ch.env = dict(kw.get("env") or {})
                self.children.append(ch)
                self.on_spawn(ch)
                return ch
            def cleanup(self) -> None:
                for c in self.children:
                    c.cleanup_fds()

        real_popen = subprocess.Popen
        def run_with_popen(factory: FakePopenFactory, fn: Callable[[], Any]) -> Any:
            try:
                subprocess.Popen = factory  # type: ignore[assignment]
                return fn()
            finally:
                subprocess.Popen = real_popen  # type: ignore[assignment]
                factory.cleanup()

        def make_arm_runner(tag: str, fj: FakeJournal, **kw: Any) -> ArmRunner:
            cur, cur_err = journal_cursor(fj)
            ck(cur is not None and cur_err is None, f"journal cursor init {tag}")
            return ArmRunner(log_dir=Path(tmpd) / f"arms_{tag}", campaign_cursor=cur or "s=0",
                             journal_runner=fj, **kw)

        def happy_serve_spawn(ch: FakeChild) -> None:
            ch.err(
                "[b70_engine] Loaded m (arch=muse-glimmer) on card(s) 0 (TP=1) | ctx=8192 slots=2 kv=f16 mode=balanced | VRAM=14.00 GiB | 1.00s\n"
                "[Muse] slots: 2 of 8192 tokens; wide_fast_paths=1\n[Muse] fp4_global_fmt=off\n"
            )
            ch.out(
                "@@CAP g2=1 wide_mask=1 slot_chunk=1 host_cache=0\n"
                "@@READY arch=muse-glimmer ctx=8192 kv=f16 vocab=202048 eos=200001 tp=1 slots=2 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=balanced\n"
            )
        def happy_serve_stdin(ch: FakeChild, line: str) -> None:
            if line == "R":
                ch.out("@@OK\n")
            elif line.startswith("WC "):
                ch.out("@@WCOK 1001 10.00\n")
            elif line.startswith("WN "):
                n = int(line.split()[1])
                ch.out("@@WOK " + ",".join(str(100 + i) for i in range(n)) + " 4.00\n")
            elif line == "Q":
                ch.err("[Muse] iq_strip_stats: dispatches=40\n[Muse] iq_m16_stats: dispatches=16\n[Muse] fp4_pf_slab_stats: dispatches=0\n")
                ch._exit(0)

        # (a) @@READY returns immediately (prefix checked before continue) and full WC/WN runs clean.
        fj_h = FakeJournal()
        r_h = make_arm_runner("happy", fj_h, timeout_s=30.0, fault_poll_s=0.01)
        pf_h = FakePopenFactory(happy_serve_spawn, happy_serve_stdin)
        t0_h = time.monotonic()
        sv_arm = run_with_popen(pf_h, lambda: r_h.serve_wc_wn(
            label="sv_happy", binary=Path("/fake/b70_engine"), model=Path("/fake/m.gguf"), slots=2,
            ctx=8192, kv="f16", mode="balanced", env_extra={"B70_MUSE_WIDE_FAST_PATHS": "1"},
            wc_prompt_tokens=512, wc_chunk=256, wn_steps=4,
        ))
        dt_h = time.monotonic() - t0_h
        ck(dt_h < 5.0 and sv_arm.get("run_error") is None and sv_arm["rc"] == 0,
           f"serve_wc_wn completes @@READY handshake immediately without 420s deadlock (dt={dt_h:.3f}s)")
        ck(sv_arm["ready_slots"] == 2 and sv_arm["cap_wide_mask"] == 1 and sv_arm["wc_chunks_done"] == 4
           and sv_arm["wn_steps_done"] == 4 and sv_arm["wc_prefill_agg_tok_s"] > 0 and sv_arm["wn_decode_agg_tok_s"] > 0,
           "serve_wc_wn ready/cap/WC/WN state parsed correctly")
        ck(serve_wc_wn_errors(sv_arm, slots=2, expect_wfp=1, fp4_on=False, expected_wc_chunks=4, expected_wn_steps=4) == [],
           "real serve_wc_wn happy arm passes serve_wc_wn_errors")

        # (b) EOF with process STILL ALIVE (poll() is None): raises immediately, zero CPU busy-spin.
        def eof_alive_spawn(ch: FakeChild) -> None:
            ch.out("@@CAP g2=1 wide_mask=1 slot_chunk=1\n")  # no @@READY, then pipe EOF
            ch.close_wfd()
        def eof_quit_stdin(ch: FakeChild, line: str) -> None:
            if line == "Q":
                ch._exit(0)
        r_eof = make_arm_runner("eof", FakeJournal(), timeout_s=30.0, fault_poll_s=0.01)
        pf_eof = FakePopenFactory(eof_alive_spawn, eof_quit_stdin)
        t0_eof = time.monotonic()
        sv_eof = run_with_popen(pf_eof, lambda: r_eof.serve_wc_wn(
            label="sv_eof_alive", binary=Path("/fake/b70_engine"), model=Path("/fake/m.gguf"), slots=2,
            ctx=8192, kv="f16", mode="balanced", env_extra={},
        ))
        dt_eof = time.monotonic() - t0_eof
        ck(dt_eof < 1.0 and "StdoutEOFError" in (sv_eof.get("run_error") or "") and sv_eof["timed_out"] is False,
           f"EOF while process alive raises immediately without spinning/timeout (dt={dt_eof:.3f}s)")
        ck(sv_eof["reap"].get("quit_sent") is True and sv_eof["wc_chunks_done"] == 0,
           "EOF arm reaped via Q and completed 0 WC chunks")

        # (b2) Direct read_line on exited process raises StdoutEOFError promptly (not returned as timeout None).
        def exited_eof_spawn(ch: FakeChild) -> None:
            ch._exit(7)
        r_x = make_arm_runner("x", FakeJournal(), timeout_s=30.0, fault_poll_s=0.01)
        pf_x = FakePopenFactory(exited_eof_spawn)
        t0_x = time.monotonic()
        x_arm = run_with_popen(
            pf_x,
            lambda: r_x._exec_process(
                "x_eof", ["/fake/b70_engine"], Path("/fake/b70_engine"), {}, is_serve=True,
                drive=lambda _p, rl, _e: rl(5.0),
            ),
        )
        ck(time.monotonic() - t0_x < 1.0 and x_arm["rc"] == 7 and "StdoutEOFError" in (x_arm["run_error"] or "")
           and not x_arm["timed_out"], "read_line on exited process (rc=7) raises EOF immediately, not per-read timeout")

        # (c) Partial WC completion in real serve_wc_wn: throughput is None (not full planned tokens).
        wc_calls = {"n": 0}
        def part_stdin(ch: FakeChild, line: str) -> None:
            if line == "R":
                ch.out("@@OK\n")
            elif line.startswith("WC "):
                wc_calls["n"] += 1
                if wc_calls["n"] <= 2:
                    ch.out("@@WCOK 1001 10.00\n")
                else:
                    ch._exit(0)  # die mid-WC: stdout EOF + process exit
            elif line == "Q":
                ch._exit(0)
        r_part = make_arm_runner("part", FakeJournal(), timeout_s=10.0, fault_poll_s=1000.0)
        sv_part = run_with_popen(
            FakePopenFactory(happy_serve_spawn, part_stdin),
            lambda: r_part.serve_wc_wn(
                label="sv_partial", binary=Path("/fake/b70_engine"), model=Path("/fake/m.gguf"), slots=2,
                ctx=8192, kv="f16", mode="balanced", env_extra={"B70_MUSE_WIDE_FAST_PATHS": "1"},
                wc_prompt_tokens=512, wc_chunk=256, wn_steps=4,
            ),
        )
        ck(sv_part["wc_chunks_done"] == 2 and sv_part["wc_ms_total"] > 0 and sv_part["wc_prefill_agg_tok_s"] is None
           and sv_part["wn_decode_agg_tok_s"] is None and sv_part["wn_decode_ms_per_step"] is None
           and sv_part["wc_complete"] is False, "partial real WC arm emits no throughput over full planned token count")
        ck(bool(serve_wc_wn_errors(sv_part, slots=2, expect_wfp=1, fp4_on=False, expected_wc_chunks=4, expected_wn_steps=4)),
           "partial real WC arm fails serve_wc_wn_errors")

        # (d) Absolute per-read deadline NOT renewed inside polling loop (fake clock + idle select).
        real_mono, real_sel = time.monotonic, select.select
        fclk = {"t": 5000.0, "n": 0}
        def fmono() -> float:
            fclk["n"] += 1
            if fclk["n"] > 300:
                raise RuntimeError("clock overrun: relative timeout appears renewed")
            fclk["t"] += 0.03
            return fclk["t"]
        def fsel_idle(_r: Any, _w: Any, _x: Any, _t: Any = None) -> Any:
            return ([], [], [])
        def idle_spawn(ch: FakeChild) -> None:
            pass  # pipe stays open, no bytes, process alive
        try:
            time.monotonic = fmono  # type: ignore[assignment]
            select.select = fsel_idle  # type: ignore[assignment]
            r_dl = make_arm_runner("dl", FakeJournal(), timeout_s=100.0, fault_poll_s=1e9)
            fclk["t"], fclk["n"] = 5000.0, 0
            pf_dl = FakePopenFactory(idle_spawn, eof_quit_stdin)
            dl_arm = run_with_popen(
                pf_dl,
                lambda: r_dl._exec_process(
                    "dl_perread", ["/fake/b70_engine"], Path("/fake/b70_engine"), {}, is_serve=True,
                    drive=lambda _p, rl, _e: rl(0.05),
                ),
            )
        finally:
            time.monotonic = real_mono  # type: ignore[assignment]
            select.select = real_sel  # type: ignore[assignment]
        ck(dl_arm.get("run_error") is None and dl_arm["timed_out"] is False and fclk["n"] < 100,
           f"read_line per-read max_wait_s uses absolute deadline, never renewed (monotonic calls={fclk['n']})")

        # (d2) expect() deadline not renewed even when non-matching lines keep arriving (noisy stdout).
        def noisy_spawn(ch: FakeChild) -> None:
            ch.out("@@CAP g2=1 wide_mask=1 slot_chunk=1\n" + "@@N\n" * 300)
        try:
            time.monotonic = fmono  # type: ignore[assignment]
            select.select = fsel_idle  # type: ignore[assignment]
            r_nd = make_arm_runner("nd", FakeJournal(), timeout_s=10000.0, fault_poll_s=1e9)
            fclk["t"], fclk["n"] = 0.0, 0
            def fmono2() -> float:
                fclk["n"] += 1
                if fclk["n"] > 600:
                    raise RuntimeError("expect deadline overrun")
                fclk["t"] += 2.0
                return fclk["t"]
            time.monotonic = fmono2  # type: ignore[assignment]
            pf_nd = FakePopenFactory(noisy_spawn, happy_serve_stdin)
            try:
                run_with_popen(
                    pf_nd,
                    lambda: r_nd.serve_wc_wn(
                        label="sv_noise", binary=Path("/fake/b70_engine"), model=Path("/fake/m.gguf"), slots=2,
                        ctx=8192, kv="f16", mode="balanced", env_extra={},
                    ),
                )
                nd_raised = False
            except CampaignAbortError:
                nd_raised = True
        finally:
            time.monotonic = real_mono  # type: ignore[assignment]
            select.select = real_sel  # type: ignore[assignment]
        ck(nd_raised and fclk["n"] < 500 and r_nd.arm_records and r_nd.arm_records[-1]["timed_out"] is True,
           f"expect() times out on absolute deadline despite continuous noise lines (calls={fclk['n']})")

        # (e) Campaign-wide journal cursor: monotonic advance across arms and inter-arm fault caught BEFORE next Popen.
        fj_c = FakeJournal()
        fj_c.append("kernel: clean boot line")
        r_c = make_arm_runner("cur", fj_c, timeout_s=10.0, fault_poll_s=1000.0)
        cur_after_init = r_c.journal_cursor
        def clean_one_spawn(ch: FakeChild) -> None:
            ch.out("DONE_OK\n")
            ch._exit(0)
        pf_c = FakePopenFactory(clean_one_spawn)
        run_with_popen(pf_c, lambda: r_c._exec_process("arm_c1", ["/fake/b70_engine"], Path("/fake/b70_engine"), {}))
        fj_c.append("kernel: inter-arm normal message")
        run_with_popen(pf_c, lambda: r_c._exec_process("arm_c2", ["/fake/b70_engine"], Path("/fake/b70_engine"), {}))
        after_c2_cursor = r_c.journal_cursor
        fj_c.append("kernel: Fault response on engine 0")  # fault lands BETWEEN arms after arm 2
        spawned_before = len(pf_c.children)
        inter_fault_caught = False
        try:
            run_with_popen(pf_c, lambda: r_c._exec_process("arm_c3", ["/fake/b70_engine"], Path("/fake/b70_engine"), {}))
        except GpuFaultError:
            inter_fault_caught = True
        finally:
            for c in pf_c.children[spawned_before:]:
                c.cleanup_fds()
        ck(inter_fault_caught and len(pf_c.children) == spawned_before,
           "inter-arm kernel fault caught via campaign cursor BEFORE next process launch")
        ck(after_c2_cursor != cur_after_init and after_c2_cursor == "s=2" and fj_c.after_cursors[-1] != "s=0",
           "campaign journal cursor advanced monotonically across arms and never reset per-arm")
        ck(r_c.journal_faults_total == 1, "inter-arm journal fault counted once in runner cumulative journal total")

        # (f1) Mid-arm polling journal exception raises CampaignAbortError (never swallowed into run_error).
        fj_pf = FakeJournal()
        def pf_spawn(ch: FakeChild) -> None:
            fj_pf.fail_reads = True  # journal breaks AFTER pre-launch check, DURING arm polling
        r_pf = make_arm_runner("pf", fj_pf, timeout_s=2.0, fault_poll_s=0.0)
        pf_err_raised = False
        try:
            run_with_popen(
                FakePopenFactory(pf_spawn),
                lambda: r_pf._exec_process("arm_poll_err", ["/fake/b70_engine"], Path("/fake/b70_engine"), {}),
            )
        except CampaignAbortError:
            pf_err_raised = True
        ck(pf_err_raised and r_pf.journal_read_failed is True,
           "mid-arm journal polling exception is NOT swallowed into ignored run_error")

        # (f2) Post-arm journal failure: stderr_faults accumulated in finally BEFORE raise; sticky receipt flags.
        fj_e = FakeJournal()
        def ej_spawn(ch: FakeChild) -> None:
            ch.err("user stderr line with Fault response signature\n")
            ch.out("done\n")
            ch._exit(0)
            fj_e.fail_reads = True  # fails only post-arm read (pre-launch already succeeded)
        r_e = make_arm_runner("ej", fj_e, timeout_s=10.0, fault_poll_s=1000.0)
        ej_raised = False
        try:
            run_with_popen(
                FakePopenFactory(ej_spawn),
                lambda: r_e._exec_process("arm_j_err", ["/fake/b70_engine"], Path("/fake/b70_engine"), {}),
            )
        except CampaignAbortError:
            ej_raised = True
        ck(ej_raised and r_e.stderr_faults_total == 1 and len(r_e.arm_records) == 1
           and r_e.arm_records[0]["stderr_faults"] == 1,
           "stderr_faults tallied in finally and preserved on arm record before post-arm journal failure raise")

        class _StubRunner:
            stderr_faults_total = 5
            unreaped_count = 0
            teardown_issues = 0
        def ok_jrun(_cmd: Sequence[str], **_kw: Any) -> Any:
            class R:
                returncode = 0
                stderr = ""
                stdout = ""
            return R()
        rcpt_st = {"journal_checked": True, "journal_faults": 4, "journal_error": None, "stderr_faults": 0}
        _update_fault_totals(rcpt_st, "s=0", fake_jrun_rc, _StubRunner())
        ck(rcpt_st["journal_checked"] is False and rcpt_st["journal_faults"] == 4 and rcpt_st["stderr_faults"] == 5
           and rcpt_st["TOTAL_NEW_GPU_FAULTS"] == 9,
           "failed journal read keeps journal_checked=False, never resets prior journal_faults to 0, keeps stderr_faults")
        _update_fault_totals(rcpt_st, "s=0", ok_jrun, _StubRunner())
        ck(rcpt_st["journal_checked"] is False, "journal_checked=False is sticky across later healthy journal reads")
        rcpt_st2 = {"journal_checked": False, "journal_faults": 2, "journal_error": None}
        _update_fault_totals(rcpt_st2, "s=0", ok_jrun, _StubRunner())
        ck(rcpt_st2["journal_checked"] is False and rcpt_st2["journal_faults"] == 2,
           "_update_fault_totals never flips an earlier journal_checked=False to True")

        # (g1) Timeout in real _exec_process aborts and never launches subsequent arms in run_campaign.
        ns_to = build_arg_parser().parse_args([
            "--self-test", "--sections", "t1_cliff,t3_q4_vram", "--timeout-s", "0.05",
            "--out-dir", f"{tmpd}/run_to",
        ])
        fj_to = FakeJournal()
        to_factory_popen = FakePopenFactory(idle_spawn, eof_quit_stdin)
        def real_to_factory(ld: Path, cur: str) -> ArmRunner:
            return ArmRunner(log_dir=ld, campaign_cursor=cur, timeout_s=ns_to.timeout_s, journal_runner=fj_to)
        to_fj_runner_ok = FakeJournal()
        try:
            subprocess.Popen = to_factory_popen  # type: ignore[assignment]
            rec_to, rc_to = run_campaign(ns_to, runner_factory=real_to_factory, journal_runner=to_fj_runner_ok)
        finally:
            subprocess.Popen = real_popen  # type: ignore[assignment]
            to_factory_popen.cleanup()
        ck(rc_to == 1 and len(to_factory_popen.children) == 1 and rec_to["sections"][-1]["status"] == "ABORT"
           and rec_to["aborted_early"] is not None, "real arm timeout aborts campaign after first arm (0 subsequent launches)")

        # (g2) Unreaped process raises CampaignAbortError and blocks subsequent launches.
        real_reap = reap_bounded
        def fake_stuck_reap(proc: Any, **_kw: Any) -> dict[str, Any]:
            return {"already_exited": False, "quit_sent": True, "sigterm_sent": True,
                    "sigkill_sent": True, "unreaped": True, "rc": None}
        def eof_but_unreaped_spawn(ch: FakeChild) -> None:
            ch.out("stdout closed early\n")
            ch.close_wfd()  # pipe EOF immediately while poll() stays None until teardown
        try:
            globals()["reap_bounded"] = fake_stuck_reap
            r_u = make_arm_runner("unreap", FakeJournal(), timeout_s=5.0, fault_poll_s=1000.0)
            pf_u = FakePopenFactory(eof_but_unreaped_spawn, eof_quit_stdin)
            u_raised = False
            try:
                run_with_popen(pf_u, lambda: r_u._exec_process("u_arm", ["/fake/b70_engine"], Path("/fake/b70_engine"), {}))
            except CampaignAbortError:
                u_raised = True
            # Campaign-level: an unreaped arm aborts before spawning the next arm.
            fj_ur = FakeJournal()
            to_ur_ok = FakeJournal()
            pf_ur = FakePopenFactory(eof_but_unreaped_spawn, eof_quit_stdin)
            def real_ur_factory(ld: Path, cur: str) -> ArmRunner:
                return ArmRunner(log_dir=ld, campaign_cursor=cur, timeout_s=5.0, journal_runner=fj_ur)
            ns_ur = build_arg_parser().parse_args([
                "--self-test", "--sections", "t1_cliff,t3_q4_vram", "--out-dir", f"{tmpd}/run_ur",
            ])
            subprocess.Popen = pf_ur  # type: ignore[assignment]
            try:
                rec_ur, rc_ur = run_campaign(ns_ur, runner_factory=real_ur_factory, journal_runner=to_ur_ok)
            finally:
                subprocess.Popen = real_popen  # type: ignore[assignment]
                pf_ur.cleanup()
        finally:
            globals()["reap_bounded"] = real_reap
        ck(u_raised and r_u.unreaped_count == 1 and r_u.arm_records[-1]["unreaped"] is True,
           "unreaped process after bounded teardown raises CampaignAbortError and increments unreaped_count")
        ck(rc_ur == 1 and len(pf_ur.children) == 1 and rec_ur["sections"][-1]["status"] == "ABORT"
           and rec_ur["unreaped_processes"] is True,
           "unreaped process aborts campaign in run_campaign with 0 subsequent arm launches")

        # (h) Real ArmRunner.single command: plain/spec3/spec7 share prompt seed and --slots 1.
        r_s = make_arm_runner("single", FakeJournal(), timeout_s=10.0)
        orig_exec_s = r_s._exec_process
        def fake_exec_single(label: str, cmd: Sequence[str], binary: Path, env_extra: dict[str, str], **kw: Any) -> dict[str, Any]:
            op = Path(tmpd) / f"{label}_cmd_out.log"
            toks = ",".join(str(50 + i) for i in range(8))
            op.write_text(f"DECODE  8 tok in 10.0 ms (800.0 tok/s) [kv=f16, slots=1, mtp=0, mode=lossless]\nTOKENS {toks}\n")
            return {"label": label, "rc": 0, "stdout_log": str(op), "cmd": list(cmd)}
        s_cmds: list[list[str]] = []
        try:
            r_s._exec_process = lambda label, cmd, binary, env_extra, **kw: (  # type: ignore[method-assign]
                s_cmds.append(list(cmd)) or fake_exec_single(label, cmd, binary, env_extra)
            )
            for sp in (None, 3, 7):
                r_s.single(label=f"s_{sp}", binary=Path("/fake/b70_engine"), model=Path("/fake/m.gguf"),
                           ctx=8192, kv="f16", mode="lossless", gen=8, prompt_tokens=32,
                           env_extra={}, draft=None if sp is None else Path("/fake/d.gguf"), spec=sp)
        finally:
            r_s._exec_process = orig_exec_s  # type: ignore[method-assign]
        tok_args = [c[c.index("--tokens") + 1] for c in s_cmds]
        slot_args = [c[c.index("--slots") + 1] for c in s_cmds]
        ck(len(tok_args) == 3 and len(set(tok_args)) == 1 and slot_args == ["1", "1", "1"],
           "ArmRunner.single default prompt_seed identical for plain/spec3/spec7 on --slots 1")
        # 9. Adversarial repros for every Astra P1/P2 + Carbon nit finding.
        import contextlib
        import io

        def cli_rejected(argv_tail: Sequence[str]) -> bool:
            try:
                build_arg_parser().parse_args(["--self-test", *argv_tail])
                return False
            except ValueError:
                return True

        def main_rc_quiet(argv_tail: Sequence[str]) -> int:
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                return main(list(argv_tail))

        # 9.1 Track 4 GQA_SPLITK env hygiene + CLI bounds.
        saved_os_env = os.environ.copy()
        try:
            os.environ["B70_GQA_SPLITK"] = "0"
            e_clean1 = make_env()
            e_clean2 = make_env({"B70_GQA_SPLITK": "0"})
        finally:
            os.environ.clear()
            os.environ.update(saved_os_env)
        ck("B70_GQA_SPLITK" not in e_clean1 and "B70_GQA_SPLITK" not in e_clean2,
           "B70_GQA_SPLITK=0 stripped from clean_env for both inherited and arm extra env")
        ck(cli_rejected(["--parity-long-prompt", "256"]), "--parity-long-prompt 256 rejected at CLI parse")
        ck(cli_rejected(["--wide-prompt", "0"]) and cli_rejected(["--wide-prompt-tokens", "7"]),
           "--wide-prompt 0 / <8 rejected at CLI parse")
        ck(main_rc_quiet(["--wide-prompt", "0"]) == 2 and main_rc_quiet(["--parity-long-prompt", "256"]) == 2,
           "main() returns exit code 2 on invalid CLI bounds")

        t4_runs = t4_sec["runs"]
        ck(t4_runs["B16_long"]["full_32_splits_expected"] is True
           and all(t4_runs[k]["full_32_splits_expected"] is False for k in ("B8", "B15", "B16"))
           and t4_runs["B16_long"]["split_coverage_label"] == "full_32_split_512_total",
           "only B16_long (P>=2048) labeled full 32-split coverage, not short B8/B15/B16 arms")
        ck("B16_long P>=2048 exercises full 32-split" in t4_sec["title"], "Track 4 title attributes full 32-split only to B16_long")
        fr_t4m = FakeRunner()
        fr_t4m.t4_param_mismatch_long = True
        sec4_mm = run_track4(fr_t4m, t4_ctx)
        b16long_mm = sec4_mm["runs"]["B16_long"]
        ck(b16long_mm["ok"] is False and b16long_mm["brief"]["ok"] is False and sec4_mm["ok"] is False
           and any("P=10" in e or "gen=1" in e or "q8_0" in e for e in b16long_mm["errors"]),
           f"Track 4 rejects internally consistent P=10, gen=1, Q8 when P=2112, gen=24, F16 requested: {b16long_mm['errors'][:3]}")
        # Direct wide_arm_errors cross-check with requested parameters.
        mm_wide_arm = parse_wide_stdout(
            "WIDE_PREFILL B=16 P=10 (160 tok) in 10.00 ms (16000.0 agg tok/s)\n"
            "WIDE_DECODE  B=16 gen=1 (16 tok) in 10.00 ms | 1600.00 agg tok/s | 100.00 tok/s/slot | 10.00 ms/step [kv=q8_0, tp=1, slots=16, ctx=8192, mtp=0]\n"
            "WIDE_PARITY  slots=0..15 steps=1/1 | tokens=32/32 (100.00%) | exact_slots=16/16 [EXACT PASS]\n"
        ) | {
            "rc": 0, "vram_gib": 20.0, "timed_out": False, "unreaped": False, "oom_detected": False,
            "journal_faults": 0, "stderr_faults": 0, "stdout_faults": 0,
        }
        ck(bool(wide_arm_errors(mm_wide_arm, expect_b=16, slots_alloc=16, ctx=8192, require_exact_parity=True,
                                expect_prompt_tokens=2112, expect_gen=24, expect_kv="f16", expect_parity_steps=24)),
           "wide_arm_errors cross-checks P, gen, KV mode, parity steps and total_tokens against request")

        # 9.2 FP16 candidate slab gate + short @@WOK guard.
        ck(bool(serve_wc_wn_errors({**base_sv, "fp4_pf_slab_dispatches": 65}, slots=8, expect_wfp=1, fp4_on=False,
                                   expected_wc_chunks=16, expected_wn_steps=32)),
           "FP16 B arm with fp4_pf_slab_dispatches=65 fails")
        ck(serve_wc_wn_errors({**base_sv, "fp4_pf_slab_dispatches": 0}, slots=8, expect_wfp=1, fp4_on=False,
                              expected_wc_chunks=16, expected_wn_steps=32) == [],
           "FP16 B arm with fp4_pf_slab_dispatches=0 passes slab gate")

        def short_wok_stdin(ch: FakeChild, line: str) -> None:
            if line == "R":
                ch.out("@@OK\n")
            elif line.startswith("WC "):
                ch.out("@@WCOK 1001 10.00\n")
            elif line.startswith("WN "):
                ch.out("@@WOK 1001 4.00\n")  # 1 token for 2 slots
            elif line == "Q":
                ch.err("[Muse] iq_strip_stats: dispatches=40\n[Muse] iq_m16_stats: dispatches=16\n[Muse] fp4_pf_slab_stats: dispatches=0\n")
                ch._exit(0)

        r_sw = make_arm_runner("short_wok", FakeJournal(), timeout_s=10.0, fault_poll_s=1000.0)
        sv_short = run_with_popen(
            FakePopenFactory(happy_serve_spawn, short_wok_stdin),
            lambda: r_sw.serve_wc_wn(
                label="sv_short_wok", binary=Path("/fake/b70_engine"), model=Path("/fake/m.gguf"), slots=2,
                ctx=8192, kv="f16", mode="balanced", env_extra={"B70_MUSE_WIDE_FAST_PATHS": "1"},
                wc_prompt_tokens=512, wc_chunk=256, wn_steps=4,
            ),
        )
        ck(sv_short["wn_steps_done"] == 4 and sv_short["wn_bad_token_count"] > 0
           and sv_short["wn_complete"] is False and sv_short["wn_decode_agg_tok_s"] is None
           and sv_short["wn_decode_ms_per_step"] is None and "IndexError" not in (sv_short.get("run_error") or ""),
           f"short @@WOK avoids IndexError, wn_complete=False, throughput None (run_error={sv_short.get('run_error')})")
        ck(bool(serve_wc_wn_errors(sv_short, slots=2, expect_wfp=1, fp4_on=False, expected_wc_chunks=4, expected_wn_steps=4)),
           "short @@WOK arm fails serve_wc_wn_errors")

        # 9.3 Cursorless journal fault delta fails closed without re-counting on consecutive reads.
        class CursorlessJournal:
            def __init__(self) -> None:
                self.reads = 0
            def __call__(self, cmd: Sequence[str], **kw: Any) -> Any:
                class R:
                    returncode = 0
                    stderr = ""
                    stdout = ""
                if any(a.startswith("--after-cursor=") for a in cmd):
                    self.reads += 1
                    R.stdout = "kernel: Fault response on engine 0\n"  # fault entry, NO next cursor
                else:
                    R.stdout = "-- cursor: s=10\n"
                return R()

        cj_nc = CursorlessJournal()
        r_nc = ArmRunner(log_dir=Path(tmpd) / "arms_nc", campaign_cursor="s=10", journal_runner=cj_nc)
        nc_first = False
        try:
            r_nc.poll_journal_window("nc_poll_1")
        except CampaignAbortError:
            nc_first = True
        nc_second = False
        try:
            r_nc.poll_journal_window("nc_poll_2")
        except CampaignAbortError:
            nc_second = True
        reads_after_two = cj_nc.reads
        rc_nc = {"journal_checked": True, "journal_faults": 0, "journal_error": None}
        _update_fault_totals(rc_nc, "s=10", cj_nc, r_nc)
        ck(nc_first and nc_second and r_nc.journal_read_failed is True and r_nc.journal_cursor == "s=10"
           and r_nc.journal_faults_total == 0 and reads_after_two == 2 and rc_nc["journal_checked"] is False,
           "cursorless journal fault read fails closed (CampaignAbortError) on both consecutive reads, never double-counts or advances cursor")

        # 9.4 DF2 drafting minimum + plain reference markers/errors/slots.
        ck(cli_rejected(["--df2-gen", "2"]), "--df2-gen 2 rejected at CLI parse")
        df2_no_draft = parse_single_stdout(
            "DECODE  96 tok in 100.0 ms (960.00 tok/s) [kv=f16, tp=1, slots=1, dflash2=7, steps=1, tok/step=1.00, accept=0/0 (0.0%), mode=balanced]\n"
            + "TOKENS " + ",".join(str(10 + i) for i in range(96)) + "\n"
        ) | {
            "rc": 0, "vram_gib": 20.0, "timed_out": False, "unreaped": False, "oom_detected": False,
            "journal_faults": 0, "stderr_faults": 0, "stdout_faults": 0, "decode_tok_s": 960.0, "engine_errors": [],
        }
        errs_nd = df2_arm_errors(df2_no_draft, mode="balanced", spec=7, expected_gen=96)
        ck(any("did not draft" in e for e in errs_nd), "dflash2=7, steps=1, accept=0/0 fails DF2 drafting gate")
        ck(not any("did not draft" in e for e in df2_arm_errors(
            {**df2_no_draft, "steps": 1, "accept_num": 4, "accept_den": 7}, mode="balanced", spec=7, expected_gen=96
        )), "dflash2 steps=1 with accept_den>0 passes drafting check")

        fr_ref_ok = FakeRunner()
        good_ref_arm = fr_ref_ok.single(label="ref_ok", binary=Path("/b"), model=Path("/m"), ctx=8192, kv="f16",
                                        mode="lossless", gen=16, prompt_tokens=32, env_extra={}, draft=None)
        ck(plain_ref_errors(good_ref_arm, 16) == [], "clean plain reference (mtp=0, slots=1, no errors) passes plain_ref_errors")
        for prm, pdesc in (("dflash2", "dflash2="), ("mtp", "mtp>0"), ("slots2", "decode_slots!=1"), ("err", "@@ERR engine error")):
            fr_pr = FakeRunner()
            fr_pr.plain_ref_mode = prm
            bad_ref = fr_pr.single(label=f"ref_{prm}", binary=Path("/b"), model=Path("/m"), ctx=8192, kv="f16",
                                   mode="lossless", gen=16, prompt_tokens=32, env_extra={}, draft=None)
            ck(bool(plain_ref_errors(bad_ref, 16)), f"plain reference with {pdesc} fails plain_ref_errors")
        fr_pr_t1 = FakeRunner()
        fr_pr_t1.plain_ref_mode = "dflash2"
        sec1_pr = run_track1(fr_pr_t1, t4_ctx)
        ck(sec1_pr["ok"] is False and sec1_pr["df2"]["plain_lossless_ref"]["ok"] is False
           and sec1_pr["df2"]["plain_lossless_ref"]["brief"]["ok"] is False,
           "Track 1 rejects plain reference emitting dflash2= marker and brief.ok=False")

        # 9.5 candidate-min-m consistency + dynamic Track 1 title + DF2 Balanced env.
        ck(cli_rejected(["--candidate-min-m", "5"]) and cli_rejected(["--candidate-min-m", "6", "--baseline-min-m", "6"]),
           "--candidate-min-m equal to baseline min_M rejected at CLI parse")
        ns_cm_ok = build_arg_parser().parse_args(["--self-test", "--candidate-min-m", "6"])
        ck(ns_cm_ok.candidate_min_m == 6 and ns_cm_ok.baseline_min_m == 5, "distinct --candidate-min-m 6 accepted")
        ctx_cm6 = CampaignContext(
            candidate_binary=ns.binary, baseline_binary=ns.binary, q5_model=ns.q5_model, q4_model=ns.q4_model,
            gsq_model=ns.gsq_model, drafter=ns.drafter, candidate_min_m=6,
        )
        fr_cm6 = FakeRunner()
        sec1_cm6 = run_track1(fr_cm6, ctx_cm6)
        bal_envs = [c["env_extra"] for c in fr_cm6.single_calls if c["mode"] == "balanced"]
        ck("5 vs 6" in sec1_cm6["title"] and sec1_cm6["ok"] is True
           and len(bal_envs) == 2 and all(e.get("B70_MUSE_KQ_MIN_M") == "6" for e in bal_envs),
           f"dynamic Track 1 title ({sec1_cm6['title']!r}) and DF2 Balanced uses candidate_min_m=6 env")

        # 9.6 Failed wb_arms excluded from Track 2 ABBA ratios.
        fr_wb_fail = FakeRunner()
        fr_wb_fail.t2_wb_fail_label = "t2_f16_ctx8192_s4_wb_B0"
        sec2_wbf = run_track2(fr_wb_fail, t4_ctx)
        wb_cell_f = sec2_wbf["kv_configs"]["f16_ctx8192"]["slots"]["4"]
        wb_ab_f = wb_cell_f["wide_bench"]["decode_abba"]
        ck(wb_cell_f["wide_bench"]["arms"]["B0"]["ok"] is False and wb_ab_f.get("ratio_b_over_a") is None
           and wb_ab_f.get("mean_b") is None and wb_cell_f["ok"] is False,
           "failed wb_arms B0 excluded from ABBA ratios (ratio_b_over_a/mean_b None) and brief.ok=False")

        # 9.7 Missing S=3 throughput + valid S=4 throughput: no KeyError, sections/arms saved on disk.
        def s3_missing_factory(ld: Path, cur: str) -> FakeRunner:
            fr = FakeRunner()
            fr.t1_s3_no_tps = True
            return fr
        ns_s3 = build_arg_parser().parse_args([
            "--self-test", "--sections", "t1_cliff,t3_q4_vram", "--out-dir", f"{tmpd}/run_s3_missing",
        ])
        rec_s3, rc_s3 = run_campaign(ns_s3, runner_factory=s3_missing_factory, journal_runner=fake_journal_ok)
        s3_cells = {c["S"]: c for c in rec_s3["sections"][0]["cells"]}
        disk_s3 = json.loads(Path(rec_s3["json_path"]).read_text(encoding="utf-8"))
        ck(rc_s3 == 1 and not rec_s3["aborted_early"] and len(rec_s3["sections"]) == 2
           and s3_cells[3]["decode_abba"].get("mean_b") is None and s3_cells[4]["decode_abba"].get("mean_b") is not None
           and s3_cells[3]["ok"] is False and len(s3_cells[4]["arms"]) == 4
           and rec_s3["sections"][0]["cliff_ratio_s4_over_s3"]["B_candidate"] is None
           and rec_s3["sections"][1]["runs"]["S16"]["ok"] is True and len(disk_s3["sections"]) == 2,
           "missing S=3 throughput + valid S=4 throughput saves all sections/arms without KeyError: 'mean_b'")

        # 9.8 Real ArmRunner campaign repros: stdout GPU faults, deadline after journal poll, post-EOF wait, per-arm receipts.
        def real_ar_factory(holder: list[ArmRunner], fj: Any, timeout_s: float = 15.0) -> Callable[[Path, str], ArmRunner]:
            def _fac(ld: Path, cur: str) -> ArmRunner:
                r = ArmRunner(log_dir=ld, campaign_cursor=cur, timeout_s=timeout_s, fault_poll_s=1000.0, journal_runner=fj)
                holder.append(r)
                return r
            return _fac

        # (i) Stdout `@@ERR failed WN: ZE_RESULT_ERROR_DEVICE_LOST` aborts campaign with TOTAL_NEW_GPU_FAULTS >= 1.
        fj_sf = FakeJournal()
        pf_sf = FakePopenFactory(lambda ch: (ch.out("@@ERR failed WN: ZE_RESULT_ERROR_DEVICE_LOST\n"), ch._exit(0)))
        h_sf: list[ArmRunner] = []
        try:
            subprocess.Popen = pf_sf  # type: ignore[assignment]
            rec_sf, rc_sf = run_campaign(
                build_arg_parser().parse_args(["--self-test", "--sections", "t1_cliff,t3_q4_vram", "--out-dir", f"{tmpd}/run_sf"]),
                runner_factory=real_ar_factory(h_sf, fj_sf), journal_runner=fj_sf,
            )
        finally:
            subprocess.Popen = real_popen  # type: ignore[assignment]
            pf_sf.cleanup()
        disk_sf = json.loads(Path(rec_sf["json_path"]).read_text(encoding="utf-8"))
        ck(rc_sf == 1 and rec_sf["TOTAL_NEW_GPU_FAULTS"] >= 1 and rec_sf["stdout_faults"] >= 1
           and rec_sf["journal_faults"] == 0 and len(pf_sf.children) == 1
           and rec_sf["sections"][-1]["status"] == "ABORT" and rec_sf["aborted_early"]
           and disk_sf["TOTAL_NEW_GPU_FAULTS"] >= 1
           and h_sf[0].arm_records[0]["stdout_faults"] == 1 and h_sf[0].stdout_faults_total == 1,
           f"stdout @@ERR DEVICE_LOST aborts campaign with TOTAL_NEW_GPU_FAULTS>=1 and 0 further launches (tot={rec_sf['TOTAL_NEW_GPU_FAULTS']}, nproc={len(pf_sf.children)})")

        # (ii) Journal poll consuming remaining deadline -> TimeoutError, late buffered output never accepted.
        real_mono_jp = time.monotonic
        jclk = {"t": 8000.0}
        class SlowJournal:
            def __call__(self, cmd: Sequence[str], **kw: Any) -> Any:
                class R:
                    returncode = 0
                    stderr = ""
                    stdout = ""
                if any(a.startswith("--after-cursor=") for a in cmd):
                    jclk["calls"] = jclk.get("calls", 0) + 1
                    if jclk["calls"] >= 2:
                        jclk["t"] += 50.0  # in-arm poll itself consumes past the arm's absolute deadline
                    R.stdout = f"-- cursor: s={jclk['calls']}\n"
                else:
                    R.stdout = "-- cursor: s=0\n"
                return R()
        r_jp = ArmRunner(log_dir=Path(tmpd) / "arms_jp", campaign_cursor="s=0", timeout_s=2.0,
                         fault_poll_s=0.0, journal_runner=SlowJournal())
        jp_caught: dict[str, Any] = {}
        jp_lines: list[Any] = []
        def jp_drive(_p: Any, rl: Callable[[float | None], str | None], _e: list[str]) -> None:
            try:
                jp_lines.append(rl(5.0))
            except TimeoutError as exc:
                jp_caught["timeout"] = exc
                raise
        jp_aborted = False
        try:
            time.monotonic = lambda: jclk["t"]  # type: ignore[assignment]
            run_with_popen(
                FakePopenFactory(lambda ch: ch.out("LATE_LINE_ALREADY_SENT\n")),
                lambda: r_jp._exec_process("arm_jp_deadline", ["/fake/b70_engine"], Path("/fake/b70_engine"), {},
                                           is_serve=True, drive=jp_drive),
            )
        except CampaignAbortError:
            jp_aborted = True
        finally:
            time.monotonic = real_mono_jp  # type: ignore[assignment]
        ck(jp_aborted and isinstance(jp_caught.get("timeout"), TimeoutError) and jp_lines == []
           and r_jp.arm_records and r_jp.arm_records[-1]["timed_out"] is True,
           "journal poll consuming remaining deadline raises TimeoutError and never accepts late output line")

        # (iii) Non-serve post-EOF proc.wait TimeoutExpired escalates to CampaignAbortError and aborts campaign.
        def eof_hang_spawn(ch: FakeChild) -> None:
            ch.out("done\n")
            ch.close_wfd()  # stdout EOF, process still alive (poll() is None, wait raises TimeoutExpired)
        fj_pe = FakeJournal()
        pf_pe = FakePopenFactory(eof_hang_spawn)
        h_pe: list[ArmRunner] = []
        try:
            subprocess.Popen = pf_pe  # type: ignore[assignment]
            rec_pe, rc_pe = run_campaign(
                build_arg_parser().parse_args(["--self-test", "--sections", "t1_cliff,t3_q4_vram", "--out-dir", f"{tmpd}/run_pe"]),
                runner_factory=real_ar_factory(h_pe, fj_pe), journal_runner=fj_pe,
            )
        finally:
            subprocess.Popen = real_popen  # type: ignore[assignment]
            pf_pe.cleanup()
        ck(rc_pe == 1 and len(pf_pe.children) == 1 and rec_pe["sections"][-1]["status"] == "ABORT"
           and rec_pe["aborted_early"] and h_pe[0].arm_records and h_pe[0].arm_records[0]["timed_out"] is True
           and "timeout" in rec_pe["aborted_early"].lower(),
           f"post-EOF TimeoutExpired escalates to timeout + teardown + CampaignAbortError aborting campaign: {rec_pe['aborted_early']}")

        # (iv) Pre-launch journal failure (proc is None) skips redundant post-{label} journal poll.
        fj_pre = FakeJournal()
        r_pre = make_arm_runner("pre_skip", fj_pre, timeout_s=5.0, fault_poll_s=1000.0)
        fj_pre.append("kernel: Fault response on engine 0")
        pf_pre = FakePopenFactory(lambda ch: ch._exit(0))
        after_calls_before = len(fj_pre.after_cursors)
        pre_raised_gpu = False
        try:
            run_with_popen(pf_pre, lambda: r_pre._exec_process("pre_fail_arm", ["/fake/b70_engine"], Path("/fake/b70_engine"), {}))
        except GpuFaultError:
            pre_raised_gpu = True
        finally:
            pf_pre.cleanup()
        ck(pre_raised_gpu and len(pf_pre.children) == 0 and len(fj_pre.after_cursors) - after_calls_before == 1,
           "pre-launch journal fault aborts before Popen and skips post-{label} poll (exactly 1 journal read)")

        # (v) Atomic JSON receipt updated after EACH arm (verified on disk during 2nd arm spawn).
        t3_out = f"{tmpd}/run_per_arm_receipt"
        mid_snapshots: list[dict[str, Any]] = []

        def t3_spawn(ch: FakeChild) -> None:
            b_idx = ch.argv.index("--wide-bench") + 1
            wb_b = int(ch.argv[b_idx])
            if wb_b == 16 and len(pf_t3.children) == 2:
                mid_snapshots.append(json.loads(Path(t3_out, "wave_p1a_abba_receipt.json").read_text(encoding="utf-8")))
            ch.err(
                f"[b70_engine] Loaded m (arch=muse-glimmer) on card(s) 0 (TP=1) | ctx=16384 slots={wb_b} kv=q8_0 mode=balanced | VRAM=20.00 GiB | 1.00s\n"
                "[Muse] wide_fast_paths=1\n[Muse] fp4_global_fmt=f16\n"
            )
            ch.out(
                f"WIDE_PREFILL B={wb_b} P=64 ({wb_b * 64} tok) in 50.00 ms (10000.0 agg tok/s)\n"
                f"WIDE_DECODE  B={wb_b} gen=64 ({wb_b * 64} tok) in 100.00 ms | 1000.00 agg tok/s | 250.00 tok/s/slot | 4.00 ms/step [kv=q8_0, tp=1, slots={wb_b}, ctx=16384, mtp=0]\n"
            )
            ch._exit(0)

        fj_t3 = FakeJournal()
        pf_t3 = FakePopenFactory(t3_spawn)
        h_t3: list[ArmRunner] = []
        try:
            subprocess.Popen = pf_t3  # type: ignore[assignment]
            rec_t3, rc_t3 = run_campaign(
                build_arg_parser().parse_args(["--self-test", "--sections", "t3_q4_vram", "--out-dir", t3_out]),
                runner_factory=real_ar_factory(h_t3, fj_t3), journal_runner=fj_t3,
            )
        finally:
            subprocess.Popen = real_popen  # type: ignore[assignment]
            pf_t3.cleanup()
        disk_t3_final = json.loads(Path(rec_t3["json_path"]).read_text(encoding="utf-8"))
        mid_t3_sec = next((s for s in mid_snapshots[0]["sections"] if s["name"] == "t3_q4_vram"), {}) if mid_snapshots else {}
        ck(rc_t3 == 0 and rec_t3["overall_ok"] is True and len(mid_snapshots) == 1
           and mid_snapshots[0]["status"] == "RUNNING"
           and len(mid_t3_sec.get("completed_arm_summaries", [])) == 1
           and mid_t3_sec["completed_arm_summaries"][0]["label"] == "t3_q4_fp4_s8"
           and disk_t3_final["status"] == "PASS" and disk_t3_final["sections"][0]["runs"]["S16"]["ok"] is True,
           "atomic JSON receipt persisted after arm 1 on disk (arm 1 summary present while campaign still RUNNING)")

        # (vi) Aborted serve arm is marked serve=True in arm record, brief and receipt; campaign aborts further launches.
        def mixed_t2_spawn(ch: FakeChild) -> None:
            if "--serve" in ch.argv:
                ch.out(
                    "@@CAP g2=1 wide_mask=1 slot_chunk=1 host_cache=0\n"
                    "@@READY arch=muse-glimmer ctx=8192 kv=f16 vocab=202048 eos=200001 tp=1 slots=4 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=balanced\n"
                )
            else:
                wb_b = int(ch.argv[ch.argv.index("--wide-bench") + 1])
                ctx_v = int(ch.argv[ch.argv.index("--ctx") + 1])
                kv_v = str(ch.argv[ch.argv.index("--kv") + 1])
                wfp_v = ch.env.get("B70_MUSE_WIDE_FAST_PATHS", "1")
                fmt_v = "f16" if ch.env.get("B70_MUSE_GLOBAL_KV_FP4") == "1" else "off"
                ch.err(
                    f"[b70_engine] Loaded m (arch=muse-glimmer) on card(s) 0 (TP=1) | ctx={ctx_v} slots={wb_b} kv={kv_v} mode=balanced | VRAM=20.00 GiB | 1.00s\n"
                    f"[Muse] wide_fast_paths={wfp_v}\n[Muse] fp4_global_fmt={fmt_v}\n"
                )
                ch.out(
                    f"WIDE_PREFILL B={wb_b} P=64 ({wb_b * 64} tok) in 50.00 ms (10000.0 agg tok/s)\n"
                    f"WIDE_DECODE  B={wb_b} gen=64 ({wb_b * 64} tok) in 100.00 ms | 1000.00 agg tok/s | 250.00 tok/s/slot | 4.00 ms/step [kv={kv_v}, tp=1, slots={wb_b}, ctx={ctx_v}, mtp=0]\n"
                )
                ch._exit(0)

        def abort_serve_stdin(ch: FakeChild, line: str) -> None:
            if line == "R":
                ch.out("@@OK\n")
            elif line.startswith("WC "):
                ch.out("@@WCOK 1001 10.00\n")
            elif line.startswith("WN "):
                ch.out("@@ERR failed WN: ZE_RESULT_ERROR_DEVICE_LOST\n")

        fj_sv = FakeJournal()
        pf_sv = FakePopenFactory(mixed_t2_spawn, abort_serve_stdin)
        h_sv: list[ArmRunner] = []
        try:
            subprocess.Popen = pf_sv  # type: ignore[assignment]
            rec_sv, rc_sv = run_campaign(
                build_arg_parser().parse_args(["--self-test", "--sections", "t2_gsq_wide", "--out-dir", f"{tmpd}/run_sv_abort"]),
                runner_factory=real_ar_factory(h_sv, fj_sv), journal_runner=fj_sv,
            )
        finally:
            subprocess.Popen = real_popen  # type: ignore[assignment]
            pf_sv.cleanup()
        sv_comp = [b for b in rec_sv["sections"][-1].get("completed_arm_summaries", []) if "wcwn" in b.get("label", "")]
        ck(rc_sv == 1 and len(pf_sv.children) == 5 and len(sv_comp) == 1 and sv_comp[0]["serve"] is True
           and sv_comp[0]["ok"] is False and h_sv[0].arm_records[-1]["serve"] is True
           and h_sv[0].arm_records[-1]["wn_complete"] is False and rec_sv["TOTAL_NEW_GPU_FAULTS"] >= 1,
           "aborted serve arm marked serve=True in record/brief/receipt, wn_complete=False, and aborts all subsequent launches")

    ok_sec = [{"ok": True, "name": "x"}]
    ck(compute_overall_ok(ok_sec, total_new_gpu_faults=0, journal_checked=True, unreaped_processes=False) is True, "overall_ok all good")
    ck(compute_overall_ok(ok_sec, total_new_gpu_faults=1, journal_checked=True, unreaped_processes=False) is False, "overall_ok fault blocks")
    ck(compute_overall_ok(ok_sec, total_new_gpu_faults=0, journal_checked=False, unreaped_processes=False) is False, "overall_ok unverified journal blocks")
    ck(compute_overall_ok(ok_sec, total_new_gpu_faults=0, journal_checked=True, unreaped_processes=True) is False, "overall_ok unreaped blocks")
    ck(compute_overall_ok([], total_new_gpu_faults=0, journal_checked=True, unreaped_processes=False) is False, "overall_ok empty sections false")

    # _arm_brief ok preservation (Fix 8 + Astra P2 #10/#11): unassigned clean arm is ok=None (pending), never falsely True.
    b_ok = _arm_brief({"label": "ok_arm", "rc": 0, "journal_faults": 0, "stderr_faults": 0})
    ck(b_ok["ok"] is None, "_arm_brief without ok key is None (pending) for clean rc=0 arm")
    ck(_arm_brief({"label": "explicit_ok", "rc": 0, "ok": True, "errors": ["warning-note"]})["ok"] is True,
       "_arm_brief preserves explicit ok=True")
    ck(_arm_brief({"label": "bad_arm", "rc": 1})["ok"] is False, "_arm_brief rc=1 without ok is False")
    ck(_arm_brief({"label": "err_arm", "rc": 0, "errors": ["gate fail"]})["ok"] is False, "_arm_brief errors without ok is False")

    # Astra task-22421 adversarial repros (P1 #1, P1 #2, P2 #4, P2 #10/#11):
    # (a) P2 #4: WIDE_PREFILL B=15 overwritten by WIDE_DECODE B=16 must fail wide_arm_errors.
    p_inconsistent = parse_wide_stdout(
        "WIDE_PREFILL B=15 P=2048 (32768 tok) in 100.0 ms (327.7 agg tok/s)\n"
        "WIDE_DECODE B=16 gen=16 (256 tok) in 100.0 ms | 2.56 agg tok/s | 0.16 tok/s/slot | 6.25 ms/step [kv=f16, slots=16, ctx=4096, mtp=0]\n"
    )
    ck(p_inconsistent["prefill_batch_size"] == 15 and p_inconsistent["batch_size"] == 16,
       "parse_wide_stdout keeps prefill_batch_size separate from decode batch_size")
    p_inc_errs = wide_arm_errors(
        {**p_inconsistent, "rc": 0, "journal_faults": 0, "stderr_faults": 0, "stdout_faults": 0,
         "timed_out": False, "unreaped": False, "wide_fast_paths": 1, "fp4_global_fmt": "off",
         "iq_strip_dispatches": 0, "iq_m16_dispatches": 0, "fp4_pf_slab_dispatches": 0},
        expect_b=16, slots_alloc=16, ctx=4096, expect_kv="f16", expect_prompt_tokens=2048, expect_gen=16,
    )
    ck(any("WIDE_PREFILL B=15" in e for e in p_inc_errs), "wide_arm_errors rejects inconsistent WIDE_PREFILL B=15 vs B=16")

    # (b) P1 #1: trailing stdout GPU fault after final @@WOK must be drained and abort with stdout_faults >= 1.
    with tempfile.TemporaryDirectory(prefix="p1a_tail_") as td_s:
        td = Path(td_s)
        cur_ok = {"n": 0}
        def _fake_j_ok(*_a: Any, **_kw: Any) -> Any:
            cur_ok["n"] += 1
            return subprocess.CompletedProcess([], 0, stdout=f"-- cursor: c{cur_ok['n']}\n", stderr="")
        def _fake_popen_tail(*_a: Any, **_kw: Any) -> Any:
            # Emits @@CAP, @@READY, @@WCOK, @@WOK, then trailing GPU fault with no newline after Q.
            r_fd, w_fd = os.pipe()
            class _FakeIn:
                def __init__(self) -> None: self.closed = False
                def write(self, data: bytes) -> int:
                    if data.startswith(b"WC "):
                        os.write(w_fd, b"@@WCOK 8 1.0 100\n")
                    elif data.startswith(b"WN "):
                        os.write(w_fd, b"@@WOK 1,2 1.0\n")
                    elif data.startswith(b"Q"):
                        os.write(w_fd, b"ZE_RESULT_ERROR_DEVICE_LOST trailing_no_nl")
                        os.close(w_fd)
                    return len(data)
                def flush(self) -> None: pass
                def close(self) -> None: self.closed = True
            class _FakeOut:
                def __init__(self) -> None: self.closed = False
                def fileno(self) -> int: return r_fd
                def close(self) -> None:
                    if not self.closed:
                        self.closed = True
                        os.close(r_fd)
            class _FP:
                def __init__(self) -> None:
                    self.stdin = _FakeIn()
                    self.stdout = _FakeOut()
                    self.pid = 999999
                    self.returncode: int | None = None
                def poll(self) -> int | None: return self.returncode
                def wait(self, timeout: float | None = None) -> int:
                    self.returncode = 0
                    return 0
                def terminate(self) -> None: self.returncode = 0
                def kill(self) -> None: self.returncode = -9
            os.write(w_fd, b"@@CAP slot_chunk=1 wide_mask=1\n@@READY kv=f16 slots=2 ctx=1024 spec=0 mtp=0\n")
            return _FP()
        orig_popen, orig_kpg = subprocess.Popen, os.killpg
        subprocess.Popen = _fake_popen_tail  # type: ignore[assignment]
        os.killpg = lambda *_a, **_kw: None  # type: ignore[assignment]
        try:
            rr_t = ArmRunner(log_dir=td, campaign_cursor="c0", timeout_s=10.0, fault_poll_s=999.0, journal_runner=_fake_j_ok)
            def _drv(_p: Any, rl: Any, _se: Any) -> None:
                while (rl(1.0) or "").find("@@READY") < 0: pass
                _p.stdin.write(b"WC 0 0 8\n"); _p.stdin.flush()
                while (rl(1.0) or "").find("@@WCOK") < 0: pass
                _p.stdin.write(b"WN 2 0:8:1:1 1:8:2:1\n"); _p.stdin.flush()
                while (rl(1.0) or "").find("@@WOK") < 0: pass
            raised_tail = False
            try:
                rr_t._exec_process("tail_fault", ["fake"], td / "b", {}, is_serve=True, drive=_drv)
            except GpuFaultError:
                raised_tail = True
            ck(raised_tail and rr_t.stdout_faults_total >= 1, "trailing stdout GPU fault after final @@WOK drains & raises GpuFaultError")
        finally:
            subprocess.Popen, os.killpg = orig_popen, orig_kpg

        # (c) P1 #2: slow pre-launch poll past deadline must abort before Popen; buffered line past read_deadline returns None.
        popen_called = {"n": 0}
        def _fake_popen_never(*_a: Any, **_kw: Any) -> Any:
            popen_called["n"] += 1
            raise AssertionError("Popen must not run past deadline")
        def _fake_j_slow(*_a: Any, **_kw: Any) -> Any:
            time.sleep(0.08)
            cur_ok["n"] += 1
            return subprocess.CompletedProcess([], 0, stdout=f"-- cursor: c{cur_ok['n']}\n", stderr="")
        subprocess.Popen = _fake_popen_never  # type: ignore[assignment]
        try:
            rr_pre = ArmRunner(log_dir=td, campaign_cursor="c0", timeout_s=0.02, fault_poll_s=0.01, journal_runner=_fake_j_slow)
            pre_aborted = False
            try:
                rr_pre._exec_process("pre_deadline", ["fake"], td / "b", {}, is_serve=False)
            except CampaignAbortError:
                pre_aborted = True
            ck(pre_aborted and popen_called["n"] == 0, "slow pre-launch journal poll past deadline aborts before Popen")
        finally:
            subprocess.Popen = orig_popen

        # (d) P2 #11: receipt write OSError in on_arm_recorded records receipt_write_errors & raises CampaignAbortError.
        def _fake_popen_clean(*_a: Any, **_kw: Any) -> Any:
            r_fd, w_fd = os.pipe()
            os.write(w_fd, b"ok\n"); os.close(w_fd)
            class _FO:
                def __init__(self) -> None: self.closed = False
                def fileno(self) -> int: return r_fd
                def close(self) -> None:
                    if not self.closed: self.closed = True; os.close(r_fd)
            class _FP2:
                def __init__(self) -> None: self.stdin = None; self.stdout = _FO(); self.pid = 999998; self.returncode = 0
                def poll(self) -> int: return 0
                def wait(self, timeout: float | None = None) -> int: return 0
                def terminate(self) -> None: pass
                def kill(self) -> None: pass
            return _FP2()
        subprocess.Popen = _fake_popen_clean  # type: ignore[assignment]
        os.killpg = lambda *_a, **_kw: None  # type: ignore[assignment]
        try:
            rr_rw = ArmRunner(log_dir=td, campaign_cursor="c0", timeout_s=10.0, fault_poll_s=999.0, journal_runner=_fake_j_ok)
            def _boom(_a: Any) -> None: raise OSError("disk full")
            rr_rw.on_arm_recorded = _boom
            rw_aborted = False
            try:
                rr_rw._exec_process("rw_err", ["fake"], td / "b", {}, is_serve=False)
            except CampaignAbortError:
                rw_aborted = True
            ck(rw_aborted and len(rr_rw.receipt_write_errors) == 1, "receipt write OSError records receipt_write_errors & aborts")
        finally:
            subprocess.Popen, os.killpg = orig_popen, orig_kpg

    # (e) P1 #2 (per-read deadline): buffered line after slow journal poll exceeding read_deadline must return None.
    with tempfile.TemporaryDirectory(prefix="p1a_rdl_") as td_s2:
        td2 = Path(td_s2)
        cur2 = {"n": 0}
        def _fake_j_rdl(*_a: Any, **_kw: Any) -> Any:
            cur2["n"] += 1
            if cur2["n"] == 2:
                time.sleep(0.08)
            return subprocess.CompletedProcess([], 0, stdout=f"-- cursor: r{cur2['n']}\n", stderr="")
        def _fake_popen_rdl(*_a: Any, **_kw: Any) -> Any:
            r_fd, w_fd = os.pipe()
            os.write(w_fd, b"@@READY kv=f16 slots=2 ctx=1024 spec=0 mtp=0\n@@WOK 1,2 1.0\n"); os.close(w_fd)
            class _FO3:
                def __init__(self) -> None: self.closed = False
                def fileno(self) -> int: return r_fd
                def close(self) -> None:
                    if not self.closed: self.closed = True; os.close(r_fd)
            class _FI3:
                def __init__(self) -> None: self.closed = False
                def write(self, d: bytes) -> int: return len(d)
                def flush(self) -> None: pass
                def close(self) -> None: self.closed = True
            class _FP3:
                def __init__(self) -> None: self.stdin = _FI3(); self.stdout = _FO3(); self.pid = 999997; self.returncode = 0
                def poll(self) -> int: return 0
                def wait(self, timeout: float | None = None) -> int: return 0
                def terminate(self) -> None: pass
                def kill(self) -> None: pass
            return _FP3()
        orig_popen, orig_kpg = subprocess.Popen, os.killpg
        subprocess.Popen = _fake_popen_rdl  # type: ignore[assignment]
        os.killpg = lambda *_a, **_kw: None  # type: ignore[assignment]
        try:
            rr_rdl = ArmRunner(log_dir=td2, campaign_cursor="r0", timeout_s=10.0, fault_poll_s=0.0, journal_runner=_fake_j_rdl)
            got_none = {"v": None}
            def _drv_rdl(_p: Any, rl: Any, _se: Any) -> None:
                got_none["v"] = rl(0.03)
            rr_rdl._exec_process("rdl_check", ["fake"], td2 / "b", {}, is_serve=True, drive=_drv_rdl)
            ck(got_none["v"] is None, "buffered line past read_deadline after journal poll returns None")
        finally:
            subprocess.Popen, os.killpg = orig_popen, orig_kpg

    if fails:
        for f in fails[:30]:
            print(f"SELF-TEST FAIL: {f}", file=sys.stderr)
        print(f"bench_muse_p1a_abba self-test FAILED: {len(fails)}/{checks} failed", file=sys.stderr)
        return 1
    print(f"bench_muse_p1a_abba self-test OK: {checks} checks")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    try:
        args = ap.parse_args(argv)
        if args.self_test:
            return _run_self_test()
        _, code = run_campaign(args)
        return code
    except CampaignAbortError as exc:
        print(f"CAMPAIGN ABORT (fail-closed): {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"INVALID ARGUMENT: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
