#!/usr/bin/env python3
"""Wave-2AQ Track C ABBA, quality, lossless parity, golden & rollback harness for Muse Glimmer 1.5.

Wave-2AQ lever (Hybrid-B IQ_STRIP_Q8P v2; Balanced/Speed prefill only, never Lossless):
  B70_MUSE_IQ_STRIP_Q8P=1   (default) master switch for IQ strip prefill
  B70_MUSE_IQ_STRIP_V2=1    (default) Q3_K Math::chain p256 + Q2_K Math::mins p256 + ActKey Quant reuse
  B70_MUSE_IQ_STRIP_V2=0    Wave-2AP rollback (p32 only, no Q2_K, no Quant reuse)
  B70_MUSE_IQ_STRIP_P32=1   v2 Quant reuse kept ON, p256 / Q2_K disabled (ablation P32_ONLY)

Each serve arm runs a fresh uncached single-card (--cards 0, ZE_AFFINITY_MASK=0) --serve worker
(graceful Q shutdown with deadline-bounded nonblocking writes and live journal+stderr fault polling),
gated fail-closed on rc == 0, 0 new journal/stderr GPU faults, VRAM <= 30.1 GiB, exact generation length
(except explicitly allowed natural-EOS golden/quality jobs), expected IQ strip banner fields and
iq_strip_stats dispatch counts. Overall exit code is 0 ONLY when every requested section PASSes and
TOTAL_NEW_GPU_FAULTS == 0 (journalctl cursor delta + stderr fault regex).

Sections (default: iq_prefill,quality,ll_parity,golden,rollback):
  iq_prefill  GSQ-RCO-IQ3_XXS P2048 Balanced ABBA on B70_MUSE_IQ_STRIP_V2 (0,1,1,0), P32_ONLY ablation,
              plus B70_PROF=1 one-shot 2461-token runs for V2=0 / V2=1 with bucket summaries.
  quality     GSQ-RCO-IQ3_XXS Balanced greedy (temp=0, gen=128) on >=300-token code/math/prose prompts,
              V2=0 vs V2=1: non-degeneracy gate (hard), greedy divergence reported as warning only.
  ll_parity   GSQ-RCO-IQ3_XXS Lossless f16 greedy (temp=0, gen=32) on a >=300-token prompt:
              active=0 & dispatches=0 on both arms and 100% exact SHA-256 parity (V2=1 == V2=0).
  golden      Exact Lossless f16 golden SHAs on UD-Q5_K_XL and UD-Q4_K_XL matching Wave-2AP
              (allow_early_eos_jobs={"P4096_prose"}), plus Lossless DF2 math golden/parity like 2AP.
  rollback    B70_MUSE_IQ_STRIP_Q8P=0 -> active=0, dispatches=0 and B70_MUSE_IQ_STRIP_V2=0 ->
              v2=0, p256=0, q2k=0 on GSQ-RCO-IQ3_XXS Balanced P2048.

CPU-only self-test (no GPU, journal or model access):
  python3 -B arcane/tests/bench_muse_2aq_abba.py --self-test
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

ALL_SECTIONS = ("iq_prefill", "quality", "ll_parity", "golden", "rollback")
DEFAULT_SECTIONS = "iq_prefill,quality,ll_parity,golden,rollback"

# Verified Wave-2AP lossless golden 12-hex token-ID SHA-256 prefixes (results/muse-glimmer-1x-wave2ao.md).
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
    "B70_MUSE_IQ_STRIP_V2", "B70_MUSE_IQ_STRIP_P32",
    "B70_MUSE_IQ_FAST", "B70_MUSE_IQ_DPAS", "B70_MUSE_K23_FAST", "B70_MUSE_K23_DPAS",
    "B70_MUSE_WIDE_TREE", "B70_MUSE_DF2_HEAD_TOPK", "B70_MUSE_HYBRID_KV", "B70_MUSE_GLOBAL_KV_FP4",
    "B70_PROMPT_LOOKUP", "B70_PROF", "B70_PREFILL_CHUNK",
)

# engine.hpp prints VRAM=%.2f GiB: one last-digit step is 0.01 GiB (~10.7374 MiB).
VRAM_LOG_RESOLUTION_GIB = 0.01
VRAM_LOG_RESOLUTION_NOTE = (
    "VRAM log has 0.01 GiB (~10.74 MiB) resolution; delta_gib == 0.0 means no >=10.74 MiB jump "
    "was detected in the log text (sub-10.74 MiB changes are not resolved)"
)

# Strings that must be compiled into a Wave-2AQ binary (Wave-2AP has Q8P/banner strings only).
WAVE2AQ_BINARY_MARKERS = (
    b"B70_MUSE_IQ_STRIP_Q8P", b"B70_MUSE_IQ_STRIP_V2", b"B70_MUSE_IQ_STRIP_P32",
    b"IQ strip:", b"iq_strip_q8p=",
)

RE_GUMBEL_BANNER = re.compile(r"\[Muse\] df2_gumbel=(on|off)\s*\(([^)]*)\)")
RE_GUMBEL_ENV = re.compile(r"B70_MUSE_DF2_GUMBEL=(\d)")
RE_IQ_STRIP_BANNER = re.compile(r"\[Muse\] IQ strip:\s*iq_strip_q8p=(\d+)(?:\s*\(([^)]*)\))?")
RE_IQ_STRIP_STATS = re.compile(r"\[Muse\] iq_strip_stats:[^\n]*?\bdispatches=(\d+)")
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

# Complete Xe fault signatures (same superset as scripts/bench_muse_2ap_abba.py).
RE_XE_FAULT = re.compile(
    r"Fault response|CAT error|engine reset|job timed out|Timedout job|GPU HANG|GPU coredump|"
    r"Xe device coredump has been created|GuC.*reset|catastrophic error|Engine error|"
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
    """Parse the LAST `[Muse] IQ strip:` banner; lenient to p256= vs p256_k23= and min_m vs min_M."""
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


def binary_wave2aq_marker_errors(blob: bytes) -> list[str]:
    """Return missing Wave-2AQ markers (empty list iff binary carries Wave-2AQ IQ-strip V2 strings)."""
    return [f"missing {m.decode('ascii')!r} string" for m in WAVE2AQ_BINARY_MARKERS if m not in (blob or b"")]


def check_wave2aq_binary(binary: Path | str) -> None:
    """Fail closed during live preflight if `binary` is not a Wave-2AQ build (e.g. old Wave-2AP)."""
    p = Path(binary)
    missing = binary_wave2aq_marker_errors(p.read_bytes())
    if missing:
        raise RuntimeError(
            f"Binary {p} is not a Wave-2AQ b70_engine ({'; '.join(missing)}); "
            "point --binary at the rebuilt Wave-2AQ binary"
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
    return {
        "vram_gib": max(vram_vals) if vram_vals else None,
        "banner_iq": banner_iq,
        "banner_iq_strip": banner_iq["iq_strip_q8p"] if banner_iq else None,
        "banner_gumbel": gb[-1][0] if gb else None,
        "banner_gumbel_env": g_env,
        "iq_strip_dispatches": iqs[-1] if iqs else None,
        "iq_strip_dispatches_all": iqs,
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
    """Check no VRAM jump above log tolerance; VRAM text is rounded to 0.01 GiB (~10.74 MiB)."""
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
    """A0/A1 rollback-repeat equality: token IDs & sha256 equal (or <= tol_tokens differing positions)."""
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
) -> tuple[bool, list[str]]:
    """Fail-closed common arm gate plus optional IQ strip banner/dispatch and Gumbel checks."""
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
# Quality (non-degeneracy + divergence) pure helpers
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


def compare_quality_outputs(a_job: dict[str, Any], a_text: str, b_job: dict[str, Any], b_text: str) -> dict[str, Any]:
    """Compare V2=0 vs V2=1 outputs: divergence is reported/warned, never a failure by itself."""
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
    exact_eq = bool(a_job.get("sha256")) and a_job.get("sha256") == b_job.get("sha256") and ga == gb
    diverged = not exact_eq
    warning = None
    if diverged:
        warning = (
            f"minor/informational greedy divergence between V2=0 and V2=1 "
            f"(Balanced p256 activation rounding): prefix_agreement={prefix_ratio:.3f}, "
            f"jaccard={token_jaccard(ga, gb):.3f}, non_degenerate_a={qa['ok']}, non_degenerate_b={qb['ok']}"
        )
    passed = bool(qa["ok"] and qb["ok"])
    return {
        "pass": passed,
        "non_degenerate_v2_0": qa["ok"],
        "non_degenerate_v2_1": qb["ok"],
        "quality_v2_0": qa,
        "quality_v2_1": qb,
        "sha256_equal": exact_eq,
        "diverged": diverged,
        "common_prefix_tokens": common,
        "prefix_agreement": round(prefix_ratio, 4),
        "jaccard": round(token_jaccard(ga, gb), 4),
        "warning": warning,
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
                proc.terminate()
                term_deadline = time.monotonic() + 10.0
                while proc.poll() is None and time.monotonic() < term_deadline:
                    time.sleep(0.05)
            if proc.poll() is None:
                proc.kill()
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
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                except Exception:  # noqa: BLE001
                    try:
                        proc.kill()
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
                  expected_dispatch_records: int | None = None) -> dict[str, Any]:
    if cards != "0":
        raise ValueError(f"run_serve_arm is single-card only (got cards={cards!r})")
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
    caught: Exception | None = None
    t0 = time.monotonic()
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
    except Exception as exc:  # noqa: BLE001 - NEVER catch BaseException
        caught = exc
        err = f"{type(exc).__name__}: {str(exc)[:400]}"
    finally:
        try:
            rc = w.close()
        except Exception as exc:  # noqa: BLE001
            close_err = f"{type(exc).__name__}: {str(exc)[:300]}"
            rc = w.proc.returncode if w.proc is not None else rc

    details = parse_log_details(log_path)
    j_hits: list[str] = []
    j_err = None
    try:
        j_hits = journal_faults_since_or_raise(campaign_cursor)
    except Exception as exc:  # noqa: BLE001
        j_err = str(exc)
    journal_faults = len(j_hits) + (1 if j_err else 0)
    stderr_faults = details["stderr_faults"]
    _FAULT_STATS["stderr_faults"] += stderr_faults
    if j_err:
        err = err or f"journal read failed (fail closed): {j_err}"
    disp_all = details["iq_strip_dispatches_all"]
    row: dict[str, Any] = {
        "cmd": cmd, "env_extra": dict(env_extra), "extra_args": list(extra_args), "rc": rc,
        "cards": "0", "mode": mode, "kv": kv, "load_s": w.load_s,
        "wall_s": round(time.monotonic() - t0, 2), "jobs": jobs_out,
        "vram_gib": details["vram_gib"], "banner_iq": details["banner_iq"],
        "banner_iq_strip": details["banner_iq_strip"],
        "banner_gumbel": details["banner_gumbel"], "banner_gumbel_env": details["banner_gumbel_env"],
        "ready_spec": ready_spec_from_line(getattr(w, "ready", "") or ""),
        "iq_strip_dispatches": details["iq_strip_dispatches"],
        "iq_strip_dispatches_all": disp_all,
        "iq_strip_dispatches_total": (sum(disp_all) if disp_all else details["iq_strip_dispatches"]),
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
    )
    if journal_faults or stderr_faults or isinstance(caught, GpuFaultError) or w.latched_fault is not None:
        latched_j = w.latched_fault.journal_faults if isinstance(w.latched_fault, GpuFaultError) else 0
        raise GpuFaultError(
            f"GPU fault during/after arm (journal={journal_faults}, stderr={stderr_faults}, log={log_path})",
            journal_faults=max(journal_faults, latched_j), stderr_faults=stderr_faults,
        )
    if row["timed_out"] or row["forced_termination"]:
        raise CampaignAbortError(
            f"Worker timeout/forced termination — aborting remaining campaign arms (log={log_path})",
            journal_faults=journal_faults, stderr_faults=stderr_faults,
        )
    return row


def run_oneshot_prof_arm(*, binary: Path, model: Path, ctx: int, env_extra: dict[str, str],
                         prompt_ids: list[int], gen_n: int, campaign_cursor: str,
                         stderr_path: Path, timeout_s: float,
                         expected_banner: dict[str, int] | None = None,
                         expected_dispatches: str | int | None = "positive") -> dict[str, Any]:
    """One-shot non-serve B70_PROF=1 run (`--tokens ... --gen ...`); saves full stdout/stderr logs."""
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
            "new_faults": journal_faults + stderr_faults, "journal_faults": journal_faults,
            "stderr_faults": stderr_faults, "timed_out": timed_out, "forced_termination": forced,
            "error": None, "stderr_log_path": str(stderr_path), "stdout_log_path": str(stdout_path),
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
            expected_gen=gen_n)
        if pf_line is None:
            g_errs.append("PREFILL line missing from stdout")
        else:
            if pf_line["n"] != len(prompt_ids):
                g_errs.append(f"PREFILL n={pf_line['n']} != prompt tokens {len(prompt_ids)}")
            if pf_line["tok_s"] <= 0 or not math.isfinite(pf_line["tok_s"]):
                g_errs.append(f"PREFILL tok/s invalid: {pf_line}")
        if dec_line is None:
            g_errs.append("DECODE line missing from stdout")
        if not gen_ids:
            g_errs.append("TOKENS line missing or empty in stdout (real generated IDs required)")
        else:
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
        row["gate_ok"] = bool(g_ok and not g_errs)
        row["gate_errors"] = g_errs
        if journal_faults or stderr_faults:
            raise GpuFaultError(f"GPU fault in prof arm (journal={journal_faults}, stderr={stderr_faults})",
                               journal_faults=journal_faults, stderr_faults=stderr_faults)
        if timed_out or forced:
            raise CampaignAbortError(
                f"Prof arm timed out or forced termination (log={stderr_path})",
                journal_faults=journal_faults, stderr_faults=stderr_faults)
        return row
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


def run_iq_prefill_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    tok = tokenize_jobs_prompts(binary, model)
    p2048 = bms.unique_long(tok["prose"], 2048, 2048)
    jobs = [("P2048", p2048, 16)]
    common_env = {"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_STATS": "1"}
    banner_a = {"iq_strip_q8p": 1, "v2": 0, "p256": 0, "q2k": 0, "active": 1, "min_m": 256}
    banner_b = {"iq_strip_q8p": 1, "v2": 1, "p256": 1, "q2k": 1, "active": 1, "min_m": 256}

    rows: list[dict[str, Any]] = []
    for label, v2 in zip(ABBA_LABELS, ABBA_SEQ):
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, "B70_MUSE_IQ_STRIP_V2": v2}, extra_args=["--temp", "0"],
            jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"iq_prefill_abba_{label}_v2_{v2}.log", timeout_s=args.timeout,
            expected_banner=(banner_a if v2 == "0" else banner_b), expected_dispatches="positive")
        r["abba_label"] = label
        r["arithmetic"] = "balanced_int8_strip_v2" if v2 == "1" else "balanced_int8_strip_v1_p32"
        rows.append(r)
        print(f"[iq_prefill] {label} V2={v2} gate_ok={r['gate_ok']} banner={r.get('banner_iq')} "
              f"disp={r.get('iq_strip_dispatches')} pf_tok_s={r['jobs'].get('P2048', {}).get('prefill_tok_s')} "
              f"vram={r.get('vram_gib')}", flush=True)

    pf_vals = [float(r["jobs"]["P2048"]["prefill_tok_s"]) if "P2048" in r["jobs"] and r["jobs"]["P2048"].get("prefill_tok_s") else 0.0
               for r in rows]
    vals_ok = all(v > 0 for v in pf_vals)
    summary = (abba_summary(pf_vals) if vals_ok else
               {"mean0": None, "mean1": None, "mean_a": None, "mean_b": None,
                "ratio": None, "speedup": None, "delta_pct": None, "gain_pct": None})
    mean_a, mean_b = summary["mean_a"], summary["mean_b"]
    speed_gate = bool(vals_ok and mean_b is not None and mean_a is not None and mean_b > mean_a)

    va_vals = [float(r["vram_gib"]) for r in (rows[0], rows[3]) if isinstance(r.get("vram_gib"), (int, float))]
    vb_vals = [float(r["vram_gib"]) for r in (rows[1], rows[2]) if isinstance(r.get("vram_gib"), (int, float))]
    va_mean = statistics.mean(va_vals) if len(va_vals) == 2 else None
    vb_mean = statistics.mean(vb_vals) if len(vb_vals) == 2 else None
    vr = vram_delta(va_mean, vb_mean, tol_gib=1e-3)

    disp_a = [r.get("iq_strip_dispatches") for r in (rows[0], rows[3])]
    disp_b = [r.get("iq_strip_dispatches") for r in (rows[1], rows[2])]
    disp_ok = (all(isinstance(d, int) and d > 0 for d in disp_a + disp_b)
               and statistics.mean(disp_b) > statistics.mean(disp_a))
    disp_info = {
        "a0": disp_a[0], "b0": disp_b[0], "b1": disp_b[1], "a1": disp_a[1],
        "mean_a": (statistics.mean(disp_a) if all(isinstance(d, int) for d in disp_a) else None),
        "mean_b": (statistics.mean(disp_b) if all(isinstance(d, int) for d in disp_b) else None),
        "increased_in_b": disp_ok,
    }

    rb_ok, rb_info = check_rb_equal(rows[0]["jobs"], rows[3]["jobs"], ("P2048",), tol_tokens=0)
    b_rep_ok, b_rep_info = check_rb_equal(rows[1]["jobs"], rows[2]["jobs"], ("P2048",), tol_tokens=0)
    args._iq_prefill_a_ref = (rows[0]["jobs"], rows[3]["jobs"], bool(rows[0]["gate_ok"] and rows[3]["gate_ok"]))

    # Ablation P32_ONLY: Quant reuse ON, p256 & Q2_K OFF.
    p32 = run_serve_arm(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra={**common_env, "B70_MUSE_IQ_STRIP_V2": "1", "B70_MUSE_IQ_STRIP_P32": "1"},
        extra_args=["--temp", "0"], jobs=jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "iq_prefill_P32_ONLY_v2_1_p32_1.log", timeout_s=args.timeout,
        expected_banner={"iq_strip_q8p": 1, "v2": 1, "p256": 0, "q2k": 0, "active": 1, "min_m": 256},
        expected_dispatches="positive")
    p32_pf = (p32["jobs"].get("P2048") or {}).get("prefill_tok_s")
    p32_speedup_vs_a = (round(float(p32_pf) / float(mean_a), 6) if p32_pf and mean_a else None)
    p32_par_ok, p32_par_errs = check_token_parity(p32["jobs"], rows[0]["jobs"])
    print(f"[iq_prefill] P32_ONLY gate_ok={p32['gate_ok']} pf_tok_s={p32_pf} disp={p32.get('iq_strip_dispatches')}", flush=True)

    # B70_PROF=1 runs on 2461 tokens: 1x V2=0, 1x V2=1.
    p2461 = bms.unique_long(tok["prose"], 2461, 2461)
    prof_runs: dict[str, Any] = {}
    for tag, v2, exp_b in (("v2_0", "0", banner_a), ("v2_1", "1", banner_b)):
        pr = run_oneshot_prof_arm(
            binary=binary, model=model, ctx=args.ctx, env_extra={"B70_MUSE_IQ_STRIP_V2": v2},
            prompt_ids=p2461, gen_n=1, campaign_cursor=args.cursor,
            stderr_path=log_dir / f"iq_prefill_prof_2461_{tag}.stderr.log",
            timeout_s=args.timeout, expected_banner=exp_b, expected_dispatches="positive")
        pr["prefill_tok_s"] = pr["prefill"]["tok_s"] if pr.get("prefill") else None
        prof_runs[tag] = pr
        print(f"[iq_prefill] PROF {tag} gate_ok={pr['gate_ok']} pf_tok_s={pr.get('prefill_tok_s')} "
              f"buckets_present={[k for k, v in pr['prof_buckets'].items() if v is not None]}", flush=True)

    ok = (all(r["gate_ok"] for r in rows) and speed_gate and vr["ok"] and disp_ok
          and rb_ok and b_rep_ok and p32["gate_ok"] and p32_par_ok
          and all(pr["gate_ok"] for pr in prof_runs.values()))
    return {
        "pass": bool(ok),
        "arithmetic": "balanced_abba(v2_0_p32/v2_1_hybrid_b)",
        "abba_order": list(ABBA_SEQ), "abba_labels": list(ABBA_LABELS),
        "summary": summary, "speedup": summary.get("speedup"), "gain_pct": summary.get("gain_pct"),
        "speed_gate_mean_b_gt_a": speed_gate,
        "vram_check": vr,
        "dispatches": disp_info,
        "rb_equal": rb_ok, "rb_equal_info": rb_info,
        "b0_eq_b1": b_rep_ok, "b0_eq_b1_info": b_rep_info,
        "p32_only": {
            "pass": bool(p32["gate_ok"] and p32_par_ok), "prefill_tok_s": p32_pf,
            "token_parity_vs_a": p32_par_ok, "parity_errors": p32_par_errs,
            "speedup_vs_a_mean": p32_speedup_vs_a, "run": strip_jobs(p32),
        },
        "prof_2461": prof_runs,
        "runs": [strip_jobs(r) for r in rows],
    }


def run_quality_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    prompt_ids = {k: long_prompt_ids(binary, model, k, min_tokens=300) for k in QUALITY_PROMPT_KEYS}
    for k, ids in prompt_ids.items():
        if len(ids) < 300:
            raise RuntimeError(f"quality {k} prompt has {len(ids)} < 300 tokens")
    jobs = [(k, prompt_ids[k], 128) for k in QUALITY_PROMPT_KEYS]
    early_eos = set(QUALITY_PROMPT_KEYS)
    common_env = {"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_STATS": "1"}

    arms: dict[str, dict[str, Any]] = {}
    for tag, v2 in (("v2_0", "0"), ("v2_1", "1")):
        r = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra={**common_env, "B70_MUSE_IQ_STRIP_V2": v2}, extra_args=["--temp", "0"],
            jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"quality_{tag}.log", timeout_s=args.timeout,
            expected_banner={"iq_strip_q8p": 1, "v2": int(v2), "p256": int(v2), "q2k": int(v2),
                             "active": 1, "min_m": 256},
            expected_dispatches="positive", allow_early_eos_jobs=early_eos,
            expected_dispatch_records=len(jobs))
        dec_env = make_clean_env()
        for name, j in r["jobs"].items():
            txt = bms.decode_tokens(str(binary), str(model), j["gen_ids"], dec_env, eos=j["eos"])
            j["text"] = txt
            j["text_sha256"] = sha_text(txt)
        arms[tag] = r
        shas_short = {k: v["sha12"] for k, v in r["jobs"].items()}
        print(f"[quality] {tag} gate_ok={r['gate_ok']} disp={r.get('iq_strip_dispatches')} shas={shas_short}", flush=True)

    per_prompt: dict[str, Any] = {}
    warnings: list[str] = []
    all_ok = arms["v2_0"]["gate_ok"] and arms["v2_1"]["gate_ok"]
    for k in QUALITY_PROMPT_KEYS:
        ja = arms["v2_0"]["jobs"].get(k)
        jb = arms["v2_1"]["jobs"].get(k)
        if ja is None or jb is None:
            per_prompt[k] = {"pass": False, "error": "missing job output"}
            all_ok = False
            continue
        cmp_res = compare_quality_outputs(ja, ja.get("text", ""), jb, jb.get("text", ""))
        cmp_res["gen_tokens_v2_0"] = ja.get("gen_tokens")
        cmp_res["gen_tokens_v2_1"] = jb.get("gen_tokens")
        cmp_res["sha_v2_0"] = ja.get("sha256")
        cmp_res["sha_v2_1"] = jb.get("sha256")
        per_prompt[k] = cmp_res
        if cmp_res["warning"]:
            warnings.append(f"{k}: {cmp_res['warning']}")
        all_ok = all_ok and cmp_res["pass"]
        print(f"[quality] {k} pass={cmp_res['pass']} diverged={cmp_res['diverged']} "
              f"prefix_agr={cmp_res['prefix_agreement']} jaccard={cmp_res['jaccard']}", flush=True)

    return {
        "pass": bool(all_ok),
        "arithmetic": "balanced_greedy_temp0 (V2=0 p32 vs V2=1 p256; minor divergence allowed)",
        "min_prompt_tokens": min(len(v) for v in prompt_ids.values()),
        "prompt_tokens": {k: len(v) for k, v in prompt_ids.items()},
        "warnings": warnings,
        "per_prompt": per_prompt,
        "runs": {tag: strip_jobs(r, keep_gen_ids=True) for tag, r in arms.items()},
    }


def run_ll_parity_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    binary = Path(args.binary)
    model = Path(args.gsq_model)
    ids_long = long_prompt_ids(binary, model, "prose", min_tokens=300)
    if len(ids_long) < 300:
        raise RuntimeError(f"ll_parity prompt has {len(ids_long)} < 300 tokens")
    jobs = [("long_prose", ids_long, 32)]
    common_env = {"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_STATS": "1"}
    arms: dict[str, dict[str, Any]] = {}
    for tag, v2 in (("v2_0", "0"), ("v2_1", "1")):
        arms[tag] = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="lossless", cards="0",
            env_extra={**common_env, "B70_MUSE_IQ_STRIP_V2": v2}, extra_args=["--temp", "0"],
            jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / f"ll_parity_{tag}.log", timeout_s=args.timeout,
            expected_banner={"iq_strip_q8p": 1, "v2": int(v2), "active": 0},
            expected_dispatches="zero")
    p_ok, p_errs = check_token_parity(arms["v2_0"]["jobs"], arms["v2_1"]["jobs"])
    gates_ok = arms["v2_0"]["gate_ok"] and arms["v2_1"]["gate_ok"]
    active_vals = [(a.get("banner_iq") or {}).get("active") for a in arms.values()]
    disp_vals = [a.get("iq_strip_dispatches") for a in arms.values()]
    ok = bool(gates_ok and p_ok and all(a == 0 for a in active_vals) and all(d == 0 for d in disp_vals))
    res = {
        "pass": ok, "arithmetic": "exact_lossless", "gates_ok": gates_ok,
        "sha256_exact_match": p_ok, "parity_errors": p_errs,
        "active_values": active_vals, "dispatches_values": disp_vals,
        "sha_v2_0": {k: v["sha256"] for k, v in arms["v2_0"]["jobs"].items()},
        "sha_v2_1": {k: v["sha256"] for k, v in arms["v2_1"]["jobs"].items()},
        "prompt_tokens": len(ids_long),
        "runs": {tag: strip_jobs(a) for tag, a in arms.items()},
    }
    print(f"[ll_parity] pass={ok} sha_exact={p_ok} active={active_vals} disp={disp_vals}", flush=True)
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
        plain = run_serve_arm(
            draft=None, env_extra={"B70_MUSE_DF2_GUMBEL": "0", "B70_MUSE_IQ_STRIP_STATS": "1"},
            extra_args=["--temp", "0"], jobs=jobs,
            log_path=log_dir / f"golden_plain_{qkey}.log",
            allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS),
            expected_banner={"active": 0, "v2": 1}, expected_dispatches="zero", **common)
        df2 = run_serve_arm(
            draft=drafter, env_extra={"B70_MUSE_DF2_GUMBEL": "1", "B70_MUSE_IQ_STRIP_STATS": "1"},
            extra_args=["--temp", "0", "--spec", "15"], jobs=df2_jobs,
            log_path=log_dir / f"golden_df2_{qkey}.log",
            expected_banner={"active": 0, "v2": 1}, expected_dispatches="zero",
            expected_gumbel_flag="1", **common)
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
    jobs = [("P2048", bms.unique_long(tok["prose"], 2048, 2048), 16)]
    res: dict[str, Any] = {"pass": True, "arithmetic": "balanced_rollback_and_v2_p32_rollback", "checks": {}}

    # Like Wave-2AP's rollback: compare Q8P=0 (DpasKernel path) against a matched uncached Q8P=0
    # reference run — never against p32 / V2 arithmetic — and require active=0, dispatches=0.
    q8p0_env = {"B70_MUSE_IQ_STRIP_Q8P": "0", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_STRIP_V2": "1"}
    q8p0_ref = run_serve_arm(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=q8p0_env, extra_args=["--temp", "0"], jobs=jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "rollback_q8p_0_ref.log", timeout_s=args.timeout,
        expected_banner={"iq_strip_q8p": 0, "active": 0, "min_m": 256}, expected_dispatches="zero")
    q8p0 = run_serve_arm(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=q8p0_env, extra_args=["--temp", "0"], jobs=jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "rollback_q8p_0_balanced.log", timeout_s=args.timeout,
        expected_banner={"iq_strip_q8p": 0, "active": 0, "min_m": 256}, expected_dispatches="zero")
    q8p_par_ok, q8p_par_errs = check_token_parity(q8p0["jobs"], q8p0_ref["jobs"])
    ok_q8p = bool(q8p0["gate_ok"] and q8p0_ref["gate_ok"] and q8p_par_ok
                  and q8p0["rc"] == 0 and q8p0_ref["rc"] == 0 and q8p0["new_faults"] == 0
                  and (q8p0.get("banner_iq") or {}).get("active") == 0
                  and (q8p0_ref.get("banner_iq") or {}).get("active") == 0
                  and q8p0.get("iq_strip_dispatches") == 0 and q8p0_ref.get("iq_strip_dispatches") == 0)
    res["checks"]["iq_strip_q8p_0_rollback"] = {
        "pass": ok_q8p, "active": (q8p0.get("banner_iq") or {}).get("active"),
        "dispatches": q8p0.get("iq_strip_dispatches"),
        "parity_vs_q8p0_ref": q8p_par_ok, "parity_errors": q8p_par_errs,
        "arithmetic": "balanced_fp16_dpas_q8p0",
        "run": strip_jobs(q8p0), "ref_run": strip_jobs(q8p0_ref),
    }
    res["pass"] = res["pass"] and ok_q8p

    # V2=0 is Wave-2AP p32 arithmetic: compare token IDs/SHA against A (A0/A1 from iq_prefill, or a
    # matched V2=0 reference arm when rollback runs standalone).
    v2_0_env = {"B70_MUSE_IQ_STRIP_Q8P": "1", "B70_MUSE_IQ_STRIP_STATS": "1", "B70_MUSE_IQ_STRIP_V2": "0"}
    v2_0_banner = {"iq_strip_q8p": 1, "v2": 0, "p256": 0, "q2k": 0, "active": 1, "min_m": 256}
    v2_0 = run_serve_arm(
        binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
        env_extra=v2_0_env, extra_args=["--temp", "0"], jobs=jobs, campaign_cursor=args.cursor,
        log_path=log_dir / "rollback_v2_0_balanced.log", timeout_s=args.timeout,
        expected_banner=v2_0_banner, expected_dispatches="positive")
    cached_a = getattr(args, "_iq_prefill_a_ref", None)
    if cached_a is not None:
        a0_jobs, a1_jobs, a_ref_gate = cached_a
        p_a0, e_a0 = check_token_parity(v2_0["jobs"], a0_jobs)
        p_a1, e_a1 = check_token_parity(v2_0["jobs"], a1_jobs)
        v2_par_ok, v2_par_errs = (p_a0 and p_a1), (e_a0 + e_a1)
        a_ref_source = "iq_prefill_A0_and_A1"
    else:
        a_ref = run_serve_arm(
            binary=binary, model=model, draft=None, ctx=args.ctx, kv="f16", mode="balanced", cards="0",
            env_extra=v2_0_env, extra_args=["--temp", "0"], jobs=jobs, campaign_cursor=args.cursor,
            log_path=log_dir / "rollback_v2_0_a_ref.log", timeout_s=args.timeout,
            expected_banner=v2_0_banner, expected_dispatches="positive")
        v2_par_ok, v2_par_errs = check_token_parity(v2_0["jobs"], a_ref["jobs"])
        a_ref_gate = bool(a_ref["gate_ok"])
        a_ref_source = "matched_rollback_v2_0_ref"
    bi = v2_0.get("banner_iq") or {}
    ok_v2 = bool(v2_0["gate_ok"] and a_ref_gate and v2_par_ok and v2_0["rc"] == 0 and v2_0["new_faults"] == 0
                 and bi.get("v2") == 0 and bi.get("p256") == 0 and bi.get("q2k") == 0
                 and bi.get("min_m") == 256 and bi.get("active") == 1)
    res["checks"]["iq_strip_v2_0_rollback"] = {
        "pass": ok_v2, "v2": bi.get("v2"), "p256": bi.get("p256"), "q2k": bi.get("q2k"),
        "min_m": bi.get("min_m"), "dispatches": v2_0.get("iq_strip_dispatches"),
        "parity_vs_a": v2_par_ok, "parity_errors": v2_par_errs, "a_ref_source": a_ref_source,
        "run": strip_jobs(v2_0),
    }
    res["pass"] = res["pass"] and ok_v2
    res["cumulative_stderr_faults"] = _FAULT_STATS["stderr_faults"]
    print(f"[rollback] pass={res['pass']} q8p0={ok_q8p} v2_0={ok_v2}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Markdown summary & CLI
# ---------------------------------------------------------------------------


def render_summary_md(r: dict[str, Any]) -> str:
    overall_ok = r.get("overall_ok") is True
    lines = [
        "# Wave-2AQ Track C ABBA & parity receipt", "",
        f"- Binary: `{r.get('binary')}` (SHA-256 `{r.get('binary_sha256')}`)",
        f"- Total new GPU faults: `{r.get('total_new_gpu_faults')}` (journal={r.get('journal_faults')}, stderr={r.get('stderr_faults')})",
        f"- PASS: `{r.get('pass')}` (overall_ok=`{r.get('overall_ok')}`)", "",
        "| Section | Pass | Headline |", "|---|---|---|",
    ]
    for name, sec in r.get("sections", {}).items():
        detail = ""
        if name == "iq_prefill":
            s = sec.get("summary") or {}
            if overall_ok and sec.get("pass") is True and s.get("ratio") is not None:
                detail = (f"prefill {s.get('mean_a')} -> {s.get('mean_b')} tok/s, "
                          f"{s.get('speedup')}x ({s.get('delta_pct')}%), rb_equal={sec.get('rb_equal')}")
            else:
                detail = "N/A (gate failed)"
        elif name == "quality":
            detail = (f"warnings={len(sec.get('warnings') or [])}, "
                      + ", ".join(f"{k}:{v.get('pass')}" for k, v in (sec.get("per_prompt") or {}).items()))
        elif name == "ll_parity":
            detail = f"sha256_exact_match={sec.get('sha256_exact_match')}, dispatches={sec.get('dispatches_values')}"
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
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/muse_2aq/abba_2aq"))
    ap.add_argument("--sections", default=DEFAULT_SECTIONS,
                    help=f"Comma-separated subset of {ALL_SECTIONS} or 'all' (default: {DEFAULT_SECTIONS})")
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
    # Live-only preflight (never runs under --self-test): reject an old Wave-2AP binary.
    check_wave2aq_binary(args.binary)
    binary_sha = sha256_file(args.binary)
    if args.installed_binary is not None and sha256_file(args.installed_binary) != binary_sha:
        raise RuntimeError(f"Binary SHA-256 mismatch: {args.binary} != {args.installed_binary}")
    for label, p in (("gsq-model", args.gsq_model), ("q5-model", args.q5_model), ("q4-model", args.q4_model)):
        # Validate model files needed by requested sections before touching the GPU.
        needed = {"gsq-model": {"iq_prefill", "quality", "ll_parity", "rollback"},
                  "q5-model": {"golden"}, "q4-model": {"golden"}}[label]
        if set(sections) & needed and not Path(p).is_file():
            raise FileNotFoundError(f"Model missing for --{label}: {p}")
    if "golden" in sections and not Path(args.drafter).is_file():
        raise FileNotFoundError(f"Drafter missing for golden DF2 check: {args.drafter}")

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
        "pass": False, "overall_ok": False,
    }
    t0 = time.monotonic()
    abort_reason = None
    abort_kind = None
    latched_journal_faults = 0
    latched_stderr_faults = 0
    try:
        runners = {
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
        print(f"GPU_FAULT_ABORT {abort_reason}", flush=True)
    except CampaignAbortError as exc:
        abort_kind, abort_reason = "campaign_abort", str(exc)
        latched_journal_faults = max(latched_journal_faults, int(exc.journal_faults or 0))
        latched_stderr_faults = max(latched_stderr_faults, int(exc.stderr_faults or 0))
        print(f"CAMPAIGN_ABORT {abort_reason}", flush=True)
    except TimeoutError as exc:
        abort_kind, abort_reason = "campaign_abort", f"TimeoutError: {exc}"
        print(f"CAMPAIGN_ABORT {abort_reason}", flush=True)
    except Exception as exc:  # noqa: BLE001 - NEVER catch BaseException
        abort_kind, abort_reason = "campaign_abort", f"{type(exc).__name__}: {str(exc)[:300]}"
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
    print(f"WAVE_2AQ_TRACK_C_PASS={int(receipt['pass'])} receipt={log_dir / 'receipt.json'}")
    return 0 if receipt["pass"] else 1


# ---------------------------------------------------------------------------
# Pure CPU self-tests (never touch GPU, journalctl, or model files)
# ---------------------------------------------------------------------------


def _synthetic_job(ids: Sequence[int], gen_limit: int, *, eos: bool = False, sha12_override: str | None = None,
                   prefill_tok_s: float = 1000.0) -> dict[str, Any]:
    g = list(ids)
    sha = sha_ids(g)
    if sha12_override is not None:
        sha12 = sha12_override
        sha = sha12 + "0" * (64 - len(sha12))
    else:
        sha12 = sha[:12]
    n_gen = len(g) - (1 if eos else 0)
    return {
        "prompt_tokens": 640, "prompt_sha256": sha_ids([1, 2, 3]),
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
    orig_jf_since = g_ns["journal_faults_since_or_raise"]
    # Hard guard: fail loudly if any self-test path tries to read the kernel journal.
    def _no_journal(*a: Any, **kw: Any) -> str:
        raise AssertionError("journal access forbidden during --self-test")

    bms.journal = _no_journal  # type: ignore[assignment]
    bms.journal_cursor = _no_journal  # type: ignore[assignment]

    try:
        # ------------------------------------------------------------------
        # 1. Constants, parser defaults and strict CLI parsing
        # ------------------------------------------------------------------
        ck(ALL_SECTIONS == ("iq_prefill", "quality", "ll_parity", "golden", "rollback"), "ALL_SECTIONS order")
        ck(DEFAULT_SECTIONS == "iq_prefill,quality,ll_parity,golden,rollback", "DEFAULT_SECTIONS exact string")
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
        ck(ns_def.out_dir == Path("/tmp/muse_2aq/abba_2aq"), "CLI default --out-dir")
        ck(ns_def.sections == DEFAULT_SECTIONS, "CLI default --sections")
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
                        ["--sections", ""], ["--sections", "golden,"], ["--sections", "nope"],
                        ["--ctx", "1024"]):
            ck(_cli_exit(bad_cli) == 2, f"CLI rejects {bad_cli} with exit 2 (before GPU access)")

        # Sections parser strictness.
        ck(parse_sections_arg("all") == list(ALL_SECTIONS), "parse_sections_arg('all')")
        ck(parse_sections_arg("quality, iq_prefill,quality") == ["quality", "iq_prefill"], "sections trim + dedup")
        for bad_s in ("", "  ", ",", ",golden", "golden,", "golden,,rollback", "all,golden"):
            try:
                parse_sections_arg(bad_s)
                ck(False, f"bad sections {bad_s!r} must raise")
            except ValueError:
                ck(True, f"bad sections {bad_s!r} raises ValueError")

        # ------------------------------------------------------------------
        # 2. Banner and iq_strip_stats parsing
        # ------------------------------------------------------------------
        real_b = ("[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, q2k=1, min_m=256, active=1, "
                  "iq_mats=256, k23_mats=53; Balanced/Speed prefill only, Lossless excluded)\n")
        b1 = parse_iq_strip_banner_text(real_b)
        ck(b1 is not None and b1["iq_strip_q8p"] == 1 and b1["v2"] == 1 and b1["p256"] == 1 and b1["q2k"] == 1,
           "2AQ banner q8p/v2/p256/q2k parsed")
        ck(b1["min_m"] == 256 and b1["active"] == 1 and b1["iq_mats"] == 256 and b1["k23_mats"] == 53,
           "2AQ banner min_m/active/iq_mats/k23_mats parsed")

        b_alt = parse_iq_strip_banner_text(
            "[Muse] IQ strip: iq_strip_q8p=1 (min_M=256, active=0, q2k=0, p256_k23=1, v2=1)\n")
        ck(b_alt["p256"] == 1 and b_alt["p256_key"] == "p256_k23", "p256_k23= alias maps to p256")
        ck(b_alt["min_m"] == 256 and b_alt["active"] == 0 and b_alt["q2k"] == 0 and b_alt["v2"] == 1,
           "min_M case alias + arbitrary field order parsed")

        b_a = parse_iq_strip_banner_text(
            "[Muse] IQ strip: iq_strip_q8p=1 (v2=0, p256=0, q2k=0, min_m=256, active=1)\n")["v2"]
        ck(b_a == 0, "v2=0 banner parsed")
        b_p32 = parse_iq_strip_banner_text(
            "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=0, q2k=0, min_m=256, active=1)\n")
        ck(b_p32["v2"] == 1 and b_p32["p256"] == 0 and b_p32["q2k"] == 0, "P32_ONLY banner parsed")

        b_last = parse_iq_strip_banner_text(
            real_b + "[Muse] IQ strip: iq_strip_q8p=0 (v2=0, p256=0, q2k=0, min_m=256, active=0)\n")
        ck(b_last["iq_strip_q8p"] == 0 and b_last["active"] == 0, "multiple banners: last one selected")
        ck(parse_iq_strip_banner_text("no banner here") is None, "missing banner returns None")

        legacy = parse_iq_strip_banner_text("[Muse] IQ strip: iq_strip_q8p=1 (min_m=256, active=1, iq_mats=10, k23_mats=2)\n")
        ck(legacy["v2"] is None and legacy["p256"] is None and legacy["min_m"] == 256,
           "legacy 2AP banner without v2 yields None v2/p256 (fail-closed for 2AQ checks)")

        st_txt = (
            "[Muse] iq_strip_stats: dispatches=1140\n"
            "[Muse] iq_strip_stats: extra=1 dispatches=1203 other=9\n"
            "[Muse] iq_strip_stats: dispatches=0\n"
        )
        ck(parse_iq_strip_dispatches(st_txt) == [1140, 1203, 0], "iq_strip_stats dispatches list + lenient extra fields")

        with tempfile.TemporaryDirectory(prefix="muse_2aq_st_log_") as td:
            lp = Path(td) / "arm.log"
            lp.write_text(real_b + st_txt + "VRAM = 12.29 GiB\nVRAM = 12.31 GiB\n", encoding="utf-8")
            det = parse_log_details(lp)
            ck(det["vram_gib"] == 12.31 and det["banner_iq_strip"] == 1 and det["iq_strip_dispatches"] == 0
               and det["iq_strip_dispatches_all"] == [1140, 1203, 0] and det["stderr_faults"] == 0 and not det["oom"],
               "parse_log_details vram max, banner, final dispatches, clean faults")

        # ------------------------------------------------------------------
        # 3. ABBA pairing math, VRAM delta, rb_equal tolerance, token parity
        # ------------------------------------------------------------------
        s = abba_summary([100.0, 120.0, 130.0, 100.0])
        ck(s["mean0"] == 100.0 and s["mean1"] == 125.0 and s["ratio"] == 1.25 and s["speedup"] == 1.25
           and s["delta_pct"] == 25.0 and s["gain_pct"] == 25.0, "abba_summary exact 1.25x / +25%")
        s2 = abba_summary([665.098, 1300.0, 1310.0, 665.098])
        ck(math.isclose(s2["mean1"], 1305.0, abs_tol=1e-4) and s2["mean_b"] > s2["mean_a"] and s2["delta_pct"] > 0,
           "abba_summary non-integer prefill tok/s math")
        for bad_v in ([1.0, 2.0], [0.0, 1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0],
                      [float("nan"), 1.0, 1.0, 1.0], [float("inf"), 1.0, 1.0, 1.0]):
            try:
                abba_summary(bad_v)
                ck(False, f"bad ABBA {bad_v} must raise")
            except ValueError:
                ck(True, f"bad ABBA {bad_v} raises ValueError")

        vd0 = vram_delta(12.29, 12.29)
        ck(vd0["ok"] and vd0["delta_gib"] == 0.0 and vd0["delta_bytes"] == 0 and vd0["zero_extra_vram"],
           "vram_delta exact 0 B extra passes")
        ck(vd0["vram_resolution_gib"] == 0.01 and "10.74 MiB" in vd0["note"],
           "vram_delta reports 0.01 GiB (~10.74 MiB) log resolution and non-overclaiming note")
        ck(vram_delta(None, 12.29)["vram_resolution_gib"] == 0.01, "invalid vram_delta also carries resolution")
        ck(vram_delta(12.29, 12.29 + 0.0005)["ok"], "vram_delta within 1e-3 tolerance passes")
        ck(not vram_delta(12.29, 12.29 + 0.01)["ok"], "vram_delta +0.01 GiB extra fails")
        vd_neg = vram_delta(12.5, 12.4)
        ck(vd_neg["ok"] and vd_neg["delta_gib"] < 0 and vd_neg["delta_bytes"] < 0, "vram_delta negative delta ok")
        for bad_vram in (None, float("nan"), float("inf"), 0.0, -1.0):
            ck(not vram_delta(12.29, bad_vram)["ok"], f"vram_delta rejects invalid vram_b={bad_vram}")

        ja = {"P2048": _synthetic_job([5, 6, 7, 8], 4)}
        jb_eq = {"P2048": _synthetic_job([5, 6, 7, 8], 4)}
        jb_1 = {"P2048": _synthetic_job([5, 6, 7, 99], 4)}
        ck(check_rb_equal(ja, jb_eq)[0], "rb_equal identical A0/A1 passes at tol=0")
        ck(not check_rb_equal(ja, jb_1, tol_tokens=0)[0], "rb_equal 1-token diff fails at tol=0")
        ck(check_rb_equal(ja, jb_1, tol_tokens=1)[0], "rb_equal 1-token diff passes at tol_tokens=1")
        ck(not check_rb_equal(ja, {}, tol_tokens=10)[0], "rb_equal missing job fails closed")
        ck(check_token_parity(ja, jb_eq)[0], "check_token_parity positive")
        ck(not check_token_parity(ja, jb_1)[0], "check_token_parity negative")

        # ------------------------------------------------------------------
        # 4. Quality non-degeneracy / repetition / divergence logic
        # ------------------------------------------------------------------
        good_ids = [100 + (i * 37) % 211 for i in range(120)]
        good_txt = ("The implementation sorts the intervals by start time, then merges each overlapping interval "
                    "in linear time and returns a fresh list of validated bounds.")
        qg = check_output_quality(good_ids, good_txt, gen_limit=128)
        ck(qg["ok"] and qg["n_tokens"] == 120, "coherent diverse greedy output passes non-degeneracy")

        ck(not check_output_quality([], good_txt)["ok"], "empty gen_ids fails")
        ck(not check_output_quality(good_ids, "   ")["ok"], "empty/whitespace text fails")
        ck(not check_output_quality([1, 2, 3], "ok")["ok"], "trivial 3-token short output fails min_tokens/min_chars")

        q_rep = "\ufffd" * 5 + " replacement characters appeared in the output stream"
        ck(not check_output_quality(good_ids, q_rep)["ok"], "U+FFFD replacement spam fails")
        q_nan = "nan NaN nan nan nan computed values in tensor output"
        ck(not check_output_quality(good_ids, q_nan)["ok"], "NaN spam fails")

        loop_ids = [777] * 80
        q_loop = check_output_quality(loop_ids, " ".join(["loop"] * 80))
        ck(not q_loop["ok"] and q_loop["max_token_run"] == 80, "single-token repetition loop caught by max_run")

        # Concentration without long consecutive run: pattern of 3x token A + 1x token B.
        conc_ids = ([11, 11, 11, 12] * 25)
        q_conc = check_output_quality(conc_ids, "alpha alpha beta gamma delta epsilon zeta eta theta iota kappa")
        ck(q_conc["max_token_run"] == 3 and q_conc["top_token_share"] == 0.75 and not q_conc["ok"],
           "high token concentration (no long consecutive run) caught")

        # Alternating [A, B, A, B] has max_run=2 and top_share=0.5 but collapsed bigram diversity.
        alt_ids = [11, 12] * 50
        q_alt = check_output_quality(alt_ids, "alternating alpha beta gamma delta epsilon zeta eta theta iota")
        ck(q_alt["max_token_run"] == 1 and q_alt["distinct_2"] < 0.05 and not q_alt["ok"],
           "bigram collapse caught independently of max_run and top_share")

        job_a = _synthetic_job(good_ids, 128)
        job_b_same = _synthetic_job(good_ids, 128)
        cmp_same = compare_quality_outputs(job_a, good_txt, job_b_same, good_txt)
        ck(cmp_same["pass"] and not cmp_same["diverged"] and cmp_same["warning"] is None
           and cmp_same["prefix_agreement"] == 1.0 and cmp_same["jaccard"] == 1.0, "identical quality pair")

        diverged_ids = [t + 3 if i >= 20 else t for i, t in enumerate(good_ids)]
        diverged_txt = ("We sort intervals first, and then walk through them once to combine overlaps, which gives "
                        "an O(n log n) time bound overall with clear validation for empty inputs.")
        job_b_div = _synthetic_job(diverged_ids, 128)
        cmp_div = compare_quality_outputs(job_a, good_txt, job_b_div, diverged_txt)
        ck(cmp_div["pass"] and cmp_div["diverged"] and cmp_div["warning"] is not None
           and 0 < cmp_div["prefix_agreement"] < 1.0 and cmp_div["common_prefix_tokens"] == 20,
           "minor greedy divergence passes quality gate and emits warning + prefix agreement")

        bad_b_ids = [999] * 120
        job_b_bad = _synthetic_job(bad_b_ids, 128)
        cmp_bad = compare_quality_outputs(job_a, good_txt, job_b_bad, "loop " * 120)
        ck(not cmp_bad["pass"] and not cmp_bad["non_degenerate_v2_1"] and cmp_bad["pass"] is False,
           "degenerate V2=1 output fails quality gate even when divergence alone is allowed")

        # Early-EOS policy in evaluate_arm_gate for quality jobs.
        q_eos_row = _synthetic_row({"code": _synthetic_job(good_ids[:64], 128, eos=True)}, banner_iq={"active": 1}, dispatches=10)
        ck(evaluate_arm_gate(q_eos_row, expected_banner={"active": 1}, expected_dispatches="positive",
                             allow_early_eos_jobs={"code", "math", "prose"})[0],
           "quality natural EOS before 128 allowed via allow_early_eos_jobs")
        q_short_noeos = _synthetic_row({"code": _synthetic_job(good_ids[:64], 128, eos=False)},
                                       banner_iq={"active": 1}, dispatches=10)
        ck(not evaluate_arm_gate(q_short_noeos, allow_early_eos_jobs={"code"})[0],
           "quality short output without EOS rejected")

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
        g_row = _synthetic_row(golden_jobs, vram=20.81, banner_iq={"active": 0, "v2": 1}, dispatches=0)
        g_ok, g_errs = evaluate_arm_gate(g_row, expected_banner={"active": 0}, expected_dispatches="zero",
                                         allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS))
        ck(g_ok and compare_golden_shas(golden_jobs, exp_q5, GOLDEN_KEYS)[0],
           f"P4096_prose natural early EOS passes golden gate with golden sha12 (errs={g_errs})")
        ck(compare_golden_shas(golden_jobs, exp_q5, GOLDEN_KEYS)[1]["match"]["P4096_prose"] == "e3e04cea2f5e",
           "P4096_prose e3e04cea2f5e sha12 matched")

        for other_k in ("code", "math", "prose", "P2048_prose"):
            lim = 256 if other_k in ("code", "math", "prose") else 4
            bad_jobs = dict(golden_jobs)
            bad_jobs[other_k] = _synthetic_job([11, 12], lim, eos=True, sha12_override=exp_q5[other_k])
            bad_row = {**g_row, "jobs": bad_jobs}
            ck(not evaluate_arm_gate(bad_row, allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS))[0],
               f"unexpected short generation/EOS on {other_k} still fails gate")

        p4096_noeos = _synthetic_job([11, 12], 4, eos=False, sha12_override=exp_q5["P4096_prose"])
        ck(not evaluate_arm_gate({**g_row, "jobs": {**golden_jobs, "P4096_prose": p4096_noeos}},
                                 allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS))[0],
           "P4096_prose short generation without eos=True fails")
        p4096_over = _synthetic_job([11, 12, 13, 14, 15, 16], 4, eos=True, sha12_override=exp_q5["P4096_prose"])
        ck(not evaluate_arm_gate({**g_row, "jobs": {**golden_jobs, "P4096_prose": p4096_over}},
                                 allow_early_eos_jobs=set(GOLDEN_EARLY_EOS_JOBS))[0],
           "P4096_prose n_gen > gen_limit fails even on early-EOS allowlist")

        ck(not compare_golden_shas({"code": {"sha12": "abcabcabcabd"}}, {"code": "abcabcabcabc"}, ("code",))[0],
           "golden sha12 mismatch fails compare_golden_shas")
        ck(not compare_golden_shas({}, {"code": "abcabcabcabc"}, ("code",))[0],
           "missing golden job fails compare_golden_shas")

        base_row = _synthetic_row({"code": _synthetic_job([10, 11, 12, 13], 4)}, vram=22.5,
                                  banner_iq={"iq_strip_q8p": 1, "v2": 1, "p256": 1, "q2k": 1, "active": 1},
                                  dispatches=5)
        ck(evaluate_arm_gate(base_row, expected_banner={"v2": 1, "p256": 1, "q2k": 1}, expected_dispatches="positive")[0],
           "clean v2=1 arm gate passes")
        for patch in ({"rc": 1}, {"new_faults": 1}, {"stderr_faults": 1}, {"journal_faults": 1},
                      {"vram_gib": 30.11}, {"vram_gib": None}, {"vram_gib": 0}, {"oom": True},
                      {"timed_out": True}, {"forced_termination": True}, {"error": "boom"},
                      {"banner_iq": None}, {"banner_iq": {"v2": 0, "p256": 0, "q2k": 0}}):
            ck(not evaluate_arm_gate({**base_row, **patch},
                                     expected_banner={"v2": 1, "p256": 1}, expected_dispatches="positive")[0],
               f"arm gate rejects {patch}")
        ck(evaluate_arm_gate({**base_row, "vram_gib": 30.1})[0], "vram boundary 30.1 allowed")
        for fk in ("new_faults", "stderr_faults"):
            r_miss = {k: v for k, v in base_row.items() if k != fk}
            ck(not evaluate_arm_gate(r_miss)[0], f"missing {fk} fails closed")
        ck(not evaluate_arm_gate({**base_row, "iq_strip_dispatches": 0}, expected_dispatches="positive")[0],
           "expected_dispatches='positive' rejects 0")
        ck(evaluate_arm_gate({**base_row, "iq_strip_dispatches": 0, "iq_strip_dispatches_all": [0]}, expected_dispatches="zero")[0],
           "expected_dispatches='zero' accepts 0")
        ck(not evaluate_arm_gate({**base_row, "iq_strip_dispatches": 3}, expected_dispatches="zero")[0],
           "expected_dispatches='zero' rejects 3")
        ck(not evaluate_arm_gate({**base_row, "iq_strip_dispatches": None}, expected_dispatches="zero")[0],
           "missing stats fails closed for expected_dispatches='zero'")
        ck(not evaluate_arm_gate({**base_row, "iq_strip_dispatches": None}, expected_dispatches="positive")[0],
           "missing stats fails closed for expected_dispatches='positive'")
        ck(evaluate_arm_gate({**base_row, "iq_strip_dispatches": 42}, expected_dispatches=42)[0],
           "integer expected_dispatches exact match")
        ck(not evaluate_arm_gate({**base_row, "iq_strip_dispatches": 41}, expected_dispatches=42)[0],
           "integer expected_dispatches mismatch")

        # Per-job iq_strip_stats record coverage (one matching positive record per completed job).
        q3_jobs = {k: _synthetic_job([10, 11, 12, 13], 4) for k in QUALITY_PROMPT_KEYS}
        q3_base = _synthetic_row(q3_jobs, banner_iq={"min_m": 256}, dispatches=30)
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

        # Wave-2AQ binary marker preflight helpers (CPU byte buffers only).
        ck(binary_wave2aq_marker_errors(b" ".join(WAVE2AQ_BINARY_MARKERS)) == [],
           "Wave-2AQ marker set passes binary_wave2aq_marker_errors")
        w2ap_only = b"B70_MUSE_IQ_STRIP_Q8P IQ strip: iq_strip_q8p="
        ck(len(binary_wave2aq_marker_errors(w2ap_only)) >= 2,
           "Wave-2AP-only binary strings fail binary_wave2aq_marker_errors")

        # Gumbel banner gate used on golden DF2 arm.
        g_g = {**base_row, "banner_gumbel": "on", "banner_gumbel_env": 1}
        ck(evaluate_arm_gate(g_g, expected_gumbel_flag="1")[0], "expected_gumbel_flag=1 matches on/env=1")
        ck(not evaluate_arm_gate(g_g, expected_gumbel_flag="0")[0], "expected_gumbel_flag=0 rejects on banner")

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
        ck(len(count_fault_lines(fault_txt)) == 9, f"all 9 fault lines counted (got {len(count_fault_lines(fault_txt))})")
        ck(combine_fault_totals(0, 0, True) == (0, True), "combine_fault_totals clean -> (0, True)")
        ck(combine_fault_totals(0, 1, True) == (1, False), "stderr-only fault -> total != 0 and fail")
        ck(combine_fault_totals(2, 1, True) == (3, False), "journal + stderr faults summed -> (3, False)")
        t_f, ok_f = combine_fault_totals(0, 0, False)
        ck(t_f != 0 and not ok_f, "failed journalctl query never reports 0 or clean")

        # ------------------------------------------------------------------
        # 7. B70_PROF bucket table parsing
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
        ck("submit_host" not in prof["buckets"] and len(prof["buckets"]) == 4,
           "host sub-table rows excluded from device buckets")
        ck(prof["buckets"]["gate_up"]["ms_per_step"] == 40.5 and prof["buckets"]["gate_up"]["launches_per_step"] == 104.0
           and prof["buckets"]["gate_up"]["launches"] == 832, "gate_up ms/step, lnch/stp and total launches computed")
        psum = summarize_prof_buckets(prof)
        ck(psum["down"]["ms_per_step"] == 30.25 and psum["qkv_gate"]["ms_per_step"] == 22.125
           and psum["wo"]["ms_per_step"] == 10.0 and psum["wo"]["launches_per_step"] == 52.0,
           "summarize_prof_buckets extracts all 4 target buckets")
        p_dec = parse_prof_report(prof_fixture, "muse_decode")
        ck(p_dec["found"] and p_dec["buckets"]["gate_up"]["ms_per_step"] == 5.0
           and parse_prof_report("nothing", "muse_prefill")["found"] is False, "tag filtering in parse_prof_report")
        p_miss = summarize_prof_buckets(prof, ("gate_up", "missing_bucket"))
        ck(p_miss["gate_up"] is not None and p_miss["missing_bucket"] is None,
           "missing bucket summarized as None without raising")

        pf_line = parse_prefill_line(
            "noise line\nPREFILL 100 tok in 50.00 ms (2000.0 tok/s)\n"
            "PREFILL 2461 tok in 2000.00 ms (1230.5 tok/s)\n")
        ck(pf_line == {"n": 2461, "ms": 2000.0, "tok_s": 1230.5}, "parse_prefill_line picks last PREFILL line")
        ck(parse_prefill_line("no prefill") is None, "missing PREFILL line returns None")
        dec_parsed = parse_decode_line(
            "DECODE  4 tok in 10.00 ms (300.00 tok/s) [kv=f16]\n"
            "DECODE  1 tok in 5.00 ms (0.00 tok/s) [kv=f16, tp=1]\n")
        ck(dec_parsed == {"n": 1, "ms": 5.0, "tok_s": 0.0}, "parse_decode_line parses real DECODE line (incl. gen=1 0.00 tok/s)")
        ck(parse_decode_line("no decode") is None, "missing DECODE line returns None")
        ck(parse_tokens_line("TOKENS 1,2,3\nTEXT ignored\nTOKENS 424242\n") == [424242],
           "parse_tokens_line returns real last TOKENS id list")
        ck(parse_tokens_line("TOKENS \n") is None and parse_tokens_line("none") is None,
           "empty or missing TOKENS returns None (never synthesized)")

        # ------------------------------------------------------------------
        # 8. Overall exit code logic (compute_overall_pass) and main() exit codes
        # ------------------------------------------------------------------
        ok_secs = {s: {"pass": True} for s in ALL_SECTIONS}
        ck(compute_overall_pass(ok_secs, list(ALL_SECTIONS), 0, True, True, None), "all sections pass + 0 faults -> True")
        ck(not compute_overall_pass(ok_secs, list(ALL_SECTIONS), 1, True, True, None), "1 new GPU fault -> overall False")
        ck(not compute_overall_pass(ok_secs, list(ALL_SECTIONS), -1, False, True, None), "-1/unknown faults -> overall False")
        ck(not compute_overall_pass(ok_secs, list(ALL_SECTIONS), None, True, True, None), "None faults -> overall False")
        ck(not compute_overall_pass(ok_secs, list(ALL_SECTIONS), True, True, True, None), "bool True faults != int 0 -> False")
        ck(not compute_overall_pass({**ok_secs, "golden": {"pass": False}}, list(ALL_SECTIONS), 0, True, True, None),
           "one failing section -> overall False")
        ck(not compute_overall_pass({k: v for k, v in ok_secs.items() if k != "quality"}, list(ALL_SECTIONS), 0, True, True, None),
           "missing requested section -> overall False")
        ck(compute_overall_pass({"golden": {"pass": True}}, ["golden"], 0, True, True, None),
           "subset of requested sections evaluated on its own")
        ck(not compute_overall_pass({"golden": {"pass": True}, "extra": {"pass": True}}, ["golden"], 0, True, True, None),
           "extra unrequested section keys not accepted by strict receipt count")
        ck(not compute_overall_pass(ok_secs, [], 0, True, True, None), "empty requested sections never pass")
        ck(not compute_overall_pass(ok_secs, list(ALL_SECTIONS), 0, True, False, None), "postflight binary mismatch fails")
        ck(not compute_overall_pass(ok_secs, list(ALL_SECTIONS), 0, True, True, "abort"), "abort reason fails overall pass")

        # End-to-end main() with fully mocked preflight/journal/runners verifies exit 0 vs 1 without GPU.
        orig_cursor_fn = bms.journal_cursor
        orig_idle = bms.check_idle
        orig_health = bms.check_health
        try:
            bms.journal_cursor = lambda: "fake-cursor"  # type: ignore[assignment]
            bms.check_idle = lambda: None  # type: ignore[assignment]
            bms.check_health = lambda cur: None  # type: ignore[assignment]
            g_ns["journal_faults_since_or_raise"] = lambda cur: []

            with tempfile.TemporaryDirectory(prefix="muse_2aq_main_st_") as td:
                fake_bin = Path(td) / "b70_engine"
                fake_bin.write_bytes(b"fake-b70-engine " + b" ".join(WAVE2AQ_BINARY_MARKERS))
                old_bin = Path(td) / "b70_engine_2ap"
                old_bin.write_bytes(w2ap_only)
                try:
                    check_wave2aq_binary(old_bin)
                    ck(False, "check_wave2aq_binary must reject Wave-2AP-only binary")
                except RuntimeError as exc:
                    ck("not a Wave-2AQ" in str(exc), "check_wave2aq_binary raises clear Wave-2AP error")
                check_wave2aq_binary(fake_bin)
                ck(True, "check_wave2aq_binary accepts binary containing Wave-2AQ markers")
                try:
                    main(["--binary", str(old_bin), "--out-dir", str(Path(td) / "should_not_exist")])
                    ck(False, "live main() must reject old Wave-2AP binary at preflight")
                except RuntimeError:
                    ck(not (Path(td) / "should_not_exist").exists(),
                       "live main() rejects old binary before journal/GPU/run-dir work")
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
                            rc_pass = main(["--sections", "iq_prefill,golden", *common_args])
                            ck(rc_pass == 0, f"main() returns 0 when all requested sections pass and faults==0 (got {rc_pass})")

                            g_ns["run_golden_section"] = lambda a, ld: {"pass": False}
                            rc_fail_sec = main(["--sections", "iq_prefill,golden", *common_args])
                            ck(rc_fail_sec == 1, "main() returns 1 when a requested section fails")

                            g_ns["run_golden_section"] = lambda a, ld: {"pass": True}
                            g_ns["journal_faults_since_or_raise"] = lambda cur: ["xe: Fault response: -EFAULT"]
                            rc_fault = main(["--sections", "iq_prefill,golden", *common_args])
                            ck(rc_fault == 1, "main() returns 1 when journal delta has a fault even if sections pass")

                            g_ns["journal_faults_since_or_raise"] = orig_jf_main
                            def _raising_runner(a: Any, ld: Any) -> dict[str, Any]:
                                raise CampaignAbortError("simulated worker timeout")
                            g_ns["run_iq_prefill_section"] = _raising_runner
                            rc_abort = main(["--sections", "iq_prefill,golden", *common_args])
                            ck(rc_abort == 1, "main() returns 1 on CampaignAbortError")

                            def _stderr_fault_runner(a: Any, ld: Any) -> dict[str, Any]:
                                _FAULT_STATS["stderr_faults"] += 2
                                return {"pass": True}
                            g_ns["run_iq_prefill_section"] = _stderr_fault_runner
                            rc_sf = main(["--sections", "iq_prefill,golden", *common_args])
                            ck(rc_sf == 1, "main() returns 1 on stderr-only faults (TOTAL_NEW_GPU_FAULTS=2)")

                            # GPU-fault abort with postflight journal read showing 0 still preserves latched
                            # journal/stderr counts and never double-counts already-tallied stderr faults.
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
                               and newest_rec["stderr_faults"] == 3 and newest_rec["pass"] is False,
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
            g_ns["journal_faults_since_or_raise"] = orig_jf_since

        # ------------------------------------------------------------------
        # 9. Environment sanitization
        # ------------------------------------------------------------------
        try:
            for k in SANITIZED_ENV_KEYS:
                os.environ[k] = "7"
            os.environ["B70_MUSE_SOME_UNLISTED_KNOB"] = "1"
            os.environ["ZE_AFFINITY_MASK"] = "3"
            os.environ["B70_PREFILL_CHUNK"] = "128"
            env = make_clean_env({"B70_MUSE_IQ_STRIP_V2": "1", "ZE_AFFINITY_MASK": "5", "B70_PROF": "1"})
            ck("B70_PREFILL_CHUNK" not in env and "B70_PREFILL_CHUNK" not in make_clean_env({"B70_PREFILL_CHUNK": "64"}),
               "B70_PREFILL_CHUNK stripped from inherited env and env_extra in make_clean_env")
            ck("B70_MUSE_SOME_UNLISTED_KNOB" not in env and "B70_MUSE_IQ_STRIP_Q8P" not in env
               and "B70_MUSE_IQ_STRIP_P32" not in env, "inherited B70_MUSE_* overrides stripped by make_clean_env")
            ck(env["B70_MUSE_IQ_STRIP_V2"] == "1" and env["B70_PROF"] == "1", "explicit arm env_extra applied")
            ck(env["ZE_AFFINITY_MASK"] == "0" and env["B70_PROMPT_LOOKUP"] == "0", "single-card ZE_AFFINITY_MASK forced 0")
            env_no_prof = make_clean_env()
            ck(env_no_prof["B70_PROF"] == "0", "B70_PROF defaults to 0 for non-prof serve arms")
        finally:
            os.environ.clear()
            os.environ.update(saved_env)

        # @@READY config validation.
        ck(validate_ready_config("@@READY mode=balanced mtp=0 spec=none kv=f16", "balanced", False, ["--temp", "0"]) == [],
           "plain non-draft @@READY accepted")
        ck(bool(validate_ready_config("@@READY mode=lossless mtp=0 spec=none", "balanced", False, ["--temp", "0"])),
           "mode mismatch in @@READY rejected")
        ck(bool(validate_ready_config("@@READY mode=balanced mtp=6 spec=none", "balanced", False, [])), "mtp>0 without draft rejected")

        # ------------------------------------------------------------------
        # 10. Orchestration tests with mocked arm runners (pure Python)
        # ------------------------------------------------------------------
        def _fake_banner_for_env(env_extra: dict[str, str]) -> dict[str, Any]:
            q8p = int(env_extra.get("B70_MUSE_IQ_STRIP_Q8P", "1"))
            v2 = int(env_extra.get("B70_MUSE_IQ_STRIP_V2", "1"))
            p32_flag = env_extra.get("B70_MUSE_IQ_STRIP_P32", "0") == "1"
            p256 = 1 if (v2 == 1 and not p32_flag) else 0
            q2k = 1 if (v2 == 1 and not p32_flag) else 0
            return {"iq_strip_q8p": q8p, "v2": v2, "p256": p256, "q2k": q2k, "min_m": 256, "active": q8p}

        def _run_fake_iq_serve(kw: dict[str, Any]) -> dict[str, Any]:
            ee = kw["env_extra"]
            q8p = int(ee.get("B70_MUSE_IQ_STRIP_Q8P", "1"))
            v2 = int(ee.get("B70_MUSE_IQ_STRIP_V2", "1"))
            p32_flag = ee.get("B70_MUSE_IQ_STRIP_P32", "0") == "1"
            label = Path(kw["log_path"]).name
            tps_map = {"A0": 1000.0, "B0": 1200.0, "B1": 1220.0, "A1": 1010.0}
            tps = 1150.0
            for lab, val in tps_map.items():
                if f"_{lab}_" in label:
                    tps = val
            if "P32_ONLY" in label:
                tps = 1110.0
            disp = (0 if q8p == 0 else (1140 if (v2 == 1 and not p32_flag) else 1000))
            jobs = {}
            for name, ids, gn in kw["jobs"]:
                gen = [42 + i for i in range(gn)]
                jobs[name] = _synthetic_job(gen, gn, prefill_tok_s=tps)
            row = _synthetic_row(jobs, vram=12.29, banner_iq=_fake_banner_for_env(ee), dispatches=disp)
            row["jobs"][list(jobs)[0]]["prefill_tok_s"] = tps
            ok, errs = evaluate_arm_gate(
                row, expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"),
                allow_early_eos_jobs=kw.get("allow_early_eos_jobs"),
                expected_dispatch_records=kw.get("expected_dispatch_records"))
            row["gate_ok"], row["gate_errors"] = ok, errs
            return row

        def _fake_prof_ok(**kw: Any) -> dict[str, Any]:
            ee = kw.get("env_extra", {})
            return {
                "gate_ok": True, "gate_errors": [], "prefill": {"n": len(kw["prompt_ids"]), "ms": 2000.0, "tok_s": 1230.5},
                "prof_found": True, "prof": {"steps": 8}, "banner_iq": _fake_banner_for_env(ee),
                "prof_buckets": {b: {"ms_per_step": 1.0, "launches_per_step": 1.0, "launches": 8, "gbps": 100.0}
                                 for b in PROF_BUCKETS_OF_INTEREST},
            }

        orig_run_serve = g_ns["run_serve_arm"]
        orig_run_prof = g_ns["run_oneshot_prof_arm"]
        orig_tokenize_jobs = g_ns["tokenize_jobs_prompts"]
        orig_long_ids = g_ns["long_prompt_ids"]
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
            with tempfile.TemporaryDirectory(prefix="muse_2aq_orch_") as td, contextlib.redirect_stdout(io.StringIO()):
                ld = Path(td)
                # (a) iq_prefill happy path
                r_iq = run_iq_prefill_section(fake_models_args, ld)
                ck(r_iq["pass"] and r_iq["summary"]["mean_a"] == 1005.0 and r_iq["summary"]["mean_b"] == 1210.0,
                   "iq_prefill orchestration mean0/mean1 computed from A0,B0,B1,A1")
                ck(r_iq["pass"] and r_iq["speed_gate_mean_b_gt_a"] and math.isclose(r_iq["speedup"], 1210.0 / 1005.0, rel_tol=1e-5)
                   and r_iq["gain_pct"] > 20.0, "iq_prefill speedup & gain_pct reported")
                ck(r_iq["vram_check"]["ok"] and r_iq["vram_check"]["delta_bytes"] == 0 and r_iq["rb_equal"]
                   and r_iq["dispatches"]["increased_in_b"] and r_iq["p32_only"]["pass"], "iq_prefill vram/disp/rb/P32 gates")
                ck(len(r_iq["prof_2461"]) == 2 and r_iq["prof_2461"]["v2_1"]["prefill_tok_s"] == 1230.5,
                   "iq_prefill B70_PROF 2461-tok arms included")
                ck("min_m" in (r_iq["runs"][0]["banner_iq"] or {}), "iq_prefill synthetic banners include min_m")

                # (a5) b_rep_ok=False (B0 != B1 tokens) fails iq_prefill pass verdict.
                def _b1_diverges(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    if "_B1_" in kw["log_path"].name:
                        j = r["jobs"]["P2048"]
                        new_ids = list(j["gen_ids"][:-1]) + [j["gen_ids"][-1] + 999]
                        r["jobs"]["P2048"] = _synthetic_job(new_ids, len(new_ids), prefill_tok_s=1220.0)
                    return r
                g_ns["run_serve_arm"] = _b1_diverges
                r_iq_brep = run_iq_prefill_section(fake_models_args, ld)
                ck(not r_iq_brep["pass"] and not r_iq_brep["b0_eq_b1"] and r_iq_brep["speed_gate_mean_b_gt_a"],
                   "iq_prefill b_rep_ok == False fails section pass even when speed gate passes")

                # (a6) P32_ONLY token mismatch vs A fails iq_prefill.
                def _p32_differs(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    if "P32_ONLY" in kw["log_path"].name:
                        gn = r["jobs"]["P2048"]["gen_limit"]
                        r["jobs"]["P2048"] = _synthetic_job([777 + i for i in range(gn)], gn, prefill_tok_s=1110.0)
                    return r
                g_ns["run_serve_arm"] = _p32_differs
                r_iq_p32 = run_iq_prefill_section(fake_models_args, ld)
                ck(not r_iq_p32["pass"] and not r_iq_p32["p32_only"]["pass"]
                   and r_iq_p32["p32_only"]["token_parity_vs_a"] is False,
                   "P32_ONLY output mismatch vs A fails p32_only and section pass")

                # (a7) Missing output fallback summary still has mean_a/mean_b (no KeyError).
                def _zero_pf(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    r["jobs"]["P2048"]["prefill_tok_s"] = 0.0
                    return r
                g_ns["run_serve_arm"] = _zero_pf
                r_iq_zero = run_iq_prefill_section(fake_models_args, ld)
                ck(not r_iq_zero["pass"] and "mean_a" in r_iq_zero["summary"] and "mean_b" in r_iq_zero["summary"]
                   and r_iq_zero["summary"]["mean_a"] is None and r_iq_zero["summary"]["mean_b"] is None,
                   "iq_prefill missing/zero prefill fallback dict includes mean_a/mean_b=None")

                # (a8) prof['found'] == False (gate_ok False from one-shot) fails iq_prefill.
                def _prof_not_found(**kw: Any) -> dict[str, Any]:
                    p = _fake_prof_ok(**kw)
                    p["gate_ok"] = False
                    p["prof_found"] = False
                    p["prof"] = {"found": False}
                    return p
                g_ns["run_serve_arm"] = lambda **kw: _run_fake_iq_serve(kw)
                g_ns["run_oneshot_prof_arm"] = _prof_not_found
                ck(not run_iq_prefill_section(fake_models_args, ld)["pass"],
                   "iq_prefill fails section pass when one-shot prof gate fails (prof found False)")
                g_ns["run_oneshot_prof_arm"] = _fake_prof_ok

                # (a2) B slower -> section fails.
                def _slow_b(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    if "_B0_" in kw["log_path"].name or "_B1_" in kw["log_path"].name:
                        r["jobs"]["P2048"]["prefill_tok_s"] = 800.0
                    return r
                g_ns["run_serve_arm"] = _slow_b
                r_iq_slow = run_iq_prefill_section(fake_models_args, ld)
                ck(not r_iq_slow["pass"] and not r_iq_slow["speed_gate_mean_b_gt_a"],
                   "iq_prefill fails when mean(B) <= mean(A)")

                # (a3) extra VRAM in B -> section fails.
                def _vram_b(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    if "_B0_" in kw["log_path"].name or "_B1_" in kw["log_path"].name:
                        r["vram_gib"] = 12.79
                    return r
                g_ns["run_serve_arm"] = _vram_b
                r_iq_vram = run_iq_prefill_section(fake_models_args, ld)
                ck(not r_iq_vram["pass"] and not r_iq_vram["vram_check"]["ok"],
                   "iq_prefill fails on nonzero extra VRAM in B")

                # (a4) dispatches not increased in B -> section fails.
                def _flat_disp(**kw: Any) -> dict[str, Any]:
                    r = _run_fake_iq_serve(kw)
                    r["iq_strip_dispatches"] = 1000
                    return r
                g_ns["run_serve_arm"] = _flat_disp
                r_iq_disp = run_iq_prefill_section(fake_models_args, ld)
                ck(not r_iq_disp["pass"] and not r_iq_disp["dispatches"]["increased_in_b"],
                   "iq_prefill fails when B dispatches do not exceed A (Q2_K missing)")

                # (b) quality section: divergence allowed, degeneracy fails.
                decode_map: dict[str, str] = {}
                def _fake_serve_quality(**kw: Any) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    v2 = int(ee.get("B70_MUSE_IQ_STRIP_V2", "1"))
                    jobs = {}
                    for idx, (name, _ids, gn) in enumerate(kw["jobs"]):
                        ids = [(1000 + idx * 100 + (i if v2 == 0 else i // 2)) for i in range(gn)]
                        jobs[name] = _synthetic_job(ids, gn)
                    row = _synthetic_row(jobs, banner_iq=_fake_banner_for_env(ee), dispatches=500)
                    row["iq_strip_dispatches_all"] = [500] * len(jobs)
                    row["gate_ok"], row["gate_errors"] = evaluate_arm_gate(
                        row, expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"),
                        allow_early_eos_jobs=kw.get("allow_early_eos_jobs"),
                        expected_dispatch_records=kw.get("expected_dispatch_records"))
                    return row

                g_ns["run_serve_arm"] = _fake_serve_quality
                g_ns["long_prompt_ids"] = lambda b, m, kind, min_tokens=300: list(long_stub[kind])
                bms.decode_tokens = lambda b, m, ids, env, eos=False: (  # type: ignore[assignment]
                    "Clean coherent explanation of intervals and arithmetic steps with examples."
                )
                r_q = run_quality_section(fake_models_args, ld)
                ck(r_q["pass"] and len(r_q["warnings"]) == 3 and all(v["diverged"] for v in r_q["per_prompt"].values()),
                   "quality section passes with 3 divergence warnings when outputs non-degenerate")
                ck(all(len(j["text"]) > 0 and len(j["sha256"]) == 64 and len(j["text_sha256"]) == 64
                       for j in r_q["runs"]["v2_1"]["jobs"].values()),
                   "quality section records raw text, gen_tokens and SHA-256 hashes")

                def _degen_decode(b: str, m: str, ids: list[int], env: dict[str, str], eos: bool = False) -> str:
                    # Degenerate only when ids look like the V2=1 pattern (i // 2 encoding yields dup pairs? use marker).
                    return decode_map.get("override", "Clean coherent explanation of intervals and arithmetic steps.")
                decode_map.clear()
                bms.decode_tokens = _degen_decode  # type: ignore[assignment]
                # Force degenerate text on ALL outputs via override -> section must fail.
                decode_map["override"] = "\ufffd" * 10
                r_q_bad = run_quality_section(fake_models_args, ld)
                ck(not r_q_bad["pass"], "quality section fails when outputs contain replacement-char spam")
                bms.decode_tokens = lambda b, m, ids, env, eos=False: (  # type: ignore[assignment]
                    "Clean coherent explanation of intervals and arithmetic steps with examples."
                )

                # quality per-job dispatch coverage: 1 total record for 3 jobs must fail the section.
                def _quality_one_record(**kw: Any) -> dict[str, Any]:
                    r = _fake_serve_quality(**kw)
                    r["iq_strip_dispatches_all"] = [500]
                    r["gate_ok"], r["gate_errors"] = evaluate_arm_gate(
                        r, expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"),
                        allow_early_eos_jobs=kw.get("allow_early_eos_jobs"),
                        expected_dispatch_records=kw.get("expected_dispatch_records"))
                    return r
                g_ns["run_serve_arm"] = _quality_one_record
                r_q_1rec = run_quality_section(fake_models_args, ld)
                ck(not r_q_1rec["pass"] and not r_q_1rec["runs"]["v2_1"]["gate_ok"],
                   "quality fails when only 1 iq_strip_stats record is emitted for 3 completed jobs")
                # min_m banner mismatch also fails quality gate (expected_banner carries min_m=256).
                def _quality_bad_minm(**kw: Any) -> dict[str, Any]:
                    r = _fake_serve_quality(**kw)
                    r["banner_iq"] = {**r["banner_iq"], "min_m": 128}
                    r["gate_ok"], r["gate_errors"] = evaluate_arm_gate(
                        r, expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"),
                        allow_early_eos_jobs=kw.get("allow_early_eos_jobs"),
                        expected_dispatch_records=kw.get("expected_dispatch_records"))
                    return r
                g_ns["run_serve_arm"] = _quality_bad_minm
                ck(not run_quality_section(fake_models_args, ld)["pass"], "quality rejects min_m != 256 banner")

                # (c) ll_parity: exact match + active=0 + dispatches=0.
                def _fake_ll_serve(kw: dict[str, Any], mutate: str | None = None) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    v2 = int(ee.get("B70_MUSE_IQ_STRIP_V2", "1"))
                    jobs = {}
                    for name, _ids, gn in kw["jobs"]:
                        ids = list(range(700, 700 + gn)) if not (mutate == "sha" and v2 == 1) else list(range(900, 900 + gn))
                        jobs[name] = _synthetic_job(ids, gn)
                    bi = _fake_banner_for_env(ee)
                    bi["active"] = 0  # Lossless excludes iq_strip in real engine
                    if mutate == "active":
                        bi["active"] = 1
                    row = _synthetic_row(jobs, banner_iq=bi, dispatches=(5 if mutate == "disp" else 0))
                    row["gate_ok"], row["gate_errors"] = evaluate_arm_gate(
                        row, expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"))
                    return row

                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw)
                r_ll = run_ll_parity_section(fake_models_args, ld)
                ck(r_ll["pass"] and r_ll["sha256_exact_match"] and r_ll["active_values"] == [0, 0]
                   and r_ll["dispatches_values"] == [0, 0], "ll_parity exact match + active=0 + disp=0 passes")
                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw, mutate="sha")
                ck(not run_ll_parity_section(fake_models_args, ld)["pass"], "ll_parity fails on 1 SHA difference")
                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw, mutate="active")
                ck(not run_ll_parity_section(fake_models_args, ld)["pass"], "ll_parity fails when active=1 in lossless")
                g_ns["run_serve_arm"] = lambda **kw: _fake_ll_serve(kw, mutate="disp")
                ck(not run_ll_parity_section(fake_models_args, ld)["pass"], "ll_parity fails when dispatches>0 in lossless")

                # (d) golden section with mocked runner matching golden SHAs and P4096_prose early EOS.
                def _fake_golden_serve2(kw: dict[str, Any], bad_code: bool = False) -> dict[str, Any]:
                    draft = kw.get("draft")
                    qkey = "UD-Q5_K_XL" if "q5" in str(kw["model"]) else "UD-Q4_K_XL"
                    if draft is not None:
                        ids = [100 + i for i in range(128)]
                        jobs = {"math": _synthetic_job(ids, 128, sha12_override=EXPECTED_GOLDEN[qkey]["df2_ll_math_g128"])}
                    else:
                        jobs = {}
                        for name, _ids, gn in kw["jobs"]:
                            eos = name == "P4096_prose"
                            ids = [1111, 2222] if eos else [100 + i for i in range(gn)]
                            jobs[name] = _synthetic_job(ids, gn, eos=eos, sha12_override=EXPECTED_GOLDEN[qkey][name])
                        if bad_code:
                            jobs["code"] = _synthetic_job([100 + i for i in range(256)], 256, sha12_override="000000000000")
                    row = _synthetic_row(jobs, vram=22.63, banner_iq={"active": 0, "iq_strip_q8p": 1, "v2": 1}, dispatches=0)
                    if draft is not None:
                        row["banner_gumbel"] = "on"
                        row["banner_gumbel_env"] = 1
                    row["gate_ok"], row["gate_errors"] = evaluate_arm_gate(
                        row, expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"),
                        allow_early_eos_jobs=kw.get("allow_early_eos_jobs"),
                        expected_gumbel_flag=kw.get("expected_gumbel_flag"))
                    return row

                g_ns["run_serve_arm"] = lambda **kw: _fake_golden_serve2(kw)
                r_g = run_golden_section(fake_models_args, ld)
                ck(r_g["pass"] and r_g["models"]["UD-Q5_K_XL"]["shas_ok"] and r_g["models"]["UD-Q4_K_XL"]["pass"],
                   "golden section passes with exact SHAs and P4096_prose early EOS")
                g_ns["run_serve_arm"] = lambda **kw: _fake_golden_serve2(kw, bad_code=True)
                ck(not run_golden_section(fake_models_args, ld)["pass"], "golden section fails on corrupted code SHA")

                # context < prompt_len + gen rejected BEFORE any golden launch.
                ck(bool(context_budget_errors(4099, [("P4096", list(range(4096)), 4)]))
                   and context_budget_errors(8192, [("P4096", list(range(4096)), 4)]) == [],
                   "context_budget_errors rejects ctx < prompt+gen and accepts sufficient ctx")
                golden_launch_calls: list[str] = []
                def _count_golden_launch(**kw: Any) -> dict[str, Any]:
                    golden_launch_calls.append(str(kw.get("log_path")))
                    return _fake_golden_serve2(kw)
                g_ns["run_serve_arm"] = _count_golden_launch
                small_ctx_args = argparse.Namespace(**{**vars(fake_models_args), "ctx": 4099})
                try:
                    run_golden_section(small_ctx_args, ld)
                    ck(False, "golden with ctx < prompt+gen must raise ValueError")
                except ValueError:
                    ck(golden_launch_calls == [], "golden context budget checked before any serve launch")

                # min_m on golden banner: expected_banner now also pins v2=1 (covered by happy path + fake banner v2=1).
                def _golden_wrong_v2(**kw: Any) -> dict[str, Any]:
                    r = _fake_golden_serve2(kw)
                    r["banner_iq"] = {**r["banner_iq"], "v2": 0}
                    r["gate_ok"], r["gate_errors"] = evaluate_arm_gate(
                        r, expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"),
                        allow_early_eos_jobs=kw.get("allow_early_eos_jobs"),
                        expected_gumbel_flag=kw.get("expected_gumbel_flag"))
                    return r
                g_ns["run_serve_arm"] = _golden_wrong_v2
                ck(not run_golden_section(fake_models_args, ld)["pass"], "golden requires banner v2=1 in addition to active=0")

                # (e) rollback section checks: Q8P=0 (DpasKernel) is compared against Q8P=0 ref, NOT p32 bits;
                # V2=0 (p32) is compared against cached A0/A1 (or a matched V2=0 ref standalone).
                a_ref_jobs = {"P2048": _synthetic_job([42 + i for i in range(16)], 16)}
                fake_models_args._iq_prefill_a_ref = (a_ref_jobs, a_ref_jobs, True)

                def _fake_rb_serve(kw: dict[str, Any], *, q8p_unstable: bool = False, v2_diff: bool = False) -> dict[str, Any]:
                    ee = kw["env_extra"]
                    q8p = int(ee.get("B70_MUSE_IQ_STRIP_Q8P", "1"))
                    lname = Path(kw["log_path"]).name
                    gn = kw["jobs"][0][2]
                    if q8p == 0:
                        # DpasKernel reference tokens intentionally DIFFER from p32 [42..] bits.
                        gen = [7000 + i for i in range(gn)]
                        if q8p_unstable and lname == "rollback_q8p_0_balanced.log":
                            gen = [7100 + i for i in range(gn)]
                    else:
                        gen = [9000 + i for i in range(gn)] if v2_diff else [42 + i for i in range(gn)]
                    jobs = {"P2048": _synthetic_job(gen, gn, prefill_tok_s=1000.0)}
                    disp = 0 if q8p == 0 else 1000
                    row = _synthetic_row(jobs, vram=12.29, banner_iq=_fake_banner_for_env(ee), dispatches=disp)
                    row["gate_ok"], row["gate_errors"] = evaluate_arm_gate(
                        row, expected_banner=kw.get("expected_banner"), expected_dispatches=kw.get("expected_dispatches"),
                        expected_dispatch_records=kw.get("expected_dispatch_records"))
                    return row

                g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)
                r_rb = run_rollback_section(fake_models_args, ld)
                ck(r_rb["pass"] and r_rb["checks"]["iq_strip_q8p_0_rollback"]["pass"]
                   and r_rb["checks"]["iq_strip_v2_0_rollback"]["pass"]
                   and r_rb["checks"]["iq_strip_q8p_0_rollback"]["parity_vs_q8p0_ref"] is True
                   and r_rb["checks"]["iq_strip_v2_0_rollback"]["parity_vs_a"] is True,
                   "rollback compares Q8P=0 vs Q8P=0 ref (different DpasKernel bits pass) and V2=0 vs A0/A1")
                g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw, q8p_unstable=True)
                r_rb_u = run_rollback_section(fake_models_args, ld)
                ck(not r_rb_u["pass"] and not r_rb_u["checks"]["iq_strip_q8p_0_rollback"]["parity_vs_q8p0_ref"],
                   "rollback fails when Q8P=0 differs from matched Q8P=0 reference")
                g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw, v2_diff=True)
                r_rb_v = run_rollback_section(fake_models_args, ld)
                ck(not r_rb_v["pass"] and not r_rb_v["checks"]["iq_strip_v2_0_rollback"]["parity_vs_a"],
                   "rollback fails when V2=0 differs from A0/A1 control")
                rb_alone_args = argparse.Namespace(**{k: v for k, v in vars(fake_models_args).items()
                                                     if k != "_iq_prefill_a_ref"})
                g_ns["run_serve_arm"] = lambda **kw: _fake_rb_serve(kw)
                r_rb_alone = run_rollback_section(rb_alone_args, ld)
                ck(r_rb_alone["pass"] and r_rb_alone["checks"]["iq_strip_v2_0_rollback"]["a_ref_source"]
                   == "matched_rollback_v2_0_ref",
                   "standalone rollback without cached A runs matched V2=0 reference arm")
        finally:
            g_ns["run_serve_arm"] = orig_run_serve
            g_ns["run_oneshot_prof_arm"] = orig_run_prof
            g_ns["tokenize_jobs_prompts"] = orig_tokenize_jobs
            g_ns["long_prompt_ids"] = orig_long_ids
            bms.decode_tokens = orig_decode  # type: ignore[assignment]

        # ------------------------------------------------------------------
        # 11. Deadline write + DeadlineBenchServe lifecycle (local child procs, no GPU/journal)
        # ------------------------------------------------------------------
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
            rfd2, wfd2 = os.pipe()
            try:
                write_all_deadline(wfd2, b"hello", time.monotonic() + 2.0)
                ck(os.read(rfd2, 5) == b"hello", "deadline write delivers payload on writable pipe")
            finally:
                os.close(rfd2)
                os.close(wfd2)

            with tempfile.TemporaryDirectory(prefix="muse_2aq_close_") as td:
                lp_close = Path(td) / "close.log"
                lp_close.write_text("", encoding="utf-8")

                lp_fault = Path(td) / "fault.log"
                lp_fault.write_text("xe: Fault response: -EFAULT\n", encoding="utf-8")
                db_lat = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_fault, "st-cur",
                                            expected_kv="f16", expected_tp=1, skip_live_journal=True)
                try:
                    db_lat.check_live_faults()
                    ck(False, "check_live_faults must raise on stderr fault line")
                except GpuFaultError:
                    ck(db_lat.latched_fault is not None, "check_live_faults latches self.latched_fault")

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

                db_q = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_close, "st-cur",
                                          expected_kv="f16", expected_tp=1, close_timeout_s=5.0, skip_live_journal=True)
                proc_q = subprocess.Popen(
                    [sys.executable, "-c", "import sys\nfor line in sys.stdin:\n    if line.strip() == 'Q': sys.exit(0)\n"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                def _forbid_check() -> None:
                    raise AssertionError("check_live_faults called before prompt Q shutdown")
                try:
                    db_q.proc = proc_q
                    db_q.latched_fault = GpuFaultError("pre-existing latched fault")
                    db_q.check_live_faults = _forbid_check  # type: ignore[method-assign]
                    rc_q = db_q.close()
                    ck(rc_q == 0 and not db_q.forced_termination and db_q.proc is None and proc_q.poll() is not None,
                       "bounded Q shuts down cleanly without prior fault check and reaps child")
                finally:
                    if proc_q.poll() is None:
                        proc_q.kill()
                        proc_q.wait(timeout=5)
            ck(len(health_calls) >= 2, "close invoked check_idle_and_health after reaping")
        finally:
            g_ns["journal_faults_since_or_raise"] = orig_jf_since
            g_ns["check_idle_and_health"] = orig_health_hook

        # run_serve_arm wiring with CPU-faked DeadlineBenchServe (no GPU / no journal).
        orig_serve_cls = g_ns["DeadlineBenchServe"]
        orig_jf2 = g_ns["journal_faults_since_or_raise"]

        class _FakeServe:
            instances: list["_FakeServe"] = []
            ready_text = "@@READY mode=balanced mtp=0 spec=none kv=f16"
            gen_exc: BaseException | None = None

            def __init__(self, *a: Any, **kw: Any) -> None:
                _FakeServe.instances.append(self)
                self.env_seen = a[1] if len(a) > 1 else {}
                self.ready = _FakeServe.ready_text
                self.load_s = 0.01
                self.timed_out = False
                self.forced_termination = False
                self.close_poll_error = None
                self.latched_fault = None
                self.proc = None
                self.closed = 0
                self.generated = 0

            def __enter__(self) -> "_FakeServe":
                self.log_p.write_text(
                    "[Muse] IQ strip: iq_strip_q8p=1 (v2=0, p256=0, q2k=0, min_m=256, active=1)\n"
                    "VRAM = 12.29 GiB\n[Muse] iq_strip_stats: dispatches=1000\n",
                    encoding="utf-8")
                return self

            def generate(self, ids: list[int], count: int, timeout_s: float) -> dict[str, Any]:
                self.generated += 1
                if _FakeServe.gen_exc is not None:
                    raise _FakeServe.gen_exc
                return {"prompt_tokens": len(ids), "prefill_ms": 10.0, "prefill_tok_s": 100.0,
                        "decode_ms": 5.0, "n": count, "eos": False, "decode_tok_s": 200.0,
                        "sha256": sha_ids([1, 2, 3, 4][:count]), "gen_ids": [1, 2, 3, 4][:count], "first": 1}

            def close(self) -> int:
                self.closed += 1
                return 0

        fake_log = Path(tempfile.gettempdir()) / "muse_2aq_fake_serve_arm.log"
        arm_kw = dict(binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), draft=None,
                      ctx=8192, kv="f16", mode="balanced", cards="0",
                      env_extra={"B70_MUSE_IQ_STRIP_V2": "0"}, extra_args=["--temp", "0"],
                      jobs=[("P2048", [1, 2, 3], 4)], campaign_cursor="camp-cur",
                      log_path=fake_log, timeout_s=10.0,
                      expected_banner={"iq_strip_q8p": 1, "v2": 0, "p256": 0, "q2k": 0, "active": 1},
                      expected_dispatches="positive")
        try:
            g_ns["journal_faults_since_or_raise"] = lambda cur: []

            def _factory(*a: Any, **kw: Any) -> Any:
                inst = _FakeServe(*a, **kw)
                inst.log_p = fake_log
                return inst

            g_ns["DeadlineBenchServe"] = _factory

            _FakeServe.instances.clear()
            _FakeServe.gen_exc = None
            _FakeServe.ready_text = "@@READY mode=balanced mtp=0 spec=none kv=f16"
            r_ok_arm = run_serve_arm(**arm_kw)
            ck(r_ok_arm["gate_ok"] and r_ok_arm["rc"] == 0 and r_ok_arm["iq_strip_dispatches"] == 1000
               and r_ok_arm["vram_gib"] == 12.29 and _FakeServe.instances[0].closed == 1,
               "run_serve_arm happy path with mocked serve parses log/banner/stats and gates PASS")

            # Delayed pre-arm journal fault aborts BEFORE launching worker.
            _FakeServe.instances.clear()
            g_ns["journal_faults_since_or_raise"] = lambda cur: ["xe: Fault response: -EFAULT"]
            try:
                run_serve_arm(**arm_kw)
                ck(False, "pre-arm journal fault must raise GpuFaultError")
            except GpuFaultError:
                ck(len(_FakeServe.instances) == 0, "delayed pre-arm journal fault aborts before worker launch")

            # KeyboardInterrupt propagates after closing worker (never swallowed).
            g_ns["journal_faults_since_or_raise"] = lambda cur: []
            _FakeServe.instances.clear()
            _FakeServe.gen_exc = KeyboardInterrupt()
            try:
                run_serve_arm(**arm_kw)
                ck(False, "KeyboardInterrupt must propagate")
            except KeyboardInterrupt:
                inst = _FakeServe.instances[0]
                ck(inst.closed == 1 and inst.generated == 1, "KeyboardInterrupt reaps worker in finally and propagates")

            # @@READY mismatch: no generation, worker closed, gate_ok False.
            _FakeServe.instances.clear()
            _FakeServe.gen_exc = None
            _FakeServe.ready_text = "@@READY mode=lossless mtp=0 spec=none"
            r_mis = run_serve_arm(**arm_kw)
            inst = _FakeServe.instances[0]
            ck(not r_mis["gate_ok"] and "@@READY" in (r_mis["error"] or "") and inst.generated == 0 and inst.closed == 1,
               "run_serve_arm rejects mismatched @@READY before generate and gates closed")
        finally:
            g_ns["DeadlineBenchServe"] = orig_serve_cls
            g_ns["journal_faults_since_or_raise"] = orig_jf2
            if fake_log.exists():
                fake_log.unlink()

        # iq_strip_dispatches_all per-request consistency in gate.
        multi_bad = _synthetic_row({"code": _synthetic_job([1, 2, 3, 4], 4)}, dispatches=10)
        multi_bad["iq_strip_dispatches_all"] = [10, 0]
        ck(not evaluate_arm_gate(multi_bad, expected_dispatches="positive")[0],
           "expected_dispatches='positive' checks every request's dispatch line (>0)")
        multi_zero = {**multi_bad, "iq_strip_dispatches": 0, "iq_strip_dispatches_all": [0, 0]}
        ck(evaluate_arm_gate(multi_zero, expected_dispatches="zero")[0],
           "expected_dispatches='zero' passes all-zero multi-request dispatches")

        # ------------------------------------------------------------------
        # 12. run_oneshot_prof_arm real evidence, try/finally cleanup and once-only stderr tally
        # ------------------------------------------------------------------
        class _FakeOneshotProc:
            def __init__(self, *, immediate_rc: int | None = 0, exc_once: BaseException | None = None,
                         term_timeout: bool = False) -> None:
                self.returncode = immediate_rc
                self._exc_once = exc_once
                self.term_timeout = term_timeout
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
                self.returncode = -9

            def wait(self, timeout: float | None = None) -> int:
                self.waits.append(float(timeout or 0))
                if self.term_timeout and not self.killed:
                    raise subprocess.TimeoutExpired("b70_engine", timeout or 0)
                if self.returncode is None:
                    self.returncode = -9
                return self.returncode

        prof_err_base = (
            "[Muse] IQ strip: iq_strip_q8p=1 (v2=1, p256=1, q2k=1, min_m=256, active=1)\n"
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

        def _run_prof_fixture(out_s: str, err_s: str, **opts: Any) -> tuple[dict[str, Any], _FakeOneshotProc]:
            popen_state["out_bytes"] = out_s.encode("utf-8")
            popen_state["err_bytes"] = err_s.encode("utf-8")
            popen_state["proc_opts"] = opts
            popen_state["procs"] = []
            r = run_oneshot_prof_arm(
                binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), ctx=8192,
                env_extra={"B70_MUSE_IQ_STRIP_V2": "1"}, prompt_ids=pids_2461, gen_n=1,
                campaign_cursor="st-cur", stderr_path=prof_tmp / "oneshot.stderr.log",
                timeout_s=30.0, expected_banner={"iq_strip_q8p": 1, "v2": 1, "min_m": 256, "active": 1})
            return r, popen_state["procs"][0]

        with tempfile.TemporaryDirectory(prefix="muse_2aq_oneshot_st_") as td12:
            prof_tmp = Path(td12)
            try:
                bms.check_idle = lambda: None  # type: ignore[assignment]
                g_ns["journal_faults_since_or_raise"] = lambda cur: []
                subprocess.Popen = _fake_popen_oneshot  # type: ignore[assignment]

                r1, proc1 = _run_prof_fixture(good_oneshot_out, prof_ok_txt)
                ck(r1["gate_ok"] is True and r1["prof_found"] is True and r1["prof"]["steps"] == 8
                   and r1["jobs"]["P"]["gen_ids"] == [424242]
                   and r1["jobs"]["P"]["sha256"] == sha_ids([424242]) and proc1.returncode == 0,
                   "run_oneshot_prof_arm passes on real PREFILL/DECODE/TOKENS + full prof buckets (no fake [0])")
                ck(r1["jobs"]["P"]["gen_ids"] != [0] and r1["jobs"]["P"]["prompt_sha256"] != r1["jobs"]["P"]["sha256"],
                   "one-shot generation evidence is TOKENS output, never prompt-hash or [0] placeholder")

                r2, _ = _run_prof_fixture(good_oneshot_out, prof_err_base)
                ck(not r2["gate_ok"] and r2["prof_found"] is False
                   and any("prof['found']" in e for e in r2["gate_errors"]),
                   "one-shot gate fails when prof['found'] is False")

                no_wo = "\n".join(ln for ln in prof_ok_txt.splitlines() if "] wo " not in ln) + "\n"
                r_no_wo, _ = _run_prof_fixture(good_oneshot_out, no_wo)
                ck(not r_no_wo["gate_ok"] and r_no_wo["prof_buckets"]["wo"] is None,
                   "one-shot gate fails when wo bucket is null/missing")
                r_bad_tok, _ = _run_prof_fixture(good_oneshot_out, prof_ok_txt.replace("tokens=2461", "tokens=2460", 1))
                ck(not r_bad_tok["gate_ok"], "one-shot gate fails when profiler token count mismatches prompt")
                r_zero_step, _ = _run_prof_fixture(good_oneshot_out, prof_ok_txt.replace("steps=8", "steps=0", 1))
                ck(not r_zero_step["gate_ok"], "one-shot gate fails when profiler step count is 0")

                no_tokens_out = good_oneshot_out.replace("TOKENS 424242\n", "")
                r_no_tok, _ = _run_prof_fixture(no_tokens_out, prof_ok_txt)
                ck(not r_no_tok["gate_ok"] and r_no_tok["jobs"] == {} and r_no_tok["gen_ids"] is None,
                   "missing TOKENS fails gate without synthesizing placeholder gen_ids")
                no_dec_out = "\n".join(ln for ln in good_oneshot_out.splitlines() if not ln.startswith("DECODE")) + "\n"
                r_no_dec, _ = _run_prof_fixture(no_dec_out, prof_ok_txt)
                ck(not r_no_dec["gate_ok"], "missing DECODE line fails one-shot gate")

                # KeyboardInterrupt mid-poll: inner finally terminates/reaps and outer finally tallies stderr once.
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
                       "KeyboardInterrupt reaps oneshot child and tallies stderr faults exactly once")

                # Live stderr fault with sf non-empty + TimeoutExpired on SIGTERM wait -> SIGKILL + reap,
                # and stderr fault lines tallied exactly once (not double-counted by raise + finally).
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
                    ck(p_gf.terminated and p_gf.killed and p_gf.poll() == -9
                       and _FAULT_STATS["stderr_faults"] - before_gf == 2 and exc.stderr_faults == 2,
                       "GpuFaultError path SIGKILLs/reaps after TimeoutExpired and tallies 2 stderr faults once")
            finally:
                subprocess.Popen = orig_popen  # type: ignore[assignment]
                bms.check_idle = orig_idle_os  # type: ignore[assignment]
                g_ns["journal_faults_since_or_raise"] = orig_jf_12
                _FAULT_STATS["stderr_faults"] = 0

        # Validate ready helper / prompt text helper pure checks.
        ck("Context note" in build_long_prompt_text("prose", 3) and bms.PROMPTS["prose"] in build_long_prompt_text("prose", 3),
           "build_long_prompt_text includes context notes + original task")
        try:
            build_long_prompt_text("not_a_kind", 3)
            ck(False, "unknown prompt kind must raise")
        except ValueError:
            ck(True, "unknown prompt kind raises ValueError")
    finally:
        bms.journal = orig_journal  # type: ignore[assignment]
        bms.journal_cursor = orig_jcur  # type: ignore[assignment]
        os.environ.clear()
        os.environ.update(saved_env)

    print(f"SELF_TEST checks={checks} failures={failures}")
    return 0 if (failures == 0 and checks > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
