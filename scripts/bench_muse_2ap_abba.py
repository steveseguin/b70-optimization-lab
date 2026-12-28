#!/usr/bin/env python3
"""Wave-2AP Track B ABBA & lossless parity campaign for Muse Glimmer 1.5.

Each arm runs a fresh uncached single-card (--cards 0, ZE_AFFINITY_MASK=0) --serve process
(graceful Q shutdown with deadline-bounded nonblocking writes and live fault polling), gated fail-closed on:
  rc == 0, 0 new journal/stderr GPU faults, VRAM <= 30.1 GiB, exact requested generation length,
  required startup banners + dispatch counts, and binary SHA-256 match
  (arcane/build/b70_engine == ~/.local/bin/b70_engine).
Sections:
  golden      --mode lossless --kv f16 golden SHAs unchanged on UD-Q5_K_XL and UD-Q4_K_XL
              (expected 12-hex SHAs parsed from results/muse-glimmer-1x-wave2ao.md).
  iq_prefill  (a) GSQ-RCO-IQ3_XXS P2048 prefill 0->1->1->0 ABBA on B70_MUSE_IQ_STRIP_Q8P,
              Balanced --kv f16, drafter off. Arms tagged balanced_fp16_dpas / balanced_int8_strip
              ("exact_lossless" is reserved strictly for --mode lossless).
  sampled     (b) GSQ-RCO-IQ3_XXS & UD-Q5_K_XL sampled chat (SAMPLE_ARGS, gen=128,
              code/math/prose) 0->1->1->0 ABBA on B70_MUSE_DF2_GUMBEL (requires has_draft=1).
  ll_parity   (c) Lossless sampled parity (--mode lossless --kv f16 + SAMPLE_ARGS):
              plain == df2 exact 64-hex token SHA on UD-Q5_K_XL and GSQ-RCO-IQ3_XXS.
  rollback    (d) B70_MUSE_IQ_STRIP_Q8P=0 and B70_MUSE_DF2_GUMBEL=0 matched against baseline iq0/g0
              and golden SHAs.

CPU-only self-test (no GPU or journal access): python3 -B scripts/bench_muse_2ap_abba.py --self-test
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "arcane" / "tests"))
import arcane_probe as probe  # noqa: E402,F401
import bench_muse_suite as bms  # noqa: E402

BUILD_BINARY = ROOT / "arcane" / "build" / "b70_engine"
INSTALLED_BINARY = Path("/home/steve/.local/bin/b70_engine")
MODELS_ROOT = Path("/home/steve/.local/share/b70/models")
WAVE2AO_RECEIPT = ROOT / "results" / "muse-glimmer-1x-wave2ao.md"
VRAM_LIMIT_GIB = 30.1
SAMPLE_ARGS = ["--temp", "1.0", "--top-p", "0.95", "--top-k", "64", "--seed", "42"]
ABBA_SEQ = ("0", "1", "1", "0")
GOLDEN_KEYS = ("code", "math", "prose", "P2048_prose", "P4096_prose")
ALL_SECTIONS = ("golden", "iq_prefill", "sampled", "ll_parity", "rollback")
SANITIZED_ENV_KEYS = (
    "B70_MUSE_DF2_GUMBEL", "B70_MUSE_DF2_GUMBEL_POOL", "B70_MUSE_DF2_GUMBEL_TEMP",
    "B70_MUSE_DF2_GUMBEL_STATS",
    "B70_MUSE_IQ_STRIP_Q8P", "B70_MUSE_IQ_STRIP_Q8P_MIN_M", "B70_MUSE_IQ_STRIP_STATS",
    "B70_MUSE_IQ_FAST", "B70_MUSE_IQ_DPAS", "B70_MUSE_K23_FAST", "B70_MUSE_K23_DPAS",
    "B70_MUSE_WIDE_TREE", "B70_MUSE_DF2_HEAD_TOPK", "B70_MUSE_HYBRID_KV", "B70_MUSE_GLOBAL_KV_FP4",
    "B70_PROMPT_LOOKUP",
)
TRACKED_ENV_KEYS = SANITIZED_ENV_KEYS
DEFAULT_MODEL_PATHS: dict[str, str] = {
    "UD-Q5_K_XL": "unsloth--Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf",
    "UD-Q4_K_XL": "unsloth--Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
    "GSQ-RCO-IQ3_XXS": "ISTA-DASLab--Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
    "dflash-Q4_K_M": "unsloth--Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"}

# Startup banners (muse_glimmer_graph.hpp). Gumbel banner fields after env= can appear in any order.
RE_GUMBEL_BANNER = re.compile(r"\[Muse\] df2_gumbel=(on|off)\s*\(([^)]*)\)")
RE_GUMBEL_ENV = re.compile(r"B70_MUSE_DF2_GUMBEL=(\d)")
RE_HAS_DRAFT = re.compile(r"\bhas_draft=(\d)")
RE_IQ_STRIP_BANNER = re.compile(r"\[Muse\] IQ strip: iq_strip_q8p=(\d)")
RE_IQ_STRIP_STATS = re.compile(r"\[Muse\] iq_strip_stats: dispatches=(\d+)")
RE_DF2_GUMBEL_STATS = re.compile(r"\[Muse\] df2_gumbel_stats: dispatches=(\d+)")
# Real per-request stats line emitted by muse_glimmer_graph.hpp:
#   [Muse] DFlash-2 steps=<S> guessed=<G> kept=<K> prefix=<p1>,<p2>...
RE_DF2_STATS = re.compile(r"DFlash-2 steps=(\d+)\s+guessed=(\d+)\s+kept=(\d+)")
# Complete Xe fault signatures (superset of arcane_probe.FAULT adding Timedout job and Xe device coredump line).
RE_XE_FAULT = re.compile(
    r"Fault response|CAT error|engine reset|job timed out|Timedout job|GPU HANG|GPU coredump|"
    r"Xe device coredump has been created|GuC.*reset|catastrophic error|Engine error|"
    r"XE_EXEC_QUEUE|DRM_IOCTL|\bpage fault\b",
    re.IGNORECASE,
)

# Per-campaign stderr fault tally (journal faults are also measured campaign-wide from the postflight cursor).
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


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_ids(ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(x) for x in ids).encode()).hexdigest()


def verify_matching_binary_shas(path_a: Path | str, path_b: Path | str) -> str:
    pa, pb = Path(path_a), Path(path_b)
    if not pa.is_file() or not pb.is_file():
        raise FileNotFoundError(f"Binary missing for SHA check: {pa} or {pb}")
    sa, sb = sha256_file(pa), sha256_file(pb)
    if sa != sb or not re.fullmatch(r"[0-9a-f]{64}", sa):
        raise RuntimeError(f"Binary SHA-256 mismatch: {pa}={sa} != {pb}={sb}")
    return sa


def load_golden_shas_from_receipt(path: Path | str) -> dict[str, dict[str, str]]:
    """Parse the exact lossless golden 12-hex SHAs recorded in wave2ao.md."""
    text = Path(path).read_text(encoding="utf-8")
    out: dict[str, dict[str, str]] = {}
    for model_key in ("UD-Q5_K_XL", "UD-Q4_K_XL"):
        lines = [ln for ln in text.splitlines() if f"`{model_key}`:" in ln]
        if len(lines) != 1:
            raise ValueError(f"Expected 1 {model_key} golden line in {path}, got {len(lines)}")
        line = lines[0]
        shas = re.findall(r"`([0-9a-f]{12})`", line)
        df2_m = re.search(r"df2=([0-9a-f]{12})", line)
        if len(shas) != 5 or not df2_m:
            raise ValueError(f"Malformed golden SHA list for {model_key}: {shas}, df2={bool(df2_m)}")
        out[model_key] = {**dict(zip(GOLDEN_KEYS, shas)), "df2_ll_math_g128": df2_m.group(1)}
    return out


def abba_summary(values_abba_order: Sequence[float]) -> dict[str, float]:
    """Input in 0,1,1,0 order; returns mean0, mean1, ratio = mean1/mean0."""
    if len(values_abba_order) != 4:
        raise ValueError(f"ABBA expects 4 values, got {len(values_abba_order)}")
    v = [float(x) for x in values_abba_order]
    if not all(math.isfinite(x) and x > 0 for x in v):
        raise ValueError(f"ABBA values must be positive finite: {v}")
    mean0, mean1 = (v[0] + v[3]) / 2.0, (v[1] + v[2]) / 2.0
    return {"mean0": round(mean0, 4), "mean1": round(mean1, 4), "ratio": round(mean1 / mean0, 6)}


def parse_log_details(log_path: Path | str) -> dict[str, Any]:
    p = Path(log_path)
    txt = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
    meta = bms.parse_log_meta(p)
    gb = RE_GUMBEL_BANNER.findall(txt)
    g_env = g_draft = None
    if gb:
        em = RE_GUMBEL_ENV.search(gb[-1][1])
        dm = RE_HAS_DRAFT.search(gb[-1][1])
        g_env = int(em.group(1)) if em else None
        g_draft = int(dm.group(1)) if dm else None
    iqb = RE_IQ_STRIP_BANNER.findall(txt)
    iqs = RE_IQ_STRIP_STATS.findall(txt)
    gds = RE_DF2_GUMBEL_STATS.findall(txt)
    recs = RE_DF2_STATS.findall(txt)
    df2_stats_all = []
    for rec in recs:
        rs, rg, rk = (int(x) for x in rec)
        df2_stats_all.append({
            "steps": rs, "guessed": rg, "kept": rk,
            "accept_rate": (float(rk) / float(rg)) if rg > 0 else None,
            "tok_per_step": ((float(rs) + float(rk)) / float(rs)) if rs > 0 else None,
        })
    gumbel_dispatches_all = [int(x) for x in gds]
    iq_strip_dispatches_all = [int(x) for x in iqs]
    final_stats = df2_stats_all[-1] if df2_stats_all else None
    accept_rate = final_stats["accept_rate"] if final_stats else None
    tok_per_step = final_stats["tok_per_step"] if final_stats else None
    last_accept = [final_stats["kept"], final_stats["guessed"]] if final_stats else None
    return {
        "vram_gib": meta.get("vram_gib"),
        "banner_gumbel": gb[-1][0] if gb else None,
        "banner_gumbel_env": g_env,
        "banner_gumbel_has_draft": g_draft,
        "banner_iq_strip": int(iqb[-1]) if iqb else None,
        "iq_strip_dispatches": iq_strip_dispatches_all[-1] if iq_strip_dispatches_all else None,
        "iq_strip_dispatches_all": iq_strip_dispatches_all,
        "gumbel_dispatches": gumbel_dispatches_all[-1] if gumbel_dispatches_all else None,
        "gumbel_dispatches_all": gumbel_dispatches_all,
        "last_accept": last_accept,
        "accept_rate": accept_rate,
        "tok_per_step": tok_per_step,
        "last_tok_per_step": tok_per_step,
        "df2_stats_final": final_stats,
        "df2_stats_all": df2_stats_all,
        "df2_stats_tail": (meta.get("df2_stats") or [])[-4:],
        "oom": bool(bms.RE_OOM.search(txt)),
        "stderr_faults": len(count_fault_lines(txt)),
    }


def count_fault_lines(journal_or_log_text: str) -> list[str]:
    return [ln for ln in journal_or_log_text.splitlines() if RE_XE_FAULT.search(ln)]


def journal_faults_since_or_raise(cursor: str) -> list[str]:
    return count_fault_lines(bms.journal("--after-cursor=" + cursor))  # bms.journal raises on nonzero rc


def combine_fault_totals(journal_faults: int, stderr_faults: int, journal_ok: bool = True) -> tuple[int, bool]:
    """Total new GPU faults and clean-fault boolean; never reports 0 on stderr-only faults or failed journal reads."""
    if not journal_ok or journal_faults < 0:
        return -1, False
    total = int(journal_faults) + max(0, int(stderr_faults))
    return total, total == 0


def evaluate_arm_gate(
    row: dict[str, Any],
    expected_gumbel_flag: str | None = None,
    *,
    expected_has_draft: int | None = None,
    expected_gen: int | dict[str, int] | None = None,
    expected_iq_strip: str | None = None,
    require_df2: bool | None = None,
    expected_gumbel_dispatches: str | None = None,
    allow_early_eos_jobs: set[str] | None = None,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if row.get("rc") != 0:
        errors.append(f"rc={row.get('rc')} (want 0)")
    fault_keys = ["new_faults", "stderr_faults"] + (["journal_faults"] if "journal_faults" in row else [])
    for k in fault_keys:
        v = row.get(k)
        if not isinstance(v, int) or isinstance(v, bool) or v != 0:
            errors.append(f"{k}={v!r} (want present int 0)")
    if row.get("error") or row.get("close_error") or row.get("close_poll_error"):
        errors.append(f"arm_error={row.get('error') or row.get('close_error') or row.get('close_poll_error')}")
    if row.get("timed_out") or row.get("forced_termination"):
        errors.append(f"timeout/forced termination: timed_out={row.get('timed_out')} forced={row.get('forced_termination')}")
    vram = row.get("vram_gib")
    if vram is None or not isinstance(vram, (int, float)) or not math.isfinite(vram) or not (0.0 < vram <= VRAM_LIMIT_GIB):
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
        n_gen = int(j.get("gen_tokens") or 0)
        if n_gen <= 0 or not j.get("gen_ids"):
            errors.append(f"{name}: zero generated tokens")
        # Fixed-length throughput: exact requested generation length, never early-EOS truncated output.
        # Golden oracle jobs explicitly listed in allow_early_eos_jobs may stop naturally at verified EOS.
        gen_limit = j.get("gen_limit")
        early_ok = bool(allow_early_eos_jobs and name in allow_early_eos_jobs and j.get("eos"))
        if gen_limit is not None and n_gen != int(gen_limit) and not early_ok:
            errors.append(f"{name}: n_gen={n_gen} != gen_limit={gen_limit} (early EOS or short generation)")
        if expected_gen is not None:
            want_gen = int(expected_gen[name]) if isinstance(expected_gen, dict) else int(expected_gen)
            if n_gen != want_gen:
                errors.append(f"{name}: n_gen={n_gen} != expected_gen={want_gen}")
    if expected_gumbel_flag in ("0", "1"):
        want_banner, want_int = ("on", 1) if expected_gumbel_flag == "1" else ("off", 0)
        if row.get("banner_gumbel") != want_banner or row.get("banner_gumbel_env") != want_int:
            errors.append(f"banner={row.get('banner_gumbel')}/env={row.get('banner_gumbel_env')} != {want_banner}/{want_int}")
    if expected_has_draft in (0, 1) and row.get("banner_gumbel_has_draft") != expected_has_draft:
        errors.append(f"banner has_draft={row.get('banner_gumbel_has_draft')} (want {expected_has_draft})")
    if expected_iq_strip in ("0", "1"):
        want_iq = int(expected_iq_strip)
        if row.get("banner_iq_strip") != want_iq:
            errors.append(f"IQ strip banner={row.get('banner_iq_strip')} (want {want_iq})")
        disp = row.get("iq_strip_dispatches")
        want_disp_ok = isinstance(disp, int) and ((disp > 0) if expected_iq_strip == "1" else (disp == 0))
        if not want_disp_ok:
            errors.append(f"iq_strip dispatches={disp} inconsistent with flag {expected_iq_strip}")
    if require_df2 is None:
        require_df2 = expected_has_draft == 1
    if require_df2:
        n_jobs = len(row.get("jobs") or {})
        st_all = row.get("df2_stats_all")
        if isinstance(st_all, list):
            if n_jobs > 0 and len(st_all) != n_jobs:
                errors.append(f"df2_stats count={len(st_all)} != jobs={n_jobs}")
            if not st_all:
                errors.append("df2_stats missing on DF2 arm")
            else:
                for idx, st in enumerate(st_all):
                    steps = st.get("steps") if isinstance(st, dict) else None
                    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
                        errors.append(f"df2_stats[{idx}] steps={steps} (want int > 0 on DF2 arm)")
        else:
            st = row.get("df2_stats") if isinstance(row.get("df2_stats"), dict) else row.get("df2_stats_final")
            steps = st.get("steps") if isinstance(st, dict) else None
            if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
                errors.append(f"df2_stats steps={steps} (want int > 0 on DF2 arm)")
    if expected_gumbel_dispatches in ("0", "1"):
        n_jobs = len(row.get("jobs") or {})
        gd_all = row.get("gumbel_dispatches_all")
        if isinstance(gd_all, list):
            if n_jobs > 0 and len(gd_all) != n_jobs:
                errors.append(f"gumbel dispatches count={len(gd_all)} != jobs={n_jobs}")
            if not gd_all:
                errors.append(f"gumbel dispatches missing (expected {expected_gumbel_dispatches})")
            else:
                for idx, gd in enumerate(gd_all):
                    ok_gd = isinstance(gd, int) and not isinstance(gd, bool) and (
                        (gd > 0) if expected_gumbel_dispatches == "1" else (gd == 0))
                    if not ok_gd:
                        errors.append(f"gumbel dispatches[{idx}]={gd} inconsistent with expected {expected_gumbel_dispatches}")
        else:
            gdisp = row.get("gumbel_dispatches")
            want_gd_ok = isinstance(gdisp, int) and not isinstance(gdisp, bool) and (
                (gdisp > 0) if expected_gumbel_dispatches == "1" else (gdisp == 0))
            if not want_gd_ok:
                errors.append(f"gumbel dispatches={gdisp} inconsistent with expected {expected_gumbel_dispatches}")
    return (not errors, errors)


def validate_ready_config(ready: str, mode: str, has_draft: bool, extra_args: Sequence[str]) -> list[str]:
    """Validate @@READY mode=, spec= and mtp= against this arm's requested config (fail closed on missing fields)."""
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


def check_token_parity(a_jobs: dict[str, dict[str, Any]], b_jobs: dict[str, dict[str, Any]]) -> tuple[bool, list[str]]:
    """Exact token-ID sequence and full 64-hex SHA-256 equality per job label."""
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


def check_within_arm_repeatability(rows: Sequence[dict[str, Any]], labels: Sequence[str]) -> tuple[bool, dict[str, Any]]:
    """ABBA rows [A0, B0, B1, A1]: verify A0 == A1 (rows[0] vs rows[3]) and B0 == B1 (rows[1] vs rows[2])."""
    if len(rows) != 4:
        return False, {"error": f"expected 4 ABBA rows, got {len(rows)}"}
    a_ok, a_errs = True, []
    b_ok, b_errs = True, []
    for lab in labels:
        ja0 = (rows[0].get("jobs") or {}).get(lab) or {}
        ja1 = (rows[3].get("jobs") or {}).get(lab) or {}
        jb0 = (rows[1].get("jobs") or {}).get(lab) or {}
        jb1 = (rows[2].get("jobs") or {}).get(lab) or {}
        sa0, sa1 = ja0.get("sha256"), ja1.get("sha256")
        sb0, sb1 = jb0.get("sha256"), jb1.get("sha256")
        if not sa0 or sa0 != sa1 or ja0.get("gen_ids") != ja1.get("gen_ids"):
            a_ok = False
            a_errs.append(f"{lab}: A0({sa0}) != A1({sa1})")
        if not sb0 or sb0 != sb1 or jb0.get("gen_ids") != jb1.get("gen_ids"):
            b_ok = False
            b_errs.append(f"{lab}: B0({sb0}) != B1({sb1})")
    return (a_ok and b_ok, {"a0_eq_a1": a_ok, "b0_eq_b1": b_ok, "errors": a_errs + b_errs})


def compare_golden_shas(jobs: dict[str, dict[str, Any]], expected: dict[str, str],
                        keys: Sequence[str]) -> tuple[bool, dict[str, Any]]:
    obs = {k: (jobs.get(k) or {}).get("sha12") for k in keys}
    mismatches = {k: {"got": obs.get(k), "want": expected.get(k)} for k in keys if obs.get(k) != expected.get(k)}
    return (not mismatches, {"match": obs, "mismatches": mismatches})


def parse_sections_arg(raw: str) -> list[str]:
    """Strict non-empty section list with de-duplication (preserves first-seen order)."""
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
    # Drop all inherited B70_MUSE_* overrides (prerequisites, pool/head/topk switches, prior arm flags)
    # so only the clean baseline and this arm's explicit env_extra apply.
    for k in list(env.keys()):
        if k.startswith("B70_MUSE_") or k in SANITIZED_ENV_KEYS:
            env.pop(k, None)
    env.update({
        "B70_MUSE_FAST_LOAD": "1", "B70_MUSE_HYBRID_KV": "0", "B70_MUSE_GLOBAL_KV_FP4": "0",
        "ZE_AFFINITY_MASK": "0", "B70_PROMPT_LOOKUP": "0",
    })
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    env["ZE_AFFINITY_MASK"] = "0"   # force single card 0 even if extra tried to override it
    env["B70_PROMPT_LOOKUP"] = "0"  # plain controls and draft arms never use prompt lookup
    return env


def arithmetic_tag_for_iq(flag: str) -> str:
    return "balanced_int8_strip" if flag == "1" else "balanced_fp16_dpas"


def write_all_deadline(fd: int, data: bytes, deadline: float, poll_cb: Callable[[], None] | None = None) -> None:
    """Nonblocking write of all bytes bounded by monotonic `deadline`, invoking poll_cb periodically."""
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
                # Bounded nonblocking Q write WITHOUT calling check_live_faults() first (or inside its poll_cb),
                # so a responsive worker still shuts down cleanly even after a fault.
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
                # Graceful-exit polling with check_live_faults() throttled to >= 1.0s intervals (and giving a
                # responsive worker up to 1.0s after Q before the first live fault poll).
                last_fault_check = time.monotonic()
                while proc.poll() is None and time.monotonic() < deadline:
                    try:
                        now = time.monotonic()
                        if now - last_fault_check >= 1.0:
                            last_fault_check = now
                            self.check_live_faults()
                    except Exception as exc:  # noqa: BLE001 - record, break immediately to terminate/kill reap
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
            # Guarantee process reaping before streams close or any error propagates.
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
                # Never discard the handle of an unconfirmed live/D-state worker; abort campaign.
                self.close_poll_error = self.close_poll_error or f"worker pid={proc.pid} did not terminate after SIGKILL"
                raise CampaignAbortError(f"Unreaped worker pid={proc.pid} survived SIGKILL (refusing to discard handle)")
            self.proc = None
            # Surface post-shutdown idle/health failures (never silently swallowed). If an exception is already
            # propagating from the try body, Python chains it as __context__; the process is already reaped above.
            check_idle_and_health(self.cursor)
        return rc


def check_idle_and_health(cursor: str) -> None:
    bms.check_idle()
    bms.check_health(cursor)


def strip_jobs(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["jobs"] = {n: {k: v for k, v in j.items() if k != "gen_ids"} for n, j in row["jobs"].items()}
    return out


def run_serve_arm(*, binary: Path, model: Path, draft: Path | None, ctx: int, kv: str, mode: str,
                  cards: str, env_extra: dict[str, str], extra_args: list[str],
                  jobs: list[tuple[str, list[int], int]], campaign_cursor: str,
                  log_path: Path, timeout_s: float, expected_iq_strip: str | None = None,
                  allow_early_eos_jobs: set[str] | None = None) -> dict[str, Any]:
    if cards != "0":
        raise ValueError(f"run_serve_arm is single-card only (got cards={cards!r})")
    # Inter-arm delayed fault check: catch delayed journal faults since campaign cursor BEFORE launching this arm.
    try:
        pre_hits = journal_faults_since_or_raise(campaign_cursor)
    except Exception as exc:  # noqa: BLE001
        raise CampaignAbortError(f"Journal read failed before arm launch (fail closed): {exc}") from exc
    if pre_hits:
        raise GpuFaultError(
            f"Delayed GPU fault(s) since campaign cursor before arm launch ({len(pre_hits)} lines): {pre_hits[:2]}",
            journal_faults=len(pre_hits),
        )
    # Single-card campaign only: force card 0 on the command line and ZE_AFFINITY_MASK=0 in env.
    # Reuse campaign_cursor directly so no fault arriving between pre-check and arm_cursor can escape baseline.
    card_list = ["0"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    arm_cursor = campaign_cursor
    cmd = [str(binary), "--model", str(model), "--ctx", str(ctx), "--kv", kv,
           "--mode", mode, "--cards", ",".join(card_list)]
    if draft is not None:
        cmd += ["--draft", str(draft)]
    cmd += list(extra_args)
    w = DeadlineBenchServe(cmd, make_clean_env(env_extra), log_path, arm_cursor,
                           expected_kv=bms.normalize_kv(kv), expected_tp=1,
                           ready_timeout=max(360.0, timeout_s))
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
    except Exception as exc:  # noqa: BLE001 - NEVER catch BaseException: KeyboardInterrupt/SystemExit reap & propagate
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
        j_hits = journal_faults_since_or_raise(arm_cursor)
    except Exception as exc:  # noqa: BLE001
        j_err = str(exc)
    journal_faults = len(j_hits) + (1 if j_err else 0)
    stderr_faults = details["stderr_faults"]
    _FAULT_STATS["stderr_faults"] += stderr_faults
    if j_err:
        err = err or f"journal read failed (fail closed): {j_err}"
    row: dict[str, Any] = {
        "cmd": cmd, "env_extra": env_extra, "extra_args": extra_args, "rc": rc,
        "cards": "0", "load_s": w.load_s, "wall_s": round(time.monotonic() - t0, 2), "jobs": jobs_out,
        "vram_gib": details["vram_gib"], "banner_gumbel": details["banner_gumbel"],
        "banner_gumbel_env": details["banner_gumbel_env"],
        "banner_gumbel_has_draft": details["banner_gumbel_has_draft"],
        "banner_iq_strip": details["banner_iq_strip"], "iq_strip_dispatches": details["iq_strip_dispatches"],
        "iq_strip_dispatches_all": details["iq_strip_dispatches_all"],
        "gumbel_dispatches": details["gumbel_dispatches"],
        "gumbel_dispatches_all": details["gumbel_dispatches_all"],
        "new_faults": journal_faults + stderr_faults, "journal_faults": journal_faults,
        "stderr_faults": stderr_faults, "oom": details["oom"],
        "timed_out": bool(w.timed_out or isinstance(caught, TimeoutError)),
        "forced_termination": bool(w.forced_termination),
        "last_accept": details["last_accept"], "last_tok_per_step": details["last_tok_per_step"],
        "accept_rate": details["accept_rate"], "tok_per_step": details["tok_per_step"],
        "df2_stats": details["df2_stats_final"],
        "df2_stats_final": details["df2_stats_final"], "df2_stats_all": details["df2_stats_all"],
        "df2_stats_tail": details["df2_stats_tail"],
        "close_poll_error": w.close_poll_error,
        "latched_fault": (str(w.latched_fault) if w.latched_fault is not None else None),
        "error": err, "close_error": close_err, "log_path": str(log_path),
    }
    want_gdisp = (env_extra.get("B70_MUSE_DF2_GUMBEL")
                  if draft is not None and env_extra.get("B70_MUSE_DF2_GUMBEL_STATS") == "1" else None)
    row["gate_ok"], row["gate_errors"] = evaluate_arm_gate(
        row, env_extra.get("B70_MUSE_DF2_GUMBEL"),
        expected_has_draft=(1 if draft is not None else 0),
        expected_iq_strip=expected_iq_strip,
        require_df2=(draft is not None),
        expected_gumbel_dispatches=want_gdisp,
        allow_early_eos_jobs=allow_early_eos_jobs,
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


def tokenize_jobs_prompts(binary: Path, model: Path) -> dict[str, list[int]]:
    env = make_clean_env()
    return {k: probe.tokenize(str(binary), str(model), bms.PROMPTS[k], env, effort="low") for k in ("code", "math", "prose")}


def run_golden_section(args: argparse.Namespace, models: dict[str, Path],
                       exp_golden: dict[str, dict[str, str]], log_dir: Path) -> dict[str, Any]:
    res: dict[str, Any] = {"pass": True, "arithmetic": "exact_lossless", "models": {}}
    for qkey in ("UD-Q5_K_XL", "UD-Q4_K_XL"):
        tok = tokenize_jobs_prompts(args.binary, models[qkey])
        jobs = [("code", tok["code"], 256), ("math", tok["math"], 256), ("prose", tok["prose"], 256),
                ("P2048_prose", bms.unique_long(tok["prose"], 2048, 2048), 4),
                ("P4096_prose", bms.unique_long(tok["prose"], 4096, 4096), 4)]
        common = dict(binary=args.binary, model=models[qkey], ctx=args.ctx, kv="f16", mode="lossless",
                      cards="0", campaign_cursor=args.cursor, timeout_s=args.timeout_s)
        plain = run_serve_arm(draft=None, env_extra={"B70_MUSE_DF2_GUMBEL": "0"}, extra_args=["--temp", "0"],
                              jobs=jobs, log_path=log_dir / f"golden_plain_{qkey}.log",
                              allow_early_eos_jobs={"P4096_prose"}, **common)
        df2 = run_serve_arm(draft=models["dflash-Q4_K_M"], env_extra={"B70_MUSE_DF2_GUMBEL": "1"},
                            extra_args=["--temp", "0", "--spec", "15"], jobs=[("math", tok["math"], 128)],
                            log_path=log_dir / f"golden_df2_{qkey}.log", **common)
        shas_ok, shas_info = compare_golden_shas(plain["jobs"], exp_golden[qkey], GOLDEN_KEYS)
        df2_sha_ok, df2_info = compare_golden_shas(df2["jobs"], {"math": exp_golden[qkey]["df2_ll_math_g128"]}, ["math"])
        df2_parity = ("math" in df2["jobs"] and "math" in plain["jobs"]
                      and df2["jobs"]["math"]["gen_ids"] == plain["jobs"]["math"]["gen_ids"][:128])
        ok = plain["gate_ok"] and df2["gate_ok"] and shas_ok and df2_sha_ok and df2_parity
        res["models"][qkey] = {
            "pass": ok, "shas_ok": shas_ok, "shas_info": shas_info, "df2_sha_ok": df2_sha_ok, "df2_info": df2_info,
            "df2_parity": df2_parity, "plain_gate_errors": plain["gate_errors"], "df2_gate_errors": df2["gate_errors"],
            "plain": strip_jobs(plain), "df2": strip_jobs(df2),
        }
        res["pass"] = res["pass"] and ok
        print(f"[golden] {qkey} pass={ok} shas_ok={shas_ok} df2_sha_ok={df2_sha_ok} df2_parity={df2_parity}", flush=True)
    return res


def run_iq_prefill_section(args: argparse.Namespace, models: dict[str, Path], log_dir: Path) -> dict[str, Any]:
    tok = tokenize_jobs_prompts(args.binary, models["GSQ-RCO-IQ3_XXS"])
    jobs = [("P2048", bms.unique_long(tok["prose"], 2048, 2048), 16)]
    rows = []
    for flag in ABBA_SEQ:
        r = run_serve_arm(binary=args.binary, model=models["GSQ-RCO-IQ3_XXS"], draft=None, ctx=args.ctx, kv="f16",
                          mode="balanced", cards="0",
                          env_extra={"B70_MUSE_IQ_STRIP_Q8P": flag, "B70_MUSE_IQ_STRIP_STATS": "1",
                                     "B70_MUSE_DF2_GUMBEL": "0"},
                          extra_args=["--temp", "0"], jobs=jobs, campaign_cursor=args.cursor,
                          log_path=log_dir / f"iq_prefill_abba_{flag}_{len(rows)}.log", timeout_s=args.timeout_s,
                          expected_iq_strip=flag)
        r["arithmetic"] = arithmetic_tag_for_iq(flag)
        rows.append(r)
        print(f"[iq_prefill] IQ_STRIP_Q8P={flag} gate_ok={r['gate_ok']} banner_iq={r['banner_iq_strip']} "
              f"dispatches={r['iq_strip_dispatches']} pf_tok_s={r['jobs']['P2048']['prefill_tok_s'] if 'P2048' in r['jobs'] else None} "
              f"vram={r['vram_gib']}", flush=True)
    pf_vals = [(r["jobs"]["P2048"]["prefill_tok_s"] or 0.0) if "P2048" in r["jobs"] else 0.0 for r in rows]
    rb_equal = ("P2048" in rows[0]["jobs"] and "P2048" in rows[3]["jobs"]
                and rows[0]["jobs"]["P2048"]["gen_ids"] == rows[3]["jobs"]["P2048"]["gen_ids"]
                and rows[0]["jobs"]["P2048"]["sha256"] == rows[3]["jobs"]["P2048"]["sha256"])
    rep_ok, rep_info = check_within_arm_repeatability(rows, ("P2048",))
    ok = all(r["gate_ok"] for r in rows) and all(v > 0 for v in pf_vals) and rb_equal and rep_ok
    # Matched baseline iq0 (flag=0, arm A0) jobs AND gate_ok retained for rollback section cross-comparison.
    args._iq0_ref = (rows[0]["jobs"], bool(rows[0]["gate_ok"]))
    summary = abba_summary(pf_vals) if ok else {"mean0": None, "mean1": None, "ratio": None}
    return {"pass": ok, "arithmetic": "balanced_abba(balanced_fp16_dpas/balanced_int8_strip)",
            "rollback_arithmetic": "balanced_fp16_dpas",
            "abba_order": list(ABBA_SEQ), "summary": summary,
            "arm0_arm3_greedy_sha_equal": rb_equal, "within_arm_repeatability": rep_info,
            "runs": [strip_jobs(r) for r in rows]}


def run_sampled_section(args: argparse.Namespace, models: dict[str, Path], log_dir: Path) -> dict[str, Any]:
    res: dict[str, Any] = {"pass": True, "arithmetic": "balanced", "models": {}}
    if not hasattr(args, "_g0_ref_by_model"):
        args._g0_ref_by_model = {}
    for mkey in ("GSQ-RCO-IQ3_XXS", "UD-Q5_K_XL"):
        tok = tokenize_jobs_prompts(args.binary, models[mkey])
        jobs = [(k, tok[k], 128) for k in ("code", "math", "prose")]
        rows = []
        arith = "balanced_s8_dpas" if mkey == "UD-Q5_K_XL" else "balanced_fp16_dpas"
        for flag in ABBA_SEQ:
            r = run_serve_arm(binary=args.binary, model=models[mkey], draft=models["dflash-Q4_K_M"], ctx=args.ctx,
                              kv="f16", mode="balanced", cards="0",
                              env_extra={"B70_MUSE_DF2_GUMBEL": flag, "B70_MUSE_DF2_GUMBEL_STATS": "1"},
                              extra_args=SAMPLE_ARGS, jobs=jobs,
                              campaign_cursor=args.cursor, log_path=log_dir / f"sampled_{mkey}_{flag}_{len(rows)}.log",
                              timeout_s=args.timeout_s)
            r["arithmetic"] = arith
            rows.append(r)
            print(f"[sampled] {mkey} GUMBEL={flag} gate_ok={r['gate_ok']} banner={r['banner_gumbel']} "
                  f"has_draft={r['banner_gumbel_has_draft']} vram={r['vram_gib']}", flush=True)
        vals_ok = True
        raw_vals: dict[str, list[float]] = {}
        for pkey in ("code", "math", "prose"):
            vals = [(r["jobs"][pkey]["decode_tok_s"] or 0.0) if pkey in r["jobs"] else 0.0 for r in rows]
            raw_vals[pkey] = vals
            vals_ok = vals_ok and all(v > 0 for v in vals)
        # Dispatch gates (banner + has_draft + df2 steps>0 + G1 gumbel dispatches>0 / G0 ==0) are inside evaluate_arm_gate.
        has_draft_ok = all(r.get("banner_gumbel_has_draft") == 1 for r in rows)
        rep_ok, rep_info = check_within_arm_repeatability(rows, ("code", "math", "prose"))
        # Cross-arm token equality is reported separately (never conflated with arithmetic labels or speed gate).
        cross_arm_eq = {f"arm{i}_vs_g0": check_token_parity(r["jobs"], rows[0]["jobs"])[0]
                        for i, r in enumerate(rows) if i != 0}
        ok = all(r["gate_ok"] for r in rows) and vals_ok and has_draft_ok and rep_ok
        per_prompt: dict[str, Any] = {}
        for pkey in ("code", "math", "prose"):
            per_prompt[pkey] = (abba_summary(raw_vals[pkey]) if ok
                                else {"mean0": None, "mean1": None, "ratio": None})
        m0 = statistics.mean(per_prompt[k]["mean0"] for k in per_prompt) if ok else None
        m1 = statistics.mean(per_prompt[k]["mean1"] for k in per_prompt) if ok else None
        res["models"][mkey] = {
            "pass": ok, "arithmetic": arith, "has_draft_ok": has_draft_ok,
            "within_arm_repeat_ok": rep_ok, "within_arm_repeatability": rep_info,
            "cross_arm_token_sha_equal_vs_g0": cross_arm_eq,
            "abba_order": list(ABBA_SEQ), "per_prompt": per_prompt,
            "mean_decode_tok_s_0": round(m0, 3) if m0 is not None else None,
            "mean_decode_tok_s_1": round(m1, 3) if m1 is not None else None,
            "mean_speedup_ratio": round(m1 / m0, 6) if ok and m0 else None,
            "runs": [strip_jobs(r) for r in rows],
        }
        args._g0_ref_by_model[mkey] = (rows[0]["jobs"], bool(rows[0]["gate_ok"]))
        res["pass"] = res["pass"] and ok
    return res


def run_ll_parity_section(args: argparse.Namespace, models: dict[str, Path], log_dir: Path) -> dict[str, Any]:
    res: dict[str, Any] = {"pass": True, "arithmetic": "exact_lossless", "models": {}}
    for mkey in ("UD-Q5_K_XL", "GSQ-RCO-IQ3_XXS"):
        tok = tokenize_jobs_prompts(args.binary, models[mkey])
        jobs = [(k, tok[k], 128) for k in ("code", "math", "prose")]
        arms = {}
        for tag, draft, gflag in (("plain", None, "0"), ("df2_g1", models["dflash-Q4_K_M"], "1"),
                                  ("df2_g0", models["dflash-Q4_K_M"], "0")):
            env_arm = {"B70_MUSE_DF2_GUMBEL": gflag}
            if draft is not None:
                env_arm["B70_MUSE_DF2_GUMBEL_STATS"] = "1"
            arms[tag] = run_serve_arm(
                binary=args.binary, model=models[mkey], draft=draft, ctx=args.ctx, kv="f16", mode="lossless",
                cards="0", env_extra=env_arm, extra_args=SAMPLE_ARGS, jobs=jobs,
                campaign_cursor=args.cursor, log_path=log_dir / f"ll_parity_{tag}_{mkey}.log", timeout_s=args.timeout_s)
        p_g1, e1 = check_token_parity(arms["plain"]["jobs"], arms["df2_g1"]["jobs"])
        p_g0, e0 = check_token_parity(arms["plain"]["jobs"], arms["df2_g0"]["jobs"])
        gates_ok = all(a["gate_ok"] for a in arms.values())
        ok = gates_ok and p_g1 and p_g0
        res["models"][mkey] = {
            "pass": ok, "arithmetic": "exact_lossless", "gates_ok": gates_ok,
            "plain_eq_df2_gumbel1_sha": p_g1, "parity_errors_g1": e1,
            "plain_eq_df2_gumbel0_sha": p_g0, "parity_errors_g0": e0,
            "shas_plain": {k: v["sha256"] for k, v in arms["plain"]["jobs"].items()},
            "shas_df2_g1": {k: v["sha256"] for k, v in arms["df2_g1"]["jobs"].items()},
            "runs": [strip_jobs(a) for a in arms.values()],
        }
        res["pass"] = res["pass"] and ok
        print(f"[ll_parity] {mkey} pass={ok} plain==df2(g1)={p_g1} plain==df2(g0)={p_g0}", flush=True)
    return res


def run_rollback_section(args: argparse.Namespace, models: dict[str, Path],
                         exp_golden: dict[str, dict[str, str]], log_dir: Path) -> dict[str, Any]:
    res: dict[str, Any] = {"pass": True, "arithmetic": "lossless_and_balanced_rollback", "checks": {}}
    common = dict(binary=args.binary, ctx=args.ctx, kv="f16", mode="lossless", cards="0",
                  campaign_cursor=args.cursor, timeout_s=args.timeout_s)
    for qkey in ("UD-Q5_K_XL", "UD-Q4_K_XL"):
        tok = tokenize_jobs_prompts(args.binary, models[qkey])
        r = run_serve_arm(model=models[qkey], draft=models["dflash-Q4_K_M"],
                          env_extra={"B70_MUSE_DF2_GUMBEL": "0", "B70_MUSE_IQ_STRIP_Q8P": "0"},
                          extra_args=["--temp", "0", "--spec", "15"],
                          jobs=[(k, tok[k], 256) for k in ("code", "math", "prose")],
                          log_path=log_dir / f"rollback_g0_golden_{qkey}.log", **common)
        shas_ok, info = compare_golden_shas(r["jobs"], exp_golden[qkey], ("code", "math", "prose"))
        ok = r["gate_ok"] and shas_ok and r["rc"] == 0 and r["new_faults"] == 0
        res["checks"][f"gumbel0_greedy_golden_{qkey}"] = {
            "pass": ok, "shas_ok": shas_ok, "info": info, "arithmetic": "exact_lossless", "run": strip_jobs(r)}
        res["pass"] = res["pass"] and ok

    # Matched Gumbel rollback vs g0 baseline (B70_MUSE_DF2_GUMBEL=0, identical model/mode/kv/args/prompts).
    # Reuse sampled section's g0 jobs when available, else run the matched g0 reference arm explicitly.
    mkey_g = "UD-Q5_K_XL"
    tok_g = tokenize_jobs_prompts(args.binary, models[mkey_g])
    jobs_g = [(k, tok_g[k], 128) for k in ("code", "math", "prose")]
    g0_cached = (getattr(args, "_g0_ref_by_model", {}) or {}).get(mkey_g)
    if g0_cached is not None:
        g0_ref_jobs, g0_ref_gate = g0_cached[0], bool(g0_cached[1])
    else:
        g0_ref = run_serve_arm(binary=args.binary, model=models[mkey_g], draft=models["dflash-Q4_K_M"],
                               ctx=args.ctx, kv="f16", mode="balanced", cards="0",
                               env_extra={"B70_MUSE_DF2_GUMBEL": "0", "B70_MUSE_DF2_GUMBEL_STATS": "1"},
                               extra_args=SAMPLE_ARGS, jobs=jobs_g,
                               campaign_cursor=args.cursor, log_path=log_dir / "rollback_g0_ref.log",
                               timeout_s=args.timeout_s)
        g0_ref_jobs, g0_ref_gate = g0_ref["jobs"], bool(g0_ref["gate_ok"])
    g_rb = run_serve_arm(binary=args.binary, model=models[mkey_g], draft=models["dflash-Q4_K_M"],
                         ctx=args.ctx, kv="f16", mode="balanced", cards="0",
                         env_extra={"B70_MUSE_DF2_GUMBEL": "0", "B70_MUSE_DF2_GUMBEL_STATS": "1"},
                         extra_args=SAMPLE_ARGS, jobs=jobs_g,
                         campaign_cursor=args.cursor, log_path=log_dir / "rollback_g0_matched.log",
                         timeout_s=args.timeout_s)
    g_match_ok, g_match_errs = check_token_parity(g_rb["jobs"], g0_ref_jobs)
    g_ok = bool(g_rb["gate_ok"] and g0_ref_gate and g_match_ok)
    res["checks"]["gumbel0_rollback_matches_g0"] = {
        "pass": g_ok, "g0_sha_equal": g_match_ok, "g0_ref_gate": g0_ref_gate, "g0_match_errors": g_match_errs,
        "arithmetic": "balanced_s8_dpas", "run": strip_jobs(g_rb)}
    res["pass"] = res["pass"] and g_ok

    # IQ strip rollback (=0, dispatches==0) compared against baseline iq0 (identical Balanced f16 P2048 job).
    tok_iq = tokenize_jobs_prompts(args.binary, models["GSQ-RCO-IQ3_XXS"])
    jobs_iq = [("P2048", bms.unique_long(tok_iq["prose"], 2048, 2048), 16)]
    iq0_cached = getattr(args, "_iq0_ref", None)
    if iq0_cached is not None:
        iq0_jobs, iq0_ref_gate = iq0_cached[0], bool(iq0_cached[1])
    else:
        iq0_ref = run_serve_arm(binary=args.binary, model=models["GSQ-RCO-IQ3_XXS"], draft=None, ctx=args.ctx, kv="f16",
                                mode="balanced", cards="0",
                                env_extra={"B70_MUSE_IQ_STRIP_Q8P": "0", "B70_MUSE_IQ_STRIP_STATS": "1",
                                           "B70_MUSE_DF2_GUMBEL": "0"},
                                extra_args=["--temp", "0"], jobs=jobs_iq,
                                campaign_cursor=args.cursor, log_path=log_dir / "rollback_iq0_ref.log",
                                timeout_s=args.timeout_s, expected_iq_strip="0")
        iq0_jobs, iq0_ref_gate = iq0_ref["jobs"], bool(iq0_ref["gate_ok"])
    bal_rb = run_serve_arm(binary=args.binary, model=models["GSQ-RCO-IQ3_XXS"], draft=None, ctx=args.ctx, kv="f16",
                           mode="balanced", cards="0",
                           env_extra={"B70_MUSE_IQ_STRIP_Q8P": "0", "B70_MUSE_IQ_STRIP_STATS": "1",
                                      "B70_MUSE_DF2_GUMBEL": "0"},
                           extra_args=["--temp", "0"], jobs=jobs_iq,
                           campaign_cursor=args.cursor, log_path=log_dir / "rollback_iq0_balanced.log",
                           timeout_s=args.timeout_s, expected_iq_strip="0")
    iq_match_ok, iq_match_errs = check_token_parity(bal_rb["jobs"], iq0_jobs)
    iq_ok = bool(bal_rb["gate_ok"] and iq0_ref_gate and iq_match_ok)
    res["checks"]["iq_strip_0_rollback"] = {
        "pass": iq_ok, "iq0_sha_equal": iq_match_ok, "iq0_ref_gate": iq0_ref_gate, "iq0_match_errors": iq_match_errs,
        "arithmetic": "balanced_fp16_dpas", "run": strip_jobs(bal_rb)}
    res["pass"] = res["pass"] and iq_ok
    print(f"[rollback] pass={res['pass']}", flush=True)
    return res


def run_self_test() -> int:
    checks = failures = 0

    def ck(cond: bool, what: str) -> None:
        nonlocal checks, failures
        checks += 1
        if not cond:
            failures += 1
            print(f"SELF_TEST_FAIL {what}")

    ck(set(DEFAULT_MODEL_PATHS) == {"UD-Q5_K_XL", "UD-Q4_K_XL", "GSQ-RCO-IQ3_XXS", "dflash-Q4_K_M"}, "4 model keys")
    for k, rel in DEFAULT_MODEL_PATHS.items():
        p = MODELS_ROOT / rel
        ck(str(p).startswith(str(MODELS_ROOT) + "/") and p.suffix == ".gguf" and p.is_file(), f"{k} path on disk")

    with tempfile.TemporaryDirectory(prefix="muse_2ap_selftest_") as td:
        pa, pb = Path(td) / "bin_a", Path(td) / "bin_b"
        pa.write_bytes(b"fake-binary-123")
        pb.write_bytes(b"fake-binary-123")
        ck(verify_matching_binary_shas(pa, pb) == hashlib.sha256(b"fake-binary-123").hexdigest(), "matching binary SHAs")
        pb.write_bytes(b"fake-binary-456")
        for bad_a, bad_b, exc_type in ((pa, pb, RuntimeError), (pa, Path(td) / "missing", FileNotFoundError)):
            try:
                verify_matching_binary_shas(bad_a, bad_b)
                ck(False, f"must raise {exc_type.__name__}")
            except exc_type:
                ck(True, f"raises {exc_type.__name__}")
        fixture = Path(td) / "receipt.md"
        fixture.write_text(
            "- **`UD-Q5_K_XL`:** `aaaaaaaaaaaa`, `bbbbbbbbbbbb`, `cccccccccccc`, `dddddddddddd`, `eeeeeeeeeeee`, `df2=ffffffffffff`\n"
            "- **`UD-Q4_K_XL`:** `111111111111`, `222222222222`, `333333333333`, `444444444444`, `555555555555`, `df2=666666666666`\n",
            encoding="utf-8")
        parsed = load_golden_shas_from_receipt(fixture)
        ck(parsed["UD-Q5_K_XL"]["code"] == "aaaaaaaaaaaa" and parsed["UD-Q5_K_XL"]["df2_ll_math_g128"] == "ffffffffffff", "fixture Q5")
        fixture.write_text("bad", encoding="utf-8")
        try:
            load_golden_shas_from_receipt(fixture)
            ck(False, "malformed golden markdown must raise")
        except ValueError:
            ck(True, "malformed golden markdown raises ValueError")

    real_g = load_golden_shas_from_receipt(WAVE2AO_RECEIPT)
    ck(real_g["UD-Q5_K_XL"] == {
        "code": "dfddca5525e4", "math": "6b8fa94bc693", "prose": "2876ef1b54c0",
        "P2048_prose": "72bbf20b2ce6", "P4096_prose": "e3e04cea2f5e", "df2_ll_math_g128": "41873888adcf"}, "wave2ao Q5 SHAs")
    ck(real_g["UD-Q4_K_XL"] == {
        "code": "6c48b26035f1", "math": "99a6573e921d", "prose": "8696824e2324",
        "P2048_prose": "0f095ae84a0d", "P4096_prose": "e3e04cea2f5e", "df2_ll_math_g128": "580691e9c241"}, "wave2ao Q4 SHAs")
    ck(sha_ids([1, 2, 3]) == hashlib.sha256(b"1,2,3").hexdigest(), "sha_ids CSV sha256")

    s1 = [10, 11, 12]
    a_j = {"code": {"gen_ids": s1, "sha256": sha_ids(s1), "sha12": sha_ids(s1)[:12], "gen_tokens": 3}}
    b_j = json.loads(json.dumps(a_j))
    ck(check_token_parity(a_j, b_j)[0], "parity positive")
    b_j["code"]["gen_ids"] = [10, 99, 12]
    b_j["code"]["sha256"] = sha_ids([10, 99, 12])
    ck(not check_token_parity(a_j, b_j)[0], "one-token diff fails exact parity")
    b_j["code"]["sha256"] = a_j["code"]["sha256"]
    ck(not check_token_parity(a_j, b_j)[0], "gen_ids mismatch caught even with forged SHA field")
    ck(compare_golden_shas({"code": {"sha12": "abcabcabcabc"}}, {"code": "abcabcabcabc"}, ("code",))[0], "golden sha12 match")
    ck(not compare_golden_shas({"code": {"sha12": "abcabcabcabd"}}, {"code": "abcabcabcabc"}, ("code",))[0], "golden sha12 mismatch")
    ck(list(ABBA_SEQ) == ["0", "1", "1", "0"], "ABBA 0->1->1->0")
    ck(abba_summary([10.0, 12.0, 12.0, 10.0]) == {"mean0": 10.0, "mean1": 12.0, "ratio": 1.2}, "ABBA summary exact")
    for bad_vals in ([1.0, 2.0], [0.0, 1.0, 1.0, 1.0]):
        try:
            abba_summary(bad_vals)
            ck(False, f"bad ABBA values {bad_vals} must raise")
        except ValueError:
            ck(True, "bad ABBA values raise")

    # Complete Xe fault regex fixtures (isolated strings; Timedout job and Xe device coredump must match).
    ck(count_fault_lines("task hung for 3s\nUnicode hangul\n") == [], "benign hang strings ignored")
    fault_fixture = (
        "xe: Fault response: -EFAULT\nEngine memory CAT error [18]\n"
        "Timedout job 1234 on ring\nXe device coredump has been created\n"
    )
    ck(len(count_fault_lines(fault_fixture)) == 4, "all 4 Xe fault lines (incl. Timedout job & coredump) counted")
    tot_sf, ok_sf = combine_fault_totals(0, 1, True)
    ck(tot_sf == 1 and not ok_sf, "stderr-only fault never shows total 0 and fails gate")
    tot_j, ok_j = combine_fault_totals(-1, 0, False)
    ck(tot_j != 0 and not ok_j, "failed journal query never shows total 0 or passes")
    ck(combine_fault_totals(0, 0, True) == (0, True), "zero faults both channels pass")

    with tempfile.TemporaryDirectory(prefix="muse_2ap_log_") as td:
        lp = Path(td) / "engine.log"
        # Multi-request log: real graph format [Muse] DFlash-2 steps=... guessed=... kept=... — must take FINAL record.
        lp.write_text(
            "[Muse] df2_gumbel=on (B70_MUSE_DF2_GUMBEL=1, pool=64, has_draft=1, tree_temp=1.000)\n"
            "[Muse] IQ strip: iq_strip_q8p=1 (min_m=16, active=1, iq_mats=10, k23_mats=2)\n"
            "VRAM = 22.63 GiB\n"
            "[Muse] DFlash-2 steps=100 guessed=400 kept=200 prefix=50,20\n"
            "[Muse] DFlash-2 steps=10 guessed=90 kept=30 prefix=5\n"
            "VRAM = 23.10 GiB\n"
            "[Muse] iq_strip_stats: dispatches=14\n"
            "[Muse] DFlash-2 steps=37 guessed=529 kept=90 prefix=12,4\n"
            "[Muse] df2_gumbel_stats: dispatches=3\n"
            "[Muse] df2_gumbel_stats: dispatches=19\n",
            encoding="utf-8")
        det = parse_log_details(lp)
        ck(det["vram_gib"] == 23.10 and det["banner_gumbel"] == "on" and det["banner_gumbel_env"] == 1, "log meta + banner")
        ck(det["banner_gumbel_has_draft"] == 1 and det["banner_iq_strip"] == 1 and det["iq_strip_dispatches"] == 14,
           "has_draft and IQ strip banner/dispatch counts parsed")
        ck(det["gumbel_dispatches"] == 19, "final df2_gumbel_stats dispatches line chosen via [-1]")
        ck(det["stderr_faults"] == 0 and not det["oom"], "clean multi-request log has 0 stderr faults")
        ck(det["last_accept"] == [90, 529] and det["df2_stats_final"]["steps"] == 37
           and det["df2_stats_final"]["guessed"] == 529 and det["df2_stats_final"]["kept"] == 90,
           "final df2_stats record chosen via findall()[-1], not first .search()")
        ck(math.isclose(det["accept_rate"], 90.0 / 529.0, rel_tol=1e-12)
           and math.isclose(det["tok_per_step"], 127.0 / 37.0, rel_tol=1e-12)
           and math.isclose(det["last_tok_per_step"], 127.0 / 37.0, rel_tol=1e-12),
           "exact accept_rate and tok/step derived from final steps/guessed/kept")

        # has_draft in another position inside banner parentheses must also parse.
        lp2 = Path(td) / "order2.log"
        lp2.write_text(
            "[Muse] df2_gumbel=off (has_draft=0, tree_temp=1.000, B70_MUSE_DF2_GUMBEL=0)\n"
            "[Muse] IQ strip: iq_strip_q8p=0, min_M=16\n"
            "[Muse] iq_strip_stats: dispatches=0\n"
            f"GPU error: Timedout job and Xe device coredump has been created\n",
            encoding="utf-8")
        d2 = parse_log_details(lp2)
        ck(d2["banner_gumbel"] == "off" and d2["banner_gumbel_env"] == 0 and d2["banner_gumbel_has_draft"] == 0,
           "alternate has_draft field order parsed")
        ck(d2["banner_iq_strip"] == 0 and d2["iq_strip_dispatches"] == 0 and d2["stderr_faults"] == 1,
           "IQ off banner + zero dispatches + new fault signature in stderr counted")

    df2_st = {"steps": 37, "guessed": 529, "kept": 90}
    good_row = {
        "rc": 0, "new_faults": 0, "journal_faults": 0, "stderr_faults": 0, "vram_gib": 22.5, "oom": False,
        "banner_gumbel": "on", "banner_gumbel_env": 1, "banner_gumbel_has_draft": 1, "error": None, "close_error": None,
        "df2_stats": df2_st, "df2_stats_final": df2_st,
        "jobs": {"code": {"sha256": sha_ids([1, 2]), "sha12": sha_ids([1, 2])[:12], "gen_tokens": 2, "gen_ids": [1, 2],
                         "gen_limit": 2}}}
    ck(evaluate_arm_gate(good_row, "1", expected_has_draft=1)[0], "clean arm row passes gate")
    for patch_row in ({"rc": 1}, {"new_faults": 1}, {"stderr_faults": 1}, {"journal_faults": 1}, {"vram_gib": 30.11},
                      {"vram_gib": None}, {"oom": True}, {"timed_out": True}, {"forced_termination": True},
                      {"banner_gumbel": "off", "banner_gumbel_env": 0}, {"banner_gumbel": None},
                      {"banner_gumbel_has_draft": 0}):
        ck(not evaluate_arm_gate({**good_row, **patch_row}, "1", expected_has_draft=1)[0], f"gate rejects {patch_row}")
    ck(evaluate_arm_gate(dict(good_row, vram_gib=30.1), "1")[0], "VRAM 30.1 exact boundary allowed")
    bad_sha = json.loads(json.dumps(good_row))
    bad_sha["jobs"]["code"]["sha256"] = "zz"
    ck(not evaluate_arm_gate(bad_sha, "1")[0], "bad sha rejected")
    # Exact requested generation length: early EOS / short generation must be rejected.
    short_row = json.loads(json.dumps(good_row))
    short_row["jobs"]["code"].update({"gen_tokens": 1, "gen_ids": [1], "eos": True})
    short_row["jobs"]["code"]["sha256"] = sha_ids([1])
    short_row["jobs"]["code"]["sha12"] = sha_ids([1])[:12]
    ck(not evaluate_arm_gate(short_row, "1")[0], "early EOS (n_gen < gen_limit) rejected")
    ck(not evaluate_arm_gate(good_row, "1", expected_gen=5)[0], "explicit expected_gen mismatch rejected")
    ck(evaluate_arm_gate(good_row, "1", expected_gen=2)[0], "explicit expected_gen exact match accepted")

    # IQ strip gate fixtures: banner AND B70_MUSE_IQ_STRIP_STATS dispatches (>0 for =1, ==0 for =0).
    iq_on_row = {**good_row, "banner_iq_strip": 1, "iq_strip_dispatches": 5}
    iq_off_row = {**good_row, "banner_iq_strip": 0, "iq_strip_dispatches": 0}
    ck(evaluate_arm_gate(iq_on_row, None, expected_iq_strip="1")[0], "IQ strip on with dispatches>0 passes")
    ck(not evaluate_arm_gate({**iq_on_row, "iq_strip_dispatches": 0}, None, expected_iq_strip="1")[0],
       "IQ strip on with dispatches==0 fails")
    ck(not evaluate_arm_gate({**iq_on_row, "iq_strip_dispatches": None}, None, expected_iq_strip="1")[0],
       "IQ strip on with missing stats fails")
    ck(evaluate_arm_gate(iq_off_row, None, expected_iq_strip="0")[0], "IQ strip off with dispatches==0 passes")
    ck(not evaluate_arm_gate({**iq_off_row, "iq_strip_dispatches": 2}, None, expected_iq_strip="0")[0],
       "IQ strip off with dispatches>0 fails")
    ck(not evaluate_arm_gate({**iq_on_row, "banner_iq_strip": 0}, None, expected_iq_strip="1")[0],
       "IQ strip banner mismatch fails even with dispatches>0")

    # Strict fault keys: missing or non-int new_faults / stderr_faults must fail closed (no .get(..., 0) fallback).
    for fk in ("new_faults", "stderr_faults"):
        r_missing = {k: v for k, v in good_row.items() if k != fk}
        ck(not evaluate_arm_gate(r_missing, "1", expected_has_draft=1)[0], f"missing {fk} rejected")
        ck(not evaluate_arm_gate({**good_row, fk: None}, "1", expected_has_draft=1)[0], f"None {fk} rejected")

    # Real Gumbel dispatch gate: G1 dispatches>0, G0 dispatches==0, missing stats fail closed for both.
    ck(evaluate_arm_gate({**good_row, "gumbel_dispatches": 4}, "1", expected_has_draft=1,
                         expected_gumbel_dispatches="1")[0], "G1 with dispatches>0 passes")
    ck(not evaluate_arm_gate({**good_row, "gumbel_dispatches": 0}, "1", expected_has_draft=1,
                             expected_gumbel_dispatches="1")[0], "G1 with dispatches==0 fails")
    ck(not evaluate_arm_gate(good_row, "1", expected_has_draft=1,
                             expected_gumbel_dispatches="1")[0], "G1 with missing gumbel_dispatches fails")
    g0_row = {**good_row, "banner_gumbel": "off", "banner_gumbel_env": 0}
    ck(evaluate_arm_gate({**g0_row, "gumbel_dispatches": 0}, "0", expected_has_draft=1,
                         expected_gumbel_dispatches="0")[0], "G0 with dispatches==0 passes")
    ck(not evaluate_arm_gate({**g0_row, "gumbel_dispatches": 2}, "0", expected_has_draft=1,
                             expected_gumbel_dispatches="0")[0], "G0 with dispatches>0 fails")
    ck(not evaluate_arm_gate(g0_row, "0", expected_has_draft=1,
                             expected_gumbel_dispatches="0")[0], "G0 with missing gumbel_dispatches fails")

    # Real DF2 activity gate: steps==0, steps missing, or df2_stats missing all fail on DF2 arms.
    ck(not evaluate_arm_gate({**good_row, "df2_stats": {**df2_st, "steps": 0},
                              "df2_stats_final": {**df2_st, "steps": 0}}, "1", expected_has_draft=1)[0],
       "df2_stats steps==0 fails DF2 gate")
    ck(not evaluate_arm_gate({**good_row, "df2_stats": {"guessed": 10}, "df2_stats_final": None}, "1",
                             expected_has_draft=1)[0], "df2_stats steps missing fails DF2 gate")
    r_no_df2 = {k: v for k, v in good_row.items() if k not in ("df2_stats", "df2_stats_final")}
    ck(not evaluate_arm_gate(r_no_df2, "1", expected_has_draft=1)[0], "missing df2_stats fails DF2 arm")
    ck(evaluate_arm_gate(r_no_df2, None, require_df2=False)[0],
       "missing df2_stats allowed on plain non-DF2 arm")

    # @@READY mode / spec / mtp validation.
    ok_ready = "@@READY arch=muse-glimmer kv=f16 tp=1 slots=1 mtp=6 mtp_adaptive=1 tok=1 spec=dflash2 mode=balanced"
    ck(validate_ready_config(ok_ready, "balanced", True, SAMPLE_ARGS) == [], "valid DF2 @@READY accepted")
    ck(validate_ready_config("@@READY mode=balanced mtp=0 spec=none", "balanced", False, ["--temp", "0"]) == [],
       "valid plain @@READY accepted")
    for bad_ready, m, hd, ea in (
        ("@@READY mode=lossless mtp=6 spec=dflash2", "balanced", True, SAMPLE_ARGS),
        ("@@READY mode=balanced mtp=6 spec=none", "balanced", True, SAMPLE_ARGS),
        ("@@READY mode=balanced mtp=7 spec=dflash2", "balanced", True, ["--spec", "15"]),
        ("@@READY mode=balanced mtp=6 spec=dflash2", "balanced", True, ["--spec", "15"]),
        ("@@READY mode=balanced mtp=0 spec=dflash2", "balanced", True, SAMPLE_ARGS),
        ("@@READY mode=balanced spec=dflash2", "balanced", True, SAMPLE_ARGS),
        ("@@READY mode=balanced mtp=4 spec=lookup", "balanced", False, ["--temp", "0"]),
        ("@@READY mode=balanced mtp=3 spec=dflash2", "balanced", False, ["--temp", "0"]),
    ):
        ck(bool(validate_ready_config(bad_ready, m, hd, ea)), f"@@READY mismatch rejected: {bad_ready}")

    # Within-arm repeatability fixtures (A0==A1 and B0==B1).
    def mk_j(v: int) -> dict[str, Any]:
        ids = [v, v + 1]
        return {"gen_ids": ids, "sha256": sha_ids(ids), "sha12": sha_ids(ids)[:12], "gen_tokens": 2}

    rep_rows_ok = [{"jobs": {"x": mk_j(10)}}, {"jobs": {"x": mk_j(20)}},
                   {"jobs": {"x": mk_j(20)}}, {"jobs": {"x": mk_j(10)}}]
    ck(check_within_arm_repeatability(rep_rows_ok, ("x",))[0], "A0==A1 and B0==B1 passes")
    rep_rows_b_bad = json.loads(json.dumps(rep_rows_ok))
    rep_rows_b_bad[2]["jobs"]["x"] = mk_j(21)
    rok_b, rinfo_b = check_within_arm_repeatability(rep_rows_b_bad, ("x",))
    ck(not rok_b and rinfo_b["a0_eq_a1"] and not rinfo_b["b0_eq_b1"], "B0!=B1 caught independently")

    # Sections argument strictness & dedup.
    ck(parse_sections_arg("all") == list(ALL_SECTIONS), "--sections all")
    ck(parse_sections_arg("iq_prefill, sampled ,iq_prefill") == ["iq_prefill", "sampled"], "sections dedup + trim")
    for bad_sec in ("", "   ", ",", "golden,", ",golden", "nope"):
        try:
            parse_sections_arg(bad_sec)
            ck(False, f"--sections {bad_sec!r} must fail")
        except ValueError:
            ck(True, f"--sections {bad_sec!r} fails closed")

    # Environment sanitization & forced single-card ZE_AFFINITY_MASK=0 and B70_PROMPT_LOOKUP=0.
    saved_env = dict(os.environ)
    try:
        for k in SANITIZED_ENV_KEYS:
            os.environ[k] = "1" if k != "B70_MUSE_DF2_GUMBEL_TEMP" else "1.7"
        os.environ["ZE_AFFINITY_MASK"] = "3"
        env = make_clean_env({"B70_MUSE_DF2_GUMBEL": "1", "ZE_AFFINITY_MASK": "5", "B70_PROMPT_LOOKUP": "7"})
        for k in SANITIZED_ENV_KEYS:
            if k == "B70_MUSE_DF2_GUMBEL":
                ck(env.get(k) == "1", "explicit arm extra applied for GUMBEL")
            elif k in ("B70_MUSE_HYBRID_KV", "B70_MUSE_GLOBAL_KV_FP4", "B70_PROMPT_LOOKUP"):
                ck(env.get(k) == "0", f"inherited {k} sanitized to forced 0")
            else:
                ck(k not in env, f"inherited {k} sanitized")
        ck(env.get("ZE_AFFINITY_MASK") == "0", "ZE_AFFINITY_MASK forced to 0")
        ck(env.get("B70_PROMPT_LOOKUP") == "0", "B70_PROMPT_LOOKUP forced to 0 even against explicit extra override")
        ck(env.get("B70_MUSE_HYBRID_KV") == "0" and env.get("B70_MUSE_FAST_LOAD") == "1" and env.get("B70_PROF") == "0",
           "clean baseline env keys preserved")
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
    ck(arithmetic_tag_for_iq("1") == "balanced_int8_strip" and arithmetic_tag_for_iq("0") == "balanced_fp16_dpas",
       "balanced arithmetic tags never claim exact_lossless")

    # Deadline-bounded nonblocking write fixtures (isolated pipe, no GPU).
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
            ck(False, "write on full pipe must time out")
        except TimeoutError:
            ck(True, "full pipe nonblocking write raises TimeoutError at deadline")
        ck(time.monotonic() - t_w < 2.0, "write timeout bounded promptly")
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

    g_ns = globals()
    orig_health_fn = g_ns["check_idle_and_health"]
    health_calls: list[str] = []
    try:
        g_ns["check_idle_and_health"] = lambda cur: health_calls.append(cur)
        with tempfile.TemporaryDirectory(prefix="muse_2ap_close_") as td:
            lp_close = Path(td) / "close.log"
            lp_close.write_text("", encoding="utf-8")

            # Live fault detection latches self.latched_fault before raising.
            lp_fault = Path(td) / "fault.log"
            lp_fault.write_text("xe: Fault response: -EFAULT\n", encoding="utf-8")
            db_lat = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_fault, "selftest-cursor",
                                        expected_kv="f16", expected_tp=1, skip_live_journal=True)
            try:
                db_lat.check_live_faults()
                ck(False, "check_live_faults must raise on stderr fault line")
            except GpuFaultError:
                ck(db_lat.latched_fault is not None, "check_live_faults latches self.latched_fault")

            # Shutdown bounded by deadline: child ignoring Q is force-terminated and reaped.
            db = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_close, "selftest-cursor",
                                    expected_kv="f16", expected_tp=1, close_timeout_s=0.4, skip_live_journal=True)
            proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            try:
                db.proc = proc
                t_c = time.monotonic()
                rc_c = db.close()
                ck(db.forced_termination and db.timed_out, "unresponsive worker flagged forced_termination + timed_out")
                ck(proc.poll() is not None and rc_c is not None, "force-terminated worker reaped with returncode")
                ck(time.monotonic() - t_c < 8.0, "shutdown completed promptly under bounded deadline")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)

            # Bounded Q write must NOT call check_live_faults() first: responsive worker exits 0 even with fault latched.
            db_q = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_close, "selftest-cursor",
                                      expected_kv="f16", expected_tp=1, close_timeout_s=5.0, skip_live_journal=True)
            proc_q = subprocess.Popen(
                [sys.executable, "-c", "import sys\nfor line in sys.stdin:\n    if line.strip() == 'Q': sys.exit(0)\n"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            def _forbid_check() -> None:
                raise AssertionError("check_live_faults called before/during prompt Q shutdown")
            try:
                db_q.proc = proc_q
                db_q.latched_fault = GpuFaultError("pre-existing latched fault")
                db_q.check_live_faults = _forbid_check  # type: ignore[method-assign]
                rc_q = db_q.close()
                ck(rc_q == 0 and not db_q.forced_termination, "bounded Q shuts down cleanly without prior fault check")
                ck(proc_q.poll() is not None and db_q.proc is None, "Q shutdown reaped child and cleared self.proc")
            finally:
                if proc_q.poll() is None:
                    proc_q.kill()
                    proc_q.wait(timeout=5)

            # Poll-loop GpuFaultError: latches, records, breaks immediately to terminate/kill and reaps.
            db_p = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_close, "selftest-cursor",
                                      expected_kv="f16", expected_tp=1, close_timeout_s=4.0, skip_live_journal=True)
            proc_p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            def _raise_poll_fault() -> None:
                raise GpuFaultError("injected poll fault", journal_faults=2)
            try:
                db_p.proc = proc_p
                db_p.check_live_faults = _raise_poll_fault  # type: ignore[method-assign]
                t_p = time.monotonic()
                db_p.close()
                ck(db_p.latched_fault is not None and db_p.close_poll_error is not None,
                   "poll GpuFaultError latched and close_poll_error recorded")
                ck(db_p.forced_termination and not db_p.timed_out and proc_p.poll() is not None and
                   time.monotonic() - t_p < 3.5, "poll fault breaks immediately to forced reap")
            finally:
                if proc_p.poll() is None:
                    proc_p.kill()
                    proc_p.wait(timeout=5)

            # Poll-loop generic Exception: also caught (not only GpuFaultError), recorded, reaped.
            db_e = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_close, "selftest-cursor",
                                      expected_kv="f16", expected_tp=1, close_timeout_s=4.0, skip_live_journal=True)
            proc_e = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            def _raise_poll_exc() -> None:
                raise RuntimeError("generic poll error")
            try:
                db_e.proc = proc_e
                db_e.check_live_faults = _raise_poll_exc  # type: ignore[method-assign]
                t_e = time.monotonic()
                db_e.close()
                ck(db_e.close_poll_error is not None and "generic poll error" in db_e.close_poll_error
                   and proc_e.poll() is not None and time.monotonic() - t_e < 3.5,
                   "generic Exception in close poll recorded and reaped promptly")
            finally:
                if proc_e.poll() is None:
                    proc_e.kill()
                    proc_e.wait(timeout=5)

            # Poll-loop throttle: >= 1.0s between check_live_faults() calls (child exits on its own after ~2.1s).
            db_t = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_close, "selftest-cursor",
                                      expected_kv="f16", expected_tp=1, close_timeout_s=6.0, skip_live_journal=True)
            proc_t = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2.1)"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            ts_calls: list[float] = []
            orig_clf = db_t.check_live_faults
            def _timed_clf() -> None:
                ts_calls.append(time.monotonic())
                orig_clf()
            try:
                db_t.proc = proc_t
                db_t.check_live_faults = _timed_clf  # type: ignore[method-assign]
                rc_t = db_t.close()
                gaps = [b - a for a, b in zip(ts_calls, ts_calls[1:])]
                ck(rc_t == 0 and not db_t.forced_termination and 1 <= len(ts_calls) <= 3
                   and all(g >= 0.99 for g in gaps),
                   f"close poll throttled >=1s (calls={len(ts_calls)}, gaps={gaps})")
            finally:
                if proc_t.poll() is None:
                    proc_t.kill()
                    proc_t.wait(timeout=5)

            # check_idle_and_health failure is surfaced (raised), after reaping, never swallowed.
            db_h = DeadlineBenchServe(["python3", "-c", "pass"], {}, lp_close, "selftest-cursor",
                                      expected_kv="f16", expected_tp=1, close_timeout_s=2.0, skip_live_journal=True)
            proc_h = subprocess.Popen([sys.executable, "-c", "pass"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            def _bad_health(cur: str) -> None:
                raise RuntimeError("idle/health failed")
            try:
                db_h.proc = proc_h
                g_ns["check_idle_and_health"] = _bad_health
                raised_h = False
                try:
                    db_h.close()
                except RuntimeError as exc:
                    raised_h = "idle/health failed" in str(exc)
                ck(raised_h and proc_h.poll() is not None, "close surfaces check_idle_and_health failure after reaping")
                g_ns["check_idle_and_health"] = lambda cur: health_calls.append(cur)
            finally:
                g_ns["check_idle_and_health"] = orig_health_fn
                if proc_h.poll() is None:
                    proc_h.kill()
                    proc_h.wait(timeout=5)
            ck(len(health_calls) >= 5, "close ran check_idle_and_health on each normal test close")
    finally:
        g_ns["check_idle_and_health"] = orig_health_fn

    # Cached failed rollback reference gate_ok must propagate (never treated as passing when SHAs match).
    orig_rsa, orig_tjp, orig_cgs = g_ns["run_serve_arm"], g_ns["tokenize_jobs_prompts"], g_ns["compare_golden_shas"]
    ref_calls: list[str] = []

    def _fake_rb_arm(**kw: Any) -> dict[str, Any]:
        ref_calls.append(Path(kw["log_path"]).name)
        jj = {}
        for name, _ids, gn in kw["jobs"]:
            ids = [11, 22]
            jj[name] = {"gen_ids": ids, "sha256": sha_ids(ids), "sha12": sha_ids(ids)[:12], "gen_tokens": gn}
        return {"jobs": jj, "gate_ok": True, "rc": 0, "new_faults": 0}

    g_ref_jobs = {k: {"gen_ids": [11, 22], "sha256": sha_ids([11, 22])} for k in ("code", "math", "prose")}
    iq_ref_jobs = {"P2048": {"gen_ids": [11, 22], "sha256": sha_ids([11, 22])}}
    models_stub = {k: Path("/tmp") / f"{k}.gguf" for k in DEFAULT_MODEL_PATHS}
    try:
        g_ns["run_serve_arm"] = _fake_rb_arm
        g_ns["tokenize_jobs_prompts"] = lambda b, m: {"code": [1], "math": [2], "prose": [3]}
        g_ns["compare_golden_shas"] = lambda jobs, exp, keys: (True, {})
        for cached_gate, want_ok in ((False, False), (True, True)):
            ref_calls.clear()
            a_rb = argparse.Namespace(ctx=8192, timeout_s=10.0, cursor="c", binary=Path("/bin/true"),
                                      _g0_ref_by_model={"UD-Q5_K_XL": (g_ref_jobs, cached_gate)},
                                      _iq0_ref=(iq_ref_jobs, cached_gate))
            r_rb = run_rollback_section(a_rb, models_stub,
                                        {"UD-Q5_K_XL": {}, "UD-Q4_K_XL": {}},
                                        Path(tempfile.gettempdir()))
            ck(r_rb["checks"]["gumbel0_rollback_matches_g0"]["pass"] is want_ok
               and r_rb["checks"]["iq_strip_0_rollback"]["pass"] is want_ok
               and r_rb["checks"]["gumbel0_greedy_golden_UD-Q5_K_XL"]["pass"] is True,
               f"rollback propagates cached ref gate_ok={cached_gate} independently of token match")
            ck("rollback_g0_ref.log" not in ref_calls and "rollback_iq0_ref.log" not in ref_calls,
               "cached rollback reference not re-run when cached entry exists")
    finally:
        g_ns["run_serve_arm"], g_ns["tokenize_jobs_prompts"], g_ns["compare_golden_shas"] = orig_rsa, orig_tjp, orig_cgs

    # run_serve_arm: inter-arm delayed fault preflight, cancellation propagation, @@READY wiring (all CPU-faked).
    orig_serve_cls = g_ns["DeadlineBenchServe"]
    orig_jf = g_ns["journal_faults_since_or_raise"]
    orig_jcur = bms.journal_cursor

    class _FakeServe:
        instances: list["_FakeServe"] = []
        ready_text = "@@READY mode=balanced mtp=6 spec=dflash2"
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
            return self

        def generate(self, ids: list[int], count: int, timeout_s: float) -> dict[str, Any]:
            self.generated += 1
            if _FakeServe.gen_exc is not None:
                raise _FakeServe.gen_exc
            raise RuntimeError("unexpected generate call")

        def close(self) -> int:
            self.closed += 1
            return 0

    arm_kw = dict(binary=Path("/bin/true"), model=Path("/tmp/m.gguf"), draft=Path("/tmp/d.gguf"),
                  ctx=8192, kv="f16", mode="balanced", cards="0",
                  env_extra={"B70_MUSE_DF2_GUMBEL": "1", "B70_MUSE_DF2_GUMBEL_STATS": "1"},
                  extra_args=SAMPLE_ARGS, jobs=[("code", [1, 2], 4)], campaign_cursor="camp-cursor",
                  log_path=Path(tempfile.gettempdir()) / "muse_2ap_selftest_fake_arm.log", timeout_s=10.0)
    try:
        bms.journal_cursor = lambda: "arm-cursor"  # type: ignore[assignment]
        g_ns["DeadlineBenchServe"] = _FakeServe

        # (a) Delayed fault between arms since campaign_cursor aborts BEFORE launching the worker.
        _FakeServe.instances.clear()
        g_ns["journal_faults_since_or_raise"] = lambda cur: ["xe: Fault response: -EFAULT"] if cur == "camp-cursor" else []
        try:
            run_serve_arm(**arm_kw)
            ck(False, "delayed pre-arm journal fault must raise GpuFaultError")
        except GpuFaultError:
            ck(len(_FakeServe.instances) == 0, "delayed pre-arm fault aborts before worker launch")

        # (b) KeyboardInterrupt / SystemExit are NEVER swallowed into fail-closed rows: worker closed, exception propagates.
        g_ns["journal_faults_since_or_raise"] = lambda cur: []
        for exc_obj, exc_typ in ((KeyboardInterrupt(), KeyboardInterrupt), (SystemExit(3), SystemExit)):
            _FakeServe.instances.clear()
            _FakeServe.gen_exc = exc_obj
            try:
                run_serve_arm(**arm_kw)
                ck(False, f"{exc_typ.__name__} must propagate out of run_serve_arm")
            except exc_typ as caught_ex:
                inst = _FakeServe.instances[0]
                ck(inst.closed == 1 and inst.generated == 1 and
                   (exc_typ is KeyboardInterrupt or getattr(caught_ex, "code", None) == 3),
                   f"{exc_typ.__name__} reaps worker in finally and propagates")

        # (c) @@READY mismatch wiring inside run_serve_arm: no generation, worker closed, gate_ok False.
        _FakeServe.instances.clear()
        _FakeServe.gen_exc = None
        _FakeServe.ready_text = "@@READY mode=lossless mtp=7 spec=dflash2"
        r_mis = run_serve_arm(**arm_kw)
        inst = _FakeServe.instances[0]
        ck(r_mis["gate_ok"] is False and "@@READY" in (r_mis["error"] or "") and inst.generated == 0 and inst.closed == 1,
           "run_serve_arm rejects mismatched @@READY before generate and gates closed")
        ck(inst.env_seen.get("B70_PROMPT_LOOKUP") == "0", "run_serve_arm passes forced B70_PROMPT_LOOKUP=0 to worker")
    finally:
        g_ns["DeadlineBenchServe"] = orig_serve_cls
        g_ns["journal_faults_since_or_raise"] = orig_jf
        bms.journal_cursor = orig_jcur  # type: ignore[assignment]

    # Strict CLI: non-"0" --cards and nonpositive/nonfinite --timeout-s exit with code 2 before any GPU/journal work.
    def _cli_exit_code(argv: list[str]) -> int:
        old_argv = sys.argv[:]
        try:
            sys.argv = ["bench_muse_2ap_abba.py", *argv]
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    return int(main())
                except SystemExit as exc:
                    return int(exc.code) if exc.code is not None else 0
        finally:
            sys.argv = old_argv

    for bad_cli in (["--cards", "1"], ["--cards", "0,1"], ["--timeout-s", "inf"], ["--timeout-s", "nan"],
                    ["--timeout-s", "0"], ["--timeout-s", "-1"]):
        ck(_cli_exit_code(bad_cli) == 2, f"CLI rejects {bad_cli} with exit code 2")

    # Summary rendering: rollback row present; ratios require BOTH overall_ok is True AND section pass.
    fake_receipt = {
        "binary_sha256": "ab" * 32, "total_new_gpu_faults": 0, "pass": False, "overall_ok": False,
        "sections": {
            "iq_prefill": {"pass": False, "summary": {"ratio": 9.99, "mean0": 1, "mean1": 9.99}},
            "sampled": {"pass": False, "models": {"m": {"mean_decode_tok_s_0": 10, "mean_decode_tok_s_1": 20,
                                                        "mean_speedup_ratio": 2.0}}},
            "rollback": {"pass": True, "checks": {"iq_strip_0_rollback": {"pass": True},
                                                  "gumbel0_rollback_matches_g0": {"pass": True}}},
        },
    }
    md = render_summary_md(fake_receipt)
    ck("| rollback | True |" in md and "iq_strip_0_rollback" in md, "render_summary_md renders rollback section")
    ck(md.count("N/A (gate failed)") == 2 and "9.99" not in md and "2.0x" not in md,
       "headline ratios suppressed as N/A (gate failed) when section gate fails")

    passing_secs = {
        "iq_prefill": {"pass": True, "arithmetic": "balanced_abba", "summary": {"ratio": 9.99, "mean0": 1, "mean1": 9.99}},
        "sampled": {"pass": True, "models": {"m": {"pass": True, "mean_decode_tok_s_0": 10, "mean_decode_tok_s_1": 20,
                                                  "mean_speedup_ratio": 2.0}}},
    }
    md_overall_bad = render_summary_md({"pass": True, "overall_ok": False, "sections": passing_secs})
    ck(md_overall_bad.count("N/A (gate failed)") == 2 and "9.99" not in md_overall_bad and "2.0x" not in md_overall_bad,
       "overall_ok=False suppresses ratios even when section pass=True")
    md_overall_ok = render_summary_md({"pass": True, "overall_ok": True, "sections": passing_secs})
    ck("9.99" in md_overall_ok and "2.0x" in md_overall_ok and "N/A (gate failed)" not in md_overall_ok,
       "overall_ok=True plus passing sections renders headline ratios")

    print(f"SELF_TEST checks={checks} failures={failures}")
    return 0 if (failures == 0 and checks > 0) else 1


def render_summary_md(r: dict[str, Any]) -> str:
    overall_ok = r.get("overall_ok") is True
    lines = ["# Wave-2AP Track B ABBA receipt", "", f"- Binary SHA-256: `{r.get('binary_sha256')}`",
             f"- Total new GPU faults: `{r.get('total_new_gpu_faults')}` (journal={r.get('journal_faults')}, stderr={r.get('stderr_faults')})",
             f"- PASS: `{r.get('pass')}` (overall_ok=`{r.get('overall_ok')}`)", "",
             "| Section | Pass | Headline |", "|---|---|---|"]
    for name, sec in r.get("sections", {}).items():
        detail = ""
        if name == "iq_prefill":
            s = sec.get("summary") or {}
            if overall_ok and sec.get("pass") is True and s.get("ratio") is not None:
                detail = f"ratio={s.get('ratio')} mean0={s.get('mean0')} mean1={s.get('mean1')} (arithmetic={sec.get('arithmetic')})"
            else:
                detail = "N/A (gate failed)"
        elif name == "sampled":
            if not overall_ok or sec.get("pass") is not True:
                detail = "N/A (gate failed)"
            else:
                detail = ", ".join(f"{k}: {v.get('mean_decode_tok_s_0')} -> {v.get('mean_decode_tok_s_1')} ({v.get('mean_speedup_ratio')}x)"
                                   for k, v in sec.get("models", {}).items() if v.get("pass"))
        elif name == "ll_parity":
            detail = ", ".join(f"{k}: pass={v.get('pass')}" for k, v in sec.get("models", {}).items())
        elif name == "golden":
            detail = ", ".join(f"{k}: shas_ok={v.get('shas_ok')}" for k, v in sec.get("models", {}).items())
        elif name == "rollback":
            detail = ", ".join(f"{k}: pass={v.get('pass')}" for k, v in sec.get("checks", {}).items())
        lines.append(f"| {name} | {sec.get('pass')} | {detail} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Pure CPU self-tests; no GPU or journal access")
    ap.add_argument("--sections", default="all", help=f"Comma-separated subset of {ALL_SECTIONS} or 'all'")
    ap.add_argument("--binary", type=Path, default=BUILD_BINARY)
    ap.add_argument("--installed-binary", type=Path, default=INSTALLED_BINARY)
    ap.add_argument("--models-root", type=Path, default=MODELS_ROOT)
    ap.add_argument("--golden-receipt", type=Path, default=WAVE2AO_RECEIPT)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/muse_2ap/abba_2ap"))
    ap.add_argument("--cards", default="0", help="Single-card only (must be '0')")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    args = ap.parse_args()
    if args.cards != "0":
        ap.error("--cards must be '0' (single-card campaign only)")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0.0:
        ap.error("--timeout-s must be a positive finite number")
    if args.self_test:
        return run_self_test()
    try:
        sections = parse_sections_arg(args.sections)
    except ValueError as exc:
        ap.error(str(exc))
        return 2
    _FAULT_STATS["stderr_faults"] = 0

    args.binary = args.binary.resolve()
    binary_sha = verify_matching_binary_shas(args.binary, args.installed_binary)
    models = {k: (args.models_root / v).resolve() for k, v in DEFAULT_MODEL_PATHS.items()}
    for k, p in models.items():
        if not p.is_file():
            raise FileNotFoundError(f"Model {k} missing: {p}")
    exp_golden = load_golden_shas_from_receipt(args.golden_receipt)

    log_dir = args.out_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    log_dir.mkdir(parents=True, exist_ok=True)
    cursor = bms.journal_cursor()
    bms.check_idle()
    args.cursor = cursor
    receipt: dict[str, Any] = {
        "binary": str(args.binary), "installed_binary": str(args.installed_binary),
        "binary_sha256": binary_sha, "vram_limit_gib": VRAM_LIMIT_GIB,
        "sections_requested": sections, "sections": {}, "total_new_gpu_faults": None,
        "journal_faults": None, "stderr_faults": 0, "pass": False, "overall_ok": False,
    }
    t0 = time.monotonic()
    abort_reason = None
    abort_kind = None
    latched_j_faults = 0
    try:
        runners = {
            "golden": lambda: run_golden_section(args, models, exp_golden, log_dir),
            "iq_prefill": lambda: run_iq_prefill_section(args, models, log_dir),
            "sampled": lambda: run_sampled_section(args, models, log_dir),
            "ll_parity": lambda: run_ll_parity_section(args, models, log_dir),
            "rollback": lambda: run_rollback_section(args, models, exp_golden, log_dir),
        }
        for name in sections:
            receipt["sections"][name] = runners[name]()
            (log_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    except GpuFaultError as exc:
        abort_kind, abort_reason = "gpu_fault_abort", str(exc)
        latched_j_faults = max(latched_j_faults, int(getattr(exc, "journal_faults", 0) or 0))
        print(f"GPU_FAULT_ABORT {abort_reason}", flush=True)
    except CampaignAbortError as exc:
        abort_kind, abort_reason = "campaign_abort", str(exc)
        print(f"CAMPAIGN_ABORT {abort_reason}", flush=True)
    except TimeoutError as exc:
        abort_kind, abort_reason = "campaign_abort", f"TimeoutError: {exc}"
        print(f"CAMPAIGN_ABORT {abort_reason}", flush=True)
    except Exception as exc:  # noqa: BLE001 - NEVER catch BaseException: KeyboardInterrupt/SystemExit propagate
        abort_kind, abort_reason = "campaign_abort", f"{type(exc).__name__}: {str(exc)[:300]}"
        print(f"CAMPAIGN_ABORT {abort_reason}", flush=True)
    finally:
        try:
            bms.check_idle()
            receipt["postflight_binary_sha_match"] = verify_matching_binary_shas(args.binary, args.installed_binary) == binary_sha
        except Exception as exc:  # noqa: BLE001
            receipt["postflight_binary_sha_match"] = False
            print(f"WARN postflight check: {exc}", flush=True)
        journal_ok = True
        j_post = 0
        try:
            j_post = len(journal_faults_since_or_raise(cursor))
        except Exception as exc:  # noqa: BLE001
            journal_ok = False
            j_post = -1
            receipt["journal_error"] = str(exc)
        if journal_ok:
            j_post = max(j_post, latched_j_faults)
        elif latched_j_faults > 0:
            receipt["latched_journal_faults"] = latched_j_faults
        stderr_tot = _FAULT_STATS["stderr_faults"]
        tot_faults, faults_ok = combine_fault_totals(j_post, stderr_tot, journal_ok=journal_ok)
        receipt["journal_faults"] = j_post
        receipt["stderr_faults"] = stderr_tot
        receipt["total_new_gpu_faults"] = tot_faults
        receipt["faults_ok"] = faults_ok

    sec_pass = len(receipt["sections"]) == len(sections) and all(v.get("pass") is True for v in receipt["sections"].values())
    receipt["gpu_fault_abort"] = abort_reason if abort_kind == "gpu_fault_abort" else None
    receipt["campaign_abort"] = abort_reason if abort_kind == "campaign_abort" else None
    receipt["aborted_sections_remaining"] = [s for s in sections if s not in receipt["sections"]]
    receipt["pass"] = (abort_reason is None and receipt.get("faults_ok") is True and sec_pass
                       and receipt.get("postflight_binary_sha_match") is True)
    receipt["overall_ok"] = bool(receipt["pass"])
    receipt["elapsed_s"] = round(time.monotonic() - t0, 1)
    (log_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (log_dir / "summary.md").write_text(render_summary_md(receipt), encoding="utf-8")
    print(f"TOTAL_NEW_GPU_FAULTS={receipt['total_new_gpu_faults']} (journal={receipt['journal_faults']}, stderr={receipt['stderr_faults']})")
    print(f"WAVE_2AP_TRACK_B_PASS={int(receipt['pass'])} receipt={log_dir / 'receipt.json'}")
    return 0 if receipt["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
