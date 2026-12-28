#!/usr/bin/env python3
"""Wave-NC3 Track B live Card-0 OOD + golden ABBA benchmark runner for NemoChonk-Nano-95B-A7B UD-Q4_K_XL.

Upgrades scripts/bench_nemochonk_nc2.py with:
  - --regime warm_os_cache | prewarm_ram | both: regimes are NEVER mixed in one mean, summary table or speedup.
    warm_os_cache sets B70_NEMOCHONK_PREWARM=0 (banner prewarm=0); prewarm_ram sets B70_NEMOCHONK_PREWARM=ram
    (banner prewarm=ram) and checks MemAvailable >= 60 GiB before running it (fail-closed below 60 GiB).
  - Prompts: golden gen=32 anchor "The capital of France is" (exact SHA-256
    c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73) and three OOD gen=128 prompts
    (code, math, prose), each OOD prompt requiring exact arm0 == arm1 token SHA-256 parity.
  - Live pre-benchmark A/A calibration (arm_ref -> arm_ref, arm_ref=0) BEFORE any candidate arm: writes
    aa_calibration and preregistered_thresholds (n_aa, sigma_aa_log,
    gross_regression_ratio_floor = exp(-max(0.05, 4.0 * sigma_aa_log))) into the JSON receipt, persists and re-reads
    the receipt from disk BEFORE timing any candidate arm. Fails closed if aa_calibration is missing or any
    candidate arm ratio drops below gross_regression_ratio_floor.
  - Fresh-process 0 -> 1 -> 1 -> 0 ABBA (B70_PROF=0), isolated B70_PROF=1 diagnostic (never mixed into ABBA means),
    rollback matrix (including prewarm=0 rollback in prewarm_ram regime), ctx=32768 smoke (VRAM <= 30.1 GiB), banner
    telemetry verification including prewarm=0|mmap|ram, and strict fail-closed kernel journal
    (journal required, TOTAL_NEW_GPU_FAULTS == 0; missing journal or missing A/A fails closed with exit code 1).

Every run is a fresh one-shot b70_engine process (never --serve). Processes are stopped gracefully; no server is left.

Usage:
  python3 -B scripts/bench_nemochonk_nc3.py --regime warm_os_cache
  python3 -B scripts/bench_nemochonk_nc3.py --regime both --quick --out /tmp/nc3_quick.json
  python3 -B scripts/bench_nemochonk_nc3.py --regime prewarm_ram --bin arcane/build/b70_engine --card 0
"""

from __future__ import annotations

import argparse
import atexit
from collections import Counter
from datetime import datetime, timezone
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
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN = str(REPO_ROOT / "arcane" / "build" / "b70_engine")
FALLBACK_BIN = str(Path.home() / ".local" / "bin" / "b70_engine")
DEFAULT_MODEL = (
    "/mnt/raid-models/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/"
    "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
)
DEFAULT_OUT = str(REPO_ROOT / "results" / "nemochonk-nc3-ood-abba.json")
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

NC2_KEYS = (
    "B70_NEMOCHONK_XETILE16",
    "B70_NEMOCHONK_VRAM_EXPERTS_MIB",
    "B70_NEMOCHONK_PREFETCH",
    "B70_NEMOCHONK_DIRECT_DMA",
)
ROLLBACK_LEVERS = (
    "B70_NEMOCHONK_XETILE16",
    "B70_NEMOCHONK_VRAM_EXPERTS_MIB",
    "B70_NEMOCHONK_PREFETCH",
)
INHERITED_OVERRIDE_KEYS = (
    "B70_NEMOCHONK_ADVISE",
    "B70_NEMOCHONK_PREWARM",
    "B70_NEMOCHONK_STAGE_MB",
    "B70_VRAM_CAP_MIB",
)

RE_PREFILL = re.compile(r"^PREFILL\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)", re.M)
RE_DECODE = re.compile(r"^DECODE\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)", re.M)
RE_TOKENS = re.compile(r"^TOKENS\s+([0-9,]+)\s*$", re.M)
RE_VRAM = re.compile(r"VRAM\s*=\s*([0-9.]+)\s*GiB")
RE_NC_VRAM = re.compile(r"\[nemochonk\]\s+card\s+\d+:\s+([0-9.]+)\s+GiB\s+on\s+the\s+card")
RE_LOAD_S = re.compile(r"\|\s*([0-9.]+)s\s*$", re.M)
RE_NC_XETILE = re.compile(r"\bxetile16=(0|1)\b")
RE_NC_PREFETCH = re.compile(r"\bprefetch=(0|1)\b")
RE_NC_DMA = re.compile(r"\bdirect_dma=(0|1)\b")
RE_NC_SLOTS = re.compile(r"\bcache_slots=(\d+)\b")
RE_NC_PREWARM = re.compile(r"\bprewarm=(0|mmap|ram)\b")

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
    """Parse effective NC2/NC3 telemetry from `[nemochonk]` stderr banner lines.

    xetile16/prefetch/direct_dma/cache_slots live on the first banner line; prewarm=0|mmap|ram lives on the
    `[nemochonk] expert cache: ...` line. Returns None if the four core fields are missing; prewarm is included
    (None if missing) and checked by verify_nc2_banner.
    """
    prewarm: str | None = None
    for ln in stderr.splitlines():
        if "[nemochonk]" not in ln:
            continue
        mpw = RE_NC_PREWARM.search(ln)
        if mpw:
            prewarm = mpw.group(1)
    for ln in stderr.splitlines():
        if "[nemochonk]" not in ln:
            continue
        mx = RE_NC_XETILE.search(ln)
        mp = RE_NC_PREFETCH.search(ln)
        md = RE_NC_DMA.search(ln)
        ms = RE_NC_SLOTS.search(ln)
        if mx and mp and md and ms:
            return {
                "xetile16": int(mx.group(1)),
                "prefetch": int(mp.group(1)),
                "direct_dma": int(md.group(1)),
                "cache_slots": int(ms.group(1)),
                "prewarm": prewarm,
            }
    return None


def expected_nc2_settings(arm: int, override_lever: str | None, regime: str = "warm_os_cache") -> dict[str, Any]:
    if regime not in REGIME_PREWARM:
        raise ValueError(f"unknown regime {regime}")
    if arm == 0:
        exp: dict[str, Any] = {"xetile16": 0, "prefetch": 0, "direct_dma": 0}
        cache_zero = True
    elif arm == 1:
        exp = {"xetile16": 1, "prefetch": 1, "direct_dma": 1 if regime == "prewarm_ram" else 0}
        cache_zero = False
    else:
        raise ValueError(f"arm must be 0 or 1, got {arm}")
    exp["prewarm"] = REGIME_PREWARM[regime]
    if override_lever == "B70_NEMOCHONK_XETILE16":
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
    elif override_lever is not None:
        raise ValueError(f"unknown override lever {override_lever}")
    exp["cache_zero"] = cache_zero
    return exp


def verify_nc2_banner(telemetry: dict[str, Any] | None, expected: dict[str, Any]) -> tuple[bool, list[str]]:
    if telemetry is None:
        return False, ["missing [nemochonk] stderr banner with xetile16/prefetch/direct_dma/cache_slots telemetry"]
    errs: list[str] = []
    for k in ("xetile16", "prefetch", "direct_dma"):
        if telemetry.get(k) != expected[k]:
            errs.append(f"{k}={telemetry.get(k)} != expected {expected[k]}")
    if expected["cache_zero"]:
        if telemetry.get("cache_slots") != 0:
            errs.append(f"cache_slots={telemetry.get('cache_slots')} != expected 0 (cache disabled)")
    elif not isinstance(telemetry.get("cache_slots"), int) or int(telemetry["cache_slots"]) <= 0:
        errs.append(f"cache_slots={telemetry.get('cache_slots')} not > 0 (cache should be enabled)")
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


def parse_engine_output(stdout: str, stderr: str, expected_sha: str | None = EXPECTED_SHA256) -> dict[str, Any]:
    pm = list(RE_PREFILL.finditer(stdout))
    dm = list(RE_DECODE.finditer(stdout))
    tm = list(RE_TOKENS.finditer(stdout))
    vram_vals = [float(m.group(1)) for m in RE_VRAM.finditer(stdout + "\n" + stderr)]
    if not vram_vals:
        vram_vals = [float(m.group(1)) for m in RE_NC_VRAM.finditer(stderr)]
    load_vals = [float(m.group(1)) for m in RE_LOAD_S.finditer(stdout + "\n" + stderr)]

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

    prof_lines = [ln.strip() for ln in (stdout + "\n" + stderr).splitlines() if ln.startswith("[B70_PROF")]

    return {
        "prefill": prefill,
        "decode": decode,
        "tokens_count": len(tokens) if tokens is not None else None,
        "tokens_sha256": tok_sha,
        "expected_sha256": expected_sha,
        "sha256_match": sha_ok,
        "vram_gib": max(vram_vals) if vram_vals else None,
        "load_s": load_vals[-1] if load_vals else None,
        "text": text,
        "prof_line_count": len(prof_lines),
        "prof_lines_sample": prof_lines[:80],
    }


def find_sudo_password_file() -> Path | None:
    for p in (Path("/home/steve/SUDOPASSWORD.txt"), Path("/home/steve/SUDO_PASSWORD.txt")):
        if p.is_file() and os.access(p, os.R_OK):
            return p
    return None


def read_kernel_journal() -> tuple[list[str] | None, str | None]:
    """Return (lines, note). Plain journalctl first, then sudo -S if a readable password file exists.
    Returns (None, note) if journal access is unavailable; callers must fail qualification on None."""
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
            override_lever: str | None = None, card: int = 0, regime: str = "warm_os_cache") -> dict[str, str]:
    env = dict(base_env)
    for k in (*NC2_KEYS, *INHERITED_OVERRIDE_KEYS, "B70_NEMOCHONK_PREWARM", "B70_PROF"):
        env.pop(k, None)
    env["B70_PROF"] = "1" if prof else "0"
    env["B70_NEMOCHONK_PREWARM"] = REGIME_PREWARM[regime]
    env["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{card}"
    if arm == 0:
        for k in NC2_KEYS:
            env[k] = "0"
    elif arm == 1:
        # Wave-NC2/NC3 candidate defaults on: leave NC2_KEYS unset so binary defaults apply.
        pass
    else:
        raise ValueError(f"arm must be 0 or 1, got {arm}")
    if override_lever is not None:
        if override_lever == "B70_NEMOCHONK_PREFETCH=1":
            env["B70_NEMOCHONK_PREFETCH"] = "1"
        elif override_lever in NC2_KEYS:
            env[override_lever] = "0"
        elif override_lever == "B70_NEMOCHONK_PREWARM=0":
            env["B70_NEMOCHONK_PREWARM"] = "0"
        else:
            raise ValueError(f"unknown rollback lever {override_lever}")
    return env


def summarize_env(env: dict[str, str]) -> dict[str, Any]:
    return {
        k: env.get(k)
        for k in (*NC2_KEYS, "B70_NEMOCHONK_PREWARM", "B70_PROF", "ONEAPI_DEVICE_SELECTOR")
    }


def compute_expected_run_count(args: argparse.Namespace, regimes: list[str]) -> int:
    skip_rollback = bool(getattr(args, "skip_rollback", False))
    skip_prof = bool(getattr(args, "skip_prof", False))
    skip_long_ctx = bool(getattr(args, "skip_long_ctx", False))
    skip_ood = bool(getattr(args, "skip_ood", False))
    aa_runs = 2 * int(args.aa_pairs)
    ood_order_len = 2 if args.quick else 4
    total = 0
    for r in regimes:
        n = 1 + aa_runs  # untimed warmup + A/A arm_ref runs
        n += 4  # golden 0 -> 1 -> 1 -> 0 ABBA
        if not skip_ood:
            n += len(OOD_PROMPTS) * ood_order_len
        if not skip_prof:
            n += 1 if args.quick else 2
        if not skip_rollback:
            if args.quick:
                n += 1
            else:
                n += len(ROLLBACK_LEVERS)
                if r == "prewarm_ram":
                    n += 2  # direct_dma=0 and prewarm=0 rollback levers
        if not skip_long_ctx and not args.quick:
            n += 1
        total += n
    return total


def _valid_floor(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and 0.0 < float(val) <= 1.0


def _collect_regime_aa_thresholds(receipt: dict[str, Any]) -> tuple[dict[str, tuple[Any, Any]], list[str]]:
    """Extract (aa_calibration, preregistered_thresholds) per regime from a receipt (flat or both-regime)."""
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
    """Independent fail-closed verdict on a receipt dict. Never treats missing journal or missing A/A as PASS."""
    errs: list[str] = []

    # 1. Journal: must be available with strict integer TOTAL_NEW_GPU_FAULTS == 0 and no fault/failure/abort.
    if receipt.get("journal_available") is not True:
        errs.append("journal unavailable or journal_available != True (fail-closed)")
    if receipt.get("journal_failed") is True:
        errs.append("journal_failed is True (transient/permanent journal outage fails qualification)")
    total_faults = receipt.get("TOTAL_NEW_GPU_FAULTS")
    if not _is_strict_zero_int(total_faults):
        errs.append(f"TOTAL_NEW_GPU_FAULTS={total_faults!r} != int 0 (bool/missing/nonzero rejected)")
    if receipt.get("journal_qualification_ok") is not True:
        errs.append(f"journal_qualification_ok={receipt.get('journal_qualification_ok')!r} != True")
    if receipt.get("aborted_reason") is not None:
        errs.append(f"aborted_reason set: {receipt.get('aborted_reason')}")

    # 2. A/A calibration and preregistered thresholds must exist and be well-formed and predate candidates.
    if receipt.get("preregistered_thresholds_written_before_candidates") is not True:
        errs.append("preregistered_thresholds_written_before_candidates != True")
    global_cand_started_dt = _parse_iso_utc(receipt.get("candidate_arms_started_utc"))
    if global_cand_started_dt is None:
        errs.append("candidate_arms_started_utc missing or invalid ISO-8601 timestamp")

    pairs, map_errs = _collect_regime_aa_thresholds(receipt)
    errs.extend(map_errs)
    if not pairs:
        errs.append("no regime A/A calibration entries found")
    regimes_block = receipt.get("regimes") if isinstance(receipt.get("regimes"), dict) else {}
    floor_by_regime: dict[str, float] = {}
    arm_ref_by_regime: dict[str, int] = {}
    for rname, (aa, th) in pairs.items():
        if not isinstance(aa, dict) or not aa:
            errs.append(f"regime {rname}: aa_calibration missing or null")
            continue
        if not isinstance(th, dict) or not th:
            errs.append(f"regime {rname}: preregistered_thresholds missing or null")
            continue
        n_aa = th.get("n_aa", aa.get("n_aa"))
        sigma = th.get("sigma_aa_log", aa.get("sigma_aa_log"))
        floor = th.get("gross_regression_ratio_floor")
        if type(n_aa) is not int or n_aa < 1:
            errs.append(f"regime {rname}: invalid n_aa {n_aa}")
        if not isinstance(sigma, (int, float)) or isinstance(sigma, bool) or not math.isfinite(sigma) or sigma < 0.0:
            errs.append(f"regime {rname}: invalid sigma_aa_log {sigma}")
        if not _valid_floor(floor):
            errs.append(f"regime {rname}: invalid gross_regression_ratio_floor {floor}")
        else:
            # Verify preregistered formula exactly: exp(-max(0.05, 4.0 * sigma_aa_log)).
            if isinstance(sigma, (int, float)) and not isinstance(sigma, bool) and math.isfinite(sigma):
                expected_floor = math.exp(-max(0.05, 4.0 * float(sigma)))
                if abs(float(floor) - expected_floor) > 1e-12:
                    errs.append(f"regime {rname}: gross_regression_ratio_floor does not match formula")
            floor_by_regime[rname] = float(floor)
        ref_mean = aa.get("ref_decode_tok_s_mean")
        if not isinstance(ref_mean, (int, float)) or isinstance(ref_mean, bool) or ref_mean <= 0:
            errs.append(f"regime {rname}: aa_calibration ref_decode_tok_s_mean invalid")
        r_block = regimes_block.get(rname) if isinstance(regimes_block.get(rname), dict) else {}
        raw_r_cand_ts = r_block.get("candidate_arms_started_utc")
        if raw_r_cand_ts is not None:
            r_cand_dt = _parse_iso_utc(raw_r_cand_ts)
            r_cand_label = raw_r_cand_ts
        elif len(pairs) == 1:
            r_cand_dt = global_cand_started_dt
            r_cand_label = receipt.get("candidate_arms_started_utc")
        else:
            r_cand_dt = None
            r_cand_label = None
            errs.append(f"regime {rname}: missing per-regime candidate_arms_started_utc (required for multi-regime receipts)")
        aa_ts = _parse_iso_utc(aa.get("computed_before_candidates_utc"))
        if aa_ts is None:
            errs.append(f"regime {rname}: computed_before_candidates_utc missing or invalid ISO-8601 timestamp")
        elif r_cand_dt is None and raw_r_cand_ts is not None:
            errs.append(f"regime {rname}: invalid per-regime candidate_arms_started_utc ({raw_r_cand_ts!r})")
        elif r_cand_dt is not None and aa_ts > r_cand_dt:
            errs.append(
                f"regime {rname}: computed_before_candidates_utc ({aa.get('computed_before_candidates_utc')}) "
                f"> candidate_arms_started_utc ({r_cand_label})"
            )
        arm_ref = aa.get("arm_ref", 0)
        arm_ref_by_regime[rname] = int(arm_ref) if type(arm_ref) is int else 0

    records = receipt.get("records") or []
    if not isinstance(records, list) or not records:
        errs.append("no run records present")
        records = records if isinstance(records, list) else []

    # Build matching per-(regime, prompt_id) arm0 decode means for OOD ratio verification.
    ood_prompt_ids = {spec["prompt_id"] for spec in OOD_PROMPTS}
    ood_arm0_means: dict[tuple[str, str], float] = {}
    for rname in pairs:
        for pid in ood_prompt_ids:
            d0 = [
                float(r["decode"]["tok_s"])
                for r in records
                if isinstance(r, dict)
                and r.get("regime") == rname
                and r.get("prompt_id") == pid
                and r.get("section") == "ood_abba"
                and r.get("arm") == 0
                and isinstance(r.get("decode"), dict)
                and isinstance(r["decode"].get("tok_s"), (int, float))
                and not isinstance(r["decode"].get("tok_s"), bool)
                and float(r["decode"]["tok_s"]) > 0.0
            ]
            if d0:
                ood_arm0_means[(rname, pid)] = statistics.mean(d0)

    # 3. Candidate arm ratios must be present and >= gross_regression_ratio_floor.
    candidate_seen = 0
    for rec in records:
        if not isinstance(rec, dict):
            errs.append("non-dict record in records")
            continue
        rname = str(rec.get("regime", receipt.get("single_regime", "warm_os_cache")))
        section = rec.get("section")
        if not _is_strict_zero_int(rec.get("TOTAL_NEW_GPU_FAULTS")):
            errs.append(f"record {rec.get('tag')}: TOTAL_NEW_GPU_FAULTS={rec.get('TOTAL_NEW_GPU_FAULTS')!r} != int 0")
        if not _is_strict_zero_int(rec.get("journal_new_faults_this_run")):
            errs.append(
                f"record {rec.get('tag')}: journal_new_faults_this_run={rec.get('journal_new_faults_this_run')!r} != int 0"
            )
        if section in ("abba", "ood_abba") and rec.get("arm") != arm_ref_by_regime.get(rname, 0):
            candidate_seen += 1
            floor = floor_by_regime.get(rname)
            if floor is None:
                errs.append(f"record {rec.get('tag')}: no regime floor to check candidate ratio against")
            elif section == "ood_abba":
                pid = str(rec.get("prompt_id"))
                base_m0 = ood_arm0_means.get((rname, pid))
                dec = rec.get("decode")
                tok_s = dec.get("tok_s") if isinstance(dec, dict) else None
                if (
                    base_m0 is None
                    or not isinstance(tok_s, (int, float))
                    or isinstance(tok_s, bool)
                    or float(tok_s) <= 0.0
                ):
                    errs.append(f"record {rec.get('tag')}: missing matching OOD arm0 baseline or decode tok_s")
                else:
                    recomputed_ratio = float(tok_s) / base_m0
                    if recomputed_ratio < floor:
                        errs.append(
                            f"candidate arm ratio below floor: {rec.get('tag')} "
                            f"ratio={recomputed_ratio:.6f} floor={floor:.6f} (vs matching {pid} arm0)"
                        )
                    rec_ratio = rec.get("candidate_ratio")
                    if (
                        not isinstance(rec_ratio, (int, float))
                        or isinstance(rec_ratio, bool)
                        or not math.isfinite(rec_ratio)
                        or float(rec_ratio) < floor
                    ):
                        errs.append(f"candidate arm ratio below floor: {rec.get('tag')} ratio={rec_ratio} floor={floor}")
                    elif abs(float(rec_ratio) - recomputed_ratio) > 1e-6:
                        errs.append(
                            f"candidate arm ratio mismatch: {rec.get('tag')} stored={rec_ratio} "
                            f"!= recomputed={recomputed_ratio:.6f} (vs matching {pid} arm0)"
                        )
            else:
                ratio = rec.get("candidate_ratio")
                if (
                    not isinstance(ratio, (int, float))
                    or isinstance(ratio, bool)
                    or not math.isfinite(ratio)
                    or float(ratio) < floor
                ):
                    errs.append(f"candidate arm ratio below floor: {rec.get('tag')} ratio={ratio} floor={floor}")
        # Golden and non-OOD runs must match exact golden SHA; OOD checked for parity below.
        if section in ("warmup", "abba", "prof_diagnostic", "rollback", "ctx32768_smoke"):
            if rec.get("sha256_match") is not True:
                errs.append(f"record {rec.get('tag')}: golden SHA mismatch or missing")
        if rec.get("nc2_banner_ok") is not True:
            errs.append(f"record {rec.get('tag')}: nc2 banner check failed")
        if rec.get("ok") is not True:
            errs.append(f"record {rec.get('tag')}: ok != True")
        if rec.get("returncode") != 0 or type(rec.get("returncode")) is not int:
            errs.append(f"record {rec.get('tag')}: returncode={rec.get('returncode')!r} != int 0")

    if candidate_seen == 0:
        errs.append("no candidate arm records found to check against A/A floor")

    # 4. Golden ABBA order 0 -> 1 -> 1 -> 0 per regime and no B70_PROF=1 mixed into ABBA.
    for rname in pairs:
        golden_abba = [r for r in records if r.get("regime") == rname and r.get("section") == "abba"]
        arms = [r.get("arm") for r in golden_abba]
        if arms != [0, 1, 1, 0]:
            errs.append(f"regime {rname}: golden ABBA arm order {arms} != [0, 1, 1, 0]")
        if any(r.get("prof") or (r.get("env") or {}).get("B70_PROF") != "0" for r in golden_abba):
            errs.append(f"regime {rname}: B70_PROF != 0 mixed into warm ABBA")

    # 5. OOD parity, arm order completeness, & matching-arm0 floor on every OOD prompt (honors skip_flags["skip_ood"]).
    skip_ood = bool((receipt.get("skip_flags") or {}).get("skip_ood"))
    expected_ood_arms = [0, 1] if receipt.get("quick") else [0, 1, 1, 0]
    if not skip_ood:
        for rname in pairs:
            floor = floor_by_regime.get(rname)
            for spec in OOD_PROMPTS:
                pid = spec["prompt_id"]
                orecs = [
                    r for r in records
                    if isinstance(r, dict) and r.get("regime") == rname and r.get("prompt_id") == pid
                ]
                if not orecs:
                    errs.append(f"regime {rname} OOD prompt {pid}: no runs found")
                    continue
                ood_arms = [r.get("arm") for r in orecs]
                if ood_arms != expected_ood_arms:
                    errs.append(
                        f"regime {rname} OOD prompt {pid}: arm order {ood_arms} != {expected_ood_arms}"
                    )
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
                    d0 = [
                        float(r["decode"]["tok_s"]) for r in a0_recs
                        if isinstance(r.get("decode"), dict)
                        and isinstance(r["decode"].get("tok_s"), (int, float))
                        and not isinstance(r["decode"].get("tok_s"), bool)
                        and float(r["decode"]["tok_s"]) > 0.0
                    ]
                    d1 = [
                        float(r["decode"]["tok_s"]) for r in a1_recs
                        if isinstance(r.get("decode"), dict)
                        and isinstance(r["decode"].get("tok_s"), (int, float))
                        and not isinstance(r["decode"].get("tok_s"), bool)
                        and float(r["decode"]["tok_s"]) > 0.0
                    ]
                    if d0 and d1:
                        speedup = statistics.mean(d1) / statistics.mean(d0)
                        if speedup < floor:
                            errs.append(
                                f"regime {rname} OOD prompt {pid}: matching arm1/arm0 mean ratio "
                                f"{speedup:.6f} < gross_regression_ratio_floor {floor:.6f}"
                            )
    else:
        for r in records:
            if isinstance(r, dict) and r.get("prompt_id") in ood_prompt_ids:
                if r.get("section") != "ood_abba":
                    errs.append(f"record {r.get('tag')}: OOD prompt has section={r.get('section')!r} != 'ood_abba'")
                if r.get("prof") or (r.get("env") or {}).get("B70_PROF") != "0":
                    errs.append(f"record {r.get('tag')}: B70_PROF != 0 mixed into OOD ABBA")

    # 6. Regime separation: no record mixes a regime's env prewarm with another regime's label.
    for rec in records:
        rname = rec.get("regime")
        if rname in REGIME_PREWARM:
            got_pw = (rec.get("env") or {}).get("B70_NEMOCHONK_PREWARM")
            exp_pw = "0" if rname == "warm_os_cache" else "ram"
            if rec.get("override_lever") == "B70_NEMOCHONK_PREWARM=0":
                exp_pw = "0"
            if got_pw != exp_pw:
                errs.append(f"record {rec.get('tag')}: prewarm env {got_pw} != regime {rname} expected {exp_pw}")

    # 7. Preregistered run completeness and ctx=32768 VRAM cap.
    exp_n = receipt.get("expected_run_count")
    if not isinstance(exp_n, int) or exp_n <= 0 or len(records) != exp_n:
        errs.append(f"run count {len(records)} != preregistered expected_run_count {exp_n}")
    skip_long_ctx = bool((receipt.get("skip_flags") or {}).get("skip_long_ctx"))
    if not receipt.get("quick") and not skip_long_ctx:
        smokes = [r for r in records if r.get("section") == "ctx32768_smoke"]
        expected_smokes = len(pairs)
        if len(smokes) != expected_smokes:
            errs.append(f"ctx32768_smoke count {len(smokes)} != {expected_smokes}")
        for s in smokes:
            v = s.get("vram_gib")
            if not isinstance(v, (int, float)) or v > float(receipt.get("vram_cap_gib", 30.1)):
                errs.append(f"ctx32768_smoke VRAM {v} exceeds cap")
    else:
        for s in [r for r in records if r.get("section") == "ctx32768_smoke"]:
            v = s.get("vram_gib")
            if not isinstance(v, (int, float)) or v > float(receipt.get("vram_cap_gib", 30.1)):
                errs.append(f"ctx32768_smoke VRAM {v} exceeds cap")

    return (not errs), errs


class Campaign:
    def __init__(self, args: argparse.Namespace, base_env: dict[str, str], oneapi_note: str) -> None:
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
        self.regimes_requested = (
            list(REGIMES) if args.regime == "both" else [str(args.regime)]
        )
        self.regime_aa: dict[str, dict[str, Any]] = {}
        self.regime_thresholds: dict[str, dict[str, Any]] = {}
        self.regime_candidate_started_utc: dict[str, str] = {}
        self.mem_available_at_start_gib = read_mem_available_gib()
        self.vram_cap_gib = float(args.vram_cap_gib)

        j_lines, note = read_kernel_journal()
        if j_lines is None:
            self.journal_note = note or "kernel journal unavailable (fails qualification)"
            self.baseline_faults = None
            self.journal_failed = True
            self.total_new_gpu_faults = None
        else:
            self.baseline_faults = fault_counter(j_lines)
            self.last_fault_counter = self.baseline_faults
            self.journal_failed = self.baseline_faults is None
            if self.journal_failed:
                self.total_new_gpu_faults = None

        self.receipt: dict[str, Any] = {
            "schema": "nemochonk-wave-nc3-ood-abba-receipt-v1",
            "generated_utc_start": utc_now(),
            "host": socket.gethostname(),
            "quick": bool(args.quick),
            "regime": str(args.regime),
            "regimes_requested": self.regimes_requested,
            "model": str(args.model),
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
            "oneapi_env_note": oneapi_note,
            "arm_definitions": {
                "arm_ref": 0,
                "0": {k: "0" for k in NC2_KEYS},
                "1": ("Wave-NC3 defaults on (xetile16=1, cache=auto, prefetch=1, "
                      "direct_dma=1 in prewarm_ram else 0; all NC2_KEYS unset), B70_PROF=0"),
            },
            "regime_definitions": {
                "warm_os_cache": {"B70_NEMOCHONK_PREWARM": "0", "expected_banner_prewarm": "0"},
                "prewarm_ram": {"B70_NEMOCHONK_PREWARM": "ram", "expected_banner_prewarm": "ram",
                                "min_mem_available_gib": MIN_PREWARM_RAM_GIB},
            },
            "mem_available_gib_start": self.mem_available_at_start_gib,
            "journal_available": self.baseline_faults is not None,
            "journal_failed": self.journal_failed,
            "journal_note": self.journal_note,
            "journal_fault_count_baseline": journal_fault_count(self.baseline_faults),
            "TOTAL_NEW_GPU_FAULTS": 0 if not self.journal_failed else None,
            "journal_qualification_ok": not self.journal_failed,
            "aa_calibration": None if len(self.regimes_requested) > 1 else None,
            "preregistered_thresholds": None,
            "expected_run_count": compute_expected_run_count(args, self.regimes_requested),
            "candidate_arms_started_utc": None,
            "preregistered_thresholds_written_before_candidates": False,
            "records": self.records,
            "regimes": {},
            "gross_regression_failures": [],
        }

    def _fail_journal(self, reason: str) -> None:
        self.journal_failed = True
        self.total_new_gpu_faults = None
        self.receipt["journal_failed"] = True
        self.receipt["journal_qualification_ok"] = False
        if self.aborted_reason is None:
            self.aborted_reason = reason

    def sync_receipt_summaries(self) -> None:
        """Rebuild per-regime tables (never mixing regimes or prompts) and top-level A/A mirrors."""
        self.receipt["records"] = self.records
        ood_prompt_ids = {o["prompt_id"] for o in OOD_PROMPTS}
        gross_failures: list[dict[str, Any]] = []
        regimes_out: dict[str, Any] = {}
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
                prec = [r for r in rrecs if r.get("prompt_id") == pid and r.get("section") in ("abba", "ood_abba")]
                a0 = [r for r in prec if r.get("arm") == 0]
                a1 = [r for r in prec if r.get("arm") == 1]
                d0 = [r["decode"]["tok_s"] for r in a0 if r.get("decode")]
                d1 = [r["decode"]["tok_s"] for r in a1 if r.get("decode")]
                p0 = [r["prefill"]["tok_s"] for r in a0 if r.get("prefill")]
                p1 = [r["prefill"]["tok_s"] for r in a1 if r.get("prefill")]
                m0 = statistics.mean(d0) if d0 else None
                m1 = statistics.mean(d1) if d1 else None
                pm0 = statistics.mean(p0) if p0 else None
                pm1 = statistics.mean(p1) if p1 else None
                speedup = (m1 / m0 if m0 and m1 and m0 > 0 else None)
                s0 = {r.get("tokens_sha256") for r in a0}
                s1 = {r.get("tokens_sha256") for r in a1}
                parity_ok = (
                    bool(a0) and bool(a1) and len(s0) == 1 and len(s1) == 1 and None not in s0 and s0 == s1
                )
                # For OOD prompts, align each arm1 candidate_ratio to this prompt's matching arm0 mean.
                if spec["kind"] != "golden":
                    for r in a1:
                        if r.get("override_lever") is not None:
                            continue
                        dec = r.get("decode")
                        tok_s = dec.get("tok_s") if isinstance(dec, dict) else None
                        if m0 is not None and m0 > 0.0 and isinstance(tok_s, (int, float)) and tok_s > 0.0:
                            r["candidate_ratio"] = float(tok_s) / m0
                            r["candidate_ratio_baseline"] = f"{rname}:{pid}:arm0"
                            if floor_f is not None:
                                r["ratio_floor_ok"] = bool(r["candidate_ratio"] >= floor_f)
                                r["gross_regression_ratio_floor"] = floor_f
                                # Recompute final ok from recorded gates so a provisional early-arm0 miss clears
                                # when the complete matching arm0 baseline puts this run above the floor.
                                dec_ok_r = (
                                    isinstance(dec, dict)
                                    and dec.get("n") == r.get("gen")
                                    and isinstance(dec.get("ms"), (int, float))
                                    and float(dec["ms"]) > 0.0
                                    and float(tok_s) > 0.0
                                    and r.get("tokens_count") == r.get("gen")
                                )
                                r["ok"] = bool(
                                    r.get("returncode") == 0
                                    and type(r.get("returncode")) is int
                                    and not r.get("timed_out")
                                    and r.get("sha256_match") is True
                                    and r.get("nc2_banner_ok") is True
                                    and dec_ok_r
                                    and r.get("journal_run_ok") is True
                                    and (r.get("vram_within_cap") is not False)
                                    and r["ratio_floor_ok"] is True
                                )
                                if not r["ratio_floor_ok"]:
                                    gross_failures.append({
                                        "tag": r.get("tag"),
                                        "candidate_ratio": r["candidate_ratio"],
                                        "floor": floor_f,
                                        "baseline": f"{rname}:{pid}:arm0",
                                    })
                else:
                    for r in a1:
                        if r.get("override_lever") is not None:
                            continue
                        if r.get("ratio_floor_ok") is not True and floor_f is not None:
                            gross_failures.append({
                                "tag": r.get("tag"),
                                "candidate_ratio": r.get("candidate_ratio"),
                                "floor": floor_f,
                                "baseline": f"{rname}:aa_calibration:arm_ref",
                            })
                ratio_mean_ok = (speedup >= floor_f) if (speedup is not None and floor_f is not None) else None
                tables[pid] = {
                    "regime": rname,
                    "prompt_id": pid,
                    "kind": spec["kind"],
                    "gen": spec["gen"],
                    "prof": 0,
                    "arm_order": [r.get("arm") for r in prec],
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
                **(next(iter(self.regime_thresholds.values())) if len(self.regime_thresholds) == 1 else {}),
            }

        # Per-record OOD parity flags.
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
        """Persist receipt to disk and verify aa_calibration + preregistered_thresholds exist BEFORE candidates."""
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
            and isinstance(th, dict)
            and isinstance(th.get("n_aa"), int)
            and th["n_aa"] >= 1
            and isinstance(th.get("sigma_aa_log"), (int, float))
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
            self.aborted_reason = (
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
        # Persist and verify on disk BEFORE any candidate arm is timed.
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
        """Final journal snapshot before verdict; never treats None/unavailable or prior outage as PASS."""
        if self.journal_failed or self.baseline_faults is None:
            self.total_new_gpu_faults = None
            self.receipt["journal_failed"] = True
            self.receipt["journal_qualification_ok"] = False
            return False
        lines, note = read_kernel_journal()
        if lines is None:
            self.receipt["final_journal_note"] = note or "final kernel journal snapshot failed"
            self._fail_journal(note or "final kernel journal snapshot failed")
            return False
        fc = fault_counter(lines)
        self.last_fault_counter = fc
        self.receipt["journal_fault_count_after"] = journal_fault_count(fc)
        if fc is None:
            self._fail_journal("final kernel journal fault counter unavailable")
            return False
        self.total_new_gpu_faults = counter_delta_count(self.baseline_faults, fc)
        ok = type(self.total_new_gpu_faults) is int and self.total_new_gpu_faults == 0
        self.receipt["journal_qualification_ok"] = ok
        return ok

    def run_one(self, tag: str, section: str, *, arm: int, regime: str, prompt_id: str,
                prompt_text: str, gen: int, expected_sha: str | None, ctx: int, prof: bool = False,
                override_lever: str | None = None, timeout_s: float) -> dict[str, Any] | None:
        if self.aborted_reason is not None:
            return None
        if _STOP_SIGNAL:
            self.aborted_reason = f"signal {_STOP_SIGNAL} received before {tag}"
            return None
        if not self.check_mem_for_regime(regime, tag):
            return None

        is_candidate_abba = section in ("abba", "ood_abba") and arm != 0 and override_lever is None
        if is_candidate_abba:
            # Fail closed: never time a candidate arm before this regime's A/A calibration is complete.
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
                      card=self.args.card, regime=regime)
        cmd = [
            str(self.args.bin),
            "--model", str(self.args.model),
            "--card", "0",
            "--ctx", str(ctx),
            "--kv", "f16",
            "--mode", "lossless",
            "--gen", str(gen),
            "--prompt", prompt_text,
        ]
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
        pre_new = counter_delta_count(self.baseline_faults, before_counter) or 0
        if pre_new > 0:
            self.aborted_reason = f"{pre_new} pre-existing new GPU faults detected before {tag}"
            return None

        t0 = time.monotonic()
        timed_out = False
        last_poll = t0
        new_faults_during: int | None = 0 if before_counter is not None else None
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
                    mid_new = counter_delta_count(self.baseline_faults, cur_c) or 0
                    if mid_new > 0:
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
            self.last_fault_counter = after_counter
            if after_counter is not None and not self.journal_failed:
                campaign_new = counter_delta_count(self.baseline_faults, after_counter)
                self.total_new_gpu_faults = campaign_new
                new_faults_during = (
                    counter_delta_count(before_counter, after_counter)
                    if before_counter is not None else None
                )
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
            telemetry, expected_nc2_settings(arm, override_lever, regime)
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
        if section in ("abba", "ood_abba") and arm != 0 and override_lever is None:
            floor_val = float(self.regime_thresholds[regime]["gross_regression_ratio_floor"])
            if parsed["decode"] is not None and parsed["decode"]["tok_s"] > 0:
                if section == "ood_abba":
                    d0 = [
                        float(r["decode"]["tok_s"])
                        for r in self.records
                        if r.get("regime") == regime
                        and r.get("prompt_id") == prompt_id
                        and r.get("section") == "ood_abba"
                        and r.get("arm") == 0
                        and r.get("decode")
                        and float(r["decode"]["tok_s"]) > 0.0
                    ]
                    if d0:
                        candidate_ratio = float(parsed["decode"]["tok_s"]) / statistics.mean(d0)
                        candidate_ratio_baseline = f"{regime}:{prompt_id}:arm0"
                        ratio_floor_ok = bool(candidate_ratio >= floor_val)
                else:
                    aa = self.regime_aa[regime]
                    candidate_ratio = float(parsed["decode"]["tok_s"]) / float(aa["ref_decode_tok_s_mean"])
                    candidate_ratio_baseline = f"{regime}:aa_calibration:arm_ref"
                    ratio_floor_ok = bool(candidate_ratio >= floor_val)

        vram_ok: bool | None = None
        if ctx == 32768:
            vram_ok = parsed["vram_gib"] is not None and parsed["vram_gib"] <= self.vram_cap_gib

        ok = (
            rc == 0
            and not timed_out
            and parsed["sha256_match"]
            and banner_ok
            and dec_ok
            and journal_run_ok
            and (vram_ok is not False)
        )
        if is_candidate_abba and ratio_floor_ok is not True:
            ok = False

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
            "ctx": ctx,
            "gen": gen,
            "physical_card": int(self.args.card),
            "device_card_index": 0,
            "cmd": cmd,
            "env": summarize_env(env),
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
            "excluded_from_abba_means": section != "abba" and section != "ood_abba",
            **parsed,
            "ok": ok,
        }
        self.records.append(rec)

        print(
            f"[{tag}] rc={rc} wall={wall_s}s decode_tok_s={(parsed['decode'] or {}).get('tok_s')} "
            f"vram_gib={parsed['vram_gib']} sha_ok={parsed['sha256_match']} banner_ok={banner_ok} "
            f"pw={rec['banner_prewarm']} cand_ratio={candidate_ratio} "
            f"new_faults={campaign_new} ok={ok}",
            flush=True,
        )
        self.write_receipt(None)
        return rec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_bin = DEFAULT_BIN if Path(DEFAULT_BIN).exists() else FALLBACK_BIN
    p.add_argument("--bin", default=default_bin, help=f"b70_engine binary path (default {default_bin})")
    p.add_argument("--model", default=DEFAULT_MODEL, help="UD-Q4_K_XL shard-1 GGUF path")
    p.add_argument("--card", type=int, default=0, help="GPU card index (default 0)")
    p.add_argument("--out", default=DEFAULT_OUT, help="Output JSON receipt path")
    p.add_argument("--regime", choices=("warm_os_cache", "prewarm_ram", "both"), default="warm_os_cache",
                   help="Cache regime (never mixes regimes in one mean/table)")
    p.add_argument("--aa-pairs", type=int, default=2,
                   help="Number of live arm_ref->arm_ref A/A pairs run BEFORE candidate arms (>=1, default 2)")
    p.add_argument("--quick", action="store_true",
                   help="Fast verification: golden keeps 0->1->1->0, OOD runs 0->1 (all 3 OOD prompts still checked "
                        "for parity), prof on arm 1 only, single rollback lever, skips ctx=32768 and extra levers")
    p.add_argument("--timeout-s", type=float, default=900.0, help="Per-process timeout in seconds")
    p.add_argument("--vram-cap-gib", type=float, default=30.1, help="ctx=32768 VRAM ceiling in GiB (default 30.1)")
    p.add_argument("--oneapi-setvars", default=None, help="Path to oneAPI setvars.sh")
    p.add_argument("--no-source-oneapi", action="store_true", help="Do not source oneAPI; use caller environment")
    p.add_argument("--skip-rollback", action="store_true", help="Skip rollback matrix")
    p.add_argument("--skip-prof", action="store_true", help="Skip B70_PROF=1 diagnostic pass")
    p.add_argument("--skip-long-ctx", action="store_true", help="Skip ctx=32768 smoke")
    p.add_argument("--skip-ood", action="store_true", help="Skip OOD gen=128 prompts (explicit opt-out)")
    args = p.parse_args(argv)
    if args.aa_pairs < 1:
        print("ERROR: --aa-pairs must be >= 1", file=sys.stderr)
        return 2

    bin_path = Path(args.bin)
    if not bin_path.is_file():
        print(f"ERROR: binary not found: {bin_path}", file=sys.stderr)
        return 2
    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"ERROR: model GGUF not found: {model_path}", file=sys.stderr)
        return 2

    base_env, oneapi_note = source_oneapi_env(args.oneapi_setvars, args.no_source_oneapi)
    camp = Campaign(args, base_env, oneapi_note)
    camp.receipt["git_head"] = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip() or None
    camp.receipt["binary_sha256"] = sha256_file(bin_path)
    camp.receipt["binary_bytes"] = bin_path.stat().st_size
    camp.receipt["model_shard1_bytes"] = model_path.stat().st_size
    camp.receipt["skip_flags"] = {
        "skip_rollback": bool(args.skip_rollback),
        "skip_prof": bool(args.skip_prof),
        "skip_long_ctx": bool(args.skip_long_ctx),
        "skip_ood": bool(args.skip_ood),
    }

    # Fail closed immediately on unavailable kernel journal: never launch any GPU process without journal access.
    if camp.baseline_faults is None:
        camp.aborted_reason = f"kernel journal unavailable at campaign start: {camp.journal_note}"
        camp.write_receipt(False)
        print(f"RESULT_JSON {camp.out_path}")
        print(f"WAVE_NC3_PASS=0 FAIL_CLOSED missing_journal TOTAL_NEW_GPU_FAULTS={camp.total_new_gpu_faults}")
        return 1

    for regime in camp.regimes_requested:
        if camp.aborted_reason or _STOP_SIGNAL:
            break
        if not camp.check_mem_for_regime(regime, f"{regime} start"):
            camp.write_receipt(False)
            break

        # Untimed OS-cache warmup on arm 1 (never part of any A/A, ABBA or ratio mean).
        warm = camp.run_one(
            f"{regime}_warmup_arm1", "warmup", arm=1, regime=regime, prompt_id=GOLDEN_PROMPT_ID,
            prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN, expected_sha=EXPECTED_SHA256, ctx=4096,
            prof=False, timeout_s=args.timeout_s,
        )
        if warm is None or camp.aborted_reason:
            camp.write_receipt(None)
            break

        # Live A/A calibration BEFORE any candidate arm, persisted and verified on disk.
        if not camp.run_aa_calibration(regime, args.timeout_s):
            camp.aborted_reason = camp.aborted_reason or f"A/A calibration failed for regime {regime}"
            camp.write_receipt(False)
            break

        # Golden gen=32 fresh-process 0 -> 1 -> 1 -> 0 ABBA on B70_PROF=0.
        if not camp.receipt["preregistered_thresholds_written_before_candidates"]:
            camp.aborted_reason = f"A/A thresholds were not persisted before candidates in {regime}"
            camp.write_receipt(False)
            break
        now_cand_ts = utc_now()
        camp.regime_candidate_started_utc.setdefault(regime, now_cand_ts)
        if camp.receipt["candidate_arms_started_utc"] is None:
            camp.receipt["candidate_arms_started_utc"] = now_cand_ts
        golden_order = [0, 1, 1, 0]
        for idx, arm in enumerate(golden_order):
            if camp.aborted_reason:
                break
            camp.run_one(
                f"{regime}_abba_{idx}_arm{arm}", "abba", arm=arm, regime=regime, prompt_id=GOLDEN_PROMPT_ID,
                prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN, expected_sha=EXPECTED_SHA256, ctx=4096,
                prof=False, timeout_s=args.timeout_s,
            )
        camp.write_receipt(None)

        # Three OOD gen=128 prompts: exact arm0 == arm1 token SHA parity checked per prompt.
        if not args.skip_ood:
            ood_order = [0, 1] if args.quick else [0, 1, 1, 0]
            for spec in OOD_PROMPTS:
                if camp.aborted_reason:
                    break
                for idx, arm in enumerate(ood_order):
                    if camp.aborted_reason:
                        break
                    camp.run_one(
                        f"{regime}_{spec['prompt_id']}_{idx}_arm{arm}", "ood_abba",
                        arm=arm, regime=regime, prompt_id=spec["prompt_id"], prompt_text=spec["prompt"],
                        gen=OOD_GEN, expected_sha=None, ctx=4096, prof=False, timeout_s=args.timeout_s,
                    )
                camp.write_receipt(None)

        # Isolated B70_PROF=1 diagnostic (never mixed into warm ABBA means).
        if not args.skip_prof and not camp.aborted_reason:
            prof_arms = [1] if args.quick else [0, 1]
            for arm in prof_arms:
                camp.run_one(
                    f"{regime}_prof_arm{arm}", "prof_diagnostic", arm=arm, regime=regime,
                    prompt_id=GOLDEN_PROMPT_ID, prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN,
                    expected_sha=EXPECTED_SHA256, ctx=4096, prof=True, timeout_s=args.timeout_s,
                )
                if camp.aborted_reason:
                    break

        # Rollback & opt-in matrix on golden prompt.
        if not args.skip_rollback and not camp.aborted_reason:
            if args.quick:
                levers = ["B70_NEMOCHONK_XETILE16"]
            else:
                levers = list(ROLLBACK_LEVERS)
                if regime == "prewarm_ram":
                    levers.append("B70_NEMOCHONK_DIRECT_DMA")
                    levers.append("B70_NEMOCHONK_PREWARM=0")
            for lever in levers:
                if camp.aborted_reason:
                    break
                safe = lever.removeprefix("B70_NEMOCHONK_").lower().replace("_", "").replace("=", "")
                camp.run_one(
                    f"{regime}_rollback_{safe}", "rollback", arm=1, regime=regime,
                    prompt_id=GOLDEN_PROMPT_ID, prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN,
                    expected_sha=EXPECTED_SHA256, ctx=4096, prof=False, override_lever=lever,
                    timeout_s=args.timeout_s,
                )

        # ctx=32768 smoke on arm 1 defaults (VRAM <= 30.1 GiB and exact golden SHA).
        if not args.quick and not args.skip_long_ctx and not camp.aborted_reason:
            camp.run_one(
                f"{regime}_ctx32768_smoke", "ctx32768_smoke", arm=1, regime=regime,
                prompt_id=GOLDEN_PROMPT_ID, prompt_text=DEFAULT_PROMPT, gen=GOLDEN_GEN,
                expected_sha=EXPECTED_SHA256, ctx=32768, prof=False, timeout_s=args.timeout_s,
            )
        camp.write_receipt(None)

    # Verify run completeness against the preregistered expected count (honors explicit skip flags only).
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
        ["rollback levers other than B70_NEMOCHONK_XETILE16",
         "ctx32768_smoke", "B70_PROF=1 arm 0", "OOD ABBA second 1->0 pair"]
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

    camp.sync_receipt_summaries()
    fc_ok, fc_errs = evaluate_fail_closed(camp.receipt)
    if not fc_ok:
        camp.receipt["fail_closed_errors"] = fc_errs
    else:
        camp.receipt["fail_closed_errors"] = []
    final_pass = bool(fc_ok and faults_ok and camp.aborted_reason is None)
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
        f"WAVE_NC3_PASS={int(final_pass)} TOTAL_NEW_GPU_FAULTS={camp.total_new_gpu_faults} "
        f"runs={len(camp.records)}/{camp.receipt['expected_run_count']} aborted={camp.aborted_reason}"
    )
    cleanup_all_procs()
    return 0 if final_pass else 1


if __name__ == "__main__":
    sys.exit(main())
