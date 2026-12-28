#!/usr/bin/env python3
"""Wave-NC2 live Card-0 ABBA benchmark runner for NemoChonk-Nano-95B-A7B-Preview UD-Q4_K_XL.

Stages (all fresh one-shot b70_engine processes, never --serve, never B70_PROF in warm diagnostic ABBA):
  0. Untimed warmup pass (arm 1) to bring the prompt's active experts into OS buffer cache.
  1. Warm diagnostic ABBA: 0 -> 1 -> 1 -> 0 on B70_PROF=0 with
       --ctx 4096 --kv f16 --mode lossless --gen 32 --prompt "The capital of France is"
     Arm 0 (Wave-NC1 baseline): B70_NEMOCHONK_XETILE16=0 B70_NEMOCHONK_VRAM_EXPERTS_MIB=0
       B70_NEMOCHONK_PREFETCH=0 B70_NEMOCHONK_DIRECT_DMA=0
     Arm 1 (Wave-NC2 defaults: xetile16=1, cache=auto, prefetch=0, direct_dma=0): all four env vars UNSET, B70_PROF=0.
  2. Separate B70_PROF=1 diagnostic passes (arm 0 and arm 1; NEVER mixed into warm_diagnostic_abba).
  3. Rollback & opt-in checks: B70_NEMOCHONK_XETILE16=0, B70_NEMOCHONK_VRAM_EXPERTS_MIB=0, and opt-in B70_NEMOCHONK_PREFETCH=1.
  4. ctx=32768 smoke (arm 1 defaults, --gen 32): checks VRAM <= 30.1 GiB and exact golden SHA.

Every arm checks exact token SHA-256 c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73
(SHA-256 of "TOKENS " + comma-joined generated token IDs with NO trailing newline, and verifies the
[nemochonk] stderr NC2 telemetry banner matches the arm's effective xetile16/prefetch/direct_dma/cache_slots).

Kernel journal faults (`journalctl -k -b --no-pager`, falling back to sudo -S with the host's password file if needed)
are counted before and after every run and over the whole campaign into TOTAL_NEW_GPU_FAULTS. Journal access is
REQUIRED for PASS: an unavailable journal or a failed post-baseline snapshot fails qualification (never None == PASS).
New GPU faults or a subprocess timeout abort remaining stages cleanly (graceful process stop, zero servers left running).

Usage:
  python3 -B scripts/bench_nemochonk_nc2.py
  python3 -B scripts/bench_nemochonk_nc2.py --quick --out /tmp/nc2_quick.json
  python3 -B scripts/bench_nemochonk_nc2.py --bin arcane/build/b70_engine --card 0 --out results/nemochonk-1x-wave2.json
"""

from __future__ import annotations

import argparse
import atexit
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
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
DEFAULT_OUT = str(REPO_ROOT / "results" / "nemochonk-1x-wave2.json")
EXPECTED_SHA256 = "c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73"
DEFAULT_PROMPT = "The capital of France is"

NC2_KEYS = (
    "B70_NEMOCHONK_XETILE16",
    "B70_NEMOCHONK_VRAM_EXPERTS_MIB",
    "B70_NEMOCHONK_PREFETCH",
    "B70_NEMOCHONK_DIRECT_DMA",
)
ROLLBACK_LEVERS = (
    "B70_NEMOCHONK_XETILE16",
    "B70_NEMOCHONK_VRAM_EXPERTS_MIB",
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


def sha256_tokens(tokens: list[int]) -> str:
    csv_str = ",".join(str(t) for t in tokens)
    return hashlib.sha256(("TOKENS " + csv_str).encode("utf-8")).hexdigest()


def parse_nc2_banner(stderr: str) -> dict[str, int] | None:
    """Parse effective NC2 telemetry from a `[nemochonk]` stderr banner line.

    Each regex searches anywhere on the line so surrounding banner text is tolerated.
    Returns None when no single banner line carries all four fields.
    """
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
            }
    return None


def expected_nc2_settings(arm: int, override_lever: str | None) -> dict[str, Any]:
    cache_zero = arm == 0
    if arm == 0:
        exp = {"xetile16": 0, "prefetch": 0, "direct_dma": 0}
    elif arm == 1:
        exp = {"xetile16": 1, "prefetch": 0, "direct_dma": 0}
    else:
        raise ValueError(f"arm must be 0 or 1, got {arm}")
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
    exp["cache_zero"] = cache_zero
    return exp


def verify_nc2_banner(telemetry: dict[str, int] | None, expected: dict[str, Any]) -> tuple[bool, list[str]]:
    if telemetry is None:
        return False, ["missing [nemochonk] stderr banner with xetile16/prefetch/direct_dma/cache_slots telemetry"]
    errs: list[str] = []
    for k in ("xetile16", "prefetch", "direct_dma"):
        if telemetry[k] != expected[k]:
            errs.append(f"{k}={telemetry[k]} != expected {expected[k]}")
    if expected["cache_zero"]:
        if telemetry["cache_slots"] != 0:
            errs.append(f"cache_slots={telemetry['cache_slots']} != expected 0 (cache disabled)")
    elif telemetry["cache_slots"] <= 0:
        errs.append(f"cache_slots={telemetry['cache_slots']} not > 0 (cache should be enabled)")
    return (not errs), errs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_engine_output(stdout: str, stderr: str) -> dict[str, Any]:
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
        "sha256_match": tok_sha == EXPECTED_SHA256,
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
            override_lever: str | None = None, card: int = 0) -> dict[str, str]:
    env = dict(base_env)
    for k in (*NC2_KEYS, *INHERITED_OVERRIDE_KEYS, "B70_PROF"):
        env.pop(k, None)
    env["B70_PROF"] = "1" if prof else "0"
    env["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{card}"
    if arm == 0:
        for k in NC2_KEYS:
            env[k] = "0"
    elif arm == 1:
        # All Wave-NC2 defaults on: leave NC2_KEYS unset so binary defaults apply.
        pass
    else:
        raise ValueError(f"arm must be 0 or 1, got {arm}")
    if override_lever is not None:
        if override_lever == "B70_NEMOCHONK_PREFETCH=1":
            env["B70_NEMOCHONK_PREFETCH"] = "1"
        elif override_lever in NC2_KEYS:
            env[override_lever] = "0"
        else:
            raise ValueError(f"unknown rollback lever {override_lever}")
    return env


def summarize_env(env: dict[str, str]) -> dict[str, Any]:
    return {k: env.get(k) for k in (*NC2_KEYS, "B70_PROF", "ONEAPI_DEVICE_SELECTOR")}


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
        self.total_new_gpu_faults: int | None = 0
        self.aborted_reason: str | None = None
        self.records: list[dict[str, Any]] = []

        j_lines, note = read_kernel_journal()
        if j_lines is None:
            self.journal_note = note or "kernel journal unavailable (fails qualification)"
            self.baseline_faults = None
        else:
            self.baseline_faults = fault_counter(j_lines)
            self.last_fault_counter = self.baseline_faults

        self.receipt: dict[str, Any] = {
            "schema": "nemochonk-wave-nc2-abba-receipt-v1",
            "generated_utc_start": datetime.now(timezone.utc).isoformat(),
            "host": socket.gethostname(),
            "quick": bool(args.quick),
            "model": str(args.model),
            "binary": str(args.bin),
            "card": int(args.card),
            "expected_sha256": EXPECTED_SHA256,
            "prompt": DEFAULT_PROMPT,
            "kv": "f16",
            "mode": "lossless",
            "ctx": 4096,
            "gen": int(args.gen),
            "oneapi_env_note": oneapi_note,
            "arm_definitions": {
                "0": {k: "0" for k in NC2_KEYS},
                "1": ("Wave-NC2 defaults on (xetile16=1, cache=auto, prefetch=0, direct_dma=0; "
                      "all NC2_KEYS unset), B70_PROF=0"),
            },
            "journal_available": self.baseline_faults is not None,
            "journal_note": self.journal_note,
            "journal_fault_count_baseline": journal_fault_count(self.baseline_faults),
            "TOTAL_NEW_GPU_FAULTS": 0 if self.baseline_faults is not None else None,
        }

    def write_receipt(self, pass_value: bool | None = None) -> None:
        abba_runs = [r for r in self.records if r.get("section") == "abba"]
        s0 = [r["decode"]["tok_s"] for r in abba_runs if r.get("arm") == 0 and r.get("decode")]
        s1 = [r["decode"]["tok_s"] for r in abba_runs if r.get("arm") == 1 and r.get("decode")]
        t0 = [r["decode"]["ms"] for r in abba_runs if r.get("arm") == 0 and r.get("decode")]
        t1 = [r["decode"]["ms"] for r in abba_runs if r.get("arm") == 1 and r.get("decode")]
        p0 = [r["prefill"]["tok_s"] for r in abba_runs if r.get("arm") == 0 and r.get("prefill")]
        p1 = [r["prefill"]["tok_s"] for r in abba_runs if r.get("arm") == 1 and r.get("prefill")]
        pm0 = [r["prefill"]["ms"] for r in abba_runs if r.get("arm") == 0 and r.get("prefill")]
        pm1 = [r["prefill"]["ms"] for r in abba_runs if r.get("arm") == 1 and r.get("prefill")]

        sha_bad = [
            {"tag": r["tag"], "got": r.get("tokens_sha256"), "rc": r.get("returncode")}
            for r in self.records if not r.get("sha256_match")
        ]
        self.receipt.update({
            "generated_utc_updated": datetime.now(timezone.utc).isoformat(),
            "warmup_runs": [r for r in self.records if r.get("section") == "warmup"],
            "abba_runs": abba_runs,
            "warm_diagnostic_abba": {
                "diagnostic_note": "Warm OS-cache 6-token diagnostic ABBA after identical-prompt warmup; not a cold-cache OOD headline",
                "prof": 0,
                "b70_prof_in_warm_abba": False,
                "arm_order": [r["arm"] for r in abba_runs],
                "complete_0_1_1_0": [r["arm"] for r in abba_runs] == [0, 1, 1, 0],
                "arm0_decode_tok_s": s0,
                "arm1_decode_tok_s": s1,
                "arm0_decode_tok_s_mean": statistics.mean(s0) if s0 else None,
                "arm1_decode_tok_s_mean": statistics.mean(s1) if s1 else None,
                "arm0_decode_ms_mean": statistics.mean(t0) if t0 else None,
                "arm1_decode_ms_mean": statistics.mean(t1) if t1 else None,
                "decode_tok_s_speedup_arm1_over_arm0": (
                    (statistics.mean(s1) / statistics.mean(s0)) if s0 and s1 and statistics.mean(s0) > 0 else None
                ),
                "arm0_prefill_tok_s": p0,
                "arm1_prefill_tok_s": p1,
                "arm0_prefill_tok_s_mean": statistics.mean(p0) if p0 else None,
                "arm1_prefill_tok_s_mean": statistics.mean(p1) if p1 else None,
                "arm0_prefill_ms_mean": statistics.mean(pm0) if pm0 else None,
                "arm1_prefill_ms_mean": statistics.mean(pm1) if pm1 else None,
                "prefill_tok_s_speedup_arm1_over_arm0": (
                    (statistics.mean(p1) / statistics.mean(p0)) if p0 and p1 and statistics.mean(p0) > 0 else None
                ),
            },
            "prof_diagnostic": [r for r in self.records if r.get("section") == "prof_diagnostic"],
            "prof_diagnostic_excluded_from_warm_abba": True,
            "rollback_matrix": [r for r in self.records if r.get("section") == "rollback"],
            "ctx32768_smoke": [r for r in self.records if r.get("section") == "ctx32768_smoke"],
            "total_runs": len(self.records),
            "all_sha_match": not sha_bad and len(self.records) > 0,
            "sha_mismatches": sha_bad,
            "aborted_reason": self.aborted_reason,
        })
        if pass_value is not None:
            self.receipt["pass"] = pass_value
        self.receipt["TOTAL_NEW_GPU_FAULTS"] = self.total_new_gpu_faults
        self.receipt["journal_fault_count_after"] = journal_fault_count(self.last_fault_counter)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out_path.with_suffix(self.out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.out_path)

    def take_final_journal_snapshot(self) -> bool:
        """Final journal snapshot before verdict; never treats None/unavailable as PASS."""
        lines, note = read_kernel_journal()
        if lines is None:
            self.receipt["final_journal_note"] = note or "final kernel journal snapshot failed"
            self.total_new_gpu_faults = None
            return False
        fc = fault_counter(lines)
        self.last_fault_counter = fc
        self.receipt["journal_fault_count_after"] = journal_fault_count(fc)
        if self.baseline_faults is None:
            self.total_new_gpu_faults = None
            return False
        self.total_new_gpu_faults = counter_delta_count(self.baseline_faults, fc)
        return self.total_new_gpu_faults == 0

    def run_one(self, tag: str, section: str, *, arm: int, ctx: int, prof: bool = False,
                override_lever: str | None = None, timeout_s: float) -> dict[str, Any] | None:
        if self.aborted_reason is not None:
            return None
        if _STOP_SIGNAL:
            self.aborted_reason = f"signal {_STOP_SIGNAL} received before {tag}"
            return None

        env = arm_env(self.base_env, arm, prof=prof, override_lever=override_lever, card=self.args.card)
        # ONEAPI_DEVICE_SELECTOR=level_zero:<physical card> exposes only that card as level_zero device 0.
        cmd = [
            str(self.args.bin),
            "--model", str(self.args.model),
            "--card", "0",
            "--ctx", str(ctx),
            "--kv", "f16",
            "--mode", "lossless",
            "--gen", str(self.args.gen),
            "--prompt", DEFAULT_PROMPT,
        ]
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = self.log_dir / f"{tag}.stdout.log"
        stderr_path = self.log_dir / f"{tag}.stderr.log"

        before_lines, before_note = read_kernel_journal()
        before_counter = fault_counter(before_lines)
        before_count = journal_fault_count(before_counter)
        if self.baseline_faults is None or before_counter is None:
            self.aborted_reason = f"kernel journal unavailable before {tag}: {before_note or self.journal_note}"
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
                    if self.baseline_faults is None or cur_c is None:
                        self.aborted_reason = (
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
            if proc is not None:
                rc_done = proc.returncode
            else:
                rc_done = -1
            _unregister_proc(proc)
            out_f.close()
            err_f.close()

        wall_s = round(time.monotonic() - t0, 3)
        after_lines, _ = read_kernel_journal()
        after_counter = fault_counter(after_lines)
        after_count = journal_fault_count(after_counter)
        if self.baseline_faults is not None:
            self.last_fault_counter = after_counter
            if after_counter is not None:
                campaign_new = counter_delta_count(self.baseline_faults, after_counter)
                self.total_new_gpu_faults = campaign_new
                new_faults_during = (
                    counter_delta_count(before_counter, after_counter)
                    if before_counter is not None else None
                )
                if campaign_new is not None and campaign_new > 0 and self.aborted_reason is None:
                    self.aborted_reason = f"{campaign_new} new GPU faults after {tag}; stopping new launches"
            else:
                # Transient journal failure after a valid baseline: never accepted as PASS.
                campaign_new = None
                self.receipt.setdefault("journal_transient_failures", []).append(tag)
        else:
            campaign_new = None

        stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
        parsed = parse_engine_output(stdout, stderr)

        rc = proc.returncode if proc is not None and proc.returncode is not None else rc_done
        dec_ok = (
            parsed["decode"] is not None
            and parsed["decode"]["n"] == self.args.gen
            and parsed["decode"]["ms"] > 0.0
            and parsed["decode"]["tok_s"] > 0.0
        )
        telemetry = parse_nc2_banner(stderr)
        banner_ok, banner_errs = verify_nc2_banner(telemetry, expected_nc2_settings(arm, override_lever))
        journal_run_ok = (
            self.baseline_faults is not None
            and before_counter is not None
            and after_counter is not None
            and campaign_new == 0
            and new_faults_during == 0
        )
        ok = (
            rc == 0
            and not timed_out
            and parsed["sha256_match"]
            and banner_ok
            and dec_ok
            and journal_run_ok
        )
        rec: dict[str, Any] = {
            "tag": tag,
            "section": section,
            "arm": arm,
            "prof": bool(prof),
            "override_lever": override_lever,
            "ctx": ctx,
            "gen": self.args.gen,
            "physical_card": int(self.args.card),
            "device_card_index": 0,
            "cmd": cmd,
            "env": summarize_env(env),
            "nc2_telemetry": telemetry,
            "nc2_banner_ok": banner_ok,
            "nc2_banner_errors": banner_errs,
            "returncode": rc,
            "timed_out": timed_out,
            "wall_s": wall_s,
            "stdout_log": str(stdout_path),
            "stderr_log": str(stderr_path),
            "journal_faults_before": before_count,
            "journal_faults_after": after_count,
            "journal_new_faults_this_run": new_faults_during,
            "TOTAL_NEW_GPU_FAULTS": campaign_new,
            **parsed,
            "ok": ok,
        }
        self.records.append(rec)
        print(
            f"[{tag}] rc={rc} wall={wall_s}s decode_tok_s={(parsed['decode'] or {}).get('tok_s')} "
            f"vram_gib={parsed['vram_gib']} sha_ok={parsed['sha256_match']} banner_ok={banner_ok} "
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
    p.add_argument("--quick", action="store_true",
                   help="Reduced smoke: 0->1 ABBA pair, B70_PROF=1 on arm 1 only, XETILE16=0 rollback only, skip ctx=32768")
    p.add_argument("--gen", type=int, default=32, help="Generated tokens (keep 32 for golden SHA)")
    p.add_argument("--timeout-s", type=float, default=900.0, help="Per-process timeout in seconds")
    p.add_argument("--vram-cap-gib", type=float, default=30.1, help="ctx=32768 VRAM ceiling in GiB (default 30.1)")
    p.add_argument("--oneapi-setvars", default=None, help="Path to oneAPI setvars.sh")
    p.add_argument("--no-source-oneapi", action="store_true", help="Do not source oneAPI; use caller environment")
    p.add_argument("--skip-rollback", action="store_true", help="Skip rollback matrix")
    p.add_argument("--skip-prof", action="store_true", help="Skip B70_PROF=1 diagnostic pass")
    p.add_argument("--skip-long-ctx", action="store_true", help="Skip ctx=32768 smoke")
    args = p.parse_args(argv)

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

    if args.gen != 32:
        print("NOTE: --gen != 32 changes output token count and will NOT match the 32-token golden SHA", file=sys.stderr)

    # Untimed warmup pass to bring the prompt's active experts into OS buffer cache (excluded from warm_diagnostic_abba).
    camp.run_one("warmup_arm1", "warmup", arm=1, ctx=4096, prof=False, timeout_s=args.timeout_s)

    abba_order = [0, 1] if args.quick else [0, 1, 1, 0]
    for idx, arm in enumerate(abba_order):
        if camp.aborted_reason:
            break
        camp.run_one(f"abba_{idx}_arm{arm}", "abba", arm=arm, ctx=4096, prof=False, timeout_s=args.timeout_s)

    if not args.skip_prof and not camp.aborted_reason:
        prof_arms = [1] if args.quick else [0, 1]
        for arm in prof_arms:
            camp.run_one(f"prof_arm{arm}", "prof_diagnostic", arm=arm, ctx=4096, prof=True,
                         timeout_s=args.timeout_s)
            if camp.aborted_reason:
                break

    levers = ["B70_NEMOCHONK_XETILE16"] if args.quick else list(ROLLBACK_LEVERS)
    if args.skip_rollback:
        levers = []
    for lever in levers:
        if camp.aborted_reason:
            break
        safe = lever.removeprefix("B70_NEMOCHONK_").lower().replace("_", "")
        camp.run_one(f"rollback_{safe}", "rollback", arm=1, ctx=4096, prof=False,
                     override_lever=lever, timeout_s=args.timeout_s)
    optin_prefetch = (not args.quick and not args.skip_rollback)
    if optin_prefetch and not camp.aborted_reason:
        camp.run_one("optin_prefetch", "rollback", arm=1, ctx=4096, prof=False,
                     override_lever="B70_NEMOCHONK_PREFETCH=1", timeout_s=args.timeout_s)

    if not args.quick and not args.skip_long_ctx and not camp.aborted_reason:
        smoke = camp.run_one("ctx32768_smoke", "ctx32768_smoke", arm=1, ctx=32768, prof=False,
                             timeout_s=args.timeout_s)
        if smoke is not None:
            vram_ok = smoke.get("vram_gib") is not None and smoke["vram_gib"] <= args.vram_cap_gib
            smoke["vram_cap_gib"] = args.vram_cap_gib
            smoke["vram_within_cap"] = vram_ok
            smoke["ok"] = bool(smoke["ok"] and vram_ok)

    all_ran_ok = all(bool(r.get("ok")) for r in camp.records) and len(camp.records) > 0
    expected_run_count = (
        1
        + len(abba_order)
        + (0 if args.skip_prof else (1 if args.quick else 2))
        + len(levers)
        + (1 if optin_prefetch else 0)
        + (1 if (not args.quick and not args.skip_long_ctx) else 0)
    )
    smoke_ok = True
    if not args.quick and not args.skip_long_ctx:
        smokes = [r for r in camp.records if r.get("section") == "ctx32768_smoke"]
        smoke_ok = len(smokes) == 1 and all(
            r.get("vram_within_cap") is True or (
                r.get("vram_gib") is not None and r["vram_gib"] <= args.vram_cap_gib
            )
            for r in smokes
        )

    # Compute final journal state and verdict ONLY AFTER the final journal snapshot.
    final_snapshot_ok = camp.take_final_journal_snapshot()
    faults_ok = bool(
        camp.baseline_faults is not None
        and final_snapshot_ok
        and camp.total_new_gpu_faults == 0
    )
    final_pass = (
        all_ran_ok
        and len(camp.records) == expected_run_count
        and camp.aborted_reason is None
        and faults_ok
        and smoke_ok
    )
    camp.receipt["expected_run_count"] = expected_run_count
    camp.receipt["journal_qualification_ok"] = faults_ok
    camp.receipt["quick_skipped"] = (
        ["rollback matrix levers other than B70_NEMOCHONK_XETILE16", "ctx32768_smoke",
         "B70_PROF=1 arm 0", "second ABBA 1->0 pair"]
        if args.quick else []
    )
    camp.receipt["generated_utc_end"] = datetime.now(timezone.utc).isoformat()
    camp.write_receipt(final_pass)

    print(f"RESULT_JSON {camp.out_path}")
    print(f"WAVE_NC2_PASS={int(final_pass)} TOTAL_NEW_GPU_FAULTS={camp.total_new_gpu_faults} "
          f"runs={len(camp.records)}/{expected_run_count} aborted={camp.aborted_reason}")
    cleanup_all_procs()
    return 0 if final_pass else 1


if __name__ == "__main__":
    sys.exit(main())
