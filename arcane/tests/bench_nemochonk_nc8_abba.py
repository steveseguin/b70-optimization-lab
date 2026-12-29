#!/usr/bin/env python3
"""Wave-NC8 Track B Card-0 ABBA & 0-ULP parity runner for NemoChonk double-buffered batch k+1 H2D pipeline.

Strictly separated regimes:
  - warm_os_cache: ABBA arm0 (B70_NEMOCHONK_H2D_PIPELINED=0) vs arm1 (B70_NEMOCHONK_H2D_PIPELINED=1) on the golden
    prompt and OOD prompts, plus =0 rollback levers (H2D_PIPELINED, HC_FUSE, HC_V2, GDP_V2, Q8_V2) and a B70_PROF=1
    diagnostic verifying that gdp_rec_v2 launches are captured inside gdp_prep_rec and that the historical
    'gdp_prep_rec -> gdp_prep_rec' idle gap (~2.675 ms/step) disappears.
  - prewarm_ram (opt-in via --include-prewarm-ram, B70_NEMOCHONK_PREWARM=ram): same ABBA isolation.

Provenance and fail-closed rules (modeled on scripts/bench_nemochonk_nc7.py):
  - Pure stdlib, zero third-party imports, zero .sleep() polling loops (blocking subprocess communicate/wait only).
  - Exact engine flags: --mode lossless --kv f16 --ctx <ctx> --draft <draft> --spec <spec> --card 0.
  - Single-DECODE-line (pre-TEXT stdout), single-prewarm=-line ('[nemochonk] expert cache:') strict parsing.
  - Exact token SHA-256 parity: arm0 == arm1 (and == known golden SHA where pinned, or configured per prompt).
  - Finite positive tok/step and tok/s cross-checked against DECODE n/ms/steps.
  - journalctl GPU-fault multiset delta check: TOTAL_NEW_GPU_FAULTS must be 0 (unavailable journal fails closed).
  - evaluate_receipt() independently re-parses stored raw stdout/stderr and re-verifies every contract from scratch.

Offline verification (no GPU, no journalctl, no engine subprocesses):
  PYTHONDONTWRITEBYTECODE=1 python3 -B arcane/tests/bench_nemochonk_nc8_abba.py --self-test
"""

from __future__ import annotations

import argparse
import ast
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
import subprocess
import sys
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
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
DEFAULT_OUT = str(REPO_ROOT / "results" / "nemochonk-1x-nc8-h2d-abba.json")

DEFAULT_CTX = 4096
DEFAULT_SPEC = 3
CARD = 0
DEFAULT_KV = "f16"
DEFAULT_MODE = "lossless"

GOLDEN_PROMPT_ID = "golden_france"
GOLDEN_PROMPT = "The capital of France is"
GOLDEN_GEN = 32
OOD_GEN = 128

GOLDEN_SHA256 = "c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73"
# Known token SHA-256s from Wave-NC7 golden/OOD runs at ctx=4096, spec=3, mode=lossless, kv=f16, gen=32/128.
KNOWN_GOLDEN_SHAS: dict[str, str] = {
    GOLDEN_PROMPT_ID: GOLDEN_SHA256,
    "ood_code": "90eef2787fdff6a45f06ce2a75302fa124c6dbeb09a282db57a999687d304c6c",
    "ood_math": "85f41ce0887a745f1bc9503412f47da622037dcdbf8438b505feb7d730361466",
    "ood_prose": "c5d3e3eb0a023cb308c31b6238111c05c01d40b1d96b3019c635d44f16fdd1b6",
}

PROMPTS: tuple[dict[str, Any], ...] = (
    {"prompt_id": GOLDEN_PROMPT_ID, "kind": "golden", "is_golden": True, "gen": GOLDEN_GEN, "prompt": GOLDEN_PROMPT},
    {
        "prompt_id": "ood_code",
        "kind": "code",
        "is_golden": False,
        "gen": OOD_GEN,
        "prompt": (
            "Write a Python function that computes the Levenshtein edit distance between two strings "
            "using two rows of memory, and explain each loop invariant."
        ),
    },
    {
        "prompt_id": "ood_math",
        "kind": "math",
        "is_golden": False,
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
        "is_golden": False,
        "gen": OOD_GEN,
        "prompt": (
            "Write a quiet, atmospheric opening scene about a night-train conductor crossing a salt desert "
            "who notices a lighthouse blinking on the horizon."
        ),
    },
)

H2D_PIPELINED_ENV = "B70_NEMOCHONK_H2D_PIPELINED"
PREWARM_ENV = "B70_NEMOCHONK_PREWARM"
PROF_ENV = "B70_PROF"
HC_FUSE_ENV = "B70_NEMOCHONK_HC_FUSE"
HC_V2_ENV = "B70_NEMOCHONK_HC_V2"
GDP_V2_ENV = "B70_NEMOCHONK_GDP_V2"
Q8_V2_ENV = "B70_NEMOCHONK_Q8_V2"

REGIME_PREWARM = {"warm_os_cache": "0", "prewarm_ram": "ram"}
ROLLBACK_LEVERS: tuple[str, ...] = (
    f"{H2D_PIPELINED_ENV}=0",
    f"{HC_FUSE_ENV}=0",
    f"{HC_V2_ENV}=0",
    f"{GDP_V2_ENV}=0",
    f"{Q8_V2_ENV}=0",
)
H2D_ROLLBACK, HC_FUSE_ROLLBACK, HC_V2_ROLLBACK, GDP_V2_ROLLBACK, Q8_V2_ROLLBACK = ROLLBACK_LEVERS

PROF_CASE_ON = "gdp_v2_on"
PROF_CASE_OFF = "gdp_v2_off"
PROF_CASES = (PROF_CASE_ON, PROF_CASE_OFF)

DEFAULT_PROF_GAP_MAX_MS = 0.25       # historical broken gdp_prep_rec -> gdp_prep_rec gap was ~2.675 ms/step
PROF_GAP_ABS_MAX_MS = 1.0            # verifier ceiling on configured threshold (cannot be loosened arbitrarily)
DEFAULT_RATIO_FLOOR = 0.90
MAX_VRAM_GIB = 30.1
MIN_PREWARM_MEM_GIB = 60.0
MAX_VRAM_GIB_LIMIT = 32.0

BANNER_INT01_FIELDS = (
    "xetile16", "prefetch", "direct_dma", "async_h2d", "hnorm_post", "q8_fast", "gdp_fuse",
    "hc_fuse", "q8_v2", "gdp_v2", "hc_v2", "h2d_pipelined",
)
BANNER_SPECIAL_FIELDS = ("cache_slots", "mtp", "shadow")

RE_CARD_LINE = re.compile(r"^\[nemochonk\][ \t]+card[ \t]+\d+:")
RE_EXPERT_CACHE_LINE = re.compile(r"^\[nemochonk\][ \t]+expert cache:")
RE_PREWARM = re.compile(r"(?:^|\s)prewarm=(0|mmap|ram)(?=\s|$)")
RE_PREWARM_RAW = re.compile(r"(?:^|\s)prewarm=")

RE_DECODE_ANY = re.compile(r"^DECODE\b[^\n]*$", re.M)
RE_DECODE = re.compile(
    r"^DECODE[ \t]+(\d+)[ \t]+tok[ \t]+in[ \t]+([0-9]+(?:\.[0-9]+)?)[ \t]+ms[ \t]+"
    r"\(([0-9]+(?:\.[0-9]+)?)[ \t]+tok/s\)"
)
RE_TOKENS = re.compile(r"^TOKENS[ \t]+([0-9]+(?:,[0-9]+)*)[ \t]*$", re.M)
RE_TOKENS_RAW = re.compile(r"^TOKENS\b[^\n]*$", re.M)
RE_TEXT_START = re.compile(r"^TEXT[ \t]", re.M)
RE_LOADED_LINE = re.compile(r"^\[b70_engine\][ \t]+Loaded\b[^\n]*$", re.M)
RE_LOADED_CTX = re.compile(r"\bctx=(\d+)\b")
RE_VRAM = re.compile(r"VRAM[ \t]*=[ \t]*([0-9.]+)[ \t]*GiB")
RE_NC_VRAM = re.compile(r"\[nemochonk\][ \t]+card[ \t]+\d+:[ \t]+([0-9.]+)[ \t]+GiB[ \t]+on[ \t]+the[ \t]+card")

RE_STEPS = re.compile(r"(?:^|[\s,\[])steps=(\d+)(?=[\s,\]]|$)")
RE_STEPS_RAW = re.compile(r"(?:^|[\s,\[])steps=")
RE_TOK_PER_STEP = re.compile(r"(?:^|[\s,\[])tok/step=([0-9]+(?:\.[0-9]+)?)(?=[\s,\]]|$)")
RE_TOK_PER_STEP_RAW = re.compile(r"(?:^|[\s,\[])tok/step=")
RE_ACCEPT = re.compile(r"(?:^|[\s,\[])accept=(\d+)/(\d+)(?=[\s,\]]|$)")
RE_ACCEPT_RAW = re.compile(r"(?:^|[\s,\[])accept=")
RE_DECODE_MTP = re.compile(r"(?:^|[\s,\[])(?:nemochonk-)?mtp=(\d+)(?=[\s,\]]|$)")
RE_DECODE_MTP_RAW = re.compile(r"(?:^|[\s,\[])(?:nemochonk-)?mtp=")

RE_PROF_TAG = re.compile(r"^\[B70_PROF:([^\]\s:]+)(?::(spans|host|gaps))?\][ \t]+(.*)$")
RE_PROF_SUMMARY = re.compile(
    r"steps=(\d+)[ \t]+tokens=(\d+)[ \t]+\(([0-9.]+)[ \t]+tok/step\)[ \t]*\|[ \t]*wall=([0-9.]+)[ \t]+ms/step"
)
RE_PROF_GAP = re.compile(
    r"^(\S+)[ \t]+->[ \t]+(\S+)[ \t]+([0-9]+(?:\.[0-9]+)?)[ \t]+ms/step[ \t]+\([ \t]*"
    r"([0-9]+(?:\.[0-9]+)?)/step,[ \t]*([0-9]+(?:\.[0-9]+)?)[ \t]+us[ \t]+avg\)[ \t]*$"
)

JOURNAL_FAULT_RE = re.compile(
    r"GPU HANG|page fault|Engine reset|xe.*fault|CAT error|Timedout|Fault response|coredump",
    re.IGNORECASE,
)

SCHEMA = "nemochonk-nc8-h2d-abba-v1"

_ACTIVE_PROCS: set[subprocess.Popen[str]] = set()
_STOP_SIGNAL = 0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_finite_pos(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and float(v) > 0.0


def sha256_tokens(tokens: list[int]) -> str:
    csv_str = ",".join(str(t) for t in tokens)
    return hashlib.sha256(("TOKENS " + csv_str).encode("utf-8")).hexdigest()


# ---- Process lifecycle (no sleep loops; blocking communicate/wait only) -----------------------------------------


def _register_proc(p: subprocess.Popen[str]) -> None:
    _ACTIVE_PROCS.add(p)


def _unregister_proc(p: subprocess.Popen[str] | None) -> None:
    if p is not None:
        _ACTIVE_PROCS.discard(p)


def terminate_leader_graceful(proc: subprocess.Popen[Any] | None, grace_s: float = 20.0) -> None:
    """Stop the engine process leader only (never killpg, never leave a server behind)."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=grace_s)
        return
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        proc.kill()
        proc.wait(timeout=10.0)
    except (OSError, subprocess.TimeoutExpired):
        pass


def cleanup_all_procs() -> None:
    for p in list(_ACTIVE_PROCS):
        terminate_leader_graceful(p, grace_s=10.0)


atexit.register(cleanup_all_procs)


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_SIGNAL
    _STOP_SIGNAL = _STOP_SIGNAL or signum
    for p in list(_ACTIVE_PROCS):
        terminate_leader_graceful(p, grace_s=10.0)


# ---- Kernel journal GPU-fault accounting --------------------------------------------------------------------------


def find_sudo_password_file() -> Path | None:
    for p in (Path("/home/steve/SUDOPASSWORD.txt"), Path("/home/steve/SUDO_PASSWORD.txt")):
        try:
            if p.is_file() and os.access(p, os.R_OK):
                return p
        except OSError:
            continue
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


def counter_delta_count(base: Counter[str] | None, cur: Counter[str] | None) -> int | None:
    if base is None or cur is None:
        return None
    return sum((cur - base).values())


def journal_fault_count(c: Counter[str] | None) -> int | None:
    return sum(c.values()) if c is not None else None


def read_mem_available_gib(meminfo_path: str = "/proc/meminfo") -> float | None:
    try:
        for ln in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemAvailable:"):
                parts = ln.split()
                return float(parts[1]) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return None
    return None


# ---- Environment and command construction ------------------------------------------------------------------------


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


def _strip_ambient_nc_env(env: dict[str, str]) -> dict[str, str]:
    stripped: dict[str, str] = {}
    for k in list(env.keys()):
        if k.startswith("B70_NEMOCHONK_") or k in (PROF_ENV, "B70_VERIFY_CHUNK"):
            stripped[k] = env.pop(k)
    return stripped


def expected_banner(arm: int, override_lever: str | None = None, regime: str = "warm_os_cache",
                    spec: int = DEFAULT_SPEC, prof_case: str | None = None) -> dict[str, Any]:
    if regime not in REGIME_PREWARM:
        raise ValueError(f"unknown regime {regime!r}")
    if type(arm) is not int or arm not in (0, 1):
        raise ValueError(f"arm must be 0 or 1, got {arm!r}")
    if type(spec) is not int or spec not in (1, 2, 3):
        raise ValueError(f"spec must be int 1..3, got {spec!r}")
    exp: dict[str, Any] = {
        "xetile16": 1, "prefetch": 1, "async_h2d": 1, "hnorm_post": 1, "q8_fast": 1, "shadow": 2,
        "mtp": spec, "gdp_fuse": 1, "hc_fuse": 1, "q8_v2": 1, "gdp_v2": 1, "hc_v2": 1, "h2d_pipelined": 1,
        "prewarm": REGIME_PREWARM[regime],
    }
    if arm == 0:
        exp["h2d_pipelined"] = 0
    if override_lever is not None:
        if arm != 1:
            raise ValueError("override_lever is an arm1 rollback lever")
        if override_lever == f"{H2D_PIPELINED_ENV}=0":
            exp["h2d_pipelined"] = 0
        elif override_lever == f"{HC_FUSE_ENV}=0":
            exp["hc_fuse"] = 0
            exp["hc_v2"] = 0    # hc_v2_active() = opt.hc_fuse && opt.hc_v2
        elif override_lever == f"{HC_V2_ENV}=0":
            exp["hc_v2"] = 0
        elif override_lever == f"{GDP_V2_ENV}=0":
            exp["gdp_v2"] = 0    # gdp_v2_active() = opt.gdp_fuse && opt.gdp_v2
        elif override_lever == f"{Q8_V2_ENV}=0":
            exp["q8_v2"] = 0
        else:
            raise ValueError(f"unsupported rollback lever {override_lever!r}")
    if prof_case is not None:
        if arm != 1 or prof_case not in PROF_CASES or override_lever is not None:
            raise ValueError(f"invalid prof_case {prof_case!r} with arm={arm} lever={override_lever!r}")
        exp["gdp_v2"] = 1 if prof_case == PROF_CASE_ON else 0
    return exp


def banner_errors(observed: Any, exp: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not isinstance(observed, dict):
        return ["banner telemetry is not a dict"]
    for k, want in exp.items():
        got = observed.get(k, None)
        if got != want or type(got) is not type(want):
            errs.append(f"banner {k}: expected {want!r} ({type(want).__name__}), got {got!r}")
    return errs


def arm_env(base_env: dict[str, str], arm: int, *, regime: str = "warm_os_cache", prof: bool = False,
            override_lever: str | None = None, prof_case: str | None = None,
            spec: int = DEFAULT_SPEC) -> tuple[dict[str, str], dict[str, str]]:
    """Build child env; returns (child_env, stripped_ambient_nc_overrides)."""
    if override_lever is not None and override_lever not in ROLLBACK_LEVERS:
        raise ValueError(f"unknown rollback lever {override_lever!r}")
    # Validate combination eagerly via expected_banner.
    expected_banner(arm, override_lever, regime, spec, prof_case)
    env = dict(base_env)
    stripped = _strip_ambient_nc_env(env)
    env[PROF_ENV] = "1" if prof else "0"
    env[PREWARM_ENV] = REGIME_PREWARM[regime]
    env[H2D_PIPELINED_ENV] = "0" if arm == 0 else "1"
    env["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{CARD}"
    if override_lever is not None:
        k, v = override_lever.split("=", 1)
        env[k] = v
    if prof_case is not None:
        env[GDP_V2_ENV] = "1" if prof_case == PROF_CASE_ON else "0"
    return env, stripped


def summarize_env(env: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in sorted(env.items()) if k == "ONEAPI_DEVICE_SELECTOR" or k.startswith("B70_")}


def build_engine_cmd(bin_path: str, *, model: str, draft: str, spec: int, ctx: int, prompt_text: str,
                     gen: int, card: int = CARD) -> list[str]:
    if type(card) is not int or card != CARD:
        raise ValueError(f"this runner pins physical card {CARD}, got {card!r}")
    if type(spec) is not int or spec not in (1, 2, 3):
        raise ValueError(f"spec must be int 1..3, got {spec!r}")
    if type(ctx) is not int or ctx < 128:
        raise ValueError(f"invalid ctx {ctx!r}")
    if type(gen) is not int or gen < 2:
        raise ValueError(f"gen must be int >= 2, got {gen!r}")
    return [
        str(bin_path),
        "--model", str(model),
        "--card", str(card),
        "--ctx", str(ctx),
        "--kv", DEFAULT_KV,
        "--mode", DEFAULT_MODE,
        "--gen", str(gen),
        "--prompt", str(prompt_text),
        "--draft", str(draft),
        "--spec", str(spec),
    ]


# ---- Strict engine output parsing --------------------------------------------------------------------------------


def _strict_single_token_int(line: str, name: str, lo: int, hi: int) -> tuple[int | None, bool]:
    rx = re.compile(r"(?:^|\s)" + re.escape(name) + r"=(0|1)(?=\s|$)") if hi == 1 and lo == 0 else None
    raw_rx = re.compile(r"(?:^|\s)" + re.escape(name) + "=")
    raws = list(raw_rx.finditer(line))
    if rx is not None:
        vals = [int(m.group(1)) for m in rx.finditer(line)]
        ok = len(raws) == 1 and len(vals) == 1
        return (vals[0] if ok else None), ok
    ms = list(re.finditer(r"(?:^|\s)" + re.escape(name) + r"=(\d+)(?=\s|$)", line))
    vals = [int(m.group(1)) for m in ms]
    ok = len(raws) == 1 and len(vals) == 1 and lo <= vals[0] <= hi
    return (vals[0] if ok else None), ok


def parse_banner(stderr: str) -> tuple[dict[str, Any], list[str]]:
    errs: list[str] = []
    banner: dict[str, Any] = {}
    card_lines = [ln for ln in stderr.splitlines() if RE_CARD_LINE.match(ln)]
    if len(card_lines) != 1:
        errs.append(f"expected exactly 1 '[nemochonk] card N:' banner line in stderr, found {len(card_lines)}")
        for name in BANNER_INT01_FIELDS + BANNER_SPECIAL_FIELDS:
            banner[name] = None
    else:
        ln = card_lines[0]
        for name in BANNER_INT01_FIELDS:
            v, ok = _strict_single_token_int(ln, name, 0, 1)
            banner[name] = v if ok else None
            if not ok:
                errs.append(f"card banner {name}= missing/malformed/duplicate on card line")
        for name, lo, hi in (("cache_slots", 1, 10_000_000), ("mtp", 1, 16), ("shadow", 0, 2)):
            v, ok = _strict_single_token_int(ln, name, lo, hi)
            banner[name] = v if ok else None
            if not ok:
                errs.append(f"card banner {name}= missing/malformed/duplicate/out-of-range on card line")

    # prewarm provenance: ONLY '[nemochonk] expert cache:' lines; strictly one such line with prewarm= and one token.
    prewarm: str | None = None
    prewarm_lines = [ln for ln in stderr.splitlines() if RE_EXPERT_CACHE_LINE.match(ln)]
    carrying = []
    for ln in prewarm_lines:
        raws = list(RE_PREWARM_RAW.finditer(ln))
        if raws:
            carrying.append((ln, raws))
    if len(carrying) != 1:
        errs.append(f"expected exactly 1 expert-cache line carrying prewarm=, found {len(carrying)}")
    else:
        ln, raws = carrying[0]
        vals = [m.group(1) for m in RE_PREWARM.finditer(ln)]
        if len(raws) != 1 or len(vals) != 1:
            errs.append("malformed or duplicate prewarm= token on expert-cache line")
        else:
            prewarm = vals[0]
    banner["prewarm"] = prewarm
    return banner, errs


def parse_decode(pre_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    errs: list[str] = []
    lines = RE_DECODE_ANY.findall(pre_text)
    if len(lines) != 1:
        errs.append(f"expected exactly 1 DECODE line in pre-TEXT stdout, found {len(lines)}")
        return None, errs
    ln = lines[0]
    ms = list(RE_DECODE.finditer(ln))
    if len(ms) != 1:
        errs.append("DECODE line does not match 'DECODE N tok in MS ms (TPS tok/s)' format")
        return None, errs
    n = int(ms[0].group(1))
    dec_ms = float(ms[0].group(2))
    tok_s = float(ms[0].group(3))

    def grab(rx: re.Pattern[str], raw_rx: re.Pattern[str], label: str) -> tuple[Any, bool]:
        r = list(raw_rx.finditer(ln))
        v = list(rx.finditer(ln))
        ok = len(r) == 1 and len(v) == 1 and len(r) == len(v)
        if not ok:
            errs.append(f"DECODE {label} missing/malformed/duplicate (raw={len(r)}, valid={len(v)})")
        return (v[0] if ok else None), ok

    steps_m, ok_s = grab(RE_STEPS, RE_STEPS_RAW, "steps=")
    tps_m, ok_t = grab(RE_TOK_PER_STEP, RE_TOK_PER_STEP_RAW, "tok/step=")
    acc_m, ok_a = grab(RE_ACCEPT, RE_ACCEPT_RAW, "accept=")
    _mtp_m, ok_m = grab(RE_DECODE_MTP, RE_DECODE_MTP_RAW, "mtp=")
    if not (ok_s and ok_t and ok_a and ok_m):
        return None, errs

    steps = int(steps_m.group(1))
    tok_per_step = float(tps_m.group(1))
    acc_a = int(acc_m.group(1))
    acc_b = int(acc_m.group(2))

    for label, val in (("ms", dec_ms), ("tok_s", tok_s), ("tok/step", tok_per_step)):
        if not is_finite_pos(val):
            errs.append(f"DECODE {label} is not finite and positive: {val!r}")
    if steps < 1:
        errs.append(f"DECODE steps must be >= 1, got {steps}")
    if n < 1:
        errs.append(f"DECODE n must be >= 1, got {n}")
    if acc_a > acc_b:
        errs.append(f"DECODE accept {acc_a} exceeds drafted {acc_b}")
    if not errs:
        expected_tps = (n - 1) / float(steps) if n >= 2 else 0.0
        if n >= 2 and abs(tok_per_step - expected_tps) > 0.011:
            errs.append(f"DECODE tok/step={tok_per_step} inconsistent with (n-1)/steps={expected_tps:.4f}")
        expected_tok_s = (n - 1) * 1000.0 / dec_ms if n >= 2 else 0.0
        if n >= 2 and abs(tok_s - expected_tok_s) > 0.05:
            errs.append(f"DECODE tok/s={tok_s} inconsistent with (n-1)*1000/ms={expected_tok_s:.4f}")

    return {
        "n": n, "ms": dec_ms, "tok_s": tok_s, "steps": steps, "tok_per_step": tok_per_step,
        "accept_a": acc_a, "accept_b": acc_b,
    }, errs


def parse_b70_prof(text: str) -> dict[str, Any]:
    """Parse [B70_PROF:<tag>] decode summary, fixed-width 24-char bucket rows, and [B70_PROF:<tag>:gaps] rows."""
    buckets_by_tag: dict[str, dict[str, dict[str, float]]] = {}
    summaries_by_tag: dict[str, dict[str, float]] = {}
    gaps_by_tag: dict[str, dict[str, float]] = {}
    gaps_header_tags: set[str] = set()
    errs: list[str] = []
    prof_line_count = 0

    for ln in text.splitlines():
        if not ln.startswith("[B70_PROF"):
            continue
        prof_line_count += 1
        m = RE_PROF_TAG.match(ln)
        if not m:
            errs.append(f"malformed B70_PROF line prefix: {ln[:120]}")
            continue
        tag, sub, rest = m.group(1), m.group(2), m.group(3)
        if sub is None:
            if rest.startswith("steps="):
                sm = RE_PROF_SUMMARY.search(rest)
                if not sm:
                    errs.append(f"malformed B70_PROF summary line for tag {tag}")
                    continue
                vals = [float(sm.group(3)), float(sm.group(4))]
                if not all(math.isfinite(v) and v > 0 for v in vals):
                    errs.append(f"non-finite/non-positive B70_PROF summary for tag {tag}")
                summaries_by_tag[tag] = {
                    "steps": float(int(sm.group(1))), "tokens": float(int(sm.group(2))),
                    "tok_per_step": vals[0], "wall_ms_per_step": vals[1],
                }
                continue
            # Fixed-width bucket table: '<bucket:24s> <ms/step> <ms/tok> <%wall> <lnch/stp> <us/lnch> <GB/s>'
            lbl = rest[:24].strip()
            cols = rest[24:].split()
            if lbl == "bucket" and len(cols) == 6:
                continue  # column header
            if len(cols) != 6:
                # Non-bucket summary tail lines (e.g. continuation headers) only allowed if known.
                errs.append(f"malformed B70_PROF bucket row for tag {tag}: {ln[:120]}")
                continue
            try:
                nums = [float(c.rstrip("%")) for c in cols]
            except ValueError:
                errs.append(f"non-numeric B70_PROF bucket columns: {ln[:120]}")
                continue
            if not all(math.isfinite(v) for v in nums):
                errs.append(f"non-finite B70_PROF bucket value: {ln[:120]}")
                continue
            tmap = buckets_by_tag.setdefault(tag, {})
            if lbl in tmap:
                errs.append(f"duplicate B70_PROF bucket label {lbl!r} in tag {tag}")
            tmap[lbl] = {
                "ms_step": nums[0], "ms_tok": nums[1], "pct_wall": nums[2],
                "lnch_stp": nums[3], "us_lnch": nums[4], "gbs": nums[5],
            }
        elif sub == "gaps":
            if rest.startswith("Top GPU idle gaps"):
                gaps_header_tags.add(tag)
                continue
            gm = RE_PROF_GAP.match(rest)
            if not gm:
                errs.append(f"malformed B70_PROF gap row: {ln[:120]}")
                continue
            pair = f"{gm.group(1)} -> {gm.group(2)}"
            ms_step = float(gm.group(3))
            per_step = float(gm.group(4))
            us_avg = float(gm.group(5))
            if not all(math.isfinite(x) and x >= 0.0 for x in (ms_step, per_step, us_avg)):
                errs.append(f"non-finite/negative B70_PROF gap value: {ln[:120]}")
                continue
            gmap = gaps_by_tag.setdefault(tag, {})
            if pair in gmap:
                errs.append(f"duplicate B70_PROF gap pair {pair!r}")
            gmap[pair] = ms_step
        else:
            # Fixed-width 24-char label + 4 numeric columns for :spans and :host tables (device.hpp).
            lbl = rest[:24].strip()
            cols = rest[24:].split()
            if lbl in ("span_bucket", "host_bucket"):
                continue
            if len(cols) != 4:
                errs.append(f"malformed B70_PROF {sub} row: {ln[:120]}")
                continue
            try:
                nums = [float(x) for x in cols]
            except ValueError:
                errs.append(f"non-numeric B70_PROF {sub} row: {ln[:120]}")
                continue
            if not all(math.isfinite(x) for x in nums):
                errs.append(f"non-finite B70_PROF {sub} value: {ln[:120]}")

    dec_tags = sorted(t for t in (set(buckets_by_tag) | set(summaries_by_tag) | set(gaps_by_tag))
                      if t.endswith("_dec") or t.endswith("_decode"))
    decode_tag = dec_tags[0] if len(dec_tags) == 1 else None
    if len(dec_tags) > 1:
        errs.append(f"multiple B70_PROF decode tags found: {dec_tags}")
    buckets = buckets_by_tag.get(decode_tag, {}) if decode_tag else {}
    summary = summaries_by_tag.get(decode_tag) if decode_tag else None
    gaps = gaps_by_tag.get(decode_tag, {}) if decode_tag else {}
    return {
        "prof_line_count": prof_line_count,
        "tags": sorted(set(buckets_by_tag) | set(summaries_by_tag) | set(gaps_by_tag)),
        "decode_tag": decode_tag,
        "summary": summary,
        "buckets": buckets,
        "gaps": gaps,
        "gaps_header": (decode_tag in gaps_header_tags) if decode_tag else False,
        "errors": errs,
    }


def parse_engine_output(stdout: str, stderr: str) -> dict[str, Any]:
    tm = RE_TEXT_START.search(stdout)
    pre_text = stdout[:tm.start()] if tm else stdout
    banner, banner_errs = parse_banner(stderr)
    decode, decode_errs = parse_decode(pre_text)

    raw_tok_lines = RE_TOKENS_RAW.findall(pre_text)
    tok_ms = RE_TOKENS.findall(pre_text)
    tokens_errs: list[str] = []
    tokens: list[int] | None = None
    if len(raw_tok_lines) != 1 or len(tok_ms) != 1 or len(raw_tok_lines) != len(tok_ms):
        tokens_errs.append(f"expected exactly 1 well-formed TOKENS line in pre-TEXT stdout, found raw={len(raw_tok_lines)} valid={len(tok_ms)}")
    else:
        tokens = [int(x) for x in tok_ms[0].split(",")]

    ctx_vals = [int(cm.group(1)) for lm in RE_LOADED_LINE.finditer(stderr) for cm in RE_LOADED_CTX.finditer(lm.group(0))]
    # Loaded line may also be echoed on stdout; scan pre_text too if none on stderr.
    if not ctx_vals:
        ctx_vals = [int(cm.group(1)) for lm in RE_LOADED_LINE.finditer(pre_text) for cm in RE_LOADED_CTX.finditer(lm.group(0))]
    if not ctx_vals:
        tokens_errs.append("no '[b70_engine] Loaded ... ctx=N' line found")
    elif any(v != ctx_vals[0] for v in ctx_vals):
        tokens_errs.append(f"conflicting Loaded ctx values: {ctx_vals}")

    prof = parse_b70_prof(stdout + "\n" + stderr)
    errors = list(banner_errs) + list(decode_errs) + tokens_errs + list(prof["errors"])
    return {
        "errors": errors,
        "banner": banner,
        "decode": decode,
        "tokens_count": len(tokens) if tokens is not None else None,
        "tokens_sha256": sha256_tokens(tokens) if tokens is not None else None,
        "loaded_ctx_values": ctx_vals,
        "loaded_ctx": ctx_vals[-1] if ctx_vals else None,
        "prof": prof,
    }


def verify_prof_pair(on_parsed: dict[str, Any], off_parsed: dict[str, Any],
                     prof_gap_max_ms: float = DEFAULT_PROF_GAP_MAX_MS) -> tuple[bool, list[str], dict[str, Any]]:
    """Confirm gdp_rec_v2 launches are captured in gdp_prep_rec and its self-to-self gap disappears."""
    errs: list[str] = []
    details: dict[str, Any] = {}
    if not (isinstance(prof_gap_max_ms, (int, float)) and not isinstance(prof_gap_max_ms, bool)
            and math.isfinite(prof_gap_max_ms) and 0.0 < prof_gap_max_ms <= PROF_GAP_ABS_MAX_MS):
        return False, [f"prof_gap_max_ms {prof_gap_max_ms!r} outside (0, {PROF_GAP_ABS_MAX_MS}]"], details

    for label, p in (("gdp_v2_on", on_parsed), ("gdp_v2_off", off_parsed)):
        pr = p.get("prof") or {}
        if pr.get("decode_tag") is None:
            errs.append(f"{label}: no decode B70_PROF tag found (prof_line_count={pr.get('prof_line_count')})")
            continue
        summary = pr.get("summary")
        if not isinstance(summary, dict) or not is_finite_pos(summary.get("wall_ms_per_step")) or summary.get("steps", 0) < 1:
            errs.append(f"{label}: invalid decode B70_PROF summary {summary!r}")
        b = (pr.get("buckets") or {}).get("gdp_prep_rec")
        if not isinstance(b, dict) or not is_finite_pos(b.get("ms_step")) or not is_finite_pos(b.get("lnch_stp")):
            errs.append(f"{label}: gdp_prep_rec bucket missing or non-positive {b!r}")
        details[f"{label}_gdp_prep_rec"] = b

    b_on = (on_parsed.get("prof") or {}).get("buckets", {}).get("gdp_prep_rec")
    b_off = (off_parsed.get("prof") or {}).get("buckets", {}).get("gdp_prep_rec")
    if isinstance(b_on, dict) and isinstance(b_off, dict) and is_finite_pos(b_on.get("lnch_stp")) and is_finite_pos(b_off.get("lnch_stp")):
        delta = float(b_on["lnch_stp"]) - float(b_off["lnch_stp"])
        details["gdp_prep_rec_lnch_stp_delta"] = delta
        # Variant 3 (gdp_v2=1) issues GdpRecV2Kernel + GdpGateNormKernel vs 1 fused kernel for gdp_v2=0. Without
        # prof_emit(rec_ev) the extra recurrence launch is invisible to ProfAccum and delta would be 0.
        if not (math.isfinite(delta) and delta > 0.5):
            errs.append(f"gdp_prep_rec lnch/stp did not gain gdp_rec_v2 launches (on-off delta={delta:.3f}; expected >0.5)")

    gaps_on = (on_parsed.get("prof") or {}).get("gaps") or {}
    gap_key = "gdp_prep_rec -> gdp_prep_rec"
    gap_ms = gaps_on.get(gap_key, 0.0)
    details["gdp_prep_rec_self_gap_ms"] = gap_ms
    details["gdp_prep_rec_self_gap_listed"] = gap_key in gaps_on
    if not isinstance(gap_ms, (int, float)) or isinstance(gap_ms, bool) or not math.isfinite(gap_ms):
        errs.append(f"non-finite {gap_key} gap {gap_ms!r}")
    elif gap_ms >= prof_gap_max_ms:
        errs.append(f"{gap_key} gap {gap_ms:.3f} ms/step did not disappear (< {prof_gap_max_ms} ms/step required; legacy ~2.675)")

    return (not errs), errs, details


# ---- Run-level and receipt-level verification ----------------------------------------------------------------------


def _flag_values(cmd: Any, flag: str) -> list[str]:
    if not isinstance(cmd, list) or not all(isinstance(x, str) for x in cmd):
        return []
    out = []
    for i, tok in enumerate(cmd[:-1]):
        if tok == flag:
            out.append(cmd[i + 1])
    return out


def ctx_agreement_errors(rec: dict[str, Any], expected_ctx: int) -> list[str]:
    errs: list[str] = []
    vals = _flag_values(rec.get("cmd"), "--ctx")
    if not vals or any(v != str(expected_ctx) for v in vals):
        errs.append(f"cmd --ctx values {vals} != expected {expected_ctx}")
    if rec.get("ctx") != expected_ctx or type(rec.get("ctx")) is not int:
        errs.append(f"rec.ctx {rec.get('ctx')!r} != expected {expected_ctx}")
    parsed_ctx = (rec.get("parsed") or {}).get("loaded_ctx_values") or []
    if not parsed_ctx or any(v != expected_ctx for v in parsed_ctx):
        errs.append(f"engine Loaded ctx values {parsed_ctx} != expected {expected_ctx}")
    return errs


def expected_env_errors(env_summary: Any, *, arm: int, override_lever: str | None, regime: str,
                        prof: bool, prof_case: str | None) -> list[str]:
    errs: list[str] = []
    if not isinstance(env_summary, dict):
        return ["env_summary missing or not a dict"]
    want: dict[str, str] = {
        PROF_ENV: "1" if prof else "0",
        PREWARM_ENV: REGIME_PREWARM[regime],
        H2D_PIPELINED_ENV: "0" if arm == 0 else "1",
        "ONEAPI_DEVICE_SELECTOR": f"level_zero:{CARD}",
    }
    if override_lever is not None:
        k, v = override_lever.split("=", 1)
        want[k] = v
    if prof_case is not None:
        want[GDP_V2_ENV] = "1" if prof_case == PROF_CASE_ON else "0"
    for k, v in want.items():
        if env_summary.get(k) != v:
            errs.append(f"env_summary {k}={env_summary.get(k)!r} != expected {v!r}")
    return errs


def cmd_errors(rec: dict[str, Any], prompt_spec: dict[str, Any], model: str, draft: str, spec_k: int) -> list[str]:
    errs: list[str] = []
    cmd = rec.get("cmd")
    if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
        return ["cmd is not a non-empty string list"]
    checks = {
        "--model": model,
        "--draft": draft,
        "--mode": DEFAULT_MODE,
        "--kv": DEFAULT_KV,
        "--card": str(CARD),
        "--spec": str(spec_k),
        "--prompt": prompt_spec["prompt"],
        "--gen": str(prompt_spec["gen"]),
    }
    for flag, want in checks.items():
        vals = _flag_values(cmd, flag)
        if not vals or any(v != want for v in vals):
            errs.append(f"cmd {flag} values {vals} != expected {want!r}")
    return errs


def verify_record_from_raw(rec: dict[str, Any], receipt: dict[str, Any], prompt_spec: dict[str, Any],
                           expected_banner_dict: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    errs: list[str] = []
    section = rec.get("section")
    regime = rec.get("regime")
    arm = rec.get("arm")
    lever = rec.get("override_lever")
    prof_case = rec.get("prof_case")
    prof_flag = rec.get("prof")

    if rec.get("returncode") != 0 or type(rec.get("returncode")) is not int:
        errs.append(f"returncode={rec.get('returncode')!r} != 0")
    if rec.get("timed_out") is not False:
        errs.append(f"timed_out={rec.get('timed_out')!r} (must be False)")
    if regime not in REGIME_PREWARM:
        errs.append(f"unknown regime {regime!r}")

    # Env & prof consistency.
    if section == "prof" and prof_flag is not True:
        errs.append("prof section record must have prof=True")
    if section in ("abba", "rollback", "warmup") and prof_flag is not False:
        errs.append(f"{section} record must run with prof=False (B70_PROF=0 timing)")
    if isinstance(regime, str) and regime in REGIME_PREWARM:
        errs.extend(expected_env_errors(
            rec.get("env_summary"), arm=arm if type(arm) is int else -1, override_lever=lever,
            regime=regime, prof=bool(prof_flag), prof_case=prof_case,
        ))
        if section in ("abba", "rollback") and lever is not None and arm != 1:
            errs.append("rollback override_lever on non-arm1 run")

    model = receipt.get("model", DEFAULT_MODEL)
    draft = receipt.get("draft", DEFAULT_DRAFT)
    spec_k = receipt.get("spec", DEFAULT_SPEC)
    errs.extend(cmd_errors(rec, prompt_spec, model, draft, spec_k))
    ctx = receipt.get("ctx", DEFAULT_CTX)

    parsed: dict[str, Any] | None = None
    if isinstance(rec.get("stdout"), str) and isinstance(rec.get("stderr"), str):
        parsed = parse_engine_output(rec["stdout"], rec["stderr"])
        if parsed["errors"]:
            errs.extend(f"parse: {e}" for e in parsed["errors"])
        if banner_errors(parsed["banner"], expected_banner_dict):
            errs.extend(banner_errors(parsed["banner"], expected_banner_dict))
        if parsed["loaded_ctx_values"] is None or not parsed["loaded_ctx_values"] or any(
            v != ctx for v in parsed["loaded_ctx_values"]
        ):
            errs.append(f"loaded_ctx_values {parsed['loaded_ctx_values']} != [{ctx}]")
        dec = parsed.get("decode")
        if not isinstance(dec, dict):
            errs.append("missing parsed DECODE telemetry")
        else:
            stored_dec = rec.get("decode")
            if not isinstance(stored_dec, dict):
                errs.append("stored decode summary missing or not a dict")
            else:
                for k in ("n", "ms", "tok_s", "steps", "tok_per_step"):
                    if stored_dec.get(k) != dec.get(k):
                        errs.append(
                            f"stored decode.{k} disagrees with raw re-parse "
                            f"({stored_dec.get(k)!r} vs {dec.get(k)!r})"
                        )
        if parsed.get("tokens_sha256") != rec.get("tokens_sha256"):
            errs.append("stored tokens_sha256 disagrees with raw TOKENS re-parse")
        if parsed.get("tokens_count") != rec.get("tokens_count"):
            errs.append("stored tokens_count disagrees with raw TOKENS re-parse")
        if dec and parsed.get("tokens_count") is not None and dec["n"] != parsed["tokens_count"]:
            errs.append(f"DECODE n={dec['n']} != TOKENS count={parsed['tokens_count']}")
        prof_present = parsed["prof"]["prof_line_count"] > 0
        if bool(prof_flag) != prof_present:
            errs.append(f"prof flag {prof_flag} does not match presence of [B70_PROF] lines ({prof_present})")
    else:
        errs.append("record missing raw stdout/stderr strings")

    if rec.get("prof") and parsed is not None and parsed["prof"]["prof_line_count"] == 0:
        errs.append("B70_PROF=1 run produced no [B70_PROF] lines")

    # Journal per-run delta (None means journal unavailable -> fail closed at receipt level too).
    jn = rec.get("journal_new_faults")
    if type(jn) is not int or jn < 0:
        errs.append(f"invalid per-run journal_new_faults {jn!r}")

    # Populate rec["ctx"] check for ctx_agreement_errors via lightweight dict without mutating raw contract.
    ctx_probe = {"cmd": rec.get("cmd"), "ctx": rec.get("ctx"), "parsed": parsed or {}}
    errs.extend(ctx_agreement_errors(ctx_probe, ctx))

    return parsed, errs


def expected_record_banner(rec: dict[str, Any], spec_k: int) -> dict[str, Any]:
    return expected_banner(
        rec.get("arm"), rec.get("override_lever"), rec.get("regime", "warm_os_cache"),
        spec_k, rec.get("prof_case"),
    )


def expected_pinned_flag(ctx: int, spec_k: int, prompts_meta: list[dict[str, Any]]) -> bool:
    if ctx != DEFAULT_CTX or spec_k != DEFAULT_SPEC:
        return False
    canon_gen = {p["prompt_id"]: p["gen"] for p in PROMPTS}
    for p in prompts_meta:
        if canon_gen.get(p.get("prompt_id")) != p.get("gen"):
            return False
    return True


def evaluate_receipt(receipt: dict[str, Any]) -> tuple[bool, list[str]]:
    """Independent fail-closed verdict. Never trusts stored ratios, banner_ok flags or summary booleans alone."""
    errs: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["receipt is not a dict"]
    if receipt.get("schema") != SCHEMA:
        errs.append(f"schema {receipt.get('schema')!r} != {SCHEMA!r}")

    ctx = receipt.get("ctx")
    spec_k = receipt.get("spec")
    if type(ctx) is not int or ctx < 128:
        errs.append(f"invalid receipt ctx {ctx!r}")
        ctx = DEFAULT_CTX
    if type(spec_k) is not int or spec_k not in (1, 2, 3):
        errs.append(f"invalid receipt spec {spec_k!r}")
        spec_k = DEFAULT_SPEC
    quick = receipt.get("quick")
    if type(quick) is not bool:
        errs.append(f"quick must be bool, got {quick!r}")
        quick = False
    want_order = [0, 1] if quick else [0, 1, 1, 0]
    if receipt.get("abba_order") != want_order:
        errs.append(f"abba_order {receipt.get('abba_order')} != expected {want_order}")
        want_order = [0, 1] if quick else [0, 1, 1, 0]

    ratio_floor = receipt.get("ratio_floor", DEFAULT_RATIO_FLOOR)
    if not (isinstance(ratio_floor, (int, float)) and not isinstance(ratio_floor, bool)
            and math.isfinite(ratio_floor) and 0.5 <= ratio_floor <= 1.0):
        errs.append(f"ratio_floor {ratio_floor!r} invalid (must be finite in [0.5, 1.0])")
        ratio_floor = DEFAULT_RATIO_FLOOR

    gap_max = receipt.get("prof_gap_max_ms", DEFAULT_PROF_GAP_MAX_MS)
    if not (isinstance(gap_max, (int, float)) and not isinstance(gap_max, bool)
            and math.isfinite(gap_max) and 0.0 < gap_max <= PROF_GAP_ABS_MAX_MS):
        errs.append(f"prof_gap_max_ms {gap_max!r} invalid (must be in (0, {PROF_GAP_ABS_MAX_MS}])")
        gap_max = DEFAULT_PROF_GAP_MAX_MS

    # Regimes strictly separated.
    want_regimes = ["warm_os_cache"] + (["prewarm_ram"] if receipt.get("include_prewarm_ram") else [])
    if receipt.get("regimes") != want_regimes or receipt.get("include_prewarm_ram") is not True and "prewarm_ram" in (receipt.get("regimes") or []):
        errs.append(f"regimes {receipt.get('regimes')} inconsistent with include_prewarm_ram (want {want_regimes})")

    # Prompts table & golden SHAs.
    raw_prompts = receipt.get("prompts")
    prompts_meta: list[dict[str, Any]] = []
    prompt_map: dict[str, dict[str, Any]] = {}
    if not isinstance(raw_prompts, list) or len(raw_prompts) != len(PROMPTS):
        errs.append(f"prompts table size {len(raw_prompts) if isinstance(raw_prompts, list) else None} != {len(PROMPTS)}")
    else:
        canon = {p["prompt_id"]: p for p in PROMPTS}
        for p in raw_prompts:
            if not isinstance(p, dict) or p.get("prompt_id") not in canon:
                errs.append(f"unexpected prompt entry {p!r}")
                continue
            pid = p["prompt_id"]
            if pid in prompt_map:
                errs.append(f"duplicate prompt_id {pid} in prompts table")
            prompt_map[pid] = p
            prompts_meta.append(p)
            c = canon[pid]
            if p.get("prompt") != c["prompt"] or p.get("gen") != c["gen"]:
                errs.append(f"prompt {pid} text/gen differs from canonical prompt spec")
            gs = p.get("golden_sha")
            if gs is not None and (not isinstance(gs, str) or re.fullmatch(r"[0-9a-f]{64}", gs) is None):
                errs.append(f"prompt {pid} golden_sha is not a lowercase hex sha256: {gs!r}")
        if set(prompt_map) != set(canon):
            errs.append("prompts table missing one or more canonical prompts")

    pinned_expected = expected_pinned_flag(ctx, spec_k, prompts_meta) if prompts_meta else False
    if receipt.get("pinned_sha") != pinned_expected or type(receipt.get("pinned_sha")) is not bool:
        errs.append(f"receipt pinned_sha {receipt.get('pinned_sha')!r} != expected {pinned_expected}")
    if pinned_expected:
        for pid, want_sha in KNOWN_GOLDEN_SHAS.items():
            got = prompt_map.get(pid, {}).get("golden_sha")
            if got != want_sha:
                errs.append(f"prompt {pid} golden_sha {got!r} != known golden SHA {want_sha}")

    # Model / draft provenance paths.
    if receipt.get("model") != DEFAULT_MODEL or receipt.get("draft") != DEFAULT_DRAFT:
        errs.append(f"model/draft paths {receipt.get('model')!r} / {receipt.get('draft')!r} != required paths")
    if receipt.get("card") != CARD or type(receipt.get("card")) is not int:
        errs.append(f"receipt card must be int {CARD}")

    records = receipt.get("records")
    warmups = receipt.get("warmups")
    if not isinstance(records, list) or not isinstance(warmups, list):
        errs.append("records/warmups missing or not lists")
        return False, errs

    all_runs = list(warmups) + list(records)
    total_faults = 0
    faults_all_known = True
    for idx, r in enumerate(all_runs):
        if not isinstance(r, dict):
            errs.append(f"run[{idx}] is not a dict")
            faults_all_known = False
            continue
        jn = r.get("journal_new_faults")
        if type(jn) is int and jn >= 0:
            total_faults += jn
        else:
            faults_all_known = False
    if not faults_all_known:
        errs.append("one or more runs lack integer journal_new_faults (journal unavailable fails closed)")
    if type(receipt.get("TOTAL_NEW_GPU_FAULTS")) is not int or receipt.get("TOTAL_NEW_GPU_FAULTS") != total_faults:
        errs.append(f"receipt TOTAL_NEW_GPU_FAULTS {receipt.get('TOTAL_NEW_GPU_FAULTS')!r} != recomputed sum {total_faults}")
    if total_faults != 0:
        errs.append(f"per-run journal_new_faults sum={total_faults} != 0")
    if type(receipt.get("per_run_new_faults_sum")) is int and receipt.get("per_run_new_faults_sum") != total_faults:
        errs.append(f"receipt per_run_new_faults_sum {receipt.get('per_run_new_faults_sum')!r} != recomputed {total_faults}")
    if receipt.get("journal_qualification_ok") is not True:
        errs.append("journal_qualification_ok is not True")

    for r in warmups:
        if not isinstance(r, dict):
            continue
        if r.get("section") != "warmup":
            errs.append("warmups entry with section != 'warmup'")
        if r.get("returncode") != 0 or r.get("timed_out") is not False:
            errs.append(f"warmup {r.get('tag')} failed (rc={r.get('returncode')}, timed_out={r.get('timed_out')})")
        ps = prompt_map.get(r.get("prompt_id"), {"prompt": "", "gen": 0})
        lev = r.get("override_lever")
        try:
            eb = expected_banner(r.get("arm"), lev, r.get("regime", "warm_os_cache"), spec_k, r.get("prof_case"))
            _, uerrs = verify_record_from_raw(r, receipt, ps, eb)
            # Warmups intentionally exclude prewarm banner mismatches only when regime valid; all other strictness applies.
            errs.extend(f"warmup[{r.get('tag')}]: {e}" for e in uerrs)
        except Exception as exc:  # fail closed on malformed warmup structure
            errs.append(f"warmup verification exception: {exc}")

    # Index timed/diagnostic records and enforce exact uniqueness of placement keys.
    seen_keys: set[tuple[Any, ...]] = set()
    abba_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    rollback_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    prof_cases: dict[str, list[dict[str, Any]]] = {}
    abba_regimes_seen: set[str] = set()

    for i, r in enumerate(records):
        if not isinstance(r, dict):
            errs.append(f"records[{i}] is not a dict")
            continue
        sec = r.get("section")
        regime = r.get("regime")
        pid = r.get("prompt_id")
        arm = r.get("arm")
        lever = r.get("override_lever")
        pcase = r.get("prof_case")
        key = (sec, regime, pid, arm, lever, pcase, r.get("abba_idx") if sec == "abba" else 0)
        if sec == "abba":
            if key in seen_keys:
                errs.append(f"duplicate ABBA record placement {key}")
            seen_keys.add(key)
        else:
            key2 = (sec, regime, pid, lever, pcase)
            if key2 in seen_keys:
                errs.append(f"duplicate non-ABBA record placement {key2}")
            seen_keys.add(key2)

        ps = prompt_map.get(pid)
        if ps is None:
            errs.append(f"record {r.get('tag')} has unknown prompt_id {pid!r}")
            continue
        if regime not in want_regimes:
            errs.append(f"record {r.get('tag')} in unexpected regime {regime!r}")

        if sec == "abba":
            if lever is not None or pcase is not None:
                errs.append(f"ABBA record {r.get('tag')} carries rollback/prof override")
            abba_idx = r.get("abba_idx")
            if type(abba_idx) is not int or abba_idx < 0 or abba_idx >= len(want_order) or want_order[abba_idx] != arm:
                errs.append(f"ABBA record {r.get('tag')} abba_idx={abba_idx} inconsistent with arm={arm} order={want_order}")
            abba_groups.setdefault((str(regime), str(pid)), []).append(r)
            abba_regimes_seen.add(str(regime))
        elif sec == "rollback":
            if lever not in ROLLBACK_LEVERS or arm != 1 or pcase is not None or regime != "warm_os_cache":
                errs.append(f"invalid rollback record {r.get('tag')} (lever={lever!r} arm={arm!r} regime={regime!r})")
            if pid != GOLDEN_PROMPT_ID:
                errs.append(f"rollback record {r.get('tag')} not on golden prompt")
            rollback_groups.setdefault((str(regime), str(lever)), []).append(r)
        elif sec == "prof":
            if pcase not in PROF_CASES or arm != 1 or lever is not None or pid != GOLDEN_PROMPT_ID:
                errs.append(f"invalid prof record {r.get('tag')} (pcase={pcase!r} arm={arm!r} lever={lever!r})")
            prof_cases.setdefault(str(pcase), []).append(r)
        else:
            errs.append(f"record {r.get('tag')} has unknown section {sec!r}")
            continue

        try:
            eb = expected_record_banner(r, spec_k)
            _, rerrs = verify_record_from_raw(r, receipt, ps, eb)
            errs.extend(f"record[{r.get('tag')}]: {e}" for e in rerrs)
        except Exception as exc:
            errs.append(f"record[{r.get('tag')}] verification raised {type(exc).__name__}: {exc}")

    if abba_regimes_seen != set(want_regimes):
        errs.append(f"ABBA regimes seen {sorted(abba_regimes_seen)} != requested {want_regimes}")

    # ABBA per (regime, prompt): full ABBA count balance, arm0==arm1 SHA parity, golden SHA, finite tok/step, ratio floor.
    abba_summary: dict[str, Any] = {}
    golden_regime_shas: dict[str, set[str]] = {}
    for regime in want_regimes:
        for ps in prompts_meta:
            pid = ps["prompt_id"]
            grp = abba_groups.get((regime, pid), [])
            n_want = len(want_order)
            if len(grp) != n_want:
                errs.append(f"ABBA group ({regime}, {pid}) has {len(grp)} runs, expected {n_want}")
            by_arm: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
            for r in grp:
                if r.get("arm") in (0, 1):
                    by_arm[int(r["arm"])].append(r)
            tps0 = [r.get("decode", {}).get("tok_s") for r in by_arm[0] if isinstance(r.get("decode"), dict)]
            tps1 = [r.get("decode", {}).get("tok_s") for r in by_arm[1] if isinstance(r.get("decode"), dict)]
            s0 = {r.get("tokens_sha256") for r in by_arm[0]}
            s1 = {r.get("tokens_sha256") for r in by_arm[1]}
            parity_ok = (
                len(by_arm[0]) == n_want // 2 and len(by_arm[1]) == n_want - n_want // 2
                and len(s0) == 1 and len(s1) == 1 and None not in s0 and None not in s1 and s0 == s1
            )
            gs = ps.get("golden_sha")
            golden_ok = True
            if gs is not None:
                golden_ok = s0 == {gs} and s1 == {gs}
                if not golden_ok:
                    errs.append(f"golden SHA mismatch for ({regime}, {pid}): arm0={sorted(x for x in s0 if x)} arm1={sorted(x for x in s1 if x)} want {gs}")
            if not parity_ok:
                errs.append(f"arm0/arm1 token SHA parity failed for ({regime}, {pid}): arm0={s0} arm1={s1}")
            if pid == GOLDEN_PROMPT_ID and len(s0) == 1 and None not in s0:
                golden_regime_shas[regime] = set(s0)

            ratio = None
            if len(tps0) == n_want // 2 and len(tps1) == n_want - n_want // 2 and tps0 and tps1:
                if all(is_finite_pos(v) for v in tps0 + tps1):
                    m0 = sum(tps0) / len(tps0)
                    m1 = sum(tps1) / len(tps1)
                    ratio = m1 / m0
                    if not math.isfinite(ratio) or ratio < ratio_floor:
                        errs.append(f"speed ratio arm1/arm0 {ratio:.4f} below floor {ratio_floor} for ({regime}, {pid})")
                else:
                    errs.append(f"non-finite tok_s in ({regime}, {pid})")
            abba_summary[f"{regime}:{pid}"] = {
                "arm0_mean_tok_s": (sum(tps0) / len(tps0)) if tps0 else None,
                "arm1_mean_tok_s": (sum(tps1) / len(tps1)) if tps1 else None,
                "ratio_arm1_over_arm0": ratio,
                "sha_parity_ok": parity_ok and golden_ok,
                "tokens_sha256": next(iter(s0)) if len(s0) == 1 else None,
            }

    # Rollback checks: each of 5 levers exactly once in warm_os_cache on golden, banner toggles, 0-ULP SHA parity.
    for lever in ROLLBACK_LEVERS:
        rgrp = rollback_groups.get(("warm_os_cache", lever), [])
        if len(rgrp) != 1:
            errs.append(f"rollback lever {lever} has {len(rgrp)} runs, expected exactly 1")
            continue
        r = rgrp[0]
        rsha = r.get("tokens_sha256")
        if rsha is None or (golden_regime_shas.get("warm_os_cache") and golden_regime_shas["warm_os_cache"] != {rsha}):
            errs.append(f"rollback {lever} token SHA {rsha} does not match golden ABBA parity SHA")
    extra_rb = [k for k in rollback_groups if k[1] not in ROLLBACK_LEVERS]
    if extra_rb:
        errs.append(f"unexpected rollback groups {extra_rb}")

    # Prof diagnostic pair: exactly one gdp_v2_on and one gdp_v2_off B70_PROF=1 run; capture + gap checks from raw logs.
    prof_details: dict[str, Any] = {}
    on_list = prof_cases.get(PROF_CASE_ON, [])
    off_list = prof_cases.get(PROF_CASE_OFF, [])
    if len(on_list) != 1 or len(off_list) != 1:
        errs.append(f"prof cases counts on={len(on_list)} off={len(off_list)}, expected 1 each")
    elif isinstance(on_list[0], dict) and isinstance(off_list[0], dict):
        on_p = parse_engine_output(str(on_list[0].get("stdout", "")), str(on_list[0].get("stderr", "")))
        off_p = parse_engine_output(str(off_list[0].get("stdout", "")), str(off_list[0].get("stderr", "")))
        pok, perrs, pdetails = verify_prof_pair(on_p, off_p, gap_max)
        errs.extend(f"prof: {e}" for e in perrs)
        prof_details = pdetails
        gshas = golden_regime_shas.get("warm_os_cache")
        for label, r in (("on", on_list[0]), ("off", off_list[0])):
            if gshas and r.get("tokens_sha256") not in gshas:
                errs.append(f"prof {label} run tokens_sha256 != golden ABBA parity SHA (0-ULP parity violated under B70_PROF=1)")

    return (not errs), errs


# ---- Live campaign runner ------------------------------------------------------------------------------------------


class Campaign:
    def __init__(self, args: argparse.Namespace, base_env: dict[str, str], oneapi_note: str,
                 model: str, draft: str) -> None:
        self.args = args
        self.base_env = base_env
        self.oneapi_note = oneapi_note
        self.model = model
        self.draft = draft
        self.regimes = ["warm_os_cache"] + (["prewarm_ram"] if args.include_prewarm_ram else [])
        self.ctx = int(args.ctx)
        self.spec = int(args.spec)
        self.quick = bool(args.quick)
        self.abba_order = [0, 1] if self.quick else [0, 1, 1, 0]
        self.pinned_sha = expected_pinned_flag(self.ctx, self.spec, [dict(p) for p in PROMPTS])
        self.prompts_meta = []
        for p in PROMPTS:
            d = dict(p)
            d["golden_sha"] = KNOWN_GOLDEN_SHAS.get(p["prompt_id"]) if self.pinned_sha else None
            self.prompts_meta.append(d)
        self.receipt: dict[str, Any] = {
            "schema": SCHEMA,
            "generated_utc_start": utc_now(),
            "quick": self.quick,
            "abba_order": self.abba_order,
            "ctx": self.ctx,
            "spec": self.spec,
            "mode": DEFAULT_MODE,
            "kv": DEFAULT_KV,
            "card": CARD,
            "model": self.model,
            "draft": self.draft,
            "include_prewarm_ram": bool(args.include_prewarm_ram),
            "regimes": self.regimes,
            "pinned_sha": self.pinned_sha,
            "prompts": self.prompts_meta,
            "ratio_floor": float(args.ratio_floor),
            "prof_gap_max_ms": float(args.prof_gap_max_ms),
            "oneapi_env_note": oneapi_note,
            "warmups": [],
            "records": [],
            "journal_available": None,
            "journal_note": None,
            "journal_qualification_ok": False,
            "TOTAL_NEW_GPU_FAULTS": None,
            "fail_closed_errors": [],
        }
        self.aborted_reason: str | None = None

    def write_receipt(self, final_pass: bool | None = None) -> None:
        out = Path(self.args.out)
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(out.suffix + ".tmp")
            tmp.write_text(json.dumps(self.receipt, indent=2, allow_nan=False), encoding="utf-8")
            tmp.replace(out)
        except OSError as exc:
            print(f"WARNING: could not write receipt {out}: {exc}", file=sys.stderr)

    def run_once(self, *, section: str, regime: str, prompt_spec: dict[str, Any], arm: int,
                 prof: bool = False, override_lever: str | None = None, prof_case: str | None = None,
                 abba_idx: int | None = None, tag: str) -> dict[str, Any]:
        if _STOP_SIGNAL:
            self.aborted_reason = f"received signal {_STOP_SIGNAL}"
        env, stripped = arm_env(
            self.base_env, arm, regime=regime, prof=prof,
            override_lever=override_lever, prof_case=prof_case, spec=self.spec,
        )
        # expected_banner with the run's spec to validate lever combinations (spec independent of toggles).
        expected_banner(arm, override_lever, regime, self.spec, prof_case)
        cmd = build_engine_cmd(
            self.args.bin, model=self.model, draft=self.draft, spec=self.spec, ctx=self.ctx,
            prompt_text=prompt_spec["prompt"], gen=int(prompt_spec["gen"]), card=CARD,
        )
        j_before_lines, j_before_err = read_kernel_journal()
        j_before = fault_counter(j_before_lines)

        rec: dict[str, Any] = {
            "tag": tag, "section": section, "regime": regime, "prompt_id": prompt_spec["prompt_id"],
            "arm": arm, "override_lever": override_lever, "prof_case": prof_case, "prof": bool(prof),
            "abba_idx": abba_idx, "ctx": self.ctx, "gen": int(prompt_spec["gen"]), "spec": self.spec,
            "cmd": cmd, "env_summary": summarize_env(env), "env_overrides_stripped": stripped,
            "returncode": None, "timed_out": False, "stdout": "", "stderr": "",
        }
        timeout_s = float(self.args.prewarm_timeout_s if REGIME_PREWARM[regime] == "ram" else self.args.timeout_s)
        print(f"[{utc_now()}] RUN {tag} ({regime}, arm={arm}, lever={override_lever}, prof={prof})", flush=True)
        p: subprocess.Popen[str] | None = None
        try:
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            _register_proc(p)
            try:
                out, err = p.communicate(timeout=timeout_s)
                rec["returncode"] = p.returncode
            except subprocess.TimeoutExpired:
                rec["timed_out"] = True
                terminate_leader_graceful(p, grace_s=15.0)
                try:
                    out, err = p.communicate(timeout=10)
                except (subprocess.TimeoutExpired, OSError):
                    out, err = "", ""
                if rec["returncode"] is None:
                    rec["returncode"] = p.returncode if p.returncode is not None else -9
                rec["stderr_timeout_note"] = f"timeout after {timeout_s}s"
            rec["stdout"] = out or ""
            rec["stderr"] = err or ""
        except OSError as exc:
            rec["stderr"] = f"OSError launching engine: {exc}"
            rec["returncode"] = -1
        finally:
            _unregister_proc(p)

        j_after_lines, j_after_err = read_kernel_journal()
        j_after = fault_counter(j_after_lines)
        new_faults = counter_delta_count(j_before, j_after)
        rec["journal_new_faults"] = new_faults
        rec["journal_before_count"] = journal_fault_count(j_before)
        rec["journal_after_count"] = journal_fault_count(j_after)
        if j_before_err or j_after_err:
            rec["journal_error"] = "; ".join(x for x in (j_before_err, j_after_err) if x)

        parsed = parse_engine_output(rec["stdout"], rec["stderr"])
        rec["decode"] = parsed["decode"]
        rec["tokens_count"] = parsed["tokens_count"]
        rec["tokens_sha256"] = parsed["tokens_sha256"]
        rec["vram_gib"] = self._extract_vram(rec["stderr"])
        if rec["vram_gib"] is not None and rec["vram_gib"] > float(self.args.max_vram_gib):
            rec["vram_cap_error"] = f"vram {rec['vram_gib']} GiB > max {self.args.max_vram_gib} GiB"
        rec["journal_run_ok"] = (type(new_faults) is int and new_faults == 0 and not rec.get("vram_cap_error"))

        target_list = self.receipt["warmups"] if section == "warmup" else self.receipt["records"]
        target_list.append(rec)
        self.write_receipt(None)
        return rec

    @staticmethod
    def _extract_vram(stderr: str) -> float | None:
        vals = [float(m.group(1)) for m in RE_VRAM.finditer(stderr)]
        vals.extend(float(m.group(1)) for m in RE_NC_VRAM.finditer(stderr))
        return max(vals) if vals else None


def run_campaign(args: argparse.Namespace) -> int:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    bin_path = args.bin
    if bin_path == DEFAULT_BIN and not Path(bin_path).is_file() and Path(FALLBACK_BIN).is_file():
        bin_path = FALLBACK_BIN
        args.bin = bin_path
    model = DEFAULT_MODEL
    draft = DEFAULT_DRAFT

    base_env, oneapi_note = source_oneapi_env(args.oneapi_setvars, args.no_source_oneapi)
    camp = Campaign(args, base_env, oneapi_note, model, draft)

    base_journal_lines, j_err = read_kernel_journal()
    base_j = fault_counter(base_journal_lines)
    camp.receipt["journal_baseline_fault_count"] = journal_fault_count(base_j)
    camp.receipt["journal_available"] = base_journal_lines is not None
    camp.receipt["journal_note"] = j_err

    if not Path(bin_path).is_file():
        camp.aborted_reason = f"b70_engine binary not found: {bin_path}"
    elif not Path(model).is_file() or not Path(draft).is_file():
        camp.aborted_reason = "model or draft GGUF file not found on disk"
    elif base_journal_lines is None:
        camp.aborted_reason = f"kernel journal unavailable at baseline (fails closed): {j_err}"
    elif "prewarm_ram" in camp.regimes:
        mem_gib = read_mem_available_gib()
        camp.receipt["mem_available_gib_start"] = mem_gib
        if mem_gib is None or mem_gib < float(args.min_prewarm_mem_gib):
            camp.aborted_reason = f"MemAvailable {mem_gib} GiB below prewarm_ram minimum {args.min_prewarm_mem_gib} GiB"

    if not camp.aborted_reason:
        # Baseline warmups (golden once per regime; OOD warm OS cache pages per prompt in warm_os_cache).
        for regime in camp.regimes:
            for ps in camp.prompts_meta:
                do_warm = bool(ps["is_golden"]) or regime == "warm_os_cache"
                if do_warm and not args.no_ood_warmup:
                    w = camp.run_once(
                        section="warmup", regime=regime, prompt_spec=ps, arm=1, prof=False, tag=f"warmup_{regime}_{ps['prompt_id']}"
                    )
                    if w["returncode"] != 0 or w.get("journal_new_faults") != 0:
                        camp.aborted_reason = f"warmup {w['tag']} failed (rc={w['returncode']}, new_faults={w.get('journal_new_faults')})"
                        break
            if camp.aborted_reason:
                break

    if not camp.aborted_reason:
        for regime in camp.regimes:
            for ps in camp.prompts_meta:
                for idx, arm in enumerate(camp.abba_order):
                    r = camp.run_once(
                        section="abba", regime=regime, prompt_spec=ps, arm=arm, prof=False, abba_idx=idx,
                        tag=f"abba_{regime}_{ps['prompt_id']}_{idx}_arm{arm}",
                    )
                    if r["returncode"] != 0 or r["timed_out"] or r.get("journal_new_faults") != 0:
                        camp.aborted_reason = f"ABBA run {r['tag']} failed (rc={r['returncode']}, timed_out={r['timed_out']}, faults={r.get('journal_new_faults')})"
                        break
                if camp.aborted_reason or _STOP_SIGNAL:
                    break
            if camp.aborted_reason or _STOP_SIGNAL:
                break

    if not camp.aborted_reason and not _STOP_SIGNAL:
        golden_ps = camp.prompts_meta[0]
        for lever in ROLLBACK_LEVERS:
            r = camp.run_once(
                section="rollback", regime="warm_os_cache", prompt_spec=golden_ps, arm=1, prof=False,
                override_lever=lever, tag=f"rollback_{lever.replace('=', '_')}",
            )
            if r["returncode"] != 0 or r["timed_out"] or r.get("journal_new_faults") != 0:
                camp.aborted_reason = f"rollback run {r['tag']} failed"
                break

    if not camp.aborted_reason and not _STOP_SIGNAL:
        golden_ps = camp.prompts_meta[0]
        for pcase in PROF_CASES:
            r = camp.run_once(
                section="prof", regime="warm_os_cache", prompt_spec=golden_ps, arm=1, prof=True, prof_case=pcase,
                tag=f"prof_{pcase}",
            )
            if r["returncode"] != 0 or r["timed_out"] or r.get("journal_new_faults") != 0:
                camp.aborted_reason = f"prof run {r['tag']} failed"
                break

    # Final cumulative journal delta check (belt and braces on top of per-run deltas).
    end_lines, end_err = read_kernel_journal()
    end_j = fault_counter(end_lines)
    camp.receipt["journal_final_fault_count"] = journal_fault_count(end_j)
    total_delta = counter_delta_count(base_j, end_j)
    run_fault_sum = sum(
        r["journal_new_faults"] for r in (camp.receipt["warmups"] + camp.receipt["records"])
        if type(r.get("journal_new_faults")) is int
    )
    run_fault_count = sum(
        1 for r in (camp.receipt["warmups"] + camp.receipt["records"])
        if type(r.get("journal_new_faults")) is int
    )
    expected_runs = len(camp.receipt["warmups"]) + len(camp.receipt["records"])
    camp.receipt["journal_end_error"] = end_err
    # TOTAL_NEW_GPU_FAULTS from full baseline->final Counter delta when both snapshots available; must be 0.
    camp.receipt["TOTAL_NEW_GPU_FAULTS"] = total_delta if total_delta is not None else run_fault_sum
    camp.receipt["journal_qualification_ok"] = (
        total_delta == 0 and run_fault_sum == 0 and run_fault_count == expected_runs and base_j is not None and end_j is not None
    )
    # Per-record journal_new_faults must also be 0 for TOTAL_NEW_GPU_FAULTS==0 to qualify.
    camp.receipt["per_run_new_faults_sum"] = run_fault_sum

    ok, ferrs = evaluate_receipt(camp.receipt)
    # evaluate_receipt sums per-run journal_new_faults and compares to receipt TOTAL_NEW_GPU_FAULTS; require both agree and 0.
    extra_errs: list[str] = []
    if total_delta != run_fault_sum:
        extra_errs.append(f"baseline->final journal delta {total_delta} != sum of per-run deltas {run_fault_sum}")
    if camp.aborted_reason:
        extra_errs.append(f"campaign aborted early: {camp.aborted_reason}")
    if _STOP_SIGNAL:
        extra_errs.append(f"stopped by signal {_STOP_SIGNAL}")
    ferrs.extend(extra_errs)
    camp.receipt["fail_closed_errors"] = ferrs
    camp.receipt["final_pass"] = bool(ok and not extra_errs and not camp.aborted_reason and not _STOP_SIGNAL)
    camp.receipt["generated_utc_end"] = utc_now()
    camp.write_receipt(camp.receipt["final_pass"])
    print(f"NC8 ABBA {'PASS' if camp.receipt['final_pass'] else 'FAIL'} receipt={args.out} errors={len(ferrs)} TOTAL_NEW_GPU_FAULTS={camp.receipt['TOTAL_NEW_GPU_FAULTS']}")
    for e in ferrs[:25]:
        print("  ERR:", e)
    return 0 if camp.receipt["final_pass"] else 1


# ---- CLI entry point ------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true", help="Run offline parser/verifier self-tests only (never touch GPU/journal).")
    p.add_argument("--bin", default=DEFAULT_BIN, help=f"b70_engine binary (default {DEFAULT_BIN}).")
    p.add_argument("--out", default=DEFAULT_OUT, help=f"Receipt JSON output path (default {DEFAULT_OUT}).")
    p.add_argument("--ctx", type=int, default=DEFAULT_CTX, help=f"Context length (default {DEFAULT_CTX}).")
    p.add_argument("--spec", type=int, default=DEFAULT_SPEC, choices=(1, 2, 3), help=f"MTP draft spec depth (default {DEFAULT_SPEC}).")
    p.add_argument("--quick", action="store_true", help="ABBA [0,1] per prompt instead of full [0,1,1,0].")
    p.add_argument("--include-prewarm-ram", action="store_true", help="Also run isolated prewarm_ram regime (B70_NEMOCHONK_PREWARM=ram).")
    p.add_argument("--no-ood-warmup", action="store_true", help="Skip untimed per-prompt OS-cache warmups.")
    p.add_argument("--ratio-floor", type=float, default=DEFAULT_RATIO_FLOOR, help="Minimum arm1/arm0 tok/s ratio floor (default 0.90).")
    p.add_argument("--prof-gap-max-ms", type=float, default=DEFAULT_PROF_GAP_MAX_MS,
                   help="Max allowed gdp_prep_rec -> gdp_prep_rec gap ms/step (default 0.25; hard ceiling 1.0).")
    p.add_argument("--max-vram-gib", type=float, default=MAX_VRAM_GIB, help=f"Max VRAM GiB guard (default {MAX_VRAM_GIB}).")
    p.add_argument("--min-prewarm-mem-gib", type=float, default=MIN_PREWARM_MEM_GIB, help="Minimum MemAvailable GiB before prewarm_ram.")
    p.add_argument("--timeout-s", type=float, default=900.0, help="Per-run timeout seconds (default 900).")
    p.add_argument("--prewarm-timeout-s", type=float, default=1800.0, help="Per-run timeout seconds for prewarm_ram (default 1800).")
    p.add_argument("--oneapi-setvars", default=None, help="Path to oneAPI setvars.sh (default /opt/intel/oneapi/setvars.sh).")
    p.add_argument("--no-source-oneapi", action="store_true", help="Use caller environment without sourcing oneAPI setvars.sh.")
    args = p.parse_args(argv)

    if args.self_test:
        return run_self_tests()

    if not (0.0 < args.prof_gap_max_ms <= PROF_GAP_ABS_MAX_MS):
        print(f"ERROR: --prof-gap-max-ms must be in (0, {PROF_GAP_ABS_MAX_MS}]", file=sys.stderr)
        return 2
    if not (0.5 <= args.ratio_floor <= 1.0) or not math.isfinite(args.ratio_floor):
        print("ERROR: --ratio-floor must be finite in [0.5, 1.0]", file=sys.stderr)
        return 2
    if not (0.0 < args.max_vram_gib <= MAX_VRAM_GIB_LIMIT):
        print(f"ERROR: --max-vram-gib must be in (0, {MAX_VRAM_GIB_LIMIT}]", file=sys.stderr)
        return 2
    if args.ctx < 128 or args.ctx % 128 != 0:
        print("ERROR: --ctx must be a positive multiple of 128 >= 128", file=sys.stderr)
        return 2
    return run_campaign(args)


# ---- Offline self-test (never touches GPU, journalctl or engine subprocesses) ----------------------------------------

# Real banner/stdout formats captured from Wave-NC7 logs on Card 0 (extended with NC8 h2d_pipelined=).
REAL_CARD_LINE = (
    "[nemochonk] card 0: 29.39 GiB on the card, 44.62 GiB of MXFP4 experts in host RAM, staging 2 x 10 experts "
    "(64 MiB), kv=f16 xetile16=1 prefetch=1 direct_dma=0 cache_slots=7156 mtp=3 hnorm_post=1 q8_fast=1 shadow=2 "
    "gdp_fuse=1 ram_interleave=0 async_h2d=1 l0_h2d=1 q8_fuse=1 batched_argmax=1 down_retile=0 hc_fuse=1 fast_route=1 "
    "q8_v2=1 gdp_v2=1 hc_v2=1 h2d_pipelined=1"
)
REAL_DECODE_LINE = (
    "DECODE  32 tok in 1139.85 ms (27.20 tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp=3, steps=13, "
    "tok/step=2.38, accept=18/36 (50.0%), mode=lossless]"
)


def _synth_tokens(prompt_id: str) -> list[int]:
    seed = sum(ord(c) for c in prompt_id) * 131
    n = GOLDEN_GEN if prompt_id == GOLDEN_PROMPT_ID else OOD_GEN
    return [1000 + ((seed + i * 37) % 50000) for i in range(n)]


def _card_line_for(bvals: dict[str, Any]) -> str:
    line = REAL_CARD_LINE
    for name in BANNER_INT01_FIELDS + ("mtp", "shadow"):
        want = bvals.get(name)
        if want is None:
            continue
        line = re.sub(r"(?:^|\s)" + re.escape(name) + r"=\d+(?=\s|$)", lambda m: f"{name}={want}" if m.start() else f"{name}={want}", line, count=1)
        # Preserve leading space cleanly: re.sub above with (^|\s) consumes leading space into replacement without it!
    return line


def _card_line_clean(bvals: dict[str, Any]) -> str:
    toks = []
    for tok in REAL_CARD_LINE.split():
        if "=" in tok and tok.split("=", 1)[0] in bvals:
            k = tok.split("=", 1)[0]
            v = bvals[k]
            if v is not None:
                toks.append(f"{k}={v}")
            else:
                toks.append(tok)
        else:
            toks.append(tok)
    return " ".join(toks)


def _decode_line_for(tokens: list[int], *, ms: float | None = None, tok_per_step: float | None = None) -> str:
    n = len(tokens)
    steps = max(1, round((n - 1) / (tok_per_step if tok_per_step else 2.384615)))
    tps_val = tok_per_step if tok_per_step is not None else (n - 1) / float(steps)
    if ms is None:
        ms = (n - 1) * 1000.0 / (tps_val * 11.45)   # ~27.3 tok/s nominal
    tok_s = (n - 1) * 1000.0 / ms
    acc_a = max(0, (n - 1) - steps)
    acc_b = max(acc_a, steps * 3)
    pct = 100.0 * acc_a / max(acc_b, 1)
    return (
        f"DECODE  {n} tok in {ms:.2f} ms ({tok_s:.2f} tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp=3, steps={steps}, "
        f"tok/step={tps_val:.2f}, accept={acc_a}/{acc_b} ({pct:.1f}%), mode=lossless]"
    )


def _prof_block(gdp_lnch_stp: float, self_gap_ms: float | None, include_decode: bool = True) -> str:
    lines = [
        "[B70_PROF:nemochonk_pf] steps=1 tokens=6 (6.00 tok/step) | wall=526.709 ms/step (87.785 ms/tok) | gpu_span=525.476 ms/step | gpu_busy=56.325 ms/step (10.7% of span) | span-busy=469.151 ms/step (tp_sync=0.000 + idle_gaps=469.151) | host_outside_gpu=1.233 ms/step | launches=1042.0/step",
        "[B70_PROF:nemochonk_pf] bucket                     ms/step    ms/tok   %wall lnch/stp   us/lnch      GB/s",
        "[B70_PROF:nemochonk_pf] gdp_prep_rec                 4.889     0.815   0.93%     64.0     76.39       0.0",
        "[B70_PROF:nemochonk_pf:gaps] Top GPU idle gaps between consecutive events:",
        "[B70_PROF:nemochonk_pf:gaps]   moe_down -> moe_pack_xetile16                 291.438 ms/step ( 99.0/step, 2943.82 us avg)",
    ]
    if include_decode:
        lines.extend([
            "[B70_PROF:nemochonk_dec] steps=13 tokens=31 (2.38 tok/step) | wall=80.000 ms/step (2.580 ms/tok) | gpu_span=79.000 ms/step | gpu_busy=60.000 ms/step (76.0% of span) | span-busy=19.000 ms/step (tp_sync=0.000 + idle_gaps=19.000) | host_outside_gpu=1.000 ms/step | launches=900.0/step",
            "[B70_PROF:nemochonk_dec] bucket                     ms/step    ms/tok   %wall lnch/stp   us/lnch      GB/s",
            f"[B70_PROF:nemochonk_dec] {'gdp_prep_rec':24s} {14.5:9.3f} {1.341:9.3f} {18.1:6.2f}% {gdp_lnch_stp:8.1f} {50.0:9.2f} {0.0:9.1f}",
            f"[B70_PROF:nemochonk_dec] {'moe_down':24s} {25.0:9.3f} {2.100:9.3f} {31.2:6.2f}% {24.0:8.1f} {60.0:9.2f} {0.0:9.1f}",
            "[B70_PROF:nemochonk_dec:host] host_bucket                ms/step    ms/tok call/stp   us/call",
            "[B70_PROF:nemochonk_dec:host] engine_step                  1.200     0.100   100.0    92.3",
        ])
        if self_gap_ms is not None:
            lines.append(f"[B70_PROF:nemochonk_dec:gaps]   {'gdp_prep_rec -> gdp_prep_rec':44s} {self_gap_ms:8.3f} ms/step ( 48.0/step, 1000.00 us avg)")
        lines.extend([
            "[B70_PROF:nemochonk_dec:gaps] Top GPU idle gaps between consecutive events:" if self_gap_ms is not None else "[B70_PROF:nemochonk_dec:gaps] Top GPU idle gaps between consecutive events:",
            "[B70_PROF:nemochonk_dec:gaps]   moe_down -> moe_pack_xetile16                  40.000 ms/step ( 31.8/step, 1257.86 us avg)",
            "[B70_PROF:nemochonk_dec:gaps]   hc -> hc                                        0.562 ms/step ( 25.5/step,   22.00 us avg)",
        ])
        if self_gap_ms is not None:
            # Keep header first like real profiler output, then gap rows sorted descending.
            gap_ln = f"[B70_PROF:nemochonk_dec:gaps]   {'gdp_prep_rec -> gdp_prep_rec':44s} {self_gap_ms:8.3f} ms/step ( 48.0/step, 1000.00 us avg)"
            rest = [x for x in lines if "gdp_prep_rec -> gdp_prep_rec" not in x and "Top GPU idle" not in x and "moe_down ->" not in x and "hc -> hc" not in x and ":nemochonk_dec:gaps]" not in x]
            gap_rows = [
                "[B70_PROF:nemochonk_dec:gaps] Top GPU idle gaps between consecutive events:",
                f"[B70_PROF:nemochonk_dec:gaps]   moe_down -> moe_pack_xetile16                  40.000 ms/step ( 31.8/step, 1257.86 us avg)" if self_gap_ms < 40.0 else gap_ln,
            ]
            if self_gap_ms < 40.0:
                gap_rows.append(gap_ln)
            gap_rows.append("[B70_PROF:nemochonk_dec:gaps]   hc -> hc                                        0.562 ms/step ( 25.5/step,   22.00 us avg)")
            lines = [x for x in lines if ":nemochonk_dec:gaps]" not in x] + gap_rows
            _ = rest
    return "\n".join(lines)


def _synth_io(*, bvals: dict[str, Any], tokens: list[int], prof: bool = False,
              prof_lnch: float = 96.0, prof_gap: float | None = None, prewarm: str = "0",
              ctx: int = DEFAULT_CTX) -> tuple[str, str]:
    stderr_lines = [
        "[b70_engine] spec=nemochonk-mtp(k=3) draft=" + DEFAULT_DRAFT,
        f"[nemochonk] mtp=3 spec=nemochonk-mtp(k=3) hnorm_post=1 draft={DEFAULT_DRAFT}: 1918.2 MiB on the card",
        _card_line_clean(bvals),
        f"[nemochonk] expert cache: 18500 MiB, 64.2% of the experts, advise=1 prewarm={prewarm}",
        f"[b70_engine] Loaded NemoChonk-Nano-95B-A7B-Preview (arch=nemochonk MoE 512x10, L=40) on card(s) 0 (TP=1) | ctx={ctx} slots=1 kv=f16 mode=lossless mtp=3 | VRAM=29.39 GiB | 6.13s",
    ]
    if prof:
        stderr_lines.append(_prof_block(prof_lnch, prof_gap))
    stdout = "\n".join([
        "PREFILL 6 tok in 200.00 ms (30.0 tok/s)",
        _decode_line_for(tokens),
        "TOKENS " + ",".join(str(t) for t in tokens),
        "TEXT Paris. It is a city.",
        "",
    ])
    return stdout, "\n".join(stderr_lines) + "\n"


def _fill_rec_io(rec: dict[str, Any], tokens: list[int], *, prof_lnch: float = 96.0, prof_gap: float | None = None,
                 ctx: int | None = None) -> None:
    exp = expected_banner(rec["arm"], rec.get("override_lever"), rec.get("regime", "warm_os_cache"),
                          rec.get("spec", DEFAULT_SPEC), rec.get("prof_case"))
    ctx_use = rec.get("ctx", DEFAULT_CTX) if ctx is None else ctx
    out_s, err_s = _synth_io(bvals=exp, tokens=tokens, prof=bool(rec.get("prof")),
                             prof_lnch=prof_lnch, prof_gap=prof_gap,
                             prewarm=REGIME_PREWARM[rec.get("regime", "warm_os_cache")], ctx=ctx_use)
    rec["stdout"] = out_s
    rec["stderr"] = err_s
    parsed = parse_engine_output(out_s, err_s)
    rec["decode"] = parsed["decode"]
    rec["tokens_count"] = parsed["tokens_count"]
    rec["tokens_sha256"] = parsed["tokens_sha256"]


def _make_synth_receipt(*, quick: bool = False, include_prewarm_ram: bool = False, ctx: int = 4097) -> dict[str, Any]:
    spec_k = DEFAULT_SPEC
    order = [0, 1] if quick else [0, 1, 1, 0]
    regimes = ["warm_os_cache"] + (["prewarm_ram"] if include_prewarm_ram else [])
    prompts_meta = []
    tok_by_pid: dict[str, list[int]] = {}
    for p in PROMPTS:
        d = dict(p)
        toks = _synth_tokens(p["prompt_id"])
        tok_by_pid[p["prompt_id"]] = toks
        d["golden_sha"] = sha256_tokens(toks)
        prompts_meta.append(d)

    receipt: dict[str, Any] = {
        "schema": SCHEMA, "quick": quick, "abba_order": order, "ctx": ctx, "spec": spec_k,
        "card": CARD, "model": DEFAULT_MODEL, "draft": DEFAULT_DRAFT,
        "include_prewarm_ram": include_prewarm_ram, "regimes": regimes, "pinned_sha": False,
        "prompts": prompts_meta, "ratio_floor": DEFAULT_RATIO_FLOOR, "prof_gap_max_ms": DEFAULT_PROF_GAP_MAX_MS,
        "warmups": [], "records": [], "journal_available": True,
        "journal_qualification_ok": True, "TOTAL_NEW_GPU_FAULTS": 0, "per_run_new_faults_sum": 0,
    }

    def base_rec(section: str, regime: str, pid: str, arm: int, tag: str, lever: str | None = None,
                 prof: bool = False, pcase: str | None = None, abba_idx: int | None = None) -> dict[str, Any]:
        pmeta = next(p for p in prompts_meta if p["prompt_id"] == pid)
        env, _ = arm_env({"PATH": "/usr/bin", H2D_PIPELINED_ENV: "99"}, arm, regime=regime, prof=prof,
                         override_lever=lever, prof_case=pcase, spec=spec_k)
        cmd = build_engine_cmd(DEFAULT_BIN, model=DEFAULT_MODEL, draft=DEFAULT_DRAFT, spec=spec_k, ctx=ctx,
                               prompt_text=pmeta["prompt"], gen=int(pmeta["gen"]), card=CARD)
        return {
            "tag": tag, "section": section, "regime": regime, "prompt_id": pid, "arm": arm,
            "override_lever": lever, "prof_case": pcase, "prof": prof, "abba_idx": abba_idx,
            "ctx": ctx, "gen": int(pmeta["gen"]), "spec": spec_k, "cmd": cmd, "env_summary": summarize_env(env),
            "returncode": 0, "timed_out": False, "journal_new_faults": 0,
        }

    for regime in regimes:
        for p in prompts_meta:
            w = base_rec("warmup", regime, p["prompt_id"], 1, f"warm_{regime}_{p['prompt_id']}")
            _fill_rec_io(w, tok_by_pid[p["prompt_id"]])
            receipt["warmups"].append(w)

    for regime in regimes:
        for p in prompts_meta:
            toks = tok_by_pid[p["prompt_id"]]
            for idx, arm in enumerate(order):
                r = base_rec("abba", regime, p["prompt_id"], arm, f"abba_{regime}_{p['prompt_id']}_{idx}", abba_idx=idx)
                _fill_rec_io(r, toks)
                receipt["records"].append(r)

    for lever in ROLLBACK_LEVERS:
        r = base_rec("rollback", "warm_os_cache", GOLDEN_PROMPT_ID, 1, f"rb_{lever}", lever=lever)
        _fill_rec_io(r, tok_by_pid[GOLDEN_PROMPT_ID])
        receipt["records"].append(r)

    r_on = base_rec("prof", "warm_os_cache", GOLDEN_PROMPT_ID, 1, "prof_on", prof=True, pcase=PROF_CASE_ON)
    _fill_rec_io(r_on, tok_by_pid[GOLDEN_PROMPT_ID], prof_lnch=96.0, prof_gap=None)
    r_off = base_rec("prof", "warm_os_cache", GOLDEN_PROMPT_ID, 1, "prof_off", prof=True, pcase=PROF_CASE_OFF)
    _fill_rec_io(r_off, tok_by_pid[GOLDEN_PROMPT_ID], prof_lnch=64.0, prof_gap=2.675)
    receipt["records"].extend([r_on, r_off])
    return receipt


def _refresh_run_summary(rec: dict[str, Any]) -> None:
    parsed = parse_engine_output(rec["stdout"], rec["stderr"])
    rec["decode"] = parsed["decode"]
    rec["tokens_count"] = parsed["tokens_count"]
    rec["tokens_sha256"] = parsed["tokens_sha256"]


def run_self_tests() -> int:
    n_checks = 0
    fails: list[str] = []

    def ck(cond: bool, msg: str) -> None:
        nonlocal n_checks
        n_checks += 1
        if not cond:
            fails.append(msg)
            if len(fails) <= 40:
                print(f"SELF-TEST FAIL: {msg}")

    # 0) Pure-stdlib + zero sleep-call static verification on our own source via AST.
    src_text = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    sleep_calls = 0
    non_stdlib_imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "sleep":
            sleep_calls += 1
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".", 1)[0]
                if root not in sys.stdlib_module_names:
                    non_stdlib_imports.add(root)
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            root = node.module.split(".", 1)[0]
            if root not in sys.stdlib_module_names:
                non_stdlib_imports.add(root)
    ck(sleep_calls == 0, f"AST check found {sleep_calls} .sleep() calls (must be 0)")
    ck(not non_stdlib_imports, f"non-stdlib imports found: {sorted(non_stdlib_imports)}")

    # 1) Token SHA helper & real-format parse checks.
    ck(sha256_tokens([1, 2, 3]) == hashlib.sha256(b"TOKENS 1,2,3").hexdigest(), "sha256_tokens formula mismatch")
    exp1 = expected_banner(1, None, "warm_os_cache", 3)
    s_out, s_err = _synth_io(bvals=exp1, tokens=[11, 22, 33, 44], prewarm="0")
    # Replace synthetic decode with the exact real captured DECODE line for parser ground-truth test.
    s_out_real = s_out.replace(_decode_line_for([11, 22, 33, 44]), REAL_DECODE_LINE).replace(
        "TOKENS 11,22,33,44", "TOKENS " + ",".join(str(100 + i) for i in range(32))
    )
    pr = parse_engine_output(s_out_real, s_err)
    ck(not pr["errors"], f"valid real-format parse had errors: {pr['errors']}")
    ck(pr["decode"] and pr["decode"]["steps"] == 13 and abs(pr["decode"]["tok_per_step"] - 2.38) < 1e-9, "real DECODE steps/tok_per_step parsed wrong")
    ck(pr["tokens_count"] == 32 and pr["tokens_sha256"] == sha256_tokens([100 + i for i in range(32)]), "tokens count/SHA wrong")
    ck(pr["loaded_ctx"] == 4096 and pr["banner"]["h2d_pipelined"] == 1 and pr["banner"]["prewarm"] == "0", "banner/ctx/prewarm parsed wrong")

    # 2) DECODE strictness & finite tok/step failure modes.
    base_pre = "PREFILL 6 tok in 100.00 ms (60.0 tok/s)\n"
    for label, dec_block in [
        ("zero DECODE lines", base_pre),
        ("two DECODE lines", REAL_DECODE_LINE + "\n" + REAL_DECODE_LINE),
        ("garbage DECODE line", "DECODE  nonsense line\n" + REAL_DECODE_LINE),
        ("duplicate tok/step=", REAL_DECODE_LINE.replace("tok/step=2.38", "tok/step=2.38 tok/step=2.38")),
        ("malformed tok/step=abc", REAL_DECODE_LINE.replace("tok/step=2.38", "tok/step=abc")),
        ("tok/step=inf", REAL_DECODE_LINE.replace("tok/step=2.38", "tok/step=inf")),
        ("tok/step=nan", REAL_DECODE_LINE.replace("tok/step=2.38", "tok/step=nan")),
        ("tok/step=0.00", REAL_DECODE_LINE.replace("tok/step=2.38", "tok/step=0.00")),
        ("duplicate steps=", REAL_DECODE_LINE.replace("steps=13", "steps=13 steps=13")),
        ("steps=0", REAL_DECODE_LINE.replace("steps=13", "steps=0")),
        ("accept_a > accept_b", REAL_DECODE_LINE.replace("accept=18/36", "accept=40/36")),
        ("tok_s zero", REAL_DECODE_LINE.replace("(27.20 tok/s)", "(0.00 tok/s)")),
        ("tok_s inf", REAL_DECODE_LINE.replace("(27.20 tok/s)", "(inf tok/s)")),
        ("inconsistent tok/step vs steps", REAL_DECODE_LINE.replace("tok/step=2.38", "tok/step=1.10")),
    ]:
        _d, derrs = parse_decode(base_pre + dec_block + "\n")
        ck(bool(derrs), f"parse_decode failed to reject: {label}")

    # Post-TEXT DECODE line from generated text must NOT be counted as a second engine DECODE line.
    with_post = s_out_real + "\n"  # TEXT line already present
    with_post = with_post + "DECODE  999 tok in 1.00 ms (999000.00 tok/s) [steps=1, tok/step=1.00, accept=0/3]\n"
    pr_post = parse_engine_output(with_post, s_err)
    ck(not pr_post["errors"], f"post-TEXT DECODE-like text line must be ignored: {pr_post['errors']}")

    # 3) Banner and prewarm strictness.
    b_ok, b_errs = parse_banner("\n".join([_card_line_clean(exp1), "[nemochonk] expert cache: 100 MiB, 1% of the experts, advise=1 prewarm=ram"]) + "\n")
    ck(not b_errs and b_ok["prewarm"] == "ram", f"valid prewarm=ram banner failed: {b_errs}")
    # prewarm= on a non-expert-cache line is ignored (provenance stays on expert cache line).
    b_ign, b_ign_e = parse_banner(_card_line_clean(exp1) + "\n[nemochonk] config prewarm=99\n[nemochonk] expert cache: 10 MiB prewarm=0\n")
    ck(not b_ign_e and b_ign["prewarm"] == "0", f"non-expert-cache prewarm= line leaked into prewarm: {b_ign_e}")
    for label, stderr_txt in [
        ("missing card line", "[nemochonk] expert cache: 10 MiB prewarm=0\n"),
        ("two card lines", _card_line_clean(exp1) + "\n" + _card_line_clean(exp1) + "\n[nemochonk] expert cache: 10 MiB prewarm=0\n"),
        ("missing h2d_pipelined", _card_line_clean(exp1).replace(" h2d_pipelined=1", "") + "\n[nemochonk] expert cache: 10 MiB prewarm=0\n"),
        ("duplicate h2d_pipelined", _card_line_clean(exp1).replace(" h2d_pipelined=1", " h2d_pipelined=1 h2d_pipelined=1") + "\n[nemochonk] expert cache: 10 MiB prewarm=0\n"),
        ("malformed h2d_pipelined=1x", _card_line_clean(exp1).replace("h2d_pipelined=1", "h2d_pipelined=1x") + "\n[nemochonk] expert cache: 10 MiB prewarm=0\n"),
        ("h2d_pipelined=2", _card_line_clean(exp1).replace("h2d_pipelined=1", "h2d_pipelined=2") + "\n[nemochonk] expert cache: 10 MiB prewarm=0\n"),
        ("two expert cache prewarm lines", _card_line_clean(exp1) + "\n[nemochonk] expert cache: a prewarm=0\n[nemochonk] expert cache: b prewarm=0\n"),
        ("malformed prewarm=ramx", _card_line_clean(exp1) + "\n[nemochonk] expert cache: 10 MiB prewarm=ramx\n"),
        ("duplicate prewarm token on one line", _card_line_clean(exp1) + "\n[nemochonk] expert cache: 10 MiB prewarm=0 prewarm=0\n"),
        ("no prewarm line at all", _card_line_clean(exp1) + "\n"),
    ]:
        _b, berrs = parse_banner(stderr_txt)
        ck(bool(berrs), f"parse_banner failed to reject: {label}")

    # banner_errors must be bool/int strict (True must not equal 1).
    bad_b = dict(exp1)
    bad_b["h2d_pipelined"] = True
    ck(bool(banner_errors(bad_b, exp1)), "banner_errors accepted bool True for int 1")

    # 4) expected_banner / arm_env / expected_env_errors consistency across arms, regimes, levers and prof cases.
    ck(expected_banner(0)["h2d_pipelined"] == 0 and expected_banner(1)["h2d_pipelined"] == 1, "arm h2d_pipelined default wrong")
    for arm in (0, 1):
        for regime in REGIME_PREWARM:
            for prof in (False, True):
                for lever in [None, *ROLLBACK_LEVERS] if arm == 1 else [None]:
                    for pcase in ([None] if lever is not None or arm == 0 else [None, *PROF_CASES]):
                        if pcase is not None and not prof:
                            continue
                        exp = expected_banner(arm, lever, regime, 3, pcase)
                        env, stripped = arm_env(
                            {"PATH": "/bin", "B70_NEMOCHONK_HC_V2": "0", "B70_NEMOCHONK_H2D_PIPELINED": "7", PROF_ENV: "0"},
                            arm, regime=regime, prof=prof, override_lever=lever, prof_case=pcase, spec=3,
                        )
                        ck(not expected_env_errors(summarize_env(env), arm=arm, override_lever=lever, regime=regime,
                                                   prof=prof, prof_case=pcase),
                           f"expected_env_errors failed for arm={arm} lever={lever} regime={regime} prof={prof} pcase={pcase}")
                        ck("B70_NEMOCHONK_HC_V2" in stripped and "B70_NEMOCHONK_HC_V2" not in env if lever != f"{HC_V2_ENV}=0" else True,
                           "ambient B70_NEMOCHONK_HC_V2 override was not stripped")

    for bad_spec in (0, 4, -1):
        try:
            build_engine_cmd(DEFAULT_BIN, model=DEFAULT_MODEL, draft=DEFAULT_DRAFT, spec=bad_spec, ctx=4096,
                             prompt_text="x", gen=32)
            ck(False, f"build_engine_cmd accepted spec {bad_spec}")
        except ValueError:
            ck(True, "spec guard ok")
    try:
        build_engine_cmd(DEFAULT_BIN, model=DEFAULT_MODEL, draft=DEFAULT_DRAFT, spec=3, ctx=4096, prompt_text="x", gen=32, card=1)
        ck(False, "build_engine_cmd accepted card=1")
    except ValueError:
        ck(True, "card pin guard ok")

    cmd0 = build_engine_cmd(DEFAULT_BIN, model=DEFAULT_MODEL, draft=DEFAULT_DRAFT, spec=3, ctx=4096, prompt_text="hi there", gen=32)
    for fl, val in (("--model", DEFAULT_MODEL), ("--draft", DEFAULT_DRAFT), ("--mode", "lossless"), ("--kv", "f16"),
                    ("--ctx", "4096"), ("--spec", "3"), ("--gen", "32"), ("--prompt", "hi there"), ("--card", "0")):
        ck(_flag_values(cmd0, fl) == [val], f"cmd flag {fl} not exactly {val}")

    # 5) Journal Counter delta semantics (pre-existing faults ignored; new ones counted).
    pre_lines = ["kernel: normal", "kernel: GPU HANG detected on fault engine", "kernel: xe page fault"] + ["kernel: ok"] * 5
    post_same = list(pre_lines)
    post_new = list(pre_lines) + ["kernel: xe page fault at new addr"]
    j0 = fault_counter(pre_lines)
    ck(counter_delta_count(j0, fault_counter(post_same)) == 0, "journal Counter delta counted pre-existing faults")
    ck(counter_delta_count(j0, fault_counter(post_new)) == 1, "journal Counter delta missed a new fault")
    ck(counter_delta_count(None, fault_counter(post_new)) is None and counter_delta_count(j0, None) is None,
       "journal Counter delta must be None when a snapshot is missing")

    # 6) B70_PROF parser & verify_prof_pair checks.
    on_p = parse_engine_output(*_synth_io(bvals=expected_banner(1, None, "warm_os_cache", 3, PROF_CASE_ON),
                                          tokens=_synth_tokens(GOLDEN_PROMPT_ID), prof=True, prof_lnch=96.0, prof_gap=None))
    off_p = parse_engine_output(*_synth_io(bvals=expected_banner(1, None, "warm_os_cache", 3, PROF_CASE_OFF),
                                           tokens=_synth_tokens(GOLDEN_PROMPT_ID), prof=True, prof_lnch=64.0, prof_gap=2.675))
    ck(not on_p["errors"] and on_p["prof"]["decode_tag"] == "nemochonk_dec", f"prof decode tag parse failed: {on_p['errors']}")
    ck(on_p["prof"]["buckets"].get("gdp_prep_rec", {}).get("lnch_stp") == 96.0, "gdp_prep_rec fixed-width bucket parse failed")
    pok, perrs, pdet = verify_prof_pair(on_p, off_p)
    ck(pok and not perrs, f"good prof pair failed verify_prof_pair: {perrs} details={pdet}")
    ck(verify_prof_pair(off_p, off_p)[0] is False, "verify_prof_pair accepted uncaptured launch counts + 2.675 ms gap")
    # Self gap present but tiny (< 0.25) passes; gap at 0.30 fails.
    tiny_gap_p = parse_engine_output(*_synth_io(bvals=expected_banner(1, None, "warm_os_cache", 3, PROF_CASE_ON),
                                                tokens=_synth_tokens(GOLDEN_PROMPT_ID), prof=True, prof_lnch=96.0, prof_gap=0.05))
    ck(verify_prof_pair(tiny_gap_p, off_p)[0], "tiny self gap 0.05 ms/step should pass (< 0.25)")
    med_gap_p = parse_engine_output(*_synth_io(bvals=expected_banner(1, None, "warm_os_cache", 3, PROF_CASE_ON),
                                               tokens=_synth_tokens(GOLDEN_PROMPT_ID), prof=True, prof_lnch=96.0, prof_gap=0.50))
    ck(not verify_prof_pair(med_gap_p, off_p)[0], "self gap 0.50 ms/step must fail when max is 0.25")
    ck(not verify_prof_pair(on_p, off_p, prof_gap_max_ms=5.0)[0], "verify_prof_pair must reject loosened threshold > 1.0")
    # Prefill-only prof output rejected (no decode tag).
    pf_only, _ = _synth_io(bvals=expected_banner(1, None, "warm_os_cache", 3), tokens=_synth_tokens(GOLDEN_PROMPT_ID), prof=True)
    pf_only_err = pf_only.replace("[B70_PROF:nemochonk_dec", "[B70_PROF:nemochonk_pf2")
    pf_parsed = parse_engine_output(pf_only_err, "")
    ck(not verify_prof_pair(pf_parsed, pf_parsed)[0], "verify_prof_pair accepted prof without decode tag")
    # Non-finite / duplicate bucket labels flagged.
    dup_prof_txt = _prof_block(96.0, None) + "\n" + f"[B70_PROF:nemochonk_dec] {'gdp_prep_rec':24s} {14.5:9.3f} {1.341:9.3f} {18.1:6.2f}% {96.0:8.1f} {50.0:9.2f} {0.0:9.1f}"
    ck(bool(parse_b70_prof(dup_prof_txt)["errors"]), "parse_b70_prof did not flag duplicate gdp_prep_rec bucket")

    # 7) Full synthetic receipts: clean passes across modes, then dozens of failure-mode mutations.
    good_default = _make_synth_receipt()
    ok_g, errs_g = evaluate_receipt(good_default)
    ck(ok_g and not errs_g, f"clean synthetic default receipt rejected: {errs_g[:5]}")
    good_quick = _make_synth_receipt(quick=True)
    ok_q, errs_q = evaluate_receipt(good_quick)
    ck(ok_q and not errs_q, f"clean synthetic quick receipt rejected: {errs_q[:5]}")
    good_ram = _make_synth_receipt(include_prewarm_ram=True)
    ok_r, errs_r = evaluate_receipt(good_ram)
    ck(ok_r and not errs_r, f"clean synthetic include-prewarm-ram receipt rejected: {errs_r[:5]}")

    # Mutations applied to a specific target record selector.
    def rec_at(rc: dict[str, Any], section: str, **kw: Any) -> dict[str, Any]:
        for r in rc["records"]:
            if r["section"] != section:
                continue
            if all(r.get(k) == v for k, v in kw.items()):
                return r
        raise AssertionError(f"record not found: {section} {kw}")

    def first_abba(rc: dict[str, Any], arm: int) -> dict[str, Any]:
        return rec_at(rc, "abba", arm=arm)

    def m_set_arm1_tokens(rc: dict[str, Any]) -> None:
        for r in rc["records"]:
            if r["section"] == "abba" and r["arm"] == 1 and r["prompt_id"] == GOLDEN_PROMPT_ID and r["regime"] == "warm_os_cache":
                _fill_rec_io(r, [t + 500 for t in _synth_tokens(GOLDEN_PROMPT_ID)])

    def m_one_arm0_token_flip(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        toks = [int(x) for x in RE_TOKENS.findall(r["stdout"])[0].split(",")]
        toks[0] += 1
        _fill_rec_io(r, toks)

    def m_extra_decode_line(rc: dict[str, Any]) -> None:
        r = rec_at(rc, "abba", arm=1, prompt_id=GOLDEN_PROMPT_ID, regime="warm_os_cache")
        r["stdout"] = r["stdout"].replace("\nTOKENS ", "\n" + REAL_DECODE_LINE + "\nTOKENS ", 1)
        # Leave stored decode summary unchanged -> raw re-parse must catch !=1 DECODE lines.

    def m_tok_per_step_inf(rc: dict[str, Any]) -> None:
        r = rec_at(rc, "rollback", override_lever=H2D_ROLLBACK)
        r["stdout"] = r["stdout"].replace("tok/step=2.38", "tok/step=inf").replace("tok/step=", "tok/step=inf", 1) if "tok/step=2.38" in r["stdout"] else re.sub(r"tok/step=[0-9.]+", "tok/step=inf", r["stdout"])

    def m_tok_per_step_zero(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["stdout"] = re.sub(r"tok/step=[0-9.]+", "tok/step=0.00", r["stdout"])

    def m_tok_per_step_nan_summary(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["decode"]["tok_per_step"] = float("nan")

    def m_summary_tps_tamper(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["decode"]["tok_s"] = float(r["decode"]["tok_s"]) + 5.0

    def m_arm0_banner_h2d_wrong(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["stderr"] = r["stderr"].replace(" h2d_pipelined=0", " h2d_pipelined=1")

    def m_duplicate_h2d_banner(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 1)
        r["stderr"] = r["stderr"].replace(" h2d_pipelined=1", " h2d_pipelined=1 h2d_pipelined=1")

    def m_missing_h2d_banner(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 1)
        r["stderr"] = r["stderr"].replace(" h2d_pipelined=1", "")

    def m_double_prewarm_lines(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["stderr"] = r["stderr"] + "[nemochonk] expert cache: 20 MiB prewarm=0\n"

    def m_malformed_prewarm(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["stderr"] = re.sub(r"prewarm=0", "prewarm=0x", r["stderr"])

    def m_prewarm_wrong_regime(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["stderr"] = re.sub(r"prewarm=0", "prewarm=ram", r["stderr"])

    def m_hcv2_rb_banner_not_toggled(rc: dict[str, Any]) -> None:
        r = rec_at(rc, "rollback", override_lever=HC_V2_ROLLBACK)
        _fill_rec_io(r, _synth_tokens(GOLDEN_PROMPT_ID))
        # Force hc_v2 banner back to 1 in raw stderr while leaving env override set.
        r["stderr"] = re.sub(r"\bhc_v2=0", "hc_v2=1", r["stderr"])

    def m_hcfuse_rb_hcv2_still_on(rc: dict[str, Any]) -> None:
        r = rec_at(rc, "rollback", override_lever=HC_FUSE_ROLLBACK)
        bvals = expected_banner(1, HC_FUSE_ROLLBACK)
        bvals["hc_v2"] = 1  # simulate buggy graph leaving hc_v2_active()=1 when hc_fuse=0
        r["stderr"] = re.sub(r"^\[nemochonk\] card 0:.*$", _card_line_clean(bvals), r["stderr"], flags=re.M)

    def m_rollback_sha_mismatch(rc: dict[str, Any]) -> None:
        r = rec_at(rc, "rollback", override_lever=GDP_V2_ROLLBACK)
        toks = [t + 7 for t in _synth_tokens(GOLDEN_PROMPT_ID)]
        _fill_rec_io(r, toks)

    def m_missing_rollback(rc: dict[str, Any]) -> None:
        rc["records"] = [r for r in rc["records"] if not (r["section"] == "rollback" and r["override_lever"] == Q8_V2_ROLLBACK)]

    def m_total_faults_nonzero(rc: dict[str, Any]) -> None:
        rc["TOTAL_NEW_GPU_FAULTS"] = 1

    def m_per_run_fault_one(rc: dict[str, Any]) -> None:
        first_abba(rc, 0)["journal_new_faults"] = 1

    def m_journal_none(rc: dict[str, Any]) -> None:
        first_abba(rc, 0)["journal_new_faults"] = None

    def m_journal_qual_false(rc: dict[str, Any]) -> None:
        rc["journal_qualification_ok"] = False

    def m_mode_speed(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["cmd"][r["cmd"].index("--mode") + 1] = "speed"

    def m_kv_wrong(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["cmd"][r["cmd"].index("--kv") + 1] = "q8_0"

    def m_ctx_cmd_mismatch(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["cmd"][r["cmd"].index("--ctx") + 1] = "2048"

    def m_loaded_ctx_mismatch(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["stderr"] = re.sub(r"\bctx=4097\b", "ctx=4096", r["stderr"])

    def m_draft_wrong(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["cmd"][r["cmd"].index("--draft") + 1] = "/tmp/other-draft.gguf"

    def m_spec_wrong(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 0)
        r["cmd"][r["cmd"].index("--spec") + 1] = "2"

    def m_rc_nonzero(rc: dict[str, Any]) -> None:
        first_abba(rc, 1)["returncode"] = 1

    def m_timed_out(rc: dict[str, Any]) -> None:
        first_abba(rc, 1)["timed_out"] = True

    def m_missing_abba_run(rc: dict[str, Any]) -> None:
        rc["records"].pop(0)

    def m_bad_abba_idx(rc: dict[str, Any]) -> None:
        first_abba(rc, 1)["abba_idx"] = 0

    def m_prof_lines_missing(rc: dict[str, Any]) -> None:
        r = rec_at(rc, "prof", prof_case=PROF_CASE_ON)
        r["stderr"] = "\n".join(ln for ln in r["stderr"].splitlines() if not ln.startswith("[B70_PROF")) + "\n"

    def m_prof_capture_missing(rc: dict[str, Any]) -> None:
        r = rec_at(rc, "prof", prof_case=PROF_CASE_ON)
        # Recreate on stderr with only 64.0 launches (same as gdp_v2=0) while keeping banner gdp_v2=1.
        out_s, err_s = _synth_io(bvals=expected_banner(1, None, "warm_os_cache", 3, PROF_CASE_ON),
                                 tokens=_synth_tokens(GOLDEN_PROMPT_ID), prof=True, prof_lnch=64.0, prof_gap=None)
        r["stdout"], r["stderr"] = out_s, err_s
        _refresh_run_summary(r)

    def m_prof_gap_2675_returns(rc: dict[str, Any]) -> None:
        r = rec_at(rc, "prof", prof_case=PROF_CASE_ON)
        out_s, err_s = _synth_io(bvals=expected_banner(1, None, "warm_os_cache", 3, PROF_CASE_ON),
                                 tokens=_synth_tokens(GOLDEN_PROMPT_ID), prof=True, prof_lnch=96.0, prof_gap=2.675)
        r["stdout"], r["stderr"] = out_s, err_s
        _refresh_run_summary(r)

    def m_prof_token_sha_break(rc: dict[str, Any]) -> None:
        r = rec_at(rc, "prof", prof_case=PROF_CASE_ON)
        _fill_rec_io(r, [t + 123 for t in _synth_tokens(GOLDEN_PROMPT_ID)], prof_lnch=96.0, prof_gap=None)

    def m_prof_threshold_loosened(rc: dict[str, Any]) -> None:
        rc["prof_gap_max_ms"] = 25.0

    def m_ratio_floor_loosened(rc: dict[str, Any]) -> None:
        rc["ratio_floor"] = 0.2

    def m_ratio_regression(rc: dict[str, Any]) -> None:
        # Make all arm1 golden warm_os_cache runs ~10% slower with internally consistent DECODE telemetry.
        for r in rc["records"]:
            if r["section"] == "abba" and r["arm"] == 1 and r["prompt_id"] == GOLDEN_PROMPT_ID and r["regime"] == "warm_os_cache":
                toks = _synth_tokens(GOLDEN_PROMPT_ID)
                r["stdout"] = re.sub(r"^DECODE.*$", _decode_line_for(toks, tok_per_step=(len(toks) - 1) / 13.0 * 0.6), r["stdout"], flags=re.M)
                _refresh_run_summary(r)

    def m_env_h2d_wrong(rc: dict[str, Any]) -> None:
        first_abba(rc, 0)["env_summary"][H2D_PIPELINED_ENV] = "1"

    def m_env_card1(rc: dict[str, Any]) -> None:
        first_abba(rc, 0)["env_summary"]["ONEAPI_DEVICE_SELECTOR"] = "level_zero:1"

    def m_model_path_wrong(rc: dict[str, Any]) -> None:
        rc["model"] = "/tmp/wrong-model.gguf"

    def m_regime_leak(rc: dict[str, Any]) -> None:
        rc["regimes"] = ["warm_os_cache", "prewarm_ram"]

    def m_golden_sha_wrong(rc: dict[str, Any]) -> None:
        for p in rc["prompts"]:
            if p["prompt_id"] == GOLDEN_PROMPT_ID:
                p["golden_sha"] = "0" * 64

    def m_pinned_flag_forged(rc: dict[str, Any]) -> None:
        rc["pinned_sha"] = True

    def m_pinned_true_with_wrong_golden_sha(rc: dict[str, Any]) -> None:
        rc["ctx"] = DEFAULT_CTX
        rc["pinned_sha"] = True  # prompts carry synthetic golden_shas != KNOWN_GOLDEN_SHAS -> must fail

    def m_warmup_failed(rc: dict[str, Any]) -> None:
        rc["warmups"][0]["returncode"] = 1

    def m_prompt_tokens_malformed(rc: dict[str, Any]) -> None:
        r = first_abba(rc, 1)
        r["stdout"] = re.sub(r"^TOKENS .*$", "TOKENS 1,abc,3", r["stdout"], flags=re.M)

    mutations: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
        ("arm1 tokens differ from arm0", m_set_arm1_tokens),
        ("single arm0 token flip breaks arm0 uniformity & parity", m_one_arm0_token_flip),
        ("extra DECODE line appended to raw stdout", m_extra_decode_line),
        ("tok/step=inf in raw stdout", m_tok_per_step_inf),
        ("tok/step=0.00 in raw stdout", m_tok_per_step_zero),
        ("NaN tok_per_step in summary", m_tok_per_step_nan_summary),
        ("stored tok_s summary tampered vs raw", m_summary_tps_tamper),
        ("arm0 card banner h2d_pipelined=1", m_arm0_banner_h2d_wrong),
        ("duplicate h2d_pipelined on card banner", m_duplicate_h2d_banner),
        ("missing h2d_pipelined on card banner", m_missing_h2d_banner),
        ("duplicate expert-cache prewarm= lines", m_double_prewarm_lines),
        ("malformed prewarm=0x", m_malformed_prewarm),
        ("prewarm=ram in warm_os_cache", m_prewarm_wrong_regime),
        ("HC_V2=0 rollback banner still hc_v2=1", m_hcv2_rb_banner_not_toggled),
        ("HC_FUSE=0 rollback banner hc_v2=1", m_hcfuse_rb_hcv2_still_on),
        ("rollback token SHA differs from golden", m_rollback_sha_mismatch),
        ("Q8_V2=0 rollback missing", m_missing_rollback),
        ("TOTAL_NEW_GPU_FAULTS=1", m_total_faults_nonzero),
        ("one run journal_new_faults=1", m_per_run_fault_one),
        ("journal_new_faults=None (journal unavailable)", m_journal_none),
        ("journal_qualification_ok=False", m_journal_qual_false),
        ("cmd --mode changed from lossless", m_mode_speed),
        ("cmd --kv changed from f16", m_kv_wrong),
        ("cmd --ctx disagrees with receipt ctx", m_ctx_cmd_mismatch),
        ("engine Loaded ctx disagrees with receipt ctx", m_loaded_ctx_mismatch),
        ("cmd --draft wrong path", m_draft_wrong),
        ("cmd --spec wrong depth", m_spec_wrong),
        ("record returncode != 0", m_rc_nonzero),
        ("record timed_out=True", m_timed_out),
        ("one ABBA run removed", m_missing_abba_run),
        ("ABBA abba_idx inconsistent with arm", m_bad_abba_idx),
        ("B70_PROF=1 run missing prof lines", m_prof_lines_missing),
        ("prof gdp_prep_rec launch count lacks gdp_rec_v2", m_prof_capture_missing),
        ("prof gdp_prep_rec->gdp_prep_rec 2.675ms gap returns", m_prof_gap_2675_returns),
        ("prof run tokens SHA breaks golden parity", m_prof_token_sha_break),
        ("prof_gap_max_ms loosened above ceiling", m_prof_threshold_loosened),
        ("ratio_floor loosened below 0.5", m_ratio_floor_loosened),
        ("arm1 speed regression below ratio floor", m_ratio_regression),
        ("env_summary H2D_PIPELINED wrong for arm0", m_env_h2d_wrong),
        ("ONEAPI_DEVICE_SELECTOR points at card 1", m_env_card1),
        ("receipt model path not exact model", m_model_path_wrong),
        ("prewarm_ram in regimes without include flag", m_regime_leak),
        ("prompt golden_sha altered", m_golden_sha_wrong),
        ("pinned_sha forged True at non-default ctx", m_pinned_flag_forged),
        ("pinned_sha True with non-canonical golden_sha", m_pinned_true_with_wrong_golden_sha),
        ("warmup failed with returncode=1", m_warmup_failed),
        ("malformed TOKENS line", m_prompt_tokens_malformed),
    ]
    for name, mut in mutations:
        cand = json.loads(json.dumps(good_default))
        # float('nan') injection happens in closure (json roundtrip safe here since none of the closures use NaN except #10,
        # which mutates after roundtrip on its own deepcopy below).
        mut(cand)
        ok_m, errs_m = evaluate_receipt(cand)
        ck(not ok_m and bool(errs_m), f"mutation NOT caught by evaluate_receipt: {name}")

    # NaN mutation needs non-JSON deepcopy:
    import copy
    nan_cand = copy.deepcopy(good_default)
    m_tok_per_step_nan_summary(nan_cand)
    ok_nan, errs_nan = evaluate_receipt(nan_cand)
    ck(not ok_nan and bool(errs_nan), "NaN tok_per_step summary mutation not caught")

    print(f"NC8_BENCH_ABBA_SELF_TEST {'PASS' if not fails else 'FAIL'} checks={n_checks} failures={len(fails)} mutations_tested={len(mutations) + 1}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
