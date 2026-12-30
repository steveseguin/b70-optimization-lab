#!/usr/bin/env python3
"""Wave-NC9 Track C live Card-0 A/B benchmark runner for NemoChonk lookahead & MTP_CONF_TAU.

Pins Card 0, fresh process per run, `--mode lossless --kv f16 --ctx 4096 --draft <mtp-Q8_0> --spec 3`, B70_PROF=0,
B70_NEMOCHONK_PREWARM=ram, B70_NEMOCHONK_RAM_INTEGRITY=1. PREWARM=ram drops OS page cache via fadvise(DONTNEED), so each
fresh process reloads ~44.6 GiB over USB RAID (~273 s): default per-run timeout is 600 s.

Fail-closed gates:
  - Preflight: offline memory blocks == [53,54,56,57], MemAvailable >= 85 GiB, Card 0 idle (no b70_engine on card 0).
  - journalctl -k before & after EVERY run: GPU-fault multiset delta must be 0 (unavailable journal fails closed/aborts).
  - Exact `TOKENS ...` line SHA-256 (the line itself, no trailing newline), token count == --gen, cross-arm SHA parity,
    strict banners (prewarm=ram, ram_integrity=1, lookahead=, lookahead_k=, mtp_conf_tau=) and DECODE cross-checks.

Arms:
  --arm lookahead-ab : B70_NEMOCHONK_LOOKAHEAD=0 vs =1 (B70_NEMOCHONK_LOOKAHEAD_K=--lookahead-k, default 4)
  --arm tau-sweep    : B70_NEMOCHONK_LOOKAHEAD=0, B70_NEMOCHONK_MTP_CONF_TAU in --taus (default 0.0,1.8,2.2)

Offline self-test (pure CPU, no GPU / journalctl / engine): python3 -B arcane/tests/bench_nemochonk_nc9_abba.py --self-test
"""
from __future__ import annotations

import argparse
import atexit
from collections import Counter
import contextlib
from datetime import datetime, timezone
import glob
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BIN = str(REPO_ROOT / "arcane" / "build" / "b70_engine")
FALLBACK_BIN = str(Path.home() / ".local" / "bin" / "b70_engine")
DEFAULT_MODEL = ("/mnt/raid-models/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/"
                 "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
DEFAULT_DRAFT = ("/mnt/raid-models/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/"
                 "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf")
DEFAULT_OUT = str(REPO_ROOT / "results" / "nemochonk-1x-nc9-abba.json")

CARD, CARD_BDF = 0, "0000:43:00.0"
DEFAULT_CTX, DEFAULT_SPEC, DEFAULT_KV, DEFAULT_MODE, DEFAULT_GEN = 4096, 3, "f16", "lossless", 128
RUN_TIMEOUT_S, MIN_MEM_GIB = 600, 85.0
REQUIRED_OFFLINE_BLOCKS = [53, 54, 56, 57]
SCHEMA = "nemochonk-nc9-abba-v1"

GOLDEN_PROMPT_ID = "golden_france"
PROMPTS: dict[str, str] = {
    GOLDEN_PROMPT_ID: "The capital of France is",
    "ood_code": ("Write a Python function that computes the Levenshtein edit distance between two strings "
                 "using two rows of memory, and explain each loop invariant."),
    "ood_math": ("Theorem (Chinese Remainder Theorem): Find the smallest positive integer N such that "
                 "N mod 7 = 3, N mod 11 = 4, and N mod 13 = 9. Proof: First, since N = 3 (mod 7), we write N = 7k + 3"),
    "ood_prose": ("Write a quiet, atmospheric opening scene about a night-train conductor crossing a salt desert "
                  "who notices a lighthouse blinking on the horizon."),
}
GOLDEN_SHAS_128 = {
    GOLDEN_PROMPT_ID: "46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f",
    "ood_code": "90eef2787fdff6a45f06ce2a75302fa124c6dbeb09a282db57a999687d304c6c",
    "ood_math": "85f41ce0887a745f1bc9503412f47da622037dcdbf8438b505feb7d730361466",
    "ood_prose": "c5d3e3eb0a023cb308c31b6238111c05c01d40b1d96b3019c635d44f16fdd1b6",
}
GOLDEN_FRANCE_SHA32 = "c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73"
REAL_GOLDEN_TOKENS_LINE = (
    "TOKENS 13125,1046,3339,1460,1327,24996,11205,1320,10188,1413,2906,1398,1327,4633,39062,31052,1320,1327,7451,1046,13125,"
    "1460,10540,1476,3644,140680,182055,4078,1569,1327,208758,62802,1044,1327,180207,28203,1044,1413,49737,137597,158347,1046,"
    "3339,1460,3216,1263,23099,1476,3145,1044,39215,1044,1413,11844,1044,159894,30117,1398,129034,4091,6280,1369,1377,8217,1460,"
    "1327,9056,1398,10188,2726,2599,9056,1398,10188,1460,13125,1046,3339,1460,1327,24996,11205,1320,10188,1413,2906,1398,1327,"
    "4633,39062,31052,1320,1327,7451,1046,13125,1460,10540,1476,3644,140680,182055,4078,1569,1327,208758,62802,1044,1327,180207,"
    "28203,1044,1413,49737,137597,158347,1046,3339,1460,3216,1263,23099,1476,3145,1044,39215,1044,1413"
)

PROF_ENV, PREWARM_ENV, RAM_INTEGRITY_ENV = "B70_PROF", "B70_NEMOCHONK_PREWARM", "B70_NEMOCHONK_RAM_INTEGRITY"
LOOKAHEAD_ENV, LOOKAHEAD_K_ENV, MTP_CONF_TAU_ENV = "B70_NEMOCHONK_LOOKAHEAD", "B70_NEMOCHONK_LOOKAHEAD_K", "B70_NEMOCHONK_MTP_CONF_TAU"
PINNED_ENV = {PROF_ENV: "0", PREWARM_ENV: "ram", RAM_INTEGRITY_ENV: "1"}

RE_CARD_LINE = re.compile(r"^\[nemochonk\][ \t]+card[ \t]+(\d+):")
RE_EXPERT_CACHE_LINE = re.compile(r"^\[nemochonk\][ \t]+expert cache:")
RE_PREWARM = re.compile(r"(?:^|\s)prewarm=(0|mmap|ram)(?=\s|$)")
RE_PREWARM_RAW = re.compile(r"(?:^|\s)prewarm=")
RE_RAM_LINE = re.compile(r"^\[nemochonk\][ \t]+ram_integrity:.*$", re.M)
RE_RAM_OK = re.compile(r"(?:^|\s)ok=(0|1)(?=\s|$)")
RE_DECODE_ANY = re.compile(r"^DECODE\b[^\n]*$", re.M)
RE_DECODE = re.compile(r"^DECODE[ \t]+(\d+)[ \t]+tok[ \t]+in[ \t]+([0-9]+(?:\.[0-9]+)?)[ \t]+ms[ \t]+\(([0-9]+(?:\.[0-9]+)?)[ \t]+tok/s\)")
RE_TOKENS = re.compile(r"^TOKENS[ \t]+([0-9]+(?:,[0-9]+)*)[ \t]*$", re.M)
RE_TOKENS_RAW = re.compile(r"^TOKENS\b[^\n]*$", re.M)
RE_TEXT_START = re.compile(r"^TEXT[ \t]", re.M)
RE_LOADED_LINE = re.compile(r"^\[b70_engine\][ \t]+Loaded\b[^\n]*$", re.M)
RE_LOADED_CTX = re.compile(r"\bctx=(\d+)\b")
RE_ARC_CARD = re.compile(r"^\[arcane\][ \t]+card=(\d+)\b[^\n]*$", re.M)
RE_STEPS, RE_STEPS_RAW = re.compile(r"(?:^|[\s,\[])steps=(\d+)(?=[\s,\]]|$)"), re.compile(r"(?:^|[\s,\[])steps=")
RE_TPS, RE_TPS_RAW = re.compile(r"(?:^|[\s,\[])tok/step=([0-9]+(?:\.[0-9]+)?)(?=[\s,\]]|$)"), re.compile(r"(?:^|[\s,\[])tok/step=")
RE_ACCEPT, RE_ACCEPT_RAW = re.compile(r"(?:^|[\s,\[])accept=(\d+)/(\d+)(?=[\s,\]]|$)"), re.compile(r"(?:^|[\s,\[])accept=")
JOURNAL_FAULT_RE = re.compile(r"GPU HANG|page fault|Engine reset|xe.*fault|CAT error|Timedout|Fault response|coredump", re.I)
_FLOAT_PAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_ACTIVE_PROCS: set[subprocess.Popen[str]] = set()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def expected_sha(prompt_id: str, gen: int) -> str | None:
    if prompt_id == GOLDEN_PROMPT_ID and gen == 32:
        return GOLDEN_FRANCE_SHA32
    return GOLDEN_SHAS_128.get(prompt_id) if gen == DEFAULT_GEN else None


def sha256_tokens_line(tokens_line: str) -> str:
    """SHA-256 of the `TOKENS ...` line itself (no trailing newline)."""
    return hashlib.sha256(tokens_line.rstrip("\r").encode("utf-8")).hexdigest()


def sha256_tokens(tokens: list[int]) -> str:
    return sha256_tokens_line("TOKENS " + ",".join(str(t) for t in tokens))


# ---- Process lifecycle, journal & preflight -------------------------------------------------------------------------


def terminate_leader(proc: subprocess.Popen[Any] | None, grace_s: float = 20.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    for action, wait_s in ((proc.terminate, grace_s), (proc.kill, 10.0)):
        try:
            action()
            proc.wait(timeout=wait_s)
            return
        except (OSError, subprocess.TimeoutExpired):
            continue


def cleanup_all_procs() -> None:
    for p in list(_ACTIVE_PROCS):
        terminate_leader(p, grace_s=10.0)


atexit.register(cleanup_all_procs)


def _handle_signal(signum: int, _frame: Any) -> None:
    cleanup_all_procs()
    raise SystemExit(128 + signum)


def read_kernel_journal() -> tuple[list[str] | None, str | None]:
    pw_file = next((p for p in (Path("/home/steve/SUDOPASSWORD.txt"), Path("/home/steve/SUDO_PASSWORD.txt")) if p.is_file() and os.access(p, os.R_OK)), None)
    pw = pw_file.read_text(encoding="utf-8").strip() if pw_file else None
    cmds = [(["journalctl", "-k", "-b", "--no-pager"], None)]
    if pw is not None:
        cmds.append((["sudo", "-S", "-p", "", "journalctl", "-k", "-b", "--no-pager"], pw + "\n"))
    for cmd, inp in cmds:
        try:
            res = subprocess.run(cmd, input=inp, text=True, capture_output=True, timeout=60, check=False)
            lines = (res.stdout or "").splitlines()
            if res.returncode == 0 and any(ln.strip() and not ln.startswith("-- ") for ln in lines):
                return lines, None
        except (OSError, subprocess.SubprocessError):
            pass
    return None, "kernel journal unavailable (fail-closed)"


def fault_counter(lines: list[str] | None) -> Counter[str] | None:
    return None if lines is None else Counter(ln for ln in lines if JOURNAL_FAULT_RE.search(ln))


def counter_delta_count(base: Counter[str] | None, cur: Counter[str] | None) -> int | None:
    return None if base is None or cur is None else sum((cur - base).values())


def read_mem_available_gib(meminfo_path: str | Path = "/proc/meminfo") -> float | None:
    try:
        for ln in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            if ln.startswith("MemAvailable:"):
                return float(ln.split()[1]) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        pass
    return None


def offline_memory_blocks(sysfs_root: str | Path = "/sys/devices/system/memory") -> list[int]:
    out: list[int] = []
    for p in glob.glob(str(Path(sysfs_root) / "memory*" / "state")):
        m = re.search(r"memory(\d+)[/\\]state$", p)
        try:
            if m and Path(p).read_text(encoding="utf-8").strip() != "online":
                out.append(int(m.group(1)))
        except OSError:
            continue
    return sorted(out)


def card0_processes(proc_root: str | Path = "/proc") -> list[int]:
    """PIDs of b70_engine processes targeting Card 0 (explicit --card 0 or default)."""
    pids: list[int] = []
    for entry in glob.glob(str(Path(proc_root) / "[0-9]*")):
        pid_s = Path(entry).name
        if not pid_s.isdigit() or int(pid_s) == os.getpid():
            continue
        try:
            args = [a for a in (Path(entry) / "cmdline").read_bytes().decode("utf-8", errors="replace").split("\x00") if a]
        except OSError:
            continue
        if args and Path(args[0]).name == "b70_engine":
            cards = [args[i + 1] for i, a in enumerate(args[:-1]) if a == "--card"]
            if not cards or all(c == str(CARD) for c in cards):
                pids.append(int(pid_s))
    return sorted(pids)


def preflight(sysfs_root: str | Path = "/sys/devices/system/memory", meminfo_path: str | Path = "/proc/meminfo",
              proc_root: str | Path = "/proc") -> dict[str, Any]:
    offline, mem_gib, pids = offline_memory_blocks(sysfs_root), read_mem_available_gib(meminfo_path), card0_processes(proc_root)
    if offline != REQUIRED_OFFLINE_BLOCKS:
        raise RuntimeError(f"PREFLIGHT offline memory blocks {offline} != {REQUIRED_OFFLINE_BLOCKS}")
    if mem_gib is None or not is_finite(mem_gib) or mem_gib < MIN_MEM_GIB:
        raise RuntimeError(f"PREFLIGHT MemAvailable {mem_gib} GiB < {MIN_MEM_GIB} GiB")
    if pids:
        raise RuntimeError(f"PREFLIGHT Card 0 busy: b70_engine PIDs {pids}")
    return {"offline_blocks": offline, "mem_available_gib": round(mem_gib, 3), "card0_busy_pids": pids}


def source_oneapi_env(setvars: str | None, no_source: bool) -> tuple[dict[str, str], str]:
    env = os.environ.copy()
    if no_source:
        return env, "oneAPI sourcing skipped"
    sv = setvars or os.environ.get("ONEAPI_SETVARS") or "/opt/intel/oneapi/setvars.sh"
    if Path(sv).is_file():
        try:
            res = subprocess.run(["bash", "-c", 'source "$1" >/dev/null 2>&1 && env -0', "bash", sv], capture_output=True, timeout=90, check=False)
            if res.returncode == 0 and res.stdout:
                out = dict(it.split("=", 1) for it in res.stdout.decode("utf-8", errors="replace").split("\x00") if "=" in it)
                if out:
                    return out, f"sourced {sv}"
        except (OSError, subprocess.SubprocessError):
            pass
    return env, f"setvars {sv} unavailable; using caller env"


def build_arm_plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    k = args.lookahead_k
    if type(k) is not int or not (1 <= k <= 64):
        raise ValueError(f"--lookahead-k must be 1..64, got {k!r}")
    if args.arm == "lookahead-ab":
        return [
            {"label": "la0", "env": {LOOKAHEAD_ENV: "0", LOOKAHEAD_K_ENV: str(k)},
             "expect": {"lookahead": 0, "lookahead_k": (0, k), "mtp_conf_tau": 0.0}},
            {"label": "la1", "env": {LOOKAHEAD_ENV: "1", LOOKAHEAD_K_ENV: str(k)},
             "expect": {"lookahead": 1, "lookahead_k": (k,), "mtp_conf_tau": 0.0}},
        ]
    taus = [float(x) for x in str(args.taus).split(",") if x.strip()]
    if not taus or not all(math.isfinite(t) and t >= 0.0 for t in taus):
        raise ValueError(f"--taus must be finite non-negative floats, got {args.taus!r}")
    return [{"label": f"tau{t:g}", "env": {LOOKAHEAD_ENV: "0", MTP_CONF_TAU_ENV: f"{t:g}"},
             "expect": {"lookahead": 0, "lookahead_k": None, "mtp_conf_tau": t}} for t in taus]


def child_env(base_env: dict[str, str], arm_spec: dict[str, Any]) -> dict[str, str]:
    env = {k: v for k, v in base_env.items() if not (k.startswith("B70_NEMOCHONK_") or k == PROF_ENV)}
    env.update(PINNED_ENV)
    env.update(arm_spec["env"])
    env["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{CARD}"
    return env


def build_engine_cmd(bin_path: str, *, model: str, draft: str, prompt_text: str, gen: int) -> list[str]:
    return [str(bin_path), "--model", model, "--card", str(CARD), "--ctx", str(DEFAULT_CTX), "--kv", DEFAULT_KV,
            "--mode", DEFAULT_MODE, "--gen", str(gen), "--prompt", prompt_text, "--draft", draft, "--spec", str(DEFAULT_SPEC)]


# ---- Strict output parsing ------------------------------------------------------------------------------------------


def _strict_int(line: str, name: str, lo: int, hi: int) -> int | None:
    raws = list(re.finditer(r"(?:^|\s)" + re.escape(name) + r"=", line))
    vals = [int(m.group(1)) for m in re.finditer(r"(?:^|\s)" + re.escape(name) + r"=(\d+)(?=\s|$)", line)]
    return vals[0] if len(raws) == 1 and len(vals) == 1 and lo <= vals[0] <= hi else None


def _strict_float(line: str, name: str) -> float | None:
    raws = list(re.finditer(r"(?:^|\s)" + re.escape(name) + r"=", line))
    vals = [float(m.group(1)) for m in re.finditer(r"(?:^|\s)" + re.escape(name) + r"=(" + _FLOAT_PAT + r")(?=\s|$)", line)]
    return vals[0] if len(raws) == 1 and len(vals) == 1 and math.isfinite(vals[0]) else None


def parse_banner(stderr: str, stdout: str = "") -> tuple[dict[str, Any], list[str]]:
    errs: list[str] = []
    b: dict[str, Any] = {}
    card_lines = [ln for ln in stderr.splitlines() if RE_CARD_LINE.match(ln)]
    card_line = card_lines[0] if len(card_lines) == 1 else ""
    if len(card_lines) != 1 or int(RE_CARD_LINE.match(card_line).group(1)) != CARD:
        errs.append(f"expected 1 '[nemochonk] card {CARD}:' banner line, found {len(card_lines)}")
    arc_cards = [int(m.group(1)) for m in RE_ARC_CARD.finditer(stderr)]
    if any(c != CARD for c in arc_cards):
        errs.append(f"[arcane] card lines show non-zero card: {arc_cards}")
    bdf_m = re.search(r"pci_bdf=([0-9a-fA-F:.]+)", stderr)
    if bdf_m and bdf_m.group(1).lower() != CARD_BDF:
        errs.append(f"pci_bdf {bdf_m.group(1)} != {CARD_BDF}")

    b["ram_integrity"] = _strict_int(card_line, "ram_integrity", 0, 1)
    if b["ram_integrity"] != 1:
        errs.append(f"card banner ram_integrity={b['ram_integrity']} != 1")
    for ln in RE_RAM_LINE.findall(stderr):
        oks = [m.group(1) for m in RE_RAM_OK.finditer(ln)]
        if (oks or "ok=" in ln) and oks != ["1"]:
            errs.append(f"ram_integrity line ok flag not 1: {ln[:120]}")

    prewarm = None
    carrying = [ln for ln in stderr.splitlines() if RE_EXPERT_CACHE_LINE.match(ln) and RE_PREWARM_RAW.search(ln)]
    if len(carrying) != 1:
        errs.append(f"expected 1 expert-cache line with prewarm=, found {len(carrying)}")
    else:
        vals = [m.group(1) for m in RE_PREWARM.finditer(carrying[0])]
        prewarm = vals[0] if len(vals) == 1 and len(RE_PREWARM_RAW.findall(carrying[0])) == 1 else None
    b["prewarm"] = prewarm
    if prewarm != "ram":
        errs.append(f"prewarm={prewarm!r} != 'ram'")

    nc_lines = [ln for ln in stderr.splitlines() if ln.startswith("[nemochonk]")]
    for name, kind, lo, hi in (("lookahead", "int", 0, 1), ("lookahead_k", "int", 0, 64), ("mtp_conf_tau", "float", -1e9, 1e9)):
        fn = (lambda ln, n=name: _strict_int(ln, n, lo, hi)) if kind == "int" else (lambda ln, n=name: _strict_float(ln, n))
        raw_rx = re.compile(r"(?:^|\s)" + name + r"=")
        if raw_rx.search(card_line):
            val = fn(card_line)
            if val is None:
                errs.append(f"card banner {name}= malformed/duplicate/out-of-range")
        else:
            vals = [fn(ln) for ln in nc_lines if raw_rx.search(ln)]
            val = vals[0] if vals and all(v is not None and v == vals[0] for v in vals) else None
            if val is None:
                errs.append(f"{name}= missing/malformed/conflicting in [nemochonk] banners ({vals})")
        b[name] = val

    summary_pool = stderr.splitlines() + RE_DECODE_ANY.findall(stdout)
    for name in ("la_prefetched", "la_hits", "la_wasted"):
        lines = [ln for ln in summary_pool if re.search(r"(?:^|\s)" + name + r"=", ln)]
        b[name] = _strict_int(lines[-1], name, 0, 2**62) if lines else None
        if lines and b[name] is None:
            errs.append(f"{name}= malformed/duplicate on summary line")
    for a, z in (("la_hits", "la_prefetched"), ("la_wasted", "la_prefetched")):
        if b[a] is not None and b[z] is not None and b[a] > b[z]:
            errs.append(f"{a} {b[a]} > {z} {b[z]}")

    hr_vals = []
    for ln in (ln for ln in nc_lines if re.search(r"(?:^|\s)hit_rate=", ln)):
        m = re.findall(r"(?:^|\s)hit_rate=([0-9]+(?:\.[0-9]+)?)%?(?=\s|$)", ln)
        hr_vals.append(float(m[0]) if len(m) == 1 and len(re.findall(r"(?:^|\s)hit_rate=", ln)) == 1 else None)
    b["hit_rate"] = hr_vals[-1] if hr_vals else None
    if b["hit_rate"] is not None and not (0.0 <= b["hit_rate"] <= 100.0):
        b["hit_rate"] = None
        errs.append("hit_rate out of [0,100]")
    pcie_lines = [ln for ln in summary_pool if re.search(r"(?:^|\s)pcie_h2d_MiB=", ln)]
    b["pcie_h2d_MiB"] = _strict_float(pcie_lines[-1], "pcie_h2d_MiB") if pcie_lines else None
    if b["pcie_h2d_MiB"] is not None and b["pcie_h2d_MiB"] < 0.0:
        b["pcie_h2d_MiB"] = None
        errs.append("pcie_h2d_MiB negative")
    return b, errs


def parse_decode(pre_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    lines = RE_DECODE_ANY.findall(pre_text)
    if len(lines) != 1:
        return None, [f"expected 1 DECODE line in pre-TEXT stdout, found {len(lines)}"]
    ln = lines[0]
    ms = list(RE_DECODE.finditer(ln))
    if len(ms) != 1:
        return None, ["DECODE line malformed"]
    errs: list[str] = []
    n, dec_ms, tok_s = int(ms[0].group(1)), float(ms[0].group(2)), float(ms[0].group(3))
    grabs = []
    for rx, raw_rx, label in ((RE_STEPS, RE_STEPS_RAW, "steps="), (RE_TPS, RE_TPS_RAW, "tok/step="),
                              (RE_ACCEPT, RE_ACCEPT_RAW, "accept=")):
        r, v = list(raw_rx.finditer(ln)), list(rx.finditer(ln))
        if len(r) != 1 or len(v) != 1 or len(r) != len(v):
            errs.append(f"DECODE {label} missing/malformed/duplicate")
        grabs.append(v[0] if len(v) == 1 and len(r) == 1 else None)
    if errs or any(g is None for g in grabs):
        return None, errs
    steps, tps = int(grabs[0].group(1)), float(grabs[1].group(1))
    acc_a, acc_b = int(grabs[2].group(1)), int(grabs[2].group(2))
    if not (dec_ms > 0 and tok_s > 0 and steps >= 1 and n >= 2):
        errs.append(f"DECODE non-positive n/ms/tok_s/steps: n={n} ms={dec_ms} tok/s={tok_s} steps={steps}")
    if acc_a > acc_b or acc_b <= 0:
        errs.append(f"DECODE invalid accept={acc_a}/{acc_b}")
    if not errs and abs(tps - (n - 1) / steps) > 0.011:
        errs.append(f"tok/step {tps} != (n-1)/steps {(n - 1) / steps:.4f}")
    if not errs and abs(tok_s - (n - 1) * 1000.0 / dec_ms) > 0.05:
        errs.append(f"tok/s {tok_s} != (n-1)*1000/ms {(n - 1) * 1000.0 / dec_ms:.4f}")
    if errs:
        return None, errs
    return {"n": n, "ms": dec_ms, "tok_s": tok_s, "ms_step": dec_ms / steps, "steps": steps,
            "tok_per_step": tps, "accept_a": acc_a, "accept_b": acc_b, "accept_pct": 100.0 * acc_a / acc_b}, errs


def parse_engine_output(stdout: str, stderr: str) -> dict[str, Any]:
    tm = RE_TEXT_START.search(stdout)
    pre_text = stdout[:tm.start()] if tm else stdout
    banner, banner_errs = parse_banner(stderr, stdout)
    dec, dec_errs = parse_decode(pre_text)
    raw_lines, tok_ms = RE_TOKENS_RAW.findall(pre_text), RE_TOKENS.findall(pre_text)
    t_errs: list[str] = []
    tokens, sha = None, None
    if len(raw_lines) != 1 or len(tok_ms) != 1 or len(raw_lines) != len(tok_ms):
        t_errs.append(f"expected 1 TOKENS line in pre-TEXT stdout, found raw={len(raw_lines)}")
    else:
        tokens = [int(x) for x in tok_ms[0].split(",")]
        sha = sha256_tokens_line(raw_lines[0])
        if sha != sha256_tokens(tokens):
            t_errs.append("TOKENS line SHA disagrees with canonical token CSV SHA")
    ctx_vals = [int(m.group(1)) for lm in RE_LOADED_LINE.finditer(stderr + "\n" + pre_text) for m in RE_LOADED_CTX.finditer(lm.group(0))]
    if not ctx_vals or any(v != DEFAULT_CTX for v in ctx_vals):
        t_errs.append(f"Loaded ctx values {ctx_vals} != {DEFAULT_CTX}")
    if banner.get("lookahead") == 0:  # lookahead-off processes may omit lookahead counters
        for k in ("la_prefetched", "la_hits", "la_wasted"):
            if banner.get(k) is None:
                banner[k] = 0
    metrics = None if dec is None else {
        "tok_s": dec["tok_s"], "ms_step": dec["ms_step"], "tok_per_step": dec["tok_per_step"],
        "accept_pct": dec["accept_pct"], "hit_rate_pct": banner["hit_rate"], "pcie_h2d_MiB": banner["pcie_h2d_MiB"],
        "la_prefetched": banner["la_prefetched"], "la_hits": banner["la_hits"], "la_wasted": banner["la_wasted"],
    }
    return {"errors": banner_errs + dec_errs + t_errs, "banner": banner, "decode": dec, "metrics": metrics,
            "tokens_count": len(tokens) if tokens is not None else None, "tokens_sha256": sha,
            "loaded_ctx": ctx_vals[-1] if ctx_vals else None}


def _flag_values(cmd: Any, flag: str) -> list[str]:
    if not isinstance(cmd, list) or not all(isinstance(x, str) for x in cmd):
        return []
    return [cmd[i + 1] for i, tok in enumerate(cmd[:-1]) if tok == flag]


def banner_expected_errors(b: dict[str, Any], exp: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if b.get("lookahead") != exp["lookahead"]:
        errs.append(f"banner lookahead={b.get('lookahead')!r} != expected {exp['lookahead']}")
    want_k = exp.get("lookahead_k")
    if want_k is not None and b.get("lookahead_k") not in (want_k if isinstance(want_k, tuple) else (want_k,)):
        errs.append(f"banner lookahead_k={b.get('lookahead_k')!r} not in {want_k}")
    want_tau = exp.get("mtp_conf_tau")
    if want_tau is not None and (b.get("mtp_conf_tau") is None or abs(b["mtp_conf_tau"] - want_tau) > 1e-6):
        errs.append(f"banner mtp_conf_tau={b.get('mtp_conf_tau')!r} != expected {want_tau}")
    return errs


def verify_record(rec: dict[str, Any], *, arm_spec: dict[str, Any], prompt_id: str, gen: int,
                  model: str, draft: str) -> tuple[list[str], bool]:
    """Pure fail-closed re-verification from raw stdout/stderr/cmd/env. Returns (errors, sha_ok)."""
    errs: list[str] = []
    if rec.get("returncode") != 0 or type(rec.get("returncode")) is not int:
        errs.append(f"returncode={rec.get('returncode')!r} != 0")
    if rec.get("timed_out") is not False:
        errs.append(f"timed_out={rec.get('timed_out')!r} is not False")
    if type(rec.get("new_gpu_faults")) is not int or rec["new_gpu_faults"] != 0:
        errs.append(f"new_gpu_faults={rec.get('new_gpu_faults')!r} != 0")
    if prompt_id not in PROMPTS:
        errs.append(f"unknown prompt_id {prompt_id!r}")
    want_flags = {"--model": model, "--draft": draft, "--card": "0", "--ctx": str(DEFAULT_CTX), "--kv": DEFAULT_KV,
                  "--mode": DEFAULT_MODE, "--spec": str(DEFAULT_SPEC), "--gen": str(gen)}
    if prompt_id in PROMPTS:
        want_flags["--prompt"] = PROMPTS[prompt_id]
    for flag, want in want_flags.items():
        if _flag_values(rec.get("cmd"), flag) != [want]:
            errs.append(f"cmd {flag} values {_flag_values(rec.get('cmd'), flag)} != [{want!r}]")

    env_s = rec.get("env_summary") or {}
    want_env = {**PINNED_ENV, **arm_spec["env"], "ONEAPI_DEVICE_SELECTOR": f"level_zero:{CARD}", LOOKAHEAD_ENV: str(arm_spec["expect"]["lookahead"])}
    for k, v in want_env.items():
        if env_s.get(k) != v:
            errs.append(f"env {k}={env_s.get(k)!r} != {v!r}")

    parsed = parse_engine_output(rec.get("stdout", ""), rec.get("stderr", ""))
    errs.extend(f"parse: {e}" for e in parsed["errors"])
    errs.extend(banner_expected_errors(parsed["banner"], arm_spec["expect"]))
    dec = parsed["decode"]
    if dec is not None and parsed["tokens_count"] is not None and dec["n"] != parsed["tokens_count"]:
        errs.append(f"DECODE n={dec['n']} != tokens_count={parsed['tokens_count']}")
    if parsed["tokens_count"] != gen:
        errs.append(f"tokens_count={parsed['tokens_count']} != gen={gen}")
    want_sha, got_sha = expected_sha(prompt_id, gen), parsed["tokens_sha256"]
    sha_ok = got_sha is not None and parsed["tokens_count"] == gen and (want_sha is None or got_sha == want_sha)
    if want_sha is not None and got_sha != want_sha:
        errs.append(f"TOKENS SHA {got_sha!r} != known {want_sha}")
    if rec.get("sha_ok") != sha_ok or rec.get("tokens_sha256") != got_sha:
        errs.append("stored sha_ok / tokens_sha256 disagrees with raw re-parse")
    return errs, bool(sha_ok)


# ---- Live campaign --------------------------------------------------------------------------------------------------


def run_subprocess(cmd: list[str], env: dict[str, str], timeout_s: int) -> tuple[int | None, bool, str, str, float]:
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _ACTIVE_PROCS.add(p)
    timed_out = False
    try:
        out, err = p.communicate(timeout=timeout_s)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        terminate_leader(p, grace_s=20.0)
        out, err = p.communicate()
        rc = p.returncode
    finally:
        _ACTIVE_PROCS.discard(p)
    return rc, timed_out, out or "", err or "", time.monotonic() - t0


def print_summary_table(
    runs: list[dict[str, Any]],
    total_faults: int | None,
    final_pass: bool,
    *,
    observed_faults: int | None = None,
    measured_windows: int | None = None,
    expected_windows: int | None = None,
    campaign_status: str | None = None,
) -> None:
    print("\t".join(("arm", "prompt", "tok/s", "ms/step", "tok/step", "accept%", "hit_rate%", "pcie_h2d_MiB",
                     "la_prefetched", "la_hits", "la_wasted", "sha_ok", "new_gpu_faults")))
    for r in runs:
        m = r.get("metrics") or {}
        f = lambda k: f"{m[k]:.2f}" if is_finite(m.get(k)) else "NA"
        print("\t".join([str(r.get("arm_label")), str(r.get("prompt_id")), f("tok_s"), f("ms_step"), f("tok_per_step"),
                         f("accept_pct"), f("hit_rate_pct"), f("pcie_h2d_MiB"), str(m.get("la_prefetched")),
                         str(m.get("la_hits")), str(m.get("la_wasted")), str(r.get("sha_ok")), str(r.get("new_gpu_faults"))]))
    total_str = "null" if total_faults is None else str(total_faults)
    print(f"TOTAL_NEW_GPU_FAULTS={total_str}")
    if measured_windows is not None and expected_windows is not None:
        obs_str = "null" if observed_faults is None else str(observed_faults)
        status_str = campaign_status or ("complete" if measured_windows == expected_windows else "incomplete")
        print(f"FAULT_COVERAGE={measured_windows}/{expected_windows} OBSERVED_MIN_GPU_FAULTS={obs_str} CAMPAIGN_STATUS={status_str}")
    print(f"FINAL_PASS={1 if final_pass else 0}")


def run_campaign(
    args: argparse.Namespace,
    *,
    journal_reader: Any = None,
    proc_runner: Any = None,
    preflight_fn: Any = None,
    env_loader: Any = None,
    install_signals: bool = True,
) -> int:
    if install_signals:
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
    prompt_ids = list(dict.fromkeys(p.strip() for p in args.prompts.split(",") if p.strip()))
    if not prompt_ids or any(p not in PROMPTS for p in prompt_ids):
        raise SystemExit(f"--prompts must be non-empty ids from {sorted(PROMPTS)}, got {args.prompts!r}")
    if args.gen < 2 or args.reps < 1 or args.timeout < 60:
        raise SystemExit("require --gen >= 2, --reps >= 1 and --timeout >= 60")
    arms = build_arm_plan(args)
    bin_path = args.bin or (DEFAULT_BIN if Path(DEFAULT_BIN).is_file() else FALLBACK_BIN)
    _read_journal = journal_reader or read_kernel_journal
    _run_proc = proc_runner or run_subprocess
    _preflight = preflight_fn or preflight
    _load_env = env_loader or source_oneapi_env
    base_env, oneapi_note = _load_env(args.setvars, args.no_source_oneapi)
    pf = _preflight()
    expected_windows = args.reps * len(prompt_ids) * len(arms)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "created_utc": utc_now(), "arm": args.arm, "bin": bin_path, "model": args.model, "draft": args.draft,
        "ctx": DEFAULT_CTX, "spec": DEFAULT_SPEC, "kv": DEFAULT_KV, "mode": DEFAULT_MODE, "gen": args.gen,
        "lookahead_k": args.lookahead_k, "prompts": prompt_ids, "oneapi_note": oneapi_note, "preflight": pf,
        "timeout_s": args.timeout, "runs": [],
        "expected_windows": expected_windows,
        "completed_windows": 0,
        "measured_fault_windows": 0,
        "fault_log_unavailable": False,
        "observed_new_gpu_faults": 0,
        "TOTAL_NEW_GPU_FAULTS": None,
        "campaign_status": "in_progress",
        "final_pass": False,
    }

    def _compute_aggregate_faults(observed: int, measured: int, unavailable: bool) -> int | None:
        if unavailable:
            return None
        if observed > 0:
            return observed
        return 0 if measured == expected_windows else None

    def save() -> None:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        os.replace(tmp_p, out_p)

    observed_faults, measured_windows, fault_log_unavailable, aborted = 0, 0, False, False
    for rep in range(args.reps):
        for pid in prompt_ids:
            for arm_spec in arms:
                if aborted:
                    break
                env = child_env(base_env, arm_spec)
                cmd = build_engine_cmd(bin_path, model=args.model, draft=args.draft, prompt_text=PROMPTS[pid], gen=args.gen)
                j_b, err_b = _read_journal()
                if j_b is None:
                    fault_log_unavailable = True
                    receipt["fault_log_unavailable"] = True
                    receipt["abort_reason"], aborted = f"kernel journal unavailable before run: {err_b}", True
                    receipt["observed_new_gpu_faults"] = observed_faults
                    receipt["measured_fault_windows"] = measured_windows
                    receipt["completed_windows"] = len(receipt["runs"])
                    receipt["TOTAL_NEW_GPU_FAULTS"] = _compute_aggregate_faults(observed_faults, measured_windows, fault_log_unavailable)
                    receipt["campaign_status"] = "aborted_fault_log_unavailable"
                    save()
                    break
                rc, timed_out, out, err, wall_s = _run_proc(cmd, env, args.timeout)
                j_a, err_a = _read_journal()
                delta = counter_delta_count(fault_counter(j_b), fault_counter(j_a))
                if delta is None:
                    fault_log_unavailable = True
                    receipt["fault_log_unavailable"] = True
                    receipt["abort_reason"], aborted = f"kernel journal unavailable after run: {err_a}", True
                else:
                    measured_windows += 1
                    observed_faults += delta
                    if delta > 0:
                        receipt["abort_reason"], aborted = f"{delta} new GPU faults detected during run", True
                if timed_out or rc != 0:
                    receipt["abort_reason"], aborted = f"run failed rc={rc} timed_out={timed_out}", True

                parsed = parse_engine_output(out, err)
                env_s = {k: v for k, v in env.items() if k in PINNED_ENV or k == "ONEAPI_DEVICE_SELECTOR" or k in arm_spec["env"] or k == LOOKAHEAD_ENV}
                want_sha = expected_sha(pid, args.gen)
                rec: dict[str, Any] = {
                    "arm_label": arm_spec["label"], "rep": rep, "prompt_id": pid, "gen": args.gen, "cmd": cmd, "env_summary": env_s,
                    "returncode": rc, "timed_out": timed_out, "wall_s": round(wall_s, 3), "new_gpu_faults": delta,
                    "tokens_sha256": parsed["tokens_sha256"], "tokens_count": parsed["tokens_count"],
                    "metrics": parsed["metrics"], "decode": parsed["decode"], "banner": parsed["banner"],
                    "stdout": out, "stderr": err,
                }
                rec["sha_ok"] = (rec["tokens_sha256"] is not None and rec["tokens_count"] == args.gen
                                 and (want_sha is None or rec["tokens_sha256"] == want_sha))
                verrs, rec["sha_ok"] = verify_record(rec, arm_spec=arm_spec, prompt_id=pid, gen=args.gen,
                                                     model=args.model, draft=args.draft)
                rec["verify_errors"] = verrs
                receipt["runs"].append(rec)
                receipt["completed_windows"] = len(receipt["runs"])
                receipt["measured_fault_windows"] = measured_windows
                receipt["observed_new_gpu_faults"] = observed_faults
                receipt["TOTAL_NEW_GPU_FAULTS"] = _compute_aggregate_faults(observed_faults, measured_windows, fault_log_unavailable)
                save()
                print(f"[nc9] {arm_spec['label']} {pid} rep={rep} tok/s={(rec['metrics'] or {}).get('tok_s')} "
                      f"sha_ok={rec['sha_ok']} faults={delta} verrs={len(verrs)}", flush=True)

    parity_errs = [f"{pid}: cross-arm SHAs diverge" for pid in prompt_ids
                   if len({r["tokens_sha256"] for r in receipt["runs"] if r["prompt_id"] == pid and r["tokens_sha256"]}) > 1]
    receipt["cross_arm_parity_errors"] = parity_errs
    receipt["completed_windows"] = len(receipt["runs"])
    receipt["measured_fault_windows"] = measured_windows
    receipt["observed_new_gpu_faults"] = observed_faults
    receipt["TOTAL_NEW_GPU_FAULTS"] = _compute_aggregate_faults(observed_faults, measured_windows, fault_log_unavailable)
    receipt["final_pass"] = (not aborted and not fault_log_unavailable and not parity_errs
                             and measured_windows == expected_windows and len(receipt["runs"]) == expected_windows
                             and all(not r["verify_errors"] and r["sha_ok"] for r in receipt["runs"])
                             and receipt["TOTAL_NEW_GPU_FAULTS"] == 0)
    if receipt["final_pass"]:
        receipt["campaign_status"] = "complete"
    elif fault_log_unavailable:
        receipt["campaign_status"] = "aborted_fault_log_unavailable"
    elif aborted:
        receipt["campaign_status"] = "aborted"
    else:
        receipt["campaign_status"] = "failed_verification"
    save()
    print_summary_table(
        receipt["runs"],
        receipt["TOTAL_NEW_GPU_FAULTS"],
        receipt["final_pass"],
        observed_faults=receipt["observed_new_gpu_faults"],
        measured_windows=measured_windows,
        expected_windows=expected_windows,
        campaign_status=receipt["campaign_status"],
    )
    return 0 if receipt["final_pass"] else 1


# ---- Offline self-test ----------------------------------------------------------------------------------------------

REAL_CARD_LINE = (
    "[nemochonk] card 0: 29.39 GiB on the card, 44.62 GiB of MXFP4 experts in host RAM, staging 2 x 30 experts (191 MiB), "
    "kv=f16 xetile16=1 prefetch=1 direct_dma=1 cache_slots=7116 mtp=3 hnorm_post=1 q8_fast=1 shadow=2 gdp_fuse=1 "
    "ram_interleave=0 async_h2d=1 l0_h2d=1 q8_fuse=1 batched_argmax=1 down_retile=0 hc_fuse=1 fast_route=1 q8_v2=1 "
    "gdp_v2=1 hc_v2=1 h2d_pipelined=1 ram_integrity=1 ram_verify_h2d=0 lookahead=1 lookahead_k=4 mtp_conf_tau=0.00"
)
REAL_SUMMARY_LINE = ("[nemochonk] expert cache: slots=7116 resident=5475 hits=31085 misses=5475 evictions=0 overflow=0 "
                     "hit_rate=85.02% pcie_h2d_MiB=17451.6 la_prefetched=4200 la_hits=3100 la_wasted=1100")


def _synth_io(bline: str = REAL_CARD_LINE, summary: str = REAL_SUMMARY_LINE, prewarm: str = "ram",
              tok_line: str = REAL_GOLDEN_TOKENS_LINE) -> tuple[str, str]:
    n = len(tok_line.split()[1].split(","))
    steps, dec_ms = 48 if n == 128 else max(1, (n - 1) // 3), (n - 1) * 1000.0 / 62.09
    tps, tok_s = (n - 1) / steps, 62.09
    stdout = (f"DECODE  {n} tok in {dec_ms:.2f} ms ({tok_s:.2f} tok/s) [kv=f16, tp=1, slots=1, nemochonk-mtp=3, "
              f"steps={steps}, tok/step={tps:.2f}, accept={n//2}/{n-1} (50.0%), mode=lossless]\n{tok_line}\nTEXT  sample\n")
    stderr = ("[arcane] card=0 name=Intel(R) Arc(TM) Pro B70 Graphics pci_bdf=0000:43:00.0\n"
              "[nemochonk] ram_integrity: experts=14336 ok=1\n" + bline + "\n"
              f"[nemochonk] expert cache: 22682 MiB, advise=1 prewarm={prewarm}\n"
              "[b70_engine] Loaded NemoChonk (arch=nemochonk) on card(s) 0 | ctx=4096 slots=1 kv=f16 mode=lossless mtp=3 | 272.9s\n"
              f"{summary}\n")
    return stdout, stderr


def run_self_tests() -> int:
    checks, fails = 0, []

    def check(cond: bool, what: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            fails.append(what)

    arms = build_arm_plan(argparse.Namespace(arm="lookahead-ab", lookahead_k=4, taus="0.0,1.8,2.2"))
    env = child_env({"PATH": "/bin", LOOKAHEAD_ENV: "0", "B70_NEMOCHONK_X": "1"}, arms[1])
    check("B70_NEMOCHONK_X" not in env and env[LOOKAHEAD_ENV] == "1" and env[LOOKAHEAD_K_ENV] == "4"
          and env[PREWARM_ENV] == "ram" and env[PROF_ENV] == "0" and env[RAM_INTEGRITY_ENV] == "1"
          and env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:0", "child_env pins & strips ambient")

    p = parse_engine_output(*_synth_io())
    b = p["banner"]
    check(not p["errors"] and b["lookahead"] == 1 and b["lookahead_k"] == 4 and b["mtp_conf_tau"] == 0.0, f"banner flags: {p['errors']}")
    check((b["la_prefetched"], b["la_hits"], b["la_wasted"]) == (4200, 3100, 1100), "la counters")
    check(abs(b["hit_rate"] - 85.02) < 1e-9 and abs(b["pcie_h2d_MiB"] - 17451.6) < 1e-6, "hit_rate/pcie_h2d_MiB")

    alt_bline = REAL_CARD_LINE.replace(" lookahead=1 lookahead_k=4 mtp_conf_tau=0.00", "")
    out2, err2 = _synth_io(bline=alt_bline)
    p_alt = parse_engine_output(out2, err2 + "[nemochonk] lookahead: lookahead=0 lookahead_k=0 mtp_conf_tau=1.8 la_prefetched=0 la_hits=0 la_wasted=0\n")
    check(not p_alt["errors"] and p_alt["banner"]["lookahead"] == 0 and abs(p_alt["banner"]["mtp_conf_tau"] - 1.8) < 1e-9, "alt banner placement")

    check(sha256_tokens_line(REAL_GOLDEN_TOKENS_LINE) == GOLDEN_SHAS_128[GOLDEN_PROMPT_ID], "golden 128 line SHA")
    check(sha256_tokens([1, 2, 3]) == sha256_tokens_line("TOKENS 1,2,3"), "canonical SHA helper")
    check(expected_sha(GOLDEN_PROMPT_ID, 32) == GOLDEN_FRANCE_SHA32 and expected_sha("ood_code", 32) is None, "gen=32 SHA selection")

    j0 = ["normal boot", "old page fault logged earlier"]
    check(counter_delta_count(fault_counter(j0), fault_counter(j0 + ["xe: Fault response: -EFAULT"])) == 1
          and counter_delta_count(fault_counter(j0), fault_counter(j0)) == 0
          and counter_delta_count(None, fault_counter(j0)) is None, "journal fault multiset delta")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        sysm = root / "sys"; sysm.mkdir()
        for bn in range(50, 60):
            d = sysm / f"memory{bn}"; d.mkdir()
            (d / "state").write_text("offline\n" if bn in REQUIRED_OFFLINE_BLOCKS else "online\n")
        mi = root / "meminfo"; mi.write_text("MemAvailable: 100000000 kB\n")
        pr = root / "proc"; (pr / "4242").mkdir(parents=True)
        pf_ok = preflight(sysm, mi, pr)
        check(pf_ok["offline_blocks"] == REQUIRED_OFFLINE_BLOCKS, "preflight clean fake tree")
        for cmdline, reason in ((b"/x/b70_engine\x00--card\x000\x00", "card 0 busy"), (b"/x/b70_engine\x00", "default card busy")):
            (pr / "4242" / "cmdline").write_bytes(cmdline)
            try:
                preflight(sysm, mi, pr)
                check(False, f"preflight must reject {reason}")
            except RuntimeError:
                check(True, f"preflight rejects {reason}")
        (pr / "4242" / "cmdline").write_bytes(b"/x/b70_engine\x00--card\x003\x00")
        check(preflight(sysm, mi, pr)["card0_busy_pids"] == [], "card 3 engine allowed")
        mi.write_text("MemAvailable: 80000000 kB\n")
        try:
            preflight(sysm, mi, pr)
            check(False, "low MemAvailable must reject")
        except RuntimeError:
            check(True, "low MemAvailable rejected")

    out, err = _synth_io()
    la1 = arms[1]
    cmd = build_engine_cmd("/fake/b70_engine", model=DEFAULT_MODEL, draft=DEFAULT_DRAFT, prompt_text=PROMPTS[GOLDEN_PROMPT_ID], gen=128)
    base_rec = {"returncode": 0, "timed_out": False, "new_gpu_faults": 0, "cmd": cmd,
                "env_summary": {**PINNED_ENV, **la1["env"], "ONEAPI_DEVICE_SELECTOR": "level_zero:0"},
                "stdout": out, "stderr": err, "tokens_sha256": GOLDEN_SHAS_128[GOLDEN_PROMPT_ID],
                "tokens_count": 128, "sha_ok": True}
    verrs, sha_ok = verify_record(base_rec, arm_spec=la1, prompt_id=GOLDEN_PROMPT_ID, gen=128, model=DEFAULT_MODEL, draft=DEFAULT_DRAFT)
    check(not verrs and sha_ok, f"clean record verifies: {verrs}")

    def mut_sha(r: dict[str, Any]) -> None:
        toks = REAL_GOLDEN_TOKENS_LINE.split()[1].split(",")
        toks[5] = str(int(toks[5]) + 1)
        r["stdout"] = r["stdout"].replace(REAL_GOLDEN_TOKENS_LINE, "TOKENS " + ",".join(toks))
        r["tokens_sha256"] = parse_engine_output(r["stdout"], r["stderr"])["tokens_sha256"]

    s_rep = lambda a, b_: (lambda r: r.update(stderr=r["stderr"].replace(a, b_)))
    o_rep = lambda a, b_: (lambda r: r.update(stdout=r["stdout"].replace(a, b_)))
    e_set = lambda k, v: (lambda r: r["env_summary"].__setitem__(k, v))
    mutations = [
        ("sha mismatch", mut_sha), ("lookahead flag", s_rep("lookahead=1", "lookahead=0")),
        ("lookahead_k", s_rep("lookahead_k=4", "lookahead_k=3")), ("mtp_conf_tau", s_rep("mtp_conf_tau=0.00", "mtp_conf_tau=1.80")),
        ("prewarm=0", s_rep("prewarm=ram", "prewarm=0")), ("ram_integrity=0", s_rep("ram_integrity=1", "ram_integrity=0")),
        ("ram ok=0", s_rep("ok=1", "ok=0")), ("la_hits>prefetched", s_rep("la_hits=3100", "la_hits=99999")),
        ("steps mismatch", o_rep("steps=48", "steps=47")), ("ctx mismatch", s_rep("ctx=4096", "ctx=8192")),
        ("card=1 cmd", lambda r: r["cmd"].__setitem__(r["cmd"].index("--card") + 1, "1")),
        ("env PREWARM=0", e_set(PREWARM_ENV, "0")), ("env LOOKAHEAD=0", e_set(LOOKAHEAD_ENV, "0")),
        ("new_gpu_faults=1", lambda r: r.update(new_gpu_faults=1)), ("new_gpu_faults=None", lambda r: r.update(new_gpu_faults=None)),
        ("timed_out", lambda r: r.update(timed_out=True)), ("rc=1", lambda r: r.update(returncode=1)),
        ("sha_ok tamper", lambda r: r.update(sha_ok=False)),
    ]
    for name, fn in mutations:
        r = json.loads(json.dumps(base_rec))
        fn(r)
        e, ok = verify_record(r, arm_spec=la1, prompt_id=GOLDEN_PROMPT_ID, gen=128, model=DEFAULT_MODEL, draft=DEFAULT_DRAFT)
        check(bool(e) and (not ok if name == "sha mismatch" else True), f"mutation rejected: {name} (errs={e})")

    # gen=32 golden record passes exact known c5ed0c68... SHA & count gates on la0 arm.
    line32 = "TOKENS " + ",".join(REAL_GOLDEN_TOKENS_LINE.split()[1].split(",")[:32])
    la0 = arms[0]
    bline0 = REAL_CARD_LINE.replace("lookahead=1", "lookahead=0")
    summary0 = REAL_SUMMARY_LINE.replace("la_prefetched=4200 la_hits=3100 la_wasted=1100", "la_prefetched=0 la_hits=0 la_wasted=0")
    out32, err32 = _synth_io(bline=bline0, summary=summary0, tok_line=line32)
    r32 = {**base_rec, "stdout": out32, "stderr": err32,
           "env_summary": {**PINNED_ENV, **la0["env"], "ONEAPI_DEVICE_SELECTOR": "level_zero:0"},
           "cmd": build_engine_cmd("/fake/b70_engine", model=DEFAULT_MODEL, draft=DEFAULT_DRAFT, prompt_text=PROMPTS[GOLDEN_PROMPT_ID], gen=32)}
    r32["tokens_sha256"] = sha256_tokens_line(line32)
    r32["tokens_count"] = 32
    r32["sha_ok"] = r32["tokens_sha256"] == GOLDEN_FRANCE_SHA32
    e32, ok32 = verify_record(r32, arm_spec=la0, prompt_id=GOLDEN_PROMPT_ID, gen=32, model=DEFAULT_MODEL, draft=DEFAULT_DRAFT)
    check(ok32 and not e32, f"gen=32 golden SHA verifies when known (or cross-arm only if synthetic): {e32}")

    tau_arms = build_arm_plan(argparse.Namespace(arm="tau-sweep", lookahead_k=4, taus="0.0,1.8,2.2"))
    check([a["expect"]["mtp_conf_tau"] for a in tau_arms] == [0.0, 1.8, 2.2]
          and all(a["env"][LOOKAHEAD_ENV] == "0" for a in tau_arms), "tau-sweep plan")

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_summary_table([{"arm_label": "la1", "prompt_id": GOLDEN_PROMPT_ID, "metrics": p["metrics"],
                              "sha_ok": True, "new_gpu_faults": 0}], 0, True)
    check("tok/s" in buf.getvalue() and "la_wasted" in buf.getvalue() and "TOTAL_NEW_GPU_FAULTS=0" in buf.getvalue(), "summary table")

    # ---- #778 aggregate fault-coverage semantics (injected journal & fake proc, no real GPU/journalctl) ----
    with tempfile.TemporaryDirectory(prefix="nc9_778_") as td:
        def _run_fake_campaign(name: str, journal_seq: list[tuple[str | None, str | None]],
                               proc_fn: Any = None, reps: int = 1) -> tuple[int, dict[str, Any], str]:
            it = iter(journal_seq)
            def _jreader():
                return next(it)
            def _default_proc(cmd, env, timeout):
                if env.get(LOOKAHEAD_ENV) == "1":
                    out_s, err_s = _synth_io()
                else:
                    out_s, err_s = _synth_io(
                        bline=REAL_CARD_LINE.replace("lookahead=1", "lookahead=0"),
                        summary=REAL_SUMMARY_LINE.replace("la_prefetched=4200 la_hits=3100 la_wasted=1100",
                                                          "la_prefetched=0 la_hits=0 la_wasted=0"),
                    )
                return 0, False, out_s, err_s, 1.0
            out_path = Path(td) / f"{name}.json"
            ns = argparse.Namespace(
                arm="lookahead-ab", bin="/fake/b70_engine", out=str(out_path),
                prompts=GOLDEN_PROMPT_ID, gen=128, lookahead_k=4, taus="0.0", reps=reps,
                timeout=60, model=DEFAULT_MODEL, draft=DEFAULT_DRAFT, setvars=None, no_source_oneapi=True,
            )
            cap = io.StringIO()
            with contextlib.redirect_stdout(cap):
                rc = run_campaign(
                    ns,
                    journal_reader=_jreader,
                    proc_runner=proc_fn or _default_proc,
                    preflight_fn=lambda: {"fake": True},
                    env_loader=lambda _s, _n: ({"PATH": "/bin"}, "fake"),
                    install_signals=False,
                )
            return rc, json.loads(out_path.read_text(encoding="utf-8")), cap.getvalue()

        # 1) First before-read unavailable -> 0 runs, TOTAL_NEW_GPU_FAULTS is null (not 0), FINAL_PASS=0.
        rc1, j1, s1 = _run_fake_campaign("before_unavail", [(None, "permission denied")])
        check(rc1 == 1 and j1["TOTAL_NEW_GPU_FAULTS"] is None and j1["final_pass"] is False
              and j1["fault_log_unavailable"] is True and j1["completed_windows"] == 0
              and j1["measured_fault_windows"] == 0 and j1["expected_windows"] == 2
              and "TOTAL_NEW_GPU_FAULTS=null" in s1 and "TOTAL_NEW_GPU_FAULTS=0" not in s1
              and "FINAL_PASS=0" in s1, "778: first before unavailable -> null, no false zero")

        # 2) After-read unavailable -> run new_gpu_faults is null, aggregate is null, FINAL_PASS=0.
        rc2, j2, s2 = _run_fake_campaign("after_unavail", [([], None), (None, "journal died")])
        check(rc2 == 1 and len(j2["runs"]) == 1 and j2["runs"][0]["new_gpu_faults"] is None
              and j2["TOTAL_NEW_GPU_FAULTS"] is None and j2["measured_fault_windows"] == 0
              and j2["completed_windows"] == 1 and j2["expected_windows"] == 2
              and "TOTAL_NEW_GPU_FAULTS=null" in s2 and "FINAL_PASS=0" in s2,
              "778: after unavailable -> run null & aggregate null")

        # 3) Completed clean campaign (2/2 windows) -> TOTAL_NEW_GPU_FAULTS == 0, FINAL_PASS=1.
        rc3, j3, s3 = _run_fake_campaign("clean_complete", [([], None), ([], None), ([], None), ([], None)])
        check(rc3 == 0 and j3["TOTAL_NEW_GPU_FAULTS"] == 0 and j3["observed_new_gpu_faults"] == 0
              and j3["measured_fault_windows"] == 2 and j3["expected_windows"] == 2
              and j3["campaign_status"] == "complete"
              and "TOTAL_NEW_GPU_FAULTS=0" in s3 and "FINAL_PASS=1" in s3,
              "778: completed clean campaign stays exact zero")

        # 4) Actual positive delta on run 1 -> aborts with nonzero TOTAL_NEW_GPU_FAULTS=2, FINAL_PASS=0.
        fault_lines = [
            "xe 0000:43:00.0: [drm] *ERROR* GPU HANG detected",
            "xe 0000:43:00.0: [drm] *ERROR* page fault",
        ]
        rc4, j4, s4 = _run_fake_campaign("positive_fault", [([], None), (fault_lines, None)])
        check(rc4 == 1 and j4["TOTAL_NEW_GPU_FAULTS"] == 2 and j4["observed_new_gpu_faults"] == 2
              and j4["measured_fault_windows"] == 1 and j4["expected_windows"] == 2
              and j4["campaign_status"] == "aborted"
              and "TOTAL_NEW_GPU_FAULTS=2" in s4 and "FINAL_PASS=0" in s4,
              "778: positive fault delta preserved as nonzero on abort")

        # 5) Clean run 1 (delta=0) followed by unavailable journal on run 2 -> null aggregate, observed_min=0.
        rc5, j5, s5 = _run_fake_campaign("clean_then_unavail", [([], None), ([], None), (None, "no journal")])
        check(rc5 == 1 and j5["TOTAL_NEW_GPU_FAULTS"] is None and j5["observed_new_gpu_faults"] == 0
              and j5["measured_fault_windows"] == 1 and j5["completed_windows"] == 1
              and j5["expected_windows"] == 2 and j5["fault_log_unavailable"] is True
              and "TOTAL_NEW_GPU_FAULTS=null" in s5 and "FAULT_COVERAGE=1/2" in s5
              and "FINAL_PASS=0" in s5,
              "778: unavailable after prior clean window -> null aggregate + observed_min=0")

        # 6) Clean fault coverage on all windows (2/2) but verification fails -> TOTAL_NEW_GPU_FAULTS=0, FINAL_PASS=0.
        def _bad_sha_proc(cmd, env, timeout):
            out_s, err_s = _synth_io(tok_line="TOKENS " + ",".join(["42"] * 128))
            return 0, False, out_s, err_s, 1.0
        rc6, j6, s6 = _run_fake_campaign("verify_fail_clean_faults",
                                         [([], None), ([], None), ([], None), ([], None)],
                                         proc_fn=_bad_sha_proc)
        check(rc6 == 1 and j6["TOTAL_NEW_GPU_FAULTS"] == 0 and j6["measured_fault_windows"] == 2
              and j6["campaign_status"] == "failed_verification"
              and "TOTAL_NEW_GPU_FAULTS=0" in s6 and "FINAL_PASS=0" in s6,
              "778: verification failure kept separate from clean complete fault coverage")

    if fails:
        print(f"SELF-TEST FAIL ({len(fails)}/{checks}):")
        for f in fails:
            print("  FAIL:", f)
        return 1
    print(f"SELF-TEST PASS checks={checks}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true", help="pure-CPU tests (no GPU/journal/engine)")
    p.add_argument("--arm", choices=("lookahead-ab", "tau-sweep"), default="lookahead-ab")
    p.add_argument("--bin", default=None, help=f"b70_engine path (default {DEFAULT_BIN} or {FALLBACK_BIN})")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--prompts", default=",".join(PROMPTS), help="comma-separated prompt ids")
    p.add_argument("--gen", type=int, default=DEFAULT_GEN, help="tokens per run (default 128; 32 pins golden_france 32-token SHA)")
    p.add_argument("--lookahead-k", type=int, default=4)
    p.add_argument("--taus", default="0.0,1.8,2.2")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--timeout", type=int, default=RUN_TIMEOUT_S)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--draft", default=DEFAULT_DRAFT)
    p.add_argument("--setvars", default=None)
    p.add_argument("--no-source-oneapi", action="store_true")
    args = p.parse_args(argv)
    return run_self_tests() if args.self_test else run_campaign(args)


if __name__ == "__main__":
    sys.exit(main())
