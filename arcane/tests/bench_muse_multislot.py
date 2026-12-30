#!/usr/bin/env python3
"""Wave-2AN Muse Glimmer 1.5 multi-slot continuous batching benchmark & parity script.

Phase A scope: plain wide decode + slot-chunk prefill (NO drafter / MTP / DFlash).

Sections:
  wide       Fresh b70_engine --wide-bench <S> per (mode, S in --slots-list).
             Parses @@READY / @@CAP (when emitted on stdout; stock --wide-bench is
             non-serve so these are optional here), the stderr Loaded/VRAM/load
             banners, WIDE_PREFILL, WIDE_DECODE, WIDE_PARITY and SLOT0_TOKENS.
             Lossless S=2,4,8 must be bit-exact (EXACT PASS) vs single-slot
             reference; balanced records throughput and parity statistics.
             Computes aggregate tok/s speedup vs the S=1 baseline (with
             --s1-baseline or whenever S=1 is part of the run).
  server     universal_server.py on a free localhost port with --slots S
             (--server-slots, default 4,8), /health readiness, S concurrent
             OpenAI /v1/chat/completions requests with staggered prompt lengths
             via ThreadPoolExecutor, wall-time aggregate tok/s, TTFT, latency,
             HTTP 200 + non-empty coherent text checks, graceful teardown.
  hybrid128k S=8, ctx=131072, --kv q8_0, mode balanced (or --hybrid-mode),
             B70_MUSE_HYBRID_KV=1, B70_MUSE_HOST_EMBED=1, --wide-bench 8 with a
             short smoke decode (--hybrid-gen-tokens), clean-fit / VRAM / OOM /
             fault checks.

Section gating:
  --section all        runs wide; runs server only with --run-server-smoke;
                       runs hybrid128k only with --run-128k-hybrid-smoke.
  --section server     runs server smoke directly (flag not required).
  --section hybrid128k runs hybrid smoke directly (flag not required).
  --section wide       runs only wide.

Safety:
  - kernel journal (-k -b) fault deltas per arm -> total_new_gpu_faults == 0;
    first new GPU fault aborts all further launches and still writes receipts.
  - bounded timeouts everywhere (system `timeout --foreground` wrapper plus
    Python select()/pipe-EOF deadlines); never infinite readline() loops.
  - checks EOF and @@ERR on stdout; cleans child process groups on exit/error.
  - LD_LIBRARY_PATH (and any caller environment overrides) pass through untouched.

Only stdlib is used. Does not require arcane_probe or GPU imports at import time.
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import hashlib
import json
import math
import os
import re
import select
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_BINARY = str(HERE.parent / "build" / "b70_engine")
DEFAULT_MODEL = os.environ.get(
    "B70_MUSE_MODEL",
    "/mnt/fast-ai/llm-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
)
SERVER_SCRIPT = HERE.parent / "serve" / "universal_server.py"

FAULT = re.compile(
    r"Fault response|CAT error|engine reset|job timed out|GPU HANG|GPU coredump|GuC.*reset|"
    r"catastrophic error|Engine error|XE_EXEC_QUEUE|DRM_IOCTL|\bpage fault\b",
    re.I,
)
RE_OOM = re.compile(
    r"\boom\b|out of memory|insufficient vram|vram reserve|"
    r"need\s+\d+\s+mib\s+(?:on rank \d+|after reserve)|"
    r"raw q4_k fallback exceeds vram budget|cannot allocate memory",
    re.IGNORECASE,
)
RE_VRAM = re.compile(r"VRAM[=: ]+([0-9.]+)\s*GiB", re.IGNORECASE)
RE_LOAD_PHASES = re.compile(r"load phases:\s*(.+)")
RE_LOAD_TOTAL = re.compile(r"total=([0-9.]+)s")
RE_LOADED = re.compile(
    r"\[b70_engine\] Loaded .*?\(arch=([^,\s)]+).*?\| ctx=(\d+) slots=(\d+) kv=(\S+).*?\| "
    r"VRAM=([0-9.]+) GiB \| ([0-9.]+)s"
)
RE_WIDE_PREFILL = re.compile(
    r"WIDE_PREFILL\s+B=(\d+)\s+P=(\d+)\s+\((\d+)\s+tok\)\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+agg\s+tok/s\)"
)
RE_WIDE_DECODE = re.compile(
    r"WIDE_DECODE\s+B=(\d+)\s+gen=(\d+)\s+\((\d+)\s+tok\)\s+in\s+([0-9.]+)\s+ms\s*\|\s*"
    r"([0-9.]+)\s+agg\s+tok/s\s*\|\s*([0-9.]+)\s+tok/s/slot\s*\|\s*([0-9.]+)\s+ms/step\s*\[([^\]]*)\]"
)
RE_WIDE_PARITY = re.compile(
    r"WIDE_PARITY\s+slots=0\.\.(\d+)\s+steps=(\d+)/(\d+)\s*\|\s*"
    r"tokens=(\d+)/(\d+)\s*\(([0-9.]+)%\)\s*\|\s*exact_slots=(\d+)/(\d+)\s*\[([^\]]+)\]"
)
RE_PARITY_FIRST_DIFF = re.compile(
    r"WIDE_PARITY_FIRST_DIFF\s+slot=(-?\d+)\s+step=(-?\d+)\s+wide=(-?\d+)\s+ref=(-?\d+)"
)

EXACT_PARITY_SLOTS = (2, 4, 8)
S1_COMPARE_SLOTS = (4, 5, 8)

# Track every child we spawn so SIGINT/SIGTERM/exception/exit never leaves a GPU process behind.
_ACTIVE_PROCS: set[subprocess.Popen[Any]] = set()
_ACTIVE_LOCK = threading.Lock()


class GpuFaultError(RuntimeError):
    """Raised on a new kernel GPU fault; stops all subsequent GPU launches."""


def _register_proc(proc: subprocess.Popen[Any]) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_PROCS.add(proc)


def _unregister_proc(proc: subprocess.Popen[Any]) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_PROCS.discard(proc)


def _terminate_proc_group(proc: subprocess.Popen[Any] | None, grace_s: float = 10.0) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            # Signal the leader only first so universal_server.py can send "Q\n" and drain GPU queues cleanly.
            try:
                proc.terminate()
            except (ProcessLookupError, PermissionError, OSError):
                pass
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                    try:
                        proc.wait(timeout=10.0)
                    except subprocess.TimeoutExpired:
                        pass
        else:
            # Reap pipes even when the leader already exited.
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
    finally:
        _unregister_proc(proc)
        for stream in (proc.stdout, proc.stdin):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except OSError:
                pass


def _cleanup_all_procs() -> None:
    with _ACTIVE_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        _terminate_proc_group(proc, grace_s=5.0)


atexit.register(_cleanup_all_procs)


def normalize_kv(kv: str) -> str:
    v = kv.strip().lower()
    if v in ("f16", "fp16"):
        return "f16"
    if v in ("q8", "q8_0"):
        return "q8_0"
    return v


def parse_csv_ints(raw: str, name: str, min_val: int = 1) -> list[int]:
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            val = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid integer {part!r} in {name}") from exc
        if val < min_val:
            raise ValueError(f"{name} values must be >= {min_val} (got {val})")
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError(f"{name} must contain at least one integer")
    return out


def make_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    # os.environ.copy() preserves LD_LIBRARY_PATH and any caller-provided loader paths verbatim.
    env = os.environ.copy()
    env["ZE_ENABLE_PCI_ID_DEVICE_ORDER"] = "1"
    env["ZES_ENABLE_SYSMAN"] = "1"
    env["B70_PROF"] = "0"
    env["B70_HOST_CACHE"] = "0"
    env["B70_MUSE_FAST_LOAD"] = "1"
    if extra:
        env.update(extra)
    return env


def journal_cursor_safe() -> tuple[str | None, str | None]:
    try:
        r = subprocess.run(
            ["journalctl", "-k", "-b", "-o", "cat", "--no-pager", "-n", "1", "--show-cursor"],
            capture_output=True, text=True, timeout=15,
        )
        if r.returncode != 0:
            return None, (r.stderr or r.stdout or f"journalctl rc={r.returncode}").strip()[-400:]
        cursor = r.stdout.partition("-- cursor: ")[2].strip()
        if not cursor:
            return None, f"kernel journal cursor missing in {r.stdout[-200:]!r}"
        return cursor, None
    except Exception as exc:  # noqa: BLE001 - record journal unavailability explicitly
        return None, f"{type(exc).__name__}: {exc}"


def journal_faults_since(cursor: str | None) -> tuple[int, list[str]]:
    if not cursor:
        return 0, []
    r = subprocess.run(
        ["journalctl", "-k", "-b", "-o", "cat", "--no-pager", "--after-cursor=" + cursor],
        capture_output=True, text=True, timeout=20,
    )
    if r.returncode != 0:
        raise RuntimeError(f"journalctl read failed rc={r.returncode}: {r.stderr[-300:]}")
    hits = [line for line in r.stdout.splitlines() if FAULT.search(line)]
    return len(hits), hits


def parse_kv_fields_strict(text: str) -> tuple[dict[str, str], list[str]]:
    """Parse whitespace-delimited k=v tokens; record contradictory duplicate keys instead of last-wins."""
    out: dict[str, str] = {}
    conflicts: list[str] = []
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k in out:
                if out[k] != v:
                    conflicts.append(f"contradictory duplicate key {k!r}: {out[k]!r} vs {v!r}")
            else:
                out[k] = v
    return out, conflicts


def parse_kv_fields(text: str) -> dict[str, str]:
    out, conflicts = parse_kv_fields_strict(text)
    if conflicts:
        raise ValueError("; ".join(conflicts))
    return out


def _as_bool01(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip()
    if s in ("1", "true", "True"):
        return True
    if s in ("0", "false", "False"):
        return False
    return None


def _to_int(val: Any) -> int | None:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_strict_positive_int(val: str) -> int | None:
    s = val.strip()
    if not s or not s.isdigit():
        return None
    n = int(s)
    return n if n > 0 else None


def parse_bracket_fields_strict(raw: str) -> tuple[dict[str, str], list[str]]:
    return parse_kv_fields_strict(raw.replace(",", " "))


def parse_bracket_fields(raw: str) -> dict[str, str]:
    return parse_kv_fields(raw.replace(",", " "))


def parse_wide_stdout(lines: list[str]) -> dict[str, Any]:
    res: dict[str, Any] = {
        "ready_line": None,
        "ready_count": 0,
        "ready_conflicts": [],
        "cap_line": None,
        "cap_count": 0,
        "cap_conflicts": [],
        "ready": None,
        "cap": None,
        "wide_mask": None,
        "slot_chunk": None,
        "prefill_prompt_len": None,
        "prefill_tokens": None,
        "prefill_ms": None,
        "prefill_agg_tok_s": None,
        "batch_size": None,
        "gen_tokens_reported": None,
        "decode_tokens": None,
        "decode_ms": None,
        "agg_tok_s": None,
        "slot_tok_s": None,
        "ms_per_step": None,
        "decode_kv": None,
        "decode_tp": None,
        "decode_slots": None,
        "decode_ctx": None,
        "decode_mtp": None,
        "decode_kv_conflicts": [],
        "identity_malformed": [],
        "wide_decode_count": 0,
        "wide_decode_malformed": 0,
        "wide_parity_count": 0,
        "wide_parity_malformed": 0,
        "wide_parity_records": [],
        "parity": None,
        "parity_exact_pass": None,
        "parity_first_diff": None,
        "slot0_tokens": None,
        "engine_errors": [],
    }
    for line in lines:
        s = line.strip()
        if s.startswith("@@ERR"):
            res["engine_errors"].append(s)
        elif s.startswith("@@READY"):
            res["ready_count"] += 1
            r_fields, r_conflicts = parse_kv_fields_strict(s[len("@@READY"):])
            for c in r_conflicts:
                res["ready_conflicts"].append(f"@@READY #{res['ready_count']}: {c}")
            for int_field in ("slots", "ctx", "tp"):
                if int_field in r_fields and _parse_strict_positive_int(r_fields[int_field]) is None:
                    res["identity_malformed"].append(f"malformed READY {int_field}={r_fields[int_field]!r}")
            if "kv" in r_fields and not normalize_kv(r_fields["kv"]):
                res["identity_malformed"].append(f"malformed READY kv={r_fields['kv']!r}")
            if res["ready_line"] is None:
                res["ready_line"] = s
                res["ready"] = r_fields
            elif r_fields != res["ready"]:
                res["ready_conflicts"].append(
                    f"contradictory duplicate @@READY line #{res['ready_count']}: {s!r} != {res['ready_line']!r}"
                )
        elif s.startswith("@@CAP"):
            res["cap_count"] += 1
            cap, c_conflicts = parse_kv_fields_strict(s[len("@@CAP"):])
            for c in c_conflicts:
                res["cap_conflicts"].append(f"@@CAP #{res['cap_count']}: {c}")
            if res["cap_line"] is None:
                res["cap_line"] = s
                res["cap"] = cap
                res["wide_mask"] = _to_int(cap.get("wide_mask"))
                res["slot_chunk"] = _to_int(cap.get("slot_chunk"))
            elif cap != res["cap"]:
                res["cap_conflicts"].append(
                    f"contradictory duplicate @@CAP line #{res['cap_count']}: {s!r} != {res['cap_line']!r}"
                )
        elif s.startswith("WIDE_PREFILL"):
            m = RE_WIDE_PREFILL.search(s)
            if m:
                res["prefill_prompt_len"] = int(m.group(2))
                res["prefill_tokens"] = int(m.group(3))
                res["prefill_ms"] = float(m.group(4))
                res["prefill_agg_tok_s"] = float(m.group(5))
                if res["batch_size"] is None:
                    res["batch_size"] = int(m.group(1))
        elif s.startswith("WIDE_DECODE"):
            m = RE_WIDE_DECODE.search(s)
            if m:
                res["wide_decode_count"] += 1
                res["batch_size"] = int(m.group(1))
                res["gen_tokens_reported"] = int(m.group(2))
                res["decode_tokens"] = int(m.group(3))
                res["decode_ms"] = float(m.group(4))
                res["agg_tok_s"] = float(m.group(5))
                res["slot_tok_s"] = float(m.group(6))
                res["ms_per_step"] = float(m.group(7))
                br, br_conflicts = parse_bracket_fields_strict(m.group(8))
                for c in br_conflicts:
                    res["decode_kv_conflicts"].append(f"WIDE_DECODE: {c}")
                if "kv" in br:
                    if not normalize_kv(br["kv"]):
                        res["identity_malformed"].append(f"malformed WIDE_DECODE kv={br['kv']!r}")
                    else:
                        res["decode_kv"] = br["kv"]
                for int_field, dest_key in (("tp", "decode_tp"), ("slots", "decode_slots"), ("ctx", "decode_ctx")):
                    if int_field in br:
                        parsed_int = _parse_strict_positive_int(br[int_field])
                        if parsed_int is None:
                            res["identity_malformed"].append(f"malformed WIDE_DECODE {int_field}={br[int_field]!r}")
                        else:
                            res[dest_key] = parsed_int
                if "mtp" in br:
                    res["decode_mtp"] = _to_int(br["mtp"])
            else:
                res["wide_decode_malformed"] += 1
        elif s.startswith("WIDE_PARITY ") or s.startswith("WIDE_PARITY  "):
            m = RE_WIDE_PARITY.search(s)
            if m:
                res["wide_parity_count"] += 1
                slots_end = int(m.group(1))
                psteps = int(m.group(2))
                gsteps = int(m.group(3))
                matched_toks = int(m.group(4))
                total_toks = int(m.group(5))
                exact_slots, expected_slots = int(m.group(7)), int(m.group(8))
                status = m.group(9).strip()
                expected_total = expected_slots * (psteps + 1) if expected_slots > 0 else -1
                rec = {
                    "slots_end": slots_end,
                    "parity_steps": psteps,
                    "gen_steps": gsteps,
                    "matched_tokens": matched_toks,
                    "total_tokens": total_toks,
                    "match_pct": float(m.group(6)),
                    "exact_slots": exact_slots,
                    "expected_slots": expected_slots,
                    "status": status,
                    "full_coverage": (psteps == gsteps and gsteps > 0),
                    "exact_pass": (
                        status == "EXACT PASS"
                        and expected_slots > 0
                        and slots_end == expected_slots - 1
                        and exact_slots == expected_slots
                        and psteps == gsteps
                        and gsteps > 0
                        and total_toks == expected_total
                        and matched_toks == total_toks
                    ),
                    # +1 accounts for the prefill next-token compared before the forward_chunk loop.
                    "tokens_per_slot": (psteps + 1) if expected_slots > 0 else None,
                }
                res["wide_parity_records"].append(rec)
                res["parity"] = rec
                res["parity_exact_pass"] = rec["exact_pass"] if res["wide_parity_count"] == 1 else False
            else:
                res["wide_parity_malformed"] += 1
        elif s.startswith("WIDE_PARITY_FIRST_DIFF"):
            m = RE_PARITY_FIRST_DIFF.search(s)
            if m:
                res["parity_first_diff"] = {
                    "slot": int(m.group(1)), "step": int(m.group(2)),
                    "wide": int(m.group(3)), "ref": int(m.group(4)),
                }
        elif s.startswith("SLOT0_TOKENS"):
            csv = s[len("SLOT0_TOKENS"):].strip()
            if csv:
                try:
                    res["slot0_tokens"] = [int(x) for x in csv.split(",") if x.strip()]
                except ValueError:
                    res["slot0_tokens"] = None
    return res


def parse_stderr_meta(text: str) -> dict[str, Any]:
    vram_vals = [float(m.group(1)) for m in RE_VRAM.finditer(text)]
    load_m = RE_LOAD_PHASES.findall(text)
    load_phases = load_m[-1].strip() if load_m else None
    load_total_s = None
    if load_phases:
        mt = RE_LOAD_TOTAL.search(load_phases)
        if mt:
            load_total_s = float(mt.group(1))
    loaded_m = RE_LOADED.findall(text)
    arch = loaded_ctx = loaded_slots = loaded_kv = None
    load_s = None
    loaded_tp = None
    loaded_malformed: list[str] = []
    loaded_lines = [ln for ln in text.splitlines() if "[b70_engine] Loaded " in ln]
    if loaded_lines:
        last_loaded_line = loaded_lines[-1]
        for key, pat in (("ctx", r"\bctx=([^\s|)]+)"), ("slots", r"\bslots=([^\s|)]+)"), ("TP", r"[\(,\s]TP=([^\s|)]+)")):
            mm = re.search(pat, last_loaded_line)
            if mm and _parse_strict_positive_int(mm.group(1)) is None:
                loaded_malformed.append(f"malformed Loaded {key}={mm.group(1)!r}")
    if loaded_m:
        last = loaded_m[-1]
        arch, loaded_ctx, loaded_slots, loaded_kv = last[0], int(last[1]), int(last[2]), last[3]
        if not vram_vals:
            vram_vals.append(float(last[4]))
        load_s = float(last[5])
        loaded_region = text[text.rfind("Loaded "):]
        m_tp = re.search(r"[\(,\s]TP=(\d+)\b", loaded_region)
        loaded_tp = int(m_tp.group(1)) if m_tp else None
    elif "Loaded " in text:
        loaded_region = text[text.rfind("Loaded "):]
        m = re.search(r"\(arch=([^,\s)]+)", loaded_region)
        if m:
            arch = m.group(1)
        m_tp = re.search(r"[\(,\s]TP=(\d+)\b", loaded_region)
        loaded_tp = int(m_tp.group(1)) if m_tp else None
    oom_lines = [ln for ln in text.splitlines() if RE_OOM.search(ln)]
    return {
        "arch": arch,
        "loaded_ctx": loaded_ctx,
        "loaded_slots": loaded_slots,
        "loaded_kv": loaded_kv,
        "loaded_tp": loaded_tp,
        "loaded_malformed": loaded_malformed,
        "vram_gib": max(vram_vals) if vram_vals else None,
        "load_s": load_s if load_s is not None else load_total_s,
        "load_phases": load_phases,
        "load_total_s": load_total_s,
        "oom_detected": bool(oom_lines),
        "oom_lines": oom_lines[:10],
        "stderr_tail": text[-3000:],
    }


def run_wide_arm(
    args: argparse.Namespace,
    *,
    label: str,
    mode: str,
    kv: str,
    slots: int,
    wide_bench: int,
    ctx: int,
    gen_tokens: int,
    log_dir: Path,
    extra_env: dict[str, str] | None = None,
    extra_fail_rules: list[str] | None = None,
) -> dict[str, Any]:
    """Run one fresh b70_engine --wide-bench process with bounded pipe & wall timeouts."""
    log_dir.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
    stdout_path = log_dir / f"{safe_label}.stdout.log"
    stderr_path = log_dir / f"{safe_label}.stderr.log"

    kv_norm = normalize_kv(kv)
    kv_effective = "f16" if (mode == "lossless" and kv_norm != "f16") else kv_norm
    kv_override_note = None
    if kv_effective != kv_norm:
        kv_override_note = f"lossless mode requires --kv f16 (overrode requested {kv_norm})"

    engine_cmd = [
        args.binary,
        "--cards", args.cards,
        "--model", args.model,
        "--ctx", str(ctx),
        "--kv", kv_effective,
        "--mode", mode,
        "--slots", str(slots),
        "--wide-bench", str(wide_bench),
        "--gen", str(gen_tokens),
    ]
    cmd = list(engine_cmd)
    timeout_bin = shutil.which("timeout")
    if timeout_bin:
        cmd = [timeout_bin, "--foreground", "--signal=TERM", "--kill-after=5s",
               f"{max(1, int(math.ceil(args.timeout_s)))}s", *engine_cmd]

    env_extra: dict[str, str] = {}
    # Full-length parity for the required lossless S=2,4,8 gate unless caller pinned it explicitly.
    if mode == "lossless" and wide_bench in EXACT_PARITY_SLOTS:
        env_extra["B70_WIDE_PARITY_STEPS"] = str(gen_tokens)
    elif mode != "lossless" and "B70_WIDE_PARITY_STEPS" not in os.environ and (not extra_env or "B70_WIDE_PARITY_STEPS" not in extra_env):
        # Non-lossless wide throughput arms compare M=1 GEMV vs M=4..8 INT8 DPAS, where b70_engine exits 1 on expected logit flips.
        env_extra["B70_WIDE_PARITY_STEPS"] = "0"
    if extra_env:
        env_extra.update(extra_env)
    env = make_env(env_extra)

    cursor, cursor_err = journal_cursor_safe()
    stdout_lines: list[str] = []
    buf = bytearray()
    timed_out = False
    run_error: str | None = None
    gpu_fault_abort = False
    proc: subprocess.Popen[bytes] | None = None
    t_start = time.monotonic()
    wall_s = 0.0
    new_faults = 0
    fault_lines: list[str] = []
    journal_checked = cursor is not None
    journal_error = cursor_err

    stderr_f = stderr_path.open("wb")
    try:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=stderr_f,
            env=env, bufsize=0, start_new_session=True,
        )
        _register_proc(proc)
        fd = proc.stdout.fileno()  # type: ignore[union-attr]
        deadline = t_start + float(args.timeout_s)
        hard_deadline = deadline + 15.0
        last_fault_poll = t_start
        eof_seen = False

        while True:
            now = time.monotonic()
            if now > hard_deadline or (now > deadline and proc.poll() is None):
                timed_out = True
                _terminate_proc_group(proc, grace_s=5.0)
                break

            rlist, _, _ = select.select([fd], [], [], min(0.5, max(0.05, hard_deadline - now)))
            if rlist:
                chunk = os.read(fd, 65536)
                if not chunk:
                    eof_seen = True
                    break
                buf.extend(chunk)
            elif proc.poll() is not None:
                # Process exited; drain all remaining bytes until EOF or no further readable data.
                while True:
                    r2, _, _ = select.select([fd], [], [], 0.1)
                    if not r2:
                        break
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        eof_seen = True
                        break
                    buf.extend(chunk)
                break

            # Drain complete newline-delimited lines out of the buffer.
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                raw = bytes(buf[:nl]).rstrip(b"\r")
                del buf[: nl + 1]
                stdout_lines.append(raw.decode("utf-8", "replace"))

            # Periodic fault poll (fail-fast on kernel GPU faults while loading/decoding).
            if now - last_fault_poll >= 5.0 and cursor:
                try:
                    cnt, flines = journal_faults_since(cursor)
                    if cnt > 0:
                        raise GpuFaultError(f"New kernel GPU fault during {label} ({cnt} lines): {flines[:3]}")
                    last_fault_poll = now
                except GpuFaultError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    journal_checked = False
                    journal_error = str(exc)

        # Flush any trailing partial line (process ended or EOF without final newline).
        if buf.strip():
            stdout_lines.append(bytes(buf).decode("utf-8", "replace").strip())
        buf.clear()

        if proc.poll() is None and not timed_out:
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                timed_out = True
        if timed_out:
            _terminate_proc_group(proc, grace_s=5.0)
        wall_s = time.monotonic() - t_start
        rc = proc.returncode
    except GpuFaultError as exc:
        gpu_fault_abort = True
        run_error = str(exc)
        wall_s = time.monotonic() - t_start
        _terminate_proc_group(proc, grace_s=5.0)
        rc = proc.returncode if proc is not None else None
        if cursor:
            try:
                new_faults, fault_lines = journal_faults_since(cursor)
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        run_error = f"{type(exc).__name__}: {exc}"
        wall_s = time.monotonic() - t_start
        _terminate_proc_group(proc, grace_s=5.0)
        rc = proc.returncode if proc is not None else None
    finally:
        if proc is not None and proc.poll() is None:
            _terminate_proc_group(proc, grace_s=2.0)
        _unregister_proc(proc)
        stderr_f.close()

    _write_text(stdout_path, "\n".join(stdout_lines) + ("\n" if stdout_lines else ""))
    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""

    if cursor:
        try:
            new_faults, fault_lines = journal_faults_since(cursor)
        except Exception as exc:  # noqa: BLE001
            journal_checked = False
            journal_error = str(exc)

    requested_tp = len([c for c in str(args.cards).split(",") if c.strip()]) or 1
    return evaluate_wide_arm(
        stdout_lines=stdout_lines,
        stderr_text=stderr_text,
        label=label,
        mode=mode,
        kv_requested=kv_norm,
        kv_effective=kv_effective,
        kv_override_note=kv_override_note,
        slots=slots,
        wide_bench=wide_bench,
        ctx=ctx,
        gen_tokens=gen_tokens,
        expected_tp=requested_tp,
        rc=rc,
        timed_out=timed_out,
        run_error=run_error,
        gpu_fault_abort=gpu_fault_abort,
        wall_s=wall_s,
        journal_checked=(journal_checked and cursor is not None),
        journal_error=journal_error,
        new_faults=new_faults,
        fault_lines=fault_lines,
        timeout_s=float(args.timeout_s),
        cmd=cmd,
        engine_cmd=engine_cmd,
        stdout_path=str(stdout_path),
        stderr_path=str(stderr_path),
        extra_fail_rules=extra_fail_rules,
    )


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def evaluate_wide_arm(
    *,
    stdout_lines: list[str],
    stderr_text: str,
    label: str,
    mode: str,
    kv_requested: str,
    kv_effective: str,
    kv_override_note: str | None,
    slots: int,
    wide_bench: int,
    ctx: int,
    gen_tokens: int,
    expected_tp: int = 1,
    rc: int | None,
    timed_out: bool,
    run_error: str | None,
    gpu_fault_abort: bool,
    wall_s: float,
    journal_checked: bool,
    journal_error: str | None,
    new_faults: int,
    fault_lines: list[str],
    timeout_s: float,
    cmd: list[str],
    engine_cmd: list[str],
    stdout_path: str,
    stderr_path: str,
    extra_fail_rules: str | None = None,
) -> dict[str, Any]:
    """Pure collector gate for a --wide-bench arm (#711): binds parity, identity, and faults to observed outputs."""
    parsed = parse_wide_stdout(stdout_lines)
    meta = parse_stderr_meta(stderr_text)
    ready = parsed["ready"] or {}

    ready_slots = _parse_strict_positive_int(ready["slots"]) if "slots" in ready else None
    ready_ctx = _parse_strict_positive_int(ready["ctx"]) if "ctx" in ready else None
    ready_kv = normalize_kv(ready["kv"]) if ready.get("kv") else None
    ready_tp = _parse_strict_positive_int(ready["tp"]) if "tp" in ready else None
    decode_kv = normalize_kv(parsed["decode_kv"]) if parsed["decode_kv"] else None
    loaded_kv = normalize_kv(meta["loaded_kv"]) if meta["loaded_kv"] else None

    observed_slots = ready_slots if ready_slots is not None else (
        parsed["decode_slots"] if parsed["decode_slots"] is not None else meta["loaded_slots"]
    )
    observed_ctx = ready_ctx if ready_ctx is not None else (
        parsed["decode_ctx"] if parsed["decode_ctx"] is not None else meta["loaded_ctx"]
    )
    observed_kv = ready_kv or decode_kv or loaded_kv
    observed_tp = ready_tp if ready_tp is not None else (
        parsed["decode_tp"] if parsed["decode_tp"] is not None else meta["loaded_tp"]
    )

    require_exact = (mode == "lossless" and wide_bench in EXACT_PARITY_SLOTS)
    failures: list[str] = []

    def _check_identity_field(field: str, sources: list[tuple[str, Any]], expected: Any) -> None:
        present = [(src, val) for src, val in sources if val is not None]
        if not present:
            failures.append(f"missing observed {field} (requested {expected})")
            return
        distinct = {val for _, val in present}
        if len(distinct) > 1:
            detail = ", ".join(f"{src}={val}" for src, val in present)
            failures.append(f"conflicting observed {field} across sources: {detail} (requested {expected})")
        for src, val in present:
            if val != expected:
                failures.append(f"observed {field} from {src}={val} != requested {expected}")

    if timed_out:
        failures.append(f"timed out after {timeout_s}s")
    if run_error and run_error not in failures:
        failures.append(run_error)
    if rc != 0:
        failures.append(f"nonzero returncode {rc}" + (" (timeout wrapper)" if rc == 124 else ""))
    if parsed["engine_errors"]:
        failures.append(f"engine @@ERR lines: {parsed['engine_errors'][:3]}")
    if parsed["ready_conflicts"]:
        failures.extend(parsed["ready_conflicts"])
    if parsed["cap_conflicts"]:
        failures.extend(parsed["cap_conflicts"])
    if parsed["decode_kv_conflicts"]:
        failures.extend(parsed["decode_kv_conflicts"])
    if parsed["identity_malformed"]:
        failures.extend(parsed["identity_malformed"])
    if meta["loaded_malformed"]:
        failures.extend(meta["loaded_malformed"])
    if meta["oom_detected"]:
        failures.append(f"OOM / VRAM-budget lines: {meta['oom_lines'][:2]}")
    if parsed["wide_decode_malformed"] > 0:
        failures.append(f"malformed WIDE_DECODE lines={parsed['wide_decode_malformed']}")
    if parsed["wide_decode_count"] == 0 or parsed["agg_tok_s"] is None or parsed["ms_per_step"] is None:
        failures.append("missing WIDE_DECODE throughput line")
    elif parsed["wide_decode_count"] > 1:
        failures.append(f"duplicate WIDE_DECODE summary lines={parsed['wide_decode_count']}")
    if parsed["wide_parity_malformed"] > 0:
        failures.append(f"malformed WIDE_PARITY lines={parsed['wide_parity_malformed']}")
    if parsed["wide_parity_count"] > 1:
        failures.append(f"duplicate/contradictory WIDE_PARITY summary lines={parsed['wide_parity_count']}")
    _check_identity_field(
        "slots",
        [("READY", ready_slots), ("WIDE_DECODE", parsed["decode_slots"]), ("Loaded", meta["loaded_slots"])],
        slots,
    )
    _check_identity_field(
        "ctx",
        [("READY", ready_ctx), ("WIDE_DECODE", parsed["decode_ctx"]), ("Loaded", meta["loaded_ctx"])],
        ctx,
    )
    _check_identity_field(
        "kv",
        [("READY", ready_kv), ("WIDE_DECODE", decode_kv), ("Loaded", loaded_kv)],
        kv_effective,
    )
    _check_identity_field(
        "tp",
        [("READY", ready_tp), ("WIDE_DECODE", parsed["decode_tp"]), ("Loaded", meta["loaded_tp"])],
        expected_tp,
    )
    if parsed["batch_size"] is None:
        failures.append(f"missing WIDE_DECODE B (requested {wide_bench})")
    elif parsed["batch_size"] != wide_bench:
        failures.append(f"WIDE_DECODE B={parsed['batch_size']} != {wide_bench}")
    if parsed["gen_tokens_reported"] is None:
        failures.append(f"missing WIDE_DECODE gen (requested {gen_tokens})")
    elif parsed["gen_tokens_reported"] != gen_tokens:
        failures.append(f"WIDE_DECODE gen={parsed['gen_tokens_reported']} != requested {gen_tokens}")
    expected_decode_toks = wide_bench * gen_tokens
    if parsed["decode_tokens"] is None:
        failures.append(f"missing WIDE_DECODE token count (expected {expected_decode_toks})")
    elif parsed["decode_tokens"] != expected_decode_toks:
        failures.append(f"WIDE_DECODE tokens={parsed['decode_tokens']} != B*gen={expected_decode_toks}")
    if parsed["cap"] is not None and slots > 1:
        if parsed["wide_mask"] != 1:
            failures.append(f"@@CAP wide_mask={parsed['wide_mask']} != 1")
        if parsed["slot_chunk"] != 1:
            failures.append(f"@@CAP slot_chunk={parsed['slot_chunk']} != 1")

    parity_bound_ok = False
    if require_exact:
        p = parsed["parity"]
        expected_total_ids = wide_bench * (gen_tokens + 1)
        p_errs: list[str] = []
        if parsed["wide_parity_count"] != 1 or not p:
            p_errs.append(f"expected exactly 1 WIDE_PARITY line, got {parsed['wide_parity_count']}")
        else:
            if p["status"] != "EXACT PASS":
                p_errs.append(f"status={p['status']!r} != 'EXACT PASS'")
            if p["expected_slots"] != wide_bench:
                p_errs.append(f"expected_slots={p['expected_slots']} != B={wide_bench}")
            if p["exact_slots"] != wide_bench:
                p_errs.append(f"exact_slots={p['exact_slots']} != B={wide_bench}")
            if p["slots_end"] != wide_bench - 1:
                p_errs.append(f"slots_end={p['slots_end']} != B-1={wide_bench - 1}")
            if p["parity_steps"] != gen_tokens or p["gen_steps"] != gen_tokens:
                p_errs.append(f"steps={p['parity_steps']}/{p['gen_steps']} != requested gen={gen_tokens}")
            if p["total_tokens"] != expected_total_ids:
                p_errs.append(f"total_tokens={p['total_tokens']} != B*(gen+1)={expected_total_ids}")
            if p["matched_tokens"] != expected_total_ids:
                p_errs.append(f"matched_tokens={p['matched_tokens']} != B*(gen+1)={expected_total_ids}")
            if not p["exact_pass"]:
                p_errs.append("parsed exact_pass=False")
        parity_bound_ok = not p_errs
        if p_errs:
            failures.append(f"lossless exact parity failed for S={wide_bench}: " + "; ".join(p_errs))
            if parsed["parity_first_diff"]:
                failures.append(f"first_diff={parsed['parity_first_diff']}")

    if extra_fail_rules:
        if "ctx=" in extra_fail_rules and (observed_ctx is None or observed_ctx != ctx):
            msg = f"observed ctx={observed_ctx} != {ctx}"
            if msg not in failures:
                failures.append(msg)
        if "kv=" in extra_fail_rules and (observed_kv is None or normalize_kv(observed_kv) != kv_effective):
            msg = f"observed kv={observed_kv} != {kv_effective}"
            if msg not in failures:
                failures.append(msg)

    if not journal_checked:
        fault_status = "unverified"
        reported_faults: int | None = None
        failures.append(f"kernel journal fault delta not verified ({journal_error})")
    elif new_faults > 0:
        fault_status = "faults_detected"
        reported_faults = int(new_faults)
        failures.append(f"{new_faults} new kernel GPU fault lines")
    else:
        fault_status = "verified_zero"
        reported_faults = 0

    exactness_qualification = (
        ("lossless_exact_verified" if (parity_bound_ok and not failures) else "lossless_exact_failed")
        if require_exact
        else "unqualified_throughput_only"
    )
    prompt_len = parsed["prefill_prompt_len"]
    occupied_pos = (prompt_len + gen_tokens) if prompt_len is not None else None
    return {
        "label": label,
        "mode": mode,
        "kv_requested": kv_requested,
        "kv": kv_effective,
        "kv_override_note": kv_override_note,
        "slots": slots,
        "wide_bench": wide_bench,
        "ctx": ctx,
        "gen_tokens": gen_tokens,
        "cmd": cmd,
        "engine_cmd": engine_cmd,
        "returncode": rc,
        "timed_out": timed_out,
        "wall_s": round(wall_s, 3),
        "gpu_fault_abort": gpu_fault_abort,
        "ready_line": parsed["ready_line"],
        "cap_line": parsed["cap_line"],
        "ready": parsed["ready"],
        "cap": parsed["cap"],
        "wide_mask": parsed["wide_mask"],
        "slot_chunk": parsed["slot_chunk"],
        "arch": ready.get("arch") or meta["arch"],
        "observed_slots": observed_slots,
        "observed_ctx": observed_ctx,
        "observed_kv": observed_kv,
        "observed_tp": observed_tp,
        "load_s": meta["load_s"],
        "load_phases": meta["load_phases"],
        "load_total_s": meta["load_total_s"],
        "vram_gib": meta["vram_gib"],
        "prefill_prompt_len": prompt_len,
        "prompt_len_per_slot": prompt_len,
        "occupied_positions_per_slot": occupied_pos,
        "prefill_tokens": parsed["prefill_tokens"],
        "prefill_ms": parsed["prefill_ms"],
        "prefill_agg_tok_s": parsed["prefill_agg_tok_s"],
        "batch_size": parsed["batch_size"],
        "gen_tokens_reported": parsed["gen_tokens_reported"],
        "decode_tokens": parsed["decode_tokens"],
        "decode_ms": parsed["decode_ms"],
        "agg_tok_s": parsed["agg_tok_s"],
        "slot_tok_s": parsed["slot_tok_s"],
        "ms_per_step": parsed["ms_per_step"],
        "wide_decode_count": parsed["wide_decode_count"],
        "wide_parity_count": parsed["wide_parity_count"],
        "parity": parsed["parity"],
        "parity_exact_pass": (parity_bound_ok if require_exact else parsed["parity_exact_pass"]),
        "parity_match_pct": parsed["parity"]["match_pct"] if parsed["parity"] else None,
        "parity_first_diff": parsed["parity_first_diff"],
        "exactness_qualification": exactness_qualification,
        "slot0_tokens_count": len(parsed["slot0_tokens"]) if parsed["slot0_tokens"] is not None else None,
        "engine_errors": parsed["engine_errors"],
        "oom_detected": meta["oom_detected"],
        "stderr_tail": meta["stderr_tail"],
        "stdout_log": stdout_path,
        "stderr_log": stderr_path,
        "fault_status": fault_status,
        "new_gpu_faults": reported_faults,
        "gpu_fault_lines": fault_lines[:10],
        "journal_checked": bool(journal_checked),
        "journal_error": journal_error,
        "exact_parity_required": require_exact,
        "pass": not failures,
        "failures": failures,
    }


def evaluate_s1_arm(
    *,
    stdout_lines: list[str],
    stderr_text: str,
    label: str,
    mode: str,
    kv_requested: str,
    kv_effective: str,
    ctx: int,
    gen_tokens: int,
    rc: int | None,
    timed_out: bool,
    run_error: str | None,
    gpu_fault_abort: bool,
    wall_s: float,
    prefill_ms: float | None,
    decode_ms: float | None,
    dec_toks: int,
    journal_checked: bool,
    journal_error: str | None,
    new_faults: int,
    fault_lines: list[str],
    timeout_s: float,
    stdout_path: str,
    stderr_path: str,
) -> dict[str, Any]:
    """Pure collector gate for the S=1 --serve baseline arm (#711)."""
    parsed = parse_wide_stdout(stdout_lines)
    meta = parse_stderr_meta(stderr_text)
    ready = parsed["ready"] or {}

    ready_slots = _parse_strict_positive_int(ready["slots"]) if "slots" in ready else None
    ready_ctx = _parse_strict_positive_int(ready["ctx"]) if "ctx" in ready else None
    ready_kv = normalize_kv(ready["kv"]) if ready.get("kv") else None
    loaded_kv = normalize_kv(meta["loaded_kv"]) if meta["loaded_kv"] else None

    observed_slots = ready_slots if ready_slots is not None else meta["loaded_slots"]
    observed_ctx = ready_ctx if ready_ctx is not None else meta["loaded_ctx"]
    observed_kv = ready_kv or loaded_kv

    decode_steps = dec_toks - 1 if dec_toks > 0 else 0
    agg_tps = (decode_steps * 1000.0 / decode_ms) if (decode_ms and decode_ms > 0 and decode_steps > 0) else None
    ms_per_step = (decode_ms / decode_steps) if (decode_ms and decode_steps > 0) else None

    failures: list[str] = []
    if timed_out:
        failures.append(f"timed out after {timeout_s}s")
    if run_error:
        failures.append(run_error)
    if rc != 0:
        failures.append(f"nonzero returncode {rc}")
    if parsed["engine_errors"]:
        failures.append(f"engine @@ERR lines: {parsed['engine_errors'][:3]}")
    if parsed["ready_conflicts"]:
        failures.extend(parsed["ready_conflicts"])
    if parsed["cap_conflicts"]:
        failures.extend(parsed["cap_conflicts"])
    if parsed["identity_malformed"]:
        failures.extend(parsed["identity_malformed"])
    if meta["loaded_malformed"]:
        failures.extend(meta["loaded_malformed"])
    if meta["oom_detected"]:
        failures.append(f"OOM / VRAM-budget lines: {meta['oom_lines'][:2]}")
    if ready_slots is not None and meta["loaded_slots"] is not None and ready_slots != meta["loaded_slots"]:
        failures.append(f"conflicting observed slots across READY={ready_slots} and Loaded={meta['loaded_slots']}")
    if ready_ctx is not None and meta["loaded_ctx"] is not None and ready_ctx != meta["loaded_ctx"]:
        failures.append(f"conflicting observed ctx across READY={ready_ctx} and Loaded={meta['loaded_ctx']}")
    if ready_kv is not None and loaded_kv is not None and ready_kv != loaded_kv:
        failures.append(f"conflicting observed kv across READY={ready_kv} and Loaded={loaded_kv}")
    if observed_slots is None:
        failures.append("missing observed slots (expected 1)")
    elif observed_slots != 1:
        failures.append(f"observed slots={observed_slots} != 1")
    if observed_ctx is None:
        failures.append(f"missing observed ctx (requested {ctx})")
    elif observed_ctx != ctx:
        failures.append(f"observed ctx={observed_ctx} != requested {ctx}")
    if observed_kv is None:
        failures.append(f"missing observed kv (requested {kv_effective})")
    elif normalize_kv(observed_kv) != kv_effective:
        failures.append(f"observed kv={observed_kv} != requested {kv_effective}")
    if dec_toks != gen_tokens + 1:
        failures.append(f"expected G emitted tokens={gen_tokens + 1}, got {dec_toks}")
    if agg_tps is None:
        failures.append("missing @@DONE decode timing")

    if not journal_checked:
        fault_status = "unverified"
        reported_faults: int | None = None
        failures.append(f"kernel journal fault delta not verified ({journal_error})")
    elif new_faults > 0:
        fault_status = "faults_detected"
        reported_faults = int(new_faults)
        failures.append(f"new GPU faults={new_faults}")
    else:
        fault_status = "verified_zero"
        reported_faults = 0

    return {
        "label": label, "mode": mode, "slots": 1, "wide_bench": 0,
        "kv": kv_effective, "kv_requested": kv_requested, "ctx": ctx, "gen_tokens": gen_tokens,
        "returncode": rc,
        "timed_out": timed_out, "gpu_fault_abort": gpu_fault_abort, "wall_s": round(wall_s, 3),
        "ready": ready, "ready_line": parsed["ready_line"],
        "cap": parsed["cap"], "cap_line": parsed["cap_line"],
        "wide_mask": None, "slot_chunk": None,
        "load_s": meta["load_s"], "load_phases": meta["load_phases"], "load_total_s": meta["load_total_s"],
        "vram_gib": meta["vram_gib"],
        "prefill_ms": prefill_ms, "prefill_agg_tok_s": (4 * 1000.0 / prefill_ms) if (prefill_ms and prefill_ms > 0) else None,
        "s1_prompt_ids": [1, 12, 38, 74],
        "prompt_len_per_slot": 4,
        "occupied_positions_per_slot": 4 + gen_tokens,
        "timing_boundary": "serve_G_minus_prefill_token",
        "decode_ms": decode_ms, "agg_tok_s": round(agg_tps, 3) if agg_tps is not None else None,
        "slot_tok_s": round(agg_tps, 3) if agg_tps is not None else None,
        "ms_per_step": round(ms_per_step, 3) if ms_per_step is not None else None,
        "parity": None, "parity_match_pct": None, "parity_exact_pass": None, "parity_first_diff": None,
        "exactness_qualification": "single_slot_baseline",
        "observed_slots": observed_slots, "observed_ctx": observed_ctx, "observed_kv": observed_kv,
        "oom_detected": meta["oom_detected"], "engine_errors": parsed["engine_errors"],
        "journal_checked": bool(journal_checked), "journal_error": journal_error,
        "fault_status": fault_status,
        "new_gpu_faults": reported_faults, "fault_lines": fault_lines[:10],
        "stdout_log": stdout_path, "stderr_log": stderr_path,
        "failures": failures, "pass": not failures,
    }


def summarize_wide(runs: list[dict[str, Any]], s1_baseline_flag: bool) -> dict[str, Any]:
    by_mode: dict[str, dict[int, float]] = {}
    excluded_s1_modes: list[str] = []
    for r in runs:
        qualified = (
            r.get("pass") is True
            and r.get("journal_checked") is True
            and r.get("new_gpu_faults") == 0
            and r.get("agg_tok_s") is not None
            and not r.get("timed_out")
            and r.get("returncode") == 0
        )
        if qualified:
            by_mode.setdefault(r["mode"], {})[int(r["slots"])] = float(r["agg_tok_s"])
        elif int(r.get("slots") or 0) == 1 and r["mode"] not in excluded_s1_modes:
            excluded_s1_modes.append(r["mode"])

    s1_baselines: dict[str, float] = {}
    speedups_vs_s1: dict[str, dict[str, float | None]] = {}
    s1_comparison: list[dict[str, Any]] = []
    modes_ordered: list[str] = []
    for r in runs:
        if r["mode"] not in modes_ordered:
            modes_ordered.append(r["mode"])

    for mode in modes_ordered:
        slot_map = by_mode.get(mode, {})
        if 1 in slot_map:
            s1_tps = slot_map[1]
            s1_baselines[mode] = s1_tps
            speedups_vs_s1[mode] = {
                str(s): round(slot_map[s] / s1_tps, 4) if s in slot_map and s1_tps > 0 else None
                for s in sorted(k for k in slot_map if k > 1)
            }
            targets = list(S1_COMPARE_SLOTS)
            for s in sorted(slot_map):
                if s > 1 and s not in targets:
                    targets.append(s)
            for s in targets:
                agg = slot_map.get(s)
                s1_comparison.append({
                    "mode": mode,
                    "slots": s,
                    "s1_agg_tok_s": s1_tps,
                    "agg_tok_s": agg,
                    "speedup_vs_s1": round(agg / s1_tps, 4) if agg is not None and s1_tps > 0 else None,
                    "metric_scope": "aggregate_throughput_ratio_not_per_user",
                    "is_focus_slot": s in S1_COMPARE_SLOTS,
                })

    summary: dict[str, Any] = {
        "runs": runs,
        "s1_baselines": s1_baselines,
        "excluded_unqualified_s1_modes": excluded_s1_modes,
        "speedups_vs_s1": speedups_vs_s1,
        "s1_baseline_comparison": s1_comparison,
        "s1_baseline_flag": s1_baseline_flag,
    }
    summary["pass"] = bool(runs) and all(r["pass"] for r in runs)
    return summary


def run_s1_serve_arm(
    args: argparse.Namespace,
    *,
    label: str,
    mode: str,
    kv: str,
    ctx: int,
    gen_tokens: int,
    log_dir: Path,
) -> dict[str, Any]:
    """Run true single-slot (--slots 1) baseline via --serve F/G protocol (never --wide-bench 1)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
    stdout_path = log_dir / f"{safe_label}.stdout.log"
    stderr_path = log_dir / f"{safe_label}.stderr.log"
    kv_norm = normalize_kv(kv)
    kv_effective = "f16" if mode == "lossless" else kv_norm
    cmd = [
        args.binary, "--cards", args.cards, "--model", args.model,
        "--ctx", str(ctx), "--kv", kv_effective, "--mode", mode,
        "--slots", "1", "--lookup", "0", "--serve",
    ]
    env = make_env({})
    cursor, cursor_err = journal_cursor_safe()
    t_start = time.monotonic()
    stdout_lines: list[str] = []
    timed_out = False
    run_error: str | None = None
    gpu_fault_abort = False
    prefill_ms = decode_ms = None
    dec_toks = 0
    last_fault_poll = t_start
    proc: subprocess.Popen[bytes] | None = None
    stderr_f = stderr_path.open("wb")
    try:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_f,
            env=env, bufsize=0, start_new_session=True,
        )
        _register_proc(proc)
        assert proc.stdout is not None and proc.stdin is not None
        fd = proc.stdout.fileno()
        deadline = t_start + float(args.timeout_s)
        buf = bytearray()

        def read_line() -> str | None:
            nonlocal last_fault_poll, gpu_fault_abort, run_error
            while True:
                nl = buf.find(b"\n")
                if nl >= 0:
                    line = bytes(buf[:nl]).decode("utf-8", errors="replace").rstrip("\r")
                    del buf[:nl + 1]
                    stdout_lines.append(line)
                    return line
                now = time.monotonic()
                if cursor and (now - last_fault_poll) >= 5.0:
                    last_fault_poll = now
                    try:
                        nf, _ = journal_faults_since(cursor)
                        if nf > 0:
                            gpu_fault_abort = True
                            run_error = f"GPU fault abort during S=1 arm ({nf} new faults)"
                            _terminate_proc_group(proc, grace_s=2.0)
                            return None
                    except Exception:  # noqa: BLE001
                        pass
                rem = deadline - now
                if rem <= 0:
                    return None
                rlist, _, _ = select.select([fd], [], [], min(0.5, rem))
                if rlist:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        return None
                    buf.extend(chunk)

        while True:
            ln = read_line()
            if ln is None:
                timed_out = timed_out or (not gpu_fault_abort and time.monotonic() >= deadline)
                run_error = run_error or "EOF/timeout waiting for @@READY"
                break
            if ln.startswith("@@ERR"):
                run_error = ln
                break
            if ln.startswith("@@READY"):
                break
        if run_error is None:
            proc.stdin.write(b"F 1 12 38 74\n")
            proc.stdin.flush()
            while True:
                ln = read_line()
                if ln is None:
                    timed_out = timed_out or (not gpu_fault_abort and time.monotonic() >= deadline)
                    run_error = run_error or "EOF/timeout waiting for @@FED"
                    break
                if ln.startswith("@@ERR"):
                    run_error = ln
                    break
                if ln.startswith("@@FED "):
                    m = re.match(r"@@FED\s+\d+\s+\d+\s+([0-9.]+)", ln)
                    if m:
                        prefill_ms = float(m.group(1))
                    break
        if run_error is None:
            # G emits the pending prefill token first inside its timer; request gen_tokens + 1 and subtract 1
            # so throughput reflects exactly gen_tokens decode steps (matching --wide-bench).
            proc.stdin.write(f"G {gen_tokens + 1}\n".encode())
            proc.stdin.flush()
            while True:
                ln = read_line()
                if ln is None:
                    timed_out = timed_out or (not gpu_fault_abort and time.monotonic() >= deadline)
                    run_error = run_error or "EOF/timeout waiting for @@DONE"
                    break
                if ln.startswith("@@ERR"):
                    run_error = ln
                    break
                if ln.startswith("@@DONE "):
                    m = re.match(r"@@DONE\s+(\d+)\s+([0-9.]+)", ln)
                    if m:
                        dec_toks = int(m.group(1))
                        decode_ms = float(m.group(2))
                    break
        if proc.poll() is None and not gpu_fault_abort:
            try:
                proc.stdin.write(b"Q\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                _terminate_proc_group(proc, grace_s=5.0)
    finally:
        if proc is not None and proc.poll() is None:
            _terminate_proc_group(proc, grace_s=2.0)
        _unregister_proc(proc)
        stderr_f.close()

    wall_s = time.monotonic() - t_start
    _write_text(stdout_path, "\n".join(stdout_lines) + ("\n" if stdout_lines else ""))
    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
    new_faults, fault_lines = (0, [])
    journal_checked = cursor is not None
    journal_error = cursor_err
    if cursor:
        try:
            new_faults, fault_lines = journal_faults_since(cursor)
        except Exception as exc:  # noqa: BLE001
            journal_checked = False
            journal_error = str(exc)
    return evaluate_s1_arm(
        stdout_lines=stdout_lines,
        stderr_text=stderr_text,
        label=label,
        mode=mode,
        kv_requested=kv_norm,
        kv_effective=kv_effective,
        ctx=ctx,
        gen_tokens=gen_tokens,
        rc=(proc.returncode if proc is not None else None),
        timed_out=timed_out,
        run_error=run_error,
        gpu_fault_abort=gpu_fault_abort,
        wall_s=wall_s,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        dec_toks=dec_toks,
        journal_checked=(journal_checked and cursor is not None),
        journal_error=journal_error,
        new_faults=new_faults,
        fault_lines=fault_lines,
        timeout_s=float(args.timeout_s),
        stdout_path=str(stdout_path),
        stderr_path=str(stderr_path),
    )


def run_wide_section(args: argparse.Namespace, slots: list[int], log_root: Path) -> dict[str, Any]:
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    effective_slots = list(slots)
    if args.s1_baseline and 1 not in effective_slots:
        effective_slots.insert(0, 1)
    runs: list[dict[str, Any]] = []
    fault_aborted = False
    for mode in modes:
        for s in effective_slots:
            label = f"wide_{mode}_s{s}_ctx{args.ctx}_{normalize_kv(args.kv)}"
            print(f"[wide] mode={mode} slots={s} ctx={args.ctx} kv={normalize_kv(args.kv)} ...", flush=True)
            if s == 1:
                arm = run_s1_serve_arm(
                    args, label=label, mode=mode, kv=args.kv,
                    ctx=args.ctx, gen_tokens=args.gen_tokens, log_dir=log_dir_for(args, log_root, "wide"),
                )
            else:
                arm = run_wide_arm(
                    args, label=label, mode=mode, kv=args.kv, slots=s, wide_bench=s,
                    ctx=args.ctx, gen_tokens=args.gen_tokens, log_dir=log_dir_for(args, log_root, "wide"),
                )
            runs.append(arm)
            print(
                f"[wide] mode={mode} S={s}: agg={arm['agg_tok_s']} tok/s, ms/step={arm['ms_per_step']}, "
                f"parity={arm['parity_match_pct']}% exact_pass={arm['parity_exact_pass']}, "
                f"vram={arm['vram_gib']} GiB, faults={arm['new_gpu_faults']}, pass={arm['pass']}",
                flush=True,
            )
            if (arm["new_gpu_faults"] or 0) > 0 or arm.get("gpu_fault_abort"):
                fault_aborted = True
                break
        if fault_aborted:
            break
    out = summarize_wide(runs, args.s1_baseline)
    out["effective_slots"] = effective_slots
    out["aborted_on_gpu_fault"] = fault_aborted
    return out


def log_dir_for(args: argparse.Namespace, log_root: Path | None, sub: str) -> Path:
    return (log_root if log_root is not None else Path(args.out_json).resolve().parent / "muse_multislot_logs") / sub


# --------------------------- HTTP server smoke ---------------------------


def _make_opener() -> urllib.request.OpenerDirector:
    # Never route loopback requests through HTTP_PROXY / HTTPS_PROXY.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_health(
    base_url: str,
    proc: subprocess.Popen[Any],
    timeout_s: float,
    log_path: Path,
    cursor: str | None,
) -> tuple[dict[str, Any], float]:
    opener = _make_opener()
    start = time.monotonic()
    deadline = start + timeout_s
    last_fault_check = start
    last_err = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-2500:] if log_path.exists() else ""
            raise RuntimeError(f"universal_server exited early rc={proc.returncode}; log tail:\n{tail}")
        try:
            with opener.open(base_url + "/health", timeout=min(5.0, max(0.5, deadline - time.monotonic()))) as resp:
                body = resp.read().decode("utf-8", "replace")
                if resp.status == 200:
                    data = json.loads(body)
                    if data.get("status") == "ready":
                        return data, time.monotonic() - start
                    last_err = f"health status={data.get('status')}"
        except Exception as exc:  # noqa: BLE001 - retry until deadline
            last_err = f"{type(exc).__name__}: {exc}"
        now = time.monotonic()
        if cursor and now - last_fault_check >= 5.0:
            cnt, lines = journal_faults_since(cursor)
            if cnt > 0:
                raise GpuFaultError(f"GPU fault during server startup ({cnt}): {lines[:3]}")
            last_fault_check = now
        time.sleep(min(0.5, max(0.05, deadline - time.monotonic())))
    tail = log_path.read_text(errors="replace")[-2000:] if log_path.exists() else ""
    raise TimeoutError(f"server /health not ready within {timeout_s}s ({last_err}); log tail:\n{tail}")


_SENTENCES = [
    "Distributed inference engines balance memory bandwidth, compute occupancy, and interconnect latency across layers.",
    "Continuous batching admits new prompts into idle sequence slots while active sequences keep decoding tokens.",
    "Slot chunk prefill divides long prompts into bounded pieces so decode iterations are not starved for too long.",
    "Attention kernels read past key and value vectors from memory and must avoid uncoalesced or redundant accesses.",
    "Quantized weights reduce memory traffic during token generation because each step reads a compact weight matrix.",
    "A scheduler tracks each request position, slot index, and stop condition so finished sequences release resources promptly.",
    "Reliable benchmarks measure cold prompts without cache reuse and compare outputs against a deterministic reference.",
    "Graphics processors hide arithmetic latency by overlapping many concurrent work groups on different execution units.",
]


def make_staggered_prompt(slot_idx: int, num_slots: int, ctx: int, gen_tokens: int) -> tuple[str, int]:
    # Roughly ~50..400 tokens depending on slot index, distinct per slot to prevent shared-prefix KV reuse.
    target_words = 40 + slot_idx * 35
    budget_words = max(16, int(max(128, ctx - gen_tokens - 128) / 1.6))
    target_words = min(target_words, budget_words)
    tag = f"Conversation {slot_idx + 1} of {num_slots} (unique marker {chr(65 + (slot_idx % 26))}{slot_idx * 17 + 3}). "
    parts = [tag]
    words_so_far = len(tag.split())
    s_idx = 0
    while words_so_far < target_words:
        sent = _SENTENCES[(slot_idx * 3 + s_idx) % len(_SENTENCES)]
        parts.append(sent)
        words_so_far += len(sent.split())
        s_idx += 1
    parts.append("Summarize these ideas in a clear, coherent paragraph with concrete points.")
    return " ".join(parts), target_words


def is_coherent_text(text: str) -> bool:
    s = text.strip()
    if len(s) < 2:
        return False
    if not re.search(r"\w", s, re.UNICODE):
        return False
    printable = sum(1 for ch in s if ch.isprintable() or ch in "\n\t")
    return (printable / max(1, len(s))) >= 0.9


def send_chat_request(
    base_url: str,
    payload: dict[str, Any],
    timeout_s: float,
    stream: bool,
    barrier: threading.Barrier | None,
) -> dict[str, Any]:
    opener = _make_opener()
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if barrier is not None:
        barrier.wait(timeout=30.0)
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    ttft_s: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    status: int | None = None
    err: str | None = None

    saw_done = False
    try:
        with opener.open(req, timeout=max(1.0, timeout_s)) as resp:
            status = resp.status
            if stream:
                while True:
                    line = resp.readline()
                    now = time.monotonic()
                    if now > deadline:
                        raise TimeoutError(f"streaming request exceeded {timeout_s}s deadline")
                    if not line:
                        break  # EOF on HTTP stream
                    s = line.decode("utf-8", "replace").strip()
                    if not s.startswith("data:"):
                        continue
                    data = s[len("data:"):].strip()
                    if data == "[DONE]":
                        saw_done = True
                        break
                    try:
                        ev = json.loads(data)
                    except json.JSONDecodeError:
                        err = err or f"malformed SSE JSON chunk: {data[:120]}"
                        continue
                    if isinstance(ev.get("error"), (dict, str)) and ev.get("error"):
                        err = err or f"SSE error event: {str(ev['error'])[:240]}"
                        continue
                    if isinstance(ev.get("usage"), dict):
                        usage = ev["usage"]
                    choices = ev.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    if ch.get("finish_reason") is not None:
                        finish_reason = ch.get("finish_reason")
                    delta = ch.get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or ""
                    if (c or r) and ttft_s is None:
                        ttft_s = now - t0
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
                if not saw_done:
                    err = err or "truncated SSE stream (missing [DONE])"
                if finish_reason is None:
                    err = err or "missing terminal finish_reason in SSE stream"
            else:
                raw = resp.read()
                now = time.monotonic()
                data = json.loads(raw.decode("utf-8", "replace"))
                if isinstance(data.get("error"), (dict, str)) and data.get("error"):
                    err = err or f"HTTP JSON error: {str(data['error'])[:240]}"
                choices = data.get("choices") or []
                if choices:
                    msg = choices[0].get("message") or {}
                    c = msg.get("content") or ""
                    r = msg.get("reasoning_content") or ""
                    content_parts.append(c)
                    reasoning_parts.append(r)
                    finish_reason = choices[0].get("finish_reason")
                if finish_reason is None:
                    err = err or "missing finish_reason in response"
                ttft_s = now - t0
                usage = data.get("usage") or {}
    except urllib.error.HTTPError as exc:
        status = exc.code
        try:
            detail = exc.read().decode("utf-8", "replace")[:500]
        except Exception:  # noqa: BLE001
            detail = str(exc)
        err = f"HTTP {exc.code}: {detail}"
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"

    latency_s = time.monotonic() - t0
    content = "".join(content_parts).strip()
    reasoning = "".join(reasoning_parts).strip()
    combined = (content + ("\n" + reasoning if reasoning else "")).strip()
    completion_tokens = usage.get("completion_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    tokens_source = "usage"
    if not isinstance(completion_tokens, int) or isinstance(completion_tokens, bool):
        # Fallback only for streams whose server omitted include_usage; recorded honestly.
        completion_tokens = len(content_parts)
        tokens_source = "content_delta_count"
    coherent = is_coherent_text(content)
    ok = (status == 200 and err is None and coherent and completion_tokens > 0 and finish_reason is not None)
    if not ok and err is None:
        err = f"coherence/http check failed (status={status}, content_chars={len(content)}, completion_tokens={completion_tokens}, finish_reason={finish_reason})"

    return {
        "http_status": status,
        "ok": ok,
        "coherent": coherent,
        "error": err,
        "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
        "latency_s": round(latency_s, 4),
        "prompt_tokens": prompt_tokens if isinstance(prompt_tokens, int) else None,
        "completion_tokens": completion_tokens,
        "tokens_source": tokens_source,
        "finish_reason": finish_reason,
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "text_sha256": hashlib.sha256(combined.encode("utf-8")).hexdigest(),
        "text_preview": combined[:240],
    }


def run_server_arm(
    args: argparse.Namespace,
    *,
    slots: int,
    mode: str,
    log_dir: Path,
) -> dict[str, Any]:
    log_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = log_dir / f"server_{mode}_s{slots}.log"
    kv_norm = normalize_kv(args.kv)
    kv_eff = "f16" if (mode == "lossless" and kv_norm != "f16") else kv_norm

    cmd = [
        sys.executable, str(SERVER_SCRIPT),
        "--engine-bin", args.binary,
        "--model", args.model,
        "--cards", args.cards,
        "--ctx", str(args.ctx),
        "--mode", mode,
        "--kv", kv_eff,
        "--slots", str(slots),
        "--mtp", "0",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model-name", "muse-glimmer",
    ]
    env = make_env()
    cursor, cursor_err = journal_cursor_safe()
    failures: list[str] = []
    health: dict[str, Any] | None = None
    ready_s: float | None = None
    requests: list[dict[str, Any]] = []
    wall_s: float | None = None
    aggregate_tok_s: float | None = None
    total_completion_tokens = 0
    gpu_fault_abort = False
    proc: subprocess.Popen[Any] | None = None
    log_f = log_path.open("wb")

    print(f"[server] launching universal_server.py --slots {slots} --mode {mode} on 127.0.0.1:{port} ...", flush=True)
    try:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT,
            env=env, start_new_session=True,
        )
        _register_proc(proc)
        health, ready_s = wait_health(base_url, proc, float(args.timeout_s), log_path, cursor)
        print(f"[server] S={slots} healthy in {ready_s:.2f}s (health slots={health.get('slots')}, "
              f"continuous_batching={health.get('continuous_batching')}); sending {slots} concurrent requests ...",
              flush=True)

        stream = bool(args.server_stream)
        barrier = threading.Barrier(slots)
        with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as pool:
            t_submit = time.monotonic()
            futs = []
            for i in range(slots):
                prompt, target_words = make_staggered_prompt(i, slots, args.ctx, args.gen_tokens)
                payload: dict[str, Any] = {
                    "model": "muse-glimmer",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": args.gen_tokens,
                    "temperature": 0,
                    "stream": stream,
                }
                if getattr(args, "server_reasoning_effort", "low"):
                    payload["reasoning_effort"] = args.server_reasoning_effort
                if stream:
                    payload["stream_options"] = {"include_usage": True}
                fut = pool.submit(send_chat_request, base_url, payload, float(args.timeout_s), stream, barrier)
                futs.append((i, target_words, fut))
            for i, target_words, fut in sorted(futs, key=lambda x: x[0]):
                try:
                    r = fut.result(timeout=max(5.0, args.timeout_s + 10.0))
                except Exception as exc:  # noqa: BLE001
                    r = {
                        "http_status": None, "ok": False, "coherent": False,
                        "error": f"{type(exc).__name__}: {exc}", "ttft_s": None, "latency_s": None,
                        "prompt_tokens": None, "completion_tokens": 0, "tokens_source": "failed",
                        "finish_reason": None, "content_chars": 0, "reasoning_chars": 0,
                        "text_sha256": None, "text_preview": "",
                    }
                r["slot_index"] = i
                r["target_prompt_words"] = target_words
                requests.append(r)
            wall_s = time.monotonic() - t_submit

        total_completion_tokens = sum(
            int(r["completion_tokens"]) for r in requests if isinstance(r.get("completion_tokens"), int)
        )
        if wall_s and wall_s > 0:
            aggregate_tok_s = round(total_completion_tokens / wall_s, 3)

        bad = [r for r in requests if not r.get("ok")]
        if bad:
            failures.append(f"{len(bad)}/{slots} requests failed HTTP/coherence checks (first: {bad[0].get('error')})")
        h_slots = _to_int(health.get("slots"))
        if h_slots is not None and h_slots != slots:
            failures.append(f"/health slots={h_slots} != {slots}")
        if health.get("continuous_batching") is False and slots > 1:
            failures.append("/health reports continuous_batching=False for --slots > 1")
    except GpuFaultError as exc:
        gpu_fault_abort = True
        failures.append(str(exc))
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{type(exc).__name__}: {exc}")
        log_f.flush()
        tail = log_path.read_text(errors="replace")[-2500:] if log_path.exists() else ""
        failures.append(f"server log tail: {tail[-1000:]}")
    finally:
        _terminate_proc_group(proc, grace_s=25.0)
        log_f.close()

    log_f_closed_path = log_path
    stderr_like_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    oom_lines = [ln for ln in stderr_like_text.splitlines() if RE_OOM.search(ln)]
    if oom_lines:
        failures.append(f"server log OOM lines: {oom_lines[:3]}")

    new_faults = 0
    fault_lines: list[str] = []
    journal_checked = cursor is not None
    journal_error = cursor_err
    if cursor:
        try:
            new_faults, fault_lines = journal_faults_since(cursor)
        except Exception as exc:  # noqa: BLE001
            journal_checked = False
            journal_error = str(exc)
    if not journal_checked or cursor is None:
        failures.append(f"kernel journal fault delta not verified ({journal_error})")
    if new_faults > 0:
        failures.append(f"{new_faults} new kernel GPU fault lines")

    caps = (health or {}).get("capabilities") or {}
    wide_mask = _as_bool01(caps.get("wide_mask"))
    slot_chunk = _as_bool01(caps.get("slot_chunk"))
    if slots > 1 and caps:
        if wide_mask is False:
            failures.append("health capability wide_mask=False")
        if slot_chunk is False:
            failures.append("health capability slot_chunk=False")

    ttfts = [r["ttft_s"] for r in requests if r.get("ttft_s") is not None]
    lats = [r["latency_s"] for r in requests if r.get("latency_s") is not None]
    return {
        "mode": mode,
        "kv": kv_eff,
        "slots": slots,
        "ctx": args.ctx,
        "gen_tokens": args.gen_tokens,
        "stream": bool(args.server_stream),
        "cmd": cmd,
        "base_url": base_url,
        "health_ready_s": round(ready_s, 3) if ready_s is not None else None,
        "health_status": (health or {}).get("status"),
        "health_slots": (health or {}).get("slots"),
        "continuous_batching": (health or {}).get("continuous_batching"),
        "wide_mask": wide_mask,
        "slot_chunk": slot_chunk,
        "capabilities": caps,
        "wall_s": round(wall_s, 4) if wall_s is not None else None,
        "aggregate_tok_s": aggregate_tok_s,
        "total_completion_tokens": total_completion_tokens,
        "mean_ttft_s": round(statistics.mean(ttfts), 4) if ttfts else None,
        "max_ttft_s": round(max(ttfts), 4) if ttfts else None,
        "mean_latency_s": round(statistics.mean(lats), 4) if lats else None,
        "max_latency_s": round(max(lats), 4) if lats else None,
        "requests": requests,
        "oom_detected": bool(oom_lines),
        "new_gpu_faults": new_faults,
        "gpu_fault_lines": fault_lines[:10],
        "journal_checked": journal_checked and cursor is not None,
        "journal_error": journal_error,
        "gpu_fault_abort": gpu_fault_abort,
        "server_log": str(log_f_closed_path),
        "server_log_tail": stderr_like_text[-2000:],
        "pass": not failures and new_faults == 0,
        "failures": failures,
    }


def run_server_section(args: argparse.Namespace, log_root: Path) -> dict[str, Any]:
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    mode = args.server_mode or (modes[0] if modes else "lossless")
    server_slots = parse_csv_ints(args.server_slots, "--server-slots", min_val=1)
    runs = []
    fault_aborted = False
    for s in server_slots:
        runs.append(run_server_arm(args, slots=s, mode=mode, log_dir=log_dir_for(args, log_root, "server")))
        last = runs[-1]
        print(
            f"[server] S={s}: agg={last['aggregate_tok_s']} tok/s, wall={last['wall_s']}s, "
            f"mean_ttft={last['mean_ttft_s']}s, faults={last['new_gpu_faults']}, pass={last['pass']}",
            flush=True,
        )
        if last["new_gpu_faults"] > 0 or last.get("gpu_fault_abort"):
            fault_aborted = True
            break
    return {
        "mode": mode,
        "runs": runs,
        "aborted_on_gpu_fault": fault_aborted,
        "pass": bool(runs) and not fault_aborted and all(r["pass"] for r in runs),
    }


# --------------------------- 128K hybrid KV smoke ---------------------------


def evaluate_hybrid128k_arm(
    arm: dict[str, Any],
    *,
    expected_ctx: int = 131072,
    expected_kv: str = "q8_0",
    expected_slots: int = 8,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Qualify 128K hybrid KV arm on observed ctx/kv/slots/VRAM and separate allocated capacity from full history (#711)."""
    out = dict(arm)
    failures = list(out.get("failures") or [])
    obs_ctx = out.get("observed_ctx")
    obs_kv = out.get("observed_kv")
    obs_slots = out.get("observed_slots")
    if obs_ctx is None:
        msg = f"hybrid smoke missing observed ctx (expected {expected_ctx})"
        if msg not in failures:
            failures.append(msg)
    elif obs_ctx != expected_ctx:
        msg = f"hybrid smoke observed ctx={obs_ctx} != {expected_ctx}"
        if msg not in failures:
            failures.append(msg)
    if obs_kv is None:
        msg = f"hybrid smoke missing observed kv (expected {expected_kv})"
        if msg not in failures:
            failures.append(msg)
    elif normalize_kv(obs_kv) != expected_kv:
        msg = f"hybrid smoke observed kv={obs_kv} != {expected_kv}"
        if msg not in failures:
            failures.append(msg)
    if obs_slots is None:
        msg = f"hybrid smoke missing observed slots (expected {expected_slots})"
        if msg not in failures:
            failures.append(msg)
    elif obs_slots != expected_slots:
        msg = f"hybrid smoke observed slots={obs_slots} != {expected_slots}"
        if msg not in failures:
            failures.append(msg)
    if out.get("vram_gib") is None:
        failures.append("hybrid smoke missing VRAM GiB measurement")

    prompt_len = out.get("prefill_prompt_len")
    gen_tok = out.get("gen_tokens")
    occupied_pos = (prompt_len + gen_tok) if (prompt_len is not None and gen_tok is not None) else None
    is_full_history = bool(occupied_pos is not None and occupied_pos >= expected_ctx)
    out["allocated_ctx"] = obs_ctx
    out["prompt_len_per_slot"] = prompt_len
    out["occupied_positions_per_slot"] = occupied_pos
    out["is_full_history_128k"] = is_full_history
    out["capacity_scope"] = "full_history_128k" if is_full_history else "allocated_capacity_short_decode"
    if extra_env is not None:
        out["env_overrides"] = dict(extra_env)
    out["failures"] = failures
    out["pass"] = not failures
    return out


def run_hybrid128k_section(args: argparse.Namespace, log_root: Path) -> dict[str, Any]:
    gen_smoke = min(args.gen_tokens, args.hybrid_gen_tokens)
    extra_env = {"B70_MUSE_HYBRID_KV": "1", "B70_MUSE_HOST_EMBED": "1"}
    label = f"hybrid128k_{args.hybrid_mode}_s8_kvq8_0_ctx131072"
    print(f"[hybrid128k] running S=8 ctx=131072 kv=q8_0 mode={args.hybrid_mode} gen={gen_smoke} ...", flush=True)
    raw_arm = run_wide_arm(
        args, label=label, mode=args.hybrid_mode, kv="q8_0", slots=8, wide_bench=8,
        ctx=131072, gen_tokens=gen_smoke, log_dir=log_dir_for(args, log_root, "hybrid128k"),
        extra_env=extra_env,
    )
    arm = evaluate_hybrid128k_arm(
        raw_arm, expected_ctx=131072, expected_kv="q8_0", expected_slots=8, extra_env=extra_env,
    )
    print(
        f"[hybrid128k] agg={arm['agg_tok_s']} tok/s, vram={arm['vram_gib']} GiB, oom={arm['oom_detected']}, "
        f"scope={arm['capacity_scope']}, faults={arm['new_gpu_faults']}, pass={arm['pass']}",
        flush=True,
    )
    return {
        "env_overrides": extra_env,
        "capacity_scope": arm["capacity_scope"],
        "is_full_history_128k": arm["is_full_history_128k"],
        "runs": [arm],
        "pass": arm["pass"],
    }


# --------------------------- Markdown rendering ---------------------------


def _fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def render_md(receipt: dict[str, Any]) -> str:
    cfg = receipt["config"]
    lines = [
        "# Wave-2AN Muse Glimmer 1.5 Multi-Slot Benchmark & Parity",
        "",
        f"- **Overall pass:** `{receipt['pass']}`",
        f"- **Timestamp (UTC):** {receipt['timestamp_utc']}",
        f"- **Host:** `{receipt['host']}` | elapsed `{receipt['elapsed_s']:.1f}s`",
        f"- **Cards / ctx / KV / modes / slots:** `{cfg['cards']}` / `{cfg['ctx']}` / `{cfg['kv']}` / `{cfg['modes']}` / `{cfg['slots_list']}`",
        f"- **New kernel GPU faults (`total_new_gpu_faults`):** `{receipt['total_new_gpu_faults']}` "
        f"(journal_checked=`{receipt['journal_checked']}`)",
        f"- **LD_LIBRARY_PATH passed through:** `{receipt['ld_library_path_present']}`",
    ]
    if receipt.get("fatal_error"):
        lines.append(f"- **FATAL ERROR:** `{receipt['fatal_error']}`")
    for skip in receipt.get("skipped_sections", []):
        lines.append(f"- **SKIPPED:** {skip}")

    sec = receipt["sections"]
    if "wide" in sec:
        w = sec["wide"]
        lines += [
            "",
            "## 1. Wide `--wide-bench` Decode & Parity",
            "",
            "| Mode | S | KV | Load (s) | VRAM (GiB) | Prefill (ms) | Agg tok/s | Slot tok/s | ms/step | Parity match | Exact slots | wide_mask/slot_chunk | Faults | Pass |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
        ]
        for r in w["runs"]:
            p = r.get("parity") or {}
            exact = f"{p.get('exact_slots', '-')}/{p.get('expected_slots', '-')}" if p else "-"
            cap_pair = f"{r['wide_mask'] if r['wide_mask'] is not None else '-'}/{r['slot_chunk'] if r['slot_chunk'] is not None else '-'}"
            fault_str = "unverified" if r.get("new_gpu_faults") is None else str(r["new_gpu_faults"])
            lines.append(
                f"| {r['mode']} | {r['slots']} | {r['kv']} | {_fmt(r['load_s'])} | {_fmt(r['vram_gib'])} | "
                f"{_fmt(r['prefill_ms'])} | {_fmt(r['agg_tok_s'])} | {_fmt(r['slot_tok_s'])} | {_fmt(r['ms_per_step'])} | "
                f"{_fmt(r['parity_match_pct'])}% | {exact} | {cap_pair} | {fault_str} | `{r['pass']}` |"
            )
            if r.get("failures"):
                lines.append(f"  - FAIL `{r['label']}`: " + "; ".join(r["failures"]))
        if w.get("s1_baseline_comparison"):
            lines += [
                "",
                "### Speedup vs S=1 baseline (focus S=4,5,8 and other S>1)",
                "",
                "| Mode | S | S=1 agg tok/s | S agg tok/s | Speedup vs S=1 |",
                "|---|---:|---:|---:|---:|",
            ]
            for row in w["s1_baseline_comparison"]:
                sp = f"{row['speedup_vs_s1']:.3f}x" if row["speedup_vs_s1"] is not None else "-"
                lines.append(
                    f"| {row['mode']} | {row['slots']} | {_fmt(row['s1_agg_tok_s'])} | {_fmt(row['agg_tok_s'])} | {sp} |"
                )

    if "server" in sec:
        sv = sec["server"]
        lines += [
            "",
            f"## 2. HTTP Continuous Batching Smoke (`universal_server.py --mode {sv['mode']}`)",
            "",
            "| S | Stream | Wall (s) | Agg tok/s | Mean TTFT (s) | Max TTFT (s) | Mean latency (s) | Completion toks | wide_mask/slot_chunk | Faults | Pass |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
        ]
        for r in sv["runs"]:
            wm = r["wide_mask"]
            sc = r["slot_chunk"]
            wm_s = "-" if wm is None else str(int(wm))
            sc_s = "-" if sc is None else str(int(sc))
            lines.append(
                f"| {r['slots']} | {r['stream']} | {_fmt(r['wall_s'])} | {_fmt(r['aggregate_tok_s'])} | "
                f"{_fmt(r['mean_ttft_s'], 3)} | {_fmt(r['max_ttft_s'], 3)} | {_fmt(r['mean_latency_s'], 3)} | "
                f"{r['total_completion_tokens']} | {wm_s}/{sc_s} | {r['new_gpu_faults']} | `{r['pass']}` |"
            )
            if r.get("failures"):
                for f in r["failures"]:
                    lines.append(f"  - FAIL: {f}")
        req_rows = [r for arm in sv["runs"] for r in arm["requests"]]
        if req_rows:
            lines += ["", "<details><summary>Per-request details</summary>", "",
                      "| S | Slot | HTTP | Prompt toks | Target words | Completion toks | TTFT (s) | Latency (s) | Finish | Preview |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
            for arm in sv["runs"]:
                for r in arm["requests"]:
                    prev = (r.get("text_preview") or "").replace("|", "\\|").replace("\n", " ")[:80]
                    lines.append(
                        f"| {arm['slots']} | {r['slot_index']} | {r.get('http_status')} | {_fmt(r.get('prompt_tokens'))} | "
                        f"{r.get('target_prompt_words')} | {_fmt(r.get('completion_tokens'))} | {_fmt(r.get('ttft_s'), 3)} | "
                        f"{_fmt(r.get('latency_s'), 3)} | {r.get('finish_reason') or '-'} | {prev} |"
                    )
            lines += ["", "</details>"]

    if "hybrid128k" in sec:
        h = sec["hybrid128k"]
        lines += [
            "",
            "## 3. 128K Hybrid KV Allocated-Capacity + Short-Decode Smoke (`S=8, ctx=131072, kv=q8_0, B70_MUSE_HYBRID_KV=1, B70_MUSE_HOST_EMBED=1`; NOT full 128K occupied history unless `capacity_scope=full_history_128k`)",
            "",
            "| Mode | S | Allocated ctx | Prompt len | Occupied pos | Capacity scope | KV | Load (s) | VRAM (GiB) | Agg tok/s | ms/step | OOM | Faults | Pass |",
            "|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---|---:|---|",
        ]
        for r in h["runs"]:
            fault_str = "unverified" if r.get("new_gpu_faults") is None else str(r["new_gpu_faults"])
            lines.append(
                f"| {r['mode']} | {r['slots']} | {r.get('allocated_ctx', r.get('observed_ctx'))} | "
                f"{_fmt(r.get('prompt_len_per_slot'), 0)} | {_fmt(r.get('occupied_positions_per_slot'), 0)} | "
                f"`{r.get('capacity_scope', 'allocated_capacity_short_decode')}` | {r['observed_kv']} | {_fmt(r['load_s'])} | "
                f"{_fmt(r['vram_gib'])} | {_fmt(r['agg_tok_s'])} | {_fmt(r['ms_per_step'])} | {r['oom_detected']} | "
                f"{fault_str} | `{r['pass']}` |"
            )
            for f in r.get("failures", []):
                lines.append(f"  - FAIL: {f}")

    return "\n".join(lines) + "\n"


# --------------------------- CLI ---------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Wave-2AN Muse Glimmer 1.5 multi-slot plain decode + slot-chunk prefill benchmark (Phase A, no drafter).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--binary", default=DEFAULT_BINARY, help="Path to b70_engine binary")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to Muse Glimmer GGUF (env B70_MUSE_MODEL)")
    ap.add_argument("--cards", default="0", help="Cards passed as --cards (e.g. 0)")
    ap.add_argument("--kv", default="f16", help="KV dtype for wide/server runs (lossless always uses f16)")
    ap.add_argument("--modes", default="lossless,balanced", help="Comma-separated quality modes for wide runs")
    ap.add_argument("--slots-list", default="1,2,4,5,8", help="Comma-separated slot counts for wide runs")
    ap.add_argument("--gen-tokens", type=int, default=64, help="Generated tokens per slot/request")
    ap.add_argument("--ctx", type=int, default=8192, help="Context size for wide and server runs")
    ap.add_argument("--run-server-smoke", action="store_true",
                    help="Run HTTP server smoke as part of --section all (or use --section server)")
    ap.add_argument("--run-128k-hybrid-smoke", action="store_true",
                    help="Run 128K hybrid KV smoke as part of --section all (or use --section hybrid128k)")
    ap.add_argument("--out-json", default="/tmp/bench_muse_multislot.json", help="JSON receipt output path")
    ap.add_argument("--out-md", default="/tmp/bench_muse_multislot.md", help="Markdown summary output path")
    ap.add_argument("--timeout-s", type=float, default=300.0, help="Per-arm / per-request / server-ready timeout in seconds")
    ap.add_argument("--section", choices=("all", "wide", "server", "hybrid128k"), default="all",
                    help="Which section(s) to run")

    ap.add_argument("--s1-baseline", action="store_true",
                    help="Ensure S=1 baseline is included and emphasize S=4,5,8 speedup vs S=1")
    # Wide extras
    ap.add_argument("--server-slots", default="4,8", help="Comma-separated slot counts for HTTP server smoke")
    ap.add_argument("--server-mode", default=None, help="Mode for HTTP server smoke (default: first mode in --modes)")
    ap.add_argument("--server-stream", action=argparse.BooleanOptionalAction, default=True,
                    help="Use streaming SSE with include_usage for server smoke (--no-server-stream for non-streaming)")
    ap.add_argument("--server-reasoning-effort", default="low",
                    help="reasoning_effort sent on HTTP server smoke requests (empty string omits field)")
    ap.add_argument("--hybrid-gen-tokens", type=int, default=16,
                    help="Short smoke decode token count for hybrid128k section")
    ap.add_argument("--hybrid-mode", default="balanced", help="Quality mode for hybrid128k section")
    ap.add_argument("--self-test", action="store_true",
                    help="Run pure-CPU synthetic collector self-tests (no GPU, journal, or live server)")
    return ap


def run_self_test() -> int:
    """Pure synthetic collector fixtures covering #711 (no GPU, journal, or live server access)."""
    checks = 0
    failures = 0

    def ck(ok: bool, msg: str) -> None:
        nonlocal checks, failures
        checks += 1
        if not ok:
            failures += 1
            print(f"SELF_TEST_FAIL: {msg}", flush=True)

    def _wide_stdout(
        *, b: int, slots: int, gen: int, ctx: int = 8192, kv: str = "f16", tp: int = 1, prompt_len: int = 4,
        decode_slots: int | None = None, decode_ctx: int | None = None, decode_kv: str | None = None, decode_tp: int | None = None,
        parity_slots_end: int | None = None, parity_steps: int | None = None, parity_gen_steps: int | None = None,
        matched: int | None = None, total: int | None = None, exact_slots: int | None = None,
        expected_slots: int | None = None, parity_status: str = "EXACT PASS",
        include_parity: bool = True, extra_lines: list[str] | None = None,
        omit_ready_ctx: bool = False, omit_ready_kv: bool = False, omit_decode_ctx_kv: bool = False,
        decode_tokens_override: int | None = None, gen_reported_override: int | None = None,
    ) -> list[str]:
        ready_parts = ["@@READY arch=muse-glimmer"]
        if not omit_ready_ctx:
            ready_parts.append(f"ctx={ctx}")
        if not omit_ready_kv:
            ready_parts.append(f"kv={kv}")
        ready_parts.append(f"slots={slots} tp={tp}")
        d_slots = slots if decode_slots is None else decode_slots
        d_ctx = ctx if decode_ctx is None else decode_ctx
        d_kv = kv if decode_kv is None else decode_kv
        d_tp = tp if decode_tp is None else decode_tp
        br_parts = [f"tp={d_tp} slots={d_slots} mtp=0"]
        if not omit_decode_ctx_kv:
            br_parts.insert(0, f"kv={d_kv}")
            br_parts.append(f"ctx={d_ctx}")
        dec_gen = gen if gen_reported_override is None else gen_reported_override
        dec_toks = (b * gen) if decode_tokens_override is None else decode_tokens_override
        lines = [
            " ".join(ready_parts),
            "@@CAP wide_mask=1 slot_chunk=1",
            f"WIDE_PREFILL B={b} P={prompt_len} ({b * prompt_len} tok) in 12.5 ms ({b * prompt_len * 1000.0 / 12.5:.2f} agg tok/s)",
            f"WIDE_DECODE B={b} gen={dec_gen} ({dec_toks} tok) in 1000.0 ms | {float(dec_toks):.2f} agg tok/s | {float(dec_gen):.2f} tok/s/slot | {1000.0 / max(dec_gen, 1):.2f} ms/step [{' '.join(br_parts)}]",
        ]
        if include_parity:
            pe = (b - 1) if parity_slots_end is None else parity_slots_end
            ps = gen if parity_steps is None else parity_steps
            gs = gen if parity_gen_steps is None else parity_gen_steps
            es = b if expected_slots is None else expected_slots
            xs = b if exact_slots is None else exact_slots
            tot = es * (ps + 1) if total is None else total
            mat = tot if matched is None else matched
            pct = (100.0 * mat / tot) if tot > 0 else 0.0
            lines.append(
                f"WIDE_PARITY slots=0..{pe} steps={ps}/{gs} | tokens={mat}/{tot} ({pct:.2f}%) | exact_slots={xs}/{es} [{parity_status}]"
            )
        if extra_lines:
            lines.extend(extra_lines)
        return lines

    def _stderr(ctx: int = 8192, slots: int = 8, kv: str = "f16", vram: float = 20.5, *, tp: int = 1, omit_loaded: bool = False, oom: bool = False) -> str:
        lines: list[str] = []
        if not omit_loaded:
            lines.append(f"[b70_engine] Loaded Muse (arch=muse-glimmer, TP={tp}) | ctx={ctx} slots={slots} kv={kv} | VRAM={vram:.2f} GiB | 4.20s")
            lines.append("load phases: mmap=0.10s upload=4.10s total=4.20s")
        else:
            lines.append(f"VRAM={vram:.2f} GiB")
        if oom:
            lines.append("ERROR: out of memory allocating KV cache")
        return "\n".join(lines) + "\n"

    def _eval_w(stdout_lines: list[str], stderr_text: str, *, mode: str = "lossless", kv: str = "f16",
                slots: int = 8, b: int = 8, ctx: int = 8192, gen: int = 64, expected_tp: int = 1, rc: int = 0,
                journal_checked: bool = True, new_faults: int = 0, label: str = "syn") -> dict[str, Any]:
        return evaluate_wide_arm(
            stdout_lines=stdout_lines, stderr_text=stderr_text, label=label, mode=mode,
            kv_requested=kv, kv_effective=("f16" if mode == "lossless" else kv), kv_override_note=None,
            slots=slots, wide_bench=b, ctx=ctx, gen_tokens=gen, expected_tp=expected_tp, rc=rc, timed_out=False,
            run_error=None, gpu_fault_abort=False, wall_s=5.0,
            journal_checked=journal_checked, journal_error=(None if journal_checked else "journalctl denied"),
            new_faults=new_faults, fault_lines=(["xe Fault response"] if new_faults else []),
            timeout_s=300.0, cmd=["b70_engine"], engine_cmd=["b70_engine"],
            stdout_path="/tmp/syn.out", stderr_path="/tmp/syn.err",
        )

    # 1. Valid full 9-arm Lossless matrix (3 quants x S=2,4,8, gen=64 -> aggregate 2,730/2,730 matched IDs).
    nine_arms: list[dict[str, Any]] = []
    for quant in ("q5", "q4", "gsq"):
        for s in (2, 4, 8):
            arm = _eval_w(_wide_stdout(b=s, slots=s, gen=64), _stderr(slots=s), slots=s, b=s, gen=64, label=f"{quant}_s{s}")
            nine_arms.append(arm)
    agg_matched = sum(a["parity"]["matched_tokens"] for a in nine_arms)
    agg_total = sum(a["parity"]["total_tokens"] for a in nine_arms)
    ck(len(nine_arms) == 9 and all(a["pass"] and a["exactness_qualification"] == "lossless_exact_verified" for a in nine_arms)
       and agg_matched == 2730 and agg_total == 2730,
       "valid 9-arm Lossless matrix passes with exact 2,730/2,730 bound IDs")

    # 2. Truncated parity summary (8/8 reported steps when requested gen=64) MUST FAIL.
    trunc = _eval_w(_wide_stdout(b=8, slots=8, gen=64, parity_steps=8, parity_gen_steps=8, matched=72, total=72), _stderr(slots=8))
    ck(not trunc["pass"] and trunc["parity_exact_pass"] is False and trunc["exactness_qualification"] == "lossless_exact_failed",
       "truncated parity summary (8/8 steps for requested gen=64) rejected")

    # 3. Wrong-slot parity summary (4/4 slots when requested B=8) MUST FAIL.
    wrong_slots = _eval_w(
        _wide_stdout(b=8, slots=8, gen=64, parity_slots_end=3, exact_slots=4, expected_slots=4, matched=260, total=260),
        _stderr(slots=8),
    )
    ck(not wrong_slots["pass"] and wrong_slots["parity_exact_pass"] is False,
       "wrong-slot parity summary (4/4 slots for requested B=8) rejected")

    # 4. Inconsistent parity summary (519/520 matched tokens despite EXACT PASS) MUST FAIL.
    inconsistent = _eval_w(_wide_stdout(b=8, slots=8, gen=64, matched=519, total=520, parity_status="EXACT PASS"), _stderr(slots=8))
    ck(not inconsistent["pass"] and inconsistent["parity"]["exact_pass"] is False and inconsistent["parity_exact_pass"] is False,
       "inconsistent 519/520 parity summary claiming EXACT PASS rejected")

    # 5. Duplicate/contradictory WIDE_PARITY and WIDE_DECODE summaries MUST FAIL.
    dup_parity = _eval_w(
        _wide_stdout(
            b=8, slots=8, gen=64,
            extra_lines=["WIDE_PARITY slots=0..7 steps=64/64 | tokens=519/520 (99.81%) | exact_slots=7/8 [DIFF]"],
        ),
        _stderr(slots=8),
    )
    ck(not dup_parity["pass"] and dup_parity["wide_parity_count"] == 2 and dup_parity["parity_exact_pass"] is False,
       "duplicate/contradictory WIDE_PARITY summaries rejected")
    dup_decode = _eval_w(
        _wide_stdout(
            b=8, slots=8, gen=64,
            extra_lines=["WIDE_DECODE B=8 gen=64 (512 tok) in 900.0 ms | 568.89 agg tok/s | 71.11 tok/s/slot | 14.06 ms/step [kv=f16 tp=1 slots=8 ctx=8192 mtp=0]"],
        ),
        _stderr(slots=8),
    )
    ck(not dup_decode["pass"] and dup_decode["wide_decode_count"] == 2,
       "duplicate WIDE_DECODE summaries rejected")

    # 6. Missing WIDE_PARITY on Lossless MUST FAIL; Balanced throughput-only arm explicitly unqualified for exactness.
    miss_parity = _eval_w(_wide_stdout(b=8, slots=8, gen=64, include_parity=False), _stderr(slots=8))
    ck(not miss_parity["pass"] and miss_parity["exactness_qualification"] == "lossless_exact_failed",
       "missing WIDE_PARITY on Lossless arm rejected")
    bal_arm = _eval_w(
        _wide_stdout(b=8, slots=8, gen=64, include_parity=False),
        _stderr(slots=8), mode="balanced", kv="f16",
    )
    ck(bal_arm["pass"] and bal_arm["exactness_qualification"] == "unqualified_throughput_only",
       "non-Lossless throughput-only arm passes while marked unqualified_throughput_only")

    # 7. WIDE_DECODE gen/token-count binding + missing/mismatched ctx/kv MUST FAIL.
    bad_dec_toks = _eval_w(_wide_stdout(b=8, slots=8, gen=64, decode_tokens_override=256), _stderr(slots=8))
    ck(not bad_dec_toks["pass"], "WIDE_DECODE decode_tokens != B*gen rejected")
    bad_dec_gen = _eval_w(_wide_stdout(b=8, slots=8, gen=64, gen_reported_override=32), _stderr(slots=8))
    ck(not bad_dec_gen["pass"], "WIDE_DECODE gen_reported != requested gen rejected")
    miss_ctx_kv = _eval_w(
        _wide_stdout(b=8, slots=8, gen=64, omit_ready_ctx=True, omit_ready_kv=True, omit_decode_ctx_kv=True),
        _stderr(slots=8, omit_loaded=True),
    )
    ck(not miss_ctx_kv["pass"] and miss_ctx_kv["observed_ctx"] is None and miss_ctx_kv["observed_kv"] is None,
       "missing observed ctx/kv on wide arm rejected")
    mismatch_ctx_kv = _eval_w(_wide_stdout(b=8, slots=8, gen=64, ctx=4096, kv="q8_0"), _stderr(ctx=4096, slots=8, kv="q8_0"))
    ck(not mismatch_ctx_kv["pass"], "mismatched observed ctx/kv on wide arm rejected")

    # 7b. #711 conflicting-source identity checks: READY vs WIDE_DECODE vs Loaded MUST mutually agree and match requested tp!
    conflict_slots = _eval_w(
        _wide_stdout(b=8, slots=8, gen=64, decode_slots=4),
        _stderr(slots=8),
    )
    ck(not conflict_slots["pass"] and any("conflicting observed slots" in f for f in conflict_slots["failures"]),
       "conflicting slots between READY (8) and WIDE_DECODE (4) rejected")
    conflict_ctx = _eval_w(
        _wide_stdout(b=8, slots=8, gen=64, ctx=131072, kv="q8_0", decode_ctx=4096, include_parity=False),
        _stderr(ctx=131072, slots=8, kv="q8_0"),
        mode="balanced", kv="q8_0", ctx=131072,
    )
    ck(not conflict_ctx["pass"] and any("conflicting observed ctx" in f for f in conflict_ctx["failures"]),
       "conflicting ctx between READY (131072) and WIDE_DECODE (4096) rejected")
    conflict_kv = _eval_w(
        _wide_stdout(b=8, slots=8, gen=64, ctx=131072, kv="q8_0", decode_kv="f16", include_parity=False),
        _stderr(ctx=131072, slots=8, kv="q8_0"),
        mode="balanced", kv="q8_0", ctx=131072,
    )
    ck(not conflict_kv["pass"] and any("conflicting observed kv" in f for f in conflict_kv["failures"]),
       "conflicting kv between READY (q8_0) and WIDE_DECODE (f16) rejected")
    conflict_tp = _eval_w(
        _wide_stdout(b=8, slots=8, gen=64, tp=1, decode_tp=2),
        _stderr(slots=8, tp=1),
        expected_tp=1,
    )
    ck(not conflict_tp["pass"] and any("conflicting observed tp" in f for f in conflict_tp["failures"]),
       "conflicting tp between READY (1) and WIDE_DECODE (2) rejected")
    conflict_all3 = _eval_w(
        _wide_stdout(b=8, slots=8, gen=64, ctx=131072, kv="q8_0", decode_slots=4, decode_ctx=4096, decode_kv="f16", include_parity=False),
        _stderr(ctx=131072, slots=8, kv="q8_0"),
        mode="balanced", kv="q8_0", ctx=131072,
    )
    ck(not conflict_all3["pass"]
       and any("conflicting observed slots" in f for f in conflict_all3["failures"])
       and any("conflicting observed ctx" in f for f in conflict_all3["failures"])
       and any("conflicting observed kv" in f for f in conflict_all3["failures"]),
       "combined READY (slots=8 ctx=131072 kv=q8_0) vs WIDE_DECODE (slots=4 ctx=4096 kv=f16) conflict rejected")
    wrong_tp = _eval_w(
        _wide_stdout(b=8, slots=8, gen=64, tp=2),
        _stderr(slots=8, tp=2),
        expected_tp=1,
    )
    ck(not wrong_tp["pass"] and any("observed tp" in f and "!= requested 1" in f for f in wrong_tp["failures"]),
       "agreed observed tp=2 != requested tp=1 rejected")
    ok_tp2 = _eval_w(
        _wide_stdout(b=8, slots=8, gen=64, tp=2),
        _stderr(slots=8, tp=2),
        expected_tp=2,
    )
    ck(ok_tp2["pass"] and ok_tp2["observed_tp"] == 2,
       "agreed observed tp=2 == requested tp=2 passes")
    conflict_loaded = _eval_w(
        _wide_stdout(b=8, slots=8, gen=64, ctx=8192, kv="f16", tp=1),
        _stderr(ctx=4096, slots=8, kv="f16", tp=1),
        expected_tp=1,
    )
    ck(not conflict_loaded["pass"] and any("conflicting observed ctx" in f for f in conflict_loaded["failures"]),
       "conflicting ctx between stderr Loaded (4096) and READY/WIDE_DECODE (8192) rejected")

    # 7c. #711 strict parser hardening:
    #     (a) multiple contradictory @@READY lines rejected (not first-wins);
    #     (b) contradictory duplicate keys inside @@READY or WIDE_DECODE [...] rejected (not last-wins);
    #     (c) present-but-malformed slots=bad, ctx=bad, tp=bad rejected even when READY/Loaded are valid;
    #     (d) genuinely absent old-banner WIDE_DECODE fields still fall back cleanly to READY/Loaded.
    dup_ready = _eval_w(
        _wide_stdout(
            b=8, slots=8, gen=64,
            extra_lines=["@@READY arch=muse-glimmer ctx=4096 kv=q8_0 slots=4 tp=2"],
        ),
        _stderr(slots=8),
    )
    ck(not dup_ready["pass"] and any("contradictory duplicate @@READY" in f for f in dup_ready["failures"]),
       "multiple contradictory @@READY lines rejected instead of first-wins")

    dup_kv_ready_lines = _wide_stdout(b=8, slots=8, gen=64)
    dup_kv_ready_lines[0] = "@@READY arch=muse-glimmer ctx=8192 kv=f16 slots=4 slots=8 tp=1"
    dup_kv_ready = _eval_w(dup_kv_ready_lines, _stderr(slots=8))
    ck(not dup_kv_ready["pass"] and any("contradictory duplicate key 'slots'" in f for f in dup_kv_ready["failures"]),
       "contradictory duplicate key in @@READY rejected instead of last-wins")

    dup_kv_dec_lines = _wide_stdout(b=8, slots=8, gen=64)
    dup_kv_dec_lines[3] = dup_kv_dec_lines[3].replace("ctx=8192", "ctx=4096 ctx=8192")
    dup_kv_dec = _eval_w(dup_kv_dec_lines, _stderr(slots=8))
    ck(not dup_kv_dec["pass"] and any("contradictory duplicate key 'ctx'" in f for f in dup_kv_dec["failures"]),
       "contradictory duplicate key in WIDE_DECODE bracket rejected instead of last-wins")

    kv_direct_rejected = False
    try:
        parse_kv_fields("slots=4 slots=8")
    except ValueError:
        kv_direct_rejected = True
    ck(kv_direct_rejected, "parse_kv_fields directly raises ValueError on contradictory duplicate keys")

    malformed_dec_lines = _wide_stdout(b=8, slots=8, gen=64)
    malformed_dec_lines[3] = (
        "WIDE_DECODE B=8 gen=64 (512 tok) in 1000.0 ms | 512.00 agg tok/s | 64.00 tok/s/slot | "
        "15.62 ms/step [kv=f16 tp=bad slots=bad ctx=bad mtp=0]"
    )
    malformed_dec = _eval_w(malformed_dec_lines, _stderr(slots=8))
    ck(not malformed_dec["pass"]
       and any("malformed WIDE_DECODE tp='bad'" in f for f in malformed_dec["failures"])
       and any("malformed WIDE_DECODE slots='bad'" in f for f in malformed_dec["failures"])
       and any("malformed WIDE_DECODE ctx='bad'" in f for f in malformed_dec["failures"]),
       "present-but-malformed slots=bad, ctx=bad, tp=bad in WIDE_DECODE rejected even when READY/Loaded are valid")

    malformed_ready_lines = _wide_stdout(b=8, slots=8, gen=64)
    malformed_ready_lines[0] = "@@READY arch=muse-glimmer ctx=bad kv=f16 slots=bad tp=bad"
    malformed_ready = _eval_w(malformed_ready_lines, _stderr(slots=8))
    ck(not malformed_ready["pass"]
       and any("malformed READY ctx='bad'" in f for f in malformed_ready["failures"])
       and any("malformed READY slots='bad'" in f for f in malformed_ready["failures"])
       and any("malformed READY tp='bad'" in f for f in malformed_ready["failures"]),
       "present-but-malformed slots=bad, ctx=bad, tp=bad in @@READY rejected")

    # Genuinely absent old-banner WIDE_DECODE fields (e.g. legacy [kv=f16 mtp=0] omitting slots/ctx/tp)
    # MUST still fall back cleanly to valid READY and stderr Loaded!
    old_banner_lines = _wide_stdout(b=8, slots=8, gen=64)
    old_banner_lines[3] = (
        "WIDE_DECODE B=8 gen=64 (512 tok) in 1000.0 ms | 512.00 agg tok/s | 64.00 tok/s/slot | "
        "15.62 ms/step [kv=f16 mtp=0]"
    )
    old_banner_ok = _eval_w(old_banner_lines, _stderr(slots=8))
    ck(old_banner_ok["pass"] and old_banner_ok["observed_slots"] == 8 and old_banner_ok["observed_ctx"] == 8192
       and old_banner_ok["observed_tp"] == 1,
       "genuinely absent old-banner WIDE_DECODE slots/ctx/tp still fall back cleanly to READY/Loaded")

    # 8. Hybrid 128K allocated-capacity vs full-history labeling + missing/mismatched ctx/kv.
    hyb_raw = _eval_w(
        _wide_stdout(b=8, slots=8, gen=16, ctx=131072, kv="q8_0", prompt_len=4, include_parity=False),
        _stderr(ctx=131072, slots=8, kv="q8_0", vram=29.2),
        mode="balanced", kv="q8_0", slots=8, b=8, ctx=131072, gen=16, label="hyb_ok",
    )
    hyb_ok = evaluate_hybrid128k_arm(hyb_raw, expected_ctx=131072, expected_kv="q8_0", expected_slots=8)
    ck(hyb_ok["pass"] and hyb_ok["capacity_scope"] == "allocated_capacity_short_decode"
       and hyb_ok["is_full_history_128k"] is False
       and hyb_ok["prompt_len_per_slot"] == 4 and hyb_ok["occupied_positions_per_slot"] == 20
       and hyb_ok["allocated_ctx"] == 131072,
       "hybrid128k short-decode arm passes and labels allocated_capacity_short_decode (not full 128K history)")
    hyb_miss_ctx = evaluate_hybrid128k_arm({**hyb_raw, "observed_ctx": None, "observed_kv": None}, expected_ctx=131072, expected_kv="q8_0", expected_slots=8)
    ck(not hyb_miss_ctx["pass"] and any("missing observed ctx" in f for f in hyb_miss_ctx["failures"])
       and any("missing observed kv" in f for f in hyb_miss_ctx["failures"]),
       "hybrid128k rejects missing observed ctx/kv")

    # 9. S=1 baseline: clean case, unreadable journal (unverified, not 0 faults, excluded from ratios), nonzero exit, OOM, missing ctx/kv.
    def _eval_s1(*, ctx: int = 8192, kv: str = "f16", gen: int = 64, rc: int = 0, journal_checked: bool = True,
                 new_faults: int = 0, omit_ready: bool = False, oom: bool = False, err_line: str | None = None) -> dict[str, Any]:
        so = [] if omit_ready else [f"@@READY arch=muse-glimmer ctx={ctx} kv={kv} slots=1 tp=1"]
        if err_line:
            so.append(err_line)
        so.extend(["@@FED 4 4 10.0", f"@@DONE {gen + 1} 2000.0"])
        se = _stderr(ctx=ctx, slots=1, kv=kv, vram=18.0, omit_loaded=omit_ready, oom=oom)
        return evaluate_s1_arm(
            stdout_lines=so, stderr_text=se, label="s1_syn", mode="balanced",
            kv_requested=kv, kv_effective=kv, ctx=ctx, gen_tokens=gen, rc=rc, timed_out=False,
            run_error=None, gpu_fault_abort=False, wall_s=3.0, prefill_ms=10.0, decode_ms=2000.0,
            dec_toks=(gen + 1), journal_checked=journal_checked,
            journal_error=(None if journal_checked else "journal unavailable"),
            new_faults=new_faults, fault_lines=(["xe Fault response"] if new_faults else []),
            timeout_s=300.0, stdout_path="/tmp/s1.out", stderr_path="/tmp/s1.err",
        )

    s1_clean = _eval_s1()
    ck(s1_clean["pass"] and s1_clean["fault_status"] == "verified_zero" and s1_clean["new_gpu_faults"] == 0
       and s1_clean["observed_ctx"] == 8192 and s1_clean["observed_kv"] == "f16" and s1_clean["observed_slots"] == 1,
       "clean S=1 baseline passes with verified observed identity and zero faults")
    s1_unver = _eval_s1(journal_checked=False)
    ck(not s1_unver["pass"] and s1_unver["fault_status"] == "unverified" and s1_unver["new_gpu_faults"] is None,
       "S=1 with unreadable journal is marked unverified (not 0 faults) and fails")
    s1_rc1 = _eval_s1(rc=1)
    ck(not s1_rc1["pass"] and any("nonzero returncode 1" in f for f in s1_rc1["failures"]),
       "S=1 with nonzero exit code fails")
    s1_oom = _eval_s1(oom=True)
    ck(not s1_oom["pass"] and s1_oom["oom_detected"] is True,
       "S=1 detects and fails on OOM stderr")
    s1_miss_id = _eval_s1(omit_ready=True)
    ck(not s1_miss_id["pass"] and s1_miss_id["observed_ctx"] is None and s1_miss_id["observed_kv"] is None,
       "S=1 rejects missing observed ctx/kv/slots instead of copying requested values")
    s1_err = _eval_s1(err_line="@@ERR bad token")
    ck(not s1_err["pass"] and bool(s1_err["engine_errors"]),
       "S=1 fails on parsed @@ERR engine error")

    # summarize_wide excludes unqualified S=1 from speedup ratios, includes clean S=1.
    sw_bad = summarize_wide([s1_unver, bal_arm], s1_baseline_flag=True)
    ck("balanced" not in sw_bad["s1_baselines"] and "balanced" not in sw_bad["speedups_vs_s1"]
       and "balanced" in sw_bad["excluded_unqualified_s1_modes"] and not sw_bad["pass"],
       "summarize_wide excludes unqualified S=1 baseline from speedup ratios")
    sw_ok = summarize_wide([s1_clean, bal_arm], s1_baseline_flag=True)
    ck("balanced" in sw_ok["s1_baselines"] and "8" in sw_ok["speedups_vs_s1"]["balanced"]
       and sw_ok["pass"] and sw_ok["s1_baseline_comparison"][0]["metric_scope"] == "aggregate_throughput_ratio_not_per_user",
       "summarize_wide includes clean S=1 baseline and labels aggregate throughput ratio")

    # render_md clearly labels allocated capacity vs full history.
    md = render_md({
        "pass": True, "timestamp_utc": "2026-12-30T00:00:00Z", "host": "selftest", "elapsed_s": 1.0,
        "config": {"cards": "0", "ctx": 8192, "kv": "f16", "modes": "balanced", "slots_list": [1, 8]},
        "total_new_gpu_faults": 0, "journal_checked": True, "ld_library_path_present": True,
        "sections": {"wide": sw_ok, "hybrid128k": {"runs": [hyb_ok], "pass": True}},
    })
    ck("Allocated-Capacity + Short-Decode Smoke" in md and "`allocated_capacity_short_decode`" in md,
       "render_md labels 128K hybrid smoke as allocated capacity + short decode (not full history)")

    print(f"MULTISLOT_SELF_TEST checks={checks} failures={failures}", flush=True)
    return 0 if (failures == 0 and checks > 0) else 1


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()

    try:
        slots_list = parse_csv_ints(args.slots_list, "--slots-list", min_val=1)
        parse_csv_ints(args.server_slots, "--server-slots", min_val=1)
    except ValueError as exc:
        ap.error(str(exc))
    if args.gen_tokens < 1 or args.ctx < 128 or args.timeout_s <= 0 or args.hybrid_gen_tokens < 1:
        ap.error("--gen-tokens, --hybrid-gen-tokens and --timeout-s must be positive, and --ctx >= 128")
    if not args.model:
        ap.error("--model must be provided")
    if args.hybrid_mode == "lossless":
        ap.error("hybrid128k requires q8_0 KV and therefore a non-lossless --hybrid-mode (default balanced)")

    def _sig_handler(signum: int, _frame: Any) -> None:
        _cleanup_all_procs()
        raise KeyboardInterrupt(f"received signal {signum}")

    old_handlers: dict[int, Any] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old_handlers[sig] = signal.signal(sig, _sig_handler)
        except (ValueError, OSError):
            pass

    t_all = time.monotonic()
    out_json = Path(args.out_json).resolve()
    out_md = Path(args.out_md).resolve()
    log_root = out_json.parent / (out_json.stem + "_logs")

    receipt: dict[str, Any] = {
        "suite": "muse_multislot_wave2an_phaseA",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "config": {
            "binary": args.binary,
            "model": args.model,
            "cards": args.cards,
            "kv": normalize_kv(args.kv),
            "modes": args.modes,
            "slots_list": slots_list,
            "gen_tokens": args.gen_tokens,
            "ctx": args.ctx,
            "timeout_s": args.timeout_s,
            "section": args.section,
            "run_server_smoke": args.run_server_smoke,
            "run_128k_hybrid_smoke": args.run_128k_hybrid_smoke,
            "s1_baseline": args.s1_baseline,
            "server_slots": args.server_slots,
            "server_stream": args.server_stream,
        },
        "ld_library_path_present": "LD_LIBRARY_PATH" in os.environ,
        "sections": {},
        "skipped_sections": [],
        "total_new_gpu_faults": 0,
        "journal_checked": True,
        "fatal_error": None,
        "pass": False,
    }

    section = args.section
    do_wide = section in ("all", "wide")
    do_server = section == "server" or (section == "all" and args.run_server_smoke)
    do_hybrid = section == "hybrid128k" or (section == "all" and args.run_128k_hybrid_smoke)

    if not do_server and section == "all":
        msg = "server smoke (--run-server-smoke not set; pass --run-server-smoke or --section server)"
        print(f"SKIPPED: {msg}", flush=True)
        receipt["skipped_sections"].append(msg)
    if not do_hybrid and section == "all":
        msg = "hybrid128k smoke (--run-128k-hybrid-smoke not set; pass --run-128k-hybrid-smoke or --section hybrid128k)"
        print(f"SKIPPED: {msg}", flush=True)
        receipt["skipped_sections"].append(msg)

    abort_fault = False
    try:
        if do_wide:
            w = run_wide_section(args, slots_list, log_root)
            receipt["sections"]["wide"] = w
            if w.get("aborted_on_gpu_fault"):
                abort_fault = True
                receipt["fatal_error"] = "GPU fault abort in wide section (subsequent sections suppressed)"
        if do_server and not abort_fault:
            sv = run_server_section(args, log_root)
            receipt["sections"]["server"] = sv
            if sv.get("aborted_on_gpu_fault"):
                abort_fault = True
                receipt["fatal_error"] = "GPU fault abort in server section (subsequent sections suppressed)"
        if do_hybrid and not abort_fault:
            hb = run_hybrid128k_section(args, log_root)
            receipt["sections"]["hybrid128k"] = hb
            if hb.get("aborted_on_gpu_fault"):
                abort_fault = True
                receipt["fatal_error"] = "GPU fault abort in hybrid128k section"
    except GpuFaultError as exc:
        abort_fault = True
        receipt["fatal_error"] = f"GPU fault abort (no further launches): {exc}"
        print(f"GPU FAULT ABORT: {exc}", file=sys.stderr, flush=True)
    except KeyboardInterrupt as exc:
        abort_fault = True
        receipt["fatal_error"] = f"Interrupted: {exc}"
    except Exception as exc:  # noqa: BLE001
        abort_fault = True
        import traceback
        receipt["fatal_error"] = f"{type(exc).__name__}: {exc}"
        receipt["fatal_traceback"] = traceback.format_exc()[-4000:]
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        for sig, h in old_handlers.items():
            try:
                signal.signal(sig, h)
            except (ValueError, OSError):
                pass
        _cleanup_all_procs()

    # Aggregate fault totals and journal coverage from completed arm records.
    total_faults = 0
    journal_checked_all = True
    section_pass_values: list[bool] = []
    for sec_val in receipt["sections"].values():
        section_pass_values.append(bool(sec_val.get("pass")))
        for arm in sec_val.get("runs", []):
            total_faults += int(arm.get("new_gpu_faults") or 0)
            if not arm.get("journal_checked", False):
                journal_checked_all = False
    receipt["total_new_gpu_faults"] = total_faults
    receipt["journal_checked"] = journal_checked_all
    receipt["elapsed_s"] = round(time.monotonic() - t_all, 3)
    # Optional smoke sections skipped by --section all policy are not failures (explicit SKIPPED lines above).
    receipt["pass"] = (
        not abort_fault
        and bool(receipt["sections"])
        and all(section_pass_values)
        and total_faults == 0
        and journal_checked_all
    )

    _write_text(out_json, json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    _write_text(out_md, render_md(receipt))
    print(f"\nOverall pass: {receipt['pass']} | total_new_gpu_faults={total_faults} | elapsed={receipt['elapsed_s']}s")
    print(f"JSON receipt: {out_json}")
    print(f"Markdown summary: {out_md}")
    return 0 if receipt["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
