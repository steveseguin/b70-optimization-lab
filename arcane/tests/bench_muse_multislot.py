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


def parse_kv_fields(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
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


def parse_bracket_fields(raw: str) -> dict[str, str]:
    return parse_kv_fields(raw.replace(",", " "))


def parse_wide_stdout(lines: list[str]) -> dict[str, Any]:
    res: dict[str, Any] = {
        "ready_line": None,
        "cap_line": None,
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
        elif s.startswith("@@READY") and res["ready_line"] is None:
            res["ready_line"] = s
            res["ready"] = parse_kv_fields(s[len("@@READY"):])
        elif s.startswith("@@CAP") and res["cap_line"] is None:
            res["cap_line"] = s
            cap = parse_kv_fields(s[len("@@CAP"):])
            res["cap"] = cap
            res["wide_mask"] = _to_int(cap.get("wide_mask"))
            res["slot_chunk"] = _to_int(cap.get("slot_chunk"))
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
                res["batch_size"] = int(m.group(1))
                res["gen_tokens_reported"] = int(m.group(2))
                res["decode_tokens"] = int(m.group(3))
                res["decode_ms"] = float(m.group(4))
                res["agg_tok_s"] = float(m.group(5))
                res["slot_tok_s"] = float(m.group(6))
                res["ms_per_step"] = float(m.group(7))
                br = parse_bracket_fields(m.group(8))
                res["decode_kv"] = br.get("kv")
                res["decode_tp"] = _to_int(br.get("tp"))
                res["decode_slots"] = _to_int(br.get("slots"))
                res["decode_ctx"] = _to_int(br.get("ctx"))
                res["decode_mtp"] = _to_int(br.get("mtp"))
        elif s.startswith("WIDE_PARITY ") or s.startswith("WIDE_PARITY  "):
            m = RE_WIDE_PARITY.search(s)
            if m:
                exact_slots, expected_slots = int(m.group(7)), int(m.group(8))
                status = m.group(9).strip()
                total_toks = int(m.group(5))
                psteps = int(m.group(2))
                gsteps = int(m.group(3))
                res["parity"] = {
                    "slots_end": int(m.group(1)),
                    "parity_steps": psteps,
                    "gen_steps": gsteps,
                    "matched_tokens": int(m.group(4)),
                    "total_tokens": total_toks,
                    "match_pct": float(m.group(6)),
                    "exact_slots": exact_slots,
                    "expected_slots": expected_slots,
                    "status": status,
                    "full_coverage": (psteps == gsteps and gsteps > 0),
                    "exact_pass": (status == "EXACT PASS" and exact_slots == expected_slots and total_toks > 0 and psteps == gsteps and gsteps > 0),
                    # +1 accounts for the prefill next-token compared before the forward_chunk loop.
                    "tokens_per_slot": (psteps + 1) if expected_slots > 0 else None,
                }
                res["parity_exact_pass"] = res["parity"]["exact_pass"]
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
    if loaded_m:
        last = loaded_m[-1]
        arch, loaded_ctx, loaded_slots, loaded_kv = last[0], int(last[1]), int(last[2]), last[3]
        if not vram_vals:
            vram_vals.append(float(last[4]))
        load_s = float(last[5])
        loaded_region = text[text.rfind("Loaded "):]
        m_tp = re.search(r"\(TP=(\d+)\)", loaded_region)
        loaded_tp = int(m_tp.group(1)) if m_tp else None
    elif "Loaded " in text:
        loaded_region = text[text.rfind("Loaded "):]
        m = re.search(r"\(arch=([^,\s)]+)", loaded_region)
        if m:
            arch = m.group(1)
        m_tp = re.search(r"\(TP=(\d+)\)", loaded_region)
        loaded_tp = int(m_tp.group(1)) if m_tp else None
    oom_lines = [ln for ln in text.splitlines() if RE_OOM.search(ln)]
    return {
        "arch": arch,
        "loaded_ctx": loaded_ctx,
        "loaded_slots": loaded_slots,
        "loaded_kv": loaded_kv,
        "loaded_tp": loaded_tp,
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

    parsed = parse_wide_stdout(stdout_lines)
    meta = parse_stderr_meta(stderr_text)
    ready = parsed["ready"] or {}
    cap = parsed["cap"] or {}

    observed_slots = _to_int(ready.get("slots"))
    if observed_slots is None:
        observed_slots = parsed["decode_slots"] if parsed["decode_slots"] is not None else meta["loaded_slots"]
    observed_ctx = _to_int(ready.get("ctx"))
    if observed_ctx is None:
        observed_ctx = parsed["decode_ctx"] if parsed["decode_ctx"] is not None else meta["loaded_ctx"]
    observed_kv = ready.get("kv") or parsed["decode_kv"] or meta["loaded_kv"]
    observed_tp = _to_int(ready.get("tp")) if ready.get("tp") is not None else meta["loaded_tp"]

    require_exact = (mode == "lossless" and wide_bench in EXACT_PARITY_SLOTS)
    failures: list[str] = []
    if timed_out:
        failures.append(f"timed out after {args.timeout_s}s")
    if run_error and run_error not in failures:
        failures.append(run_error)
    if rc != 0:
        failures.append(f"nonzero returncode {rc}" + (" (timeout wrapper)" if rc == 124 else ""))
    if parsed["engine_errors"]:
        failures.append(f"engine @@ERR lines: {parsed['engine_errors'][:3]}")
    if meta["oom_detected"]:
        failures.append(f"OOM / VRAM-budget lines: {meta['oom_lines'][:2]}")
    if parsed["agg_tok_s"] is None or parsed["ms_per_step"] is None:
        failures.append("missing WIDE_DECODE throughput line")
    if observed_slots is not None and observed_slots != slots:
        failures.append(f"observed slots={observed_slots} != requested {slots}")
    if parsed["batch_size"] is not None and parsed["batch_size"] != wide_bench:
        failures.append(f"WIDE_DECODE B={parsed['batch_size']} != {wide_bench}")
    if parsed["cap"] is not None and slots > 1:
        if parsed["wide_mask"] != 1:
            failures.append(f"@@CAP wide_mask={parsed['wide_mask']} != 1")
        if parsed["slot_chunk"] != 1:
            failures.append(f"@@CAP slot_chunk={parsed['slot_chunk']} != 1")
    if require_exact:
        p = parsed["parity"]
        if not p or not p["exact_pass"]:
            failures.append(
                f"lossless exact parity required for S={wide_bench}: "
                + (f"{p['exact_slots']}/{p['expected_slots']} exact, {p['match_pct']:.2f}% tokens ({p['status']})" if p else "no WIDE_PARITY line")
            )
            if parsed["parity_first_diff"]:
                failures.append(f"first_diff={parsed['parity_first_diff']}")
    if extra_fail_rules:
        if observed_ctx is not None and ctx and observed_ctx != ctx and "ctx=" in extra_fail_rules:
            failures.append(f"observed ctx={observed_ctx} != {ctx}")
        if observed_kv is not None and kv_effective and observed_kv != kv_effective and "kv=" in extra_fail_rules:
            failures.append(f"observed kv={observed_kv} != {kv_effective}")
    if not journal_checked or cursor is None:
        failures.append(f"kernel journal fault delta not verified ({journal_error})")
    if new_faults > 0:
        failures.append(f"{new_faults} new kernel GPU fault lines")

    result: dict[str, Any] = {
        "label": label,
        "mode": mode,
        "kv_requested": kv_norm,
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
        "prefill_prompt_len": parsed["prefill_prompt_len"],
        "prefill_tokens": parsed["prefill_tokens"],
        "prefill_ms": parsed["prefill_ms"],
        "prefill_agg_tok_s": parsed["prefill_agg_tok_s"],
        "batch_size": parsed["batch_size"],
        "decode_tokens": parsed["decode_tokens"],
        "decode_ms": parsed["decode_ms"],
        "agg_tok_s": parsed["agg_tok_s"],
        "slot_tok_s": parsed["slot_tok_s"],
        "ms_per_step": parsed["ms_per_step"],
        "parity": parsed["parity"],
        "parity_exact_pass": parsed["parity_exact_pass"],
        "parity_match_pct": parsed["parity"]["match_pct"] if parsed["parity"] else None,
        "parity_first_diff": parsed["parity_first_diff"],
        "slot0_tokens_count": len(parsed["slot0_tokens"]) if parsed["slot0_tokens"] is not None else None,
        "engine_errors": parsed["engine_errors"],
        "oom_detected": meta["oom_detected"],
        "stderr_tail": meta["stderr_tail"],
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "new_gpu_faults": new_faults,
        "gpu_fault_lines": fault_lines[:10],
        "journal_checked": journal_checked and cursor is not None,
        "journal_error": journal_error,
        "exact_parity_required": require_exact,
        "pass": not failures,
        "failures": failures,
    }
    return result


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def summarize_wide(runs: list[dict[str, Any]], s1_baseline_flag: bool) -> dict[str, Any]:
    by_mode: dict[str, dict[int, float]] = {}
    for r in runs:
        if r.get("agg_tok_s") is not None and not r.get("timed_out") and r.get("returncode") == 0:
            by_mode.setdefault(r["mode"], {})[int(r["slots"])] = float(r["agg_tok_s"])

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
                    "is_focus_slot": s in S1_COMPARE_SLOTS,
                })

    # Also compute aggregate ratios across modes (geomean speedup for S=4,5,8 when all present).
    summary: dict[str, Any] = {
        "runs": runs,
        "s1_baselines": s1_baselines,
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
    parsed = parse_wide_stdout(stdout_lines)
    meta = parse_stderr_meta(stderr_text)
    ready = parsed["ready"] or {}
    decode_steps = dec_toks - 1 if dec_toks > 0 else 0
    agg_tps = (decode_steps * 1000.0 / decode_ms) if (decode_ms and decode_ms > 0 and decode_steps > 0) else None
    ms_per_step = (decode_ms / decode_steps) if (decode_ms and decode_steps > 0) else None
    failures: list[str] = []
    if timed_out:
        failures.append(f"timed out after {args.timeout_s}s")
    if run_error:
        failures.append(run_error)
    if new_faults > 0:
        failures.append(f"new GPU faults={new_faults}")
    if dec_toks != gen_tokens + 1:
        failures.append(f"expected G emitted tokens={gen_tokens + 1}, got {dec_toks}")
    if agg_tps is None:
        failures.append("missing @@DONE decode timing")
    return {
        "label": label, "mode": mode, "slots": 1, "wide_bench": 0,
        "kv": kv_effective, "kv_requested": kv_norm, "ctx": ctx, "gen_tokens": gen_tokens,
        "returncode": proc.returncode if proc is not None else None,
        "timed_out": timed_out, "gpu_fault_abort": gpu_fault_abort, "wall_s": round(wall_s, 3),
        "ready": ready, "ready_line": parsed["ready_line"],
        "cap": parsed["cap"], "cap_line": parsed["cap_line"],
        "wide_mask": None, "slot_chunk": None,
        "load_s": meta["load_total_s"], "load_phases": meta["load_phases"], "load_total_s": meta["load_total_s"],
        "vram_gib": meta["vram_gib"],
        "prefill_ms": prefill_ms, "prefill_agg_tok_s": (4 * 1000.0 / prefill_ms) if (prefill_ms and prefill_ms > 0) else None,
        "decode_ms": decode_ms, "agg_tok_s": round(agg_tps, 3) if agg_tps is not None else None,
        "slot_tok_s": round(agg_tps, 3) if agg_tps is not None else None,
        "ms_per_step": round(ms_per_step, 3) if ms_per_step is not None else None,
        "parity": None, "parity_match_pct": None, "parity_exact_pass": None, "parity_first_diff": None,
        "observed_slots": 1, "observed_ctx": ctx, "observed_kv": kv_effective,
        "oom_detected": False, "engine_errors": parsed["engine_errors"],
        "journal_checked": journal_checked, "journal_error": journal_error,
        "new_gpu_faults": new_faults, "fault_lines": fault_lines,
        "stdout_log": str(stdout_path), "stderr_log": str(stderr_path),
        "failures": failures, "pass": not failures,
    }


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
            if arm["new_gpu_faults"] > 0 or arm.get("gpu_fault_abort"):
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


def run_hybrid128k_section(args: argparse.Namespace, log_root: Path) -> dict[str, Any]:
    gen_smoke = min(args.gen_tokens, args.hybrid_gen_tokens)
    extra_env = {"B70_MUSE_HYBRID_KV": "1", "B70_MUSE_HOST_EMBED": "1"}
    label = f"hybrid128k_{args.hybrid_mode}_s8_kvq8_0_ctx131072"
    print(f"[hybrid128k] running S=8 ctx=131072 kv=q8_0 mode={args.hybrid_mode} gen={gen_smoke} ...", flush=True)
    arm = run_wide_arm(
        args, label=label, mode=args.hybrid_mode, kv="q8_0", slots=8, wide_bench=8,
        ctx=131072, gen_tokens=gen_smoke, log_dir=log_dir_for(args, log_root, "hybrid128k"),
        extra_env=extra_env,
    )
    failures = list(arm["failures"])
    if arm.get("observed_ctx") is not None and arm["observed_ctx"] != 131072:
        failures.append(f"hybrid smoke observed ctx={arm['observed_ctx']} != 131072")
    if arm.get("observed_kv") is not None and normalize_kv(arm["observed_kv"]) != "q8_0":
        failures.append(f"hybrid smoke observed kv={arm['observed_kv']} != q8_0")
    if arm.get("vram_gib") is None:
        failures.append("hybrid smoke missing VRAM GiB measurement")
    arm["env_overrides"] = extra_env
    arm["pass"] = not failures
    arm["failures"] = failures
    print(
        f"[hybrid128k] agg={arm['agg_tok_s']} tok/s, vram={arm['vram_gib']} GiB, oom={arm['oom_detected']}, "
        f"faults={arm['new_gpu_faults']}, pass={arm['pass']}",
        flush=True,
    )
    return {
        "env_overrides": extra_env,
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
            lines.append(
                f"| {r['mode']} | {r['slots']} | {r['kv']} | {_fmt(r['load_s'])} | {_fmt(r['vram_gib'])} | "
                f"{_fmt(r['prefill_ms'])} | {_fmt(r['agg_tok_s'])} | {_fmt(r['slot_tok_s'])} | {_fmt(r['ms_per_step'])} | "
                f"{_fmt(r['parity_match_pct'])}% | {exact} | {cap_pair} | {r['new_gpu_faults']} | `{r['pass']}` |"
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
            "## 3. 128K Hybrid KV Smoke (`S=8, ctx=131072, kv=q8_0, B70_MUSE_HYBRID_KV=1, B70_MUSE_HOST_EMBED=1`)",
            "",
            "| Mode | S | ctx | KV | Load (s) | VRAM (GiB) | Agg tok/s | ms/step | OOM | Faults | Pass |",
            "|---|---:|---:|---|---:|---:|---:|---:|---|---:|---|",
        ]
        for r in h["runs"]:
            lines.append(
                f"| {r['mode']} | {r['slots']} | {r['observed_ctx']} | {r['observed_kv']} | {_fmt(r['load_s'])} | "
                f"{_fmt(r['vram_gib'])} | {_fmt(r['agg_tok_s'])} | {_fmt(r['ms_per_step'])} | {r['oom_detected']} | "
                f"{r['new_gpu_faults']} | `{r['pass']}` |"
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
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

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
