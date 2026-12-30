#!/usr/bin/env python3
"""Wave-P0 Track 0A live Card-0 cancel + KP prefix-retention qualification runner.

Backends tested on Card 0 (default --card 0):
  - raw ``b70_engine --serve`` pipe protocol (KP / F / G2 / X)
  - ``arcane/serve/universal_server.py`` ``EngineWorker`` (supports_cancel, send_cancel, KP path)

Sections per model and backend:
  1. G2 mid-stream cancel latency: 5 cancels on 2048-token generations, nearest-rank p95 <= 60 ms,
     0 post-cancel client tokens, 0 faults.
  2. 4096-token chunked KP and F cancel latency with B70_PREFILL_CHUNK=64 and =128, each <= 60 ms,
     verified actual wire command and required @@FED ... cancelled=1 (strict, never CancelledError alone).
   3. Prefix retention (run BEFORE greedy references so host cache is never pre-warmed):
     - Live-VRAM KP extension on a B70_HOST_CACHE=0 client of branch_a + wire_tokens + ext with NO
       mutating probe, asserting restored within [base-1, base] of committed wire tokens,
       restored + eval == len(prompt), restore_ms == 0.0, cancelled == "0", no stray R, TTFT <= 250 ms
       and 0-ULP greedy SHA-256 parity vs a separate-process uncancelled reference.
     - Divergent host-cache restore on a separate B70_HOST_CACHE=1 client from an explicitly saved
       common prefix (uncancelled completion -> R clears live KV -> divergent KP), never relying on
       arbitrary LCP rewind, with restore_ms > 0 and greedy SHA-256 parity.
  4. >=20-cycle rapid cancel/resume/divergent/EOF soak with actual cancel termination checks, exact
     first follow-up output checks, explicit stdin EOF exit checks (rc=0, bounded), clean non-forced
     teardown and 0 faults.

Bounded SIGTERM -> SIGKILL reaping runs on every exit path (including faults and Ctrl-C), retains
unconfirmed processes in _ACTIVE_PROCS for retry, and accumulates every teardown status (unreaped or
unsuccessful/forced shutdowns fail qualification).
--self-test is strictly CPU-only: it never touches GPUs, journalctl, or model weights.

If an engine binary does not advertise ``cancel=1`` in ``@@CAP``, live sections print explicit
``SKIPPED`` lines and the run exits non-zero with ``overall_ok=False`` (never a false qualification).
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import select
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
from unittest.mock import patch

ARCANE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ARCANE_DIR.parent
sys.path.insert(0, str(ARCANE_DIR / "serve"))

import universal_server as server  # noqa: E402

DEFAULT_BINARY = ARCANE_DIR / "build" / "b70_engine"
DEFAULT_INSTALLED_BINARY = Path("/home/steve/.local/bin/b70_engine")
DEFAULT_OUT_DIR = Path("/tmp/wave_p0_cancel")

MODELS: dict[str, Path] = {
    "qwen35-4b": Path("/home/steve/.local/share/b70/models/unsloth--Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"),
    "muse-glimmer-30b": Path(
        "/home/steve/.local/share/b70/models/ISTA-DASLab--Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/"
        "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
    ),
}

CANCEL_P95_BUDGET_MS = 60.0
PREFILL_CANCEL_BUDGET_MS = 60.0
TTFT_BUDGET_MS = 250.0
RAW_WRITE_TIMEOUT_S = 15.0
RAW_STARTUP_TIMEOUT_S = 360.0
WORKER_STARTUP_TIMEOUT_S = 300.0
CLOSE_GRACE_S = 8.0
RE_XE_FAULT = re.compile(
    r"Fault response|CAT error|engine reset|job timed out|Timedout job|GPU HANG|GPU coredump|"
    r"Xe device coredump has been created|GuC.*reset|catastrophic error|Engine error|"
    r"DEVICE_LOST|XE_EXEC_QUEUE|DRM_IOCTL|\bpage fault\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------------------------------
# Pure helpers and strict fault hygiene
# --------------------------------------------------------------------------------------------------
def count_fault_lines(text: str) -> list[str]:
    return [ln for ln in (text or "").splitlines() if RE_XE_FAULT.search(ln)]


def merge_fault_counts_by_line(
    stdout_lines: Sequence[str] = (),
    stderr_lines: Sequence[str] = (),
    journal_lines: Sequence[str] = (),
) -> dict[str, int]:
    """Max per-line occurrence count across stdout, stderr and journal (no undercount, no double echo)."""
    c_out: dict[str, int] = {}
    c_err: dict[str, int] = {}
    c_jou: dict[str, int] = {}
    for cnt, lines in ((c_out, stdout_lines), (c_err, stderr_lines), (c_jou, journal_lines)):
        for ln in lines or ():
            cnt[ln] = cnt.get(ln, 0) + 1
    return {
        ln: max(c_out.get(ln, 0), c_err.get(ln, 0), c_jou.get(ln, 0))
        for ln in (set(c_out) | set(c_err) | set(c_jou))
    }


def combine_fault_total(
    *,
    journal_lines: Sequence[str] | None,
    stderr_lines: Sequence[str] = (),
    stdout_lines: Sequence[str] = (),
) -> tuple[int, bool]:
    """Return (total_new_faults, clean). Fails closed (returns -1, False) on a journal read failure."""
    if journal_lines is None:
        return -1, False
    merged = sum(merge_fault_counts_by_line(stdout_lines, stderr_lines, journal_lines).values())
    return merged, merged == 0


def nearest_rank_p95(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    vals = sorted(values)
    return vals[min(len(vals) - 1, max(0, math.ceil(0.95 * len(vals)) - 1))]


def sha_ids(ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(i) for i in ids).encode("ascii")).hexdigest()


def parse_fed(line: str) -> dict[str, Any]:
    words = line.split()
    out: dict[str, Any] = {"raw": line, "ok": bool(words and words[0] == "@@FED")}
    if not out["ok"]:
        return out
    try:
        out["n"] = int(words[1])
        out["pending_tok"] = int(words[2])
        out["ms"] = float(words[3])
    except (IndexError, ValueError):
        out["ok"] = False
        return out
    for field in words[4:]:
        k, sep, v = field.partition("=")
        if not sep:
            continue
        if k in ("restored", "eval"):
            out[k] = int(v) if v.isdigit() else -1
        elif k == "restore_ms":
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = None
        elif k == "cancelled":
            out[k] = v
    out.setdefault("restored", 0)
    out.setdefault("eval", -1)
    out.setdefault("restore_ms", None)
    out.setdefault("cancelled", "0")
    out["evaluated"] = out["eval"]
    return out


def _journal_run(*args: str) -> str:
    res = subprocess.run(
        ["journalctl", "-k", "-b", "-o", "cat", "--no-pager", *args],
        capture_output=True, text=True, timeout=15,
    )
    if res.returncode != 0:
        raise RuntimeError(f"journalctl failed rc={res.returncode}: {res.stderr[-300:]}")
    return res.stdout


def journal_cursor() -> str:
    out = _journal_run("-n", "1", "--show-cursor")
    cursor = out.partition("-- cursor: ")[2].strip()
    if not cursor:
        raise RuntimeError("kernel journal cursor unavailable")
    return cursor


def journal_faults_since(cursor: str) -> list[str]:
    return count_fault_lines(_journal_run("--after-cursor=" + cursor))


class FaultJournal:
    """Journal source; ``strict=False`` only ever used by CPU --self-test with a fake cursor."""

    def __init__(self, *, fake: bool = False):
        self.fake = fake
        self.cursor = "SELF-TEST-CURSOR" if fake else journal_cursor()

    def since_cursor(self) -> list[str] | None:
        if self.fake:
            return []
        try:
            return journal_faults_since(self.cursor)
        except Exception as exc:  # noqa: BLE001 - fail closed at caller
            print(f"ERROR journal read failed: {exc}", file=sys.stderr, flush=True)
            return None


# --------------------------------------------------------------------------------------------------
# Bounded reaping, process retention and accumulated teardown status
# --------------------------------------------------------------------------------------------------
_ACTIVE_PROCS: set[subprocess.Popen] = set()
_ACTIVE_LOCK = threading.Lock()
_CLOSE_RECORDS: list[dict[str, Any]] = []


def _close_stream(stream: Any) -> None:
    if stream is None:
        return
    try:
        stream.close()
    except Exception:
        pass


def reap_bounded(proc: subprocess.Popen, *, close_stdin: bool = True,
                 grace_s: float = 8.0, term_s: float = 5.0, kill_wait_s: float = 5.0) -> tuple[int | None, bool]:
    """Close stdin (EOF), wait, then bounded SIGTERM -> SIGKILL.

    Only removes ``proc`` from ``_ACTIVE_PROCS`` and closes its pipe handles once exit is confirmed.
    An unconfirmed (still running / poll() is None) process stays tracked in ``_ACTIVE_PROCS``.
    """
    sigterm_sent = False
    sigkill_sent = False
    try:
        if close_stdin and proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    sigterm_sent = True
                except Exception:
                    pass
                try:
                    proc.wait(timeout=term_s)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        sigkill_sent = True
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=kill_wait_s)
                    except subprocess.TimeoutExpired:
                        pass
        unreaped = proc.poll() is None
        return proc.poll(), unreaped
    finally:
        try:
            prev_t, prev_k = _reap_signal_flags(proc)
            proc._wave_sigterm_sent = bool(sigterm_sent or prev_t)  # type: ignore[attr-defined]
            proc._wave_sigkill_sent = bool(sigkill_sent or prev_k)  # type: ignore[attr-defined]
        except Exception:
            pass
        confirmed = proc.poll() is not None
        with _ACTIVE_LOCK:
            if confirmed:
                _ACTIVE_PROCS.discard(proc)
            else:
                # Retain unconfirmed process so later sweeps / atexit keep retrying bounded reap.
                _ACTIVE_PROCS.add(proc)
        if confirmed:
            for stream in (proc.stdout, proc.stderr):
                _close_stream(stream)


def _reap_signal_flags(proc: Any) -> tuple[bool, bool]:
    return (bool(getattr(proc, "_wave_sigterm_sent", False)
                 or getattr(proc, "sigterm_sent", False)),
            bool(getattr(proc, "_wave_sigkill_sent", False)
                 or getattr(proc, "sigkill_sent", False)))


def _safe_close_client(client: Any) -> dict[str, Any]:
    if client is None:
        return {"clean": True, "unreaped": False, "forced": False}
    try:
        return client.close()
    except Exception as exc:  # noqa: BLE001 - never lose teardown accounting
        return _record_close({
            "rc": None, "unreaped": True, "clean": False, "forced": True,
            "tag": getattr(client, "tag", None), "close_error": f"{type(exc).__name__}: {exc}",
        })


def _record_close(record: dict[str, Any]) -> dict[str, Any]:
    with _ACTIVE_LOCK:
        _CLOSE_RECORDS.append(record)
    return record


def _check_client_abort(client: Any) -> None:
    """Abort before issuing further commands on an existing client once a campaign fault/unreap is recorded."""
    cb = getattr(client, "abort_check", None)
    if cb is not None:
        reasons = cb()
        if reasons:
            raise _CampaignAbortError("; ".join(reasons))


def _line_has_cancel_marker(line: Any) -> bool:
    """Exact whitespace-delimited token match for cancel terminal markers (never substring match)."""
    parts = line.split()
    if not parts:
        return False
    if isinstance(parts[0], bytes):
        return b"reason=cancelled" in parts or b"cancelled=1" in parts
    return "reason=cancelled" in parts or "cancelled=1" in parts


def _atexit_reap() -> None:
    with _ACTIVE_LOCK:
        procs = list(_ACTIVE_PROCS)
    for p in procs:
        try:
            reap_bounded(p, grace_s=3.0, kill_wait_s=3.0)
        except Exception:
            pass


atexit.register(_atexit_reap)


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _extract_lines(buf: bytearray, *, flush: bool = False) -> list[str]:
    out: list[str] = []
    while True:
        nl = buf.find(b"\n")
        if nl < 0:
            break
        raw = bytes(buf[: nl + 1])
        del buf[: nl + 1]
        out.append(raw.decode("utf-8", errors="replace"))
    if flush and buf:
        out.append(bytes(buf).decode("utf-8", errors="replace"))
        buf.clear()
    return out


# --------------------------------------------------------------------------------------------------
# Raw b70_engine --serve client
# --------------------------------------------------------------------------------------------------
class RawServeClient:
    def __init__(self, binary: Path, model: Path, *, card: int = 0, ctx: int = 16384, kv: str = "f16",
                 out_dir: Path, tag: str, extra_env: dict[str, str] | None = None):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.stderr_path = self.out_dir / f"{tag}.stderr.log"
        self.stdout_faults_path = self.out_dir / f"{tag}.stdout_faults.log"
        self.stdout_faults_path.unlink(missing_ok=True)
        self.stderr_fh = self.stderr_path.open("wb")
        self.caps: dict[str, str] = {}
        self.ready_line = ""
        self.load_s = 0.0
        self.supports_cancel = False
        self._buf = bytearray()
        self.stdout_lines: list[str] = []
        self.sent_lines: list[str] = []
        self.closed = False
        self.close_result: dict[str, Any] | None = None
        self.abort_check: Callable[[], list[str]] | None = None
        cmd = [
            str(binary), "--model", str(model), "--card", str(card), "--ctx", str(ctx),
            "--kv", kv, "--mtp", "0", "--mode", "lossless", "--serve",
        ]
        self.cmd = cmd
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=self.stderr_fh, bufsize=0, env=clean_env(extra_env))
        except BaseException:
            _close_stream(self.stderr_fh)
            raise
        self.proc = proc
        with _ACTIVE_LOCK:
            _ACTIVE_PROCS.add(proc)
        try:
            if proc.stdin is not None and os.name != "nt":
                os.set_blocking(proc.stdin.fileno(), False)
            if proc.stdout is not None and os.name != "nt":
                os.set_blocking(proc.stdout.fileno(), False)
            self.caps = {}
            t0 = time.monotonic()
            deadline = t0 + RAW_STARTUP_TIMEOUT_S
            while True:
                line, _ = self.receive_line(deadline)
                if line.startswith(b"@@CAP"):
                    for field in line.decode("utf-8", errors="replace").split()[1:]:
                        k, sep, v = field.partition("=")
                        if k and sep:
                            self.caps[k] = v
                elif line.startswith(b"@@READY"):
                    self.ready_line = line.decode("utf-8", errors="replace")
                    break
            self.load_s = round(time.monotonic() - t0, 3)
            self.supports_cancel = self.caps.get("cancel") == "1"
            self._persist_stdout_faults()
        except BaseException:
            self.close(force=True)
            raise

    def _stdout_fd(self) -> int:
        assert self.proc.stdout is not None
        return self.proc.stdout.fileno()

    def _record_stdout_lines(self, lines: Sequence[str]) -> None:
        if not lines:
            return
        self.stdout_lines.extend(lines)
        # Live fault persistence (startup and between stages): faults are on disk immediately.
        faults = count_fault_lines("\n".join(lines))
        if faults:
            self._persist_stdout_faults()

    def _persist_stdout_faults(self) -> None:
        faults = count_fault_lines("\n".join(self.stdout_lines))
        tmp = self.stdout_faults_path.with_suffix(".log.tmp")
        tmp.write_text(("\n".join(faults) + "\n") if faults else "", encoding="utf-8")
        os.replace(tmp, self.stdout_faults_path)

    def _drain_stdout_until_eof(self, timeout_s: float) -> None:
        fd = self._stdout_fd() if self.proc.stdout is not None else None
        if fd is None or fd < 0:
            return
        try:
            os.set_blocking(fd, False)
        except OSError:
            pass
        deadline = time.monotonic() + timeout_s
        saw_eof = False
        while not saw_eof:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                r, _, _ = select.select([fd], [], [], min(left, 0.1))
            except (OSError, ValueError):
                break
            if not r:
                # NEVER read after a non-readable select: a descendant may hold the write end open.
                continue
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                continue
            except InterruptedError:
                continue
            except OSError:
                break
            if not chunk:
                saw_eof = True
                break
            self._buf.extend(chunk)
            self._record_stdout_lines(_extract_lines(self._buf))
        self._record_stdout_lines(_extract_lines(self._buf, flush=True))

    def _count_post_done_tokens(self, grace_s: float = 0.02) -> tuple[int, bool]:
        """Count any @@TOK leaked after cancel's @@DONE terminal; return (extra_tokens, other_unsolicited)."""
        lines = _extract_lines(self._buf)
        extra = sum(1 for ln in lines if ln.startswith("@@TOK "))
        other = any(not ln.startswith("@@TOK ") for ln in lines)
        if lines:
            self._record_stdout_lines(lines)
        fd = self._stdout_fd() if self.proc.stdout is not None else -1
        deadline = time.monotonic() + grace_s
        while fd >= 0:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                r, _, _ = select.select([fd], [], [], left)
            except (OSError, ValueError):
                break
            if not r:
                break
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                continue
            except InterruptedError:
                continue
            except OSError:
                break
            if not chunk:
                break
            self._buf.extend(chunk)
            new_lines = _extract_lines(self._buf)
            extra += sum(1 for ln in new_lines if ln.startswith("@@TOK "))
            other = other or any(not ln.startswith("@@TOK ") for ln in new_lines)
            self._record_stdout_lines(new_lines)
        if self._buf:
            other = True
        return extra, other

    def receive_line(self, deadline: float) -> tuple[bytes, int]:
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                raw = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                text = raw.decode("utf-8", errors="replace")
                self._record_stdout_lines([text])
                return raw.rstrip(b"\r\n"), time.monotonic_ns()
            if self.proc.poll() is not None:
                # Drain remaining pipe bytes through EOF before reporting child exit.
                self._drain_stdout_until_eof(1.0)
                raise EOFError(f"b70_engine exited rc={self.proc.returncode} ({self.tag})")
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"engine line timeout on {self.tag}")
            r, _, _ = select.select([self._stdout_fd()], [], [], min(left, 0.2))
            if not r:
                continue
            try:
                chunk = os.read(self._stdout_fd(), 65536)
            except (BlockingIOError, InterruptedError):
                continue
            if not chunk:
                self._record_stdout_lines(_extract_lines(self._buf, flush=True))
                raise EOFError(f"b70_engine stdout EOF on {self.tag}")
            self._buf.extend(chunk)

    def send(self, text: str, timeout_s: float = RAW_WRITE_TIMEOUT_S) -> None:
        assert self.proc.stdin is not None
        if self.proc.stdin.closed:
            raise BrokenPipeError(f"stdin already closed on {self.tag}")
        fd = self.proc.stdin.fileno()
        if fd < 0:
            raise BrokenPipeError(f"stdin closed on {self.tag}")
        data = text.encode("utf-8")
        view = memoryview(data)
        deadline = time.monotonic() + timeout_s
        for ln in text.splitlines():
            if ln.strip():
                self.sent_lines.append(ln.strip())
        total = 0
        while total < len(data):
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"engine stdin write timed out on {self.tag}")
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(fd, selectors.EVENT_WRITE)
                    if not sel.select(min(left, 0.5)):
                        continue
            except (OSError, ValueError) as exc:
                raise BrokenPipeError(f"engine stdin selector failed on {self.tag}") from exc
            try:
                n = os.write(fd, view[total:])
            except BlockingIOError:
                continue
            except InterruptedError:
                continue
            if n <= 0:
                raise BrokenPipeError(f"engine stdin closed during write on {self.tag}")
            total += n

    def command(self, cmd: str, prefix: str = "@@OK", timeout: float = 120.0) -> str:
        _check_client_abort(self)
        self.send(cmd + "\n")
        line, _ = self.receive_line(time.monotonic() + timeout)
        s = line.decode("utf-8", errors="replace")
        if not s.startswith(prefix):
            raise RuntimeError(f"command {cmd[:40]!r} got unexpected reply {s[:200]!r}")
        return s

    def encode(self, text: str) -> list[int]:
        line = self.command("E " + text.encode("utf-8").hex(), "@@IDS")
        return [int(x) for x in line.split()[1:]]

    def prefill(self, ids: Sequence[int], *, mode: str = "KP") -> dict[str, Any]:
        _check_client_abort(self)
        t0 = time.monotonic_ns()
        self._last_prefill_t0_ns = t0
        self.send(f"{mode} " + " ".join(str(i) for i in ids) + "\n")
        line, t_fed = self.receive_line(time.monotonic() + 300.0)
        s = line.decode("utf-8", errors="replace")
        if s.startswith("@@ERR"):
            raise RuntimeError(f"{mode} rejected: {s}")
        info = parse_fed(s)
        if not info["ok"] or info["n"] != len(ids):
            raise RuntimeError(f"unexpected FED {s!r}")
        info["ttfed_ms"] = (t_fed - t0) / 1e6
        info["t_kp0_ns"] = t0
        return info

    def generate(
        self, max_tokens: int, *, cancel_after_tokens: int | None = None,
        cancel_after_s: float | None = None, gen_timeout_s: float = 600.0,
    ) -> dict[str, Any]:
        _check_client_abort(self)
        gcmd = f"G2 {max_tokens}\n"
        self.send(gcmd)
        t_g0 = time.monotonic_ns()
        deadline = t_g0 / 1e9 + gen_timeout_s
        tokens: list[int] = []
        all_tokens: list[int] = []
        t_first_ns: int | None = None
        t_x_ns: int | None = None
        x_sent = False
        pipe_toks_after_x = 0
        reason = "length"
        done_fields: list[str] = []
        t_done_ns = None
        while True:
            now_ns = time.monotonic_ns()
            if not x_sent and (
                (cancel_after_tokens is not None and len(tokens) >= cancel_after_tokens)
                or (cancel_after_s is not None and (now_ns - t_g0) / 1e9 >= cancel_after_s)
            ):
                t_x_ns = time.monotonic_ns()
                self.send("X\n")
                x_sent = True
            line, arr_ns = self.receive_line(min(deadline, time.monotonic() + (10.0 if x_sent else gen_timeout_s)))
            if line.startswith(b"@@TOK "):
                tid = int(line[6:])
                all_tokens.append(tid)
                if t_first_ns is None:
                    t_first_ns = arr_ns
                if not x_sent:
                    tokens.append(tid)
                else:
                    pipe_toks_after_x += 1
            elif line.startswith(b"@@EOS"):
                pass
            elif line.startswith(b"@@DONE"):
                t_done_ns = time.monotonic_ns()
                done_fields = line.decode("ascii", errors="replace").split()
                if "reason=cancelled" in done_fields:
                    reason = "cancelled"
                elif "reason=context" in done_fields:
                    reason = "context"
                else:
                    reason = "stop" if tokens and len(tokens) < max_tokens else "length"
                break
            elif line.startswith(b"@@ERR"):
                raise RuntimeError(f"G2 error: {line.decode(errors='replace')}")

        post_done_toks, other_after_done = self._count_post_done_tokens(0.02)
        leftover_after_done = bool(post_done_toks or other_after_done)
        cancel_ms = (((t_done_ns or time.monotonic_ns()) - t_x_ns) / 1e6 if x_sent else None)
        return {
            "t_first_ns": t_first_ns,
            "ttft_from_kp_ms": ((t_first_ns - self._last_prefill_t0_ns) / 1e6
                                if t_first_ns is not None and hasattr(self, "_last_prefill_t0_ns") else None),
            "tokens": tokens,
            "all_tokens": all_tokens,
            "n_tok": len(tokens),
            "reason": reason,
            "cancel_ms": cancel_ms,
            "x_sent": x_sent,
            "pipe_toks_drained_after_x": pipe_toks_after_x,
            "extra_client_tokens": post_done_toks,
            "unsolicited_after_done": leftover_after_done,
            "ttft_ms": ((t_first_ns - t_g0) / 1e6 if t_first_ns is not None else None),
        }

    def prefill_cancel(self, ids: Sequence[int], *, mode: str = "KP", delay_s: float = 0.03) -> dict[str, Any]:
        _check_client_abort(self)
        self.send(f"{mode} " + " ".join(str(i) for i in ids) + "\n")
        time.sleep(delay_s)
        t_x_ns = time.monotonic_ns()
        self.send("X\n")
        deadline = time.monotonic() + 10.0
        while True:
            line, arr_ns = self.receive_line(deadline)
            if line.startswith(b"@@FED"):
                s = line.decode("utf-8", errors="replace")
                info = parse_fed(s)
                info["cancel_ms"] = (arr_ns - t_x_ns) / 1e6
                return info
            if line.startswith(b"@@ERR"):
                raise RuntimeError(f"prefill cancel got {line!r}")

    def stderr_fault_lines(self) -> list[str]:
        if self.stderr_fh and not self.stderr_fh.closed:
            self.stderr_fh.flush()
        if not self.stderr_path.exists():
            return []
        return count_fault_lines(self.stderr_path.read_text(encoding="utf-8", errors="replace"))

    def stdout_fault_lines(self) -> list[str]:
        return count_fault_lines("\n".join(self.stdout_lines))

    def _close_streams_after_reap(self) -> None:
        _close_stream(self.stderr_fh)

    def close(self, *, force: bool = False, timeout_s: float = CLOSE_GRACE_S) -> dict[str, Any]:
        if self.closed:
            return self.close_result or {"rc": self.proc.poll(), "unreaped": False, "clean": True, "forced": False}
        self.closed = True
        if not force and self.proc.poll() is None:
            try:
                self.send("Q\n", timeout_s=5.0)
            except Exception:
                pass
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        # Read stdout through EOF (captures trailing fault lines and @@BYE) before reaping closes it.
        self._drain_stdout_until_eof(timeout_s if not force else 1.5)
        self._persist_stdout_faults()
        rc, unreaped = reap_bounded(self.proc, close_stdin=False, grace_s=timeout_s if not force else 1.0)
        self._persist_stdout_faults()
        self._close_streams_after_reap()
        sigterm_sent, sigkill_sent = _reap_signal_flags(self.proc)
        forced = bool(force or sigterm_sent or sigkill_sent)
        clean = (not unreaped and rc == 0 and not forced)
        result = {
            "rc": rc, "unreaped": unreaped, "clean": clean, "forced": forced, "tag": self.tag,
            "sigterm_sent": sigterm_sent, "sigkill_sent": sigkill_sent,
        }
        self.close_result = result
        return _record_close(result)

    def close_eof(self, *, eof_timeout_s: float = 15.0) -> dict[str, Any]:
        """Explicitly close stdin without Q and verify clean bounded EOF exit through rc=0."""
        if self.closed:
            return self.close_result or {"rc": self.proc.poll(), "unreaped": False, "clean": True}
        self.closed = True
        timed_out = False
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=eof_timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        self._drain_stdout_until_eof(2.0 if timed_out else 5.0)
        self._persist_stdout_faults()
        rc, unreaped = reap_bounded(self.proc, close_stdin=False, grace_s=2.0)
        self._persist_stdout_faults()
        self._close_streams_after_reap()
        sigterm_sent, sigkill_sent = _reap_signal_flags(self.proc)
        forced = bool(timed_out or sigterm_sent or sigkill_sent)
        clean = (not timed_out and not unreaped and rc == 0 and not forced)
        result = {
            "rc": rc, "unreaped": unreaped, "clean": clean, "forced": forced,
            "eof_timed_out": timed_out, "eof_test": True, "tag": self.tag,
            "sigterm_sent": sigterm_sent, "sigkill_sent": sigkill_sent,
        }
        self.close_result = result
        return _record_close(result)


# --------------------------------------------------------------------------------------------------
# EngineWorker backend wrapper (observes every line returned to EngineWorker, including startup)
# --------------------------------------------------------------------------------------------------
class WorkerStartupCancelledError(RuntimeError):
    """Regular Exception wrapper so _StartupCancelled never bypasses except Exception handlers."""


class _CampaignAbortError(RuntimeError):
    """Raised before spawning a new child once a fault or unreaped process is observed."""


class _ObservedEngineWorker(server.EngineWorker):
    def __init__(self, *args: Any, _obs_owner: Any = None, **kwargs: Any) -> None:
        self._obs_owner = _obs_owner
        super().__init__(*args, **kwargs)

    def _readline_bytes(self) -> bytes:
        line = super()._readline_bytes()
        if self._obs_owner is not None and line:
            self._obs_owner._record_stdout_line_bytes(line)
        return line

    def _read_lines_batch(self) -> list[bytes]:
        lines = super()._read_lines_batch()
        if self._obs_owner is not None and lines:
            for ln in lines:
                self._obs_owner._record_stdout_line_bytes(ln + b"\n")
        return lines


class WorkerBackendClient:
    def __init__(self, binary: Path, model: Path, *, card: int = 0, ctx: int = 16384, kv: str = "f16",
                 out_dir: Path, tag: str, extra_env: dict[str, str] | None = None,
                 arch_hint: str | None = None, startup_timeout_s: float = WORKER_STARTUP_TIMEOUT_S):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.stderr_path = self.out_dir / f"{tag}.worker_stderr.log"
        self.stdout_faults_path = self.out_dir / f"{tag}.stdout_faults.log"
        self.stdout_faults_path.unlink(missing_ok=True)
        self.stderr_fh = self.stderr_path.open("w", encoding="utf-8")
        self.stdout_lines: list[str] = []
        self.closed = False
        self.close_result: dict[str, Any] | None = None
        self.abort_check: Callable[[], list[str]] | None = None
        self.caps: dict[str, str] = {}
        self.supports_cancel = False
        self.load_s = 0.0
        self.worker: Any = None
        self._spawned_procs: list[subprocess.Popen] = []

        t0 = time.monotonic()
        startup_cancel = threading.Event()
        startup_timer = threading.Timer(startup_timeout_s, startup_cancel.set)
        startup_timer.daemon = True
        startup_timer.start()
        real_popen = subprocess.Popen

        def tracked_popen(*pargs: Any, **pkwargs: Any) -> subprocess.Popen:
            p = real_popen(*pargs, **pkwargs)
            self._spawned_procs.append(p)
            orig_term = p.terminate
            orig_kill = p.kill

            def _tracked_term(*ta: Any, **tk: Any) -> Any:
                try:
                    p._wave_sigterm_sent = True  # type: ignore[attr-defined]
                except Exception:
                    pass
                return orig_term(*ta, **tk)

            def _tracked_kill(*ka: Any, **kk: Any) -> Any:
                try:
                    p._wave_sigkill_sent = True  # type: ignore[attr-defined]
                except Exception:
                    pass
                return orig_kill(*ka, **kk)

            # Inner EngineWorker retirement calls proc.terminate()/kill() directly; track those on proc too.
            p.terminate = _tracked_term  # type: ignore[method-assign]
            p.kill = _tracked_kill  # type: ignore[method-assign]
            with _ACTIVE_LOCK:
                _ACTIVE_PROCS.add(p)
            return p

        try:
            # EngineWorker routes child stderr to sys.stderr and passes extra_env via setdefault;
            # patch os.environ so explicit overrides (e.g. B70_HOST_CACHE=0) are exact.
            # tracked_popen registers the child PID in _ACTIVE_PROCS at the exact spawn instant.
            with (contextlib.redirect_stderr(self.stderr_fh),
                  patch.dict(os.environ, extra_env or {}, clear=False),
                  patch.object(subprocess, "Popen", side_effect=tracked_popen)):
                self.worker = _ObservedEngineWorker(
                    str(binary), None, card, str(card), str(model), ctx, kv,
                    mtp=0, slots=1, mode="lossless", extra_env=extra_env or {},
                    drain_timeout=30.0, stall_timeout=300.0,
                    startup_cancel=startup_cancel, _obs_owner=self,
                )
            self.load_s = round(time.monotonic() - t0, 3)
            self.caps = dict(getattr(self.worker, "capabilities", {}))
            self.supports_cancel = bool(getattr(self.worker, "supports_cancel", False))
            with _ACTIVE_LOCK:
                _ACTIVE_PROCS.add(self.worker.proc)
            self._persist_stdout_faults()
        except BaseException as exc:
            # Reap any spawned child immediately; unreaped children stay retained in _ACTIVE_PROCS.
            for p in self._spawned_procs:
                unr_p = True
                try:
                    _, unr_p = reap_bounded(p, grace_s=1.5, term_s=2.0, kill_wait_s=2.0)
                    unr_p = bool(unr_p)
                except Exception:
                    unr_p = True
                    with _ACTIVE_LOCK:
                        _ACTIVE_PROCS.add(p)
                if unr_p:
                    _record_close({
                        "tag": self.tag, "unreaped": True, "clean": False, "forced": True,
                    })
            try:
                self._persist_stdout_faults()
            except Exception:
                pass
            _close_stream(self.stderr_fh)
            if isinstance(exc, server._StartupCancelled):
                raise WorkerStartupCancelledError("worker startup cancelled before READY") from exc
            raise
        finally:
            startup_timer.cancel()
            startup_timer.join(timeout=1.0)

    def _record_stdout_line_bytes(self, raw: bytes) -> None:
        text = raw.decode("utf-8", errors="replace")
        self.stdout_lines.append(text)
        if count_fault_lines(text):
            self._persist_stdout_faults()

    def _persist_stdout_faults(self) -> None:
        if not self.stderr_fh.closed:
            self.stderr_fh.flush()
        faults = self.stdout_fault_lines()
        tmp = self.stdout_faults_path.with_suffix(".log.tmp")
        tmp.write_text(("\n".join(faults) + "\n") if faults else "", encoding="utf-8")
        os.replace(tmp, self.stdout_faults_path)

    def encode(self, text: str) -> list[int]:
        _check_client_abort(self)
        return self.worker.encode_text(text, True)

    def stderr_fault_lines(self) -> list[str]:
        if not self.stderr_fh.closed:
            self.stderr_fh.flush()
        if not self.stderr_path.exists():
            return []
        return count_fault_lines(self.stderr_path.read_text(encoding="utf-8", errors="replace"))

    def stdout_fault_lines(self) -> list[str]:
        return count_fault_lines("\n".join(self.stdout_lines))

    def _close_stdin_eof(self) -> None:
        worker = self.worker
        if worker is None:
            return
        proc = worker.proc
        with worker._get_tx_lock():
            worker._stdin_closed = True
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

    def _drain_worker_stdout_eof(self, timeout_s: float) -> None:
        worker = self.worker
        if worker is None:
            return
        proc = worker.proc
        pending = bytearray(worker._rx_buf)
        worker._rx_buf.clear()
        tail = getattr(worker, "_pipe_tail", None)
        if isinstance(tail, (bytes, bytearray)) and tail:
            pending.extend(tail)
            worker._pipe_tail = b""
        deadline = time.monotonic() + timeout_s
        if worker._pipe_readers is None:
            fd = -1
            if proc.stdout is not None:
                try:
                    fd = proc.stdout.fileno()
                    os.set_blocking(fd, False)
                except Exception:
                    fd = -1
            saw_eof = False
            while fd >= 0 and not saw_eof:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                try:
                    r, _, _ = select.select([fd], [], [], min(left, 0.1))
                except (OSError, ValueError):
                    break
                if not r:
                    # NEVER call os.read after a non-readable select, even if child exited.
                    continue
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                except InterruptedError:
                    continue
                except OSError:
                    break
                if not chunk:
                    saw_eof = True
                    break
                pending.extend(chunk)
                for text in _extract_lines(pending):
                    self._record_stdout_line_bytes((text.rstrip("\r\n") + "\n").encode("utf-8"))
        else:
            # Reader thread owns the pipe fd: consume only its bounded queue, never os.read(fd).
            chunks_q = worker._pipe_readers.chunks
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                try:
                    _, chunk = chunks_q.get(timeout=min(left, 0.1))
                except queue.Empty:
                    continue
                if chunk is None or isinstance(chunk, Exception):
                    break
                pending.extend(chunk)
                for text in _extract_lines(pending):
                    self._record_stdout_line_bytes((text.rstrip("\r\n") + "\n").encode("utf-8"))
        for text in _extract_lines(pending, flush=True):
            self._record_stdout_line_bytes((text.rstrip("\r\n") + "\n").encode("utf-8"))
        self._persist_stdout_faults()

    def _close_unspawned_or_failed(self, *, force: bool = False) -> dict[str, Any]:
        unreaped = False
        rc: int | None = None
        for p in self._spawned_procs:
            try:
                r_c, u_c = reap_bounded(p, grace_s=2.0, term_s=2.0, kill_wait_s=2.0)
                rc = r_c if r_c is not None else rc
                unreaped = unreaped or u_c
            except Exception:
                unreaped = True
        _close_stream(self.stderr_fh)
        forced = bool(force or unreaped or any(_reap_signal_flags(p)[0] or _reap_signal_flags(p)[1]
                                               for p in self._spawned_procs))
        clean = (not unreaped and not forced and rc == 0)
        result = {
            "rc": rc, "unreaped": unreaped, "clean": clean, "forced": forced, "tag": self.tag,
            "startup_failed": True,
        }
        self.close_result = result
        return _record_close(result)

    def close(self, *, force: bool = False, timeout_s: float = CLOSE_GRACE_S) -> dict[str, Any]:
        if self.closed:
            if self.close_result is not None:
                return self.close_result
            return self._close_unspawned_or_failed(force=force)
        self.closed = True
        worker = self.worker
        if worker is None:
            return self._close_unspawned_or_failed(force=force)
        proc = worker.proc
        if not force and proc.poll() is None and not worker.broken and not getattr(worker, "_stdin_closed", False):
            try:
                with worker.lock:
                    if not worker._stdin_closed:
                        worker._quit_write_deadline = time.monotonic() + 5.0
                        try:
                            worker._write_all(b"Q\n")
                        finally:
                            worker._quit_write_deadline = None
            except Exception:
                pass
        self._close_stdin_eof()
        self._drain_worker_stdout_eof(timeout_s if not force else 1.5)
        try:
            rc, unreaped = reap_bounded(proc, close_stdin=False, grace_s=timeout_s if not force else 1.0)
        except Exception:
            rc, unreaped = None, True
        if not unreaped:
            if worker._pipe_writer is not None:
                try:
                    worker._pipe_writer.close()
                except Exception:
                    pass
            if worker._pipe_readers is not None:
                try:
                    worker._pipe_readers.close()
                except Exception:
                    pass
            _close_stream(proc.stdout)
        self._persist_stdout_faults()
        _close_stream(self.stderr_fh)
        sigterm_sent, sigkill_sent = _reap_signal_flags(proc)
        forced = bool(force or sigterm_sent or sigkill_sent)
        clean = (not unreaped and rc == 0 and not forced)
        result = {
            "rc": rc, "unreaped": unreaped, "clean": clean, "forced": forced, "tag": self.tag,
            "sigterm_sent": sigterm_sent, "sigkill_sent": sigkill_sent,
        }
        self.close_result = result
        return _record_close(result)

    def close_eof(self, *, eof_timeout_s: float = 15.0) -> dict[str, Any]:
        if self.closed:
            if self.close_result is not None:
                return self.close_result
            return self._close_unspawned_or_failed()
        self.closed = True
        if self.worker is None:
            return self._close_unspawned_or_failed()
        proc = self.worker.proc
        self._close_stdin_eof()
        timed_out = False
        try:
            proc.wait(timeout=eof_timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        self._drain_worker_stdout_eof(5.0 if not timed_out else 1.5)
        try:
            rc, unreaped = reap_bounded(proc, close_stdin=False, grace_s=2.0)
        except Exception:
            rc, unreaped = None, True
        if not unreaped:
            if self.worker._pipe_writer is not None:
                try:
                    self.worker._pipe_writer.close()
                except Exception:
                    pass
            if self.worker._pipe_readers is not None:
                try:
                    self.worker._pipe_readers.close()
                except Exception:
                    pass
            _close_stream(proc.stdout)
        self._persist_stdout_faults()
        _close_stream(self.stderr_fh)
        sigterm_sent, sigkill_sent = _reap_signal_flags(proc)
        forced = bool(timed_out or sigterm_sent or sigkill_sent)
        clean = (not timed_out and not unreaped and rc == 0 and not forced)
        result = {
            "rc": rc, "unreaped": unreaped, "clean": clean, "forced": forced,
            "eof_timed_out": timed_out, "eof_test": True, "tag": self.tag,
            "sigterm_sent": sigterm_sent, "sigkill_sent": sigkill_sent,
        }
        self.close_result = result
        return _record_close(result)


# --------------------------------------------------------------------------------------------------
# Qualification test implementations (backend-agnostic helpers)
# --------------------------------------------------------------------------------------------------
def _make_ids(pool: list[int], n: int, offset: int = 0) -> list[int]:
    if not pool:
        raise ValueError("token pool must be non-empty")
    if n <= 0:
        return []
    return [pool[(offset + k) % len(pool)] for k in range(n)]


def _build_pool(client: Any) -> list[int]:
    texts = [
        "The quick brown fox jumps over the lazy dog near the river bank while engineers test "
        "high throughput inference kernels on local graphics processors with careful parity checks. ",
        "In a distributed system, every message has a bounded delivery budget and explicit cancellation "
        "semantics so clients can reclaim resources without leaking state or losing synchronization. ",
        "Prefix caching keeps evaluated transformer key and value tensors resident in device memory, "
        "allowing follow-up turns to reuse work instead of recomputing identical context from scratch. ",
        "We measure latency from cancellation request to terminal acknowledgement and verify exact "
        "token sequences against an uncancelled reference under deterministic greedy decoding. ",
    ]
    pool: list[int] = []
    for t in texts:
        pool.extend(client.encode(t))
    return pool


@contextlib.contextmanager
def _worker_pipe_spy(worker: server.EngineWorker):
    """Capture raw @@FED/@@TOK/@@DONE lines and wire writes made by EngineWorker."""
    captured: list[tuple[bytes, int]] = []
    wires: list[bytes] = []
    orig_readline = worker._readline_bytes
    orig_batch = worker._read_lines_batch
    orig_guarded_write = worker._write_all_guarded
    orig_write_cancel = worker._write_cancel_bytes_locked

    def spy_readline():
        line = orig_readline()
        if line:
            captured.append((line, time.monotonic_ns()))
        return line

    def spy_batch():
        lines = orig_batch()
        now_ns = time.monotonic_ns()
        for ln in lines:
            captured.append((ln, now_ns))
        return lines

    def spy_guarded(data: bytes, *args: Any, **kwargs: Any):
        wires.append(bytes(data))
        return orig_guarded_write(data, *args, **kwargs)

    def spy_write_cancel(data: bytes, timeout: float = 1.0):
        wires.append(bytes(data))
        return orig_write_cancel(data, timeout)

    worker._readline_bytes = spy_readline  # type: ignore[method-assign]
    worker._read_lines_batch = spy_batch  # type: ignore[method-assign]
    worker._write_all_guarded = spy_guarded  # type: ignore[method-assign]
    worker._write_cancel_bytes_locked = spy_write_cancel  # type: ignore[method-assign]
    try:
        yield captured, wires
    finally:
        worker._readline_bytes = orig_readline  # type: ignore[method-assign]
        worker._read_lines_batch = orig_batch  # type: ignore[method-assign]
        worker._write_all_guarded = orig_guarded_write  # type: ignore[method-assign]
        worker._write_cancel_bytes_locked = orig_write_cancel  # type: ignore[method-assign]


def _worker_prefill_generate(worker: server.EngineWorker, prompt: list[int], n: int,
                             cancel_event: threading.Event | None = None,
                             cancel_at_tokens: int | None = None) -> dict[str, Any]:
    """Run one worker generate_with_reason with spy readline/write, returning FED, TTFT and tokens."""
    own_cancel = cancel_event
    if cancel_at_tokens is not None and own_cancel is None:
        own_cancel = threading.Event()
    with _worker_pipe_spy(worker) as (captured, wires):
        t0_ns = time.monotonic_ns()
        out: list[int] = []
        first_tok_ns: list[int | None] = [None]
        prefill_restored: list[int | None] = []
        gen_ret: tuple[int, str] | None = None

        def on_token(tid: int) -> None:
            if first_tok_ns[0] is None:
                first_tok_ns[0] = time.monotonic_ns()
            out.append(tid)
            if (cancel_at_tokens is not None and own_cancel is not None
                    and len(out) >= cancel_at_tokens and not own_cancel.is_set()):
                own_cancel.set()

        err: BaseException | None = None
        try:
            gen_ret = worker.generate_with_reason(
                prompt, n, [], on_token, on_prefill=lambda r: prefill_restored.append(r),
                cancel_event=own_cancel,
            )
        except Exception as exc:
            # Never swallow KeyboardInterrupt, SystemExit, or other non-Exception BaseExceptions.
            err = exc

    feds = [(b.strip().decode("utf-8", errors="replace"), ns) for (b, ns) in captured if b.strip().startswith(b"@@FED")]
    fed = parse_fed(feds[0][0]) if feds else {
        "ok": False, "restored": 0, "eval": -1, "evaluated": -1, "cancelled": None, "restore_ms": None,
    }
    fed_ns = feds[0][1] if feds else None
    wire_tokens: list[int] = []
    tok_line_ns: list[int] = []
    for b, ns in captured:
        bs = b.strip()
        if bs.startswith(b"@@TOK "):
            tok_line_ns.append(ns)
            try:
                wire_tokens.append(int(bs[6:]))
            except ValueError:
                pass
    t_first = first_tok_ns[0] if first_tok_ns[0] is not None else (tok_line_ns[0] if tok_line_ns else None)
    ttft_ms = ((t_first - t0_ns) / 1e6) if t_first is not None else float("inf")
    wire_texts = [w.decode("utf-8", errors="replace").strip() for w in wires if w and w.strip()]
    prefill_cmds = [c for c in wire_texts if c.split() and c.split()[0] in ("KP", "F")]
    is_cancel_exc = isinstance(err, concurrent.futures.CancelledError)
    engine_cancelled = any(
        (bs.startswith(b"@@FED") and b"cancelled=1" in bs.split())
        or (bs.startswith(b"@@DONE") and b"reason=cancelled" in bs.split())
        for bs in (b.strip() for b, _ in captured)
    )
    reason = ("cancelled" if is_cancel_exc else (type(err).__name__ if err is not None else gen_ret[1]))  # type: ignore[index]
    return {
        "fed": fed, "fed_ns": fed_ns, "t0_ns": t0_ns, "tokens": out, "reason": reason,
        "cancelled_exc": is_cancel_exc, "engine_cancelled": engine_cancelled,
        "err": err if not is_cancel_exc else None,
        "ttft_ms": ttft_ms, "wires": wire_texts, "prefill_cmds": prefill_cmds,
        "wire_tokens": wire_tokens, "on_prefill": prefill_restored,
        "n": (gen_ret[0] if gen_ret is not None else len(out)),
    }


def _prefill_cancel_verdict(
    fed: dict[str, Any],
    *,
    prompt: Sequence[int],
    mode: str,
    lat_ms: float | None,
    wire_texts: Sequence[str],
    cancel_signal_ok: bool = True,
    synced: bool = True,
    budget_ms: float = PREFILL_CANCEL_BUDGET_MS,
) -> dict[str, Any]:
    """Strict P1-7 prefill-cancel cell qualification over unfiltered wire command text."""
    fed_n = fed.get("n")
    eval_n = fed.get("eval")
    fed_n_ok = isinstance(fed_n, int) and fed_n == len(prompt)
    eval_ok = isinstance(eval_n, int) and 0 < eval_n <= len(prompt)
    cancelled_reply = fed.get("cancelled") == "1"
    cancelled_ok = bool(cancelled_reply and cancel_signal_ok)

    verbs: list[str] = []
    wire_strs = [str(w) for w in wire_texts]
    for w in wire_strs:
        parts = w.split()
        if parts:
            verbs.append(parts[0])
    expected_prefill = [mode, *(str(t) for t in prompt)]
    expected_prefill_str = " ".join(expected_prefill)
    no_embedded_nl = all("\n" not in w and "\r" not in w for w in wire_strs)
    # Exact sequence: mode prefill once, bare X once, in order, no embedded newlines or extra tokens.
    wire_mode_ok = bool(no_embedded_nl and wire_strs == [expected_prefill_str, "X"])
    lat_ok = bool(lat_ms is not None and math.isfinite(float(lat_ms)) and float(lat_ms) <= budget_ms)
    ok = bool(fed_n_ok and eval_ok and cancelled_ok and wire_mode_ok and lat_ok and synced)
    return {
        "ok": ok, "fed_n": fed_n, "eval": eval_n, "fed_n_ok": fed_n_ok, "eval_ok": eval_ok,
        "cancelled_reply": cancelled_reply, "cancelled_ok": cancelled_ok,
        "wire_mode_ok": wire_mode_ok, "lat_ok": lat_ok, "synced": bool(synced),
        "wire_verbs": verbs[:8],
    }


def _raw_reference(client: RawServeClient, ids: list[int], n: int) -> list[int]:
    _check_client_abort(client)
    client.command("R")
    if client.caps.get("sampling") == "1":
        client.command("S reset")
    client.prefill(ids, mode="F")
    res = client.generate(n)
    return list(res["tokens"])


def _worker_reference(worker: server.EngineWorker, ids: list[int], n: int) -> list[int]:
    worker.reset()
    out: list[int] = []
    worker.generate_with_reason(ids, n, [], out.append)
    return out


def section_g2_cancel(client: Any, pool: list[int], *, backend: str, model_name: str,
                      gen_tokens: int = 2048, n_cancels: int = 5) -> dict[str, Any]:
    name = f"g2_cancel::{backend}::{model_name}"
    if not getattr(client, "supports_cancel", False):
        print(f"SKIPPED {name}: engine @@CAP does not advertise cancel=1", flush=True)
        return {"name": name, "status": "SKIPPED", "pass": False, "reason": "cancel=0"}
    latencies: list[float] = []
    extra_total = 0
    details = []
    base = _make_ids(pool, 96, 0)
    try:
        prev_cancel_done = sum(1 for l in client.stdout_lines if _line_has_cancel_marker(l)) if backend == "worker" else 0
        for i in range(n_cancels):
            _check_client_abort(client)
            ids = _make_ids(pool, 96, i * 32)
            if backend == "raw":
                client.prefill(ids, mode="KP")
                res = client.generate(gen_tokens, cancel_after_tokens=24 + i)
                lat = float(res["cancel_ms"]) if res.get("cancel_ms") is not None else 1e9
                # Record raw extra_client_tokens into details/totals BEFORE any terminal-state raise.
                extra = int(res.get("extra_client_tokens", 0))
                extra_total += extra
                details.append({"cancel_ms": round(lat, 3), "extra_client_tokens": extra})
                if not res["x_sent"] or res["reason"] != "cancelled" or res["unsolicited_after_done"]:
                    raise RuntimeError(f"unexpected G2 cancel terminal state: {res['reason']} x={res['x_sent']}")
                latencies.append(lat)
            else:
                if i == 0:
                    client.worker.reset()
                cancel = threading.Event()
                holder: dict[str, Any] = {"t_set": None}
                orig_set = cancel.set

                def mark_set():
                    holder["t_set"] = time.monotonic_ns()
                    orig_set()

                cancel.set = mark_set  # type: ignore[method-assign]
                t_first = [None]
                toks: list[int] = []
                after_cancel = [0]

                def on_token(tid: int):
                    now_ns = time.monotonic_ns()
                    if holder["t_set"] is not None and now_ns > holder["t_set"]:
                        after_cancel[0] += 1
                        return
                    toks.append(tid)
                    if t_first[0] is None:
                        t_first[0] = now_ns
                    if len(toks) >= 24 + i:
                        cancel.set()

                obs = server._PrefillObserver(lambda r: None)
                try:
                    client.worker.generate_with_reason(ids, gen_tokens, [], on_token,
                                                       on_prefill=obs, cancel_event=cancel)
                    raise RuntimeError("G2 cancel completed without CancelledError")
                except concurrent.futures.CancelledError:
                    t_exc_ns = time.monotonic_ns()
                lat = ((t_exc_ns - holder["t_set"]) / 1e6 if holder["t_set"] is not None else 1e9)
                extra = after_cancel[0]
                cancel_done_now = sum(1 for l in client.stdout_lines if _line_has_cancel_marker(l))
                if cancel_done_now <= prev_cancel_done:
                    raise RuntimeError("worker G2 cancel had no @@DONE reason=cancelled engine termination")
                prev_cancel_done = cancel_done_now
                extra_total += extra
                details.append({"cancel_ms": round(lat, 3), "extra_client_tokens": extra})
                latencies.append(lat)
        p95 = nearest_rank_p95(latencies)
        ok = p95 <= CANCEL_P95_BUDGET_MS and extra_total == 0 and len(latencies) == n_cancels
        row = {
            "name": name, "status": "PASS" if ok else "FAIL", "pass": ok,
            "latencies_ms": [round(x, 3) for x in latencies], "p95_ms": round(p95, 3),
            "p95_budget_ms": CANCEL_P95_BUDGET_MS, "extra_client_tokens": extra_total,
            "details": details,
        }
    except Exception as exc:  # noqa: BLE001
        row = {"name": name, "status": "FAIL", "pass": False, "error": f"{type(exc).__name__}: {exc}",
               "latencies_ms": latencies, "extra_client_tokens": extra_total, "details": details}
    print(f"{row['status']} {name} p95_ms={row.get('p95_ms')} extra_client_tokens={extra_total} "
          f"({row.get('error', '')})", flush=True)
    return row


def run_prefill_chunk_cells(make_client: Callable[[dict[str, str] | None, str], Any], pool: list[int],
                            *, backend: str, model_name: str, prefill_tokens: int = 4096,
                            cancel_delay_s: float = 0.03) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for chunk in (64, 128):
        for mode in ("KP", "F"):
            name = f"prefill_chunk_cancel::{backend}::{model_name}::chunk{chunk}::{mode}"
            client = None
            close_info: dict[str, Any] = {"clean": True, "unreaped": False}
            aborted_launch = False
            try:
                client = make_client({"B70_PREFILL_CHUNK": str(chunk)}, f"{name}")
                if not getattr(client, "supports_cancel", False):
                    print(f"SKIPPED {name}: engine @@CAP does not advertise cancel=1", flush=True)
                    close_info = _safe_close_client(client)
                    client = None
                    skipped_ok = bool(close_info.get("clean") and not close_info.get("unreaped"))
                    rows.append({"name": name, "status": "SKIPPED" if skipped_ok else "FAIL",
                                 "pass": False})
                    continue
                ids = _make_ids(pool, prefill_tokens, (chunk * 13 + (0 if mode == "KP" else 997)) % 300)
                lat = None
                synced = False
                wire_texts: list[str] = []
                cancel_signal_ok = True

                if backend == "raw":
                    client.command("R")  # clean sequence before KP and required before F
                    start_idx = len(client.sent_lines)
                    fed = client.prefill_cancel(ids, mode=mode, delay_s=cancel_delay_s)
                    lat = float(fed["cancel_ms"])
                    # Do not filter G/G2/R out of the observed wire sequence.
                    wire_texts = list(client.sent_lines[start_idx:])
                    probe = _make_ids(pool, 16, chunk % 50)
                    f2 = client.prefill(probe, mode="KP")
                    synced = bool(f2["ok"])
                elif mode == "KP":
                    cancel = threading.Event()
                    holder: dict[str, int] = {}

                    def timer_fn():
                        holder["t_set"] = time.monotonic_ns()
                        cancel.set()

                    client.worker.reset()
                    tmr = threading.Timer(cancel_delay_s, timer_fn)
                    tmr.start()
                    try:
                        res = _worker_prefill_generate(client.worker, ids, 8, cancel_event=cancel)
                    finally:
                        tmr.cancel()
                        tmr.join(timeout=1.0)
                    fed = res["fed"]
                    cancel_signal_ok = bool(res["cancelled_exc"] and res["engine_cancelled"])
                    wire_texts = list(res["wires"])
                    lat = ((res["fed_ns"] - holder["t_set"]) / 1e6
                           if res["fed_ns"] is not None and "t_set" in holder else 1e9)
                    probe = _make_ids(pool, 16, chunk % 50)
                    out: list[int] = []
                    client.worker.generate_with_reason(probe, 2, [], out.append)
                    synced = not client.worker.broken and bool(out)
                else:
                    # Explicit F wire test on the worker pipe under worker.lock, with external send_cancel.
                    worker = client.worker
                    worker.reset()
                    holder = {}
                    orig_sc = worker.send_cancel

                    def timed_sc():
                        holder["t_x"] = time.monotonic_ns()
                        holder["send_ok"] = orig_sc()

                    fed_list: list[tuple[str, int]] = []
                    tmr: threading.Timer | None = None
                    with _worker_pipe_spy(worker) as (captured, wires):
                        try:
                            with worker.lock:
                                prev_d = worker._drain_deadline
                                try:
                                    worker._write_all(("F " + " ".join(str(t) for t in ids) + "\n").encode("ascii"))
                                    # Start cancel timer only AFTER F bytes are on the pipe (no pre-F scheduling X).
                                    tmr = threading.Timer(cancel_delay_s, timed_sc)
                                    tmr.start()
                                    deadline = time.monotonic() + 10.0
                                    while time.monotonic() < deadline:
                                        if any(b.strip().startswith(b"@@FED") for b, _ in captured):
                                            break
                                        worker._drain_deadline = time.monotonic() + 0.05
                                        try:
                                            worker._readline_bytes()
                                        except TimeoutError:
                                            continue
                                        finally:
                                            worker._drain_deadline = prev_d
                                finally:
                                    worker._drain_deadline = prev_d
                                    with worker._get_tx_lock():
                                        worker._cancel_sent = False
                                        worker._cancel_write_failed = False
                            wire_texts = [w.decode("utf-8", errors="replace").strip()
                                          for w in wires if w.strip()]
                            for b, ns in captured:
                                if b.strip().startswith(b"@@FED"):
                                    fed_list.append((b.strip().decode("utf-8", errors="replace"), ns))
                        finally:
                            if tmr is not None:
                                tmr.cancel()
                                tmr.join(timeout=1.0)
                    fed = parse_fed(fed_list[0][0]) if fed_list else parse_fed("@@ERR none")
                    cancel_signal_ok = bool(fed_list and holder.get("send_ok") is True)
                    lat = ((fed_list[0][1] - holder["t_x"]) / 1e6
                           if fed_list and "t_x" in holder else 1e9)
                    probe = _make_ids(pool, 16, chunk % 50)
                    out = []
                    worker.generate_with_reason(probe, 2, [], out.append)
                    synced = not worker.broken and bool(out)

                verdict = _prefill_cancel_verdict(
                    fed, prompt=ids, mode=mode, lat_ms=lat, wire_texts=wire_texts,
                    cancel_signal_ok=cancel_signal_ok, synced=synced,
                )
                ok = bool(verdict["ok"])
                row = {
                    "name": name, "status": "PASS" if ok else "FAIL", "pass": ok,
                    "chunk": chunk, "mode": mode, "cancel_ms": round(float(lat if lat is not None else -1), 3),
                    "budget_ms": PREFILL_CANCEL_BUDGET_MS,
                    **{k: verdict[k] for k in (
                        "fed_n", "eval", "fed_n_ok", "eval_ok", "cancelled_reply", "cancelled_ok",
                        "wire_mode_ok", "lat_ok", "synced", "wire_verbs",
                    )},
                    "wire_cmds": [c[:24] for c in wire_texts[:4]],
                }
            except Exception as exc:  # noqa: BLE001
                if isinstance(exc, _CampaignAbortError):
                    aborted_launch = True
                row = {"name": name, "status": "FAIL", "pass": False, "error": f"{type(exc).__name__}: {exc}"}
            finally:
                if client is not None:
                    close_info = _safe_close_client(client)
                    client = None
            if not close_info.get("clean") or close_info.get("unreaped"):
                row["pass"] = False
                row["status"] = "FAIL"
                row["teardown"] = close_info
            print(f"{row['status']} {name} cancel_ms={row.get('cancel_ms')} ({row.get('error', '')})", flush=True)
            rows.append(row)
            if aborted_launch:
                return rows
    return rows


def section_prefix_retention(make_client: Callable[[dict[str, str] | None, str], Any], pool: list[int], *,
                             backend: str, model_name: str, ref_client: Any = None,
                             temp: float = 0.7, ref_tokens: int = 32) -> dict[str, Any]:
    name = f"prefix_retention::{backend}::{model_name}"
    close_infos: list[dict[str, Any]] = []
    own_ref = False
    if ref_client is None:
        ref_client = make_client({"B70_HOST_CACHE": "0"}, f"{name}.ref")
        own_ref = True
    cases: list[dict[str, Any]] = []

    def run_case(key: str, fn: Callable[[], dict[str, Any]]) -> None:
        try:
            c = fn()
            c["case"] = key
        except Exception as exc:  # noqa: BLE001
            c = {"case": key, "pass": False, "error": f"{type(exc).__name__}: {exc}"}
        cases.append(c)

    # ---- 1. True live-VRAM KP retention with B70_HOST_CACHE=0 (NO mutating probe) ----
    def live_vram_case() -> dict[str, Any]:
        hc0 = make_client({"B70_HOST_CACHE": "0"}, f"{name}.hc0")
        try:
            if not getattr(hc0, "supports_cancel", False):
                return {"pass": False, "error": "hc0 client does not advertise cancel=1"}
            if hc0.caps.get("host_cache") != "0":
                return {"pass": False, "error": f"B70_HOST_CACHE=0 not confirmed in @@CAP host_cache={hc0.caps.get('host_cache')}"}
            mtp_zero_ok = (hc0.cmd[hc0.cmd.index("--mtp") + 1] == "0"
                           if backend == "raw" and "--mtp" in hc0.cmd
                           else int(getattr(hc0.worker, "mtp", -1)) == 0)
            branch_a = _make_ids(pool, 352, 11)

            # Clean setup reset BEFORE capture window; never send R again after branch_a starts.
            _check_client_abort(hc0)
            if backend == "raw":
                hc0.command("R")
                if hc0.caps.get("sampling") == "1":
                    hc0.command("S reset")
                after_setup_sent = len(hc0.sent_lines)
                hc0.prefill(branch_a, mode="KP")
                c1 = hc0.generate(ref_tokens * 4, cancel_after_tokens=12)
                if (c1["reason"] != "cancelled" or not c1["x_sent"] or c1["unsolicited_after_done"]):
                    return {"pass": False, "error": f"branch_a G2 not cleanly cancelled: {c1['reason']}"}
                wire_tokens = list(c1["all_tokens"])
            else:
                hc0.worker.reset()
                res_c = _worker_prefill_generate(hc0.worker, branch_a, ref_tokens * 4, cancel_at_tokens=12)
                if not (res_c["cancelled_exc"] and res_c["engine_cancelled"]):
                    return {"pass": False, "error": f"worker branch_a lacked engine cancel terminal: {res_c['reason']}"}
                if res_c["fed"].get("cancelled") == "1":
                    return {"pass": False, "error": "worker branch_a cancelled in prefill, expected mid-G2 cancel"}
                wire_tokens = list(res_c["wire_tokens"])
            if len(wire_tokens) < 12:
                return {"pass": False, "error": f"too few wire tokens before cancel: {len(wire_tokens)}"}

            # Directly extend branch_a + wire_tokens (live KV committed either all or all-1 wire tokens).
            ext = _make_ids(pool, 40, 503)
            target_prompt = branch_a + list(wire_tokens) + ext

            _check_client_abort(hc0)
            if backend == "raw":
                pre_kp_idx = len(hc0.sent_lines)
                t_kp0 = time.monotonic_ns()
                fed1 = hc0.prefill(target_prompt, mode="KP")
                r1 = hc0.generate(ref_tokens)
                got = list(r1["tokens"])
                ttft_ms = (r1["ttft_from_kp_ms"] if r1.get("ttft_from_kp_ms") is not None
                           else ((r1["t_first_ns"] - t_kp0) / 1e6 if r1.get("t_first_ns") else fed1["ttfed_ms"]))
                sent_after_setup = hc0.sent_lines[after_setup_sent:]
                kp_wires = [l for l in hc0.sent_lines[pre_kp_idx:]
                            if l.split() and l.split()[0] in ("KP", "F")]
                expected_kp_wire = "KP " + " ".join(str(t) for t in target_prompt)
                wire_prefill_ok = kp_wires == [expected_kp_wire] and not r1.get("unsolicited_after_done")
                no_reset_ok = "R" not in [l.split()[0] for l in sent_after_setup if l.split()]
            else:
                res1 = _worker_prefill_generate(hc0.worker, target_prompt, ref_tokens)
                fed1 = res1["fed"]
                got = list(res1["tokens"])
                ttft_ms = res1["ttft_ms"]
                expected_kp_wire = "KP " + " ".join(str(t) for t in target_prompt)
                wire_prefill_ok = (res1["err"] is None and not res1["cancelled_exc"]
                                   and res1["prefill_cmds"] == [expected_kp_wire])
                branch_verbs = [w.split()[0] for w in res_c["wires"] if w.split()]
                target_verbs = [w.split()[0] for w in res1["wires"] if w.split()]
                no_reset_ok = "R" not in branch_verbs and "R" not in target_verbs

            restored = fed1.get("restored")
            eval_n = fed1.get("eval")
            min_restored = len(branch_a) + len(wire_tokens) - 1
            max_restored = len(branch_a) + len(wire_tokens)
            restored_ok = isinstance(restored, int) and min_restored <= restored <= max_restored
            sum_ok = (isinstance(restored, int) and isinstance(eval_n, int)
                      and restored + eval_n == len(target_prompt))
            eval_ok = isinstance(eval_n, int) and eval_n > 0 and sum_ok
            restore_ms_ok = fed1.get("restore_ms") == 0.0
            cancelled_ok = fed1.get("cancelled") == "0"
            ttft_ok = ttft_ms is not None and math.isfinite(float(ttft_ms)) and ttft_ms <= TTFT_BUDGET_MS
            got_sha = sha_ids(got)
            passed = bool(restored_ok and eval_ok and sum_ok and restore_ms_ok and cancelled_ok
                          and ttft_ok and wire_prefill_ok and no_reset_ok and mtp_zero_ok)
            return {
                "pass": passed,
                "host_cache": "0", "wire_tokens_n": len(wire_tokens),
                "min_restored": min_restored, "max_restored": max_restored,
                "restored": restored, "evaluated": eval_n, "eval": eval_n,
                "prompt_len": len(target_prompt), "sum_ok": sum_ok,
                "restore_ms": fed1.get("restore_ms"), "ttft_ms": (round(float(ttft_ms), 3) if ttft_ms is not None else None),
                "restored_ok": restored_ok, "eval_ok": eval_ok, "restore_ms_ok": restore_ms_ok,
                "cancelled_ok": cancelled_ok, "cancelled": fed1.get("cancelled"),
                "no_reset_ok": no_reset_ok, "mtp_zero_ok": mtp_zero_ok,
                "ttft_ok": ttft_ok, "wire_prefill_ok": wire_prefill_ok, "got_sha": got_sha, "got_n": len(got),
                "target_prompt": target_prompt, "_got": got, "_target_prompt": target_prompt,
            }
        finally:
            close_infos.append(_safe_close_client(hc0))

    # ---- 2. Separate divergent host-cache restore from an explicitly saved common prefix ----
    def host_cache_case() -> dict[str, Any]:
        hc1 = make_client({"B70_HOST_CACHE": "1", "B70_HOST_CACHE_MIN": "16"}, f"{name}.hc1")
        try:
            if not getattr(hc1, "supports_cancel", False):
                return {"pass": False, "error": "hc1 client does not advertise cancel=1"}
            if hc1.caps.get("host_cache") != "1":
                return {"pass": False, "error": f"B70_HOST_CACHE=1 not active in @@CAP host_cache={hc1.caps.get('host_cache')}"}
            saved_len = 224
            common = _make_ids(pool, saved_len, 0)

            # Explicitly save common prefix into host cache via an uncancelled completion (finish_request),
            # then choose a divergent suffix that differs from the generated continuation at index saved_len
            # so the exact 224-token snapshot (not common+gen) is the longest matching host-cache entry.
            _check_client_abort(hc1)
            if backend == "raw":
                hc1.command("R")
                if hc1.caps.get("sampling") == "1":
                    hc1.command("S reset")
                hc1.prefill(common, mode="F")
                saved_gen = hc1.generate(8)
                if saved_gen["reason"] == "cancelled" or not saved_gen["tokens"]:
                    return {"pass": False, "error": "unexpected cancel/empty gen while saving common prefix"}
                first_saved_tok = saved_gen["tokens"][0]
                div_suffix = _make_ids(pool, 176, 901)
                for off in (901, 977, 1051, 1123, 1199, 1277):
                    cand = _make_ids(pool, 176, off)
                    if cand[0] != first_saved_tok:
                        div_suffix = cand
                        break
                div_prompt = common + div_suffix
                # Replace live VRAM rows so KP cannot satisfy from live VRAM prefix alone.
                _check_client_abort(hc1)
                hc1.command("R")
                t_kp0 = time.monotonic_ns()
                fed2 = hc1.prefill(div_prompt, mode="KP")
                r2 = hc1.generate(ref_tokens)
                got2 = list(r2["tokens"])
                ttft2 = (r2["ttft_from_kp_ms"] if r2.get("ttft_from_kp_ms") is not None
                         else ((r2["t_first_ns"] - t_kp0) / 1e6 if r2.get("t_first_ns") else fed2["ttfed_ms"]))
                wire_prefill_ok = True
            else:
                hc1.worker.reset()
                saved_toks: list[int] = []
                hc1.worker.generate_with_reason(common, 8, [], saved_toks.append)
                if not saved_toks:
                    return {"pass": False, "error": "empty generation while saving common prefix"}
                div_suffix = _make_ids(pool, 176, 901)
                for off in (901, 977, 1051, 1123, 1199, 1277):
                    cand = _make_ids(pool, 176, off)
                    if cand[0] != saved_toks[0]:
                        div_suffix = cand
                        break
                div_prompt = common + div_suffix
                # Clear live sequence via R (host cache persists across R).
                _check_client_abort(hc1)
                hc1.worker.reset()
                res2 = _worker_prefill_generate(hc1.worker, div_prompt, ref_tokens)
                fed2 = res2["fed"]
                got2 = list(res2["tokens"])
                ttft2 = res2["ttft_ms"]
                wire_prefill_ok = (res2["err"] is None and not res2["cancelled_exc"]
                                   and len(res2["prefill_cmds"]) == 1
                                   and res2["prefill_cmds"][0].split()[0] == "KP")

            restored_ok = isinstance(fed2.get("restored"), int) and fed2["restored"] == saved_len
            sum_ok = (isinstance(fed2.get("restored"), int) and isinstance(fed2.get("eval"), int)
                      and fed2["restored"] + fed2["eval"] == len(div_prompt))
            restore_ms_ok = fed2.get("restore_ms") is not None and fed2["restore_ms"] > 0.0
            ttft_ok = ttft2 is not None and math.isfinite(float(ttft2)) and ttft2 <= TTFT_BUDGET_MS
            got_sha = sha_ids(got2)
            return {
                "pass": bool(restored_ok and sum_ok and restore_ms_ok and ttft_ok and wire_prefill_ok),
                "host_cache": "1", "common_len": len(common), "saved_len": saved_len,
                "explicit_saved_common": True,
                "restored": fed2.get("restored"), "evaluated": fed2.get("eval"), "eval": fed2.get("eval"),
                "restore_ms": fed2.get("restore_ms"), "ttft_ms": round(float(ttft2), 3),
                "restored_ok": restored_ok, "eval_ok": sum_ok, "restore_ms_ok": restore_ms_ok,
                "ttft_ok": ttft_ok, "wire_prefill_ok": wire_prefill_ok, "got_sha": got_sha, "got_n": len(got2),
                "_got": got2, "_target_prompt": div_prompt,
            }
        finally:
            close_infos.append(_safe_close_client(hc1))

    try:
        run_case("live_vram_kp", live_vram_case)
        run_case("divergent_host_cache", host_cache_case)

        # References computed AFTER retention checks in a separate process (never pre-warms test host cache).
        for c in cases:
            if c.get("_target_prompt") is None:
                continue
            prompt = c["_target_prompt"]
            try:
                _check_client_abort(ref_client)
                if backend == "raw":
                    ref_tokens_list = _raw_reference(ref_client, prompt, ref_tokens)
                else:
                    ref_tokens_list = _worker_reference(ref_client.worker, prompt, ref_tokens)
                ref_sha = sha_ids(ref_tokens_list)
                c["ref_sha"] = ref_sha
                c["sha_exact"] = (c.get("got_sha") == ref_sha and len(c.get("_got", [])) == len(ref_tokens_list)
                                  and len(ref_tokens_list) > 0)
                c["pass"] = bool(c.get("pass") and c["sha_exact"])
            except Exception as exc:  # noqa: BLE001
                c["sha_exact"] = False
                c["pass"] = False
                c["ref_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        for c in cases:
            c.pop("_target_prompt", None)
            c.pop("_got", None)
        if own_ref and ref_client is not None:
            close_infos.append(_safe_close_client(ref_client))

    close_ok = all(ci.get("clean") and not ci.get("unreaped") for ci in close_infos)
    ok = bool(cases) and all(c.get("pass") for c in cases) and close_ok
    row = {
        "name": name, "status": "PASS" if ok else "FAIL", "pass": ok, "temp": 0.0,
        "cases": cases, "close_ok": close_ok,
    }
    print(f"{row['status']} {name} cases={[(c['case'], c['pass'], c.get('error', '')) for c in cases]}", flush=True)
    return row


def section_soak(make_client: Callable[[dict[str, str] | None, str], Any], pool: list[int], *,
                 backend: str, model_name: str, cycles: int = 20, ref_client: Any = None) -> dict[str, Any]:
    name = f"cancel_resoak_eof::{backend}::{model_name}"
    hangs = 0
    desyncs = 0
    unreaped_any = False
    bad_teardown = False
    eof_tests = 0
    cur = None
    probe_client = None
    own_ref = ref_client is None
    completed = 0
    errors: list[str] = []
    skipped = False

    def accum(info: dict[str, Any]) -> None:
        nonlocal unreaped_any, bad_teardown
        unreaped_any = unreaped_any or bool(info.get("unreaped"))
        if not info.get("clean") or info.get("unreaped"):
            bad_teardown = True

    def ref_for(ext_prompt: list[int]) -> list[int]:
        _check_client_abort(ref_client)
        if backend == "raw":
            return _raw_reference(ref_client, ext_prompt, 6)
        return _worker_reference(ref_client.worker, ext_prompt, 6)

    try:
        probe_client = make_client(None, f"{name}.init")
        supports_cancel = bool(getattr(probe_client, "supports_cancel", False))
        accum(_safe_close_client(probe_client))
        probe_client = None
        if not supports_cancel:
            print(f"SKIPPED {name}: engine @@CAP does not advertise cancel=1", flush=True)
            skipped = True
        for c in ([] if skipped else range(cycles)):
            if cur is None:
                cur = make_client(None, f"{name}.c{c}")
            ids = _make_ids(pool, 64 + (c % 5) * 16, (c * 37) % 200)
            ext = ids + _make_ids(pool, 8, 900 + c)
            div = _make_ids(pool, 56, 1300 + c * 11)
            try:
                if not skipped and ref_client is None:
                    ref_client = make_client({"B70_HOST_CACHE": "0"}, f"{name}.ref")
                    own_ref = True
                if backend == "raw":
                    # Separate-process reference: never pre-warm the soak engine with ext.
                    ref1 = ref_for(ext)

                    cur.prefill(ids, mode="KP")
                    r = cur.generate(64, cancel_after_tokens=3 + (c % 4))
                    if (not r["x_sent"] or r["reason"] != "cancelled" or r["unsolicited_after_done"]
                            or r.get("extra_client_tokens", 0) != 0):
                        desyncs += 1
                        errors.append(f"cycle {c} bad raw cancel state {r['reason']}")
                    f1 = cur.prefill(ext, mode="KP")
                    r1 = cur.generate(6)
                    if f1["n"] != len(ext) or r1["tokens"] != ref1 or not ref1 or r1["unsolicited_after_done"]:
                        desyncs += 1
                        errors.append(f"cycle {c} raw first follow-up mismatch len={len(r1['tokens'])}")
                    f2 = cur.prefill(div, mode="KP")
                    r2 = cur.generate(6)
                    if f2["n"] != len(div) or r2["unsolicited_after_done"] or not r2["tokens"]:
                        desyncs += 1
                        errors.append(f"cycle {c} raw divergent barge-in desync")
                    if c % 5 == 4:
                        info = cur.close_eof(eof_timeout_s=15.0)
                        accum(info)
                        eof_tests += 1
                        if info.get("eof_timed_out"):
                            hangs += 1
                            errors.append(f"cycle {c} stdin EOF shutdown timed out")
                        elif info.get("rc") != 0:
                            desyncs += 1
                            errors.append(f"cycle {c} stdin EOF rc={info.get('rc')}")
                        cur = None
                else:
                    _check_client_abort(cur)
                    eng = cur.worker
                    ref1 = ref_for(ext)
                    cancel = threading.Event()
                    cnt = [0]

                    def on_t(_tid: int):
                        cnt[0] += 1
                        if cnt[0] == 3 + (c % 4):
                            cancel.set()

                    marker_before = sum(1 for l in cur.stdout_lines if _line_has_cancel_marker(l))
                    cancel_exc = False
                    try:
                        eng.generate_with_reason(ids, 64, [], on_t, cancel_event=cancel)
                    except concurrent.futures.CancelledError:
                        cancel_exc = True
                    marker_after = sum(1 for l in cur.stdout_lines if _line_has_cancel_marker(l))
                    # Require token callback, CancelledError, and exact-token engine cancel terminal evidence.
                    if not cancel_exc or marker_after <= marker_before or cnt[0] <= 0:
                        desyncs += 1
                        errors.append(
                            f"cycle {c} worker soak cancel lacked cancel termination "
                            f"(exc={cancel_exc}, token_callbacks={cnt[0]})"
                        )

                    _check_client_abort(cur)
                    out1: list[int] = []
                    eng.generate_with_reason(ext, 6, [], out1.append)
                    if out1 != ref1 or not out1:
                        desyncs += 1
                        errors.append(f"cycle {c} worker first follow-up output mismatch")
                    _check_client_abort(cur)
                    out2: list[int] = []
                    eng.generate_with_reason(div, 6, [], out2.append)
                    if not out2 or eng.broken:
                        desyncs += 1
                        errors.append(f"cycle {c} worker divergent follow-up failed")
                    if c % 5 == 4:
                        info = cur.close_eof(eof_timeout_s=15.0)
                        accum(info)
                        eof_tests += 1
                        if info.get("eof_timed_out"):
                            hangs += 1
                            errors.append(f"cycle {c} worker stdin EOF shutdown timed out")
                        elif info.get("rc") != 0:
                            desyncs += 1
                            errors.append(f"cycle {c} worker stdin EOF rc={info.get('rc')}")
                        cur = None
                completed += 1
            except (TimeoutError, EOFError) as exc:
                hangs += 1
                errors.append(f"cycle {c} hang/EOF: {type(exc).__name__}: {exc}")
                if cur is not None:
                    accum(_safe_close_client(cur))
                    cur = None
                break
            except Exception as exc:  # noqa: BLE001
                desyncs += 1
                errors.append(f"cycle {c} {type(exc).__name__}: {exc}")
                if cur is not None:
                    accum(_safe_close_client(cur))
                    cur = None
                if isinstance(exc, _CampaignAbortError):
                    break
                break
        if cur is not None:
            accum(_safe_close_client(cur))
            cur = None
    finally:
        if cur is not None:
            accum(_safe_close_client(cur))
            cur = None
        if probe_client is not None:
            accum(_safe_close_client(probe_client))
        if own_ref and ref_client is not None:
            accum(_safe_close_client(ref_client))

    if skipped and not bad_teardown and not unreaped_any:
        return {"name": name, "status": "SKIPPED", "pass": False}
    ok = (not skipped and cycles >= 20 and completed == cycles and completed >= 20 and hangs == 0 and desyncs == 0
          and not unreaped_any and not bad_teardown and eof_tests >= max(1, cycles // 5))
    row = {
        "name": name, "status": "PASS" if ok else "FAIL", "pass": ok,
        "cycles_completed": completed, "cycles_requested": cycles, "eof_tests": eof_tests,
        "hangs": hangs, "desync": desyncs, "unreaped": unreaped_any, "bad_teardown": bad_teardown,
        "errors": errors[:10],
    }
    print(f"{row['status']} {name} cycles={completed}/{cycles} hangs={hangs} desync={desyncs} eof={eof_tests}", flush=True)
    return row


# --------------------------------------------------------------------------------------------------
# Fault aggregation over all client logs + journal
# --------------------------------------------------------------------------------------------------
def collect_fault_tally(journal: FaultJournal | None, out_dir: Path, tags: Sequence[str],
                        *, tag_backends: dict[str, str] | None = None) -> dict[str, Any]:
    j_lines = journal.since_cursor() if journal is not None else None
    stderr_lines: list[str] = []
    stdout_lines: list[str] = []
    stderr_files: set[Path] = set()
    stdout_files: set[Path] = set()
    # Strictly current-run tags and their own backend's stderr filename; never glob other logs in --out-dir.
    for tag in tags:
        backend = (tag_backends or {}).get(tag)
        if backend == "worker":
            stderr_files.add(out_dir / f"{tag}.worker_stderr.log")
        else:
            stderr_files.add(out_dir / f"{tag}.stderr.log")
        stdout_files.add(out_dir / f"{tag}.stdout_faults.log")
    for p in sorted(stderr_files):
        if p.exists():
            stderr_lines.extend(count_fault_lines(p.read_text(encoding="utf-8", errors="replace")))
    for p in sorted(stdout_files):
        if p.exists():
            stdout_lines.extend(count_fault_lines(p.read_text(encoding="utf-8", errors="replace")))
    total, clean = combine_fault_total(
        journal_lines=j_lines, stderr_lines=stderr_lines, stdout_lines=stdout_lines,
    )
    return {
        "total_new_gpu_faults": total,
        "faults_clean": clean,
        "journal_ok": j_lines is not None,
        "journal_fault_lines": len(j_lines) if j_lines is not None else -1,
        "stderr_fault_lines": len(stderr_lines),
        "stdout_fault_lines": len(stdout_lines),
    }


def _evaluate_abort_reasons(*, tally: dict[str, Any], has_unreaped: bool) -> list[str]:
    reasons: list[str] = []
    if has_unreaped:
        reasons.append("unreaped child process detected during teardown")
    if not tally.get("faults_clean"):
        reasons.append(
            "GPU fault or journal error detected "
            f"(faults={tally.get('total_new_gpu_faults')}, journal_ok={tally.get('journal_ok')}, "
            f"stdout={tally.get('stdout_fault_lines')}, stderr={tally.get('stderr_fault_lines')})"
        )
    return reasons


def _write_receipts(out_dir: Path, receipt: dict[str, Any]) -> Path:
    receipt_path = out_dir / "wave_p0_cancel_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = out_dir / "wave_p0_cancel_receipt.md"
    lines = [
        "# Wave-P0 Cancel Live Qualification Receipt", "",
        f"- Overall OK: `{receipt['overall_ok']}`",
        f"- Card: `{receipt['card']}`",
        f"- Binary: `{receipt['binary']}`",
        f"- Passed / Failed / Skipped: {receipt['passed']} / {receipt['failed']} / {receipt['skipped']}",
        f"- Total new GPU faults: {receipt['total_new_gpu_faults']} (faults_clean={receipt['faults_clean']})",
        f"- Unreaped processes: `{receipt['unreaped_processes']}` (leftover={receipt['leftover_processes']})",
        f"- Unsuccessful teardowns: {receipt['unsuccessful_teardowns']}",
        f"- Aborted on fault/unreaped: `{receipt['aborted']}` ({'; '.join(receipt['abort_reasons'])})",
        "", "## Sections", "", "| Section | Status | Pass | Detail |", "|---|---|---|---|",
    ]
    for r in receipt["rows"]:
        detail = r.get("error") or r.get("reason") or ""
        safe_detail = str(detail).replace("|", "/").replace("\n", " ")[:240]
        lines.append(f"| `{r['name']}` | {r['status']} | {r['pass']} | {safe_detail} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return receipt_path


def run_all(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    binary: Path = args.installed_binary if args.installed_binary is not None else args.binary
    journal: FaultJournal | None = None

    rows: list[dict[str, Any]] = []
    tags: list[str] = []
    tag_backends: dict[str, str] = {}
    unreaped_any = False
    leftover_leaked = 0
    close_start_idx = len(_CLOSE_RECORDS)
    with _ACTIVE_LOCK:
        preexisting_procs = set(_ACTIVE_PROCS)
    models = args.models if args.models else list(MODELS)
    abort_reasons: list[str] = []
    abort_row_added = False

    def current_close_records() -> list[dict[str, Any]]:
        return _CLOSE_RECORDS[close_start_idx:]

    def check_abort_state() -> list[str]:
        tally = collect_fault_tally(journal, out_dir, list(dict.fromkeys(tags)), tag_backends=tag_backends)
        close_unr = any(r.get("unreaped") for r in current_close_records())
        return _evaluate_abort_reasons(tally=tally, has_unreaped=close_unr)

    def note_abort(reasons: Sequence[str]) -> None:
        for r in reasons:
            if r not in abort_reasons:
                abort_reasons.append(r)

    def record_abort_once(scope: str) -> None:
        nonlocal abort_row_added
        if abort_reasons and not abort_row_added:
            rows.append({"name": f"campaign_abort::{scope}", "status": "FAIL", "pass": False,
                         "abort": True, "error": "; ".join(abort_reasons)})
            print(f"ABORT {rows[-1]['name']}: {rows[-1]['error']}", flush=True)
            abort_row_added = True

    def make_client_factory(model_path: Path, model_name: str, backend: str):
        def factory(extra_env: dict[str, str] | None, tag: str):
            # Hard chokepoint: never launch another child after a fault or unreaped process.
            reasons = check_abort_state()
            if reasons:
                note_abort(reasons)
                raise _CampaignAbortError("; ".join(abort_reasons))
            if tag not in tags:
                tags.append(tag)
            tag_backends[tag] = backend
            if backend == "raw":
                client = RawServeClient(binary, model_path, card=args.card, ctx=args.ctx, kv=args.kv,
                                        out_dir=out_dir, tag=tag, extra_env=extra_env)
            else:
                client = WorkerBackendClient(binary, model_path, card=args.card, ctx=args.ctx, kv=args.kv,
                                             out_dir=out_dir, tag=tag, extra_env=extra_env)
            client.abort_check = check_abort_state
            return client
        return factory

    receipt: dict[str, Any] = {}
    interrupted = False
    try:
        journal = (getattr(args, "_journal_override", None)
                   or FaultJournal(fake=bool(getattr(args, "_fake_journal", False))))
        for model_name in models:
            if abort_reasons:
                break
            model_path = MODELS.get(model_name, Path(model_name)) if isinstance(model_name, str) else Path(model_name)
            if model_name not in MODELS:
                model_name = Path(str(model_path)).stem
            if not model_path.is_file() and not getattr(args, "_fake_models", False):
                msg = f"SKIPPED model {model_name}: cached weights missing at {model_path}"
                print(msg, flush=True)
                rows.append({"name": f"model::{model_name}", "status": "SKIPPED", "pass": False, "reason": msg})
                continue
            for backend in ("raw", "worker"):
                if abort_reasons:
                    break
                factory = make_client_factory(model_path, model_name, backend)
                pool_client = None
                pool: list[int] = []
                pool_ok = False
                try:
                    pool_client = factory(None, f"pool.{backend}.{model_name}")
                    pool = _build_pool(pool_client)
                    pool_ok = True
                except Exception as exc:  # noqa: BLE001
                    row = {"name": f"startup::{backend}::{model_name}", "status": "FAIL", "pass": False,
                           "error": f"{type(exc).__name__}: {exc}"}
                    print(f"FAIL {row['name']} {row['error']}", flush=True)
                    rows.append(row)
                finally:
                    if pool_client is not None:
                        _safe_close_client(pool_client)
                    note_abort(check_abort_state())
                if not pool_ok or abort_reasons:
                    record_abort_once(f"{model_name}::{backend}")
                    continue

                # t1_client startup + G2 section always closed in try/finally.
                t1_client = None
                try:
                    t1_client = factory(None, f"t1.{backend}.{model_name}")
                    rows.append(section_g2_cancel(t1_client, pool, backend=backend, model_name=model_name,
                                                  gen_tokens=args.gen_tokens, n_cancels=args.g2_cancels))
                except Exception as exc:  # noqa: BLE001
                    rows.append({"name": f"g2_cancel::{backend}::{model_name}", "status": "FAIL", "pass": False,
                                 "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    if t1_client is not None:
                        _safe_close_client(t1_client)
                    note_abort(check_abort_state())
                if abort_reasons:
                    record_abort_once(f"{model_name}::{backend}")
                    continue

                try:
                    rows.extend(run_prefill_chunk_cells(
                        factory, pool, backend=backend, model_name=model_name,
                        prefill_tokens=args.prefill_tokens,
                        cancel_delay_s=args.prefill_cancel_delay_ms / 1000.0))
                except Exception as exc:  # noqa: BLE001
                    rows.append({"name": f"prefill_chunk_cancel::{backend}::{model_name}", "status": "FAIL",
                                 "pass": False, "error": f"{type(exc).__name__}: {exc}"})
                note_abort(check_abort_state())
                if abort_reasons:
                    record_abort_once(f"{model_name}::{backend}")
                    continue

                # ref_client (separate process) spans retention references and soak references.
                ref_client = None
                try:
                    ref_client = factory({"B70_HOST_CACHE": "0"}, f"ref.{backend}.{model_name}")
                    try:
                        rows.append(section_prefix_retention(
                            factory, pool, backend=backend, model_name=model_name, ref_client=ref_client,
                            temp=float(args.temp), ref_tokens=args.ref_tokens))
                    except Exception as exc:  # noqa: BLE001
                        rows.append({"name": f"prefix_retention::{backend}::{model_name}", "status": "FAIL",
                                     "pass": False, "error": f"{type(exc).__name__}: {exc}"})
                    note_abort(check_abort_state())
                    if not abort_reasons:
                        try:
                            rows.append(section_soak(factory, pool, backend=backend, model_name=model_name,
                                                     cycles=args.soak_cycles, ref_client=ref_client))
                        except Exception as exc:  # noqa: BLE001
                            rows.append({"name": f"cancel_resoak_eof::{backend}::{model_name}", "status": "FAIL",
                                         "pass": False, "error": f"{type(exc).__name__}: {exc}"})
                except Exception as exc:  # noqa: BLE001
                    rows.append({"name": f"ref_startup::{backend}::{model_name}", "status": "FAIL", "pass": False,
                                 "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    if ref_client is not None:
                        _safe_close_client(ref_client)
                    note_abort(check_abort_state())
                if abort_reasons:
                    record_abort_once(f"{model_name}::{backend}")
                    break
            # Post-model teardown fault/unreaped check.
            note_abort(check_abort_state())
            record_abort_once(model_name)
    except (Exception, server._StartupCancelled) as exc:
        # Includes _StartupCancelled (BaseException) so receipts are always produced.
        note_abort([f"fatal runner exception: {type(exc).__name__}: {exc}"])
        rows.append({"name": "fatal::run_all", "status": "FAIL", "pass": False,
                     "error": f"{type(exc).__name__}: {exc}"})
    except BaseException as exc:
        # KeyboardInterrupt / SystemExit after passing sections must never yield a PASS receipt.
        interrupted = True
        note_abort([f"interrupted runner abort: {type(exc).__name__}: {exc}"])
        rows.append({"name": "interrupted::run_all", "status": "FAIL", "pass": False,
                     "error": f"{type(exc).__name__}: {exc}"})
    finally:
        # Safety net: reap any stray child left active by THIS run (never preexisting processes).
        with _ACTIVE_LOCK:
            leftover = [p for p in _ACTIVE_PROCS if p not in preexisting_procs]
        for p in leftover:
            leftover_leaked += 1
            _, unr = reap_bounded(p, close_stdin=True)
            unreaped_any = unreaped_any or unr

        close_records = current_close_records()
        for rec in close_records:
            if rec.get("unreaped"):
                unreaped_any = True
        unsuccessful_teardowns = [t for t in close_records if t.get("unreaped") or not t.get("clean")]
        faults = collect_fault_tally(journal, out_dir, list(dict.fromkeys(tags)), tag_backends=tag_backends)
        ran_rows = [r for r in rows if r.get("status") != "SKIPPED"]
        skipped_rows = [r for r in rows if r.get("status") == "SKIPPED"]
        failed_rows = [r for r in ran_rows if not r.get("pass")]
        required_skips = [r for r in skipped_rows if not r.get("pass")]
        overall_ok = (
            not failed_rows and not required_skips and not rows_no_tests(rows)
            and faults["faults_clean"] and not unreaped_any and not unsuccessful_teardowns
            and leftover_leaked == 0 and not abort_reasons and not interrupted
        )
        receipt = {
            "binary": str(binary),
            "binary_sha256": sha256_file(binary) if binary.is_file() else None,
            "card": args.card,
            "overall_ok": overall_ok,
            "rows": rows,
            "passed": len([r for r in ran_rows if r.get("pass")]),
            "failed": len(failed_rows),
            "skipped": len(required_skips),
            "optional_skipped": len(skipped_rows) - len(required_skips),
            "aborted": bool(abort_reasons),
            "interrupted": interrupted,
            "abort_reasons": list(abort_reasons),
            "unreaped_processes": unreaped_any,
            "unsuccessful_teardowns": len(unsuccessful_teardowns),
            "leftover_processes": leftover_leaked,
            "teardowns": close_records,
            **faults,
        }
        receipt_path = _write_receipts(out_dir, receipt)
        print(f"TOTAL_NEW_GPU_FAULTS={receipt['total_new_gpu_faults']} "
              f"(journal={receipt['journal_fault_lines']}, stderr={receipt['stderr_fault_lines']}, "
              f"stdout={receipt['stdout_fault_lines']})", flush=True)
        print(f"WAVE_P0_CANCEL_PASS={1 if overall_ok else 0} receipt={receipt_path}", flush=True)
    return (0 if receipt["overall_ok"] else 1), receipt


def rows_no_tests(rows: list[dict[str, Any]]) -> bool:
    return not any(r.get("status") in ("PASS", "FAIL") for r in rows)


# --------------------------------------------------------------------------------------------------
# CPU-only fake b70_engine for --self-test
# --------------------------------------------------------------------------------------------------
FAKE_ENGINE_SOURCE = r'''#!/usr/bin/env python3
"""Fake b70_engine --serve for CPU self-tests. Honors cancel=1, KP/F, X, G2, R, S, E, Q, EOF and host cache."""
import os, select, sys, time

argv = sys.argv[1:]
def argval(flag, default):
    if flag in argv:
        i = argv.index(flag)
        if i + 1 < len(argv):
            return argv[i + 1]
    return default

SLOW_CANCEL_MS = float(os.environ.get("FAKE_SLOW_CANCEL_MS", "0") or 0)
NO_RESTORE = os.environ.get("FAKE_NO_RESTORE", "0") == "1"
NO_CANCEL = os.environ.get("FAKE_NO_CANCEL", "0") == "1"
INJECT_FAULT = os.environ.get("FAKE_INJECT_FAULT", "0") == "1"
STDOUT_FAULT_STARTUP = os.environ.get("FAKE_STDOUT_FAULT_STARTUP", "0") == "1"
STDOUT_FAULT_EXIT = os.environ.get("FAKE_STDOUT_FAULT_ON_EXIT", "0") == "1"
NO_PREFILL_CANCEL = os.environ.get("FAKE_NO_PREFILL_CANCEL", "0") == "1"
PREFILL_ZERO_EVAL = os.environ.get("FAKE_PREFILL_ZERO_EVAL", "0") == "1"
LEAK_AFTER_DONE = os.environ.get("FAKE_LEAK_AFTER_DONE", "0") == "1"
CHUNK_MS = float(os.environ.get("FAKE_CHUNK_MS", "6.0"))
STEP_MS = float(os.environ.get("FAKE_STEP_MS", "2.0"))
host_cache_on = os.environ.get("B70_HOST_CACHE", "1") != "0"

if INJECT_FAULT:
    sys.stderr.write("xe 0000:43:00.0: Fault response - fake injected fault for self-test\n")
    sys.stderr.flush()
if STDOUT_FAULT_STARTUP:
    sys.stdout.write("xe 0000:43:00.0: Fault response - fake startup stdout fault\n")
    sys.stdout.flush()

def out(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()

cap_cancel = "0" if NO_CANCEL else "1"
hc_cap = "1" if host_cache_on else "0"
out(f"@@CAP g2=1 sampling=1 host_cache={hc_cap} vision=0 wide_mask=0 slot_chunk=0 wide_cache=0 lookup=0 video=0 json_schema=0 prefix_ckpt=0 cancel={cap_cancel}")
out("@@READY arch=qwen35 ctx=16384 kv=f16 vocab=32768 eos=2 tp=1 slots=1 mtp=0 mtp_adaptive=0 tok=1 spec=none wide_mtp=0 mode=lossless wire=f32")

kv = []
pending = -1
hc_entries = []

def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i

def next_after(tok, pos):
    return 1000 + ((tok * 1315423911 + pos * 2654435761) & 0x7fffffff) % 28000

inbuf = bytearray()

def next_command():
    global inbuf
    while True:
        nl = inbuf.find(b"\n")
        if nl != -1:
            raw = bytes(inbuf[:nl])
            del inbuf[:nl + 1]
            s = raw.decode("utf-8", errors="replace").strip()
            if s:
                return s
            continue
        r, _, _ = select.select([0], [], [], 1.0)
        if not r:
            continue
        data = os.read(0, 65536)
        if not data:
            sys.exit(0)  # clean EOF exit on stdin close
        inbuf.extend(data)

chunk_tokens = int(os.environ.get("B70_PREFILL_CHUNK", "64") or "64")
queue = []

def poll_x(duration_s, allow_cancel=True):
    """Bounded stdin poll for X/non-X commands during a decode sub-step. True iff cancel requested."""
    global inbuf
    end_t = time.monotonic() + max(0.0, duration_s)
    while True:
        left = end_t - time.monotonic()
        if left <= 0:
            return False
        r, _, _ = select.select([0], [], [], min(0.001, left))
        if not r:
            continue
        data = os.read(0, 65536)
        if not data:
            sys.exit(0)
        inbuf.extend(data)
        hit = False
        while b"\n" in inbuf:
            nl = inbuf.find(b"\n")
            sub = bytes(inbuf[:nl]).decode("utf-8", errors="replace").strip()
            del inbuf[:nl + 1]
            if sub == "X":
                if allow_cancel:
                    hit = True
            elif sub:
                queue.append(sub)
        if hit:
            return True

while True:
    if queue:
        line = queue.pop(0)
    else:
        line = next_command()
    fields = line.split()
    cmd = fields[0]
    if cmd == "Q":
        if STDOUT_FAULT_EXIT:
            sys.stdout.write("xe 0000:43:00.0: Fault response - fake exit stdout fault\n")
            sys.stdout.flush()
        out("@@BYE")
        sys.exit(0)
    elif cmd == "R":
        kv = []
        pending = -1
        out("@@OK")
    elif cmd in ("S", "J"):
        out("@@OK")
    elif cmd == "PC":
        verb = fields[1] if len(fields) > 1 else "save"
        sid = fields[2] if len(fields) > 2 else "x"
        out(f"@@PCOK {verb} {sid} positions=1 bytes=8 evicted=0 ms=0.1")
    elif cmd in ("E", "E0"):
        raw = bytes.fromhex(fields[1]) if len(fields) > 1 else b""
        ids = [100 + ((b * 73 + i * 7) % 20000) for i, b in enumerate(raw)]
        out("@@IDS" + (" " + " ".join(map(str, ids)) if ids else ""))
    elif cmd in ("F", "KP"):
        # Production b70_engine.cpp:707-715 semantics: NO arbitrary LCP rewind.
        ids = [int(x) for x in fields[1:]]
        cap = max(0, len(ids) - 1)
        rest = 0
        restore_ms = 0.0
        reused = False
        exact_reuse = False
        if cmd == "KP" and kv and not NO_RESTORE:
            l = lcp(kv, ids)
            whole = len(kv) > 0 and l == len(kv)
            if whole and l == len(ids) and pending >= 0:
                # Exact match reuses live KV ONLY when a greedy pending prediction exists.
                rest = l
                reused = True
                exact_reuse = True
            elif whole and l < len(ids):
                # Strict extension append reuses live KV without reset.
                rest = l
                reused = True
        if not reused:
            # Everything else resets live KV first (then optional host-cache restore, as in eng.prefill).
            kv = []
            pending = -1
            if host_cache_on and not NO_RESTORE:
                hc_rest = 0
                for entry in hc_entries:
                    if len(entry) <= cap and ids[:len(entry)] == entry:
                        if len(entry) > hc_rest:
                            hc_rest = len(entry)
                if hc_rest > 0:
                    rest = hc_rest
                    restore_ms = 0.5
        target = 0 if exact_reuse else (len(ids) - rest)
        done = 0
        cancelled = False
        t0 = time.monotonic()
        kv_base = list(ids[:rest])
        kv = kv_base[:]
        while not exact_reuse and done < target:
            step = min(chunk_tokens, target - done)
            chunk_s = CHUNK_MS / 1000.0
            c_start = time.monotonic()
            chunk_committed = 0
            while True:
                now = time.monotonic()
                frac = 1.0 if chunk_s <= 0 else min(1.0, max(0.0, (now - c_start) / chunk_s))
                committed = int(step * frac)
                if committed > chunk_committed:
                    chunk_committed = committed
                    kv = kv_base + ids[rest:rest + done + chunk_committed]
                if frac >= 1.0:
                    break
                if poll_x(min(0.0005, max(0.0, c_start + chunk_s - now)), allow_cancel=not NO_PREFILL_CANCEL):
                    cancelled = True
                    break
            if cancelled:
                done += chunk_committed
                kv = kv_base + ids[rest:rest + done]
                break
            done += step
            kv = kv_base + ids[rest:rest + done]
        if SLOW_CANCEL_MS > 0 and cancelled:
            time.sleep(SLOW_CANCEL_MS / 1000.0)
        if cancelled:
            pending = -1
            ms = (time.monotonic() - t0) * 1000.0
            if PREFILL_ZERO_EVAL:
                out(f"@@FED {len(ids)} -1 0.00 restored=0 eval=0 restore_ms=0.00 cancelled=1")
            else:
                out(f"@@FED {len(ids)} -1 {ms:.2f} restored={rest} eval={done} restore_ms=0.00 cancelled=1")
            continue
        if not exact_reuse:
            kv = list(ids)
            pending = next_after(ids[-1] if ids else 1, len(ids) - 1)
            if host_cache_on and ids:
                hc_entries.append(list(ids))
                if len(hc_entries) > 64:
                    del hc_entries[:-64]
        ms = (time.monotonic() - t0) * 1000.0
        eval_report = 0 if exact_reuse else target
        out(f"@@FED {len(ids)} {pending} {ms:.2f} restored={rest} eval={eval_report} restore_ms={restore_ms:.2f}")
    elif cmd in ("G", "G2"):
        maxg = int(fields[1])
        if pending < 0:
            # Never invent a token when prefill produced no pending prediction (or a prior G2 consumed it).
            out("@@ERR needs_reset")
            continue
        cur = pending
        pending = -1
        gen = 0
        cancelled = False
        ended_eos = False
        t0 = time.monotonic()
        while gen < maxg:
            if cur == 2 or cur == 999:
                out(f"@@EOS {cur}")
                ended_eos = True
                break
            out(f"@@TOK {cur}")
            gen += 1
            # X before feeding cur leaves gen-1 generated tokens fed into live KV.
            if poll_x(STEP_MS / 2000.0):
                cancelled = True
                break
            if gen >= maxg:
                # Normal completion commits len-1 generated rows (b70_engine.cpp:1064-1118): the last
                # emitted token is only committed if a subsequent decode step feeds it.
                break
            kv.append(cur)
            nxt = next_after(cur, gen)
            if poll_x(STEP_MS / 2000.0):
                cancelled = True
                break
            cur = nxt
        if SLOW_CANCEL_MS > 0 and cancelled:
            time.sleep(SLOW_CANCEL_MS / 1000.0)
        ms = (time.monotonic() - t0) * 1000.0
        pending = -1
        if cancelled:
            out(f"@@DONE {gen} {ms:.2f} reason=cancelled")
            if LEAK_AFTER_DONE:
                out("@@TOK 4242")
        else:
            out(f"@@DONE {gen} {ms:.2f}")
            if host_cache_on:
                hc_entries.append(list(kv))
                if len(hc_entries) > 64:
                    del hc_entries[:-64]
    elif cmd == "X":
        pass  # idle X is a no-op
    else:
        out("@@ERR unknown_cmd")
'''


# --------------------------------------------------------------------------------------------------
# --self-test (strictly CPU-only: never touches GPU, journalctl, or model files)
# --------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY,
                    help=f"b70_engine binary (default: {DEFAULT_BINARY})")
    ap.add_argument("--installed-binary", type=Path, nargs="?", const=DEFAULT_INSTALLED_BINARY, default=None,
                    help="Use installed b70_engine (optional path; default /home/steve/.local/bin/b70_engine)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help=f"Output directory for logs and receipt (default: {DEFAULT_OUT_DIR})")
    ap.add_argument("--card", type=int, default=0, help="Card index to qualify (default: 0)")
    ap.add_argument("--ctx", type=int, default=16384, help="Context size (default: 16384)")
    ap.add_argument("--kv", default="f16", help="KV cache precision (default: f16, full 16-bit)")
    ap.add_argument("--temp", type=float, default=0.7,
                    help="Non-greedy temperature flag (kept for CLI compatibility; gates use greedy parity)")
    ap.add_argument("--models", nargs="*", default=None, help="Subset of model keys/paths to run")
    ap.add_argument("--gen-tokens", type=int, default=2048, help="G2 max tokens for cancel test (default: 2048)")
    ap.add_argument("--g2-cancels", type=int, default=5, help="Number of G2 cancels (default: 5)")
    ap.add_argument("--prefill-tokens", type=int, default=4096, help="Chunked prefill length (default: 4096)")
    ap.add_argument("--prefill-cancel-delay-ms", type=float, default=30.0,
                    help="Delay before cancelling chunked prefill (default: 30 ms)")
    ap.add_argument("--soak-cycles", type=int, default=20, help="Soak cycles (default: 20)")
    ap.add_argument("--ref-tokens", type=int, default=32, help="Reference parity token count (default: 32)")
    ap.add_argument("--self-test", action="store_true", help="CPU-only self-test; no GPU, journalctl, or weights")
    return ap


def self_test() -> int:
    checks = 0
    failures = 0

    def ck(cond: bool, label: str) -> None:
        nonlocal checks, failures
        checks += 1
        if not cond:
            failures += 1
            print(f"SELF-TEST FAIL: {label}", flush=True)

    # 1. CLI surface
    ns = build_parser().parse_args([])
    ck(ns.card == 0 and ns.temp == 0.7 and ns.gen_tokens == 2048 and ns.prefill_tokens == 4096, "CLI defaults")
    ck(ns.g2_cancels == 5 and ns.soak_cycles == 20 and ns.kv == "f16", "default budgets & f16 KV")
    ck(ns.installed_binary is None and ns.self_test is False, "default binary flags")
    ns2 = build_parser().parse_args(["--installed-binary"])
    ck(ns2.installed_binary == DEFAULT_INSTALLED_BINARY, "--installed-binary bare flag")
    ns3 = build_parser().parse_args(["--installed-binary", "/tmp/custom_bin", "--binary", "/tmp/other", "--temp", "0.7"])
    ck(ns3.installed_binary == Path("/tmp/custom_bin") and ns3.binary == Path("/tmp/other"), "--installed-binary path")

    # 2. Pure math / fault helpers
    ck(nearest_rank_p95([1, 2, 3, 4, 100]) == 100, "nearest-rank p95 of 5 is max")
    ck(nearest_rank_p95([5, 1, 3]) == 5, "nearest-rank p95 unsorted")
    ck(math.isnan(nearest_rank_p95([])), "empty p95 is nan")
    merged = merge_fault_counts_by_line(["f1", "f1"], ["f1", "f2"], ["f1", "f2", "f2"])
    ck(merged == {"f1": 2, "f2": 2}, f"max-per-line merge counts max: {merged}")
    echoed_once = merge_fault_counts_by_line(["same fault"], ["same fault"], ["same fault"])
    ck(sum(echoed_once.values()) == 1, "single fault echoed 3 ways counts once")
    tot, clean = combine_fault_total(journal_lines=["x"], stderr_lines=["x"], stdout_lines=[])
    ck(tot == 1 and not clean, "same fault in journal+stderr counts once")
    tot_fail, clean_fail = combine_fault_total(journal_lines=None, stderr_lines=[])
    ck(tot_fail == -1 and not clean_fail, "journal read failure fails closed")
    tot0, clean0 = combine_fault_total(journal_lines=[], stderr_lines=[], stdout_lines=[])
    ck(tot0 == 0 and clean0, "zero faults clean")

    fed = parse_fed("@@FED 4096 123 45.6 restored=3800 eval=296 restore_ms=0.00")
    ck(fed["ok"] and fed["restored"] == 3800 and fed["evaluated"] == 296 and fed["restore_ms"] == 0.0, "parse_fed fields")
    fc = parse_fed("@@FED 100 -1 5.0 restored=10 eval=40 cancelled=1")
    ck(fc["cancelled"] == "1" and fc["eval"] == 40 and fc["restore_ms"] is None, "parse_fed cancelled missing restore_ms")
    ck(sha_ids([1, 2, 3]) == sha_ids([1, 2, 3]) and sha_ids([1, 2, 3]) != sha_ids([3, 2, 1]), "sha_ids")

    # 2b. _make_ids empty/small pool guards (no infinite loop).
    tm = time.monotonic()
    raised_empty_pool = False
    try:
        _make_ids([], 8)
    except ValueError:
        raised_empty_pool = True
    ck(raised_empty_pool and time.monotonic() - tm < 0.2, "_make_ids raises ValueError immediately on empty pool")
    small_ids = _make_ids([11, 22, 33], 17, offset=999)
    ck(len(small_ids) == 17 and all(x in (11, 22, 33) for x in small_ids), "_make_ids wraps safely on tiny pool")

    # 2c. P1-7 strict prefill-cancel verdict: rejects eval=0, fed_n!=len, duplicate/stray prefill and G/G2 wires.
    v_ids = list(range(1000, 1100))
    v_kp = "KP " + " ".join(str(t) for t in v_ids)
    v_ok_fed = parse_fed(f"@@FED {len(v_ids)} -1 2.0 restored=0 eval=64 restore_ms=0.00 cancelled=1")
    v_good = _prefill_cancel_verdict(v_ok_fed, prompt=v_ids, mode="KP", lat_ms=3.0, wire_texts=[v_kp, "X"])
    ck(v_good["ok"] is True, "P1-7 valid cancelled chunk with n==len and eval>0 passes verdict")
    v_zero_eval = _prefill_cancel_verdict(
        parse_fed(f"@@FED {len(v_ids)} -1 0.00 restored=0 eval=0 restore_ms=0.00 cancelled=1"),
        prompt=v_ids, mode="KP", lat_ms=2.0, wire_texts=[v_kp, "X"])
    ck(not v_zero_eval["ok"] and v_zero_eval["eval_ok"] is False and v_zero_eval["cancelled_reply"] is True,
       "P1-7 rejects eval=0 queued zero-work cancel even with cancelled=1")
    v_n1 = _prefill_cancel_verdict(
        parse_fed("@@FED 1 -1 0.00 restored=0 eval=0 restore_ms=0.00 cancelled=1"),
        prompt=v_ids, mode="KP", lat_ms=2.0, wire_texts=[v_kp, "X"])
    v_n99 = _prefill_cancel_verdict(
        parse_fed(f"@@FED {len(v_ids) - 1} -1 2.0 restored=0 eval=50 restore_ms=0.00 cancelled=1"),
        prompt=v_ids, mode="KP", lat_ms=2.0, wire_texts=[v_kp, "X"])
    ck(not v_n1["ok"] and v_n1["fed_n_ok"] is False and not v_n99["ok"] and v_n99["fed_n_ok"] is False,
       "P1-7 rejects fed_n != len(prompt) including @@FED 1 ... eval=0")
    v_dup = _prefill_cancel_verdict(v_ok_fed, prompt=v_ids, mode="KP", lat_ms=2.0,
                                   wire_texts=[v_kp, v_kp, "X"])
    v_g2 = _prefill_cancel_verdict(v_ok_fed, prompt=v_ids, mode="KP", lat_ms=2.0,
                                  wire_texts=[v_kp, "G2 8", "X"])
    v_r = _prefill_cancel_verdict(v_ok_fed, prompt=v_ids, mode="KP", lat_ms=2.0,
                                 wire_texts=["R", v_kp, "X"])
    ck(not v_dup["ok"] and v_dup["wire_mode_ok"] is False, "P1-7 forbids duplicate same-mode prefill commands")
    ck(not v_g2["ok"] and not v_r["ok"], "P1-7 validates exact wire sequence without discarding G2/R blindly")
    v_nocancel = _prefill_cancel_verdict(
        parse_fed(f"@@FED {len(v_ids)} 123 2.0 restored=0 eval=100 restore_ms=0.00"),
        prompt=v_ids, mode="KP", lat_ms=2.0, wire_texts=[v_kp, "X"])
    ck(not v_nocancel["ok"] and v_nocancel["cancelled_ok"] is False, "P1-7 still requires cancelled=1")
    v_wire_cases = {
        "missing X": [v_kp],
        "duplicate X": [v_kp, "X", "X"],
        "X bogus": [v_kp, "X bogus"],
        "X embedded newline G2": [v_kp, "X\nG2 3"],
        "prefill embedded newline": [v_kp + "\nG2 3", "X"],
        "X before prefill": ["X", v_kp],
    }
    v_wire_results = [
        _prefill_cancel_verdict(v_ok_fed, prompt=v_ids, mode="KP", lat_ms=2.0, wire_texts=w)
        for w in v_wire_cases.values()
    ]
    ck(all(not r["ok"] and r["wire_mode_ok"] is False for r in v_wire_results),
       f"Astra P1-6/P1-7 rejects missing/dup X, X bogus, embedded newline wires: {list(v_wire_cases)}")
    v_eval_gt_n = _prefill_cancel_verdict(
        parse_fed(f"@@FED {len(v_ids)} -1 2.0 restored=0 eval={len(v_ids) + 1} restore_ms=0.00 cancelled=1"),
        prompt=v_ids, mode="KP", lat_ms=2.0, wire_texts=[v_kp, "X"])
    ck(not v_eval_gt_n["ok"] and v_eval_gt_n["eval_ok"] is False,
       "Astra P1-6 rejects eval > n (eval=101 on 100-token prompt)")

    ck(_line_has_cancel_marker("@@DONE 5 1.0 reason=cancelled")
       and _line_has_cancel_marker(b"@@FED 10 -1 1.0 restored=0 eval=5 cancelled=1")
       and not _line_has_cancel_marker("@@DONE 5 1.0 reason=cancelled_extra")
       and not _line_has_cancel_marker("@@FED 10 -1 1.0 cancelled=10")
       and not _line_has_cancel_marker("xreason=cancelled"),
       "Astra P2-5 cancel marker uses exact whitespace-delimited token matching")

    # 2d. P1-8 pure abort reasons for journal/stdout/stderr faults and unreaped processes.
    clean_tally = {"faults_clean": True, "total_new_gpu_faults": 0, "journal_ok": True,
                   "stdout_fault_lines": 0, "stderr_fault_lines": 0}
    dirty_tally = {**clean_tally, "faults_clean": False, "total_new_gpu_faults": 1, "journal_fault_lines": 1}
    ck(_evaluate_abort_reasons(tally=clean_tally, has_unreaped=False) == [], "P1-8 clean tally + reaped keeps running")
    ck(bool(_evaluate_abort_reasons(tally=dirty_tally, has_unreaped=False)), "P1-8 fault tally triggers abort reason")
    ck(bool(_evaluate_abort_reasons(tally=clean_tally, has_unreaped=True)), "P1-8 unreaped triggers abort reason")

    # 2e. BaseException (KeyboardInterrupt / SystemExit) never swallowed by _worker_prefill_generate.
    class _BaseExcWorker:
        def __init__(self, exc: BaseException):
            self.exc = exc
        def _readline_bytes(self):
            return b""
        def _read_lines_batch(self):
            return []
        def _write_all_guarded(self, data: bytes):
            return None
        def _write_cancel_bytes_locked(self, data: bytes, timeout: float = 1.0):
            return True
        def generate_with_reason(self, *a: Any, **k: Any):
            raise self.exc

    kb_reraised = False
    try:
        _worker_prefill_generate(_BaseExcWorker(KeyboardInterrupt()), [1, 2], 4)  # type: ignore[arg-type]
    except KeyboardInterrupt:
        kb_reraised = True
    se_reraised = False
    try:
        _worker_prefill_generate(_BaseExcWorker(SystemExit(7)), [1, 2], 4)  # type: ignore[arg-type]
    except SystemExit as exc:
        se_reraised = exc.code == 7
    ck(kb_reraised and se_reraised, "_worker_prefill_generate re-raises KeyboardInterrupt and SystemExit")

    # 3. Bounded reap: SIGKILL works and unconfirmed process is retained in _ACTIVE_PROCS.
    stubborn = subprocess.Popen(
        [sys.executable, "-B", "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.monotonic()
    rc, unreaped = reap_bounded(stubborn, grace_s=0.3, term_s=0.5, kill_wait_s=2.0)
    sg_term_s, sg_kill_s = _reap_signal_flags(stubborn)
    ck(not unreaped and stubborn.poll() is not None and time.monotonic() - t0 < 4.0,
       "bounded SIGKILL reap of SIGTERM-ignoring child")
    ck(stubborn not in _ACTIVE_PROCS, "confirmed reaped process removed from _ACTIVE_PROCS")
    ck(sg_term_s and sg_kill_s, "reap_bounded tracks sigterm_sent and sigkill_sent on SIGKILL escalation")

    # 3b. Child killed by SIGTERM is NEVER marked clean=True, forced=False.
    term_child = subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(60)"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    rc_t, unr_t = reap_bounded(term_child, grace_s=0.2, term_s=2.0, kill_wait_s=1.0)
    st_t, sk_t = _reap_signal_flags(term_child)
    forced_t = bool(st_t or sk_t)
    clean_t = (not unr_t and rc_t == 0 and not forced_t)
    ck(rc_t == -signal.SIGTERM and st_t and not sk_t and forced_t and not clean_t,
       "SIGTERM-killed child has sigterm_sent=True and clean=False, forced=True")

    class _FakeStream:
        def __init__(self):
            self.closed = False
        def close(self):
            self.closed = True

    class _NeverExits:
        def __init__(self):
            self.stdin = None
            self.stdout = _FakeStream()
            self.stderr = _FakeStream()
        def poll(self):
            return None
        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired("never-exits", timeout or 0)
        def terminate(self):
            pass
        def kill(self):
            pass

    never = _NeverExits()
    with _ACTIVE_LOCK:
        _ACTIVE_PROCS.add(never)  # type: ignore[arg-type]
    try:
        _, unr = reap_bounded(never, grace_s=0.01, term_s=0.01, kill_wait_s=0.01)  # type: ignore[arg-type]
        ck(unr and never in _ACTIVE_PROCS and not never.stdout.closed,
           "unconfirmed process retained in _ACTIVE_PROCS with stdout open")
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE_PROCS.discard(never)  # type: ignore[arg-type]

    # 3c. Unreaped WorkerBackendClient.close() leaves proc.stdout and _pipe_readers open and fails clean.
    with tempfile.TemporaryDirectory(prefix="wave_p0_unreap_") as udir:
        never_u = _NeverExits()
        readers_box = type("_Readers", (), {"closed": False, "close": lambda self: setattr(self, "closed", True)})()
        wstub = type("_WStub", (), {})()
        wstub.proc = never_u
        wstub.broken = True
        wstub._stdin_closed = False
        wstub._pipe_writer = None
        wstub._pipe_readers = readers_box
        wstub._get_tx_lock = lambda: contextlib.nullcontext()
        wu = WorkerBackendClient.__new__(WorkerBackendClient)
        wu.worker = wstub
        wu.closed = False
        wu.close_result = None
        wu.tag = "selftest-unreap"
        wu.stdout_lines = []
        wu.stdout_faults_path = Path(udir) / "wu.stdout_faults.log"
        wu.stderr_fh = (Path(udir) / "wu.stderr.log").open("w", encoding="utf-8")
        wu._drain_worker_stdout_eof = lambda timeout_s: None  # type: ignore[method-assign]
        mod_self = sys.modules[__name__]
        with patch.object(mod_self, "reap_bounded", return_value=(None, True)):
            wu_res = wu.close()
        ck(wu_res["unreaped"] and not wu_res["clean"] and not never_u.stdout.closed and not readers_box.closed,
           "unreaped close keeps proc.stdout/_pipe_readers open and reports clean=False")

    # 3d. WorkerBackendClient _StartupCancelled: PID registered at spawn, reaped, and re-raised as Exception.
    with tempfile.TemporaryDirectory(prefix="wave_p0_sc_") as sdir:
        spawned_holder: list[subprocess.Popen] = []

        class _CancelEngineWorker:
            def __init__(self, *a: Any, **k: Any):
                p = subprocess.Popen([sys.executable, "-B", "-c", "import sys; sys.stdin.read()"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                spawned_holder.append(p)
                raise server._StartupCancelled()

        sc_as_exception = False
        sc_type = ""
        with patch.object(sys.modules[__name__], "_ObservedEngineWorker", _CancelEngineWorker):
            try:
                WorkerBackendClient(Path(sys.executable), Path("unused.gguf"), out_dir=Path(sdir), tag="sc")
            except Exception as exc:
                sc_as_exception = True
                sc_type = type(exc).__name__
            except BaseException as exc:
                sc_type = f"base:{type(exc).__name__}"
        sc_child_gone = bool(spawned_holder and spawned_holder[0].poll() is not None
                             and spawned_holder[0] not in _ACTIVE_PROCS)
        ck(sc_as_exception and sc_type == "WorkerStartupCancelledError" and sc_child_gone,
           f"_StartupCancelled wrapped as Exception and spawned child reaped (got {sc_type})")

    # Bounded raw stdin write on a full pipe.
    pr, pw = os.pipe()
    try:
        os.set_blocking(pw, False)
        try:
            while True:
                os.write(pw, b"q" * 65536)
        except BlockingIOError:
            pass
        raw_min = RawServeClient.__new__(RawServeClient)

        class _StdinWrap:
            closed = False
            def fileno(self):
                return pw
        raw_min.proc = type("_P", (), {"stdin": _StdinWrap()})()
        raw_min.tag = "selftest-full-pipe"
        raw_min.sent_lines = []
        tw0 = time.monotonic()
        try:
            raw_min.send("X\n", timeout_s=0.06)
            timed_out = False
        except TimeoutError:
            timed_out = True
        ck(timed_out and time.monotonic() - tw0 < 0.4, "raw send times out bounded on full pipe")
    finally:
        os.close(pr)
        os.close(pw)

    # 3e. Astra P2-4: raw extra_client_tokens recorded into failure row BEFORE raising.
    class _RawExtraStub:
        supports_cancel = True
        stdout_lines: list[str] = []
        def prefill(self, ids: Any, mode: str = "KP") -> dict[str, Any]:
            return {"ok": True}
        def generate(self, n: int, cancel_after_tokens: int | None = None) -> dict[str, Any]:
            return {"x_sent": True, "reason": "length", "cancel_ms": 1.5,
                    "extra_client_tokens": 4, "unsolicited_after_done": True}

    extra_fail_row = section_g2_cancel(_RawExtraStub(), [1, 2, 3], backend="raw", model_name="rawextra",
                                      gen_tokens=16, n_cancels=2)
    ck(not extra_fail_row["pass"] and extra_fail_row.get("extra_client_tokens") == 4
       and extra_fail_row.get("details") == [{"cancel_ms": 1.5, "extra_client_tokens": 4}],
       f"Astra P2-4 failure row retains raw extra_client_tokens=4 before raise: {extra_fail_row}")

    # 3f. Astra P2-5: t_set initialized on early cancel without cancel.set(); soak requires token_callbacks > 0.
    class _EarlyCancelClient:
        supports_cancel = True
        def __init__(self):
            self.stdout_lines: list[str] = []
            self.worker = self
        def reset(self) -> None:
            pass
        def generate_with_reason(self, *a: Any, **kw: Any) -> Any:
            self.stdout_lines.append("@@DONE 0 1.00 reason=cancelled")
            raise concurrent.futures.CancelledError()

    early_row = section_g2_cancel(_EarlyCancelClient(), [1, 2, 3], backend="worker", model_name="early",
                                  gen_tokens=8, n_cancels=1)
    ck(early_row.get("p95_ms") == 1e9 and "error" not in early_row and not early_row["pass"],
       f"Astra P2-5 early cancel without t_set never raises KeyError: {early_row}")

    class _ZeroCbWorker:
        def __init__(self, owner: Any, is_ref: bool):
            self.owner = owner
            self.is_ref = is_ref
            self.broken = False
        def reset(self) -> None:
            pass
        def generate_with_reason(self, ids: Any, n: int, s: Any, cb: Any, **kw: Any) -> tuple[int, str]:
            if self.is_ref or n != 64:
                for _ in range(6):
                    cb(7)
                return (6, "length")
            # Cancel path with ZERO token callbacks, exact cancel marker still appended.
            self.owner.stdout_lines.append("@@DONE 0 1.00 reason=cancelled")
            raise concurrent.futures.CancelledError()

    class _ZeroCbClient:
        supports_cancel = True
        def __init__(self, tag: str, is_ref: bool = False):
            self.tag = tag
            self.is_ref = is_ref
            self.stdout_lines: list[str] = []
            self.worker = _ZeroCbWorker(self, is_ref)
        def close(self, **kw: Any) -> dict[str, Any]:
            return {"clean": True, "unreaped": False, "rc": 0}
        def close_eof(self, **kw: Any) -> dict[str, Any]:
            return {"clean": True, "unreaped": False, "rc": 0, "eof_timed_out": False}

    zero_cb_ref = _ZeroCbClient("zero_ref", is_ref=True)
    soak_zero_row = section_soak(lambda env, tag: _ZeroCbClient(tag, is_ref=False), [1, 2, 3],
                                 backend="worker", model_name="zero_cb", cycles=20, ref_client=zero_cb_ref)
    ck(not soak_zero_row["pass"] and soak_zero_row["desync"] == 20
       and "token_callbacks=0" in (soak_zero_row["errors"][0] if soak_zero_row["errors"] else ""),
       f"Astra P2-5 soak rejects cancel cycles with token_callbacks=0: {soak_zero_row['errors'][:1]}")

    # 3g. Carbon P2-B: worker F cancel timer starts AFTER worker._write_all inside _worker_pipe_spy.
    class _FTimerWorker:
        def __init__(self):
            self.lock = threading.RLock()
            self._tx_lock = threading.RLock()
            self.broken = False
            self._drain_deadline = None
            self._pipe_writer = None
            self._pipe_readers = None
            self._f_n = 0
            self._fed_line: bytes | None = None
            self.events: list[str] = []
        def _get_tx_lock(self):
            return self._tx_lock
        def reset(self) -> None:
            self._fed_line = None
        def _write_all_guarded(self, data: bytes) -> None:
            return None
        def _write_cancel_bytes_locked(self, data: bytes, timeout: float = 1.0) -> bool:
            return True
        def _write_all(self, data: bytes) -> None:
            self._f_n = len(data.decode("ascii").split()) - 1
            self.events.append("write_F")
            self._write_all_guarded(data)
        def send_cancel(self, timeout: float = 1.0) -> bool:
            ev = min(16, max(1, self._f_n))
            self._fed_line = f"@@FED {self._f_n} -1 1.00 restored=0 eval={ev} cancelled=1\n".encode("ascii")
            self._write_cancel_bytes_locked(b"X\n", timeout)
            return True
        def _readline_bytes(self) -> bytes:
            if self._fed_line is not None:
                ln = self._fed_line
                self._fed_line = None
                return ln
            raise TimeoutError("no FED yet")
        def _read_lines_batch(self) -> list[bytes]:
            return []
        def generate_with_reason(self, prompt: Any, n: int, *a: Any, **kw: Any) -> tuple[int, str]:
            cb = next((x for x in a if callable(x)), None)
            if cb is not None and n == 2:
                cb(123)
                return (1, "length")
            return (0, "length")

    class _SyncTimer:
        events_ref: list[str] = []
        def __init__(self, interval: float, fn: Callable[[], Any]):
            self.fn = fn
        def start(self) -> None:
            self.events_ref.append(f"timer:{self.fn.__name__}")
            self.fn()
        def cancel(self) -> None:
            pass
        def join(self, timeout: float | None = None) -> None:
            pass

    fw = _FTimerWorker()
    _SyncTimer.events_ref = fw.events
    f_client_stub = type("_FC", (), {
        "worker": fw, "supports_cancel": True, "tag": "ft",
        "close": lambda self, **kw: {"clean": True, "unreaped": False, "rc": 0},
    })()
    with patch.object(threading, "Timer", _SyncTimer):
        ft_rows = run_prefill_chunk_cells(lambda env, tag: f_client_stub, list(range(500, 564)),
                                          backend="worker", model_name="ft", prefill_tokens=64,
                                          cancel_delay_s=0.001)
    f_only_rows = [r for r in ft_rows if r.get("mode") == "F"]
    f_ev = [e for e in fw.events if e in ("write_F", "timer:timed_sc")]
    ck(len(f_only_rows) == 2 and all(r["pass"] for r in f_only_rows)
       and f_ev == ["write_F", "timer:timed_sc", "write_F", "timer:timed_sc"],
       f"Carbon P2-B F cancel timer starts strictly after F wire write: events={f_ev}")

    # 3h. Astra P2-3: inner retirement proc.terminate() propagates sigterm/forced; unreaped keeps stdout open.
    p_pre = subprocess.Popen([sys.executable, "-B", "-c", "pass"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p_pre._wave_sigterm_sent = True  # type: ignore[attr-defined]
    p_pre.wait(timeout=5.0)
    r_pre, u_pre = reap_bounded(p_pre, grace_s=0.2)
    ck(r_pre == 0 and not u_pre and _reap_signal_flags(p_pre)[0] is True,
       "reap_bounded never clobbers an already-recorded sigterm_sent flag to False")

    with tempfile.TemporaryDirectory(prefix="wave_p0_retire_") as rdir:
        class _RetireWorkerStub:
            def __init__(self, *a: Any, **kw: Any):
                self.proc = subprocess.Popen(
                    [sys.executable, "-B", "-c", "import time; time.sleep(30)"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                self.capabilities: dict[str, str] = {}
                self.supports_cancel = True
                self.broken = False
                self._stdin_closed = False
                self._pipe_writer = None
                self._pipe_readers = None
                self._rx_buf = bytearray()
                self._pipe_tail = b""
                self._tx_lock = threading.RLock()
            def _get_tx_lock(self):
                return self._tx_lock

        with patch.object(sys.modules[__name__], "_ObservedEngineWorker", _RetireWorkerStub):
            wrc = WorkerBackendClient(Path(sys.executable), Path("unused.gguf"), out_dir=Path(rdir), tag="retire")
        wrc.worker.proc.terminate()
        wrc.worker.proc.wait(timeout=3.0)
        rres = wrc.close(force=False)
        ck(rres["sigterm_sent"] is True and rres["forced"] is True and rres["clean"] is False and not rres["unreaped"],
           f"Astra P2-3 inner worker proc.terminate() propagates sigterm_sent/forced/clean=False: {rres}")

        never2 = _NeverExits()
        readers2 = type("_R2", (), {"closed": False, "close": lambda self: setattr(self, "closed", True)})()
        wstub2 = type("_WStub2", (), {})()
        wstub2.proc = never2
        wstub2.broken = True
        wstub2._stdin_closed = False
        wstub2._pipe_writer = None
        wstub2._pipe_readers = readers2
        wstub2._get_tx_lock = lambda: contextlib.nullcontext()
        wu2 = WorkerBackendClient.__new__(WorkerBackendClient)
        wu2.worker = wstub2
        wu2.closed = False
        wu2.close_result = None
        wu2.tag = "selftest-reap-raise"
        wu2.stdout_lines = []
        wu2.stdout_faults_path = Path(rdir) / "wu2.stdout_faults.log"
        wu2.stderr_fh = (Path(rdir) / "wu2.stderr.log").open("w", encoding="utf-8")
        wu2._drain_worker_stdout_eof = lambda timeout_s: None  # type: ignore[method-assign]
        with patch.object(sys.modules[__name__], "reap_bounded", side_effect=RuntimeError("reap boom")):
            wu2_res = wu2.close()
        ck(wu2_res["unreaped"] and not wu2_res["clean"] and not never2.stdout.closed and not readers2.closed,
           "Astra P2-3 close with failing reap_bounded keeps unreaped proc.stdout/readers open")

    # 4. End-to-end fake b70_engine live qualification runs (CPU subprocess only, fake journal).
    with tempfile.TemporaryDirectory(prefix="wave_p0_selftest_") as tmp:
        tmp_path = Path(tmp)
        fake_bin = tmp_path / "fake_b70_engine"
        fake_bin.write_text(FAKE_ENGINE_SOURCE, encoding="utf-8")
        fake_bin.chmod(0o755)
        fake_model = tmp_path / "dummy.gguf"
        fake_model.write_bytes(b"GGUF-fake-selftest")

        def run_case(extra_env: dict[str, str], tag: str, journal_obj: Any = None):
            args = build_parser().parse_args([
                "--binary", str(fake_bin), "--out-dir", str(tmp_path / tag),
                "--models", str(fake_model), "--gen-tokens", "64", "--g2-cancels", "5",
                "--prefill-tokens", "768", "--prefill-cancel-delay-ms", "6",
                "--soak-cycles", "20", "--ref-tokens", "12", "--temp", "0.7",
            ])
            args._fake_journal = True
            args._fake_models = True
            if journal_obj is not None:
                args._journal_override = journal_obj
            env_with_fast = {"FAKE_STEP_MS": "0.5", **extra_env}
            old_env: dict[str, str | None] = {}
            for k, v in env_with_fast.items():
                old_env[k] = os.environ.get(k)
                os.environ[k] = v
            orig_arch = server.gguf_architecture
            server.gguf_architecture = lambda p: "qwen35"
            try:
                return run_all(args)
            finally:
                server.gguf_architecture = orig_arch
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

        # 4a. Positive run: both backends, all 4 sections PASS, strict cells, 0 faults, clean teardowns.
        rc_pos, rec_pos = run_case({}, "positive")
        statuses = {r["name"]: r["status"] for r in rec_pos["rows"]}
        bad_rows = {r["name"]: (r.get("status"), r.get("error"), r.get("cases")) for r in rec_pos["rows"] if not r.get("pass")}
        ck(rc_pos == 0 and rec_pos["overall_ok"], f"positive fake live run overall_ok rc={rc_pos} bad={bad_rows}")
        ck(rec_pos["total_new_gpu_faults"] == 0 and rec_pos["faults_clean"], "positive run TOTAL_NEW_GPU_FAULTS=0")
        ck(rec_pos["unreaped_processes"] is False and rec_pos["unsuccessful_teardowns"] == 0,
           "positive run zero unreaped and zero unsuccessful/forced teardowns")
        g2_rows = [r for r in rec_pos["rows"] if r["name"].startswith("g2_cancel::")]
        ck(len(g2_rows) == 2 and all(r["pass"] and r.get("p95_ms", 999) <= 60.0 for r in g2_rows), "G2 p95 <= 60 ms both backends")
        ck(all(r.get("extra_client_tokens") == 0 for r in g2_rows), "G2 zero extra client tokens")
        chunk_rows = [r for r in rec_pos["rows"] if r["name"].startswith("prefill_chunk_cancel::")]
        ck(len(chunk_rows) == 8 and all(r["pass"] for r in chunk_rows),
           f"8 strict prefill chunk cells pass: {[(r['name'], r.get('status'), r.get('wire_cmds'), r.get('error')) for r in chunk_rows if not r['pass']]}")
        ck(all(r.get("wire_mode_ok") and r.get("cancelled_reply") for r in chunk_rows),
           "prefill cells verified actual KP/F wire command and cancelled=1")
        t3_rows = [r for r in rec_pos["rows"] if r["name"].startswith("prefix_retention::")]
        ck(len(t3_rows) == 2 and all(r["pass"] for r in t3_rows), f"2 prefix rows (raw+worker) pass: {bad_rows}")
        live_cases = [c for r in t3_rows for c in r.get("cases", []) if c["case"] == "live_vram_kp"]
        ck(len(live_cases) == 2 and all(
            c["sha_exact"] is True and c["restore_ms"] == 0.0 and c["cancelled"] == "0" and c["cancelled_ok"] is True
            and c["min_restored"] <= c["restored"] <= c["max_restored"]
            and c["min_restored"] == 352 + c["wire_tokens_n"] - 1
            and c["restored"] + c["eval"] == c["prompt_len"] == len(c["target_prompt"])
            and c["no_reset_ok"] is True and c["mtp_zero_ok"] is True
            and c["restored"] > 0 and c["ttft_ms"] <= 250.0
            for c in live_cases), f"live-VRAM B70_HOST_CACHE=0 no-probe bounds + restore_ms=0 + no R + SHA: {live_cases}")
        hc_cases = [c for r in t3_rows for c in r.get("cases", []) if c["case"] == "divergent_host_cache"]
        ck(len(hc_cases) == 2 and all(
            c["restored"] == 224 and c["saved_len"] == 224 and c["restore_ms"] > 0
            and c["sha_exact"] is True and c["explicit_saved_common"]
            for c in hc_cases), f"separate saved-common divergent host-cache restored==224 cases pass: {hc_cases}")
        soak_rows = [r for r in rec_pos["rows"] if r["name"].startswith("cancel_resoak_eof::")]
        ck(len(soak_rows) == 2 and all(
            r["pass"] and r["hangs"] == 0 and r["desync"] == 0 and r["cycles_completed"] == 20 and r["eof_tests"] >= 4
            for r in soak_rows), f"20-cycle soak + explicit EOF checks pass both backends: {soak_rows}")
        ck((tmp_path / "positive" / "wave_p0_cancel_receipt.json").is_file()
           and (tmp_path / "positive" / "wave_p0_cancel_receipt.md").is_file(),
           "positive run writes both receipt JSON and Markdown")
        ck(not _ACTIVE_PROCS, "zero unreaped child processes left after positive run")

        # 4b. Negative: slow cancel > 60 ms fails gate (ordinary gate failure does NOT abort campaign).
        rc_slow, rec_slow = run_case({"FAKE_SLOW_CANCEL_MS": "80"}, "slow_cancel")
        slow_g2 = [r for r in rec_slow["rows"] if r["name"].startswith("g2_cancel::")]
        ck(rc_slow != 0 and not rec_slow["overall_ok"] and rec_slow["aborted"] is False, "slow cancel fails overall run")
        ck(any(not r["pass"] for r in slow_g2), "slow cancel fails G2 p95 gate")

        # 4c. Negative: restored mismatch (NO_RESTORE) fails live VRAM retention gate.
        rc_norest, rec_norest = run_case({"FAKE_NO_RESTORE": "1"}, "no_restore")
        norest_live = [c for r in rec_norest["rows"] if r["name"].startswith("prefix_retention::")
                       for c in r.get("cases", []) if c["case"] == "live_vram_kp"]
        ck(rc_norest != 0 and norest_live and all(not c["pass"] and not c.get("restored_ok", False) for c in norest_live),
           "NO_RESTORE fails live-VRAM restored bounds gate")

        # 4d. P1-8 stderr fault: aborts immediately after first pool teardown, no further launches, JSON+MD written.
        rc_fault, rec_fault = run_case({"FAKE_INJECT_FAULT": "1"}, "fault_inject")
        ck(rc_fault != 0 and rec_fault["total_new_gpu_faults"] > 0 and not rec_fault["faults_clean"],
           f"injected stderr fault caught and failed run: {rec_fault['total_new_gpu_faults']}")
        ck(rec_fault["aborted"] is True and len(rec_fault["teardowns"]) == 1
           and not any(r["name"].startswith("g2_cancel::") for r in rec_fault["rows"])
           and (tmp_path / "fault_inject" / "wave_p0_cancel_receipt.json").is_file()
           and (tmp_path / "fault_inject" / "wave_p0_cancel_receipt.md").is_file(),
           "P1-8 stderr fault aborts all subsequent client launches and still writes JSON+MD receipts")

        # 4d2. P1-8 journal-only fault (persisted stdout/stderr clean) aborts subsequent launches too.
        class _JournalFaultAfterPool:
            def __init__(self):
                self.calls = 0
            def since_cursor(self):
                self.calls += 1
                return [] if self.calls == 1 else ["xe 0000:43:00.0: Fault response - journal-only selftest"]

        rc_jf, rec_jf = run_case({}, "journal_fault_abort", journal_obj=_JournalFaultAfterPool())
        ck(rc_jf != 0 and rec_jf["aborted"] is True and rec_jf["total_new_gpu_faults"] > 0
           and len(rec_jf["teardowns"]) == 1
           and (tmp_path / "journal_fault_abort" / "wave_p0_cancel_receipt.json").is_file()
           and (tmp_path / "journal_fault_abort" / "wave_p0_cancel_receipt.md").is_file(),
           "P1-8 journal-only fault after pool teardown aborts all later launches and writes receipts")

        # 4d3. P1-8 unreaped close record after pool teardown aborts subsequent launches.
        orig_raw_close = RawServeClient.close
        unr_once = {"done": False}

        def close_then_sim_unreap(self_c, **kw_c):
            info_c = orig_raw_close(self_c, **kw_c)
            if not unr_once["done"]:
                unr_once["done"] = True
                _record_close({"rc": None, "unreaped": True, "clean": False, "forced": True,
                               "tag": self_c.tag + ".sim_unreap"})
            return info_c

        with patch.object(RawServeClient, "close", close_then_sim_unreap):
            rc_un, rec_un = run_case({}, "unreaped_abort")
        ck(rc_un != 0 and rec_un["aborted"] is True and rec_un["unreaped_processes"] is True
           and not any(r["name"].startswith("g2_cancel::") for r in rec_un["rows"])
           and (tmp_path / "unreaped_abort" / "wave_p0_cancel_receipt.md").is_file(),
           "P1-8 unreaped teardown aborts subsequent launches and marks unreaped_processes")

        # 4e. Stdout EOF fault (emitted at Q exit) captured by nonblocking EOF drain, persisted, then aborts.
        out_e = tmp_path / "stdout_fault_exit"
        rc_se, rec_se = run_case({"FAKE_STDOUT_FAULT_ON_EXIT": "1"}, "stdout_fault_exit")
        fault_logs = list(out_e.glob("*.stdout_faults.log")) if out_e.exists() else []
        nonempty_fault_logs = [p for p in fault_logs if p.read_text(encoding="utf-8").strip()]
        ck(rc_se != 0 and rec_se["total_new_gpu_faults"] > 0 and rec_se["stdout_fault_lines"] > 0
           and len(nonempty_fault_logs) == 1 and rec_se["aborted"] is True and len(rec_se["teardowns"]) == 1,
           f"EOF stdout fault drained/persisted then aborted later launches: total={rec_se['total_new_gpu_faults']} files={len(nonempty_fault_logs)}")

        # 4f. Stdout fault during startup captured live before @@READY and aborts before backend 2 launches.
        rc_ss, rec_ss = run_case({"FAKE_STDOUT_FAULT_STARTUP": "1"}, "stdout_fault_startup")
        ck(rc_ss != 0 and rec_ss["total_new_gpu_faults"] > 0 and rec_ss["stdout_fault_lines"] > 0
           and rec_ss["aborted"] is True and len(rec_ss["teardowns"]) == 1,
           f"startup stdout fault captured & aborted later launches: {rec_ss['total_new_gpu_faults']}")

        # 4g. Negative: prefill completes without cancelled=1 must fail all strict prefill cells.
        rc_npc, rec_npc = run_case({"FAKE_NO_PREFILL_CANCEL": "1"}, "no_prefill_cancel")
        npc_rows = [r for r in rec_npc["rows"] if r["name"].startswith("prefill_chunk_cancel::")]
        ck(rc_npc != 0 and len(npc_rows) == 8 and all(not r["pass"] for r in npc_rows)
           and rec_npc["aborted"] is False,
           f"prefill cells without @@FED cancelled=1 all fail: {sum(1 for r in npc_rows if not r['pass'])}/8")

        # 4h. cancel=0 binary: explicit SKIPPED lines, no PASS qualification, clean bounded exit.
        rc_nc, rec_nc = run_case({"FAKE_NO_CANCEL": "1"}, "no_cancel_cap")
        ck(rc_nc != 0 and not rec_nc["overall_ok"] and rec_nc["skipped"] > 0, "cancel=0 skips sections and refuses false PASS")

        # 4i. P1-6 fake engine strictness: exact match only with pending>=0, append without reset, NO LCP rewind.
        kp_c = RawServeClient(fake_bin, fake_model, out_dir=tmp_path / "p16_strict", tag="kp_c",
                              extra_env={"B70_HOST_CACHE": "0", "FAKE_STEP_MS": "0.5"})
        try:
            branch = list(range(2000, 2120))
            f1 = kp_c.prefill(branch, mode="KP")
            f2 = kp_c.prefill(branch, mode="KP")
            ck(f1["pending_tok"] >= 0 and f2["restored"] == len(branch) and f2["eval"] == 0
               and f2["restore_ms"] == 0.0,
               "P1-6 fake exact-match KP reuses live KV when pending_tok>=0 (restored=n, eval=0)")
            fapp = kp_c.prefill(branch + [888001, 888002], mode="KP")
            ck(fapp["restored"] == len(branch) and fapp["eval"] == 2 and fapp["restore_ms"] == 0.0,
               "P1-6 fake append KP (whole && lcp<len(ids)) reuses live KV without reset")
            kp_c.prefill(branch, mode="KP")
            kp_c.generate(6)
            f_rew = kp_c.prefill(branch, mode="KP")
            ck(f_rew["restored"] == 0 and f_rew["eval"] == len(branch) and f_rew["restore_ms"] == 0.0,
               "P1-6 fake KP never does arbitrary LCP rewind from longer live KV (restored=0)")
            c_cancel = kp_c.generate(64, cancel_after_tokens=12)
            wt = list(c_cancel["all_tokens"])
            cand_prompt = branch + wt[:-1]
            f_pend = kp_c.prefill(cand_prompt, mode="KP")
            ck(c_cancel["reason"] == "cancelled" and len(wt) >= 12 and f_pend["restored"] == 0
               and f_pend["eval"] == len(cand_prompt) and f_pend["restore_ms"] == 0.0,
               "P1-6 fake after G2 cancel has pending_tok=-1: exact/full-length KP rejected, no rewind")
        finally:
            kp_c.close()

        # 4j. P1-7 end-to-end against fake engine emitting cancelled=1 with eval=0: all cells fail on eval_ok.
        def zero_eval_factory(extra_env, tag):
            merged = {"B70_HOST_CACHE": "0", "FAKE_STEP_MS": "0.5", "FAKE_PREFILL_ZERO_EVAL": "1"}
            if extra_env:
                merged.update(extra_env)
            return RawServeClient(fake_bin, fake_model, out_dir=tmp_path / "p17_zero", tag=tag, extra_env=merged)

        zrows = run_prefill_chunk_cells(zero_eval_factory, list(range(500, 700)), backend="raw",
                                        model_name="fakez", prefill_tokens=256, cancel_delay_s=0.005)
        ck(len(zrows) == 4 and all(
            not r["pass"] and r.get("eval_ok") is False and r.get("cancelled_reply") is True and r.get("eval") == 0
            for r in zrows), f"P1-7 end-to-end fake eval=0 cancels all rejected on eval_ok: {len(zrows)}")

        # 4k. Raw extra_client_tokens counts real post-DONE leaked tokens (not hardcoded 0).
        leak_c = RawServeClient(fake_bin, fake_model, out_dir=tmp_path / "leak_test", tag="leak_c",
                                extra_env={"B70_HOST_CACHE": "0", "FAKE_STEP_MS": "0.5", "FAKE_LEAK_AFTER_DONE": "1"})
        try:
            leak_c.prefill(list(range(300, 332)), mode="F")
            lres = leak_c.generate(32, cancel_after_tokens=4)
            ck(lres["reason"] == "cancelled" and lres["extra_client_tokens"] > 0 and lres["unsolicited_after_done"],
               f"raw extra_client_tokens counts leaked post-cancel token: {lres['extra_client_tokens']}")
        finally:
            leak_c.close()

        # 4l. Fault tally scoped strictly to current-run tags (never globs unrelated prior-run logs in out_dir).
        scoped_dir = tmp_path / "scoped_faults"
        scoped_dir.mkdir()
        (scoped_dir / "old_run.stderr.log").write_text("xe: Fault response old unrelated run\n", encoding="utf-8")
        (scoped_dir / "cur.stderr.log").write_text("", encoding="utf-8")
        st_cur = collect_fault_tally(FaultJournal(fake=True), scoped_dir, ["cur"])
        st_all = collect_fault_tally(FaultJournal(fake=True), scoped_dir, ["cur", "old_run"])
        ck(st_cur["total_new_gpu_faults"] == 0 and st_cur["faults_clean"] is True and st_all["total_new_gpu_faults"] > 0,
           "collect_fault_tally never globs unrelated prior-run logs outside current tag set")

        # 4m. P1-9 bounded nonblocking stdout drains: child exited while grandchild holds stdout pipe open.
        child_hold_src = (
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(10)'], "
            "stdout=sys.stdout, stderr=subprocess.DEVNULL)\n"
        )
        hp = subprocess.Popen([sys.executable, "-B", "-c", child_hold_src],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              start_new_session=True)
        try:
            hp.wait(timeout=2.0)  # direct child has EXITED; grandchild still holds stdout open without data
            rc_raw_nb = RawServeClient.__new__(RawServeClient)
            rc_raw_nb.proc = hp
            rc_raw_nb._buf = bytearray()
            rc_raw_nb.stdout_lines = []
            rc_raw_nb.tag = "selftest-nb-raw"
            rc_raw_nb.stdout_faults_path = tmp_path / "nb_raw.stdout_faults.log"

            raw_dur: list[float] = []
            th_r = threading.Thread(target=lambda: (
                raw_dur.append(time.monotonic()),
                rc_raw_nb._drain_stdout_until_eof(0.25),
                raw_dur.append(time.monotonic()),
            ), daemon=True)
            tw = time.monotonic()
            th_r.start()
            th_r.join(timeout=2.0)
            raw_elapsed = (raw_dur[1] - raw_dur[0]) if len(raw_dur) == 2 else 999.0

            w_nb = WorkerBackendClient.__new__(WorkerBackendClient)
            w_nb.worker = type("_WNB", (), {
                "proc": hp, "_pipe_readers": None, "_rx_buf": bytearray(), "_pipe_tail": b"",
            })()
            w_nb.stdout_lines = []
            w_nb.tag = "selftest-nb-w"
            w_nb.stdout_faults_path = tmp_path / "nb_w.stdout_faults.log"
            w_nb.stderr_fh = (tmp_path / "nb_w.stderr.log").open("w", encoding="utf-8")
            work_dur: list[float] = []
            th_w = threading.Thread(target=lambda: (
                work_dur.append(time.monotonic()),
                w_nb._drain_worker_stdout_eof(0.25),
                work_dur.append(time.monotonic()),
            ), daemon=True)
            th_w.start()
            th_w.join(timeout=2.0)
            work_elapsed = (work_dur[1] - work_dur[0]) if len(work_dur) == 2 else 999.0
            _close_stream(w_nb.stderr_fh)
            ck(not th_r.is_alive() and raw_elapsed < 1.5 and hp.poll() is not None,
               f"P1-9 RawServeClient teardown drain never blocks on non-readable select (elapsed={raw_elapsed:.3f}s)")
            ck(not th_w.is_alive() and work_elapsed < 1.5,
               f"P1-9 WorkerBackendClient teardown drain never blocks on non-readable select (elapsed={work_elapsed:.3f}s)")
        finally:
            try:
                os.killpg(hp.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            for s in (hp.stdin, hp.stdout, hp.stderr):
                _close_stream(s)
            try:
                hp.wait(timeout=2.0)
            except Exception:
                pass

        # 4n. Astra P1-8: recorded fault aborts existing-client E/reference commands before sending them.
        e_cli = RawServeClient(fake_bin, fake_model, out_dir=tmp_path / "e_abort", tag="e_cli",
                               extra_env={"B70_HOST_CACHE": "0", "FAKE_STEP_MS": "0.5"})
        try:
            e_cli.abort_check = lambda: ["injected fault recorded for existing client"]
            e_raised = False
            try:
                e_cli.encode("must not be sent")
            except _CampaignAbortError:
                e_raised = True
            ck(e_raised and not any(l.split()[:1] == ["E"] for l in e_cli.sent_lines),
               f"existing client E command blocked after fault recorded (sent={e_cli.sent_lines})")

            w_enc_called: list[str] = []
            w_enc = WorkerBackendClient.__new__(WorkerBackendClient)
            w_enc.abort_check = lambda: ["worker fault recorded"]
            w_enc.worker = type("_WE", (), {
                "encode_text": lambda self, t, greedy: (w_enc_called.append(t) or [1]),
            })()
            w_enc_blocked = False
            try:
                w_enc.encode("worker text")
            except _CampaignAbortError:
                w_enc_blocked = True
            ck(w_enc_blocked and not w_enc_called, "existing worker client encode blocked by recorded fault")

            e_cli.abort_check = None
            ref_existing = RawServeClient(fake_bin, fake_model, out_dir=tmp_path / "ref_abort",
                                          tag="ref_existing", extra_env={"B70_HOST_CACHE": "0", "FAKE_STEP_MS": "0.5"})
            created_ret: list[RawServeClient] = []

            def faulty_factory(extra_env: dict[str, str] | None, tag: str) -> RawServeClient:
                cc = RawServeClient(fake_bin, fake_model, out_dir=tmp_path / "ret_abort", tag=tag,
                                    extra_env={"B70_HOST_CACHE": (extra_env or {}).get("B70_HOST_CACHE", "0"),
                                               "FAKE_STEP_MS": "0.5"})
                cc.abort_check = lambda: ["fault already recorded for section"]
                created_ret.append(cc)
                return cc

            ref_existing.abort_check = lambda: ["fault already recorded for ref_client"]
            ret_abort_row = section_prefix_retention(
                faulty_factory, list(range(500, 900)), backend="raw", model_name="abrt", ref_client=ref_existing)
            ref_forbidden = [l for l in ref_existing.sent_lines if l.split()[:1] not in (["Q"],)]
            ref_exec_blocked = False
            try:
                _raw_reference(ref_existing, [1, 2, 3], 2)
            except _CampaignAbortError:
                ref_exec_blocked = True
            ck(not ret_abort_row["pass"] and not ref_forbidden and ref_exec_blocked
               and all(not c.get("pass") for c in ret_abort_row["cases"]),
               f"live_vram/host_cache/ref_client loop stop before sending commands on fault: ref_sent={ref_existing.sent_lines}")
            ref_existing.close()
        finally:
            e_cli.close()

        # 4o. Astra P1-7 / Carbon P2-A: failed worker startup unreaped -> _CLOSE_RECORDS + run_all aborted=True.
        startup_children: list[subprocess.Popen] = []

        class _FailWorkerUnreap:
            def __init__(self, *a: Any, **kw: Any):
                p = subprocess.Popen(
                    [sys.executable, "-B", "-c", "import time; time.sleep(30)"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                startup_children.append(p)
                raise RuntimeError("simulated worker startup failure")

        real_reap_bounded = reap_bounded

        def selective_reap(proc: Any, **kw: Any):
            if proc in startup_children:
                return (None, True)
            return real_reap_bounded(proc, **kw)

        try:
            with tempfile.TemporaryDirectory(prefix="wave_p0_wstart_") as wsdir:
                ws_args = build_parser().parse_args([
                    "--binary", str(fake_bin), "--out-dir", wsdir, "--models", str(fake_model),
                ])
                ws_args._fake_journal = True
                ws_args._fake_models = True
                pass_row = lambda *a, **kw: {"name": "stub_pass", "status": "PASS", "pass": True}
                with (patch.object(sys.modules[__name__], "_ObservedEngineWorker", _FailWorkerUnreap),
                      patch.object(sys.modules[__name__], "reap_bounded", selective_reap),
                      patch.object(sys.modules[__name__], "_build_pool", lambda c: [1, 2, 3, 4]),
                      patch.object(sys.modules[__name__], "section_g2_cancel", pass_row),
                      patch.object(sys.modules[__name__], "run_prefill_chunk_cells", lambda *a, **kw: [pass_row()]),
                      patch.object(sys.modules[__name__], "section_prefix_retention", pass_row),
                      patch.object(sys.modules[__name__], "section_soak", pass_row),
                      patch.object(server, "gguf_architecture", lambda p: "qwen35")):
                    rc_ws, rec_ws = run_all(ws_args)
                ws_unrec = [r for r in rec_ws["teardowns"]
                            if r.get("tag", "").startswith("pool.worker") and r.get("unreaped")]
                ck(rc_ws != 0 and rec_ws["overall_ok"] is False and rec_ws["aborted"] is True
                   and rec_ws["unreaped_processes"] is True and bool(ws_unrec)
                   and all(r.get("clean") is False and r.get("forced") is True for r in ws_unrec)
                   and not any(r["name"].startswith("t1.worker") for r in rec_ws["rows"])
                   and (Path(wsdir) / "wave_p0_cancel_receipt.json").is_file()
                   and (Path(wsdir) / "wave_p0_cancel_receipt.md").is_file(),
                   f"Astra P1-7 failed worker startup unreaped aborts campaign (aborted={rec_ws['aborted']}, "
                   f"records={ws_unrec})")
        finally:
            for cp in startup_children:
                real_reap_bounded(cp, grace_s=0.2, term_s=0.5, kill_wait_s=1.0)

        # 4p. Astra P1-9: KeyboardInterrupt after one passing section -> overall_ok=False, no PASS=1, aborted=True.
        kb_dir = tmp_path / "kb_interrupt"
        kb_args = build_parser().parse_args([
            "--binary", str(fake_bin), "--out-dir", str(kb_dir), "--models", str(fake_model),
            "--gen-tokens", "32", "--g2-cancels", "5", "--ref-tokens", "6",
        ])
        kb_args._fake_journal = True
        kb_args._fake_models = True

        def raise_kb(*a: Any, **kw: Any) -> Any:
            raise KeyboardInterrupt()

        buf_kb = io.StringIO()
        with (patch.dict(os.environ, {"FAKE_STEP_MS": "0.5"}),
              patch.object(sys.modules[__name__], "run_prefill_chunk_cells", raise_kb),
              patch.object(server, "gguf_architecture", lambda p: "qwen35"),
              contextlib.redirect_stdout(buf_kb)):
            rc_kb, rec_kb = run_all(kb_args)
        kb_out = buf_kb.getvalue()
        kb_disk = json.loads((kb_dir / "wave_p0_cancel_receipt.json").read_text(encoding="utf-8"))
        ck(rc_kb == 1 and rec_kb["overall_ok"] is False and rec_kb["aborted"] is True
           and rec_kb.get("interrupted") is True
           and any(r["name"].startswith("g2_cancel::") and r.get("pass") for r in rec_kb["rows"])
           and "WAVE_P0_CANCEL_PASS=1" not in kb_out and "WAVE_P0_CANCEL_PASS=0" in kb_out
           and kb_disk["overall_ok"] is False and kb_disk["aborted"] is True
           and (kb_dir / "wave_p0_cancel_receipt.md").is_file(),
           "Astra P1-9 KeyboardInterrupt after passing section gives overall_ok=False, aborted=True, no PASS=1")

        # 4q. Astra P2-6: FaultJournal/cursor failure inside try still writes JSON + MD receipts.
        jc_dir = tmp_path / "journal_cursor_fail"
        jc_args = build_parser().parse_args([
            "--binary", str(fake_bin), "--out-dir", str(jc_dir), "--models", str(fake_model),
        ])
        jc_args._fake_models = True

        class _BadCursorJournal:
            def __init__(self, *a: Any, **kw: Any):
                raise RuntimeError("simulated journal cursor failure")

        with patch.object(sys.modules[__name__], "FaultJournal", _BadCursorJournal):
            rc_jc, rec_jc = run_all(jc_args)
        ck(rc_jc != 0 and rec_jc["overall_ok"] is False and rec_jc["aborted"] is True
           and rec_jc["journal_ok"] is False and rec_jc["faults_clean"] is False
           and (jc_dir / "wave_p0_cancel_receipt.json").is_file()
           and (jc_dir / "wave_p0_cancel_receipt.md").is_file(),
           "Astra P2-6 journal cursor init failure writes JSON+MD receipts with overall_ok=False")

        # 4r. Astra P2-2: fake G2 pending<0 errors instead of inventing a token; normal G2 commits len-1 gen rows.
        g2_c = RawServeClient(fake_bin, fake_model, out_dir=tmp_path / "g2_sem", tag="g2_sem",
                              extra_env={"B70_HOST_CACHE": "0", "FAKE_STEP_MS": "0.5"})
        try:
            g2_c.command("R")
            g2_c.send("G2 4\n")
            g2_nopend_line, _ = g2_c.receive_line(time.monotonic() + 5.0)
            branch_g = list(range(2000, 2120))
            g2_c.prefill(branch_g, mode="KP")
            g_norm = g2_c.generate(6)
            gen_toks_g = list(g_norm["tokens"])
            # Prompt strictly extending the committed rows must restore exactly N + (6 - 1) rows from live KV.
            ext_g = branch_g + gen_toks_g[:-1] + [999001, 999002]
            f_ext_g = g2_c.prefill(ext_g, mode="KP")
            ck(g2_nopend_line.startswith(b"@@ERR") and not g_norm["x_sent"] and len(gen_toks_g) == 6
               and f_ext_g["restored"] == len(branch_g) + 5 and f_ext_g["eval"] == 2
               and f_ext_g["restore_ms"] == 0.0,
               f"fake G2 pending<0 errors and normal G2 commits len-1 rows: nopend={g2_nopend_line!r} "
               f"restored={f_ext_g['restored']} eval={f_ext_g['eval']}")
        finally:
            g2_c.close()

        # 4s. Astra P2-7: only the exact backend stderr filename is read for each tag.
        bs_dir = tmp_path / "backend_stderr_scope"
        bs_dir.mkdir()
        (bs_dir / "shared_tag.stderr.log").write_text("", encoding="utf-8")
        (bs_dir / "shared_tag.worker_stderr.log").write_text(
            "xe 0000:43:00.0: Fault response in worker stderr only\n", encoding="utf-8")
        bs_raw = collect_fault_tally(FaultJournal(fake=True), bs_dir, ["shared_tag"], tag_backends={"shared_tag": "raw"})
        bs_wrk = collect_fault_tally(FaultJournal(fake=True), bs_dir, ["shared_tag"], tag_backends={"shared_tag": "worker"})
        ck(bs_raw["total_new_gpu_faults"] == 0 and bs_raw["faults_clean"] is True
           and bs_wrk["total_new_gpu_faults"] > 0 and bs_wrk["faults_clean"] is False,
           "Astra P2-7 collect_fault_tally scopes stderr strictly to each tag's backend filename")

        ck(not _ACTIVE_PROCS, "zero active child processes left after all self-test runs")

    if failures == 0:
        print(f"bench_wave_p0_cancel_live self-test OK: {checks} checks", flush=True)
    else:
        print(f"bench_wave_p0_cancel_live self-test: checks={checks} failures={failures}", flush=True)
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if args.card != 0:
        print(f"NOTE running on card {args.card} (Track 0A qualification target is Card 0)", flush=True)
    rc, _ = run_all(args)
    return rc


if __name__ == "__main__":
    sys.exit(main())
