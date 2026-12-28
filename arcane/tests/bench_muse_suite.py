#!/usr/bin/env python3
"""Automated Muse Glimmer 1.5 production matrix runner for Arcane.

Sections:
  golden    Lossless ID repeatability, optional trusted hashes and DFlash math prefix
  ood       12-prompt greedy OOD matrix (3 std + 9 ood across code/math/prose)
  sampled   12-prompt sampled decode (--temp 1.0 --top-p 0.95, plus --top-k arms from --sampled-top-k) sanity + speed
  longctx   8K/32K/128K/256K unique filler + NIAH retrieval (f16 vs separate compressed_kv table)
  toolcall  6 deterministic JSON / tool-calling schema checks

Always runs with B70_PROF=0, B70_HOST_CACHE=0, a fresh server per (mode, kv, arm),
explicit --cards CLI flag, bounded timeouts, kernel journal fault polling/postflight
gating (TOTAL_NEW_GPU_FAULTS == 0, immediate abort on fault), and writes both JSON
and Markdown scorecards.
"""
from __future__ import annotations

import argparse
import hashlib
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
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arcane_probe import (  # noqa: E402
    FAULT,
    PROMPTS,
    check_health,
    check_idle,
    journal,
    journal_cursor,
    sha_ids,
    tokenize,
)

DEFAULT_BINARY = str(HERE.parent / "build" / "b70_engine")

# Historical truncated token-ID hashes. They do not bind a specific model payload.
SECTIONS = ("golden", "ood", "sampled", "longctx", "toolcall")
MODES = ("lossless", "balanced", "speed")
KV_TYPES = ("f16", "q8_0")
GOLDEN_LIMITS = {"code": 256, "math": 256, "prose": 256, "P2048_prose": 4, "P4096_prose": 4}
DF2_LABEL = "df2_ll_math_g128"
BUILTIN_GOLDEN: dict[str, dict[str, str]] = {
    "UD-Q5_K_XL": {
        "code": "dfddca5525e4",
        "math": "6b8fa94bc693",
        "prose": "2876ef1b54c0",
        "P2048_prose": "72bbf20b2ce6",
        "P4096_prose": "e3e04cea2f5e",
        "df2_ll_math_g128": "41873888adcf",
    }
}

# Verbatim 12-prompt Track C OOD matrix (3 std + 9 ood: 4 code, 4 math, 4 prose).
OOD_PROMPTS: list[tuple[str, str, str, str]] = [
    ("code", "std", "code", PROMPTS["code"]),
    ("math", "std", "math", PROMPTS["math"]),
    ("prose", "std", "prose", PROMPTS["prose"]),
    (
        "ood_code_rust", "ood", "code",
        "Write an idiomatic Rust async function `retry_with_backoff` that retries a fallible async closure "
        "up to `max_attempts` times with exponential backoff and full jitter, using `tokio::time::sleep`. "
        "Include a custom error wrapper distinguishing retryable from non-retryable errors so non-retryable "
        "failures return immediately. Provide the function signature, full implementation, and a short example call.",
    ),
    (
        "ood_code_sql", "ood", "code",
        "Given a PostgreSQL table `orders(id bigint, customer_id bigint, ordered_at timestamp, "
        "amount_cents integer, status text)`, write a single SQL query using common table expressions and "
        "window functions that returns, for each customer, their most recent completed order, the running "
        "30-day total spend in cents preceding and including that order, and the gap in days since their "
        "previous completed order (NULL for their first). Explain how each window partition and frame works.",
    ),
    (
        "ood_code_parser", "ood", "code",
        "Write a self-contained Python tokenizer and recursive-descent parser that converts arithmetic "
        "expressions containing integers, binary +, -, *, /, unary minus, and parentheses into an abstract "
        "syntax tree of dataclasses. Raise a descriptive ValueError with character position on malformed "
        "input, and show the AST output for '2 * -3 + (10 - 4) / 2'.",
    ),
    (
        "ood_math_inex", "ood", "math",
        "Using the principle of inclusion-exclusion, derive a closed-form formula for the number of "
        "derangements D_n of n distinct objects (permutations with no fixed points). Prove the formula "
        "step by step, justifying the count of permutations fixing each chosen subset of positions, and "
        "then use the formula to compute D_5 exactly, showing all intermediate terms.",
    ),
    (
        "ood_math_eigen", "ood", "math",
        "Consider the 3x3 matrix A with rows [2, 1, 0], [1, 2, 1], and [0, 1, 2]. Compute its characteristic "
        "polynomial by expanding det(A - lambda*I), find all eigenvalues exactly, and for each eigenvalue "
        "find a corresponding eigenvector. Verify your answer by checking that the sum of eigenvalues "
        "equals trace(A) and their product equals det(A).",
    ),
    (
        "ood_math_bayes", "ood", "math",
        "Two coins sit on a table: coin A is fair (heads probability 1/2) and coin B is biased (heads "
        "probability 2/3). You pick one coin uniformly at random without looking and flip it twice, "
        "observing heads both times. Using Bayes' theorem, compute the posterior probability that you "
        "picked coin B. Then compute the expected number of heads on the next two flips of that same coin.",
    ),
    (
        "ood_prose_memo", "ood", "prose",
        "Write a concise technical architecture decision memo (under 350 words) for migrating a monolithic "
        "job scheduler to a queue-based worker pool. Use the sections Context, Decision, Alternatives "
        "Considered, Trade-offs, and Rollout Plan. Assume 50,000 jobs per hour, strict per-tenant fairness, "
        "and at-least-once delivery. Keep the prose crisp and specific.",
    ),
    (
        "ood_prose_history", "ood", "prose",
        "Write a concise, factual cause-and-effect summary (250-350 words) explaining how the 1883 Krakatoa "
        "eruption influenced late-19th-century undersea telegraph cable awareness and global climate "
        "observations, including barograph pressure waves and optical twilight phenomena. Clearly "
        "distinguish direct documented effects from broader or indirect historical consequences.",
    ),
    (
        "ood_prose_postmortem", "ood", "prose",
        "Create a structured product launch postmortem checklist for a SaaS team whose checkout service "
        "experienced a 45-minute partial outage during launch day. Organize it into five phases: Immediate "
        "Containment, Data Integrity Audit, Customer Communication, Root-Cause Investigation, and Preventive "
        "Action Items. Each phase must contain 4-6 concrete checklist items with a suggested owner role.",
    ),
]

TOOLCALL_PROMPTS: list[tuple[str, str, str]] = [
    (
        "single_call",
        "json_tool",
        'Respond with ONLY a valid JSON object (no markdown fences) matching '
        '{"tool": "get_weather", "args": {"city": string, "unit": "celsius"|"fahrenheit"}} '
        'to check the weather in Tokyo in celsius.',
    ),
    (
        "parallel_calls",
        "json_array",
        'Respond with ONLY a valid JSON array (no markdown fences) of two tool call objects '
        'for comparing prices: [{"tool": "get_price", "args": {"sku": "A100", "qty": 2}}, '
        '{"tool": "get_price", "args": {"sku": "B200", "qty": 4}}].',
    ),
    (
        "nested_args",
        "json_nested",
        'Respond with ONLY a valid JSON object (no markdown fences) matching '
        '{"tool": "create_alert", "args": {"name": string, "threshold": {"metric": string, "value": number}, "tags": [string]}} '
        'for CPU > 85% named "high-cpu" with tags ["prod", "api"].',
    ),
    (
        "typed_enum_int",
        "json_enum",
        'Respond with ONLY a valid JSON object (no markdown fences) matching '
        '{"tool": "scale_pool", "args": {"pool": "web"|"worker", "replicas": integer, "dry_run": boolean}} '
        'to scale worker pool to 6 replicas with dry_run true.',
    ),
    (
        "direct_reply",
        "no_tool",
        'Answer in one plain sentence without calling any tool or emitting JSON: what is 9 + 14?',
    ),
    (
        "strict_schema",
        "json_record",
        'Respond with ONLY a valid JSON object (no markdown fences) with exact keys '
        '"status" ("ok"|"error"), "count" (integer), and "items" (array of strings) '
        'representing status ok, count 2, items ["alpha", "beta"].',
    ),
]

RE_VRAM = re.compile(r"VRAM[=: ]+([0-9.]+)\s*GiB", re.IGNORECASE)
RE_LOAD = re.compile(r"load phases:\s*(.+)")
RE_DF2 = re.compile(r"DFlash-2 steps=(\d+) guessed=(\d+) kept=(\d+)")
RE_OOM = re.compile(
    r"\boom\b|out of memory|insufficient vram|vram reserve|"
    r"need\s+\d+\s+mib\s+(?:on rank \d+|after reserve)|"
    r"raw q4_k fallback exceeds vram budget",
    re.IGNORECASE,
)


class GpuFaultError(RuntimeError):
    """Raised when a new kernel GPU fault appears in journalctl or engine logs."""


def normalize_kv(kv: str) -> str:
    v = kv.strip().lower()
    if v in ("f16", "fp16"):
        return "f16"
    if v in ("q8", "q8_0"):
        return "q8_0"
    return v


def parse_cards(cards: str) -> list[str]:
    return [c.strip() for c in cards.split(",") if c.strip()]


def make_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["ZE_ENABLE_PCI_ID_DEVICE_ORDER"] = "1"
    env["ZES_ENABLE_SYSMAN"] = "1"
    env["B70_PROF"] = "0"
    env["B70_HOST_CACHE"] = "0"
    env["B70_MUSE_FAST_LOAD"] = "1"
    if extra:
        env.update(extra)
    return env


def count_journal_faults(cursor: str) -> tuple[int, list[str]]:
    entries = journal("--after-cursor=" + cursor)
    hits = [line for line in entries.splitlines() if FAULT.search(line)]
    return len(hits), hits


def file_sha256_prefix(path: str | None) -> str | None:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_values(raw, name, convert=str, allowed=None):
    fields = [v.strip() for v in raw.split(",")]
    if not all(fields):
        raise ValueError(f"{name} needs a nonempty list without empty fields")
    values = [convert(v) for v in fields]
    if len(set(values)) != len(fields):
        raise ValueError(f"Duplicate {name} entries")
    if allowed is not None and any(v not in allowed for v in values):
        raise ValueError(f"Unrecognized {name} entry, expected {allowed}")
    return values


def unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate manifest key {name}")
        result[name] = value
    return result


def read_golden(path, model_sha, draft_sha):
    """An explicit manifest pins full payloads and all requested token-ID expectations."""
    manifest = json.loads(Path(path).read_bytes(), object_pairs_hook=unique_fields)
    if manifest["schema"] != "arcane.muse-goldens.v1":
        raise ValueError("Unknown golden manifest schema")
    matches = [item for item in manifest["models"] if item["model_sha256"] == model_sha
               and item["draft_sha256"] == draft_sha]
    if len(matches) != 1:
        raise ValueError("Require one exact target/draft match in golden manifest")
    expected = matches[0]["expected"]
    limits = dict(GOLDEN_LIMITS)
    if draft_sha:
        limits[DF2_LABEL] = 128
    if set(expected) != set(limits):
        raise ValueError("Missing or unexpected golden workloads")
    for label, limit in limits.items():
        row = expected[label]
        if (set(row) != {"prompt_sha256", "sha256", "gen_tokens", "eos", "gen_limit"}
                or not all(re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("prompt_sha256", "sha256"))
                or type(row["gen_limit"]) is not int or row["gen_limit"] != limit
                or type(row["gen_tokens"]) is not int or type(row["eos"]) is not bool
                or not 0 < row["gen_tokens"] <= limit
                or row["eos"] != (row["gen_tokens"] < limit)):
            raise ValueError(f"Invalid golden fields for {label}")
    return expected


def account(counts, arm, jobs, accepted=None):
    """Count jobs, including partial worker output, against the independently planned matrix."""
    planned = {label: limit for label, _, limit in jobs}
    actual = arm["jobs"]
    measured = set(planned).intersection(actual)
    counts["evaluated"] += len(measured)
    if arm["oom_skip"]:
        counts["oom"] += len(planned) - len(measured)
    if (arm["ok"] is not True or arm["oom_skip"] or arm["fault_hits"] or not planned
            or len(planned) != len(jobs) or set(actual) != set(planned)):
        return False
    qualified = 0
    for key, ids, limit in jobs:
        row = actual[key]
        n, eos = row["gen_tokens"], row["eos"]
        if (type(n) is int and type(eos) is bool and 0 < n <= limit and eos == (n < limit)
                and row["gen_limit"] == limit and row["prompt_sha256"] == sha_ids(ids)
                and row["sha256"] == sha_ids(row["gen_ids"])
                and len(row["gen_ids"]) == n + int(eos) and (accepted is None or key in accepted)):
            qualified += 1
    counts["qualified"] += qualified
    return qualified == len(planned)


def parse_log_meta(log_path: Path) -> dict[str, Any]:
    txt = log_path.read_text(errors="replace") if log_path.exists() else ""
    vram_vals = [float(m.group(1)) for m in RE_VRAM.finditer(txt)]
    load_m = RE_LOAD.findall(txt)
    df2_m = [{"steps": int(a), "guessed": int(b), "kept": int(c)} for a, b, c in RE_DF2.findall(txt)]
    return {
        "vram_gib": max(vram_vals) if vram_vals else None,
        "load_phases": load_m[-1] if load_m else None,
        "df2_stats": df2_m,
    }


def unique_long(base: list[int], target_len: int, tag: int) -> list[int]:
    """Match /tmp/run_w2o_live.py:258-262 golden P2048/P4096 prompt construction."""
    if not base:
        raise ValueError("Empty golden prompt")
    ids = [200000, 10000 + tag, 20000 + tag] + list(base)
    while len(ids) < target_len:
        ids.extend(base)
    return ids[:target_len]


def make_unique_filler(base_ids: list[int], target_len: int) -> list[int]:
    if not base_ids:
        raise ValueError("empty base token list")
    out: list[int] = []
    stride = 7
    pos = 0
    while len(out) < target_len:
        out.append(base_ids[(pos * stride + (pos // len(base_ids)) * 3) % len(base_ids)])
        pos += 1
    return out


def mean_or_none(vals: list[float]) -> float | None:
    return round(statistics.mean(vals), 3) if vals else None


def median_or_none(vals: list[float]) -> float | None:
    return round(statistics.median(vals), 3) if vals else None


def decode_tokens(binary: str, model: str, ids: list[int], env: dict[str, str], *, eos: bool = False) -> str:
    """Decode token IDs using b70_engine --tokenize-only --decode <csv>."""
    decode_ids = ids[:-1] if (eos and ids) else ids
    if not decode_ids:
        return ""
    r = subprocess.run(
        [binary, "--model", model, "--tokenize-only", "--decode", ",".join(str(x) for x in decode_ids)],
        env=env, capture_output=True, text=True, timeout=45,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Detokenize failed (rc={r.returncode}): {r.stderr[-400:]}")
    if r.stdout.startswith("TEXT "):
        return r.stdout[5:].removesuffix("\n")
    idx = r.stdout.find("\nTEXT ")
    if idx != -1:
        return r.stdout[idx + 6:].removesuffix("\n")
    raise RuntimeError(f"Detokenize output missing 'TEXT ' prefix: {r.stdout[:200]!r}")


def distinct_2(ids: list[int]) -> float:
    if len(ids) < 2:
        return 0.0
    pairs = {(ids[i], ids[i + 1]) for i in range(len(ids) - 1)}
    return round(len(pairs) / float(len(ids) - 1), 4)


def _has_token(ready: str, key_val: str) -> bool:
    return bool(re.search(rf"(?:^|\s){re.escape(key_val)}(?:\s|$)", ready))


class BenchServe:
    """Single-slot --serve client with full arcane_probe.Worker protocol & health parity."""

    def __init__(
        self,
        cmd: list[str],
        env: dict[str, str],
        log_path: Path,
        cursor: str,
        *,
        expected_kv: str,
        expected_tp: int,
        ready_timeout: int = 360,
    ):
        self.cmd = [*cmd, "--serve"]
        self.env = env
        self.log_path = log_path
        self.cursor = cursor
        self.expected_kv = expected_kv
        self.expected_tp = expected_tp
        self.ready_timeout = ready_timeout
        self.buf = bytearray()
        self.proc: subprocess.Popen[bytes] | None = None
        self.load_s = 0.0
        self.ready = ""
        self.last_check = 0.0

    def __enter__(self) -> "BenchServe":
        check_idle()
        check_health(self.cursor)
        start = self.last_check = time.monotonic()
        with self.log_path.open("wb") as stderr:
            self.proc = subprocess.Popen(
                self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=stderr, bufsize=0, env=self.env,
            )
        try:
            while True:
                line = self._recv(start + self.ready_timeout)
                if line.startswith("@@READY "):
                    self.ready = line
                    break
            self.load_s = round(time.monotonic() - start, 3)
            if (
                not _has_token(self.ready, f"kv={self.expected_kv}")
                or not _has_token(self.ready, "slots=1")
                or not _has_token(self.ready, f"tp={self.expected_tp}")
            ):
                raise RuntimeError(
                    f"Worker configuration mismatch (want kv={self.expected_kv} slots=1 tp={self.expected_tp}): {self.ready}"
                )
            return self
        except BaseException:
            self.close()
            raise

    def _poll_health(self, now: float) -> None:
        if now - self.last_check >= 3.0:
            check_health(self.cursor)
            self.last_check = now

    def _recv(self, deadline: float) -> str:
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        while True:
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError(f"Timed out waiting for engine response, see {self.log_path}")
            self._poll_health(now)
            nl = self.buf.find(b"\n")
            if nl >= 0:
                raw = bytes(self.buf[:nl]).rstrip(b"\r")
                del self.buf[: nl + 1]
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("@@ERR"):
                    raise RuntimeError(f"Engine error: {line}")
                return line
            rlist, _, _ = select.select([fd], [], [], min(3.0, deadline - now))
            if rlist:
                chunk = os.read(fd, 65536)
                if not chunk:
                    raise RuntimeError(f"Worker exited unexpectedly rc={self.proc.poll()}, see {self.log_path}")
                self.buf.extend(chunk)
            elif self.proc.poll() is not None:
                raise RuntimeError(f"Worker exited early rc={self.proc.returncode}, see {self.log_path}")

    def _send(self, s: str) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        data = (s + "\n").encode("utf-8")
        fd = self.proc.stdin.fileno()
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise BrokenPipeError("Short write returned 0 bytes to worker stdin")
            sent += n

    def _cmd(self, s: str, prefix: str, timeout_s: int) -> str:
        self._send(s)
        reply = self._recv(time.monotonic() + timeout_s)
        if not reply.startswith(prefix):
            raise RuntimeError(f"Command {s[:18]} failed: {reply[:250]}")
        return reply

    def generate(self, ids: list[int], count: int, timeout_s: int) -> dict[str, Any]:
        self._cmd("R", "@@OK", 120)
        fed = self._cmd("F " + " ".join(map(str, ids)), "@@FED ", timeout_s)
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
        self._send(f"G {count}")
        gen_ids: list[int] = []
        eos = False
        deadline = time.monotonic() + max(timeout_s, 480)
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

    def close(self) -> int | None:
        proc = self.proc
        if proc is None:
            return None
        rc: int | None = None
        try:
            if proc.poll() is None:
                try:
                    self._send("Q")
                except (BrokenPipeError, OSError):
                    pass
                try:
                    rc = proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        rc = proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        rc = proc.wait(timeout=15)
            else:
                rc = proc.returncode
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            self.proc = None
            check_health(self.cursor)
            check_idle()
        return rc

    def __exit__(self, exc_type: Any, exc_value: Any, tb: Any) -> None:
        rc = self.close()
        if exc_type is None and rc:
            raise RuntimeError(f"Worker exit {rc}, see {self.log_path}")


def run_worker_arm(
    binary: str,
    model: str,
    draft: str | None,
    ctx: int,
    kv: str,
    mode: str,
    cards: str,
    extra_env: dict[str, str] | None,
    jobs: list[tuple[str, list[int], int]],
    cursor: str,
    timeout_s: int,
    log_path: Path,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    kv_norm = normalize_kv(kv)
    card_list = parse_cards(cards)
    if not card_list:
        raise ValueError("Empty --cards list")
    cmd = [binary, "--model", model, "--ctx", str(ctx), "--kv", kv_norm, "--mode", mode, "--cards", ",".join(card_list)]
    if draft:
        cmd += ["--draft", draft]
    if extra_args:
        cmd += extra_args
    env = make_env(extra_env)
    t0 = time.monotonic()
    res: dict[str, Any] = {}
    oom_skip = False
    try:
        with BenchServe(
            cmd, env, log_path, cursor,
            expected_kv=kv_norm, expected_tp=len(card_list),
            ready_timeout=max(360, timeout_s),
        ) as w:
            for name, ids, gen_n in jobs:
                out = w.generate(ids, gen_n, timeout_s=max(300, timeout_s))
                gen_ids = out["gen_ids"]
                res[name] = {
                    "prompt_tokens": out["prompt_tokens"],
                    "prompt_sha256": sha_ids(ids),
                    "gen_limit": gen_n,
                    "gen_tokens": out["n"],
                    "eos": out["eos"],
                    "prefill_ms": out["prefill_ms"],
                    "prefill_tok_s": out["prefill_tok_s"],
                    "decode_ms": out["decode_ms"],
                    "decode_tok_s": out["decode_tok_s"],
                    "sha12": out["sha256"][:12],
                    "sha256": out["sha256"],
                    "distinct_2": distinct_2(gen_ids),
                    "gen_ids": gen_ids,
                }
            meta = parse_log_meta(log_path)
            j_hits, j_lines = count_journal_faults(cursor)
            log_txt = log_path.read_text(errors="replace") if log_path.exists() else ""
            s_hits = len(FAULT.findall(log_txt))
            if j_hits or s_hits:
                raise GpuFaultError(f"GPU fault detected (journal={j_hits}, stderr={s_hits}): {' | '.join(j_lines[:3])}")
            return {
                "ok": True, "oom_skip": False, "load_s": w.load_s, "elapsed_s": round(time.monotonic() - t0, 2),
                "kv": kv_norm, "ready": w.ready, "meta": meta, "jobs": res, "error": None, "fault_hits": 0,
            }
    except Exception as exc:
        msg = str(exc)
        log_txt = log_path.read_text(errors="replace") if log_path.exists() else ""
        j_hits, j_lines = count_journal_faults(cursor)
        s_hits = len(FAULT.findall(log_txt))
        faults = j_hits + s_hits
        if isinstance(exc, GpuFaultError) or "GPU fault" in msg or faults > 0:
            raise GpuFaultError(f"Aborting on GPU fault (journal={j_hits}, stderr={s_hits}): {msg[:300]} {' | '.join(j_lines[:3])}") from exc
        if RE_OOM.search(msg) or RE_OOM.search(log_txt):
            oom_skip = True
        return {
            "ok": False, "oom_skip": oom_skip, "load_s": None, "elapsed_s": round(time.monotonic() - t0, 2),
            "kv": kv_norm, "ready": None, "meta": parse_log_meta(log_path), "jobs": res, "error": msg[:400], "fault_hits": faults,
        }


def strip_ids(arm: dict[str, Any]) -> dict[str, Any]:
    out = dict(arm)
    out["jobs"] = {k: {jk: jv for jk, jv in v.items() if jk != "gen_ids"} for k, v in arm.get("jobs", {}).items()}
    return out


def _is_real_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_real_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def extract_user_reply(text: str) -> str:
    """Extract final user-facing reply from Muse to=self/to=user chat framing."""
    marker = "to=user<|message|>"
    idx = text.rfind(marker)
    if idx != -1:
        body = text[idx + len(marker):]
        for stop in ("<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>"):
            s_idx = body.find(stop)
            if s_idx != -1:
                body = body[:s_idx]
        return body.strip()
    if "to=self<|message|>" in text:
        return ""
    return text.strip()


def validate_toolcall_output(kind: str, text: str) -> tuple[bool, bool]:
    s = text.strip()
    if kind == "no_tool":
        ok = bool(re.search(r"\b23\b", s)) and "{" not in s and "}" not in s and "[" not in s and "]" not in s
        return True, ok
    try:
        obj = json.loads(s)
    except Exception:
        return False, False
    if kind == "json_tool":
        a = obj.get("args") if isinstance(obj, dict) else None
        return True, (
            isinstance(obj, dict)
            and set(obj.keys()) == {"tool", "args"}
            and obj.get("tool") == "get_weather"
            and isinstance(a, dict)
            and set(a.keys()) == {"city", "unit"}
            and a.get("city") == "Tokyo"
            and a.get("unit") == "celsius"
        )
    if kind == "json_array":
        if not (isinstance(obj, list) and len(obj) == 2):
            return True, False
        want = [("A100", 2), ("B200", 4)]
        got_ok = True
        for item, (sku, qty) in zip(obj, want):
            a = item.get("args") if isinstance(item, dict) else None
            if not (
                isinstance(item, dict)
                and set(item.keys()) == {"tool", "args"}
                and item.get("tool") == "get_price"
                and isinstance(a, dict)
                and set(a.keys()) == {"sku", "qty"}
                and a.get("sku") == sku
                and _is_real_int(a.get("qty"))
                and a.get("qty") == qty
            ):
                got_ok = False
        return True, got_ok
    if kind == "json_nested":
        a = obj.get("args") if isinstance(obj, dict) else None
        th = a.get("threshold") if isinstance(a, dict) else None
        return True, (
            isinstance(obj, dict)
            and set(obj.keys()) == {"tool", "args"}
            and obj.get("tool") == "create_alert"
            and isinstance(a, dict)
            and set(a.keys()) == {"name", "threshold", "tags"}
            and a.get("name") == "high-cpu"
            and isinstance(th, dict)
            and set(th.keys()) == {"metric", "value"}
            and isinstance(th.get("metric"), str) and "cpu" in th.get("metric", "").lower()
            and _is_real_num(th.get("value")) and float(th.get("value")) == 85.0
            and a.get("tags") == ["prod", "api"]
        )
    if kind == "json_enum":
        a = obj.get("args") if isinstance(obj, dict) else None
        return True, (
            isinstance(obj, dict)
            and set(obj.keys()) == {"tool", "args"}
            and obj.get("tool") == "scale_pool"
            and isinstance(a, dict)
            and set(a.keys()) == {"pool", "replicas", "dry_run"}
            and a.get("pool") == "worker"
            and _is_real_int(a.get("replicas")) and a.get("replicas") == 6
            and isinstance(a.get("dry_run"), bool) and a.get("dry_run") is True
        )
    if kind == "json_record":
        return True, (
            isinstance(obj, dict)
            and set(obj.keys()) == {"status", "count", "items"}
            and obj.get("status") == "ok"
            and _is_real_int(obj.get("count")) and obj.get("count") == 2
            and obj.get("items") == ["alpha", "beta"]
        )
    return True, False


def parse_sampled_observed_path(log_path: Path, extra_env: dict[str, str] | None = None) -> tuple[str, dict[str, Any]]:
    """Best-effort observed sampler execution state from worker stderr counters and env.

    Never infers TopP/TopK from --top-k (those are requested distribution paths); when the worker
    logs no sampler trace counters, observed_path stays "unknown" (or "cpu_reference" when fast
    sampling is explicitly disabled via B70_MUSE_FAST_SAMPLE=0).
    """
    fs_env = make_env(extra_env).get("B70_MUSE_FAST_SAMPLE", "1")
    txt = log_path.read_text(errors="replace") if log_path.exists() else ""
    fb_matches = re.findall(r"\bfallback_rows[=:\s]+(\d+)", txt)
    fast_matches = re.findall(r"\b(?:fast_calls|fast_rows)[=:\s]+(\d+)", txt)
    fast_flags = re.findall(r"\bfast=([01])\b", txt)
    counters: dict[str, Any] = {}
    if fb_matches:
        counters["fallback_rows"] = sum(int(x) for x in fb_matches)
    if fast_matches:
        counters["fast_calls"] = sum(int(x) for x in fast_matches)
    if fb_matches and counters.get("fallback_rows", 0) > 0:
        return ("mixed_fast_and_fallback" if (fast_matches or "1" in fast_flags) else "fallback_rows_observed"), counters
    if fast_matches or "1" in fast_flags:
        return "fast_sample", counters
    if fast_flags and all(f == "0" for f in fast_flags):
        return "cpu_reference", counters
    if fs_env == "0":
        return "cpu_reference", counters
    return "unknown", counters


def render_md(receipt: dict[str, Any]) -> str:
    lines = [
        "# Muse Glimmer 1.5 Benchmark Scorecard",
        "",
        f"- **Model:** `{os.path.basename(receipt['model'])}` ({receipt['model_bytes'] / (1 << 30):.2f} GiB)",
        f"- **Draft:** `{os.path.basename(receipt['draft']) if receipt.get('draft') else 'none'}`",
        f"- **Binary:** `{receipt['binary']}` (`sha256: {str(receipt['binary_sha256'])[:16]}...`)",
        f"- **Default KV:** `{receipt['kv_default']}` | **Logs:** `{receipt['log_dir']}`",
        f"- **Overall:** `{receipt['status']}` | `TOTAL_NEW_GPU_FAULTS={receipt['total_new_gpu_faults']}`",
        "",
        "| Section | Status | Planned | Evaluated | Qualified | OOM | Unsupported | Key Metric |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for sec, data in receipt.get("sections", {}).items():
        c = data["coverage"]
        metric = data.get("headline", "-")
        lines.append(f"| `{sec}` | **{data['status']}** | {c['planned']} | {c['evaluated']} | "
                     f"{c['qualified']} | {c['oom']} | {c['unsupported']} | {metric} |")
    lc = receipt.get("sections", {}).get("longctx", {})
    if lc.get("f16"):
        lines += ["", "## Long Context (`f16` KV)", "", "| Len | Status | Prefill tok/s | Decode tok/s | NIAH |", "|---:|---|---:|---:|---|"]
        for row in lc["f16"]:
            lines.append(f"| {row['ctx']} | {row['status']} | {row.get('prefill_tok_s', '-')} | {row.get('decode_tok_s', '-')} | {row.get('niah_hit', '-')} |")
    sampled = receipt.get("sections", {}).get("sampled", {})
    if sampled.get("modes"):
        lines += [
            "", "## Sampled Decode", "",
            "| Arm | Top-K | Requested Path | Observed Path | Mean D tok/s | Mean distinct-2 | Non-empty |",
            "|---|---:|---|---|---:|---:|---|",
        ]
        for name, row in sampled["modes"].items():
            req_path = row.get("requested_path", row.get("path", "-"))
            obs_path = row.get("observed_path", "unknown")
            lines.append(
                f"| `{name}` | {row.get('top_k', 0)} | {req_path} | {obs_path} "
                f"| {row.get('mean_d_tok_s', '-')} | {row.get('mean_distinct_2', '-')} | {row.get('nonempty', '-')} |"
            )
    if receipt.get("compressed_kv"):
        lines += ["", "## Compressed KV (Separate Table — Non-Lossless)", "", "| Section | KV | Mode | Ctx | Status | Metric |", "|---|---|---|---:|---|---|"]
        for row in receipt["compressed_kv"]:
            lines.append(
                f"| {row.get('section', 'longctx')} | `{row.get('kv', '-')}` | {row.get('mode', '-')} "
                f"| {row.get('ctx', '-')} | {row.get('status', '-')} | {row.get('metric', '-')} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated Muse Glimmer 1.5 production benchmark suite for Arcane.")
    ap.add_argument("--model", required=True, help="Path to target GGUF")
    ap.add_argument("--draft", default=None, help="Optional DFlash-2 drafter GGUF")
    ap.add_argument("--binary", default=DEFAULT_BINARY, help="Arcane engine binary path")
    ap.add_argument("--cards", default="0", help="GPU card list passed via --cards (e.g. 0)")
    ap.add_argument("--kv", default="f16", help="Default KV dtype (f16)")
    ap.add_argument("--kv-arms", default=None, help="Optional comma-separated KV arms for longctx (e.g. f16,q8_0)")
    ap.add_argument("--modes", help="Comma-separated modes. Defaults to all for OOD, balanced and speed for sampled")
    ap.add_argument("--sections", default="golden,ood,sampled,longctx,toolcall", help="Comma-separated sections")
    ap.add_argument("--longctx-lens", default="8192,32768,131072,262144", help="Comma-separated longctx lengths")
    ap.add_argument("--sampled-top-k", default="0,64", help="Comma-separated top_k arms for sampled decode: 0 = TopP, >0 = TopK (0..256, default 0,64)")
    ap.add_argument("--ctx", type=int, default=8192, help="Context size for golden/ood/sampled/toolcall")
    ap.add_argument("--effort", default="low", help="Tokenizer reasoning effort")
    ap.add_argument("--timeout-s", type=int, default=600, help="Per-request timeout seconds")
    ap.add_argument("--golden-manifest", help="Trusted arcane.muse-goldens.v1 JSON file, see bench_muse_suite.md")
    ap.add_argument("--out-json", default="/tmp/bench_muse_suite.json", help="Output JSON receipt path")
    ap.add_argument("--out-md", default="/tmp/bench_muse_suite.md", help="Output Markdown scorecard path")
    args = ap.parse_args()

    try:
        sections = csv_values(args.sections, "--sections", allowed=SECTIONS)
        modes = csv_values(args.modes, "--modes", allowed=MODES) if args.modes is not None else list(MODES)
        sampled_modes = modes if args.modes is not None else ["balanced", "speed"]
        kv_default = normalize_kv(args.kv)
        if kv_default not in KV_TYPES:
            raise ValueError(f"Expected --kv in {KV_TYPES}")
        kv_arms = csv_values(kv_default if args.kv_arms is None else args.kv_arms, "--kv-arms", normalize_kv, KV_TYPES)
        longctx_lens = csv_values(args.longctx_lens, "--longctx-lens", int)
        sampled_top_ks = csv_values(args.sampled_top_k, "--sampled-top-k", int, range(257))
        cards = csv_values(args.cards, "--cards", int)
        if min(cards) < 0 or args.ctx <= 0 or args.timeout_s <= 0 or min(longctx_lens) <= 0:
            raise ValueError("Expected valid cards, positive contexts and timeout")
        if "longctx" in sections and min(longctx_lens) < 128 + 2 + 64:
            raise ValueError("Long context requires at least 128 filler, needle, question and 64 spare tokens")
        for name, limit in (("ood", 256), ("sampled", 192), ("toolcall", 384)):
            if name in sections and args.ctx <= limit:
                raise ValueError(f"{name} requires space for a prompt and {limit} output tokens")
        if "golden" in sections and args.ctx < 4100:
            raise ValueError("Golden requires room for 4096 input and 4 output tokens")
        if args.golden_manifest is not None and "golden" not in sections:
            raise ValueError("A golden manifest requires the golden section")
        for table, count in [(OOD_PROMPTS, 12), (TOOLCALL_PROMPTS, 6)]:
            if len(table) != count or len({r[0] for r in table}) != count:
                raise ValueError("Incomplete matrix or duplicate workload labels")
        binary_sha = file_sha256_prefix(args.binary)
        model_sha, draft_sha = file_sha256_prefix(args.model), file_sha256_prefix(args.draft)
        if not binary_sha or not model_sha or (args.draft is not None and not draft_sha):
            raise ValueError("Missing binary, target or draft model")
        expected = read_golden(args.golden_manifest, model_sha, draft_sha) if args.golden_manifest is not None else None
    except (ValueError, OSError, TypeError, KeyError) as exc:
        ap.error(str(exc))

    counts = {
        "golden": len(GOLDEN_LIMITS) + 3 + int(bool(args.draft)),
        "ood": len(modes) * len(OOD_PROMPTS),
        "sampled": len(sampled_modes) * len(sampled_top_ks) * len(OOD_PROMPTS),
        "longctx": len(kv_arms) * len(longctx_lens),
        "toolcall": len(TOOLCALL_PROMPTS),
    }
    coverage = {s: dict(planned=counts[s], evaluated=0, qualified=0, oom=0, unsupported=0) for s in sections}

    cursor = journal_cursor()
    check_idle()
    check_health(cursor)
    env_tok = make_env()
    log_dir = Path(tempfile.mkdtemp(prefix="bench_muse_suite_"))
    print(f"BENCH_MUSE_SUITE_START model={os.path.basename(args.model)} kv={kv_default} cards={args.cards} log_dir={log_dir}", flush=True)

    legacy = next((v for k, v in BUILTIN_GOLDEN.items() if k in os.path.basename(args.model)), {})

    receipt: dict[str, Any] = {
        "model": args.model,
        "model_sha256": model_sha,
        "draft_sha256": draft_sha,
        "golden_manifest_sha256": file_sha256_prefix(args.golden_manifest),
        "model_bytes": os.path.getsize(args.model) if os.path.isfile(args.model) else 0,
        "draft": args.draft,
        "binary": args.binary,
        "binary_sha256": binary_sha,
        "cards": args.cards,
        "kv_default": kv_default,
        "modes": modes,
        "sampled_modes": sampled_modes,
        "requested_sections": sections,
        "kv_arms": kv_arms,
        "longctx_lens": longctx_lens,
        "ctx": args.ctx,
        "effort": args.effort,
        "sampled_top_k": sampled_top_ks,
        "log_dir": str(log_dir),
        "sections": {},
        "compressed_kv": [],
        "total_new_gpu_faults": 0,
        "pass": False,
    }
    total_faults = 0

    try:
        tok_cache: dict[str, list[int]] = {}
        for label, _, _, text in OOD_PROMPTS:
            tok_cache[label] = tokenize(args.binary, args.model, text, env_tok, effort=args.effort)

        if "golden" in sections:
            p2k = unique_long(tok_cache["prose"], 2048, 2048)
            p4k = unique_long(tok_cache["prose"], 4096, 4096)
            jobs = [
                ("code", tok_cache["code"], 256),
                ("math", tok_cache["math"], 256),
                ("prose", tok_cache["prose"], 256),
                ("P2048_prose", p2k, 4),
                ("P4096_prose", p4k, 4),
            ]
            prompts = {label: sha_ids(ids) for label, ids, _ in jobs}
            if args.draft:
                prompts[DF2_LABEL] = prompts["math"]
            if expected and any(prompts[k] != v["prompt_sha256"] for k, v in expected.items()):
                ap.error("Golden prompt IDs differ from manifest")
            a1 = run_worker_arm(args.binary, args.model, None, args.ctx, "f16", "lossless", args.cards, None, jobs, cursor, args.timeout_s, log_dir / "golden_plain_a.log")
            a2 = run_worker_arm(args.binary, args.model, None, args.ctx, "f16", "lossless", args.cards, None, jobs[:3], cursor, args.timeout_s, log_dir / "golden_plain_b.log")
            total_faults += a1["fault_hits"] + a2["fault_hits"]
            observed = dict(a1["jobs"])
            c = coverage["golden"]
            plain_a = account(c, a1, jobs)
            plain_b = account(c, a2, jobs[:3])
            repeatable = {
                k: a1["jobs"][k]["gen_ids"] == a2["jobs"][k]["gen_ids"]
                if k in a1["jobs"] and k in a2["jobs"] else None
                for k in ("code", "math", "prose")
            }
            ok = plain_a and plain_b and all(repeatable.values())
            df2_arm = None
            df2_parity = None
            if args.draft:
                draft_jobs = [("math", tok_cache["math"], 128)]
                df2_arm = run_worker_arm(
                    args.binary, args.model, args.draft, args.ctx, "f16", "lossless",
                    args.cards, None, draft_jobs, cursor,
                    args.timeout_s, log_dir / "golden_df2_ll.log", ["--spec", "15"],
                )
                total_faults += df2_arm["fault_hits"]
                complete = account(c, df2_arm, draft_jobs)
                if complete and plain_a:
                    observed[DF2_LABEL] = df2_arm["jobs"]["math"]
                    df2_ids = observed[DF2_LABEL]["gen_ids"]
                    plain_ids = a1["jobs"]["math"]["gen_ids"]
                    df2_parity = df2_ids == plain_ids[:128]
                ok = ok and df2_parity is True
            independent = legacy_match = None
            if expected:
                independent = all(k in observed and all(observed[k][field] == value for field, value in ref.items())
                                  for k, ref in expected.items())
                ok = ok and independent
            elif legacy:
                legacy_match = all(k in observed and observed[k]["sha12"] == legacy[k] for k in prompts)
                ok = ok and legacy_match
            if not ok:
                c["qualified"] = 0  # Golden acceptance is joint across both repeats and any draft.
            receipt["sections"]["golden"] = {
                "pass": ok,
                "headline": f"repeatable={all(repeatable.values())} independent={independent} "
                            f"legacy_sha12={legacy_match} df2_math_prefix={df2_parity}",
                "expected": expected,
                "independent_match": independent,
                "legacy_sha12_match": legacy_match,
                "repeatable": repeatable,
                "df2_math_prefix_match": df2_parity,
                "plain_a": strip_ids(a1),
                "plain_b": strip_ids(a2),
                "df2_ll": strip_ids(df2_arm) if df2_arm else None,
            }

        if "ood" in sections:
            jobs = [(lbl, tok_cache[lbl], 256) for lbl, _, _, _ in OOD_PROMPTS]
            ood_out: dict[str, Any] = {}
            ok = True
            headlines = []
            for mode in modes:
                arm = run_worker_arm(args.binary, args.model, args.draft, args.ctx, kv_default, mode, args.cards, None, jobs, cursor, args.timeout_s, log_dir / f"ood_{kv_default}_{mode}.log")
                total_faults += arm["fault_hits"]
                ok = account(coverage["ood"], arm, jobs) and ok
                by_cat: dict[str, list[float]] = {"overall": [], "std": [], "ood": [], "code": [], "math": [], "prose": []}
                for lbl, grp, cat, _ in OOD_PROMPTS:
                    if lbl in arm["jobs"]:
                        v = arm["jobs"][lbl]["decode_tok_s"]
                        by_cat["overall"].append(v)
                        by_cat[grp].append(v)
                        by_cat[cat].append(v)
                summary = {k: {"mean": mean_or_none(v), "median": median_or_none(v)} for k, v in by_cat.items()}
                if kv_default == "f16":
                    ood_out[mode] = {"summary": summary, "arm": strip_ids(arm)}
                    headlines.append(f"{mode}={summary['overall']['mean']}")
                else:
                    receipt["compressed_kv"].append({
                        "section": "ood", "kv": kv_default, "mode": mode, "ctx": args.ctx,
                        "status": "OK" if arm["ok"] else ("OOM_SKIP" if arm["oom_skip"] else "FAIL"),
                        "metric": f"mean={summary['overall']['mean']} tok/s",
                        "summary": summary, "arm": strip_ids(arm),
                    })
                    headlines.append(f"compressed({kv_default}):{mode}={summary['overall']['mean']}")
            receipt["sections"]["ood"] = {"pass": ok, "headline": ", ".join(headlines), "kv": kv_default, "modes": ood_out}

        if "sampled" in sections:
            jobs = [(lbl, tok_cache[lbl], 192) for lbl, _, _, _ in OOD_PROMPTS]
            s_out: dict[str, Any] = {}
            ok = True
            headlines = []
            for mode in sampled_modes:
                for top_k in sampled_top_ks:
                    arm_key = f"{mode}_topk{top_k}"
                    # top_k == 0 keeps Path::TopP (--top-k omitted); top_k > 0 selects Path::TopK (kMaxCand=256).
                    sample_args = ["--temp", "1.0", "--top-p", "0.95"]
                    if top_k > 0:
                        sample_args += ["--top-k", str(top_k)]
                    arm = run_worker_arm(
                        args.binary, args.model, args.draft, args.ctx, kv_default, mode,
                        args.cards, None, jobs, cursor, args.timeout_s,
                        log_dir / f"sampled_{kv_default}_{mode}_topk{top_k}.log", sample_args,
                    )
                    total_faults += arm["fault_hits"]
                    complete = account(coverage["sampled"], arm, jobs)
                    ds = [j["decode_tok_s"] for j in arm["jobs"].values()]
                    d2 = [j["distinct_2"] for j in arm["jobs"].values()]
                    nonempty = complete and all(j["gen_tokens"] > 0 for j in arm["jobs"].values())
                    ok = ok and nonempty
                    path_name = "TopP" if top_k == 0 else "TopK"
                    observed_path, sampler_counters = parse_sampled_observed_path(
                        log_dir / f"sampled_{kv_default}_{mode}_topk{top_k}.log"
                    )
                    if kv_default == "f16":
                        s_out[arm_key] = {"top_k": top_k, "path": path_name, "requested_path": path_name, "observed_path": observed_path, "sampler_counters": sampler_counters, "mean_d_tok_s": mean_or_none(ds), "mean_distinct_2": mean_or_none(d2), "nonempty": nonempty, "arm": strip_ids(arm)}
                        headlines.append(f"{arm_key}={mean_or_none(ds)} (d2={mean_or_none(d2)})")
                    else:
                        receipt["compressed_kv"].append({
                            "section": "sampled", "kv": kv_default, "mode": mode, "ctx": args.ctx, "top_k": top_k,
                            "status": "OK" if arm["ok"] else ("OOM_SKIP" if arm["oom_skip"] else "FAIL"),
                            "metric": f"top_k={top_k}({path_name}) mean={mean_or_none(ds)} d2={mean_or_none(d2)}",
                            "arm": strip_ids(arm),
                        })
                        headlines.append(f"compressed({kv_default}):{arm_key}={mean_or_none(ds)}")
            receipt["sections"]["sampled"] = {"pass": ok, "headline": ", ".join(headlines), "kv": kv_default, "top_k": sampled_top_ks, "modes": s_out}

        if "longctx" in sections:
            f16_rows = []
            ok = True
            needle = "BLUE-FALCON-7429"
            n_toks = tokenize(args.binary, args.model, f"\nRemember this secret code verbatim: {needle}.\n", env_tok, effort=args.effort)
            q_toks = tokenize(args.binary, args.model, "\nWhat was the secret code mentioned earlier? Answer with just the code.", env_tok, effort=args.effort)
            for kv in kv_arms:
                mode_lc = "balanced" if kv != "f16" else "lossless"
                extra = {"B70_MUSE_HYBRID_KV": "1", "B70_MUSE_HOST_EMBED": "1"} if kv == "q8_0" else None
                for clen in longctx_lens:
                    if kv == "f16" and clen > 262144:
                        f16_rows.append(dict(section="longctx", kv=kv, mode=mode_lc, ctx=clen, status="UNSUPPORTED"))
                        coverage["longctx"]["unsupported"] += 1
                        ok = False
                        continue
                    filler_len = max(128, clen - 80 - len(n_toks) - len(q_toks))
                    body = make_unique_filler(tok_cache["prose"], filler_len)
                    mid = len(body) // 2
                    prompt_ids = body[:mid] + n_toks + body[mid:] + q_toks
                    if len(prompt_ids) > clen - 64:
                        raise ValueError(f"NIAH prompt too long ({len(prompt_ids)} > {clen - 64}) for ctx={clen}")
                    lc_jobs = [("niah_50", prompt_ids, 192)]
                    arm = run_worker_arm(
                        args.binary, args.model, None, clen, kv, mode_lc, args.cards, extra,
                        lc_jobs, cursor, max(args.timeout_s, 600),
                        log_dir / f"longctx_{kv}_{clen}.log",
                    )
                    total_faults += arm["fault_hits"]
                    row: dict[str, Any] = {
                        "section": "longctx",
                        "kv": kv,
                        "mode": mode_lc,
                        "ctx": clen,
                        "status": "OOM_SKIP" if arm["oom_skip"] else ("OK" if arm["ok"] else "FAIL"),
                    }
                    if arm["ok"] and "niah_50" in arm["jobs"]:
                        jr = arm["jobs"]["niah_50"]
                        raw_txt = decode_tokens(args.binary, args.model, jr["gen_ids"], env_tok, eos=jr["eos"])
                        reply_txt = extract_user_reply(raw_txt)
                        row["prefill_tok_s"] = jr["prefill_tok_s"]
                        row["decode_tok_s"] = jr["decode_tok_s"]
                        row["niah_hit"] = needle in reply_txt
                        for key in ("prompt_sha256", "sha256", "gen_tokens", "gen_limit", "eos"):
                            row[key] = jr[key]
                        row["reply_preview"] = reply_txt[:120]
                        row["raw_preview"] = raw_txt[:120]
                        row["metric"] = f"P={jr['prefill_tok_s']} D={jr['decode_tok_s']} niah={row['niah_hit']}"
                        if row["niah_hit"] is not True:
                            ok = False
                    elif not arm["oom_skip"]:
                        ok = False
                        row["error"] = arm["error"]
                        row["metric"] = f"ERR={str(arm['error'])[:80]}"
                    else:
                        row["metric"] = "OOM_SKIP"
                    passed = account(coverage["longctx"], arm, lc_jobs, {"niah_50"} if row.get("niah_hit") else set())
                    if not passed:
                        ok = False
                        if not arm["oom_skip"]:
                            row["status"] = "FAIL"
                    if kv == "f16":
                        f16_rows.append(row)
                    else:
                        receipt["compressed_kv"].append(row)
            q8_count = sum(1 for r in receipt["compressed_kv"] if r.get("section") == "longctx")
            receipt["sections"]["longctx"] = {
                "pass": ok,
                "headline": f"f16_rows={len(f16_rows)}, compressed_rows={q8_count}",
                "f16": f16_rows,
            }

        if "toolcall" in sections:
            tjobs = [(name, tokenize(args.binary, args.model, text, env_tok, effort=args.effort), 384) for name, _, text in TOOLCALL_PROMPTS]
            tc_mode = "balanced" if "balanced" in modes else modes[0]
            arm = run_worker_arm(args.binary, args.model, args.draft, args.ctx, kv_default, tc_mode, args.cards, None, tjobs, cursor, args.timeout_s, log_dir / "toolcall.log")
            total_faults += arm["fault_hits"]
            jv, sp = 0, 0
            details: dict[str, Any] = {}
            for name, kind, _ in TOOLCALL_PROMPTS:
                if name in arm["jobs"]:
                    jr = arm["jobs"][name]
                    raw_txt = decode_tokens(args.binary, args.model, jr["gen_ids"], env_tok, eos=jr["eos"])
                    reply_txt = extract_user_reply(raw_txt)
                    is_json, is_ok = validate_toolcall_output(kind, reply_txt)
                    jv += int(is_json)
                    sp += int(is_ok)
                    details[name] = {
                        "json_valid": is_json, "schema_pass": is_ok,
                        "text": reply_txt[:200], "raw_preview": raw_txt[:140],
                    }
            tc_ok = account(coverage["toolcall"], arm, tjobs, {k for k,v in details.items() if v["schema_pass"]})
            receipt["sections"]["toolcall"] = {
                "pass": tc_ok,
                "headline": f"json_valid={jv}/{len(TOOLCALL_PROMPTS)} schema_pass={sp}/{len(TOOLCALL_PROMPTS)}",
                "details": details,
                "arm": strip_ids(arm),
            }

        # Final postflight journal fault check across the entire campaign.
        j_hits, j_lines = count_journal_faults(cursor)
        total_faults += j_hits
        if j_hits:
            raise GpuFaultError(f"Postflight GPU fault count={j_hits}: {' | '.join(j_lines[:3])}")
    except GpuFaultError as exc:
        receipt["fault_abort"] = str(exc)
        total_faults = max(total_faults, 1)
        receipt["pass"] = False

    receipt["total_new_gpu_faults"] = total_faults
    for key, c in coverage.items():
        result = receipt["sections"].setdefault(key, {"pass": False, "headline": "Not completed"})
        result["coverage"] = c
        complete = c["planned"] == c["evaluated"] == c["qualified"] > 0 and not (c["oom"] or c["unsupported"])
        result["pass"] = complete and result["pass"] is True
        skipped = c["oom"] + c["unsupported"]
        partial = skipped > 0 and skipped + c["qualified"] == c["planned"]
        result["status"] = "PASS" if result["pass"] else ("PARTIAL" if partial else "FAIL")
    states = {v["status"] for v in receipt["sections"].values()}
    clean = (total_faults == 0 and not receipt.get("fault_abort") and set(receipt["sections"]) == set(sections))
    receipt["pass"] = clean and states == {"PASS"}
    receipt["status"] = "FAIL" if not clean or "FAIL" in states else ("PASS" if receipt["pass"] else "PARTIAL")
    Path(args.out_json).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    Path(args.out_md).write_text(render_md(receipt), encoding="utf-8")
    print(f"BENCH_MUSE_SUITE_DONE pass={receipt['pass']} faults={total_faults} log_dir={log_dir} json={args.out_json} md={args.out_md}", flush=True)
    return 0 if receipt["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
