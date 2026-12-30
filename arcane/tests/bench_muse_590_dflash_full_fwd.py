#!/usr/bin/env python3
"""Issue #590 Track 1C — live Card-0 ABBA harness for Muse DFlash-2 full-forward geometry.

Compares `B70_MUSE_DFLASH_FULL_FORWARD=0` (legacy short block: backbone + verify on `verify_cap + 1` rows)
against `B70_MUSE_DFLASH_FULL_FORWARD=1` (full trained 16-row backbone forward with a shorter verify prefix)
on a FRESH `--serve` process per run (Card 0 by default; never reuses KV or process state across arms).

Scope (`#590` audit): **full-backbone / short-selector** geometry. With `FULL_FORWARD=1`, the 5-layer
DFlash-2 backbone runs on all 16 trained rows (`row_limit = min(16, buf_max_rows, max_new, remaining_ctx)`,
non-binding for `--max-new 64` and multi-K prompts), while LM head + proposal selector run on `verify_cap`
rows. Proposed tokens are still target-verified losslessly; in `--mode lossless --kv f16`, greedy output matches the target-only oracle 100%, while `--mode speed --kv q8_0` enforces within-arm repeatability and logs oracle/cross-arm parity transparently.

Engine CLI facts verified read-only against this repository's sources:
  * `arcane/tools/b70_engine.cpp:3666-3669`: Muse rejects CLI `--spec 0` (`--spec` requires `--draft` and
    depth 1..15). Target-only greedy (`spec 0`) is therefore expressed on the wire/CLI as NO `--draft`,
    NO `--spec`, and `--mtp 0`, with explicit greedy sampling flags `--temp 0 --top-k 1`
    (`sampler_params.hpp:40`: `is_greedy()` is `temperature <= 0.0f`).
  * `arcane/tools/b70_engine.cpp:3112`: `--serve` calls `eng.set_spec_stats(true)` unconditionally and
    b70_engine has NO `--spec-stats` CLI flag (passing it fails with `ERROR: unknown option`). So we pass
    `--draft <dflash> --spec <verify_cap>` under `--serve` and get per-request spec-stats telemetry.
  * `arcane/src/models/muse_glimmer_graph.hpp:3394-3395`: startup stderr banner (printed only when the flag
    is on and a draft is loaded):
      `[Muse] DFlash-2 full-forward geometry: on (B70_MUSE_DFLASH_FULL_FORWARD=1, block=16 rows)`
    (`max_rows = 16` in `muse_df2_validate.hpp:19`). Required for `FULL_FORWARD=1`, forbidden for `0`.
  * `arcane/src/models/muse_glimmer_graph.hpp:3686-3703`: after `@@DONE`, `finish_request()` prints
      `[Muse] DFlash-2 steps=S guessed=G kept=K prefix=P1,P2,...`
    (plus optional `tree_steps=...` / `bypass=...` fields) and resets `stats_`. A synchronous `R` barrier
    after `@@DONE` (before reading the stderr byte slice) is therefore mandatory to avoid a race.
  * Wire token counts: `F` returns `pending_tok` (first predicted token); `G2 N` prints `pending_tok` as
    the first `@@TOK` and then emits tokens from decode steps until `gen_n == N`. As in
    `bench_muse_682_roles_slm.py`, `n_emitted = len(gen_ids)` (`@@TOK` count == `@@DONE` count) and
    `n_decoded = max(0, n_emitted - 1)` counts tokens after that first prefilled pending token; both are
    reported explicitly. Wall metrics use engine `@@DONE` decode ms:
      `ms_per_step = decode_ms / steps`, `ms_per_tok = decode_ms / n_decoded`, `tok_s = n_decoded * 1000 / decode_ms`,
      `accepted_per_step = kept / steps`, `committed_per_step = (kept + steps) / steps`,
      `accept_rate = kept / guessed`.
  * `[B70_PROF]` (`arcane/include/runtime/device.hpp:318-380`, `prof_timeline.hpp:199-290`, and
    `ProfScope::span` in `muse_glimmer_graph.hpp:1860-1869` -> `add_sync_pair` into `ProfAccum.rows`):
      headline: `\n[B70_PROF:muse_decode] steps=N tokens=T (.. tok/step) | wall=X.XXX ms/step (.. ms/tok) | gpu_span=.. | gpu_busy=..`
      bucket:   `[B70_PROF:muse_decode] df2_draft                  X.XXX    Y.YYY  ZZ.ZZ% ...` (ms/step, ms/tok)
      spans:    `[B70_PROF:muse_decode:spans] <name> X.XXX Y.YYY ...` (parsed as fallback for `df2_draft`)
    `B70_PROF=1` adds barriers, so it runs ONLY in a dedicated pass and never contaminates `B70_PROF=0`
    ABBA wall-clock medians/means.

Live example (GPU, Card 0):
  python3 -B arcane/tests/bench_muse_590_dflash_full_fwd.py \
      --engine arcane/build/b70_engine --out-json results/muse-590.json --out-md results/muse-590.md

CPU-only offline self-test (zero GPU, zero subprocess, zero journalctl, zero model files):
  python3 -B arcane/tests/bench_muse_590_dflash_full_fwd.py --self-test
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from typing import Any, Callable, Sequence
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import bench_wave_p0_cancel_live as p0  # noqa: E402  (pure helpers + RawServeClient + FaultJournal; no GPU on import)

ARCANE_DIR = TESTS_DIR.parent
REPO_ROOT = ARCANE_DIR.parent

SCHEMA = "muse-590-dflash-full-fwd-v1"
ISSUE_REF = "#590"
FULL_FORWARD_BANNER_TEXT = (
    "[Muse] DFlash-2 full-forward geometry: on (B70_MUSE_DFLASH_FULL_FORWARD=1, block=16 rows)"
)
DF2_BACKBONE_LAYERS = 5
DF2_MAX_ROWS = 16

DEFAULT_BINARY = "arcane/build/b70_engine"
DEFAULT_MODEL_REL = (
    ".local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/"
    "Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf"
)
DEFAULT_DRAFT_REL = (
    ".local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/"
    "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
)
DEFAULT_OUT_JSON = "results/muse-590-dflash-full-fwd.json"
DEFAULT_OUT_MD = "results/muse-590-dflash-full-fwd.md"
DEFAULT_LOG_DIR = "/tmp/muse590_live"

DEFAULT_CTXS = (8192, 16384, 65536, 131072)
DEFAULT_VERIFY_CAPS = (3, 5, 7)
DEFAULT_INCLUDE_TREE_SPOT = "8192,65536"
DEFAULT_INCLUDE_LOSSLESS_PARITY = "8192,16384,65536"
DEFAULT_ABBA_REPS = 4
DEFAULT_MAX_NEW = 64

# Regexes anchored to exact C++ fprintf formats.
RE_FF_BANNER = re.compile(
    r"\[Muse\] DFlash-2 full-forward geometry: on \(B70_MUSE_DFLASH_FULL_FORWARD=1, block=(\d+) rows\)"
)
RE_DF2_LINE = re.compile(
    r"\[Muse\] DFlash-2 steps=(\d+) guessed=(\d+) kept=(\d+) prefix=([0-9]+(?:,[0-9]+)*)([^\n]*)"
)
RE_PROF_HDR = re.compile(
    r"^\[B70_PROF:([^\]:]+)\] steps=(\d+) tokens=(\d+) .*?"
    r"wall=([0-9]+(?:\.[0-9]+)?) ms/step .*?"
    r"gpu_span=([0-9]+(?:\.[0-9]+)?) ms/step .*?"
    r"gpu_busy=([0-9]+(?:\.[0-9]+)?) ms/step"
)
RE_PROF_BUCKET_ROW = re.compile(
    r"^\[B70_PROF:([^\]:]+)\] (\S+)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)%"
)
RE_PROF_SPAN_ROW = re.compile(
    r"^\[B70_PROF:([^\]:]+):spans\] (\S+)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)"
)

# Ambient Muse/runtime switches stripped before applying each run's explicit overrides.
ENV_STRIP_BASE = (
    "B70_MUSE_DFLASH_FULL_FORWARD", "B70_MUSE_DDTREE", "B70_MUSE_DDTREE_NODES", "B70_MUSE_DDTREE_CUT",
    "B70_MUSE_DDTREE_TEMP", "B70_MUSE_DDTREE_FILL", "B70_MUSE_DDTREE_GRAFT", "B70_MUSE_PL_BYPASS",
    "B70_MUSE_PL_BYPASS_ENTER", "B70_MUSE_PL_BYPASS_STAY", "B70_PROF", "B70_MUSE_DEPTH_ADAPT",
    "B70_MUSE_ADAPT", "B70_MUSE_BAL_SPEC", "B70_MUSE_SPEED_SPEC", "B70_MUSE_STEPK_CALIB",
    "B70_MUSE_LL_ADAPT", "B70_MUSE_WIDE_TREE", "B70_MUSE_WIDE_ADAPT", "B70_MUSE_GLOBAL_KV_FP4",
    "B70_MUSE_GLOBAL_KV_FP4_FMT", "B70_MUSE_GQA16_Q8_SLM_V2", "B70_MUSE_GQA16_M1_FAST",
    "B70_MUSE_GQA16_Q8_SLM", "B70_MUSE_GQA16_Q8_SLM_TWG", "B70_MUSE_GQA16_Q8_S8_V2",
    "B70_MUSE_Q8_KV_S8_DPAS", "B70_MUSE_GQA16_XMX", "B70_MUSE_GQA16_XMX_Q8",
    "B70_GQA_SPLITK", "B70_MUSE_BAL_M16", "B70_MUSE_HYBRID_KV",
)

_HOME_PATH_RE = re.compile(r"/home/[^/\s`'\")]+")

# Default-OFF recommendation thresholds (preregistered here and reported in JSON/MD).
GATE_MIN_CELL_TOK_S_DELTA_PCT = 1.0
GATE_MEDIAN_TOK_S_DELTA_PCT = 3.0


class CampaignAbort(RuntimeError):
    """Fatal fail-closed campaign condition (GPU fault, parity mismatch, banner/telemetry contract break)."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finite_pos(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and v > 0


def _mean(vals: Sequence[float]) -> float | None:
    clean = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return round(statistics.mean(clean), 6) if clean else None


def _median(vals: Sequence[float]) -> float | None:
    clean = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return round(statistics.median(clean), 6) if clean else None


def delta_pct(v0: float | None, v1: float | None) -> float | None:
    """Signed percent change `(v1 - v0) / v0 * 100`; None when either side is missing or v0 <= 0."""
    if v0 is None or v1 is None or not math.isfinite(v0) or not math.isfinite(v1) or v0 <= 0:
        return None
    return round((v1 - v0) * 100.0 / v0, 4)


# --------------------------------------------------------------------------------------------------
# Pure CLI / context / ABBA / environment helpers
# --------------------------------------------------------------------------------------------------
def parse_int_list(raw: str, *, name: str, min_val: int, max_val: int, allow_empty: bool = False) -> list[int]:
    text = (raw or "").strip()
    if not text:
        if allow_empty:
            return []
        raise ValueError(f"{name} must be non-empty comma-separated integers")
    out: list[int] = []
    for part in text.split(","):
        p = part.strip()
        if not p or not re.fullmatch(r"\d+", p):
            raise ValueError(f"{name} entry {part!r} is not a positive integer")
        v = int(p)
        if v < min_val or v > max_val:
            raise ValueError(f"{name} entry {v} outside [{min_val}, {max_val}]")
        if v not in out:
            out.append(v)
    return sorted(out)


def abba_sequence(n_runs: int = DEFAULT_ABBA_REPS) -> list[int]:
    """Return `n_runs` balanced ABBA schedule of `full_forward` flags (`4` -> `[0, 1, 1, 0]`).

    `n_runs` is the total number of runs per ABBA cell (multiple of 4 so each arm has `n_runs/2` runs).
    """
    n = int(n_runs)
    if n <= 0 or n % 4 != 0:
        raise ValueError(f"--abba-reps must be a positive multiple of 4 (got {n_runs})")
    return [0, 1, 1, 0] * (n // 4)


def ctx_for_prompt(p_len: int, max_new: int = DEFAULT_MAX_NEW) -> int:
    """KV context capacity with generous headroom above prompt + max_new tokens."""
    p = int(p_len)
    return max(p + max(4096, p // 16), p + int(max_new) + 64)


def build_serve_cmd(
    binary: Path | str,
    model: Path | str,
    *,
    card: int = 0,
    ctx: int,
    kv: str = "q8_0",
    mode: str = "speed",
    draft: Path | str | None = None,
    spec: int | None = None,
) -> list[str]:
    """Build fresh `--serve` command honoring Muse CLI rules (no literal `--spec 0`, no `--spec-stats`).

    Target-only greedy (`draft is None`) = no `--draft`, no `--spec`, `--mtp 0`, `--temp 0 --top-k 1`.
    Drafted runs = `--draft <dflash> --spec <verify_cap> --temp 0 --top-k 1` (`--serve` enables spec stats).
    """
    cmd = [
        str(binary), "--model", str(model), "--card", str(int(card)), "--ctx", str(int(ctx)),
        "--kv", str(kv), "--mode", str(mode), "--temp", "0", "--top-k", "1",
    ]
    if draft is not None:
        if spec is None or int(spec) < 1:
            raise ValueError("drafted run requires --spec >= 1 (Muse allows 1..15)")
        cmd += ["--draft", str(draft), "--spec", str(int(spec))]
    else:
        # Muse CLI rejects `--spec 0` (b70_engine.cpp:3666-3669); target-only greedy is `--mtp 0` w/o draft/spec.
        cmd += ["--mtp", "0"]
    cmd.append("--serve")
    return cmd


def build_muse_env(
    full_forward: int,
    *,
    ddtree: str | None = "0",
    pl_bypass: str = "0",
    prof: bool = False,
    kv: str = "q8_0",
) -> dict[str, str]:
    """Child environment with ambient Muse switches stripped and explicit arm switches applied.

    `ddtree=None` leaves `B70_MUSE_DDTREE` UNSET in the child env (for default tree-mode spot checks).
    """
    env = {k: v for k, v in os.environ.items() if k not in ENV_STRIP_BASE}
    overrides: dict[str, str | None] = {
        "B70_MUSE_DFLASH_FULL_FORWARD": "1" if int(full_forward) == 1 else "0",
        "B70_MUSE_DDTREE": ddtree,
        "B70_MUSE_PL_BYPASS": str(pl_bypass),
        "B70_PROF": "1" if prof else "0",
        "B70_MUSE_GLOBAL_KV_FP4": "0",
        "B70_MUSE_HOST_EMBED": "1",
        "B70_MUSE_FAST_LOAD": "1",
    }
    if kv == "q8_0":
        overrides["B70_MUSE_HYBRID_KV"] = "1"
    for k, v in overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    return env


def mirror_forward_geometry(full_forward: bool, want_draft: int, max_new: int, remaining_ctx: int) -> dict[str, int]:
    """Pure Python mirror of `plan_dflash_forward_geometry` (documentation metadata, not a gate)."""
    row_limit = min(DF2_MAX_ROWS, int(max_new), int(remaining_ctx))
    if int(want_draft) <= 0 or row_limit < 2:
        return {"verify_cap": 0, "forward_rows": 0, "unused_tail": 0}
    vcap = min(int(want_draft), row_limit - 1, 15)
    fwd = row_limit if full_forward else (vcap + 1)
    return {"verify_cap": vcap, "forward_rows": fwd, "unused_tail": fwd - (vcap + 1)}


# --------------------------------------------------------------------------------------------------
# Stderr telemetry parsers, banner gates and greedy parity
# --------------------------------------------------------------------------------------------------
def parse_df2_line(line: str) -> dict[str, Any] | None:
    """Parse one `[Muse] DFlash-2 steps=... guessed=... kept=... prefix=...` line (extra fields allowed).

    Raises ValueError on a malformed DFlash-2 summary line (fail closed); returns None on unrelated lines.
    """
    s = line or ""
    m = RE_DF2_LINE.search(s)
    if m:
        return {
            "steps": int(m.group(1)),
            "guessed": int(m.group(2)),
            "kept": int(m.group(3)),
            "prefix": [int(x) for x in m.group(4).split(",") if x],
            "extra": m.group(5).strip(),
            "line": s.strip(),
        }
    if "[Muse] DFlash-2 steps=" in s:
        raise ValueError(f"malformed DFlash-2 telemetry line: {s.strip()!r}")
    return None


def parse_df2_records(text: str) -> list[dict[str, Any]]:
    return [r for r in (parse_df2_line(ln) for ln in (text or "").splitlines()) if r is not None]


def require_df2_record(text: str) -> dict[str, Any]:
    recs = parse_df2_records(text)
    if not recs:
        raise ValueError("missing required `[Muse] DFlash-2 steps=...` telemetry in stderr slice")
    # finish_request() resets stats_ per request; last record is the just-completed request.
    return recs[-1]


def verify_full_forward_banner(stderr_text: str, full_forward: int) -> list[str]:
    """Fail-closed startup banner gate. Returns list of error strings (empty == pass)."""
    errors: list[str] = []
    text = stderr_text or ""
    matches = list(RE_FF_BANNER.finditer(text))
    # Also reject a line that mentions the banner prefix but is malformed.
    banner_lines = [ln for ln in text.splitlines() if "DFlash-2 full-forward geometry:" in ln]
    if banner_lines and not matches:
        errors.append(f"malformed full-forward banner line(s): {banner_lines[:2]}")
    for m in matches:
        if int(m.group(1)) != DF2_MAX_ROWS:
            errors.append(f"unexpected full-forward block rows {m.group(1)} (expected {DF2_MAX_ROWS})")
    if int(full_forward) == 1 and not matches:
        errors.append(f"missing required banner for FULL_FORWARD=1: {FULL_FORWARD_BANNER_TEXT}")
    if int(full_forward) == 0 and matches:
        errors.append("unexpected full-forward banner present when B70_MUSE_DFLASH_FULL_FORWARD=0")
    return errors


def parse_ready_fields(ready_line: str) -> dict[str, str]:
    words = (ready_line or "").split()
    out: dict[str, str] = {}
    for w in (words[1:] if words and words[0] == "@@READY" else words):
        k, sep, v = w.partition("=")
        if k and sep:
            out[k] = v
    return out


def verify_token_parity(
    oracle_ids: Sequence[int],
    cand_ids: Sequence[int],
    *,
    oracle_eos: Sequence[int] | None = None,
    cand_eos: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Exact greedy token-ID equality check against the target-only oracle (fail-closed in --mode lossless; logged in --mode speed)."""
    o = [int(x) for x in oracle_ids]
    c = [int(x) for x in cand_ids]
    errors: list[str] = []
    first_diff: int | None = None
    for i in range(min(len(o), len(c))):
        if o[i] != c[i]:
            first_diff = i
            break
    if first_diff is None and len(o) != len(c):
        first_diff = min(len(o), len(c))
    if o != c:
        errors.append(f"token IDs differ from target-only oracle at index {first_diff} (oracle n={len(o)}, cand n={len(c)})")
    eos_ok = True
    if oracle_eos is not None or cand_eos is not None:
        oe = list(oracle_eos or [])
        ce = list(cand_eos or [])
        eos_ok = oe == ce
        if not eos_ok:
            errors.append(f"terminal EOS token IDs differ (oracle {oe} vs cand {ce})")
    return {
        "ok": not errors,
        "exact_token_id_parity": o == c,
        "eos_parity": eos_ok,
        "n_oracle": len(o),
        "n_cand": len(c),
        "first_mismatch_index": first_diff,
        "oracle_sha256": p0.sha_ids(o),
        "cand_sha256": p0.sha_ids(c),
        "errors": errors,
    }


def compute_derived_metrics(
    *,
    decode_ms: float | None,
    n_emitted: int,
    df2: dict[str, Any] | None,
    drafted: bool,
) -> dict[str, Any]:
    """Compute step/token/acceptance metrics with explicit `n_emitted` vs `n_decoded` separation."""
    n_decoded = max(0, int(n_emitted) - 1)
    dec_ok = decode_ms is not None and math.isfinite(float(decode_ms)) and float(decode_ms) > 0
    decode_ms_clean = round(float(decode_ms), 4) if dec_ok and decode_ms is not None else None

    if drafted:
        if df2 is None:
            raise ValueError("drafted run missing DFlash-2 telemetry (fail closed)")
        steps = int(df2["steps"])
        guessed = int(df2["guessed"])
        kept = int(df2["kept"])
        if steps <= 0:
            raise ValueError(f"drafted run reported non-positive steps={steps} (fail closed)")
        ms_per_step = round(decode_ms_clean / steps, 6) if decode_ms_clean is not None else None
        accepted_per_step = round(kept / steps, 6)
        committed_per_step = round((kept + steps) / steps, 6)
        accept_rate = round(kept / guessed, 6) if guessed > 0 else None
    else:
        steps = max(1, n_decoded)
        guessed = 0
        kept = 0
        ms_per_step = round(decode_ms_clean / steps, 6) if decode_ms_clean is not None else None
        accepted_per_step = None
        committed_per_step = round(n_decoded / steps, 6) if steps > 0 else None
        accept_rate = None

    ms_per_tok = round(decode_ms_clean / n_decoded, 6) if (decode_ms_clean is not None and n_decoded > 0) else None
    tok_s = round(n_decoded * 1000.0 / decode_ms_clean, 4) if (decode_ms_clean is not None and n_decoded > 0) else None
    return {
        "n_emitted": int(n_emitted),
        "n_decoded": n_decoded,
        "output_token_count": int(n_emitted),
        "decode_ms": decode_ms_clean,
        "steps": steps,
        "guessed_tokens": guessed,
        "accepted_tokens": kept,
        "accepted_per_step": accepted_per_step,
        "committed_per_step": committed_per_step,
        "accept_rate": accept_rate,
        "ms_per_step": ms_per_step,
        "ms_per_tok": ms_per_tok,
        "tok_s": tok_s,
    }


# --------------------------------------------------------------------------------------------------
# B70_PROF=1 parser (production `prof_timeline.hpp` / `device.hpp` format + graceful raw fallback)
# --------------------------------------------------------------------------------------------------
def parse_prof_stderr(text: str) -> dict[str, Any]:
    """Extract `muse_decode` step totals and `df2_draft` / `df2_commit` ms/step.

    Never raises on format drift: unparsed `df2_` lines and a sample of `muse_decode` profiler lines are
    returned verbatim in `unparsed_df2_lines` / `sample_prof_lines` so callers can record them.
    """
    unparsed_df2_lines: list[str] = []
    sample_prof_lines: list[str] = []

    # Collect per-block buckets together with their header steps for exact step-weighted averaging.
    blocks: list[dict[str, Any]] = []
    cur_block: dict[str, Any] | None = None
    for ln in (text or "").splitlines():
        s = ln.rstrip("\r")
        if s.startswith("[B70_PROF:") and len(sample_prof_lines) < 40 and ":gaps]" not in s:
            sample_prof_lines.append(s.strip())
        hm = RE_PROF_HDR.match(s)
        if hm and hm.group(1) == "muse_decode":
            if cur_block is not None:
                blocks.append(cur_block)
            cur_block = {
                "steps": int(hm.group(2)),
                "tokens": int(hm.group(3)),
                "wall_ms_per_step": float(hm.group(4)),
                "gpu_span_ms_per_step": float(hm.group(5)),
                "gpu_busy_ms_per_step": float(hm.group(6)),
                "draft_bucket": None,
                "draft_span": None,
                "commit_bucket": None,
            }
            continue
        rm = RE_PROF_BUCKET_ROW.match(s)
        if rm and rm.group(1) == "muse_decode" and cur_block is not None:
            lbl, ms_s, ms_t = rm.group(2), float(rm.group(3)), float(rm.group(4))
            if lbl == "df2_draft" and cur_block["draft_bucket"] is None:
                cur_block["draft_bucket"] = (ms_s, ms_t)
            elif lbl == "df2_commit" and cur_block["commit_bucket"] is None:
                cur_block["commit_bucket"] = (ms_s, ms_t)
            continue
        sm = RE_PROF_SPAN_ROW.match(s)
        if sm and sm.group(1) == "muse_decode":
            # Find owning decode block (most recent); spans do not carry their own header line.
            if sm.group(2) == "df2_draft":
                if cur_block is not None and cur_block["draft_span"] is None:
                    cur_block["draft_span"] = (float(sm.group(3)), float(sm.group(4)))
            continue
        if "[B70_PROF:muse_decode]" in s and "df2_" in s:
            # Column header lines do not mention df2_; only retain unparsed df2_ rows belonging to [B70_PROF:muse_decode].
            unparsed_df2_lines.append(s.strip())
    if cur_block is not None:
        blocks.append(cur_block)

    def _wavg(getter: Callable[[dict[str, Any]], float | None]) -> float | None:
        num = 0.0
        den = 0
        for b in blocks:
            if b["steps"] <= 0:
                continue
            v = getter(b)
            if v is not None:
                num += float(v) * b["steps"]
                den += b["steps"]
        return round(num / den, 4) if den > 0 else None

    draft_from_bucket = _wavg(lambda b: b["draft_bucket"][0] if b["draft_bucket"] else None)
    draft_from_span = _wavg(lambda b: b["draft_span"][0] if b["draft_span"] else None)
    draft_ms = draft_from_bucket if draft_from_bucket is not None else draft_from_span
    source = "bucket" if draft_from_bucket is not None else ("span" if draft_from_span is not None else None)

    return {
        "present": bool(blocks),
        "ok": draft_ms is not None,
        "blocks": len(blocks),
        "steps_total": sum(b["steps"] for b in blocks),
        "tokens_total": sum(b["tokens"] for b in blocks),
        "draft_ms_per_step": draft_ms,
        "draft_source": source,
        "df2_draft_bucket_ms_per_step": draft_from_bucket,
        "df2_draft_span_ms_per_step": draft_from_span,
        "df2_commit_ms_per_step": _wavg(lambda b: b["commit_bucket"][0] if b["commit_bucket"] else None),
        "prof_wall_ms_per_step": _wavg(lambda b: b["wall_ms_per_step"]),
        "prof_gpu_span_ms_per_step": _wavg(lambda b: b["gpu_span_ms_per_step"]),
        "prof_gpu_busy_ms_per_step": _wavg(lambda b: b["gpu_busy_ms_per_step"]),
        "unparsed_df2_lines": unparsed_df2_lines[:50],
        "sample_prof_lines": sample_prof_lines if draft_ms is None else [],
    }


def compute_prof_split(prof: dict[str, Any], wire_ms_per_step: float | None) -> dict[str, Any]:
    """Report `draft_ms_per_step` vs `verify_ms_per_step` (residual after `df2_draft`) from prof telemetry."""
    draft_ms = prof.get("draft_ms_per_step")
    prof_wall = prof.get("prof_wall_ms_per_step")
    if prof_wall is not None and math.isfinite(float(prof_wall)):
        total_ms = float(prof_wall)
        total_source = "prof_muse_decode_wall_ms_per_step"
    elif wire_ms_per_step is not None and math.isfinite(float(wire_ms_per_step)):
        total_ms = float(wire_ms_per_step)
        total_source = "wire_decode_ms_per_step"
    else:
        total_ms = None
        total_source = None
    verify_ms = round(total_ms - float(draft_ms), 4) if (total_ms is not None and draft_ms is not None) else None
    verify_ms_wire = (
        round(float(wire_ms_per_step) - float(draft_ms), 4)
        if (wire_ms_per_step is not None and draft_ms is not None and math.isfinite(float(wire_ms_per_step)))
        else None
    )
    return {
        "draft_ms_per_step": round(float(draft_ms), 4) if draft_ms is not None else None,
        "verify_ms_per_step": verify_ms,
        "verify_ms_per_step_wire_total": verify_ms_wire,
        "df2_commit_ms_per_step": prof.get("df2_commit_ms_per_step"),
        "prof_wall_ms_per_step": prof_wall,
        "total_ms_per_step": round(total_ms, 4) if total_ms is not None else None,
        "total_ms_source": total_source,
        "draft_source": prof.get("draft_source"),
        "prof_parse_ok": bool(prof.get("ok")),
        "unparsed_df2_lines": list(prof.get("unparsed_df2_lines") or []),
        "sample_prof_lines": list(prof.get("sample_prof_lines") or []),
    }


# --------------------------------------------------------------------------------------------------
# Deterministic natural-language prompt builder (exact token-ID length P via engine `E`)
# --------------------------------------------------------------------------------------------------
CLOSING_QUESTION = (
    "Given everything above, summarize which system behavior has the strongest evidence behind it "
    "and explain the main trade-off in two concrete technical sentences."
)

_TOPICS = (
    "memory bandwidth", "L2 residency", "kernel launch latency", "speculative verification",
    "matrix tile occupancy", "cache associativity", "barrier synchronization", "command queue depth",
    "quantization dequantization", "draft acceptance", "selector entropy", "attention head locality",
    "prefill chunking", "KV page alignment", "workgroup load balance", "pipeline overlap",
)
_QUALITIES = (
    "measured", "observed", "estimated", "verified", "instrumented", "profiled", "cross-checked",
    "audited", "benchmarked", "replayed", "correlated", "reconciled",
)
_ACTIONS = (
    "improves", "reduces", "shifts", "preserves", "bounds", "trades off against", "interacts with",
    "stabilizes", "bottlenecks", "overlaps", "saturates", "serializes",
)
_SYSTEMS = (
    "scheduler", "allocator", "prefill pipeline", "verify step", "drafter head", "merge pass",
    "gather engine", "KV arena", "ring manager", "command graph", "telemetry collector", "sample loop",
)


def _sentence_for_index(i: int) -> str:
    t0 = _TOPICS[i % len(_TOPICS)]
    t1 = _TOPICS[(i * 7 + 11) % len(_TOPICS)]
    q0 = _QUALITIES[(i * 3) % len(_QUALITIES)]
    q1 = _QUALITIES[(i * 5 + 2) % len(_QUALITIES)]
    a0 = _ACTIONS[(i * 11) % len(_ACTIONS)]
    s0 = _SYSTEMS[(i * 13) % len(_SYSTEMS)]
    s1 = _SYSTEMS[(i * 17 + 5) % len(_SYSTEMS)]
    n0 = (i * 7919) % 100003
    n1 = (i * 104729 + 37) % 999983
    n2 = ((i * 37) % 900) / 10.0 + 10.0
    return (
        f"Record {i:05d} ({q0}): on {t0}, the {s0} {a0} end-to-end throughput while {t1} shifts under "
        f"load; batch tag B{(i * 53) % 997:03d} logged {n0} events and {n1} cache probes at {n2:.1f} GB/s, "
        f"a {q1} margin the {s1} must account for before merging candidate {i % 29} with profile {i % 17}. "
    )


class PromptBuilder:
    """Exact-token-ID prompt of length P from a growing pool of encoded natural sentences."""

    def __init__(self, encode: Callable[[str], Sequence[int]]) -> None:
        self._encode = encode
        self._pool_ids: list[int] = []
        self._n_sentences = 0
        self._closing_ids: list[int] | None = None

    def build(self, target_tokens: int) -> list[int]:
        target = int(target_tokens)
        if target < 64:
            raise ValueError(f"target_tokens too small ({target} < 64)")
        if self._closing_ids is None:
            self._closing_ids = [int(t) for t in self._encode(CLOSING_QUESTION)]
        q_ids = list(self._closing_ids)
        need = target - len(q_ids)
        if need <= 0:
            raise RuntimeError("closing question tokenized longer than target prompt")
        while len(self._pool_ids) < need:
            base = self._n_sentences
            for k in range(32):
                ids = [int(t) for t in self._encode(_sentence_for_index(base + k))]
                if not ids:
                    raise RuntimeError("engine tokenizer returned empty sentence encoding")
                self._pool_ids.extend(ids)
            self._n_sentences += 32
        ids = list(self._pool_ids[:need]) + q_ids
        if len(ids) != target:
            raise RuntimeError(f"prompt length {len(ids)} != target {target}")
        return ids


# --------------------------------------------------------------------------------------------------
# Planned runs
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PlannedRun:
    group: str                 # "oracle" | "chain_abba" | "chain_prof" | "tree_spot" | "lossless_oracle" | "lossless_parity"
    P: int
    ctx: int
    verify_cap: int | None     # None for target-only oracle
    full_forward: int          # 0 or 1 (0 for oracle)
    drafted: bool
    tree: bool = False         # False -> B70_MUSE_DDTREE=0; True -> B70_MUSE_DDTREE unset
    prof: bool = False         # False -> B70_PROF=0; True -> B70_PROF=1
    sched_pos: int = 0
    abba_block: int = 0
    mode: str | None = None    # Optional override ("lossless")
    kv: str | None = None      # Optional override ("f16")

    @property
    def is_oracle(self) -> bool:
        return self.group in ("oracle", "lossless_oracle")

    @property
    def cell_key(self) -> str:
        cap_s = f"cap{self.verify_cap}" if self.drafted else "oracle"
        if self.group == "lossless_oracle":
            mode_s = "ll_ref"
        elif self.group == "lossless_parity":
            mode_s = "ll_par"
        else:
            mode_s = "tree" if self.tree else ("chain_prof" if self.prof else ("chain" if self.drafted else "ref"))
        return f"{mode_s}_P{self.P}_{cap_s}"


# --------------------------------------------------------------------------------------------------
# Fail-closed kernel journal guard (baseline cursor NEVER re-baselined)
# --------------------------------------------------------------------------------------------------
class KernelJournalGuard:
    def __init__(self, *, journal: Any = None, fake: bool = False, fault_poll_s: float = 15.0) -> None:
        self.journal = journal if journal is not None else p0.FaultJournal(fake=fake)
        self.cursor = self.journal.cursor
        self.fault_poll_s = max(0.1, float(fault_poll_s))
        self._last_poll = 0.0
        self._cache: list[str] | None = None
        self.last_error: str | None = None

    def poll_lines(self, *, force: bool = False) -> list[str] | None:
        now = time.monotonic()
        if force or self._cache is None or (now - self._last_poll) >= self.fault_poll_s:
            self._last_poll = now
            try:
                lines = self.journal.since_cursor()
            except Exception as exc:  # noqa: BLE001 - fail closed
                self.last_error = f"{type(exc).__name__}: {exc}"
                self._cache = None
                return None
            self._cache = lines
            self.last_error = None if lines is not None else "since_cursor() returned None"
            return lines
        return self._cache

    def abort_reasons(self) -> list[str]:
        lines = self.poll_lines(force=False)
        if lines is None:
            return [f"kernel journal read failed (fail-closed): {self.last_error}"]
        if lines:
            return [f"kernel journal has {len(lines)} GPU fault line(s) since campaign baseline"]
        return []


# --------------------------------------------------------------------------------------------------
# Fresh `--serve` client
# --------------------------------------------------------------------------------------------------
class Muse590ServeClient(p0.RawServeClient):
    """`RawServeClient` taking a prebuilt `--serve` argv and polling abort_check at <=0.25s slices."""

    def __init__(
        self,
        cmd: list[str],
        *,
        env: dict[str, str],
        out_dir: Path,
        tag: str,
        startup_timeout_s: float = 900.0,
        extra_abort_check: Callable[[], list[str]] | None = None,
    ) -> None:
        import subprocess  # local import keeps module import side-effect free

        self.out_dir = Path(out_dir)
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
        self.stdout_lines = []
        self.sent_lines = []
        self.closed = False
        self.close_result = None
        self._extra_abort_check = extra_abort_check
        self.abort_check = self._combined_abort_reasons
        self.cmd = list(cmd)
        try:
            proc = subprocess.Popen(
                self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self.stderr_fh, bufsize=0, env=env,
            )
        except BaseException:
            p0._close_stream(self.stderr_fh)
            raise
        self.proc = proc
        with p0._ACTIVE_LOCK:
            p0._ACTIVE_PROCS.add(proc)
        try:
            if proc.stdin is not None and os.name != "nt":
                os.set_blocking(proc.stdin.fileno(), False)
            if proc.stdout is not None and os.name != "nt":
                os.set_blocking(proc.stdout.fileno(), False)
            deadline = time.monotonic() + startup_timeout_s
            t0 = time.monotonic()
            while True:
                line, _ = self.receive_line(deadline)
                if line.startswith(b"@@CAP"):
                    for field_s in line.decode("utf-8", errors="replace").split()[1:]:
                        k, sep, v = field_s.partition("=")
                        if k and sep:
                            self.caps[k] = v
                elif line.startswith(b"@@READY"):
                    self.ready_line = line.decode("utf-8", errors="replace")
                    break
                else:
                    raise RuntimeError(f"{tag}: expected @@CAP/@@READY, got {line[:160]!r}")
            self.load_s = round(time.monotonic() - t0, 3)
            self.supports_cancel = self.caps.get("cancel") == "1"
            self._persist_stdout_faults()
        except BaseException:
            self.close(force=True)
            raise

    def _local_abort_reasons(self) -> list[str]:
        reasons: list[str] = []
        try:
            sf = self.stderr_fault_lines()
            if sf:
                reasons.append(f"stderr GPU fault lines: {sf[:3]}")
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"stderr fault check failed: {exc}")
        of = self.stdout_fault_lines()
        if of:
            reasons.append(f"stdout GPU fault lines: {of[:3]}")
        if getattr(self, "proc", None) is not None and self.proc.poll() is not None and not self.closed:
            reasons.append(f"engine exited early rc={self.proc.returncode}")
        return reasons

    def _combined_abort_reasons(self) -> list[str]:
        reasons = self._local_abort_reasons()
        if self._extra_abort_check is not None:
            reasons.extend(self._extra_abort_check())
        return reasons

    def receive_line(self, deadline: float) -> tuple[bytes, int]:
        while True:
            p0._check_client_abort(self)
            slice_deadline = min(deadline, time.monotonic() + 0.25)
            try:
                return super().receive_line(slice_deadline)
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise


# --------------------------------------------------------------------------------------------------
# Retry-safe timed prefill / generate (survive 0.5s TimeoutError poll slices until overall deadline)
# --------------------------------------------------------------------------------------------------
def _prefill_timed(client: Any, ids: Sequence[int], timeout_s: float) -> dict[str, Any]:
    p0._check_client_abort(client)
    t0 = time.monotonic_ns()
    client.send("F " + " ".join(str(int(i)) for i in ids) + "\n")
    deadline = time.monotonic() + float(timeout_s)
    while True:
        p0._check_client_abort(client)
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(f"F prefill timed out after {timeout_s}s")
        try:
            line, t_arr = client.receive_line(min(deadline, now + 0.5))
        except TimeoutError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"F prefill timed out after {timeout_s}s") from None
            continue
        s = line.decode("utf-8", errors="replace")
        if s.startswith("@@ERR"):
            raise RuntimeError(f"F rejected: {s}")
        if s.startswith("@@FED"):
            info = p0.parse_fed(s)
            if not info.get("ok") or info.get("n") != len(ids):
                raise RuntimeError(f"unexpected FED reply {s!r} for prompt len {len(ids)}")
            info["ttfed_ms"] = (t_arr - t0) / 1e6 if isinstance(t_arr, int) else None
            return info
        raise RuntimeError(f"unexpected wire line during F: {line[:120]!r}")


def _generate_timed(client: Any, max_new: int, timeout_s: float) -> dict[str, Any]:
    p0._check_client_abort(client)
    client.send(f"G2 {int(max_new)}\n")
    deadline = time.monotonic() + float(timeout_s)
    tokens: list[int] = []
    eos_tokens: list[int] = []
    done_fields: list[str] = []
    t0_ns = time.monotonic_ns()
    while True:
        p0._check_client_abort(client)
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(f"G2 generate timed out after {timeout_s}s")
        try:
            line, _ = client.receive_line(min(deadline, now + 0.5))
        except TimeoutError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"G2 generate timed out after {timeout_s}s") from None
            continue
        if line.startswith(b"@@TOK "):
            tokens.append(int(line.split()[1]))
        elif line.startswith(b"@@EOS"):
            parts = line.split()
            eos_tokens.append(int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else -1)
        elif line.startswith(b"@@DONE"):
            done_fields = line.decode("utf-8", errors="replace").split()
            break
        elif line.startswith(b"@@ERR"):
            raise RuntimeError(f"G2 rejected: {line.decode('utf-8', errors='replace')}")
        else:
            raise RuntimeError(f"unexpected wire line during G2: {line[:120]!r}")
    if len(done_fields) < 3:
        raise RuntimeError(f"malformed @@DONE fields: {done_fields!r}")
    try:
        done_n = int(done_fields[1])
        done_ms = float(done_fields[2])
    except ValueError as exc:
        raise RuntimeError(f"unparseable @@DONE fields: {done_fields!r}") from exc
    if done_n != len(tokens):
        raise RuntimeError(f"@@DONE count {done_n} != emitted @@TOK list length {len(tokens)}")
    done_reasons = [w for w in done_fields[3:] if w.startswith("reason=")]
    if "reason=cancelled" in done_reasons or "reason=context" in done_reasons:
        raise RuntimeError(f"G2 terminated abnormally with {done_reasons!r}")
    if not tokens and not eos_tokens:
        raise RuntimeError("G2 returned 0 tokens and no @@EOS")
    if not math.isfinite(done_ms) or done_ms <= 0.0:
        raise RuntimeError(f"G2 returned non-positive/non-finite elapsed ms: {done_ms!r}")
    return {
        "tokens": tokens,
        "gen_ids": list(tokens),
        "eos_tokens": eos_tokens,
        "done_n": done_n,
        "done_ms": done_ms,
        "client_wall_ms": round((time.monotonic_ns() - t0_ns) / 1e6, 3),
        "done_reasons": done_reasons,
    }


# --------------------------------------------------------------------------------------------------
# ABBA cell / delta aggregation (pure)
# --------------------------------------------------------------------------------------------------
ABBA_METRICS = ("tok_s", "ms_per_tok", "ms_per_step", "accepted_per_step", "committed_per_step")
DELTA_METRICS = ("tok_s", "ms_per_tok", "draft_ms", "verify_ms", "accepted_per_step", "committed_per_step")


def _abba_pair_deltas(seq_runs: list[dict[str, Any]], key: str) -> list[float | None]:
    """Per consecutive 4-run block `(r0, r1, r2, r3)` compute paired `((r1+r2)/2 - (r0+r3)/2)` %. """
    out: list[float | None] = []
    for i in range(0, len(seq_runs) - 3, 4):
        blk = [seq_runs[i + j].get(key) for j in range(4)]
        if all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in blk):
            a0 = (float(blk[0]) + float(blk[3])) / 2.0
            a1 = (float(blk[1]) + float(blk[2])) / 2.0
            out.append(delta_pct(a0, a1))
        else:
            out.append(None)
    return out


def summarize_chain_cell(
    P: int,
    verify_cap: int,
    runs: Sequence[dict[str, Any]],
    prof_runs: Sequence[dict[str, Any]],
    *,
    expected_per_arm: int,
) -> dict[str, Any]:
    """Aggregate `B70_PROF=0` ABBA runs and dedicated `B70_PROF=1` prof runs into one cell summary.

    ABBA wall/acceptance metrics never read `prof_runs`. `draft_ms` / `verify_ms` deltas come from the
    dedicated `B70_PROF=1` pass and are labeled as such.
    """
    abba_runs = [r for r in runs if r.get("group") == "chain_abba" and r.get("P") == P and r.get("verify_cap") == verify_cap]
    ok_abba = [r for r in abba_runs if r.get("status") == "ok"]
    arm0 = [r for r in ok_abba if int(r.get("full_forward", -1)) == 0]
    arm1 = [r for r in ok_abba if int(r.get("full_forward", -1)) == 1]
    # Sort by sched_pos so positions (0,3) and (1,2) pair correctly in ABBA blocks.
    arm0 = sorted(arm0, key=lambda r: r.get("sched_pos", 0))
    arm1 = sorted(arm1, key=lambda r: r.get("sched_pos", 0))

    metrics_summary: dict[str, Any] = {}
    deltas: dict[str, float | None] = {}
    for key in ABBA_METRICS:
        v0s = [float(r[key]) for r in arm0 if r.get(key) is not None]
        v1s = [float(r[key]) for r in arm1 if r.get(key) is not None]
        m0, m1 = _mean(v0s), _mean(v1s)
        d = delta_pct(m0, m1)
        metrics_summary[key] = {
            "arm0_mean": m0, "arm1_mean": m1,
            "arm0_median": _median(v0s), "arm1_median": _median(v1s),
            "delta_pct": d,
            "delta_pct_median": delta_pct(_median(v0s), _median(v1s)),
            "abba_block_delta_pct": _abba_pair_deltas(sorted(ok_abba, key=lambda r: r.get("sched_pos", 0)), key),
        }
        deltas[key] = d

    pr0 = [r for r in prof_runs if int(r.get("full_forward", -1)) == 0 and r.get("status") == "ok"]
    pr1 = [r for r in prof_runs if int(r.get("full_forward", -1)) == 1 and r.get("status") == "ok"]

    def _prof_metric(rs: Sequence[dict[str, Any]], k: str) -> float | None:
        vals = [float((r.get("prof_split") or {}).get(k)) for r in rs if (r.get("prof_split") or {}).get(k) is not None]
        return _mean(vals)

    draft0, draft1 = _prof_metric(pr0, "draft_ms_per_step"), _prof_metric(pr1, "draft_ms_per_step")
    ver0, ver1 = _prof_metric(pr0, "verify_ms_per_step"), _prof_metric(pr1, "verify_ms_per_step")
    commit0, commit1 = _prof_metric(pr0, "df2_commit_ms_per_step"), _prof_metric(pr1, "df2_commit_ms_per_step")

    prof_metrics = {
        "draft_ms_per_step": {"arm0": draft0, "arm1": draft1, "delta_pct": delta_pct(draft0, draft1)},
        "verify_ms_per_step": {"arm0": ver0, "arm1": ver1, "delta_pct": delta_pct(ver0, ver1)},
        "df2_commit_ms_per_step": {"arm0": commit0, "arm1": commit1, "delta_pct": delta_pct(commit0, commit1)},
        "source": "dedicated B70_PROF=1 pass (diagnostic, excluded from B70_PROF=0 ABBA)",
    }
    deltas["draft_ms"] = prof_metrics["draft_ms_per_step"]["delta_pct"]
    deltas["verify_ms"] = prof_metrics["verify_ms_per_step"]["delta_pct"]

    def _all_same_tokens(rs: Sequence[dict[str, Any]]) -> bool:
        if len(rs) < 2:
            return bool(rs)
        ref = rs[0].get("token_ids")
        ref_sha = rs[0].get("tokens_sha256")
        if ref is not None:
            return all(r.get("token_ids") == ref and r.get("eos_tokens") == rs[0].get("eos_tokens") for r in rs[1:])
        return all(r.get("tokens_sha256") == ref_sha for r in rs[1:])

    rep0 = _all_same_tokens(arm0)
    rep1 = _all_same_tokens(arm1)
    within_rep = bool(rep0 and rep1)
    cross_arm_parity = bool(
        arm0 and arm1 and rep0 and rep1 and (
            (arm0[0].get("token_ids") is not None and arm0[0].get("token_ids") == arm1[0].get("token_ids")
             and arm0[0].get("eos_tokens") == arm1[0].get("eos_tokens"))
            or (arm0[0].get("token_ids") is None and arm0[0].get("tokens_sha256") == arm1[0].get("tokens_sha256"))
        )
    )
    parity_ok = bool(ok_abba) and all(bool(r.get("parity", {}).get("ok")) for r in ok_abba)
    oracle_first_diffs = {
        "arm0": [(r.get("parity") or {}).get("first_mismatch_index") for r in arm0],
        "arm1": [(r.get("parity") or {}).get("first_mismatch_index") for r in arm1],
    }
    complete = len(arm0) == expected_per_arm and len(arm1) == expected_per_arm and len(ok_abba) == 2 * expected_per_arm
    tok_s_deltas = [d for d in (metrics_summary["tok_s"]["abba_block_delta_pct"] or []) if d is not None]
    return {
        "P": int(P),
        "verify_cap": int(verify_cap),
        "chain_mode": {"B70_MUSE_DDTREE": "0", "B70_MUSE_PL_BYPASS": "0", "B70_PROF": "0"},
        "expected_runs_per_arm": int(expected_per_arm),
        "n_ok_arm0": len(arm0),
        "n_ok_arm1": len(arm1),
        "complete": complete,
        "parity_all_ok": parity_ok,
        "oracle_parity_all_ok": parity_ok,
        "oracle_first_diff_indices": oracle_first_diffs,
        "within_arm_repeatable_arm0": rep0,
        "within_arm_repeatable_arm1": rep1,
        "within_arm_repeatable": within_rep,
        "cross_arm_parity": cross_arm_parity,
        "metrics": metrics_summary,
        "prof_breakdown": prof_metrics,
        "prof_paired_block_tok_s_delta_pct": tok_s_deltas,
        # Unified delta table in the exact key names requested by Track 1C:
        "delta_pct": {
            "tok_s": deltas.get("tok_s"),
            "ms_per_tok": deltas.get("ms_per_tok"),
            "ms_per_step": deltas.get("ms_per_step"),
            "draft_ms": deltas.get("draft_ms"),
            "verify_ms": deltas.get("verify_ms"),
            "accepted_per_step": deltas.get("accepted_per_step"),
            "committed_per_step": deltas.get("committed_per_step"),
        },
        # Named keys with slash units for readability:
        "delta_pct_units": {
            "tok/s": deltas.get("tok_s"),
            "ms/tok": deltas.get("ms_per_tok"),
            "draft_ms": deltas.get("draft_ms"),
            "verify_ms": deltas.get("verify_ms"),
            "accepted/step": deltas.get("accepted_per_step"),
            "committed/step": deltas.get("committed_per_step"),
        },
        "runs": [r.get("run_id") for r in sorted(abba_runs, key=lambda r: r.get("sched_pos", 0))],
        "prof_runs": [r.get("run_id") for r in (pr0 + pr1)],
    }


def summarize_tree_spot_cell(P: int, verify_cap: int, runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    sub = sorted(
        [r for r in runs if r.get("group") == "tree_spot" and r.get("P") == P and r.get("verify_cap") == verify_cap],
        key=lambda r: r.get("full_forward", 0),
    )
    r0 = next((r for r in sub if int(r.get("full_forward", -1)) == 0 and r.get("status") == "ok"), None)
    r1 = next((r for r in sub if int(r.get("full_forward", -1)) == 1 and r.get("status") == "ok"), None)
    return {
        "P": int(P),
        "verify_cap": int(verify_cap),
        "tree_mode": {"B70_MUSE_DDTREE": "unset (default)", "B70_MUSE_PL_BYPASS": "0", "B70_PROF": "0"},
        "status": "ok" if (r0 and r1) else "incomplete_or_error",
        "parity_all_ok": bool(r0 and r1 and r0.get("parity", {}).get("ok") and r1.get("parity", {}).get("ok")),
        "tok_s_0": r0.get("tok_s") if r0 else None,
        "tok_s_1": r1.get("tok_s") if r1 else None,
        "tok_s_delta_pct": delta_pct(r0.get("tok_s") if r0 else None, r1.get("tok_s") if r1 else None),
        "accepted_per_step_0": r0.get("accepted_per_step") if r0 else None,
        "accepted_per_step_1": r1.get("accepted_per_step") if r1 else None,
        "accepted_per_step_delta_pct": delta_pct(
            r0.get("accepted_per_step") if r0 else None, r1.get("accepted_per_step") if r1 else None
        ),
        "committed_per_step_0": r0.get("committed_per_step") if r0 else None,
        "committed_per_step_1": r1.get("committed_per_step") if r1 else None,
        "committed_per_step_delta_pct": delta_pct(
            r0.get("committed_per_step") if r0 else None, r1.get("committed_per_step") if r1 else None
        ),
        "ms_per_tok_0": r0.get("ms_per_tok") if r0 else None,
        "ms_per_tok_1": r1.get("ms_per_tok") if r1 else None,
        "ms_per_tok_delta_pct": delta_pct(r0.get("ms_per_tok") if r0 else None, r1.get("ms_per_tok") if r1 else None),
        "runs": [r.get("run_id") for r in sub],
    }


# --------------------------------------------------------------------------------------------------
# Default-OFF recommendation gate and scope metadata
# --------------------------------------------------------------------------------------------------
def scope_documentation() -> dict[str, Any]:
    return {
        "issue": ISSUE_REF,
        "scope_kind": "full-backbone / short-selector",
        "geometry_description": (
            "B70_MUSE_DFLASH_FULL_FORWARD=1 runs the 5-layer DFlash-2 backbone on all 16 trained rows "
            "(forward_rows = row_limit = min(16, max_new, remaining_ctx) = 16 for max_new>=16 and multi-K ctx) "
            "while LM head + proposal selector run on verify_cap rows. When OFF (default), backbone forward "
            "rows == verify_cap + 1 (4/6/8 rows for verify_cap 3/5/7). Truncated proposal tail "
            "[verify_cap .. forward_rows-2] is never read, copied or verified; LM head + selector see only "
            "verify_cap proposal positions, so token proposals passed to target verification are unchanged "
            "in contract and every proposed token is target-verified (lossless)."
        ),
        "primary_chain_env": {"B70_MUSE_DDTREE": "0", "B70_MUSE_PL_BYPASS": "0", "B70_PROF": "0"},
        "tree_spot_env": {"B70_MUSE_DDTREE": "unset (default)", "B70_MUSE_PL_BYPASS": "0", "B70_PROF": "0"},
        "abba_schedule": "B70_MUSE_DFLASH_FULL_FORWARD order 0,1,1,0 per ABBA block (default --abba-reps 4)",
        "oracle_description": (
            "Deterministic target-only greedy oracle per context P: no --draft, no --spec (Muse CLI rejects "
            "literal `--spec 0`; --mtp 0 without draft/spec is target-only spec=0), explicit `--temp 0 --top-k 1`, "
            "B70_PROF=0, fresh --serve process. In `--mode lossless --kv f16`, every run must match 100% exact "
            "target-only greedy token IDs (and terminal EOS signature) or fail closed. In `--mode speed --kv q8_0`, "
            "M>=4 vs M=1 crosses the kq_xmx / M1_FAST kernel boundary, so within-arm repeatability is enforced "
            "fail-closed while oracle/cross-arm parity is logged transparently."
        ),
        "spec_stats_note": (
            "b70_engine has no `--spec-stats` CLI flag; `--serve` calls `eng.set_spec_stats(true)` "
            "unconditionally (b70_engine.cpp:3112), producing `[Muse] DFlash-2 steps=...` on stderr."
        ),
        "metric_definitions": {
            "n_emitted": "len(gen_ids) == number of @@TOK lines in G2 == @@DONE count (includes the first prefilled pending token printed by G2; excludes @@EOS token).",
            "n_decoded": "max(0, n_emitted - 1), matching bench_muse_682_roles_slm.py: tokens decoded after the prefill's first predicted token.",
            "decode_ms": "engine @@DONE elapsed ms for G2.",
            "tok_s": "n_decoded * 1000 / decode_ms",
            "ms_per_tok": "decode_ms / n_decoded",
            "ms_per_step": "decode_ms / steps (steps from DFlash-2 telemetry)",
            "accepted_per_step": "kept / steps",
            "committed_per_step": "(kept + steps) / steps (target-verified tokens committed by decode steps; final step may be truncated by max_new)",
            "accept_rate": "kept / guessed",
            "draft_ms_per_step": "B70_PROF=1 `[B70_PROF:muse_decode]` `df2_draft` ms/step (dedicated diagnostic pass only)",
            "verify_ms_per_step": "total decode ms/step minus draft_ms_per_step (residual incl. target verify, commit, sampling and non-draft overhead; exact source recorded per run)",
            "delta_pct": "100 * (v_full_forward_1 - v_full_forward_0) / v_full_forward_0; positive tok/s delta = faster, negative ms/tok or ms delta = faster",
        },
        "default_off_policy": (
            "B70_MUSE_DFLASH_FULL_FORWARD stays default OFF. `recommend_default_flip=True` is only a "
            "recommendation signal when the preregistered gate passes on a fault-free, 100% parity-exact "
            "matrix; changing any default still requires the owner's decision."
        ),
    }


def build_recommendation(
    chain_cells: Sequence[dict[str, Any]],
    *,
    expected_cell_count: int,
    all_parity_ok: bool,
    journal_ok: bool,
    total_new_gpu_faults: int,
    campaign_had_fatal_error: bool,
    all_within_arm_repeatable: bool = True,
    lossless_parity_ok: bool | None = None,
) -> dict[str, Any]:
    expected_per_arm_by_cell = [c for c in chain_cells if c.get("complete")]
    all_complete = len(chain_cells) == expected_cell_count and len(expected_per_arm_by_cell) == expected_cell_count
    tok_deltas = [
        c.get("delta_pct", {}).get("tok_s")
        for c in chain_cells
        if c.get("delta_pct", {}).get("tok_s") is not None
    ]
    min_d = min(tok_deltas) if len(tok_deltas) == expected_cell_count and expected_cell_count > 0 else None
    med_d = statistics.median(tok_deltas) if len(tok_deltas) == expected_cell_count and expected_cell_count > 0 else None

    faults_clean = journal_ok and total_new_gpu_faults == 0
    all_pos = min_d is not None and min_d > 0.0
    min_ge_thresh = min_d is not None and min_d >= GATE_MIN_CELL_TOK_S_DELTA_PCT
    med_ge_thresh = med_d is not None and med_d >= GATE_MEDIAN_TOK_S_DELTA_PCT
    exact_parity_gate = bool(all_parity_ok) if lossless_parity_ok is None else bool(lossless_parity_ok)

    gates = {
        "all_chain_cells_complete": all_complete,
        "all_runs_100pct_greedy_token_parity": exact_parity_gate,
        "all_speed_arms_within_arm_repeatable": bool(all_within_arm_repeatable),
        "gpu_faults_clean_and_journal_ok": bool(faults_clean),
        "no_fatal_error": not campaign_had_fatal_error,
        "every_cell_tok_s_delta_positive": bool(all_pos),
        "min_cell_tok_s_delta_pct_at_least_1pct": bool(min_ge_thresh),
        "median_cell_tok_s_delta_pct_at_least_3pct": bool(med_ge_thresh),
    }
    flip = all(gates.values())
    reasons: list[str] = []
    if flip:
        reasons.append(
            f"Consistent net tok/s speedup across all {expected_cell_count} cells: min delta {min_d:.2f}%, "
            f"median {float(med_d):.2f}%, with 100% lossless greedy parity, within-arm repeatability, and zero GPU faults."
        )
    else:
        for k, ok in gates.items():
            if not ok:
                reasons.append(f"gate failed: {k}")
        reasons.append("Keep B70_MUSE_DFLASH_FULL_FORWARD default OFF.")

    return {
        "recommend_default_flip": bool(flip),
        "recommendation": "recommend_default_flip_owner_review" if flip else "keep_default_off",
        "current_default": "off (B70_MUSE_DFLASH_FULL_FORWARD unset or 0)",
        "thresholds": {
            "min_cell_tok_s_delta_pct": GATE_MIN_CELL_TOK_S_DELTA_PCT,
            "median_cell_tok_s_delta_pct": GATE_MEDIAN_TOK_S_DELTA_PCT,
            "parity": "100% exact greedy token IDs in --mode lossless (and within-arm repeatability in --mode speed; Speed M>=4 vs M=1 crosses kq_xmx/M1_FAST)",
            "faults": "TOTAL_NEW_GPU_FAULTS == 0 and journal_ok == True",
        },
        "observed": {
            "n_chain_cells": len(chain_cells),
            "expected_chain_cells": int(expected_cell_count),
            "min_cell_tok_s_delta_pct": round(min_d, 4) if min_d is not None else None,
            "median_cell_tok_s_delta_pct": round(float(med_d), 4) if med_d is not None else None,
            "max_cell_tok_s_delta_pct": round(max(tok_deltas), 4) if len(tok_deltas) == expected_cell_count and expected_cell_count > 0 else None,
        },
        "gates": gates,
        "reasons": reasons,
    }


# --------------------------------------------------------------------------------------------------
# Strict JSON + Markdown writers ($HOME redaction, allow_nan=False, atomic .tmp + os.replace)
# --------------------------------------------------------------------------------------------------
def _sanitize_home_paths(obj: Any, extra_home: str | None = None) -> Any:
    home = extra_home if extra_home is not None else str(Path.home())
    if isinstance(obj, str):
        s = obj
        if home and home != "/" and home != "$HOME":
            s = s.replace(home, "$HOME")
        return _HOME_PATH_RE.sub("$HOME", s)
    if isinstance(obj, Path):
        return _sanitize_home_paths(str(obj), home)
    if isinstance(obj, list):
        return [_sanitize_home_paths(x, home) for x in obj]
    if isinstance(obj, tuple):
        return [_sanitize_home_paths(x, home) for x in obj]
    if isinstance(obj, dict):
        return {str(_sanitize_home_paths(k, home)): _sanitize_home_paths(v, home) for k, v in obj.items()}
    return obj


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_outputs(receipt: dict[str, Any], out_json: Path | str, out_md: Path | str) -> None:
    """Redact $HOME recursively on JSON and MD, serialize strictly (`allow_nan=False`), atomic replace.

    JSON is serialized BEFORE touching `.tmp` files so a NaN/Inf ValueError leaves prior outputs intact.
    """
    out_json = Path(out_json)
    out_md = Path(out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_home_paths(receipt)
    json_text = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    md_text = _sanitize_home_paths(render_md(clean))
    # Also prove MD string is strictly JSON-serializable check-free and contains no raw home paths.
    _atomic_write_text(out_json, json_text)
    _atomic_write_text(out_md, md_text)


# --------------------------------------------------------------------------------------------------
# Markdown rendering
# --------------------------------------------------------------------------------------------------
def _f(v: Any, nd: int = 3) -> str:
    if v is None or isinstance(v, bool):
        return "NA"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{fv:.{nd}f}" if math.isfinite(fv) else "NA"


def _pct(v: Any) -> str:
    return "NA" if v is None else f"{_f(v, 2)}%"


def render_md(receipt: dict[str, Any]) -> str:
    rec = receipt.get("recommendation") or {}
    gates = rec.get("gates") or {}
    lines: list[str] = [
        "# Muse `#590` — DFlash-2 Full-Forward Geometry Live Card-0 ABBA (`B70_MUSE_DFLASH_FULL_FORWARD`)",
        "",
        f"- Overall OK: **`{receipt.get('overall_ok')}`** · Status: **`{receipt.get('status', 'unknown')}`**",
        f"- Recommendation: **`{rec.get('recommendation', 'NA')}`** · `recommend_default_flip`: **`{receipt.get('recommend_default_flip', rec.get('recommend_default_flip'))}`**",
        f"- `TOTAL_NEW_GPU_FAULTS`: **`{receipt.get('TOTAL_NEW_GPU_FAULTS')}`** · `journal_ok`: `{receipt.get('journal_ok')}` · `faults_clean`: `{receipt.get('faults_clean')}`",
        f"- Created (UTC): `{receipt.get('created_utc', 'NA')}` · Updated: `{receipt.get('updated_utc', 'NA')}` · Card: `{receipt.get('card')}`",
        f"- Engine: `{receipt.get('engine')}` · Model: `{receipt.get('model')}` · Draft: `{receipt.get('draft')}`",
        f"- KV / mode: `{receipt.get('kv')}` / `{receipt.get('mode')}` · `--max-new`: `{receipt.get('max_new')}` · "
        f"`--abba-reps`: `{receipt.get('abba_reps')}` (schedule `{receipt.get('abba_order')}`) · `--skip-prof`: `{receipt.get('skip_prof')}`",
    ]
    if receipt.get("fatal_error"):
        lines.append(f"- **FATAL / ABORT (fail closed):** `{receipt['fatal_error']}`")
    if receipt.get("merged_from_two_parts"):
        mp = receipt["merged_from_two_parts"]
        lines.append(
            f"- **Merged provenance:** Part 1 (`{mp.get('part1_runs')}` runs, completed-run faults=`{mp.get('part1_completed_run_faults', 'NA')}`) + "
            f"Part 2 tail (`{mp.get('part2_tail_runs')}` run(s), completed-run faults=`{mp.get('part2_tail_run_faults', 'NA')}`, "
            f"timeout-kill CCS resets=`{mp.get('timeout_kill_ccs_resets', 'NA')}`, `{mp.get('reason')}`); "
            f"`lossless_oracle_64k_sha256_identical={mp.get('lossless_oracle_64k_sha256_identical')}`, "
            f"continuous `journalctl -k --since` `{mp.get('continuous_journal_since_utc')}`."
        )
        for ln in mp.get("timeout_kill_reset_lines") or []:
            lines.append(f"  - Timeout-kill reset line (verbatim): `{ln}`")

    sc = receipt.get("scope") or scope_documentation()
    lines += [
        "",
        "## 0. Scope, protocol and metric definitions (`#590`)",
        "",
        f"- **Scope (`{sc.get('scope_kind')}`):** {sc.get('geometry_description')}",
        f"- **Target-only oracle:** {sc.get('oracle_description')}",
        f"- **`--spec-stats` note:** {sc.get('spec_stats_note')}",
        f"- **Default policy:** {sc.get('default_off_policy')}",
        "- **Fresh process & state isolation:** a brand-new `--serve` process is launched and cleanly stopped (`Q` + reap) for every single run; KV and DFlash-2 history are never reused across `FULL_FORWARD=0` vs `1` (or across repeats).",
        "- **ABBA environment:** `B70_MUSE_DDTREE=0`, `B70_MUSE_PL_BYPASS=0`, `B70_PROF=0` (uncontaminated wall-clock), fixed `--spec <verify_cap>` (explicit `--spec` disables depth adaptation), `B70_MUSE_DFLASH_FULL_FORWARD=0` vs `1`. Ambient Muse switches are stripped.",
        "- **Telemetry barrier:** synchronous `R` (`@@OK`) after `@@DONE` before reading the stderr slice so `finish_request()` DFlash-2 lines are present. Missing `[Muse] DFlash-2 steps=...` on a drafted run or any banner mismatch fails closed.",
        "- **Metric formulas:** `n_emitted = len(gen_ids)` (wire `@@TOK` count == `@@DONE n`; `G2` prints the prefill-produced `pending_tok` first); "
        "`n_decoded = max(0, n_emitted - 1)` (tokens decoded after that first token, matching `bench_muse_682_roles_slm.py`); "
        "`tok_s = n_decoded*1000/decode_ms`; `ms/tok = decode_ms/n_decoded`; `ms/step = decode_ms/steps`; "
        "`accepted/step = kept/steps`; `committed/step = (kept+steps)/steps`; `accept_rate = kept/guessed`. "
        "`Δ% = 100*(v1-v0)/v0` (`1` = `FULL_FORWARD=1` vs `0` = `FULL_FORWARD=0`): positive `tok/s` Δ = faster; negative `ms/tok`, `ms/step`, `draft_ms`, `verify_ms` Δ = faster.",
        "",
        "## 1. Primary chain-mode ABBA matrix (`B70_PROF=0`, `B70_MUSE_DDTREE=0`, `B70_MUSE_PL_BYPASS=0`)",
        "",
        "Note: In `--mode speed --kv q8_0`, target-only (`M=1`, FP16 GEMV + `M1_FAST`) and drafted (`M>=4`, `kq_xmx` int8 activations + `SplitKQ8Slm`) cross a numerical kernel boundary and are not guaranteed bit-identical. Speed enforces **within-arm repeatability** and reports `oracle` / `cross_arm` parity transparently; exact 100% target-only greedy parity is enforced strictly in `--mode lossless --kv f16` (see Section 4b).",
        "",
        "| P | verify_cap | tok/s 0 | tok/s 1 | Δ tok/s % | ms/tok 0→1 | Δ ms/tok % | ms/step 0→1 | accepted/step 0→1 | committed/step 0→1 | Runs/arm | Repeat | 0==1 | Oracle parity |",
        "|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---|---|---|",
    ]
    cells = (receipt.get("chain_abba") or {}).get("cells") or []
    for c in cells:
        m = c.get("metrics") or {}
        ts, mpt, mps = m.get("tok_s") or {}, m.get("ms_per_tok") or {}, m.get("ms_per_step") or {}
        aps, cps = m.get("accepted_per_step") or {}, m.get("committed_per_step") or {}
        lines.append(
            f"| {c['P']} | {c['verify_cap']} | {_f(ts.get('arm0_mean'), 2)} | {_f(ts.get('arm1_mean'), 2)} | "
            f"{_pct(c.get('delta_pct', {}).get('tok_s'))} | {_f(mpt.get('arm0_mean'))}→{_f(mpt.get('arm1_mean'))} | "
            f"{_pct(c.get('delta_pct', {}).get('ms_per_tok'))} | {_f(mps.get('arm0_mean'))}→{_f(mps.get('arm1_mean'))} | "
            f"{_f(aps.get('arm0_mean'))}→{_f(aps.get('arm1_mean'))} | {_f(cps.get('arm0_mean'))}→{_f(cps.get('arm1_mean'))} | "
            f"{c.get('n_ok_arm0')}/{c.get('n_ok_arm1')} | {c.get('within_arm_repeatable')} | {c.get('cross_arm_parity')} | {c.get('parity_all_ok')} |"
        )
    if not cells:
        lines.append("| — | — | — | — | — | — | — | — | — | — | — | — | — | not run |")

    lines += [
        "",
        "## 2. Paired deltas (`%`, `FULL_FORWARD=1` vs `0`) across all tracked metrics",
        "",
        "`tok/s`, `ms/tok` and `accepted/step` / `committed/step` deltas are from the `B70_PROF=0` ABBA arms (means; medians also in JSON). "
        "`draft_ms` and `verify_ms` deltas are from the dedicated single-pair `B70_PROF=1` pass and are diagnostic (never mixed into ABBA wall medians).",
        "",
        "| P | verify_cap | Δ tok/s % | Δ ms/tok % | Δ draft_ms % (`B70_PROF=1`) | Δ verify_ms % (`B70_PROF=1`) | Δ accepted/step % | Δ committed/step % |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cells:
        d = c.get("delta_pct") or {}
        lines.append(
            f"| {c['P']} | {c['verify_cap']} | {_pct(d.get('tok_s'))} | {_pct(d.get('ms_per_tok'))} | "
            f"{_pct(d.get('draft_ms'))} | {_pct(d.get('verify_ms'))} | {_pct(d.get('accepted_per_step'))} | {_pct(d.get('committed_per_step'))} |"
        )
    if not cells:
        lines.append("| — | — | — | — | — | — | — | — |")

    lines += [
        "",
        "## 3. Dedicated `B70_PROF=1` breakdown pass (1 run per `(P, verify_cap, full_forward)`; diagnostics only)",
        "",
        "`draft_ms` = `df2_draft` bucket (or span fallback) ms/step from `[B70_PROF:muse_decode]`; "
        "`verify_ms` = residual after `draft_ms` out of total decode ms/step (source column shows profiler wall vs wire). "
        "If profiler output format differs, raw unmatched lines are retained in JSON (`prof_split.unparsed_df2_lines`) without failing the run.",
        "",
        "| P | verify_cap | FULL_FORWARD | draft_ms/step | verify_ms/step | df2_commit ms/step | prof wall ms/step | total ms/step (source) | ABBA run tok/s (B70_PROF=0 ref mean) | parity | prof_parse_ok |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|",
    ]
    prof_runs = (receipt.get("prof_pass") or {}).get("runs") or []
    cell_map = {(c["P"], c["verify_cap"]): c for c in cells}
    for r in sorted(prof_runs, key=lambda x: (int(x.get("P", 0)), int(x.get("verify_cap", 0)), int(x.get("full_forward", 0)))):
        ps = r.get("prof_split") or {}
        c = cell_map.get((r.get("P"), r.get("verify_cap"))) or {}
        ref_tok = ((c.get("metrics") or {}).get("tok_s") or {}).get(f"arm{int(r.get('full_forward', 0))}_mean")
        lines.append(
            f"| {r.get('P')} | {r.get('verify_cap')} | {r.get('full_forward')} | {_f(ps.get('draft_ms_per_step'))} | "
            f"{_f(ps.get('verify_ms_per_step'))} | {_f(ps.get('df2_commit_ms_per_step'))} | {_f(ps.get('prof_wall_ms_per_step'))} | "
            f"{_f(ps.get('total_ms_per_step'))} ({ps.get('total_ms_source') or 'NA'}) | {_f(ref_tok, 2)} | "
            f"{(r.get('parity') or {}).get('ok')} | {ps.get('prof_parse_ok')} |"
        )
    if not prof_runs:
        lines.append("| — | — | — | — | — | — | — | skipped / not run | — | — | — |")
    bad_prof = [r for r in prof_runs if not ((r.get("prof_split") or {}).get("prof_parse_ok"))]
    if bad_prof:
        lines.append(f"- Note: `{len(bad_prof)}` prof run(s) had incomplete `df2_draft` parse; raw unmatched/sample profiler lines are preserved in JSON (`prof_pass.runs[*].prof_split`).")

    lines += [
        "",
        "## 4. Default tree-mode spot-check (`B70_MUSE_DDTREE` unset, `B70_MUSE_PL_BYPASS=0`)",
        "",
        "| P | verify_cap | tok/s 0→1 | Δ tok/s % | accepted/step 0→1 | Δ accepted/step % | committed/step 0→1 | Δ ms/tok % | parity | status |",
        "|---:|---:|---|---:|---|---:|---|---:|---|---|",
    ]
    for t in (receipt.get("tree_spot") or {}).get("cells") or []:
        lines.append(
            f"| {t['P']} | {t['verify_cap']} | {_f(t.get('tok_s_0'), 2)}→{_f(t.get('tok_s_1'), 2)} | {_pct(t.get('tok_s_delta_pct'))} | "
            f"{_f(t.get('accepted_per_step_0'))}→{_f(t.get('accepted_per_step_1'))} | {_pct(t.get('accepted_per_step_delta_pct'))} | "
            f"{_f(t.get('committed_per_step_0'))}→{_f(t.get('committed_per_step_1'))} | {_pct(t.get('ms_per_tok_delta_pct'))} | "
            f"{t.get('parity_all_ok')} | {t.get('status')} |"
        )
    if not ((receipt.get("tree_spot") or {}).get("cells")):
        lines.append("| — | — | disabled (`--include-tree-spot \"\"`) | — | — | — | — | — | — | — |")

    ll = receipt.get("lossless_parity") or {}
    ll_runs = ll.get("runs") or []
    lines += [
        "",
        "## 4b. Dedicated Lossless FP16 exact-parity check (`--mode lossless --kv f16`, `B70_MUSE_DDTREE=0`, `B70_MUSE_PL_BYPASS=0`)",
        "",
        f"- All exact target-only greedy token ID parity: **`{ll.get('all_ok')}`** (`{sum(1 for r in ll_runs if (r.get('parity') or {}).get('ok'))}/{len(ll_runs)}` runs)",
        "",
        "| P | verify_cap | FULL_FORWARD | n_emitted | n_decoded | tok/s | accept/step | Exact oracle parity | First diff | Status |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in sorted(ll_runs, key=lambda x: (int(x.get("P", 0)), int(x.get("verify_cap", 0)), int(x.get("full_forward", 0)))):
        pr = r.get("parity") or {}
        lines.append(
            f"| {r.get('P')} | {r.get('verify_cap')} | {r.get('full_forward')} | {r.get('n_emitted')} | {r.get('n_decoded')} | "
            f"{_f(r.get('tok_s'), 2)} | {_f(r.get('accepted_per_step'))} | {pr.get('ok')} | {pr.get('first_mismatch_index')} | {r.get('status')} |"
        )
    if not ll_runs:
        lines.append("| — | — | — | — | — | — | — | disabled / not run | — | — |")

    obs = rec.get("observed") or {}
    th = rec.get("thresholds") or {}
    lines += [
        "",
        "## 5. Default-OFF recommendation gate (`recommend_default_flip`)",
        "",
        f"- **`recommend_default_flip`:** `{rec.get('recommend_default_flip', False)}` · **`recommendation`:** `{rec.get('recommendation', 'NA')}`",
        f"- Thresholds: min cell `tok/s` Δ% ≥ `{th.get('min_cell_tok_s_delta_pct')}`, median cell `tok/s` Δ% ≥ `{th.get('median_cell_tok_s_delta_pct')}`, "
        f"parity = `{th.get('parity')}`, faults = `{th.get('faults')}`.",
        f"- Observed: min cell `tok/s` Δ% = **`{_f(obs.get('min_cell_tok_s_delta_pct'), 2)}%`**, median = **`{_f(obs.get('median_cell_tok_s_delta_pct'), 2)}%`**, max = **`{_f(obs.get('max_cell_tok_s_delta_pct'), 2)}%`**.",
        "",
        "| Gate | Pass |",
        "|---|---|",
    ]
    for k, v in gates.items():
        lines.append(f"| `{k}` | `{v}` |")
    lines += ["", "**Reasons:**"] + [f"- {r}" for r in (rec.get("reasons") or [])]

    oracles = receipt.get("oracles") or []
    lines += [
        "",
        "## 6. Oracle and GPU fault audit",
        "",
        f"- Completed-run `TOTAL_NEW_GPU_FAULTS` = **`{receipt.get('TOTAL_NEW_GPU_FAULTS')}`** (target `0`), `journal_ok` = `{receipt.get('journal_ok')}` "
        f"(fail-closed `journalctl -k` cursor since campaign start, never re-baselined), `faults_clean` = `{receipt.get('faults_clean')}`.",
    ]
    if receipt.get("merged_from_two_parts") and (receipt["merged_from_two_parts"].get("timeout_kill_ccs_resets") or 0) > 0:
        mp = receipt["merged_from_two_parts"]
        lines.append(
            f"- **Continuous-window disclosure:** `0` faults across all `{mp.get('part1_runs')}` completed Part 1 runs and "
            f"`{mp.get('part2_tail_runs')}` Part 2 tail run(s); **`{mp.get('timeout_kill_ccs_resets')}` timeout-kill CCS engine reset(s)** "
            f"occurred when `timeout 5400` terminated the interrupted final kernel (see verbatim line under Merged provenance above)."
        )
    lines += [
        "",
        "| Oracle P | ctx | n_emitted | n_decoded | tok/s | tokens_sha256 | status |",
        "|---:|---:|---:|---:|---:|---|---|",
    ]
    for o in sorted(oracles, key=lambda x: int(x.get("P", 0))):
        lines.append(
            f"| {o.get('P')} | {o.get('ctx')} | {o.get('n_emitted')} | {o.get('n_decoded')} | {_f(o.get('tok_s'), 2)} | "
            f"`{o.get('tokens_sha256')}` | {o.get('status')} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------
# Live run execution (one fresh --serve process per run)
# --------------------------------------------------------------------------------------------------
def _read_stderr_file(client: Any) -> str:
    p = Path(client.stderr_path)
    if client.stderr_fh and not client.stderr_fh.closed:
        client.stderr_fh.flush()
    return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""


def execute_run(
    plan: PlannedRun,
    *,
    run_id: str,
    args: argparse.Namespace,
    binary: Path,
    model: Path,
    draft: Path,
    prompt_ids: Sequence[int] | None,
    oracle: dict[str, Any] | None,
    journal_guard: KernelJournalGuard,
    fault_state: dict[str, Any],
    log_dir: Path,
    client_factory: Callable[..., Any] | None = None,
    prompt_out: list[int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    """Execute one fresh process. Returns `(record, oracle_record_if_oracle, fatal_abort_reason_or_None)`.

    Fail-closed on: kernel journal fault/read failure, startup banner mismatch, missing DFlash-2 telemetry,
    @@READY mismatch, unreaped process, or non-exact greedy token parity. `B70_PROF=1` parse drift is NOT fatal.
    """
    eff_mode = plan.mode or args.mode
    eff_kv = plan.kv or args.kv
    cmd = build_serve_cmd(
        binary, model, card=int(args.card), ctx=plan.ctx, kv=eff_kv, mode=eff_mode,
        draft=draft if plan.drafted else None, spec=plan.verify_cap if plan.drafted else None,
    )
    env = build_muse_env(plan.full_forward, ddtree=(None if plan.tree else "0"), pl_bypass="0", prof=plan.prof, kv=eff_kv)
    rec: dict[str, Any] = {
        "run_id": run_id,
        "group": plan.group,
        "mode": eff_mode,
        "kv": eff_kv,
        "P": plan.P,
        "ctx": plan.ctx,
        "verify_cap": plan.verify_cap,
        "full_forward": int(plan.full_forward),
        "drafted": plan.drafted,
        "tree": plan.tree,
        "prof": plan.prof,
        "sched_pos": plan.sched_pos,
        "abba_block": plan.abba_block,
        "cmd": list(cmd),
        "env_overrides": {
            "B70_MUSE_DFLASH_FULL_FORWARD": env["B70_MUSE_DFLASH_FULL_FORWARD"],
            "B70_MUSE_DDTREE": env.get("B70_MUSE_DDTREE", "<unset>"),
            "B70_MUSE_PL_BYPASS": env["B70_MUSE_PL_BYPASS"],
            "B70_PROF": env["B70_PROF"],
        },
        "status": "running",
        "error": "",
        "parity": {"ok": True} if plan.is_oracle else None,
        "oracle_parity": True if plan.is_oracle else None,
        "oracle_first_diff_idx": None,
        "ready_line": "",
        "load_s": None,
        "banner_ok": False,
        "df2": None,
        "prof_decode": None,
        "prof_split": None,
        "token_ids": [],
        "gen_ids": [],
        "eos_tokens": [],
        "tokens_sha256": p0.sha_ids([]),
        "n_emitted": 0,
        "n_decoded": 0,
        "output_token_count": 0,
        "decode_ms": None,
        "prefill_ms": None,
        "prefill_tok_s": None,
        "steps": 0,
        "ms_per_step": None,
        "ms_per_tok": None,
        "tok_s": None,
        "accepted_per_step": None,
        "committed_per_step": None,
        "accept_rate": None,
        "guessed_tokens": 0,
        "accepted_tokens": 0,
        "NEW_FAULTS": 0,
        "TOTAL_NEW_GPU_FAULTS": fault_state["total_new_faults"],
        "close_info": None,
    }

    pre_lines = journal_guard.poll_lines(force=True)
    if pre_lines is None or pre_lines:
        msg = f"journal not clean before {run_id}: err={journal_guard.last_error}, faults={len(pre_lines or [])}"
        fault_state["journal_ok"] = fault_state["journal_ok"] and pre_lines is not None
        rec["status"] = "error"
        rec["error"] = msg
        rec["NEW_FAULTS"] = -1 if pre_lines is None else len(pre_lines)
        fault_state["total_new_faults"] = -1 if pre_lines is None else max(1, len(pre_lines))
        rec["TOTAL_NEW_GPU_FAULTS"] = fault_state["total_new_faults"]
        return rec, None, msg

    factory = client_factory or (lambda cmd_, env_, **kw: Muse590ServeClient(cmd_, env=env_, **kw))
    client: Any = None
    fatal_reason: str | None = None
    oracle_out: dict[str, Any] | None = None
    stderr_offset = 0

    try:
        client = factory(
            cmd, env,
            out_dir=log_dir, tag=run_id, startup_timeout_s=float(args.load_timeout_s),
            extra_abort_check=journal_guard.abort_reasons,
        )
        rec["load_s"] = getattr(client, "load_s", None)
        rec["ready_line"] = getattr(client, "ready_line", "")

        # Banner check on startup stderr first (fail fast before expensive prefill).
        startup_err = _read_stderr_file(client)
        b_errs_start = verify_full_forward_banner(startup_err, plan.full_forward)
        rf = parse_ready_fields(rec["ready_line"])
        ready_errs: list[str] = []
        if rf.get("ctx") is None or int(rf["ctx"]) != int(plan.ctx):
            ready_errs.append(f"@@READY ctx={rf.get('ctx')!r} != expected {plan.ctx}")
        exp_spec = "dflash2" if plan.drafted else "none"
        if rf.get("spec") is None or rf.get("spec") != exp_spec:
            ready_errs.append(f"@@READY spec={rf.get('spec')!r} != expected {exp_spec!r}")
        if rf.get("kv") is not None and rf.get("kv") != eff_kv:
            ready_errs.append(f"@@READY kv={rf.get('kv')!r} != expected {eff_kv!r}")
        if rf.get("mode") is not None and rf.get("mode") != eff_mode:
            ready_errs.append(f"@@READY mode={rf.get('mode')!r} != expected {eff_mode!r}")
        if b_errs_start or ready_errs:
            rec["status"] = "error"
            rec["error"] = "startup check failed: " + "; ".join(b_errs_start + ready_errs)
            fatal_reason = rec["error"]
        else:
            if plan.is_oracle and prompt_ids is None:
                prompt_ids = PromptBuilder(client.encode).build(plan.P)
                if prompt_out is not None:
                    prompt_out.extend(int(t) for t in prompt_ids)
            if prompt_ids is None or len(prompt_ids) != plan.P:
                raise RuntimeError(f"prompt_ids length {len(prompt_ids or [])} != planned P={plan.P}")

            client.command("R", "@@OK", timeout=float(args.timeout_s))
            if client.stderr_fh and not client.stderr_fh.closed:
                client.stderr_fh.flush()
            stderr_offset = os.fstat(client.stderr_fh.fileno()).st_size

            fed = _prefill_timed(client, prompt_ids, float(args.timeout_s))
            gen = _generate_timed(client, int(args.max_new), float(args.timeout_s))
            # Mandatory barrier: finish_request() writes DF2 + B70_PROF stderr AFTER @@DONE, before next reply.
            client.command("R", "@@OK", timeout=float(args.timeout_s))

            full_stderr = _read_stderr_file(client)
            stderr_path = Path(client.stderr_path)
            with stderr_path.open("rb") as fh:
                fh.seek(stderr_offset)
                raw_chunk = fh.read()
            chunk_text = raw_chunk.decode("utf-8", errors="replace")

            b_errs_full = verify_full_forward_banner(full_stderr, plan.full_forward)
            rec["banner_ok"] = not b_errs_full
            if b_errs_full:
                raise CampaignAbort("banner gate failed after request: " + "; ".join(b_errs_full))

            df2_recs = parse_df2_records(chunk_text)
            df2 = require_df2_record(chunk_text) if plan.drafted else (df2_recs[-1] if df2_recs else None)
            rec["df2"] = df2

            rec.update(compute_derived_metrics(
                decode_ms=float(gen["done_ms"]), n_emitted=len(gen["tokens"]), df2=df2, drafted=plan.drafted,
            ))
            rec["token_ids"] = [int(t) for t in gen["tokens"]]
            rec["gen_ids"] = list(rec["token_ids"])
            rec["eos_tokens"] = [int(t) for t in gen["eos_tokens"]]
            rec["tokens_sha256"] = p0.sha_ids(rec["token_ids"])
            rec["prefill_ms"] = round(float(fed["ms"]), 4) if fed.get("ms") is not None else None
            rec["prefill_tok_s"] = round(plan.P * 1000.0 / rec["prefill_ms"], 4) if rec["prefill_ms"] and rec["prefill_ms"] > 0 else None

            if plan.prof:
                pd = parse_prof_stderr(chunk_text)
                rec["prof_decode"] = {
                    k: v for k, v in pd.items()
                }
                rec["prof_split"] = compute_prof_split(pd, rec["ms_per_step"])

            if plan.is_oracle:
                rec["parity"] = {"ok": True, "is_oracle": True}
                rec["oracle_parity"] = True
                rec["oracle_first_diff_idx"] = None
                rec["status"] = "ok"
                oracle_out = rec
            else:
                if oracle is None or oracle.get("status") != "ok":
                    raise CampaignAbort(f"no valid target-only oracle for {eff_mode} P={plan.P} (fail closed)")
                par = verify_token_parity(
                    oracle["token_ids"], rec["token_ids"],
                    oracle_eos=oracle.get("eos_tokens"), cand_eos=rec["eos_tokens"],
                )
                rec["parity"] = par
                rec["oracle_parity"] = bool(par["ok"])
                rec["oracle_first_diff_idx"] = par.get("first_mismatch_index")
                if not par["ok"] and eff_mode == "lossless":
                    rec["status"] = "error"
                    rec["error"] = "exact greedy token parity FAILED (lossless): " + "; ".join(par["errors"])
                    fatal_reason = f"{run_id}: {rec['error']}"
                else:
                    rec["status"] = "ok"

    except Exception as exc:  # noqa: BLE001 - fail closed; journal re-audited below
        err = f"{type(exc).__name__}: {exc}"
        rec["error"] = (rec["error"] + " | " if rec["error"] else "") + err
        rec["status"] = "error"
        if fatal_reason is None:
            fatal_reason = f"{run_id}: {err}"

    finally:
        if client is not None:
            try:
                rec["close_info"] = client.close()
            except Exception as close_exc:  # noqa: BLE001
                close_fallback = p0._safe_close_client(client)
                rec["close_info"] = close_fallback
                rec["error"] = (rec["error"] + f" | close error: {close_exc}").strip(" |")
            if rec["close_info"].get("unreaped"):
                fatal_reason = fatal_reason or f"{run_id}: unreaped engine process after close"

    # Post-run fault audit (journal since fixed baseline + stderr + stdout, merged by p0 without double-count).
    post_lines = journal_guard.poll_lines(force=True)
    stderr_all = ""
    try:
        sp = Path(client.stderr_path) if client is not None else (Path(log_dir) / f"{run_id}.stderr.log")
        if sp.is_file():
            stderr_all = sp.read_text(encoding="utf-8", errors="replace")
    except OSError:
        stderr_all = ""
    local_faults = p0.count_fault_lines(stderr_all)
    if local_faults:
        fault_state.setdefault("stderr_faults", []).extend(local_faults)
    if client is not None and hasattr(client, "stdout_lines"):
        sf = p0.count_fault_lines("\n".join(client.stdout_lines or []))
        if sf:
            fault_state.setdefault("stdout_faults", []).extend(sf)

    if post_lines is None:
        fault_state["journal_ok"] = False
        rec["NEW_FAULTS"] = -1
        fault_state["total_new_faults"] = -1
        fatal_reason = fatal_reason or f"{run_id}: post-run journalctl -k read failed (fail closed): {journal_guard.last_error}"
    else:
        new_j_count = max(0, len(post_lines) - len(pre_lines))
        tot, clean = p0.combine_fault_total(
            journal_lines=post_lines,
            stderr_lines=fault_state.get("stderr_faults", []),
            stdout_lines=fault_state.get("stdout_faults", []),
        )
        rec["NEW_FAULTS"] = new_j_count + len(local_faults)
        fault_state["total_new_faults"] = tot if clean else max(tot, 1)
        if not clean or tot != 0 or new_j_count > 0:
            fault_state["total_new_faults"] = tot if tot != 0 else max(1, new_j_count + len(local_faults))
            fatal_reason = f"{run_id}: GPU fault audit non-clean (NEW_FAULTS={rec['NEW_FAULTS']}, total={tot})"
    rec["TOTAL_NEW_GPU_FAULTS"] = fault_state["total_new_faults"]

    if rec["status"] == "ok" and fatal_reason is not None:
        rec["status"] = "error"
    return rec, (rec if (oracle_out is not None and rec["status"] == "ok") else None), fatal_reason


# --------------------------------------------------------------------------------------------------
# Campaign driver
# --------------------------------------------------------------------------------------------------
def _aggregate_all_cells(
    runs: Sequence[dict[str, Any]],
    ctxs: Sequence[int],
    verify_caps: Sequence[int],
    abba_reps: int,
    include_tree_ps: Sequence[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expected_per_arm = abba_reps // 2
    chain_cells: list[dict[str, Any]] = []
    prof_all = [r for r in runs if r.get("group") == "chain_prof"]
    for p_len in ctxs:
        for cap in verify_caps:
            prs = [r for r in prof_all if r.get("P") == p_len and r.get("verify_cap") == cap]
            chain_cells.append(summarize_chain_cell(p_len, cap, runs, prs, expected_per_arm=expected_per_arm))
    tree_cells = [
        summarize_tree_spot_cell(p_len, cap, runs)
        for p_len in include_tree_ps
        for cap in verify_caps
    ]
    return chain_cells, tree_cells


def _refresh_receipt_fields(receipt: dict[str, Any], runs: list[dict[str, Any]], fault_state: dict[str, Any], *, fatal_error: str | None, final: bool) -> None:
    receipt["updated_utc"] = utc_now()
    receipt["runs"] = runs
    receipt["prof_pass"] = {"runs": [r for r in runs if r.get("group") == "chain_prof"]}
    receipt["oracles"] = [r for r in runs if r.get("group") == "oracle"]
    ll_oracles = [r for r in runs if r.get("group") == "lossless_oracle"]
    ll_runs = [r for r in runs if r.get("group") == "lossless_parity"]
    ll_ps = receipt.get("include_lossless_parity_values") or []
    expected_ll_runs = len(ll_ps) * len(receipt["verify_caps"]) * 2
    ll_ok = (
        (
            len(ll_oracles) >= len(ll_ps)
            and all(r.get("status") == "ok" for r in ll_oracles)
            and len(ll_runs) == expected_ll_runs
            and all(r.get("status") == "ok" and bool((r.get("parity") or {}).get("ok")) for r in ll_runs)
        )
        if ll_ps
        else True
    )
    receipt["lossless_parity"] = {
        "ctxs": list(ll_ps),
        "expected_runs": expected_ll_runs,
        "oracles": ll_oracles,
        "runs": ll_runs,
        "all_ok": bool(ll_ok),
    }

    total_faults = fault_state["total_new_faults"]
    receipt["TOTAL_NEW_GPU_FAULTS"] = total_faults
    receipt["journal_ok"] = bool(fault_state["journal_ok"])
    receipt["faults_clean"] = bool(fault_state["journal_ok"] and total_faults == 0)

    chain_cells, tree_cells = _aggregate_all_cells(
        runs, receipt["ctxs"], receipt["verify_caps"], receipt["abba_reps"], receipt["include_tree_spot_values"],
    )
    receipt["chain_abba"] = {"cells": chain_cells}
    receipt["tree_spot"] = {"cells": tree_cells}

    non_oracle = [r for r in runs if r.get("group") not in ("oracle", "lossless_oracle")]
    all_oracle_parity_ok = (
        all(r.get("parity") and r.get("parity", {}).get("ok") for r in non_oracle)
        and all(r.get("status") == "ok" for r in receipt["oracles"])
        and len(receipt["oracles"]) >= len(receipt["ctxs"])
    )
    completed_cells = [c for c in chain_cells if c.get("n_ok_arm0", 0) > 0 or c.get("n_ok_arm1", 0) > 0]
    all_within_rep = bool(completed_cells) and all(bool(c.get("within_arm_repeatable")) for c in completed_cells)
    if receipt.get("mode") == "lossless":
        exact_gate_ok: bool | None = all_oracle_parity_ok
    elif ll_ps:
        exact_gate_ok = bool(ll_ok)
    else:
        exact_gate_ok = False   # never certify lossless parity vacuously when --include-lossless-parity is empty

    expected_cells = len(receipt["ctxs"]) * len(receipt["verify_caps"])
    recommendation = build_recommendation(
        chain_cells,
        expected_cell_count=expected_cells,
        all_parity_ok=all_oracle_parity_ok,
        journal_ok=bool(fault_state["journal_ok"]),
        total_new_gpu_faults=total_faults,
        campaign_had_fatal_error=fatal_error is not None,
        all_within_arm_repeatable=all_within_rep,
        lossless_parity_ok=exact_gate_ok,
    )
    receipt["recommendation"] = recommendation
    receipt["recommend_default_flip"] = bool(recommendation["recommend_default_flip"])
    receipt["fatal_error"] = fatal_error

    if fatal_error is not None:
        receipt["overall_ok"] = False
        receipt["status"] = "failed_closed" if final else "running_failed"
    elif not final:
        receipt["overall_ok"] = False
        receipt["status"] = "running"
    else:
        non_prof_runs = [r for r in runs if r.get("group") not in ("prof_pass", "chain_prof")]
        all_non_prof_ok = bool(non_prof_runs) and all(r.get("status") == "ok" for r in non_prof_runs)
        all_prof_ok = all(r.get("status") == "ok" for r in receipt["prof_pass"]["runs"])
        receipt["overall_ok"] = bool(
            all_non_prof_ok and all_prof_ok and bool(exact_gate_ok) and all_within_rep
            and recommendation["gates"]["all_chain_cells_complete"]
            and receipt["faults_clean"] and receipt["journal_ok"]
        )
        receipt["status"] = "ok" if receipt["overall_ok"] else "incomplete_or_failed"


def run_campaign(args: argparse.Namespace, *, client_factory: Callable[..., Any] | None = None) -> tuple[int, dict[str, Any]]:
    ctxs = parse_int_list(args.ctxs, name="--ctxs", min_val=64, max_val=10_000_000)
    verify_caps = parse_int_list(args.verify_caps, name="--verify-caps", min_val=1, max_val=15)
    include_tree_ps = parse_int_list(args.include_tree_spot, name="--include-tree-spot", min_val=64, max_val=10_000_000, allow_empty=True)
    include_ll_ps = parse_int_list(
        getattr(args, "include_lossless_parity", DEFAULT_INCLUDE_LOSSLESS_PARITY),
        name="--include-lossless-parity", min_val=64, max_val=10_000_000, allow_empty=True,
    )
    if int(args.max_new) < 2:
        raise ValueError("--max-new must be >= 2 so decode executes steps and n_decoded >= 1")
    seq = abba_sequence(int(args.abba_reps))

    binary = Path(args.engine)
    if not binary.is_absolute() and not binary.is_file():
        binary = REPO_ROOT / binary
    model = Path(args.model)
    draft = Path(args.draft)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "issue": ISSUE_REF,
        "created_utc": utc_now(),
        "updated_utc": utc_now(),
        "status": "initializing",
        "overall_ok": False,
        "card": int(args.card),
        "engine": str(binary),
        "model": str(model),
        "draft": str(draft),
        "kv": args.kv,
        "mode": args.mode,
        "ctxs": ctxs,
        "verify_caps": verify_caps,
        "max_new": int(args.max_new),
        "abba_reps": int(args.abba_reps),
        "abba_order": [0, 1, 1, 0] if int(args.abba_reps) == 4 else seq[:4],
        "abba_sequence": seq,
        "include_tree_spot": args.include_tree_spot,
        "include_tree_spot_values": include_tree_ps,
        "include_lossless_parity": getattr(args, "include_lossless_parity", DEFAULT_INCLUDE_LOSSLESS_PARITY),
        "include_lossless_parity_values": include_ll_ps,
        "skip_prof": bool(args.skip_prof),
        "log_dir": str(log_dir),
        "scope": scope_documentation(),
        "recommend_default_flip": False,
    }

    fault_state: dict[str, Any] = {"total_new_faults": 0, "journal_ok": True, "stderr_faults": [], "stdout_faults": []}
    runs: list[dict[str, Any]] = []
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)

    try:
        journal_guard = KernelJournalGuard(fault_poll_s=float(args.fault_poll_s))
        base_lines = journal_guard.poll_lines(force=True)
        if base_lines is None or base_lines:
            raise CampaignAbort(f"kernel journal not clean/readable at campaign start (fail closed): {journal_guard.last_error} n={len(base_lines or [])}")
        journal_guard.cursor = journal_guard.journal.cursor  # explicit record of baseline cursor
    except Exception as exc:  # noqa: BLE001
        fault_state["journal_ok"] = False
        fault_state["total_new_faults"] = -1
        _refresh_receipt_fields(receipt, runs, fault_state, fatal_error=f"journalctl -k baseline failed: {exc}", final=True)
        receipt["status"] = "journal_unavailable"
        write_outputs(receipt, out_json, out_md)
        return 2, receipt

    fatal_error: str | None = None
    oracles_by_p: dict[int, dict[str, Any]] = {}
    ll_oracles_by_p: dict[int, dict[str, Any]] = {}
    prompt_cache: dict[int, list[int]] = {}
    seq_counter = 0

    def execute_or_build_prompt(plan: PlannedRun) -> bool:
        nonlocal seq_counter, fatal_error
        seq_counter += 1
        prompt_out: list[int] = []
        prompt_ids = prompt_cache.get(plan.P)
        oracle = ll_oracles_by_p.get(plan.P) if plan.group in ("lossless_oracle", "lossless_parity") else oracles_by_p.get(plan.P)
        tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"m590_{seq_counter:04d}_{plan.cell_key}_ff{plan.full_forward}_s{plan.sched_pos}")[:170]
        rec, oracle_rec, err = execute_run(
            plan, run_id=tag, args=args, binary=binary, model=model, draft=draft,
            prompt_ids=prompt_ids, oracle=oracle, journal_guard=journal_guard,
            fault_state=fault_state, log_dir=log_dir, client_factory=client_factory,
            prompt_out=prompt_out,
        )
        if prompt_out:
            prompt_cache[plan.P] = prompt_out
        runs.append(rec)
        if oracle_rec is not None:
            if plan.group == "lossless_oracle":
                ll_oracles_by_p[plan.P] = oracle_rec
            else:
                oracles_by_p[plan.P] = oracle_rec
        # In --mode speed chain_abba, fail closed immediately on within-arm nondeterminism.
        if err is None and plan.group == "chain_abba" and rec.get("status") == "ok":
            prior_same_arm = [
                r for r in runs[:-1]
                if r.get("group") == "chain_abba" and r.get("status") == "ok"
                and r.get("P") == plan.P and r.get("verify_cap") == plan.verify_cap
                and int(r.get("full_forward", -1)) == int(plan.full_forward)
            ]
            for pr in prior_same_arm:
                if pr.get("token_ids") != rec.get("token_ids") or pr.get("eos_tokens") != rec.get("eos_tokens"):
                    rec["status"] = "error"
                    rec["error"] = f"within-arm nondeterminism: tokens differ from earlier rep {pr.get('run_id')}"
                    err = f"{tag}: {rec['error']}"
                    break
        if err is not None:
            fatal_error = err
            _refresh_receipt_fields(receipt, runs, fault_state, fatal_error=fatal_error, final=False)
            receipt["status"] = "aborted_fail_closed"
            write_outputs(receipt, out_json, out_md)
            return False
        _refresh_receipt_fields(receipt, runs, fault_state, fatal_error=None, final=False)
        write_outputs(receipt, out_json, out_md)
        print(
            f"[#590] {plan.group} P={plan.P} cap={plan.verify_cap} ff={plan.full_forward} "
            f"tok/s={rec.get('tok_s')} accept/step={rec.get('accepted_per_step')} "
            f"oracle_parity={(rec.get('parity') or {}).get('ok')} first_diff={(rec.get('parity') or {}).get('first_mismatch_index')}",
            flush=True,
        )
        return True

    # 1. Primary chain ABBA matrix: oracle per P first, then every (verify_cap, ABBA block).
    stop = False
    for p_len in ctxs:
        if stop:
            break
        if p_len not in oracles_by_p:
            if not execute_or_build_prompt(PlannedRun(group="oracle", P=p_len, ctx=ctx_for_prompt(p_len, args.max_new), verify_cap=None, full_forward=0, drafted=False)):
                stop = True
                break
        for cap in verify_caps:
            for pos, ff in enumerate(seq):
                pl = PlannedRun(
                    group="chain_abba", P=p_len, ctx=ctx_for_prompt(p_len, args.max_new), verify_cap=cap,
                    full_forward=ff, drafted=True, tree=False, prof=False,
                    sched_pos=pos, abba_block=pos // 4,
                )
                if not execute_or_build_prompt(pl):
                    stop = True
                    break
            if stop:
                break

    # 2. Dedicated B70_PROF=1 breakdown pass (1 run per (P, verify_cap, full_forward)).
    if not stop and not args.skip_prof:
        for p_len in ctxs:
            if stop:
                break
            for cap in verify_caps:
                for ff in (0, 1):
                    pl = PlannedRun(
                        group="chain_prof", P=p_len, ctx=ctx_for_prompt(p_len, args.max_new), verify_cap=cap,
                        full_forward=ff, drafted=True, tree=False, prof=True, sched_pos=ff, abba_block=0,
                    )
                    if not execute_or_build_prompt(pl):
                        stop = True
                        break
                if stop:
                    break

    # 3. Optional default tree-mode spot-check (B70_MUSE_DDTREE unset, B70_MUSE_PL_BYPASS=0).
    if not stop and include_tree_ps:
        for p_len in include_tree_ps:
            if stop:
                break
            if p_len not in oracles_by_p:
                if not execute_or_build_prompt(PlannedRun(group="oracle", P=p_len, ctx=ctx_for_prompt(p_len, args.max_new), verify_cap=None, full_forward=0, drafted=False)):
                    stop = True
                    break
            for cap in verify_caps:
                for pos, ff in enumerate((0, 1)):
                    pl = PlannedRun(
                        group="tree_spot", P=p_len, ctx=ctx_for_prompt(p_len, args.max_new), verify_cap=cap,
                        full_forward=ff, drafted=True, tree=True, prof=False, sched_pos=pos, abba_block=0,
                    )
                    if not execute_or_build_prompt(pl):
                        stop = True
                        break
                if stop:
                    break

    # 4. Dedicated Lossless FP16 exact-parity check (--mode lossless --kv f16, strict target-only oracle parity).
    if not stop and include_ll_ps:
        for p_len in include_ll_ps:
            if stop:
                break
            if p_len not in ll_oracles_by_p:
                if not execute_or_build_prompt(
                    PlannedRun(
                        group="lossless_oracle", P=p_len, ctx=ctx_for_prompt(p_len, args.max_new),
                        verify_cap=None, full_forward=0, drafted=False, mode="lossless", kv="f16",
                    )
                ):
                    stop = True
                    break
            for cap in verify_caps:
                for pos, ff in enumerate((0, 1)):
                    pl = PlannedRun(
                        group="lossless_parity", P=p_len, ctx=ctx_for_prompt(p_len, args.max_new),
                        verify_cap=cap, full_forward=ff, drafted=True, tree=False, prof=False,
                        sched_pos=pos, abba_block=0, mode="lossless", kv="f16",
                    )
                    if not execute_or_build_prompt(pl):
                        stop = True
                        break
                if stop:
                    break

    # Final journal audit (never re-baseline cursor).
    try:
        final_lines = journal_guard.poll_lines(force=True)
    except Exception:  # noqa: BLE001
        final_lines = None
    if final_lines is None:
        fault_state["journal_ok"] = False
        fault_state["total_new_faults"] = -1
        fatal_error = fatal_error or "final journalctl -k audit failed (fail closed)"
    elif final_lines:
        tot, _ = p0.combine_fault_total(
            journal_lines=final_lines,
            stderr_lines=fault_state.get("stderr_faults", []),
            stdout_lines=fault_state.get("stdout_faults", []),
        )
        fault_state["total_new_faults"] = max(1, tot)
        fatal_error = fatal_error or f"final journal audit found {len(final_lines)} fault line(s) since baseline"

    _refresh_receipt_fields(receipt, runs, fault_state, fatal_error=fatal_error, final=True)
    write_outputs(receipt, out_json, out_md)
    return (0 if receipt["overall_ok"] else 1), receipt


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------
def default_model_path() -> str:
    return str(Path.home() / DEFAULT_MODEL_REL)


def default_draft_path() -> str:
    return str(Path.home() / DEFAULT_DRAFT_REL)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine", default=DEFAULT_BINARY, help="Path to b70_engine binary")
    ap.add_argument("--model", default=default_model_path(), help="Muse Glimmer target GGUF")
    ap.add_argument("--draft", default=default_draft_path(), help="DFlash-2 companion GGUF")
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON, help="Output JSON path (atomic .tmp + os.replace)")
    ap.add_argument("--out-md", default=DEFAULT_OUT_MD, help="Output Markdown path (atomic .tmp + os.replace)")
    ap.add_argument("--ctxs", default=",".join(str(x) for x in DEFAULT_CTXS), help="Comma-separated context prompt lengths P")
    ap.add_argument("--verify-caps", default=",".join(str(x) for x in DEFAULT_VERIFY_CAPS), help="Comma-separated verify caps (Muse --spec 1..15)")
    ap.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW, help="G2 max_new tokens per run (>=2)")
    ap.add_argument("--abba-reps", type=int, default=DEFAULT_ABBA_REPS, help="Total ABBA runs per (P, verify_cap) cell, multiple of 4 (4 -> 0,1,1,0)")
    ap.add_argument("--include-tree-spot", default=DEFAULT_INCLUDE_TREE_SPOT, help="Comma-separated P list for default tree-mode spot-check (empty string disables)")
    ap.add_argument("--include-lossless-parity", default=DEFAULT_INCLUDE_LOSSLESS_PARITY, help="Comma-separated P list for dedicated --mode lossless --kv f16 exact target-only parity check (empty string disables)")
    ap.add_argument("--skip-prof", action="store_true", help="Skip dedicated B70_PROF=1 draft/verify breakdown pass")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only offline self-test and exit (no GPU/subprocess/journalctl)")
    ap.add_argument("--card", type=int, default=0, help="GPU card index (default 0)")
    ap.add_argument("--kv", default="q8_0", choices=("q8_0", "f16"), help="Target KV format (default q8_0 with hybrid KV, matching 682 draft runs)")
    ap.add_argument("--mode", default="speed", choices=("speed", "lossless"), help="Quality mode (default speed)")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR, help="Per-run stderr/stdout log directory")
    ap.add_argument("--timeout-s", type=float, default=900.0, help="Per-request prefill/generate/barrier timeout in seconds")
    ap.add_argument("--load-timeout-s", type=float, default=900.0, help="Fresh --serve startup timeout in seconds")
    ap.add_argument("--fault-poll-s", type=float, default=15.0, help="Background journal poll interval (also forced before/after every run)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    rc, receipt = run_campaign(args)
    print(
        f"[#590] done status={receipt.get('status')} overall_ok={receipt.get('overall_ok')} "
        f"recommend_default_flip={receipt.get('recommend_default_flip')} "
        f"TOTAL_NEW_GPU_FAULTS={receipt.get('TOTAL_NEW_GPU_FAULTS')} out={args.out_json}",
        flush=True,
    )
    return int(rc)


# --------------------------------------------------------------------------------------------------
# CPU-only offline --self-test
# --------------------------------------------------------------------------------------------------
def self_test() -> int:
    failures: list[str] = []
    checks = 0

    def check(cond: bool, label: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(label)

    def expect_raises(exc_types: tuple[type[BaseException], ...], fn: Callable[[], Any], label: str) -> None:
        nonlocal checks
        checks += 1
        try:
            fn()
        except exc_types:
            return
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{label}: wrong exception {type(exc).__name__}: {exc}")
            return
        failures.append(f"{label}: did not raise {exc_types}")

    # 1. DFlash-2 parsing & derived metrics (including extra trailing fields and prefix list).
    sample_stderr = (
        "noise line\n"
        "[Muse] DFlash-2 steps=12 guessed=60 kept=36 prefix=4,3,2,1,0,0 tree_steps=0 bypass=0/0/0\n"
        "[Muse] something else\n"
    )
    rec = require_df2_record(sample_stderr)
    check(rec["steps"] == 12 and rec["guessed"] == 60 and rec["kept"] == 36 and rec["prefix"] == [4, 3, 2, 1, 0, 0],
          f"parse_df2_line fields exact: {rec}")
    check(len(parse_df2_records(sample_stderr)) == 1, "parse_df2_records count")
    expect_raises(ValueError, lambda: require_df2_record("no telemetry here"), "missing DFlash-2 fails closed")
    expect_raises(ValueError, lambda: parse_df2_line("[Muse] DFlash-2 steps=abc guessed=1"), "malformed DFlash-2 steps fails closed")

    m = compute_derived_metrics(decode_ms=1200.0, n_emitted=50, df2=rec, drafted=True)
    check(m["n_emitted"] == 50 and m["n_decoded"] == 49 and m["output_token_count"] == 50,
          "n_emitted vs n_decoded exact")
    check(abs(m["accepted_per_step"] - 3.0) < 1e-9 and abs(m["committed_per_step"] - 4.0) < 1e-9,
          "accepted_per_step=kept/steps and committed_per_step=(kept+steps)/steps")
    check(abs(m["accept_rate"] - 0.6) < 1e-9 and abs(m["ms_per_step"] - 100.0) < 1e-6, "accept_rate and ms_per_step exact")
    check(abs(m["tok_s"] - (49 * 1000.0 / 1200.0)) < 1e-3 and abs(m["ms_per_tok"] - 1200.0 / 49) < 1e-4,
          "tok_s and ms_per_tok derived from n_decoded and decode_ms")
    expect_raises(ValueError, lambda: compute_derived_metrics(decode_ms=100.0, n_emitted=10, df2=None, drafted=True),
                  "drafted metrics fail closed without df2")
    expect_raises(ValueError, lambda: compute_derived_metrics(
        decode_ms=100.0, n_emitted=10, df2={"steps": 0, "guessed": 0, "kept": 0}, drafted=True),
        "drafted metrics fail closed on steps=0")
    mo = compute_derived_metrics(decode_ms=500.0, n_emitted=50, df2=None, drafted=False)
    check(mo["n_decoded"] == 49 and mo["accepted_per_step"] is None, "oracle metrics do not require DFlash-2")

    # 2. Banner presence/absence positive and negative fail-closed cases.
    check(verify_full_forward_banner(FULL_FORWARD_BANNER_TEXT, 1) == [], "banner present passes for FF=1")
    check(bool(verify_full_forward_banner("[Muse] other line\n", 1)), "banner missing fails closed for FF=1")
    check(verify_full_forward_banner("[Muse] DFlash-2 int8 DPAS: on\n", 0) == [], "banner absent passes for FF=0")
    check(bool(verify_full_forward_banner(FULL_FORWARD_BANNER_TEXT, 0)), "banner present fails closed for FF=0")
    bad_rows = FULL_FORWARD_BANNER_TEXT.replace("block=16", "block=12")
    check(bool(verify_full_forward_banner(bad_rows, 1)), "banner with wrong block rows fails closed")

    # 3. Exact greedy token ID parity mismatch detection.
    par_ok = verify_token_parity([10, 11, 12, 13], [10, 11, 12, 13], oracle_eos=[], cand_eos=[])
    par_bad = verify_token_parity([10, 11, 12, 13], [10, 99, 12, 13])
    par_short = verify_token_parity([10, 11, 12, 13], [10, 11, 12])
    par_eos = verify_token_parity([10, 11], [10, 11], oracle_eos=[], cand_eos=[200])
    check(par_ok["ok"] and par_ok["exact_token_id_parity"], "identical greedy IDs pass parity")
    check(not par_bad["ok"] and par_bad["first_mismatch_index"] == 1 and par_bad["errors"], "mismatch index detected")
    check(not par_short["ok"] and par_short["first_mismatch_index"] == 3, "length-truncated parity rejected")
    check(not par_eos["ok"] and not par_eos["eos_parity"], "EOS signature mismatch rejected")

    # 4. ABBA sequence & pairing / delta math (`0,1,1,0` -> delta %).
    check(abba_sequence(4) == [0, 1, 1, 0], "abba_sequence(4) == [0, 1, 1, 0]")
    check(abba_sequence(8) == [0, 1, 1, 0, 0, 1, 1, 0] and abba_sequence(8).count(1) == 4, "abba_sequence(8) balanced")
    expect_raises(ValueError, lambda: abba_sequence(3), "non-multiple-of-4 abba_reps rejected")
    ns_abba = build_parser().parse_args([])
    check(ns_abba.abba_reps == 4 and abba_sequence(ns_abba.abba_reps) == [0, 1, 1, 0], "CLI default --abba-reps 4 -> (0,1,1,0)")

    synth_runs = []
    # sched_pos 0,3 -> FF=0; sched_pos 1,2 -> FF=1. Drift +10% on 4th run cancels in pair means.
    vals_by_pos = {0: 100.0, 1: 120.0, 2: 110.0, 3: 100.0}
    for pos, ff in enumerate([0, 1, 1, 0]):
        tps = vals_by_pos[pos]
        synth_runs.append({
            "run_id": f"r{pos}", "group": "chain_abba", "P": 8192, "verify_cap": 3, "full_forward": ff,
            "sched_pos": pos, "status": "ok", "parity": {"ok": True},
            "tok_s": tps, "ms_per_tok": 1000.0 / tps * 100.0, "ms_per_step": 200.0 - (ff * 20.0),
            "accepted_per_step": 4.0, "committed_per_step": 5.0,
        })
    synth_prof = [
        {"run_id": "p0", "group": "chain_prof", "P": 8192, "verify_cap": 3, "full_forward": 0, "status": "ok",
         "prof_split": {"draft_ms_per_step": 40.0, "verify_ms_per_step": 200.0, "df2_commit_ms_per_step": 5.0}},
        {"run_id": "p1", "group": "chain_prof", "P": 8192, "verify_cap": 3, "full_forward": 1, "status": "ok",
         "prof_split": {"draft_ms_per_step": 30.0, "verify_ms_per_step": 210.0, "df2_commit_ms_per_step": 5.0}},
    ]
    cell = summarize_chain_cell(8192, 3, synth_runs, synth_prof, expected_per_arm=2)
    check(cell["complete"] and cell["parity_all_ok"] and cell["n_ok_arm0"] == 2 and cell["n_ok_arm1"] == 2, "ABBA cell complete")
    # arm0 mean tok_s = (100+100)/2 = 100; arm1 mean = (120+110)/2 = 115 -> +15%.
    check(abs(cell["delta_pct"]["tok_s"] - 15.0) < 1e-6, f"ABBA tok/s delta = +15%: {cell['delta_pct']['tok_s']}")
    # arm0 mean ms/step = 200, arm1 mean = 180 -> -10%.
    check(abs(cell["delta_pct"]["ms_per_step"] - (-10.0)) < 1e-6, "ABBA ms/step delta = -10%")
    check(abs(cell["delta_pct"]["draft_ms"] - (-25.0)) < 1e-6 and abs(cell["delta_pct"]["verify_ms"] - 5.0) < 1e-6,
          "draft_ms / verify_ms deltas computed from prof pass only (-25%, +5%)")
    check(abs(cell["delta_pct"]["accepted_per_step"] - 0.0) < 1e-6 and cell["delta_pct"]["committed_per_step"] == 0.0,
          "accepted/step and committed/step deltas present in ABBA summary")
    check(all(k in cell["delta_pct"] for k in ("tok_s", "ms_per_tok", "draft_ms", "verify_ms", "accepted_per_step", "committed_per_step")),
          "all six Track 1C delta keys present")
    # Pure B70_PROF=0 isolation: if prof_runs are passed with huge tok_s, cell tok_s must not change.
    cell_no_prof = summarize_chain_cell(8192, 3, synth_runs, [], expected_per_arm=2)
    check(cell_no_prof["delta_pct"]["tok_s"] == cell["delta_pct"]["tok_s"], "ABBA tok/s never contaminated by B70_PROF=1 pass")

    # Incomplete / failed arm fails completeness gate.
    bad_cell = summarize_chain_cell(8192, 3, synth_runs[:3], [], expected_per_arm=2)
    check(not bad_cell["complete"], "incomplete ABBA cell flagged incomplete")

    # 5. `[B70_PROF]` `df2_draft` parsing (production bucket format + span fallback + malformed fallback).
    prof_text = (
        "\n[B70_PROF:muse_decode] steps=12 tokens=48 (4.00 tok/step) | wall=240.000 ms/step (60.000 ms/tok) | "
        "gpu_span=230.000 ms/step | gpu_busy=220.000 ms/step (95.7% of span) | span-busy=10.000 ms/step "
        "(tp_sync=0.000 + idle_gaps=10.000) | host_outside_gpu=10.000 ms/step | launches=120.0/step\n"
        f"[B70_PROF:muse_decode] {'bucket':<24s} {'ms/step':>9s} {'ms/tok':>9s} {'%wall':>7s} {'lnch/stp':>8s} {'us/lnch':>9s} {'GB/s':>9s}\n"
        f"[B70_PROF:muse_decode] {'attention':<24s} {110.0:9.3f} {27.5:9.3f} {45.83:6.2f}% {12.0:8.1f} {9166.67:9.2f} {100.0:9.1f}\n"
        f"[B70_PROF:muse_decode] {'df2_draft':<24s} {48.5:9.3f} {12.125:9.3f} {20.21:6.2f}% {5.0:8.1f} {9700.0:9.2f} {0.0:9.1f}\n"
        f"[B70_PROF:muse_decode] {'df2_commit':<24s} {6.25:9.3f} {1.563:9.3f} {2.60:6.2f}% {2.0:8.1f} {3125.0:9.2f} {0.0:9.1f}\n"
    )
    pp = parse_prof_stderr(prof_text)
    check(pp["ok"] and abs(pp["draft_ms_per_step"] - 48.5) < 1e-6 and pp["draft_source"] == "bucket",
          f"production df2_draft bucket row parsed: {pp['draft_ms_per_step']}")
    check(abs(pp["df2_commit_ms_per_step"] - 6.25) < 1e-6 and abs(pp["prof_wall_ms_per_step"] - 240.0) < 1e-6,
          "df2_commit and muse_decode wall ms/step parsed")
    ps = compute_prof_split(pp, 245.0)
    check(ps["draft_ms_per_step"] == 48.5 and abs(ps["verify_ms_per_step"] - 191.5) < 1e-6 and ps["prof_parse_ok"],
          f"prof split draft vs verify residual correct: {ps['verify_ms_per_step']}")
    span_text = (
        "[B70_PROF:muse_decode] steps=4 tokens=16 (4.00 tok/step) | wall=200.000 ms/step (50.000 ms/tok) | gpu_span=190.000 ms/step | gpu_busy=180.000 ms/step (94.7% of span)\n"
        f"[B70_PROF:muse_decode:spans] {'df2_draft':<24s} {40.0:9.3f} {10.0:9.3f} {1.0:8.1f} {40000.0:9.2f}\n"
    )
    pps = parse_prof_stderr(span_text)
    check(pps["ok"] and pps["draft_ms_per_step"] == 40.0 and pps["draft_source"] == "span", "df2_draft :spans fallback parsed")
    drift_prof = parse_prof_stderr("[B70_PROF:muse_decode] df2_draft weird-format without numbers\n")
    ps_drift = compute_prof_split(drift_prof, 100.0)
    check(not ps_drift["prof_parse_ok"] and ps_drift["draft_ms_per_step"] is None
          and len(ps_drift["unparsed_df2_lines"]) == 1, "prof format drift fails gracefully with raw unmatched lines")

    # 6. `$HOME` redaction and `allow_nan=False` strict serialization + atomic writes.
    with tempfile.TemporaryDirectory(prefix="m590_selftest_") as td:
        oj = Path(td) / "out.json"
        om = Path(td) / "out.md"
        fake_receipt = {
            "overall_ok": True, "TOTAL_NEW_GPU_FAULTS": 0, "recommend_default_flip": False,
            "recommendation": build_recommendation([], expected_cell_count=12, all_parity_ok=True, journal_ok=True, total_new_gpu_faults=0, campaign_had_fatal_error=False),
            "chain_abba": {"cells": []}, "tree_spot": {"cells": []}, "prof_pass": {"runs": []}, "oracles": [],
            "paths": {"engine": "/home/someuser/build/b70_engine", "nested": [Path.home() / "m.gguf", ("/home/steve/x",)]},
        }
        write_outputs(fake_receipt, oj, om)
        jtxt = oj.read_text(encoding="utf-8")
        mtxt = om.read_text(encoding="utf-8")
        check("/home/" not in jtxt and "/home/" not in mtxt and str(Path.home()) not in jtxt and "$HOME" in jtxt,
              "$HOME redaction applied recursively to JSON and MD")
        loaded = json.loads(jtxt)
        check(loaded["paths"]["engine"] == "$HOME/build/b70_engine" and loaded["recommend_default_flip"] is False,
              "strict JSON round-trip and $HOME replacement exact")
        check(not (oj.parent / (oj.name + ".tmp")).exists() and not (om.parent / (om.name + ".tmp")).exists(),
              "atomic .tmp files cleaned/replaced (no leftover .tmp)")
        prev_j = oj.read_bytes()
        prev_m = om.read_bytes()
        nan_rec = dict(fake_receipt, bad=float("nan"))
        expect_raises(ValueError, lambda: write_outputs(nan_rec, oj, om), "allow_nan=False rejects NaN")
        inf_rec = dict(fake_receipt, bad=float("inf"))
        expect_raises(ValueError, lambda: write_outputs(inf_rec, oj, om), "allow_nan=False rejects Infinity")
        check(oj.read_bytes() == prev_j and om.read_bytes() == prev_m, "failed NaN/Inf write preserves prior outputs")

    # 7. Retry-safe poll slice loop on transient `TimeoutError` (and deadline expiry fail-closed).
    class FakeClient:
        def __init__(self, seq: list[Any]) -> None:
            self._seq = list(seq)
            self.abort_check = None
            self.sent: list[str] = []

        def send(self, msg: str) -> None:
            self.sent.append(msg)

        def receive_line(self, _dl: float) -> tuple[bytes, int]:
            item = self._seq.pop(0) if self._seq else TimeoutError("idle")
            if isinstance(item, Exception):
                raise item
            return item, time.monotonic_ns()

    fc_p = FakeClient([TimeoutError("s1"), TimeoutError("s2"), b"@@FED 5 77 12.50 restored=0 eval=5 restore_ms=0.00\n"])
    fed = _prefill_timed(fc_p, [1, 2, 3, 4, 5], 5.0)
    fc_g = FakeClient([
        TimeoutError("s1"), b"@@TOK 100\n", TimeoutError("s2"), b"@@TOK 101\n",
        TimeoutError("s3"), b"@@DONE 2 15.50 reason=length\n",
    ])
    gen = _generate_timed(fc_g, 2, 5.0)
    check(fed["ok"] and fed["n"] == 5 and gen["tokens"] == [100, 101] and gen["done_n"] == 2 and gen["done_ms"] == 15.5,
          "_prefill_timed/_generate_timed retry cleanly across multiple 0.5s TimeoutError slices")
    fc_eos = FakeClient([b"@@EOS 200008\n", TimeoutError("s"), b"@@DONE 0 3.00\n"])
    ge = _generate_timed(fc_eos, 8, 5.0)
    check(ge["eos_tokens"] == [200008] and ge["tokens"] == [] and ge["done_n"] == 0, "@@EOS handled cleanly alongside @@DONE")

    # Expiry test with controlled monotonic clock (zero sleeping).
    fake_now = [1000.0]
    with mock.patch.object(time, "monotonic", side_effect=lambda: fake_now[0]):
        class AlwaysTimeoutClient(FakeClient):
            def receive_line(self, dl: float) -> tuple[bytes, int]:
                fake_now[0] += 0.5
                raise TimeoutError("slice timeout")
        exp_fc = AlwaysTimeoutClient([])
        expect_raises(TimeoutError, lambda: _prefill_timed(exp_fc, [1, 2], 1.0), "prefill raises at overall deadline (not first slice)")
        exp_g = AlwaysTimeoutClient([])
        expect_raises(TimeoutError, lambda: _generate_timed(exp_g, 4, 1.0), "generate raises at overall deadline (not first slice)")
    expect_raises(RuntimeError, lambda: _prefill_timed(FakeClient([b"@@ERR oom\n"]), [1], 2.0), "prefill @@ERR fails")
    expect_raises(RuntimeError, lambda: _generate_timed(FakeClient([b"@@TOK 1\n", b"@@DONE 2 10.0\n"]), 2, 2.0), "@@DONE count mismatch fails")

    # 8. CLI command / env contracts (no GPU).
    cmd_or = build_serve_cmd("eng", "mod.gguf", card=0, ctx=12288, kv="q8_0", mode="speed")
    check("--draft" not in cmd_or and "--spec" not in cmd_or and "--mtp" in cmd_or and cmd_or[-1] == "--serve",
          "target-only oracle command has no --draft/--spec and uses --mtp 0 + --serve")
    check(cmd_or[cmd_or.index("--temp") + 1] == "0" and cmd_or[cmd_or.index("--top-k") + 1] == "1", "oracle temp=0 top-k=1")
    cmd_dr = build_serve_cmd("eng", "mod.gguf", card=0, ctx=12288, kv="q8_0", mode="speed", draft="df.gguf", spec=5)
    check("--draft" in cmd_dr and cmd_dr[cmd_dr.index("--spec") + 1] == "5" and "--spec-stats" not in cmd_dr and cmd_dr[-1] == "--serve",
          "drafted command uses --draft --spec without nonexistent --spec-stats CLI flag")
    env_tree = build_muse_env(1, ddtree=None, pl_bypass="0", prof=False)
    check("B70_MUSE_DDTREE" not in env_tree and env_tree["B70_MUSE_PL_BYPASS"] == "0"
          and env_tree["B70_MUSE_DFLASH_FULL_FORWARD"] == "1" and env_tree["B70_PROF"] == "0",
          "tree spot env leaves B70_MUSE_DDTREE unset and PL_BYPASS=0")
    env_chain = build_muse_env(0, ddtree="0", pl_bypass="0", prof=False)
    check(env_chain["B70_MUSE_DDTREE"] == "0" and env_chain["B70_MUSE_DFLASH_FULL_FORWARD"] == "0" and env_chain["B70_PROF"] == "0",
          "primary chain env pins DDTREE=0 PL_BYPASS=0 PROF=0")

    # 9. Recommendation gate: only flags True on clear consistent matrix-wide speedup.
    def _mk_cell(tok_delta: float) -> dict[str, Any]:
        return {"complete": True, "delta_pct": {"tok_s": tok_delta}}

    good_rec = build_recommendation(
        [_mk_cell(6.0) for _ in range(12)], expected_cell_count=12, all_parity_ok=True, journal_ok=True,
        total_new_gpu_faults=0, campaign_had_fatal_error=False,
    )
    mixed_rec = build_recommendation(
        [_mk_cell(8.0) for _ in range(11)] + [_mk_cell(-1.0)], expected_cell_count=12, all_parity_ok=True,
        journal_ok=True, total_new_gpu_faults=0, campaign_had_fatal_error=False,
    )
    tiny_rec = build_recommendation(
        [_mk_cell(1.5) for _ in range(12)], expected_cell_count=12, all_parity_ok=True, journal_ok=True,
        total_new_gpu_faults=0, campaign_had_fatal_error=False,
    )
    fault_rec = build_recommendation(
        [_mk_cell(6.0) for _ in range(12)], expected_cell_count=12, all_parity_ok=True, journal_ok=True,
        total_new_gpu_faults=1, campaign_had_fatal_error=False,
    )
    parity_rec = build_recommendation(
        [_mk_cell(6.0) for _ in range(12)], expected_cell_count=12, all_parity_ok=False, journal_ok=True,
        total_new_gpu_faults=0, campaign_had_fatal_error=False,
    )
    check(good_rec["recommend_default_flip"] is True, "clear consistent matrix speedup flags recommend_default_flip=True")
    check(mixed_rec["recommend_default_flip"] is False and tiny_rec["recommend_default_flip"] is False,
          "regression in one cell or tiny sub-threshold margin keeps default OFF")
    check(fault_rec["recommend_default_flip"] is False and parity_rec["recommend_default_flip"] is False,
          "fault or parity mismatch blocks recommend_default_flip")

    # 10. Forward geometry mirror & journal guard fail-closed on read failure.
    g_off = mirror_forward_geometry(False, 5, 64, 12000)
    g_on = mirror_forward_geometry(True, 5, 64, 12000)
    check(g_off["forward_rows"] == 6 and g_on["forward_rows"] == 16 and g_on["verify_cap"] == 5 and g_on["unused_tail"] == 10,
          "forward geometry mirror: FF=0 rows=6 vs FF=1 rows=16 with verify_cap=5")
    jg_bad = KernelJournalGuard(journal=type("J", (), {"cursor": "c", "since_cursor": lambda self: None})())
    check(jg_bad.poll_lines(force=True) is None and jg_bad.abort_reasons(), "journal read failure is fail-closed")
    jg_dirty = KernelJournalGuard(journal=type("J", (), {"cursor": "c", "since_cursor": lambda self: ["Fault response"]})())
    check(bool(jg_dirty.abort_reasons()), "journal fault line triggers abort reason")

    # 11. Mode-aware parity gate (Speed tolerates M>=4 vs M=1 drift, fails closed on within-arm nondeterminism;
    #     Lossless fails closed on any single token mismatch against target-only oracle).
    def _mk_speed_run(pos: int, ff: int, toks: list[int], oracle_ok: bool, first_diff: int | None) -> dict[str, Any]:
        return {
            "group": "chain_abba", "P": 16384, "verify_cap": 3, "full_forward": ff, "sched_pos": pos,
            "status": "ok", "token_ids": toks, "eos_tokens": [], "tokens_sha256": p0.sha_ids(toks),
            "parity": {"ok": oracle_ok, "first_mismatch_index": first_diff},
            "tok_s": 80.0 + ff, "ms_per_tok": 12.5, "ms_per_step": 40.0,
            "accepted_per_step": 2.5, "committed_per_step": 3.5, "accept_rate": 0.8,
        }

    drift_cell = summarize_chain_cell(16384, 3, [
        _mk_speed_run(0, 0, [1, 2, 3, 9], False, 3),
        _mk_speed_run(1, 1, [1, 2, 3, 9], False, 3),
        _mk_speed_run(2, 1, [1, 2, 3, 9], False, 3),
        _mk_speed_run(3, 0, [1, 2, 3, 9], False, 3),
    ], [], expected_per_arm=2)
    check(drift_cell["within_arm_repeatable"] is True and drift_cell["cross_arm_parity"] is True
          and drift_cell["oracle_parity_all_ok"] is False
          and drift_cell["oracle_first_diff_indices"]["arm0"] == [3, 3],
          "Speed cell tracks oracle drift without breaking within-arm/cross-arm parity")
    nondet_cell = summarize_chain_cell(16384, 3, [
        _mk_speed_run(0, 0, [1, 2, 3, 9], False, 3),
        _mk_speed_run(1, 1, [1, 2, 3, 9], False, 3),
        _mk_speed_run(2, 1, [1, 2, 3, 8], False, 3),
        _mk_speed_run(3, 0, [1, 2, 3, 9], False, 3),
    ], [], expected_per_arm=2)
    check(nondet_cell["within_arm_repeatable"] is False and nondet_cell["cross_arm_parity"] is False,
          "within-arm nondeterminism detected")
    nondet_rec = build_recommendation(
        [_mk_cell(6.0) for _ in range(12)], expected_cell_count=12, all_parity_ok=False, journal_ok=True,
        total_new_gpu_faults=0, campaign_had_fatal_error=False,
        all_within_arm_repeatable=False, lossless_parity_ok=True,
    )
    ll_bad_rec = build_recommendation(
        [_mk_cell(6.0) for _ in range(12)], expected_cell_count=12, all_parity_ok=False, journal_ok=True,
        total_new_gpu_faults=0, campaign_had_fatal_error=False,
        all_within_arm_repeatable=True, lossless_parity_ok=False,
    )
    speed_ok_ll_ok_rec = build_recommendation(
        [_mk_cell(6.0) for _ in range(12)], expected_cell_count=12, all_parity_ok=False, journal_ok=True,
        total_new_gpu_faults=0, campaign_had_fatal_error=False,
        all_within_arm_repeatable=True, lossless_parity_ok=True,
    )
    check(nondet_rec["recommend_default_flip"] is False and ll_bad_rec["recommend_default_flip"] is False
          and speed_ok_ll_ok_rec["recommend_default_flip"] is True,
          "gate requires lossless_parity_ok and within_arm_repeatable (not Speed M>=4 vs M=1 oracle equality)")

    # Mocked end-to-end campaign check for Speed oracle drift (passes) vs Lossless mismatch (aborts) vs within-arm nondet (aborts).
    def _make_mock_factory(mode_behavior: str) -> Callable[..., Any]:
        seen: dict[tuple[int, bool], int] = {}

        class MockServe:
            def __init__(self, cmd: Any, env: dict[str, str], *, out_dir: Path, tag: str, **_kw: Any) -> None:
                self.env = env
                self.cmd = list(cmd)
                self.stderr_path = Path(out_dir) / f"{tag}.stderr.log"
                self.stderr_path.parent.mkdir(parents=True, exist_ok=True)
                self.stdout_lines: list[str] = []
                self._buf: list[bytes] = []
                self._is_lossless = self.cmd[self.cmd.index("--mode") + 1] == "lossless"
                self._is_drafted = "--draft" in self.cmd
                self._ff = int(env.get("B70_MUSE_DFLASH_FULL_FORWARD", "0"))
                self.load_s = 0.01
                kv_s = "f16" if self._is_lossless else "q8_0"
                sp_s = "dflash2" if self._is_drafted else "none"
                ctx_s = self.cmd[self.cmd.index("--ctx") + 1]
                self.ready_line = f"@@READY ctx={ctx_s} kv={kv_s} spec={sp_s}"
                banner = (FULL_FORWARD_BANNER_TEXT + "\n") if self._ff == 1 else ""
                self.stderr_fh = self.stderr_path.open("a+", encoding="utf-8")
                if banner:
                    self.stderr_fh.write(banner)
                    self.stderr_fh.flush()

            def encode(self, text: str) -> list[int]:
                return [1 + (i % 50) for i in range(max(1, len(text.split())))]

            def command(self, cmd_line: str, expected_prefix: str, timeout: float = 30.0) -> str:
                _ = (cmd_line, timeout)
                return f"{expected_prefix}"

            def send(self, msg: str) -> None:
                if msg.startswith("F "):
                    self._buf.append(b"@@FED 8192 10 20.0 restored=0 eval=8192 restore_ms=0.0\n")
                elif msg.startswith("G2 "):
                    n = int(msg.split()[1])
                    toks = [100 + i for i in range(n)]
                    if not self._is_lossless and self._is_drafted and mode_behavior == "speed_drift":
                        toks[2] = 999  # M>=4 differs from M=1 oracle, consistently across both arms & reps
                    elif not self._is_lossless and self._is_drafted and mode_behavior == "speed_nondet":
                        key = (self._ff, self._is_drafted)
                        seen[key] = seen.get(key, 0) + 1
                        toks[2] = 999 if seen[key] >= 2 else 888
                    elif self._is_lossless and self._is_drafted and mode_behavior == "lossless_bad":
                        toks[1] = 777
                    for t in toks:
                        self._buf.append(f"@@TOK {t}\n".encode())
                    self._buf.append(f"@@DONE {n} 100.0 reason=length\n".encode())
                    if self._is_drafted:
                        self.stderr_fh.write("[Muse] DFlash-2 steps=4 guessed=12 kept=8 prefix=4,2,2,0\n")
                        self.stderr_fh.flush()

            def receive_line(self, _dl: float) -> tuple[bytes, int]:
                return self._buf.pop(0), time.monotonic_ns()

            def close(self) -> dict[str, Any]:
                if self.stderr_fh and not self.stderr_fh.closed:
                    self.stderr_fh.close()
                return {"unreaped": False, "rc": 0}

        return MockServe

    with tempfile.TemporaryDirectory() as td:
        for beh, exp_rc, exp_ok, exp_err_sub in (
            ("speed_drift", 0, True, None),
            ("speed_nondet", 1, False, "within-arm nondeterminism"),
            ("lossless_bad", 1, False, "exact greedy token parity FAILED (lossless)"),
        ):
            margs = build_parser().parse_args([
                "--engine", "eng", "--model", "mod", "--draft", "df",
                "--ctxs", "8192", "--verify-caps", "3", "--max-new", "8", "--abba-reps", "4",
                "--include-tree-spot", "", "--include-lossless-parity", "8192", "--skip-prof",
                "--log-dir", str(Path(td) / f"logs_{beh}"),
                "--out-json", str(Path(td) / f"{beh}.json"),
                "--out-md", str(Path(td) / f"{beh}.md"),
            ])
            fake_j = type("FJ", (), {"cursor": "c0", "since_cursor": lambda self: []})()
            with mock.patch.object(p0, "FaultJournal", return_value=fake_j):
                rc_m, rec_m = run_campaign(margs, client_factory=_make_mock_factory(beh))
            err_ok = (exp_err_sub is None and rec_m.get("fatal_error") is None) or (
                exp_err_sub is not None and exp_err_sub in str(rec_m.get("fatal_error") or "")
            )
            check(rc_m == exp_rc and rec_m["overall_ok"] is exp_ok and err_ok,
                  f"mock campaign {beh}: rc={rc_m} overall_ok={rec_m['overall_ok']} fatal={rec_m.get('fatal_error')!r}")

    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        print(f"SELF-TEST FAILED: {len(failures)}/{checks} checks failed", file=sys.stderr)
        return 1
    print(f"SELF-TEST PASS: {checks} CPU-only checks passed (0 GPU, 0 subprocess, 0 journalctl, 0 model files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
