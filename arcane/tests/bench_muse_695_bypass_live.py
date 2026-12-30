#!/usr/bin/env python3
"""Track 2 live Card-0 verification harness for #695 (Muse WindowBypass prompt-lookup bypass).

Live mode (GPU, Card 0 by default; never run by --self-test):
  python3 -B arcane/tests/bench_muse_695_bypass_live.py --out-dir /tmp/wave695_live

CPU-only offline self-test (zero GPU, zero journalctl, zero model files):
  python3 -B arcane/tests/bench_muse_695_bypass_live.py --self-test

Engine facts verified against this repo's sources:
  * b70_engine has NO `--spec-stats` CLI flag (`--serve` calls `eng.set_spec_stats(true)` unconditionally at
    arcane/tools/b70_engine.cpp:2578). Passing `--spec-stats` would fail with `ERROR: unknown option`. All requests
    here use `--serve`, so per-request `[Muse] DFlash-2 ... bypass=<steps>/<guessed>/<kept>` lines are enabled.
  * Muse rejects `--spec 0` on the CLI (`--spec` requires `--draft` and depth 1..15). Ordinary target-only `--spec 0`
    greedy decoding is therefore expressed as NO `--draft`, NO `--spec`, and `--mtp 0`.
  * `bypass_proposal_bound` (muse_glimmer_graph.hpp:131) is:
        if (!pl_bypass_env || !has_assistant) return 0;
        cap = min(depth, max_new - 1, ctx - pos - 1);  if (cap <= 0) return 0;
        return min(bypass_proposal_cap(cap, ...ddtree nodes...), df2::proposals=15);
    where explicit DDTree node ceilings cap `cap` at `ddtree_nodes_cfg` (NODES=1 caps proposals to 1, not 0).
  * The DFlash-2 summary line is printed in `finish_request_impl` AFTER `@@DONE` is flushed on stdout. Every request
    here runs a synchronous `R` barrier after `@@DONE` before reading the stderr byte slice, eliminating that race.
  * `bypass=<steps>/<guessed>/<kept>` carries AGGREGATE counters over all bypass steps in the request. The harness
    gates the aggregate average (`avg_guessed_per_bypass_step <= initial_bound`) plus a total remaining-token cap;
    aggregate counters cannot prove an individual per-step bound (e.g. `3+1` at `NODES=2` averages `2.0`).
  * Reference cell runs target-only greedy via `--mtp 0` with NO `--draft` and NO `--spec` (Muse rejects CLI `--spec 0`).
  * When `B70_MUSE_PL_BYPASS=0`, the DFlash-2 line omits `bypass=...` entirely (parsed as zero bypass steps with
    `has_bypass_field=False`, and bound `0`). Malformed or empty `bypass=` is rejected with `ValueError`, never
    treated as absent-on-rollback. When `max_new=1` consumes only the prefilled pending token, zero decode steps
    run and no DFlash-2 line is printed at all (legitimate `cap=0` exception).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import bench_wave_p0_cancel_live as p0  # noqa: E402  (stdlib + repo serve helpers; no GPU touched on import)

ARCANE_DIR = TESTS_DIR.parent
REPO_ROOT = ARCANE_DIR.parent
DEFAULT_BINARY = "arcane/build/b70_engine"
DEFAULT_MODEL = ("/home/steve/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/"
                 "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
DEFAULT_DRAFT = ("/home/steve/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/"
                 "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
DEFAULT_OUT_DIR = "/tmp/wave695_live"
DEFAULT_CARD, DEFAULT_CTX, DEFAULT_KV, DEFAULT_SPEC = 0, 8192, "f16", 15
DEFAULT_MAX_NEW = 64
RING_WINDOW = 2048                 # WindowBypassPolicy::kRingWindow (strictly older than 2048)
DF2_MAX_PROPOSALS = 15             # muse::df2::proposals
MIN_FIRST_SPAN_TOKENS = 2300       # passage + non-repeating filler before tail passage prefix
SCHEMA = "muse-695-bypass-live-v1"

RE_DF2_LINE = re.compile(r"\[Muse\] DFlash-2 steps=(\d+) guessed=(\d+) kept=(\d+)[^\n]*")
RE_BYPASS_FIELD = re.compile(r"(?:^|\s)bypass=(\d+)/(\d+)/(\d+)(?=\s|$)")
RE_READY_EOS = re.compile(r"(?:^|\s)eos=(\d+)(?=\s|$)")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_binary(path_arg: str | Path) -> Path:
    p = Path(path_arg)
    if p.is_file():
        return p.resolve()
    rp = REPO_ROOT / p
    if rp.is_file():
        return rp.resolve()
    return p


# --------------------------------------------------------------------------------------------------
# Stderr parser and bypass bound math (pure)
# --------------------------------------------------------------------------------------------------
def parse_bypass_line(line: str) -> dict[str, Any] | None:
    """Parse one `[Muse] DFlash-2 ...` summary line. Returns None for non-DFlash-2 lines.

    Raises ValueError on a malformed `bypass=` token (fail closed; never silently treat corrupt text as 0).
    A valid DFlash-2 line without `bypass=` (emitted when `B70_MUSE_PL_BYPASS=0`) maps to zero bypass counters.
    """
    m = RE_DF2_LINE.search(line)
    if not m:
        return None
    raw_bypass = re.findall(r"(?:^|\s)bypass=([^\s]*)", line)
    bm = RE_BYPASS_FIELD.search(line)
    # Empty `bypass=` must fail here rather than looking like PL_BYPASS=0's omitted field.
    if raw_bypass and (bm is None or len(raw_bypass) != 1 or not raw_bypass[0]):
        raise ValueError(f"malformed/empty bypass= field on DFlash-2 line: {line.strip()!r}")
    b_steps, b_guessed, b_kept = (int(bm.group(i)) for i in (1, 2, 3)) if bm else (0, 0, 0)
    return {
        "steps": int(m.group(1)),
        "guessed": int(m.group(2)),
        "kept": int(m.group(3)),
        "bypass_steps": b_steps,
        "bypass_guessed": b_guessed,
        "bypass_kept": b_kept,
        "has_bypass_field": bm is not None,
        "line": line.strip(),
    }


def parse_bypass_records(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in (text or "").splitlines():
        rec = parse_bypass_line(ln)
        if rec is not None:
            out.append(rec)
    return out


def summarize_bypass_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    present = bool(records)
    b_steps = sum(r["bypass_steps"] for r in records)
    b_guessed = sum(r["bypass_guessed"] for r in records)
    b_kept = sum(r["bypass_kept"] for r in records)
    has_bfield = all(r["has_bypass_field"] for r in records) if present else False
    steps = sum(r["steps"] for r in records)
    return {
        "present": present,
        "line_count": len(records),
        "bypass_steps": b_steps,
        "bypass_guessed": b_guessed,
        "bypass_kept": b_kept,
        "avg_guessed_per_bypass_step": (b_guessed / b_steps) if b_steps > 0 else 0.0,
        "has_bypass_field": has_bfield,
        "steps": steps,
    }


def parse_bypass_chunk(stderr_chunk: str) -> dict[str, Any]:
    """Parse a single-request stderr delta slice into bypass totals (missing line -> present=False, zeros)."""
    return summarize_bypass_records(parse_bypass_records(stderr_chunk))


def bypass_cumulative_delta(before_stderr: str, after_stderr: str) -> dict[str, Any]:
    """Extract the new bypass stats from cumulative stderr snapshots (prefix slice, else last record)."""
    if after_stderr.startswith(before_stderr):
        return parse_bypass_chunk(after_stderr[len(before_stderr):])
    recs = parse_bypass_records(after_stderr)
    return summarize_bypass_records(recs[-1:] if recs else [])


def bypass_proposal_bound_cpp(*, pl_bypass_env: bool, has_assistant: bool, depth: int, max_new: int,
                              ctx: int, pos: int, ddtree_active: bool, ddtree_nodes_explicit: bool,
                              ddtree_nodes_cfg: int) -> int:
    """Exact Python mirror of `muse::bypass_proposal_bound` in muse_glimmer_graph.hpp."""
    if not pl_bypass_env or not has_assistant:
        return 0
    cap = min(depth, max_new - 1, ctx - pos - 1)
    if cap <= 0:
        return 0
    if ddtree_active and ddtree_nodes_explicit and ddtree_nodes_cfg >= 1:
        cap = min(cap, ddtree_nodes_cfg)
    return min(cap, DF2_MAX_PROPOSALS)


def request_bypass_limit(*, max_new: int, ctx: int, prompt_len: int, spec: int,
                         node_bound: int | None, ddtree_active: bool = True, pos: int | None = None,
                         pl_bypass_enabled: bool = True) -> int:
    """Initial per-bypass-step proposal ceiling (`0` when `pl_bypass_enabled=False` or cap `<= 0`)."""
    return bypass_proposal_bound_cpp(
        pl_bypass_env=pl_bypass_enabled, has_assistant=True, depth=spec, max_new=max_new, ctx=ctx,
        pos=(prompt_len if pos is None else pos), ddtree_active=ddtree_active,
        ddtree_nodes_explicit=node_bound is not None, ddtree_nodes_cfg=(node_bound or 0),
    )


def verify_bypass_result(
    bypass: dict[str, Any],
    *,
    node_bound: int | None,
    spec: int,
    max_new: int,
    ctx: int,
    prompt_len: int,
    ref: dict[str, Any],
    cand: dict[str, Any],
    ddtree_active: bool = True,
    pl_bypass_enabled: bool = True,
    expect_bypass: bool = False,
    forbid_bypass: bool = False,
    exact_length: bool = True,
    require_eos: bool = False,
) -> dict[str, Any]:
    """Pure cell verifier: 0-ULP token parity, length/EOS stop integrity, and AGGREGATE bypass proposal bound.

    `b70_engine` emits aggregate `bypass=steps/guessed/kept` totals over all bypass steps of the request, so this
    gates the aggregate average (`bypass_guessed / bypass_steps <= initial_bound`, where `initial_bound` already
    tightens by remaining `max_new - 1` and `ctx - pos - 1`) and caps aggregate `bypass_kept` by total remaining
    `max_new - 1` / `ctx - pos - 1` (kept tokens consume output positions; rejected guesses need not). Aggregate
    counters cannot prove an individual per-step bound (e.g. `3+1` at `NODES=2` averages `2.0`).
    """
    errors: list[str] = []
    ref_tokens = list(ref.get("tokens") or [])
    cand_tokens = list(cand.get("tokens") or [])
    ref_eos = list(ref.get("eos_tokens") or [])
    cand_eos = list(cand.get("eos_tokens") or [])
    ref_done = ref.get("done_n")
    cand_done = cand.get("done_n")
    done_ok = (
        isinstance(ref_done, int) and not isinstance(ref_done, bool) and ref_done == len(ref_tokens)
        and isinstance(cand_done, int) and not isinstance(cand_done, bool) and cand_done == len(cand_tokens)
    )
    if not done_ok:
        errors.append(
            f"@@DONE count != emitted token list length (cand {cand_done} vs {len(cand_tokens)}, "
            f"ref {ref_done} vs {len(ref_tokens)})"
        )
    parity_ok = (cand_tokens == ref_tokens and cand_eos == ref_eos
                 and cand_done == ref_done and done_ok)
    if cand_tokens != ref_tokens:
        errors.append(f"greedy token IDs differ from reference (--mtp 0, no --draft/--spec; n={len(cand_tokens)} vs ref {len(ref_tokens)})")
    if cand_eos != ref_eos or cand_done != ref_done or not done_ok:
        errors.append("terminal EOS/done_n signature differs from reference (--mtp 0) or mismatches emitted tokens")

    length_ok = True
    if exact_length and (len(cand_tokens) != max_new or len(ref_tokens) != max_new):
        length_ok = False
        errors.append(
            f"fixed-length cell requires exact max_new={max_new} emitted tokens on BOTH reference and candidate "
            f"(got ref={len(ref_tokens)}, cand={len(cand_tokens)}; identically truncated pairs rejected)"
        )
    elif exact_length and len(cand_tokens) != len(ref_tokens):
        length_ok = False
        errors.append(f"output length {len(cand_tokens)} != reference length {len(ref_tokens)} for max_new={max_new}")

    eos_ok = True
    if require_eos and (not cand_eos or not ref_eos):
        eos_ok = False
        errors.append(f"eos_stop_parity requires an actual EOS stop event/token (cand eos={cand_eos}, ref eos={ref_eos})")

    counter_keys = ("bypass_steps", "bypass_guessed", "bypass_kept")
    counters_valid = all(
        isinstance(bypass.get(k), int) and not isinstance(bypass.get(k), bool) and int(bypass.get(k)) >= 0
        for k in counter_keys
    )
    steps_val = bypass.get("steps")
    df2_steps_valid = isinstance(steps_val, int) and not isinstance(steps_val, bool) and steps_val >= 0
    b_steps = int(bypass["bypass_steps"]) if counters_valid else 0
    b_guessed = int(bypass["bypass_guessed"]) if counters_valid else 0
    b_kept = int(bypass["bypass_kept"]) if counters_valid else 0
    stats_present = bool(bypass.get("present"))
    has_bfield = bool(bypass.get("has_bypass_field"))

    limit = request_bypass_limit(max_new=max_new, ctx=ctx, prompt_len=prompt_len, spec=spec,
                                 node_bound=node_bound, ddtree_active=ddtree_active,
                                 pl_bypass_enabled=pl_bypass_enabled)
    remaining_total_cap = max(0, min(max_new - 1, ctx - prompt_len - 1)) if pl_bypass_enabled else 0
    aggregate_ceiling = (b_steps * limit) if b_steps > 0 else 0
    kept_ceiling = min(aggregate_ceiling, remaining_total_cap) if b_steps > 0 else 0
    # Integer inequality on the aggregate average is exact for b_steps > 0; kept tokens also share total remaining budget.
    bound_ok = (
        counters_valid
        and ((b_guessed <= aggregate_ceiling and b_kept <= kept_ceiling) if b_steps > 0 else (b_guessed == 0 and b_steps == 0 and b_kept == 0))
    )
    if not counters_valid:
        errors.append("bypass counters missing or invalid type (never coerce missing bypass= stats to zero)")
    if b_kept > b_guessed:
        errors.append(f"bypass_kept={b_kept} > bypass_guessed={b_guessed}")
        bound_ok = False
    if b_kept > kept_ceiling:
        errors.append(f"bypass_kept={b_kept} exceeds total remaining/aggregate kept ceiling {kept_ceiling}")
        bound_ok = False
    if b_steps > 0 and b_guessed < b_steps:
        errors.append(f"bypass_guessed={b_guessed} < bypass_steps={b_steps} (guessed proposals fewer than steps)")
        bound_ok = False

    # Multi-token speculative requests must emit real DFlash-2 + bypass= statistics; the sole zero-line exception
    # is cap=0 (max_new=1), or an immediate EOS stop after <=1 token on a non-fixed-length EOS cell.
    needs_spec_stats = pl_bypass_enabled and max_new > 1 and (exact_length or len(cand_tokens) > 1)
    if needs_spec_stats:
        if not stats_present:
            bound_ok = False
            errors.append("DFlash-2 stats line missing on multi-token speculative request (refusing zero fallback)")
        if not has_bfield:
            bound_ok = False
            errors.append("DFlash-2 summary line lacks bypass= field on multi-token PL_BYPASS=1 request")
        if not df2_steps_valid or int(steps_val) < 1:
            bound_ok = False
            errors.append(f"invalid/missing DFlash-2 steps= statistic on multi-token request (steps={steps_val!r})")

    if forbid_bypass:
        if b_steps != 0 or b_guessed != 0:
            errors.append(f"bypass must be zero here but got steps={b_steps} guessed={b_guessed}")
            bound_ok = False
        if pl_bypass_enabled and stats_present and not has_bfield:
            errors.append("PL_BYPASS=1 summary line lacks bypass= field")
    if expect_bypass and pl_bypass_enabled and limit > 0:
        if b_steps <= 0 or b_guessed <= 0:
            errors.append(f"expected prompt-lookup bypass to engage (bypass_steps={b_steps}, guessed={b_guessed})")
        if not stats_present or not has_bfield:
            errors.append("expected a DFlash-2 stderr line carrying a bypass=<steps>/<guessed>/<kept> field")

    if max_new <= 1 and b_guessed != 0:
        errors.append(f"max_new=1 must have bypass_guessed == 0 (got {b_guessed})")
    if not bound_ok:
        avg = (b_guessed / b_steps) if b_steps else 0.0
        errors.append(
            f"bypass aggregate bound violated: avg guessed/bypass-step={avg:.4f} vs initial_bound={limit}, "
            f"aggregate guessed ceiling={aggregate_ceiling} (nodes={node_bound}, spec={spec}, max_new={max_new}, "
            f"ctx={ctx}, prompt_len={prompt_len}, pl_bypass={pl_bypass_enabled})"
        )

    return {
        "pass": not errors,
        "parity_ok": parity_ok,
        "length_ok": length_ok,
        "eos_ok": eos_ok,
        "done_ok": done_ok,
        "bound_ok": bound_ok,
        "limit_per_bypass_step": limit,
        "aggregate_guessed_ceiling": aggregate_ceiling,
        "aggregate_kept_ceiling": kept_ceiling,
        "remaining_total_cap": remaining_total_cap,
        "pl_bypass_enabled": pl_bypass_enabled,
        "bypass_steps": b_steps,
        "bypass_guessed": b_guessed,
        "bypass_kept": b_kept,
        "avg_guessed_per_bypass_step": round(b_guessed / b_steps, 6) if b_steps else 0.0,
        "errors": errors,
    }


def verify_mode_restoration(*, pre_bypass: dict[str, Any], post_bypass: dict[str, Any],
                            pre_tokens: Sequence[int], post_tokens: Sequence[int],
                            mode1_observed: bool, expected_baseline_bypass: dict[str, Any] | None = None) -> tuple[bool, list[str]]:
    """Verify `O mode 1` actually changed behavior (not a no-op) and `O mode 0` restored lossless bypass.

    Compares post-transition lossless bypass counters (`bypass_steps/guessed/kept`) and greedy tokens against
    the pre-transition lossless baseline on the same client (and optionally the Cell-2 lossless baseline).
    """
    errors: list[str] = []
    bkeys = ("bypass_steps", "bypass_guessed", "bypass_kept")
    pre_b = tuple(pre_bypass.get(k) for k in bkeys)
    post_b = tuple(post_bypass.get(k) for k in bkeys)
    if not mode1_observed:
        errors.append("O mode 1 transition was a no-op (no observed behavior/stderr change from lossless)")
    if post_b != pre_b:
        errors.append(f"post-transition lossless bypass counters {post_b} != pre-transition baseline {pre_b}")
    if expected_baseline_bypass is not None:
        base_b = tuple(expected_baseline_bypass.get(k) for k in bkeys)
        if post_b != base_b:
            errors.append(f"post-transition lossless bypass counters {post_b} != cell2 lossless baseline {base_b}")
    if list(post_tokens) != list(pre_tokens):
        errors.append(f"post-transition lossless tokens differ from pre-transition lossless baseline ({len(post_tokens)} vs {len(pre_tokens)})")
    return (not errors), errors


# --------------------------------------------------------------------------------------------------
# Deterministic prompt builders
# --------------------------------------------------------------------------------------------------
COPY_PASSAGE_TEXT = (
    "Helios-7 photonic backplane calibration record, revision 19, station Meridian: "
    "First, align the sapphire collimator to datum Kappa-12 and lock the micrometer screw at 4.73 newton-meters. "
    "Second, sweep the tunable laser across wavelengths 1531.4 to 1558.9 nanometers in 0.35 nanometer increments. "
    "Third, record the insertion loss of channel Bayonet-Cobalt under three thermal soaks at 18, 34, and 51 Celsius. "
    "Fourth, bias the germanium avalanche photodiode to 61.2 volts and verify dark current stays below 2.8 nanoamperes. "
    "Fifth, measure crosstalk between adjacent ribbon fibers Falc-9 and Falc-10 with the reference attenuator at 14.6 decibels. "
    "Sixth, inspect the ferrule end-face interferogram for scratches deeper than 0.04 microns near the polish apex. "
    "Seventh, compare the recovered clock phase against rubidium standard Nereid using a 300-second Allan deviation window. "
    "Eighth, tighten the bronze spring detent on the cartridge latch and confirm axial play remains under 11 microns. "
    "Ninth, log the forward-error-correction burst histogram for pattern Quadrant-Saffron before applying a warm reset. "
    "Tenth, purge residual nitrogen from manifold Osprey until the pressure gauge reads 101.325 kilopascals. "
    "Eleventh, archive the calibrated dispersion polynomial and its covariance matrix into vault folder Tern-Archipelago. "
    "Twelfth, sign the checksum ledger with inspector certificate Zebra-Lanthanum and seal the enclosure torque plate."
)

NON_COPY_PROMPT_TEXT = (
    "Explain in clear prose how a modern inference runtime schedules batched matrix multiplications, "
    "coordinates asynchronous memory copies, and preserves numerical reproducibility across different batch sizes. "
    "Discuss why kernel launch overhead grows when each token requires separate small operations, how operator fusion "
    "reduces intermediate traffic to device memory, and what trade-offs arise between persistent kernel designs and "
    "conventional graph execution. Consider also the role of pinning host buffers, aligning cache lines, and measuring "
    "end-to-end latency rather than isolated microsecond timings. Conclude with a concise engineering checklist for "
    "validating that a performance optimization leaves model outputs unchanged under deterministic greedy decoding."
) + " " + " ".join(
    f"Observation {i}: benchmark group {chr(65 + (i % 26))}{i * 37 % 97} should record median, variance, and warmup count "
    f"before comparing candidate {i * 53 % 89} against control {i * 19 % 71} under load profile {i % 13}."
    for i in range(36)
)

EOS_STOP_TEXT = "Compute 17 + 25 and answer with only the resulting integer, followed immediately by end of response."


def build_copy_token_ids(encode: Callable[[str], Sequence[int]],
                         *, min_first_span_tokens: int = MIN_FIRST_SPAN_TOKENS) -> dict[str, Any]:
    """Build token IDs `P + filler + P[:tail_len]` with `tail_start >= min_first_span_tokens`.

    Because `F` consumes token IDs directly (no re-tokenization across segment boundaries), exact positions are known:
    for an anchor matching position `k` of the first passage, the source index is `src_pos = k` while the decode
    position is `cur_pos >= tail_start + tail_len`, giving `cur_pos - src_pos >= tail_start >= min_first_span_tokens`
    (strictly beyond DFlash-2's 2048-token ring). Filler sentences carry unique numbers so they neither collide with
    passage 3-grams nor add >16 chain candidates inside the ring window.
    """
    p = [int(t) for t in encode(COPY_PASSAGE_TEXT)]
    if len(p) < 80:
        raise ValueError(f"copy passage tokenized to {len(p)} tokens (<80); passage too short")
    filler_ids: list[int] = []
    idx = 0
    while len(p) + len(filler_ids) < min_first_span_tokens:
        sentence = (
            f"Log entry {idx:04d}: subsystem {('Cinder', 'Verdigris', 'Basalt', 'Quartz', 'Copper', 'Zircon')[idx % 6]} "
            f"node {idx * 7 % 131} measured phase delta {(idx * 13) % 997}.{(idx * 3) % 10} milliradians with reference "
            f"code {idx * 2654435761 % 999983} during interval {idx * 17 % 211}; operator tag {idx * 31 % 173} signed.\n"
        )
        filler_ids.extend(int(t) for t in encode(sentence))
        idx += 1
    filler_ids = filler_ids[: max(0, min_first_span_tokens - len(p))]
    tail_start = len(p) + len(filler_ids)
    tail_len = max(32, int(len(p) * 0.60))
    tail_len = min(tail_len, len(p) - 24)
    if tail_len < 16:
        raise ValueError("passage too short to form a tail prefix plus continuation source")
    ids = list(p) + list(filler_ids) + list(p[:tail_len])
    return {
        "prompt_ids": ids,
        "passage_tokens": len(p),
        "filler_tokens": len(filler_ids),
        "tail_start": tail_start,
        "tail_tokens": tail_len,
        "prompt_len": len(ids),
        "source_distance_min": tail_start,  # lower bound on cur_pos - src_pos for the matching passage anchor
        "passage_text": COPY_PASSAGE_TEXT,
    }


# --------------------------------------------------------------------------------------------------
# Custom-args RawServeClient subclass
# --------------------------------------------------------------------------------------------------
def build_serve_cmd(binary: Path, model: Path, *, card: int, ctx: int, kv: str, mode: str = "lossless",
                    draft: Path | None = None, spec: int | None = None) -> list[str]:
    cmd = [str(binary), "--model", str(model), "--card", str(card), "--ctx", str(ctx),
           "--kv", kv, "--mode", mode]
    if draft is not None:
        cmd += ["--draft", str(draft), "--spec", str(spec if spec is not None else 15)]
    else:
        # Target-only reference: --spec 0 is rejected on CLI by Muse; --mtp 0 + no --draft + no --spec is exact target greedy.
        cmd += ["--mtp", "0"]
    cmd += ["--serve"]
    return cmd


def journal_abort_reasons(journal: Any) -> list[str]:
    """Non-empty list of abort reasons when journal has GPU faults or a read failure (never raises)."""
    if journal is None:
        return ["kernel journal handle missing/unverified"]
    try:
        lines = journal.since_cursor()
    except Exception as exc:  # noqa: BLE001 - any journal read error is a campaign abort
        return [f"journal read exception: {type(exc).__name__}: {exc}"]
    if lines is None:
        return ["journal read failure (since_cursor returned None)"]
    if lines:
        return [f"journal GPU fault lines: {[str(x) for x in lines[:3]]}"]
    return []


class MuseServeClient(p0.RawServeClient):
    """`p0.RawServeClient` with `--draft`/`--spec` support and journal polling via `abort_check`."""

    def __init__(self, binary: Path, model: Path, *, card: int = 0, ctx: int = 8192, kv: str = "f16",
                 out_dir: Path, tag: str, draft: Path | None = None, spec: int | None = None,
                 mode: str = "lossless", env: dict[str, str] | None = None,
                 startup_timeout_s: float = p0.RAW_STARTUP_TIMEOUT_S,
                 extra_abort_check: Callable[[], list[str]] | None = None):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.stderr_path = self.out_dir / f"{tag}.stderr.log"
        self.stdout_faults_path = self.out_dir / f"{tag}.stdout_faults.log"
        self.stdout_faults_path.unlink(missing_ok=True)
        self.stderr_fh = self.stderr_path.open("wb")
        self.caps = {}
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
        self._last_prefill_t0_ns = 0
        cmd = build_serve_cmd(binary, model, card=card, ctx=ctx, kv=kv, mode=mode, draft=draft, spec=spec)
        self.cmd = cmd
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=self.stderr_fh, bufsize=0, env=env or p0.clean_env())
        except BaseException:
            p0._close_stream(self.stderr_fh)
            raise
        self.proc = proc
        self.cmd_mode = mode
        with p0._ACTIVE_LOCK:
            p0._ACTIVE_PROCS.add(proc)
        try:
            if proc.stdin is not None and os.name != "nt":
                os.set_blocking(proc.stdin.fileno(), False)
            if proc.stdout is not None and os.name != "nt":
                os.set_blocking(proc.stdout.fileno(), False)
            t0 = time.monotonic()
            deadline = t0 + startup_timeout_s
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
                else:
                    raise RuntimeError(f"{tag}: expected @@CAP/@@READY during startup, got {line[:160]!r}")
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
        """Read one wire line while polling `abort_check` (stderr/stdout/journal faults) at <=0.25s cadence."""
        while True:
            p0._check_client_abort(self)
            slice_deadline = min(deadline, time.monotonic() + 0.25)
            try:
                return super().receive_line(slice_deadline)
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise


def child_env_for(overrides: dict[str, str], *, extra_unset: Sequence[str] = ()) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("B70_MUSE_DDTREE", "B70_MUSE_DDTREE_NODES", "B70_MUSE_PL_BYPASS",
              "B70_MUSE_BAL_SPEC", "B70_MUSE_SPEED_SPEC", "B70_MUSE_ADAPT", "B70_MUSE_STEPK_CALIB",
              "B70_MUSE_WIDE_TREE", "B70_MUSE_LL_ADAPT", *extra_unset):
        env.pop(k, None)
    env.update({str(k): str(v) for k, v in overrides.items()})
    return env


def serve_generate(client: p0.RawServeClient, max_new: int, *, stop_ids: Sequence[int] = (),
                   timeout_s: float = 600.0) -> dict[str, Any]:
    """Run one `G2` request and collect exact wire token IDs, EOS IDs and `@@DONE` count."""
    p0._check_client_abort(client)
    cmd = f"G2 {max_new}" + ("".join(f" {int(s)}" for s in stop_ids)) + "\n"
    client.send(cmd)
    deadline = time.monotonic() + timeout_s
    tokens: list[int] = []
    eos_tokens: list[int] = []
    done_fields: list[str] = []
    while True:
        p0._check_client_abort(client)
        line, _ = client.receive_line(min(deadline, time.monotonic() + 0.5))
        if line.startswith(b"@@TOK "):
            tokens.append(int(line.split()[1]))
        elif line.startswith(b"@@EOS "):
            eos_tokens.append(int(line.split()[1]))
        elif line.startswith(b"@@DONE"):
            done_fields = line.decode("utf-8", errors="replace").split()
            break
        elif line.startswith(b"@@ERR"):
            raise RuntimeError(f"G2 rejected: {line.decode('utf-8', errors='replace')}")
        # Any other line before @@DONE is unexpected on the single-slot serve wire.
        else:
            raise RuntimeError(f"unexpected serve wire line during G2: {line[:120]!r}")
    if len(done_fields) < 2 or not done_fields[1].isdigit():
        raise RuntimeError(f"malformed @@DONE count on serve wire: {done_fields!r} (expected non-negative integer)")
    done_n = int(done_fields[1])
    if done_n != len(tokens):
        raise RuntimeError(
            f"@@DONE count {done_n} != emitted @@TOK token list length {len(tokens)} (fail closed)"
        )
    return {
        "tokens": tokens,
        "eos_tokens": eos_tokens,
        "done_n": done_n,
        "done_reason_tokens": [w for w in done_fields[3:] if w.startswith("reason=")],
        "len_tokens": len(tokens),
        "max_new": max_new,
    }


def run_serve_request(client: MuseServeClient, prompt_ids: Sequence[int], max_new: int, *,
                      stop_ids: Sequence[int] = (), reset: bool = True, tag_extra: str = "",
                      request_timeout_s: float = 600.0) -> dict[str, Any]:
    """Prefill + G2 with stderr byte-offset delta slicing and an `R` barrier after `@@DONE`."""
    seq = getattr(client, "_req_seq", 0)
    client._req_seq = seq + 1  # type: ignore[attr-defined]
    if client.stderr_fh and not client.stderr_fh.closed:
        client.stderr_fh.flush()
    stderr_offset = os.fstat(client.stderr_fh.fileno()).st_size
    trace: list[str] = []
    if reset:
        client.command("R", "@@OK")
        trace.append("R")
    client.prefill(list(prompt_ids), mode="F")
    trace.append(f"F n={len(prompt_ids)}")
    res = serve_generate(client, max_new, stop_ids=stop_ids, timeout_s=request_timeout_s)
    trace.append(f"G2 {max_new}" + ("".join(f" {int(s)}" for s in stop_ids)))
    # Barrier: engine calls finish_request() (printing stats to stderr) AFTER @@DONE, BEFORE reading the next command.
    client.command("R", "@@OK")
    trace.append("R (post-G2 stats barrier)")
    p0._check_client_abort(client)
    with client.stderr_path.open("rb") as fh:
        fh.seek(stderr_offset)
        raw_chunk = fh.read()
    chunk_text = raw_chunk.decode("utf-8", errors="replace")
    slice_path = client.out_dir / f"{client.tag}.req{seq:03d}{tag_extra}.stderr_slice.log"
    slice_path.write_bytes(raw_chunk)
    bypass = parse_bypass_chunk(chunk_text)
    local_faults = p0.count_fault_lines(chunk_text)
    return {
        **res,
        "prompt_len": len(prompt_ids),
        "bypass": bypass,
        "stderr_slice_file": slice_path.name,
        "stderr_chunk_sha256": hashlib.sha256(raw_chunk).hexdigest(),
        "local_fault_lines": local_faults,
        "wire_trace": trace,
    }


# --------------------------------------------------------------------------------------------------
# Receipt writer
# --------------------------------------------------------------------------------------------------
def render_markdown(receipt: dict[str, Any]) -> str:
    lines = [
        "# Track 2 — Muse #695 WindowBypass Live Verification Receipt", "",
        f"- Created (UTC): `{receipt['created_utc']}`",
        f"- Overall OK: **`{receipt['overall_ok']}`** (`pass={receipt['pass']}`)",
        f"- Card: `{receipt['card']}` · KV: `{receipt['kv']}` · ctx: `{receipt['ctx']}` · spec: `{receipt['spec']}`",
        f"- Binary: `{receipt['binary']}`",
        f"- Model: `{receipt['model']}`",
        f"- Draft: `{receipt['draft']}`",
        f"- Total new GPU faults: `{receipt['TOTAL_NEW_GPU_FAULTS']}` (faults_clean=`{receipt['faults_clean']}`, journal_ok=`{receipt['journal_ok']}`)",
        f"- Unreaped processes: `{receipt['unreaped_processes']}` · orphans: `{receipt['orphan_processes']}`",
        f"- Spec stats source: {receipt['spec_stats_note']}",
        f"- Bypass bound formula: `{receipt['bound_formula']}`",
    ]
    if receipt.get("fatal_error"):
        lines.append(f"- Fatal error: `{receipt['fatal_error']}`")
    lines += ["", "## Cell results", "",
              "| Cell | Case | Pass | bypass steps/guessed/kept | Avg guessed/bypass-step | Bound | Parity | Errors |",
              "|---|---|---:|---|---:|---:|---|---|"]
    for r in receipt.get("rows", []):
        if not r.get("gated", True):
            continue
        v = r.get("verdict") or {}
        b = (r.get("request") or {}).get("bypass") or {}
        b_str = f"{b.get('bypass_steps', 0)}/{b.get('bypass_guessed', 0)}/{b.get('bypass_kept', 0)}"
        avg = f"{v.get('avg_guessed_per_bypass_step', 0.0):.3f}" if "avg_guessed_per_bypass_step" in v else "NA"
        err = "; ".join(v.get("errors") or r.get("errors") or [])[:220].replace("|", "/")
        lines.append(f"| {r.get('cell', '')} | {r.get('name', '')} | {r.get('pass', False)} | {b_str} | {avg} | "
                     f"{v.get('limit_per_bypass_step', 'NA')} | {v.get('parity_ok', 'NA')} | {err} |")
    md_path = Path(receipt["out_dir"]) / "muse_695_bypass_receipt.md"
    return "\n".join(lines) + "\n"


def write_receipts(out_dir: Path, receipt: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt["out_dir"] = str(out_dir)
    j_path = out_dir / "muse_695_bypass_receipt.json"
    m_path = out_dir / "muse_695_bypass_receipt.md"
    tmp_j = j_path.with_suffix(".json.tmp")
    tmp_j.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_j, j_path)
    m_path.write_text(render_markdown(receipt), encoding="utf-8")
    return j_path, m_path


# --------------------------------------------------------------------------------------------------
# Live campaign (cells 1-5)
# --------------------------------------------------------------------------------------------------
class _CampaignAbort(RuntimeError):
    pass


def run_campaign(args: argparse.Namespace, *, journal: Any = None,
                 client_cls: type[MuseServeClient] = MuseServeClient) -> tuple[int, dict[str, Any]]:
    out_dir: Path = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = resolve_binary(args.binary)
    model = Path(args.model)
    draft = Path(args.draft)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "created_utc": utc_now(), "overall_ok": False, "pass": False,
        "card": args.card, "ctx": args.ctx, "kv": args.kv, "spec": args.spec, "max_new": args.max_new,
        "binary": str(binary), "model": str(model), "draft": str(draft), "out_dir": str(out_dir),
        "spec_stats_note": "--serve calls set_spec_stats(true) in b70_engine; there is no --spec-stats CLI flag",
        "bound_formula": (
            "aggregate avg bypass_guessed/bypass_steps <= initial_bound=min(depth,max_new-1,ctx-pos-1,"
            "explicit DDTREE_NODES if active,15) and bypass_kept <= min(bypass_steps*initial_bound,max_new-1,ctx-pos-1); "
            "initial_bound=0 if cap<=0 or PL_BYPASS=0 (aggregate average, not individual per-step proof)"
        ),
        "rows": [], "refs": {}, "close_records": [], "tags": [], "aborted": False, "abort_reasons": [],
        "TOTAL_NEW_GPU_FAULTS": -1, "total_new_gpu_faults": -1, "faults_clean": False, "journal_ok": False,
        "unreaped_processes": 0, "orphan_processes": 0, "fatal_error": None,
    }
    open_clients: list[MuseServeClient] = []
    tags: list[str] = []

    def record_close(res: dict[str, Any]) -> None:
        receipt["close_records"].append(res)

    def close_client(c: MuseServeClient | None, *, abort_on_bad: bool = True) -> dict[str, Any]:
        if c is None:
            return {"clean": True, "unreaped": False, "rc": 0}
        res = c.close()
        record_close(res)
        if res.get("unreaped") or not res.get("clean", False):
            receipt["aborted"] = True
            reason = f"server teardown unreaped/unclean for {getattr(c, 'tag', '?')}: {res}"
            receipt["abort_reasons"].append(reason)
            if abort_on_bad:
                raise _CampaignAbort(reason)
        return res

    def make_client(tag: str, *, draft_path: Path | None, spec_val: int | None, env: dict[str, str]) -> MuseServeClient:
        # Fail closed before spawning if any fault, journal error or bad teardown has already occurred.
        if receipt.get("aborted"):
            raise _CampaignAbort("campaign already aborted; refusing new server launches")
        if any(r.get("unreaped") or not r.get("clean", False) for r in receipt["close_records"]):
            receipt["aborted"] = True
            raise _CampaignAbort(f"refusing to launch {tag} after unreaped/unclean server teardown")
        j_reasons = journal_abort_reasons(journal)
        if j_reasons:
            receipt["aborted"] = True
            raise _CampaignAbort(f"journal fault/error before launching {tag}: {j_reasons}")
        try:
            t = p0.collect_fault_tally(journal, out_dir, tags) if tags else None
        except Exception as exc:  # noqa: BLE001
            t = {"faults_clean": False, "error": str(exc)}
        if t is not None and not t.get("faults_clean"):
            receipt["aborted"] = True
            raise _CampaignAbort(f"fault tally not clean before launching {tag}: {t}")
        tags.append(tag)
        receipt["tags"] = list(tags)

        def _journal_abort() -> list[str]:
            return journal_abort_reasons(journal)

        init_params = inspect.signature(client_cls.__init__).parameters
        supports_extra = "extra_abort_check" in init_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in init_params.values()
        )
        extra_kw = {"extra_abort_check": _journal_abort} if supports_extra else {}
        c = client_cls(binary, model, card=args.card, ctx=args.ctx, kv=args.kv, out_dir=out_dir,
                       tag=tag, draft=draft_path, spec=spec_val, mode="lossless", env=env, **extra_kw)
        open_clients.append(c)

        def _abort_check() -> list[str]:
            local_fn = getattr(c, "_local_abort_reasons", None)
            if callable(local_fn):
                reasons = list(local_fn())
            else:
                reasons = []
                sf = c.stderr_fault_lines()
                of = c.stdout_fault_lines()
                if sf:
                    reasons.append(f"stderr GPU fault lines: {sf[:3]}")
                if of:
                    reasons.append(f"stdout GPU fault lines: {of[:3]}")
                if c.proc.poll() is not None and not getattr(c, "closed", False):
                    reasons.append(f"engine exited early rc={c.proc.returncode}")
            reasons.extend(journal_abort_reasons(journal))
            return reasons

        c.abort_check = _abort_check
        p0._check_client_abort(c)
        return c

    def finish_request_row(row: dict[str, Any], req: dict[str, Any], *, ref: dict[str, Any] | None = None,
                           node_bound: int | None = None, max_new: int | None = None,
                           pl_bypass_enabled: bool = True, ddtree_active: bool = True,
                           expect_bypass: bool = False, forbid_bypass: bool = False,
                           exact_length: bool = True, require_eos: bool = False,
                           extra_errors: Sequence[str] = ()) -> None:
        row["request"] = {k: v for k, v in req.items() if k != "tokens"} | {"tokens_sha": p0.sha_ids(req["tokens"]),
                                                                         "tokens": req["tokens"]}
        row["local_fault_lines"] = len(req.get("local_fault_lines") or [])
        if ref is not None:
            mn = max_new if max_new is not None else req["max_new"]
            row["verdict"] = verify_bypass_result(
                req["bypass"], node_bound=node_bound, spec=args.spec, max_new=mn,
                ctx=args.ctx, prompt_len=req["prompt_len"], ref=ref, cand=req,
                ddtree_active=ddtree_active, pl_bypass_enabled=pl_bypass_enabled,
                expect_bypass=expect_bypass, forbid_bypass=forbid_bypass,
                exact_length=exact_length, require_eos=require_eos,
            )
        if extra_errors:
            v = row.setdefault("verdict", {})
            errs = list(v.get("errors") or [])
            errs.extend(extra_errors)
            v["errors"] = errs
            v["pass"] = False
        row["pass"] = bool(row.get("verdict", {}).get("pass", True)) and not row["local_fault_lines"]
        if row["local_fault_lines"]:
            row.setdefault("errors", []).append(f"{row['local_fault_lines']} GPU fault lines in stderr slice")
        receipt["rows"].append(row)
        if row["local_fault_lines"]:
            receipt["aborted"] = True
            raise _CampaignAbort(f"GPU fault lines detected in {row['name']}")

    try:
        if journal is None:
            journal = p0.FaultJournal()  # strict journalctl cursor; fail closed on error
        receipt["journal_ok"] = True
        for label, p in (("binary", binary), ("model", model), ("draft", draft)):
            if not Path(p).is_file():
                raise FileNotFoundError(f"{label} file not found: {p}")
        if not (1 <= args.spec <= 15):
            raise ValueError(f"--spec must be in 1..15, got {args.spec}")
        if args.max_new < 1:
            raise ValueError("--max-new must be >= 1")

        # ---- Cell 1: target-only greedy references ----
        c_ref = make_client("cell1_ref_target_spec0", draft_path=None, spec_val=None,
                            env=child_env_for({"B70_MUSE_PL_BYPASS": "0", "B70_MUSE_DDTREE": "0"}))
        eos_m = RE_READY_EOS.search(c_ref.ready_line)
        eos_id = int(eos_m.group(1)) if eos_m else None
        copy_bundle = build_copy_token_ids(c_ref.encode)
        copy_ids = copy_bundle["prompt_ids"]
        if copy_bundle["prompt_len"] + max(args.max_new, 64) + 4 > args.ctx:
            raise ValueError(f"copy prompt ({copy_bundle['prompt_len']} tokens) + max_new exceeds --ctx {args.ctx}")
        non_copy_ids = [int(t) for t in c_ref.encode(NON_COPY_PROMPT_TEXT)]
        eos_ids_prompt = [int(t) for t in c_ref.encode(EOS_STOP_TEXT)]
        receipt["prompts"] = {
            "copy": {k: v for k, v in copy_bundle.items() if k != "prompt_ids"},
            "non_copy_tokens": len(non_copy_ids), "non_copy_repeats_passage": False,
            "eos_prompt_tokens": len(eos_ids_prompt), "eos_id": eos_id,
        }

        def run_ref(name: str, ids: list[int], mn: int, stops: Sequence[int] = ()) -> dict[str, Any]:
            req = run_serve_request(c_ref, ids, mn, stop_ids=stops, reset=True)
            if req.get("local_fault_lines"):
                receipt["aborted"] = True
                raise _CampaignAbort(f"GPU fault lines detected in --mtp 0 reference {name}: {req['local_fault_lines']}")
            if req["bypass"].get("present"):
                raise RuntimeError(f"--mtp 0 reference {name} emitted a DFlash-2 stats line: {req['bypass']}")
            if req["done_n"] != len(req["tokens"]):
                raise RuntimeError(f"reference {name} @@DONE {req['done_n']} != token count {len(req['tokens'])}")
            if name == "eos_stop":
                if not req["eos_tokens"]:
                    raise RuntimeError("eos_stop reference did not emit an actual EOS stop event/token")
            elif len(req["tokens"]) != mn:
                raise RuntimeError(f"reference {name} emitted {len(req['tokens'])} tokens != requested max_new={mn}")
            ref_entry = {"tokens": req["tokens"], "eos_tokens": req["eos_tokens"], "done_n": req["done_n"],
                         "max_new": mn, "sha_ids": p0.sha_ids(req["tokens"]), "prompt_len": len(ids)}
            receipt["refs"][name] = ref_entry
            return ref_entry

        refs = {
            "copy": run_ref("copy", copy_ids, args.max_new),
            "non_copy": run_ref("non_copy", non_copy_ids, args.max_new),
            "short_6": run_ref("copy_max_new_6", copy_ids, 6),
            "short_3": run_ref("copy_max_new_3", copy_ids, 3),
            "short_1": run_ref("copy_max_new_1", copy_ids, 1),
            "eos_stop": run_ref("eos_stop", eos_ids_prompt, min(32, args.ctx - len(eos_ids_prompt) - 4),
                                stops=([eos_id] if eos_id is not None else [])),
        }
        # Rollback and mode-change baseline also cross-check target-only --mtp 0 runs have no DFlash-2 stats lines.
        receipt["cell1_reference"] = {
            "k": list(refs), "copy_sha": refs["copy"]["sha_ids"], "non_copy_sha": refs["non_copy"]["sha_ids"],
            "short6_sha": refs["short_6"]["sha_ids"], "eos_stop_sha": refs["eos_stop"]["sha_ids"],
            "eos_stop_eos_hit": bool(refs["eos_stop"]["eos_tokens"]),
        }
        for name, ref in refs.items():
            receipt["rows"].append({"cell": 1, "name": f"reference::{name}", "gated": False, "pass": True,
                                    "sha_ids": ref["sha_ids"], "n_tokens": len(ref["tokens"])})
        close_client(c_ref)
        open_clients.remove(c_ref)

        # ---- Cell 2: DDTREE=1, PL_BYPASS=1, spec sweep over DDTREE_NODES ----
        lossless_baseline_bypass: dict[str, Any] | None = None
        for label, nb in (("1", 1), ("2", 2), ("7", 7), ("15", 15), ("unset", None)):
            env_over = {"B70_MUSE_DDTREE": "1", "B70_MUSE_PL_BYPASS": "1"}
            if nb is not None:
                env_over["B70_MUSE_DDTREE_NODES"] = str(nb)
            tag = f"cell2_nodes_{label}"
            c = make_client(tag, draft_path=draft, spec_val=args.spec, env=child_env_for(env_over))
            req_copy = run_serve_request(c, copy_ids, args.max_new, reset=True)
            finish_request_row({"cell": 2, "name": f"NODES={label}::copy", "cell_id": 2, "gated": True},
                               req_copy, ref=refs["copy"], node_bound=nb, max_new=args.max_new,
                               expect_bypass=True)
            if nb == 15:
                lossless_baseline_bypass = dict(req_copy["bypass"])
            req_nc = run_serve_request(c, non_copy_ids, args.max_new, reset=True)
            finish_request_row({"cell": 2, "name": f"NODES={label}::non_copy_control", "cell_id": 2, "gated": True},
                               req_nc, ref=refs["non_copy"], node_bound=nb, max_new=args.max_new,
                               forbid_bypass=True)
            close_client(c)
            open_clients.remove(c)

        # ---- Cell 3: partial / short max_new in {1,3,6} at NODES=15 and NODES=1 ----
        for nb in (15, 1):
            env_over = {"B70_MUSE_DDTREE": "1", "B70_MUSE_PL_BYPASS": "1", "B70_MUSE_DDTREE_NODES": str(nb)}
            tag = f"cell3_nodes_{nb}"
            c = make_client(tag, draft_path=draft, spec_val=args.spec, env=child_env_for(env_over))
            for mn, key in ((1, "short_1"), (3, "short_3"), (6, "short_6")):
                req = run_serve_request(c, copy_ids, mn, reset=True)
                finish_request_row({"cell": 3, "name": f"NODES={nb}::max_new={mn}", "cell_id": 3, "gated": True,
                                    "max_new": mn}, req, ref=refs[key], node_bound=nb, max_new=mn,
                                   exact_length=True, expect_bypass=(mn > 1))
            close_client(c)
            open_clients.remove(c)

        # ---- Cell 4: lossless baseline -> R -> O mode 1 -> copy -> R -> O mode 0 -> copy ----
        env_m = {"B70_MUSE_DDTREE": "1", "B70_MUSE_PL_BYPASS": "1", "B70_MUSE_DDTREE_NODES": "15"}
        c = make_client("cell4_mode_transition", draft_path=draft, spec_val=args.spec, env=child_env_for(env_m))
        ready_mode_m = re.search(r"(?:^|\s)mode=([^\s]+)", c.ready_line)
        if ready_mode_m is None or ready_mode_m.group(1) != "lossless":
            raise RuntimeError(f"cell4 server did not start in effective mode=lossless: {c.ready_line!r}")
        req_pre = run_serve_request(c, copy_ids, args.max_new, reset=True, tag_extra="_pre_lossless")
        trace_before = len(c.sent_lines)
        if c.stderr_fh and not c.stderr_fh.closed:
            c.stderr_fh.flush()
        stderr_mode_off = os.fstat(c.stderr_fh.fileno()).st_size
        c.command("R", "@@OK")
        r_m1 = c.command("O mode 1", "@@OK")
        if r_m1.strip() != "@@OK":
            raise RuntimeError(f"O mode 1 not cleanly acknowledged: {r_m1!r}")
        req_bal = run_serve_request(c, copy_ids, args.max_new, reset=False, tag_extra="_balanced")
        bal_verdict = verify_bypass_result(
            req_bal["bypass"], node_bound=15, spec=args.spec, max_new=args.max_new, ctx=args.ctx,
            prompt_len=req_bal["prompt_len"], ref=refs["copy"], cand=req_bal, expect_bypass=False,
        )
        if c.stderr_fh and not c.stderr_fh.closed:
            c.stderr_fh.flush()
        with c.stderr_path.open("rb") as _fh:
            _fh.seek(stderr_mode_off)
            mode_stderr_txt = _fh.read().decode("utf-8", errors="replace")
        mode1_stderr_evidence = bool(
            re.search(r"mode=(?:balanced|speed)\b", mode_stderr_txt)
            or re.search(r"\[Muse\] IQ strip:[^\n]*\bactive=1\b", mode_stderr_txt)
        )
        mode1_observed = bool(
            req_bal["tokens"] != req_pre["tokens"]
            or any(req_bal["bypass"].get(k) != req_pre["bypass"].get(k)
                   for k in ("bypass_steps", "bypass_guessed", "bypass_kept"))
            or mode1_stderr_evidence
        )
        # Balanced mode is not gated on lossless parity (relaxed acceptance allowed there), but proposal bound and
        # local GPU fault checks still fail closed.
        bal_faults = req_bal.get("local_fault_lines") or []
        bal_bound_ok = bool(bal_verdict.get("bound_ok"))
        bal_row: dict[str, Any] = {
            "cell": 4, "name": "mode_transition::balanced_mode1::copy", "cell_id": 4, "gated": False,
            "pass": bal_bound_ok and not bal_faults and mode1_observed,
            "balanced_matches_spec0_parity": bal_verdict["parity_ok"],
            "mode1_observed": mode1_observed, "mode1_stderr_evidence": mode1_stderr_evidence,
            "balanced_tokens_sha": p0.sha_ids(req_bal["tokens"]), "bypass": req_bal["bypass"],
            "verdict": bal_verdict, "bound_ok": bal_bound_ok, "local_fault_lines": len(bal_faults),
        }
        if not bal_bound_ok:
            bal_row["errors"] = list(bal_verdict.get("errors") or ["balanced_mode1 proposal bound violated"])
        if not mode1_observed:
            bal_row.setdefault("errors", []).append("O mode 1 transition was a no-op (effective mode unchanged)")
        if bal_faults:
            bal_row.setdefault("errors", []).append(f"{len(bal_faults)} GPU fault lines in stderr slice")
        receipt["rows"].append(bal_row)
        if bal_faults:
            receipt["aborted"] = True
            raise _CampaignAbort(f"GPU fault lines detected in {bal_row['name']}")
        if not bal_bound_ok:
            raise RuntimeError(f"balanced_mode1 proposal bound violated: {bal_verdict.get('errors')}")
        if not mode1_observed:
            raise RuntimeError("O mode 1 mode transition was a no-op; refusing unverified lossless restoration")
        c.command("R", "@@OK")
        r_m0 = c.command("O mode 0", "@@OK")
        if r_m0.strip() != "@@OK":
            raise RuntimeError(f"O mode 0 not cleanly acknowledged: {r_m0!r}")
        req_post = run_serve_request(c, copy_ids, args.max_new, reset=False, tag_extra="_lossless_post")
        rest_ok, rest_errs = verify_mode_restoration(
            pre_bypass=req_pre["bypass"], post_bypass=req_post["bypass"],
            pre_tokens=req_pre["tokens"], post_tokens=req_post["tokens"],
            mode1_observed=mode1_observed, expected_baseline_bypass=lossless_baseline_bypass,
        )
        finish_request_row({"cell": 4, "name": "mode_transition::lossless_post_mode0::copy", "cell_id": 4,
                            "gated": True, "transition_sent_commands": c.sent_lines[trace_before:],
                            "mode_restoration_ok": rest_ok, "pre_mode_bypass": req_pre["bypass"]},
                           req_post, ref=refs["copy"], node_bound=15, max_new=args.max_new,
                           expect_bypass=True, extra_errors=rest_errs)
        # Cell 4 also checks the EOS/stop prompt on lossless speculative path for exact stop parity (EOS token required).
        stop_args = ([eos_id] if eos_id is not None else [])
        req_eos = run_serve_request(c, eos_ids_prompt, refs["eos_stop"]["max_new"], stop_ids=stop_args, reset=True)
        finish_request_row({"cell": 4, "name": "eos_stop_parity::lossless::copy_eos_prompt", "cell_id": 4, "gated": True},
                           req_eos, ref=refs["eos_stop"], node_bound=15, max_new=refs["eos_stop"]["max_new"],
                           expect_bypass=False, exact_length=False, require_eos=True)
        close_client(c)
        open_clients.remove(c)

        # ---- Cell 5: rollback B70_MUSE_PL_BYPASS=0 ----
        for nb in (15, 1):
            env_over = {"B70_MUSE_DDTREE": "1", "B70_MUSE_PL_BYPASS": "0", "B70_MUSE_DDTREE_NODES": str(nb)}
            tag = f"cell5_rollback_nodes_{nb}"
            c = make_client(tag, draft_path=draft, spec_val=args.spec, env=child_env_for(env_over))
            req = run_serve_request(c, copy_ids, args.max_new, reset=True)
            finish_request_row({"cell": 5, "name": f"PL_BYPASS=0::NODES={nb}::copy_rollback", "cell_id": 5, "gated": True},
                               req, ref=refs["copy"], node_bound=nb, max_new=args.max_new,
                               pl_bypass_enabled=False, forbid_bypass=True)
            close_client(c)
            open_clients.remove(c)

    except BaseException as exc:  # noqa: BLE001 - always write a fail-closed receipt and reap all children
        receipt["aborted"] = True
        receipt["fatal_error"] = f"{type(exc).__name__}: {exc}"
        receipt["abort_reasons"].append(receipt["fatal_error"])
    finally:
        for c in list(open_clients):
            try:
                close_client(c, abort_on_bad=False)
            except Exception as e:  # noqa: BLE001
                receipt["aborted"] = True
                receipt["abort_reasons"].append(f"teardown error on {getattr(c, 'tag', '?')}: {e}")
        try:
            tally = p0.collect_fault_tally(journal, out_dir, tags) if tags else {
                "total_new_gpu_faults": -1 if journal is None else 0, "faults_clean": journal is not None,
                "journal_ok": journal is not None, "journal_fault_lines": 0, "stderr_fault_lines": 0, "stdout_fault_lines": 0,
            }
        except Exception as e:  # noqa: BLE001
            tally = {"total_new_gpu_faults": -1, "faults_clean": False, "journal_ok": False,
                     "journal_fault_lines": -1, "stderr_fault_lines": 0, "stdout_fault_lines": 0,
                     "tally_error": f"{type(e).__name__}: {e}"}
        # De-duplicate by tag (close() caches its result when called more than once).
        by_tag: dict[str, dict[str, Any]] = {}
        for r in receipt["close_records"]:
            by_tag[str(r.get("tag"))] = r
        dedup_closes = list(by_tag.values())
        receipt["close_records"] = dedup_closes
        unreaped_records = sum(1 for r in dedup_closes if r.get("unreaped"))
        unsuccessful_teardowns = sum(1 for r in dedup_closes if not r.get("clean") or r.get("unreaped"))
        with p0._ACTIVE_LOCK:
            leftover_active = sum(1 for p in p0._ACTIVE_PROCS if p.poll() is None)
        unreaped = max(unreaped_records, leftover_active)
        if unreaped or unsuccessful_teardowns:
            receipt["aborted"] = True
        receipt["tally"] = tally
        receipt["journal_ok"] = bool(tally.get("journal_ok"))
        receipt["faults_clean"] = bool(tally.get("faults_clean"))
        receipt["TOTAL_NEW_GPU_FAULTS"] = tally.get("total_new_gpu_faults", -1)
        receipt["total_new_gpu_faults"] = receipt["TOTAL_NEW_GPU_FAULTS"]
        receipt["unreaped_processes"] = unreaped
        receipt["orphan_processes"] = unreaped + leftover_active
        receipt["unsuccessful_teardowns"] = unsuccessful_teardowns
        gated = [r for r in receipt["rows"] if r.get("gated")]
        receipt["summary"] = {
            "gated_total": len(gated), "gated_passed": sum(1 for r in gated if r.get("pass")),
            "gated_failed": sum(1 for r in gated if not r.get("pass")),
            "cells_present": sorted({r.get("cell") for r in gated}),
        }
        receipt["overall_ok"] = bool(
            gated and not receipt["aborted"] and receipt["fatal_error"] is None
            and all(r.get("pass") for r in gated)
            and receipt["faults_clean"] and receipt["TOTAL_NEW_GPU_FAULTS"] == 0
            and unreaped == 0 and receipt["orphan_processes"] == 0 and unsuccessful_teardowns == 0
        )
        receipt["pass"] = receipt["overall_ok"]
        write_receipts(out_dir, receipt)
    print(f"TOTAL_NEW_GPU_FAULTS={receipt['TOTAL_NEW_GPU_FAULTS']}")
    print(f"FINAL_PASS={1 if receipt['overall_ok'] else 0}")
    return (0 if receipt["overall_ok"] else 1), receipt


# --------------------------------------------------------------------------------------------------
# CPU-only self-test (fake --serve binary; zero GPU, zero journalctl)
# --------------------------------------------------------------------------------------------------
FAKE_SERVE_SOURCE = r'''#!/usr/bin/env python3
"""Fake b70_engine --serve for CPU self-test of bench_muse_695_bypass_live.py (no GPU, no SYCL)."""
import hashlib
import os
import re
import sys
import time


def encode_words(text):
    out = []
    for w in text.split():
        h = int.from_bytes(hashlib.sha256(w.encode("utf-8")).digest()[:4], "little")
        out.append(1000 + (h % 90000))
    return out


def next_tok(hist):
    h = 1469598103934665603
    for t in hist[-16:]:
        h = ((h ^ int(t)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return 5000 + (h % 80000)


EOS_PROMPT_TAIL_ID = 424242


def main():
    argv = sys.argv[1:]
    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default
    has_draft = "--draft" in argv
    spec = int(opt("--spec", "0")) if has_draft and "--spec" in argv else 0
    ctx = int(opt("--ctx", "8192"))
    pl_env_raw = os.environ.get("B70_MUSE_PL_BYPASS", "1")
    pl_bypass = pl_env_raw.strip().lower() not in ("0", "false", "off", "no")
    nodes_raw = os.environ.get("B70_MUSE_DDTREE_NODES")
    node_cap = int(nodes_raw) if nodes_raw else None
    inject_overbound = os.environ.get("FAKE_MUSE_INJECT_OVERBOUND", "0") == "1"
    noop_mode = os.environ.get("FAKE_MUSE_NOOP_MODE", "0") == "1"
    startup_delay = float(os.environ.get("FAKE_MUSE_STARTUP_DELAY_S", "0") or 0)
    g2_delay = float(os.environ.get("FAKE_MUSE_G2_DELAY_S", "0") or 0)

    mode_name = opt("--mode", "lossless")
    mode = {"lossless": 0, "balanced": 1, "speed": 2}.get(mode_name, 0)
    pos = 0
    hist = []
    pending = -1
    eos_prompt = False
    if startup_delay > 0:
        time.sleep(startup_delay)
    sys.stdout.write("@@CAP g2=1 sampling=0 cancel=1\n")
    sys.stdout.write(f"@@READY arch=muse-glimmer ctx={ctx} kv=f16 vocab=200100 eos=2 tp=1 slots=1 mtp={spec} tok=1 spec={'dflash2' if has_draft else 'none'} mode={mode_name}\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "Q":
            sys.stdout.write("@@BYE\n")
            sys.stdout.flush()
            return 0
        elif cmd == "R":
            hist = []
            pending = -1
            pos = 0
            eos_prompt = False
            sys.stdout.write("@@OK\n")
            sys.stdout.flush()
        elif cmd == "O" and len(parts) == 3:
            key, val = parts[1], int(parts[2])
            if key == "mode" and 0 <= val <= 2 and pos == 0:
                if not noop_mode:
                    mode = val
                sys.stdout.write("@@OK\n")
            else:
                sys.stdout.write("@@ERR bad_option\n")
            sys.stdout.flush()
        elif cmd == "E" and len(parts) == 2:
            text = bytes.fromhex(parts[1]).decode("utf-8")
            ids = encode_words(text)
            if "Compute 17 + 25" in text:
                ids = ids + [EOS_PROMPT_TAIL_ID]
            sys.stdout.write("@@IDS" + (" " + " ".join(str(i) for i in ids) if ids else "") + "\n")
            sys.stdout.flush()
        elif cmd in ("F", "KP"):
            ids = [int(x) for x in parts[1:]]
            hist = list(ids)
            pos = len(ids)
            eos_prompt = bool(ids and ids[-1] == EOS_PROMPT_TAIL_ID)
            pending = next_tok(hist)
            sys.stdout.write(f"@@FED {len(ids)} {pending} 1.00 restored=0 eval={len(ids)} restore_ms=0.00 cancelled=0\n")
            sys.stdout.flush()
        elif cmd == "G2":
            max_new = int(parts[1])
            if g2_delay > 0:
                time.sleep(g2_delay)
            stops = set(int(x) for x in parts[2:])
            if not stops:
                stops = {2}
            tokens = []
            eos_list = []
            steps = 0
            # Pending token from prefill is emitted without a decode step.
            cur = pending
            pending = -1
            if max_new > 0 and cur >= 0:
                if cur in stops:
                    eos_list.append(cur)
                    sys.stdout.write(f"@@EOS {cur}\n")
                else:
                    tokens.append(cur)
                    hist.append(cur)
                    sys.stdout.write(f"@@TOK {cur}\n")
            while len(tokens) < max_new and not eos_list:
                steps += 1
                per_step = 1 if spec == 0 else min(max(1, spec), max_new - len(tokens))
                for _ in range(per_step):
                    if eos_prompt and len(tokens) >= 2:
                        t = 2
                    else:
                        t = next_tok(hist)
                        if mode == 1:
                            # Balanced mode actually changes output behavior (observable effective-mode switch).
                            t = 90000 + (t % 1000)
                    if t in stops:
                        eos_list.append(t)
                        sys.stdout.write(f"@@EOS {t}\n")
                        break
                    tokens.append(t)
                    hist.append(t)
                    sys.stdout.write(f"@@TOK {t}\n")
                    if len(tokens) >= max_new:
                        break
            done_n = len(tokens)
            sys.stdout.write(f"@@DONE {done_n} 1.00\n")
            sys.stdout.flush()
            # Like real finish_request_impl: print stats AFTER @@DONE, and only if assistant && steps > 0.
            if spec > 0 and steps > 0:
                base = f"[Muse] DFlash-2 steps={steps} guessed={steps * max(1, spec - 1)} kept={steps} prefix={steps}"
                # Simulate bypass strictly on long contexts (copy prompt); non-copy prompt is short.
                if len(hist) - done_n > 2300 and max_new > 1:
                    if pl_bypass:
                        bs = max(1, steps // 4)
                        if inject_overbound:
                            per_b = 15
                        else:
                            per_b = min(node_cap if node_cap is not None else spec, spec, max_new - 1, 15)
                        bg = bs * max(0, per_b)
                        bk = min(bg, bs * max(0, per_b - 1))
                        line = f"{base} bypass={bs}/{bg}/{bk}\n"
                    else:
                        line = f"{base}\n"  # PL_BYPASS=0 omits bypass= field
                else:
                    line = f"{base} bypass=0/0/0\n" if pl_bypass else f"{base}\n"
                sys.stderr.write(line)
                sys.stderr.flush()
        else:
            sys.stdout.write("@@ERR unknown_cmd\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def self_test() -> int:
    checks = 0
    failures: list[str] = []

    def ck(cond: bool, label: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(label)
            print(f"FAIL: {label}", file=sys.stderr)
        else:
            print(f"ok {checks} - {label}")

    # 1. bypass parser: single, multi-request cumulative delta, missing line, PL_BYPASS=0 absent field, malformed.
    l1 = "[Muse] DFlash-2 steps=12 guessed=90 kept=55 prefix=8 bypass=4/31/26"
    l2 = "[Muse] DFlash-2 steps=9 guessed=60 kept=41 prefix=5 tree_steps=2 bypass=3/12/10"
    r1 = parse_bypass_line(l1)
    ck(r1 is not None and (r1["bypass_steps"], r1["bypass_guessed"], r1["bypass_kept"]) == (4, 31, 26)
       and r1["has_bypass_field"], "parser reads bypass=<steps>/<guessed>/<kept> on DFlash-2 line")
    cum1 = l1 + "\n"
    cum2 = cum1 + "other stderr line\n" + l2 + "\n"
    d12 = bypass_cumulative_delta(cum1, cum2)
    ck(d12["bypass_steps"] == 3 and d12["bypass_guessed"] == 12 and d12["bypass_kept"] == 10
       and d12["line_count"] == 1, "multi-request cumulative stderr delta isolates only the new request line")
    miss = parse_bypass_chunk("just some unrelated log output\n")
    ck(miss["present"] is False and miss["bypass_steps"] == 0 and miss["bypass_guessed"] == 0,
       "missing bypass/DF2 line in slice returns present=False and zero counters")
    ck(parse_bypass_line("ordinary prefill banner") is None, "non-DF2 line returns None")
    no_b = parse_bypass_line("[Muse] DFlash-2 steps=8 guessed=40 kept=30 prefix=2")
    ck(no_b is not None and no_b["bypass_steps"] == 0 and no_b["has_bypass_field"] is False,
       "PL_BYPASS=0 DFlash-2 line without bypass= parses as zero bypass with has_bypass_field=False")
    bad_raised = False
    try:
        parse_bypass_line("[Muse] DFlash-2 steps=8 guessed=40 kept=30 bypass=1/two/3")
    except ValueError:
        bad_raised = True
    ck(bad_raised, "malformed bypass= field raises ValueError (fail closed)")
    empty_b_raised = 0
    for empty_ln in ("[Muse] DFlash-2 steps=8 guessed=40 kept=30 bypass=",
                     "[Muse] DFlash-2 steps=8 guessed=40 kept=30 bypass=  \n"):
        try:
            parse_bypass_line(empty_ln)
        except ValueError:
            empty_b_raised += 1
    ck(empty_b_raised == 2, "empty bypass= field rejected with ValueError (never treated as PL_BYPASS=0 rollback)")

    # 2. C++ bound formula and request verifier cases.
    ck(bypass_proposal_bound_cpp(pl_bypass_env=True, has_assistant=True, depth=15, max_new=1, ctx=8192,
                                pos=3000, ddtree_active=True, ddtree_nodes_explicit=True, ddtree_nodes_cfg=1) == 0,
       "C++ bound formula: max_new=1 clamps cap to 0 -> returns 0")
    ck(bypass_proposal_bound_cpp(pl_bypass_env=True, has_assistant=True, depth=15, max_new=3, ctx=8192,
                                pos=3000, ddtree_active=True, ddtree_nodes_explicit=True, ddtree_nodes_cfg=15) == 2,
       "C++ bound formula: max_new=3 clamps cap to max_new-1 == 2")
    ck(bypass_proposal_bound_cpp(pl_bypass_env=True, has_assistant=True, depth=15, max_new=64, ctx=100,
                                pos=98, ddtree_active=False, ddtree_nodes_explicit=False, ddtree_nodes_cfg=0) == 1,
       "C++ bound formula: remaining context (ctx-pos-1 == 1) clamps proposals")
    ck(bypass_proposal_bound_cpp(pl_bypass_env=False, has_assistant=True, depth=15, max_new=64, ctx=8192,
                                pos=3000, ddtree_active=True, ddtree_nodes_explicit=True, ddtree_nodes_cfg=1) == 0,
       "C++ bound formula: PL_BYPASS=0 rollback returns 0 regardless of node bound")

    def mk_cand(n: int = 16) -> dict[str, Any]:
        return {"tokens": list(range(100, 100 + n)), "eos_tokens": [], "done_n": n, "len_tokens": n}

    def mk_ref(n: int = 16) -> dict[str, Any]:
        return {"tokens": list(range(100, 100 + n)), "eos_tokens": [], "done_n": n}

    ref16 = mk_ref(16)
    cand16 = mk_cand(16)
    over1 = {"present": True, "has_bypass_field": True, "steps": 5, "bypass_steps": 5, "bypass_guessed": 15, "bypass_kept": 10}
    v = verify_bypass_result(over1, node_bound=1, spec=15, max_new=16, ctx=8192, prompt_len=2500,
                             ref=ref16, cand=cand16, expect_bypass=True)
    ck(not v["pass"] and not v["bound_ok"], "bound verifier rejects NODES=1 with bypass_guessed=15 (must fail)")
    one_ok = {"present": True, "has_bypass_field": True, "steps": 5, "bypass_steps": 5, "bypass_guessed": 5, "bypass_kept": 4}
    v_ok = verify_bypass_result(one_ok, node_bound=1, spec=15, max_new=16, ctx=8192, prompt_len=2500,
                                ref=ref16, cand=cand16, expect_bypass=True)
    ck(v_ok["pass"] and v_ok["bound_ok"], "bound verifier accepts NODES=1 with guessed=5 across steps=5 (avg 1.0)")
    v_zero_steps = verify_bypass_result({"present": True, "has_bypass_field": True, "steps": 1, "bypass_steps": 1,
                                        "bypass_guessed": 15, "bypass_kept": 5},
                                       node_bound=1, spec=15, max_new=16, ctx=8192, prompt_len=2500,
                                       ref=ref16, cand=cand16, expect_bypass=True)
    ck(not v_zero_steps["pass"], "NODES=1 rejects guessed=15 even in a single bypass step")
    for nb, cap in ((2, 2.0), (7, 7.0), (15, 15.0), (None, 15.0)):
        good_g = int(cap * 4)
        ok_b = {"present": True, "has_bypass_field": True, "steps": 4, "bypass_steps": 4, "bypass_guessed": good_g, "bypass_kept": 4}
        bad_b = dict(ok_b, bypass_guessed=good_g + 4)
        vg = verify_bypass_result(ok_b, node_bound=nb, spec=15, max_new=16, ctx=8192, prompt_len=2500,
                                  ref=cand16, cand=cand16, expect_bypass=True)
        vb = verify_bypass_result(bad_b, node_bound=nb, spec=15, max_new=16, ctx=8192, prompt_len=2500,
                                  ref=cand16, cand=cand16, expect_bypass=True)
        ck(vg["pass"] and not vb["pass"], f"node_bound={nb} allows avg <= {cap} and rejects above {cap}")
    v_ctx_ok = verify_bypass_result(one_ok, node_bound=None, spec=15, max_new=64, ctx=2510, prompt_len=2500,
                                    ref=cand16, cand=cand16, expect_bypass=True)
    v_ctx_tight = verify_bypass_result({"present": True, "has_bypass_field": True, "steps": 2, "bypass_steps": 2,
                                       "bypass_guessed": 20, "bypass_kept": 5},
                                      node_bound=None, spec=15, max_new=64, ctx=2510, prompt_len=2500,
                                      ref=cand16, cand=cand16, expect_bypass=True)
    ck(v_ctx_ok["limit_per_bypass_step"] == 9 and v_ctx_ok["bound_ok"]
       and v_ctx_tight["limit_per_bypass_step"] == 9 and not v_ctx_tight["bound_ok"],
       "verifier applies ctx-pos-1 clamp (ctx-pos-1 = 9; avg 1 passes, avg 10 fails)")
    bad_cand = dict(cand16, tokens=[999] + cand16["tokens"][1:])
    v_par = verify_bypass_result(one_ok, node_bound=1, spec=15, max_new=16, ctx=8192, prompt_len=2500,
                                 ref=ref16, cand=bad_cand, expect_bypass=True)
    ck(not v_par["pass"] and not v_par["parity_ok"], "single-token difference fails 0-ULP greedy parity")
    v_kept0 = verify_bypass_result({"present": True, "has_bypass_field": True, "steps": 4, "bypass_steps": 0,
                                   "bypass_guessed": 0, "bypass_kept": 2},
                                   node_bound=15, spec=15, max_new=16, ctx=8192, prompt_len=2500,
                                   ref=ref16, cand=cand16)
    v_gt = verify_bypass_result({"present": True, "has_bypass_field": True, "steps": 4, "bypass_steps": 4, "bypass_guessed": 2, "bypass_kept": 1},
                                node_bound=15, spec=15, max_new=16, ctx=8192, prompt_len=2500,
                                ref=ref16, cand=cand16)
    ck(not v_kept0["pass"] and not v_kept0["bound_ok"] and not v_gt["pass"] and not v_gt["bound_ok"],
       "verifier rejects b_kept > b_guessed (even at guessed=0) and guessed < steps when steps > 0")

    scrub_keys = ("B70_MUSE_BAL_SPEC", "B70_MUSE_SPEED_SPEC", "B70_MUSE_ADAPT", "B70_MUSE_STEPK_CALIB",
                  "B70_MUSE_WIDE_TREE", "B70_MUSE_LL_ADAPT")
    env_saved = {k: os.environ.get(k) for k in scrub_keys}
    try:
        for k in scrub_keys:
            os.environ[k] = "99"
        scrubbed = child_env_for({})
    finally:
        for k, old in env_saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
    ck(all(k not in scrubbed for k in scrub_keys), "child_env_for scrubs adaptive/spec depth-shifting env knobs")

    class _FakeWireClient:
        def __init__(self, lines: list[bytes]) -> None:
            self._lines = list(lines)

        def send(self, cmd: str) -> None:
            pass

        def receive_line(self, deadline: float) -> tuple[bytes, float]:
            return self._lines.pop(0), time.monotonic()

    done_ok = serve_generate(_FakeWireClient([b"@@TOK 100", b"@@DONE 1 1.0"]), 1)
    malformed_done = 0
    for bad_line in (b"@@DONE", b"@@DONE nope", b"@@DONE -1"):
        try:
            serve_generate(_FakeWireClient([b"@@TOK 100", bad_line]), 1)
        except RuntimeError:
            malformed_done += 1
    mismatched_done = False
    try:
        serve_generate(_FakeWireClient([b"@@TOK 100", b"@@DONE 2 1.0"]), 1)
    except RuntimeError:
        mismatched_done = True
    ck(done_ok["done_n"] == 1 and malformed_done == 3 and mismatched_done,
       "serve_generate rejects malformed/mismatched @@DONE counts (done_n != emitted token list length)")

    # max_new=1: bypass_guessed must be 0; missing DF2 line accepted on max_new=1.
    ref1 = mk_ref(1)
    cand1 = mk_cand(1)
    v_m1_ok = verify_bypass_result(parse_bypass_chunk(""), node_bound=15, spec=15, max_new=1, ctx=8192,
                                   prompt_len=2500, ref=ref1, cand=cand1, expect_bypass=True)
    v_m1_bad = verify_bypass_result({"present": True, "has_bypass_field": True, "bypass_steps": 1,
                                    "bypass_guessed": 1, "bypass_kept": 1},
                                   node_bound=15, spec=15, max_new=1, ctx=8192, prompt_len=2500,
                                   ref=ref1, cand=cand1, expect_bypass=True)
    ck(v_m1_ok["pass"] and not v_m1_bad["pass"], "max_new=1 accepts missing stats line with guessed=0 and rejects guessed>0")
    # Rollback with PL_BYPASS=0 line lacking bypass= field and exact parity passes; nonzero bypass fails.
    rb = parse_bypass_chunk("[Muse] DFlash-2 steps=8 guessed=40 kept=30 prefix=2\n")
    v_rb_ok = verify_bypass_result(rb, node_bound=15, spec=15, max_new=16, ctx=8192, prompt_len=2500,
                                   ref=ref16, cand=cand16, pl_bypass_enabled=False, forbid_bypass=True)
    ck(v_rb_ok["pass"] and v_rb_ok["limit_per_bypass_step"] == 0
       and request_bypass_limit(max_new=16, ctx=8192, prompt_len=2500, spec=15, node_bound=1, pl_bypass_enabled=False) == 0,
       "rollback accepts PL_BYPASS=0 summary line (no bypass= field) and reports disabled bound 0 (not 15/1)")

    # Missing stats / short-copy positive engagement / fixed length / EOS / mode restoration self-tests.
    v_miss_multi = verify_bypass_result(parse_bypass_chunk(""), node_bound=15, spec=15, max_new=16, ctx=8192,
                                        prompt_len=2500, ref=ref16, cand=cand16)
    v_nob_multi = verify_bypass_result(
        parse_bypass_chunk("[Muse] DFlash-2 steps=8 guessed=40 kept=30 prefix=2\n"),
        node_bound=15, spec=15, max_new=16, ctx=8192, prompt_len=2500, ref=ref16, cand=cand16,
    )
    ck(not v_miss_multi["pass"] and not v_miss_multi["bound_ok"]
       and not v_nob_multi["pass"] and not v_nob_multi["bound_ok"],
       "multi-token speculative requests never pass with missing DF2 line or missing bypass= field (no zero coercion)")
    short_zero_fails = all(
        not verify_bypass_result(
            {"present": True, "has_bypass_field": True, "steps": 2, "bypass_steps": 0, "bypass_guessed": 0, "bypass_kept": 0},
            node_bound=15, spec=15, max_new=mn, ctx=8192, prompt_len=2500,
            ref=mk_ref(mn), cand=mk_cand(mn), expect_bypass=True,
        )["pass"]
        for mn in (3, 6)
    )
    short_pos_ok = all(
        verify_bypass_result(
            {"present": True, "has_bypass_field": True, "steps": 2, "bypass_steps": 1, "bypass_guessed": 1, "bypass_kept": 1},
            node_bound=15, spec=15, max_new=mn, ctx=8192, prompt_len=2500,
            ref=mk_ref(mn), cand=mk_cand(mn), expect_bypass=True,
        )["pass"]
        for mn in (3, 6)
    )
    ck(short_zero_fails and short_pos_ok,
       "eligible short-copy max_new=3/6 require positive bypass_steps/bypass_guessed while max_new=1 stays cap=0")
    v_trunc2 = verify_bypass_result(dict(one_ok), node_bound=15, spec=15, max_new=6, ctx=8192,
                                    prompt_len=2500, ref=mk_ref(2), cand=mk_cand(2))
    v_trunc0 = verify_bypass_result(dict(one_ok), node_bound=15, spec=15, max_new=6, ctx=8192,
                                    prompt_len=2500, ref=mk_ref(0), cand=mk_cand(0))
    v_eos_miss = verify_bypass_result(
        parse_bypass_chunk("[Muse] DFlash-2 steps=2 guessed=2 kept=2 prefix=1 bypass=0/0/0\n"),
        node_bound=15, spec=15, max_new=32, ctx=8192, prompt_len=30, ref=mk_ref(2), cand=mk_cand(2),
        exact_length=False, require_eos=True,
    )
    eos_ref_ok = {"tokens": [100, 101], "eos_tokens": [2], "done_n": 2}
    v_eos_ok = verify_bypass_result(
        parse_bypass_chunk("[Muse] DFlash-2 steps=1 guessed=2 kept=2 prefix=1 bypass=0/0/0\n"),
        node_bound=15, spec=15, max_new=32, ctx=8192, prompt_len=30, ref=eos_ref_ok, cand=eos_ref_ok,
        exact_length=False, require_eos=True,
    )
    ck(not v_trunc2["pass"] and not v_trunc2["length_ok"] and not v_trunc0["pass"]
       and not v_eos_miss["pass"] and not v_eos_miss["eos_ok"] and v_eos_ok["pass"],
       "fixed-length cells reject identically truncated/empty ref+cand pairs and eos_stop requires real EOS token")
    b_pre = {"bypass_steps": 4, "bypass_guessed": 59, "bypass_kept": 59}
    mr_ok, _ = verify_mode_restoration(pre_bypass=b_pre, post_bypass=dict(b_pre), pre_tokens=[1, 2], post_tokens=[1, 2],
                                       mode1_observed=True)
    mr_noop, _ = verify_mode_restoration(pre_bypass=b_pre, post_bypass=dict(b_pre), pre_tokens=[1, 2], post_tokens=[1, 2],
                                         mode1_observed=False)
    mr_diff, _ = verify_mode_restoration(pre_bypass=b_pre, post_bypass={"bypass_steps": 3, "bypass_guessed": 30, "bypass_kept": 30},
                                         pre_tokens=[1, 2], post_tokens=[1, 2], mode1_observed=True)
    ck(mr_ok and not mr_noop and not mr_diff,
       "mode restoration verifier rejects no-op mode transition and post-transition bypass counter drift")

    # 3. Prompt generator on a deterministic fake tokenizer.
    vocab: dict[str, int] = {}

    def fake_encode(text: str) -> list[int]:
        out = []
        for w in text.split():
            if w not in vocab:
                vocab[w] = 1000 + len(vocab)
            out.append(vocab[w])
        return out

    bundle = build_copy_token_ids(fake_encode)
    p_len = bundle["passage_tokens"]
    ids = bundle["prompt_ids"]
    ck(ids[bundle["tail_start"]:] == ids[:bundle["tail_tokens"]] and bundle["tail_start"] >= MIN_FIRST_SPAN_TOKENS
       and bundle["source_distance_min"] > RING_WINDOW, "copy prompt tail repeats passage prefix beyond 2048-token ring")
    ck(ids == build_copy_token_ids(fake_encode)["prompt_ids"], "copy prompt generator is deterministic")
    nc_ids = fake_encode(NON_COPY_PROMPT_TEXT)
    grams = [tuple(nc_ids[i:i + 16]) for i in range(0, max(0, len(nc_ids) - 16), 4)]
    ck(len(nc_ids) < RING_WINDOW and len(set(grams)) == len(grams), "non-copy control has <2048 tokens and no repeated 16-grams")
    ck(len(set(ids[:p_len])) >= 3, "copy passage is not token boilerplate (distinct >= 3)")

    # 4. Receipt writer (JSON + Markdown, non-ASCII roundtrip).
    with tempfile.TemporaryDirectory(prefix="muse695_rcpt_") as td:
        r = {"overall_ok": True, "pass": True, "created_utc": utc_now(), "card": 0, "kv": "f16", "ctx": 8192,
             "spec": 15, "binary": "/x", "model": "µ.gguf", "draft": "d.gguf", "TOTAL_NEW_GPU_FAULTS": 0,
             "faults_clean": True, "journal_ok": True, "unreaped_processes": 0, "orphan_processes": 0,
             "spec_stats_note": "serve", "bound_formula": "min()", "rows": [
                 {"cell": 2, "name": "NODES=1::copy", "gated": True, "pass": True,
                  "request": {"bypass": {"bypass_steps": 3, "bypass_guessed": 3, "bypass_kept": 3}},
                  "verdict": {"avg_guessed_per_bypass_step": 1.0, "limit_per_bypass_step": 1, "parity_ok": True, "errors": []}}
             ]}
        jp, mp = write_receipts(Path(td), r)
        loaded = json.loads(jp.read_text(encoding="utf-8"))
        md_txt = mp.read_text(encoding="utf-8")
        ck(loaded["model"] == "µ.gguf" and "muse_695_bypass_receipt" in jp.name and "NODES=1::copy" in md_txt
           and "Total new GPU faults: `0`" in md_txt, "receipt writer emits valid JSON + Markdown receipt")

    # 5. Fake --serve end-to-end campaign (CPU-only, strict no-journalctl guard).
    with tempfile.TemporaryDirectory(prefix="muse695_e2e_") as td:
        tdp = Path(td)
        fake_bin = tdp / "fake_b70_engine"
        fake_bin.write_text(FAKE_SERVE_SOURCE, encoding="utf-8")
        fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        m_file = tdp / "model.gguf"
        d_file = tdp / "draft.gguf"
        m_file.write_bytes(b"fake-model")
        d_file.write_bytes(b"fake-draft")

        # Patch p0._journal_run to explode if anything touches journalctl during self-test.
        orig_jrun = p0._journal_run
        def _no_journal(*a: Any, **k: Any) -> str:
            raise AssertionError("journalctl must never be invoked during --self-test")
        p0._journal_run = _no_journal  # type: ignore[assignment]
        try:
            fake_journal = p0.FaultJournal(fake=True)
            args = argparse.Namespace(
                binary=str(fake_bin), model=str(m_file), draft=str(d_file), card=0, ctx=8192, kv="f16",
                spec=15, out_dir=tdp / "live", max_new=32,
            )
            rc, rec = run_campaign(args, journal=fake_journal, client_cls=MuseServeClient)
            ck(rc == 0 and rec["overall_ok"] is True and rec["TOTAL_NEW_GPU_FAULTS"] == 0,
               f"fake --serve e2e full campaign passes with 0 faults (rc={rc}, err={rec.get('fatal_error')}, "
               f"failed={[r.get('name') + ':' + str((r.get('verdict') or {}).get('errors')) for r in rec['rows'] if r.get('gated') and not r.get('pass')]})")
            ck(rec["unreaped_processes"] == 0 and rec["orphan_processes"] == 0 and rec["unsuccessful_teardowns"] == 0,
               "fake --serve e2e reaps every child cleanly (0 orphans, 0 unsuccessful teardowns)")
            cells_seen = {r["cell"] for r in rec["rows"] if r.get("gated")}
            ck(cells_seen == {2, 3, 4, 5} and rec["summary"]["gated_failed"] == 0,
               f"e2e exercised gated cells 2,3,4,5 (cells={sorted(cells_seen)})")
            # Confirm cell 2 non-copy had 0 bypass steps and copy had >0 bypass steps, and NODES=1 avg <= 1.
            n1_copy = next(r for r in rec["rows"] if r.get("name") == "NODES=1::copy")
            n1_nc = next(r for r in rec["rows"] if r.get("name") == "NODES=1::non_copy_control")
            m1 = next(r for r in rec["rows"] if r.get("name") == "NODES=15::max_new=1")
            rb_row = next(r for r in rec["rows"] if r.get("name") == "PL_BYPASS=0::NODES=15::copy_rollback")
            post_row = next(r for r in rec["rows"] if r.get("name") == "mode_transition::lossless_post_mode0::copy")
            eos_row = next(r for r in rec["rows"] if r.get("name") == "eos_stop_parity::lossless::copy_eos_prompt")
            n15_copy = next(r for r in rec["rows"] if r.get("name") == "NODES=15::copy")
            rb_post = rb_row["verdict"]["limit_per_bypass_step"]
            ck(n1_copy["request"]["bypass"]["bypass_steps"] > 0
               and n1_copy["verdict"]["avg_guessed_per_bypass_step"] <= 1.0
               and n1_nc["request"]["bypass"]["bypass_steps"] == 0
               and m1["request"]["bypass"]["bypass_guessed"] == 0
               and rb_row["request"]["bypass"]["bypass_steps"] == 0 and rb_post == 0,
               "e2e observations match expected copy/control/max_new=1/rollback bypass behavior (rollback bound=0)")
            ck(rec["summary"]["gated_total"] == 20 and rec["summary"]["gated_passed"] == 20
               and rec["cell1_reference"]["eos_stop_eos_hit"] is True
               and eos_row["request"]["eos_tokens"] and eos_row["pass"]
               and post_row.get("mode_restoration_ok") is True
               and all(post_row["request"]["bypass"][k] == n15_copy["request"]["bypass"][k]
                       for k in ("bypass_steps", "bypass_guessed", "bypass_kept")),
               "e2e keeps 20/20 gated rows with real EOS stop token and restored post-transition lossless bypass baseline")

            # Negative e2e: fake engine violates NODES=1 cap -> campaign must fail closed with rc != 0 and unreaped==0.
            args_bad = argparse.Namespace(**vars(args))
            args_bad.out_dir = tdp / "live_bad"
            env_backup = os.environ.get("FAKE_MUSE_INJECT_OVERBOUND")
            os.environ["FAKE_MUSE_INJECT_OVERBOUND"] = "1"
            try:
                rc_bad, rec_bad = run_campaign(args_bad, journal=p0.FaultJournal(fake=True), client_cls=MuseServeClient)
            finally:
                if env_backup is None:
                    os.environ.pop("FAKE_MUSE_INJECT_OVERBOUND", None)
                else:
                    os.environ["FAKE_MUSE_INJECT_OVERBOUND"] = env_backup
            ck(rc_bad != 0 and rec_bad["overall_ok"] is False and rec_bad["summary"]["gated_failed"] > 0
               and rec_bad["unreaped_processes"] == 0,
               "e2e over-bound fake engine fails closed (rc!=0, receipt written, 0 orphans)")

            def _run_fake(extra_env: dict[str, str], out_name: str, *, journal_obj: Any = None,
                          client_cls: Any = MuseServeClient) -> tuple[int, dict[str, Any], float]:
                saved_env = {k: os.environ.get(k) for k in extra_env}
                for k, v in extra_env.items():
                    os.environ[k] = v
                a2 = argparse.Namespace(**vars(args))
                a2.out_dir = tdp / out_name
                t_start = time.monotonic()
                try:
                    rc_x, rec_x = run_campaign(
                        a2, journal=journal_obj if journal_obj is not None else p0.FaultJournal(fake=True),
                        client_cls=client_cls,
                    )
                finally:
                    for k, old in saved_env.items():
                        if old is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = old
                return rc_x, rec_x, time.monotonic() - t_start

            def _no_live_procs() -> bool:
                with p0._ACTIVE_LOCK:
                    return all(p.poll() is not None for p in p0._ACTIVE_PROCS)

            # P2 #7: mode transition no-op must fail even though fake replies @@OK to O mode 1/0.
            rc_nm, rec_nm, _ = _run_fake({"FAKE_MUSE_NOOP_MODE": "1"}, "live_noop_mode")
            ck(rc_nm != 0 and rec_nm["overall_ok"] is False and "no-op" in (rec_nm.get("fatal_error") or "")
               and _no_live_procs(), "e2e rejects no-op O mode 1 transition (@@OK but effective mode unchanged)")

            # P1 #5: clean=False or unreaped=True teardown aborts immediately before launching the next server.
            class _BadCloseClient(MuseServeClient):
                launches = 0
                kind = "clean"

                def __init__(self, *a: Any, **kw: Any) -> None:
                    _BadCloseClient.launches += 1
                    super().__init__(*a, **kw)

                def close(self, **kw: Any) -> dict[str, Any]:
                    res = super().close(**kw)
                    bad = dict(res)
                    if _BadCloseClient.kind == "unreaped":
                        bad["unreaped"] = True
                    else:
                        bad["clean"] = False
                    self.close_result = bad
                    return bad

            bad_close_ok = True
            for kind in ("clean", "unreaped"):
                _BadCloseClient.kind = kind
                _BadCloseClient.launches = 0
                rc_bc, rec_bc, _ = _run_fake({}, f"live_bad_close_{kind}", client_cls=_BadCloseClient)
                bad_close_ok = bad_close_ok and (
                    rc_bc != 0 and rec_bc["aborted"] is True and rec_bc["overall_ok"] is False
                    and _BadCloseClient.launches == 1 and "teardown" in (rec_bc.get("fatal_error") or "")
                    and _no_live_procs()
                )
            ck(bad_close_ok, "campaign aborts immediately on clean=False or unreaped=True teardown (next server never launched)")

            # P1 #4: journal-only fault during server startup (stderr/stdout clean) aborts before @@READY.
            class _CountingClient(MuseServeClient):
                launches = 0

                def __init__(self, *a: Any, **kw: Any) -> None:
                    _CountingClient.launches += 1
                    super().__init__(*a, **kw)

            class _StartupJournal:
                def __init__(self, mode: str = "fault") -> None:
                    self.t0 = time.monotonic()
                    self.mode = mode

                def since_cursor(self) -> Any:
                    if time.monotonic() - self.t0 >= 0.35:
                        if self.mode == "none":
                            return None
                        return ["Fault response 0xbeef (injected journal-only startup fault)"]
                    return []

            _CountingClient.launches = 0
            rc_js, rec_js, dt_js = _run_fake(
                {"FAKE_MUSE_STARTUP_DELAY_S": "1.4"}, "live_j_start_fault",
                journal_obj=_StartupJournal("fault"), client_cls=_CountingClient,
            )
            ck(rc_js != 0 and rec_js["aborted"] is True and rec_js["overall_ok"] is False
               and _CountingClient.launches == 1 and dt_js < 3.0 and rec_js.get("prompts") is None
               and "journal" in (rec_js.get("fatal_error") or "").lower()
               and _no_live_procs() and rec_js["unreaped_processes"] == 0,
               "journal-only GPU fault during server startup aborts immediately via abort_check (no @@READY, child reaped)")

            _CountingClient.launches = 0
            rc_jn, rec_jn, dt_jn = _run_fake(
                {"FAKE_MUSE_STARTUP_DELAY_S": "1.4"}, "live_j_start_readfail",
                journal_obj=_StartupJournal("none"), client_cls=_CountingClient,
            )
            ck(rc_jn != 0 and rec_jn["aborted"] is True and rec_jn["overall_ok"] is False
               and _CountingClient.launches == 1 and dt_jn < 3.0 and rec_jn.get("prompts") is None
               and "journal" in (rec_jn.get("fatal_error") or "").lower() and _no_live_procs(),
               "journal read failure (None) during server startup aborts immediately and reaps child")

            # P1 #4: journal-only fault during an in-flight request (engine sleeping in G2, emitting nothing).
            class _TrackingClient(MuseServeClient):
                instances: list[Any] = []

                def __init__(self, *a: Any, **kw: Any) -> None:
                    super().__init__(*a, **kw)
                    _TrackingClient.instances.append(self)

            class _RequestJournal:
                def since_cursor(self) -> list[str]:
                    sent_g2 = any(
                        any(ln.startswith("G2 ") for ln in getattr(c, "sent_lines", []))
                        for c in _TrackingClient.instances
                    )
                    return ["GPU HANG (injected journal-only request fault)"] if sent_g2 else []

            _TrackingClient.instances = []
            _CountingClient.launches = 0
            rc_jr, rec_jr, dt_jr = _run_fake(
                {"FAKE_MUSE_G2_DELAY_S": "1.5"}, "live_j_req_fault",
                journal_obj=_RequestJournal(), client_cls=_TrackingClient,
            )
            ck(rc_jr != 0 and rec_jr["aborted"] is True and rec_jr["overall_ok"] is False
               and rec_jr.get("refs") == {} and dt_jr < 4.0 and len(_TrackingClient.instances) == 1
               and "journal" in (rec_jr.get("fatal_error") or "").lower()
               and _no_live_procs() and rec_jr["unreaped_processes"] == 0,
               "journal-only fault during active G2 request aborts without leaving request running or launching next server")
        finally:
            p0._journal_run = orig_jrun  # type: ignore[assignment]

    print(f"SELF-TEST {'PASS' if not failures else 'FAIL'}: {checks - len(failures)}/{checks} checks passed")
    return 0 if not failures else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=DEFAULT_BINARY, help="b70_engine binary path (default %(default)s)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Muse Glimmer target GGUF")
    ap.add_argument("--draft", default=DEFAULT_DRAFT, help="DFlash-2 draft GGUF")
    ap.add_argument("--card", type=int, default=DEFAULT_CARD)
    ap.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    ap.add_argument("--kv", default=DEFAULT_KV)
    ap.add_argument("--spec", type=int, default=DEFAULT_SPEC, help="DFlash-2 speculative depth (1..15)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW, help="max_new for full copy/non-copy runs")
    ap.add_argument("--self-test", action="store_true", help="strictly CPU-only self-test (no GPU, no journalctl)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    rc, _ = run_campaign(args)
    return rc


if __name__ == "__main__":
    sys.exit(main())
