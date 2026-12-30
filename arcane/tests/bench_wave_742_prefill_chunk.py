#!/usr/bin/env python3
"""Wave 742 lossless prefill-chunk sweep + phase-injected cancel qualification runner.

Reuses the Wave-P0 subprocess, EngineWorker, wire-spy and fault-hygiene machinery from
``bench_wave_p0_cancel_live.py`` instead of duplicating it. Pure stdlib (+ repo's
``universal_server`` via that module).

Per model (``256`` control always runs FIRST):
  - B70_PREFILL_CHUNK=<chunk>, B70_HOST_CACHE=0, --mode lossless, full 16-bit KV.
  - Uncancelled baseline prefill throughput/TTFT/SHA, overhead vs 256, T_chunk floor.
  - Ragged-tail probe (default 257 tokens), live-VRAM KP partial-prefix continuation,
    idle stale-X, reset and sampling-rewind gates.
  - Phase-injected KP prefill cancels (early/mid/late/p0_30ms) in balanced AB/BA order.
  - Raw F cancel and EngineWorker KP cancel checks on --worker-chunks.

--self-test is strictly CPU-only: never touches GPUs, journalctl, or model weights.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
from unittest.mock import patch

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import bench_wave_p0_cancel_live as p0  # noqa: E402
import universal_server as server  # noqa: E402  (re-exported / used for worker types)
from bench_wave_p0_cancel_live import (  # noqa: E402,F401
    CANCEL_P95_BUDGET_MS,
    DEFAULT_BINARY,
    MODELS,
    PREFILL_CANCEL_BUDGET_MS,
    FaultJournal,
    RawServeClient,
    _make_ids,
    _ObservedEngineWorker,
    _build_pool,
    _worker_prefill_generate,
    collect_fault_tally,
    nearest_rank_p95,
    parse_fed,
    reap_bounded,
    sha_ids,
)

DEFAULT_OUT_DIR = Path("/tmp/wave742_live")
PHASES: tuple[str, ...] = ("early", "mid", "late", "p0_30ms")
PHASE_FRACS: dict[str, float] = {"early": 0.15, "mid": 0.50, "late": 0.85}
BUDGET_60MS = float(PREFILL_CANCEL_BUDGET_MS)
assert BUDGET_60MS == 60.0, "Wave-742 user-facing cancel budget is fixed at 60.0 ms"


# --------------------------------------------------------------------------------------------------
# Pure helpers (unit-tested directly by --self-test)
# --------------------------------------------------------------------------------------------------
def parse_int_list(text: str, *, name: str, allow_empty: bool = False) -> list[int]:
    raw = str(text or "").strip()
    if not raw or raw.lower() == "none":
        if allow_empty:
            return []
        raise ValueError(f"--{name} must not be empty")
    out: list[int] = []
    for part in raw.replace(" ", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            val = int(part)
        except ValueError as exc:
            raise ValueError(f"--{name} invalid integer {part!r}") from exc
        if val <= 0:
            raise ValueError(f"--{name} values must be positive, got {val}")
        if val not in out:
            out.append(val)
    if not out and not allow_empty:
        raise ValueError(f"--{name} must list at least one positive integer")
    return out


def parse_models_arg(values: Sequence[str] | None) -> list[str] | None:
    if not values:
        return None
    out: list[str] = []
    for item in values:
        for key in str(item).split(","):
            key = key.strip()
            if not key:
                continue
            if key not in MODELS:
                raise ValueError(f"unknown model {key!r}; valid keys: {', '.join(MODELS)}")
            if key not in out:
                out.append(key)
    return out or None


def ordered_chunks(chunks: Sequence[int]) -> list[int]:
    """256 control FIRST, then remaining requested chunks in their given order."""
    rest = [int(c) for c in chunks if int(c) != 256]
    return [256, *rest]


def ab_ba_schedule(phases: Sequence[str], reps: int) -> list[str]:
    """Balanced AB/BA order: reps=2 -> A then B (early,mid,late,p0,p0,late,mid,early)."""
    if reps < 1:
        raise ValueError("reps must be >= 1")
    fwd = list(phases)
    rev = list(reversed(fwd))
    raw: list[str] = []
    for _ in range((reps + 1) // 2):
        raw.extend(fwd)
        raw.extend(rev)
    counts = {p: 0 for p in fwd}
    out: list[str] = []
    for p in raw:
        if counts[p] < reps:
            counts[p] += 1
            out.append(p)
    return out


def phase_target_offset_ms(phase: str, t_chunk_ms: float) -> float:
    if phase == "p0_30ms":
        return 30.0
    if phase not in PHASE_FRACS:
        raise ValueError(f"unknown cancel phase {phase!r}")
    return PHASE_FRACS[phase] * t_chunk_ms


def planned_delay_ms(phase: str, t_chunk_ms: float, prefill_ms: float) -> float:
    """Scheduled delay after prefill send before X, estimated from average T_chunk.

    For early/mid/late, schedule at (1.0 + frac) * T_chunk so the request aims for chunk 1,
    clamped strictly below 0.6 * prefill_ms so X is requested before the prompt finishes.
    Average T_chunk is an estimate, not an exact intra-chunk hardware timestamp; the actual
    stop chunk is recorded per trial via chunk_idx_at_stop / unique_eval_chunks.
    """
    if t_chunk_ms <= 0 or prefill_ms <= 0:
        raise ValueError("t_chunk_ms and prefill_ms must be positive")
    if phase == "p0_30ms":
        raw_ms = 30.0
    elif phase in PHASE_FRACS:
        raw_ms = (1.0 + PHASE_FRACS[phase]) * t_chunk_ms
    else:
        raise ValueError(f"unknown cancel phase {phase!r}")
    cap_ms = 0.6 * prefill_ms
    if cap_ms > 1.0:
        return max(0.0, min(raw_ms, cap_ms - 1e-3))
    return max(0.0, min(raw_ms, cap_ms * 0.9))


def delay_s_from_ms(delay_ms: float) -> float:
    return max(0.0, float(delay_ms) / 1000.0)


def effective_chunk_lossless(chunk: int, mode: str = "lossless") -> int:
    """Effective prefill chunk size; lossless mode caps chunk size at 256 on the engine."""
    c = int(chunk)
    if c <= 0:
        raise ValueError(f"chunk must be positive, got {c}")
    return min(c, 256) if mode == "lossless" else c


def eval_in_partial_range(eval_n: Any, prompt_len: int) -> bool:
    """Strict partial prefill cancel: 0 < eval < len(prompt) (rejects queued eval=0 and full eval)."""
    return (isinstance(eval_n, int) and not isinstance(eval_n, bool)
            and 0 < int(eval_n) < int(prompt_len))


def validate_ref_tokens(value: Any) -> int:
    v = int(value)
    if v < 1:
        raise ValueError(f"--ref-tokens must be >= 1, got {v}")
    return v


def compute_budget_60ms_all_pass(model_rows: Sequence[dict[str, Any]],
                                aux_rows: Sequence[dict[str, Any]]) -> bool:
    """Budget summary over main phase cancels AND auxiliary raw F / worker KP cancels."""
    model_ok = bool(model_rows) and all(r.get("budget_60ms_pass") is True for r in model_rows)
    aux_ok = all(a.get("budget_60ms_pass") is True for a in aux_rows)
    return bool(model_ok and aux_ok)


def nearest_rank(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    vals = sorted(float(v) for v in values)
    return vals[min(len(vals) - 1, max(0, math.ceil(q * len(vals)) - 1))]


def summarize_latencies(cancel_ms_values: Sequence[float],
                        ratios: Sequence[float] | None = None) -> dict[str, Any]:
    vals = [float(v) for v in cancel_ms_values]
    p95 = nearest_rank_p95(vals)
    rs = [float(r) for r in ratios] if ratios is not None else []
    return {
        "n": len(vals),
        "p50_ms": round(nearest_rank(vals, 0.50), 3) if vals else None,
        "p95_ms": round(p95, 3) if vals else None,
        "p99_ms": round(nearest_rank(vals, 0.99), 3) if vals else None,
        "max_ms": round(max(vals), 3) if vals else None,
        "budget_ms": BUDGET_60MS,
        "budget_60ms_pass": bool(vals) and p95 <= BUDGET_60MS,
        "ratio_median": round(statistics.median(rs), 4) if rs else None,
        "ratio_max": round(max(rs), 4) if rs else None,
    }


# --------------------------------------------------------------------------------------------------
# Wire-level raw prefill cancel (exact request / terminal FED timestamps)
# --------------------------------------------------------------------------------------------------
def raw_prefill_cancel(client: RawServeClient, ids: Sequence[int], *, mode: str = "KP",
                       delay_s: float = 0.03, timeout_s: float = 30.0) -> dict[str, Any]:
    p0._check_client_abort(client)
    start_idx = len(client.sent_lines)
    client.send(f"{mode} " + " ".join(str(i) for i in ids) + "\n")
    time.sleep(delay_s)
    cancel_req_ns = time.monotonic_ns()
    client.send("X\n")
    deadline = time.monotonic() + timeout_s
    while True:
        line, arr_ns = client.receive_line(min(deadline, time.monotonic() + 5.0))
        if line.startswith(b"@@FED"):
            terminal_fed_ns = arr_ns
            fed = parse_fed(line.decode("utf-8", errors="replace"))
            wire_texts = list(client.sent_lines[start_idx:])
            expected_wire = [f"{mode} " + " ".join(str(i) for i in ids), "X"]
            cancel_ms = (terminal_fed_ns - cancel_req_ns) / 1e6
            fed_n = fed.get("n")
            eval_n = fed.get("eval")
            cancelled_ok = bool(
                fed.get("ok") and fed.get("cancelled") == "1"
                and isinstance(fed_n, int) and fed_n == len(ids)
                and eval_in_partial_range(eval_n, len(ids))
                and wire_texts == expected_wire and math.isfinite(cancel_ms) and cancel_ms >= 0.0
            )
            return {
                "fed": fed, "cancel_req_ns": cancel_req_ns, "terminal_fed_ns": terminal_fed_ns,
                "cancel_ms": cancel_ms, "eval": eval_n, "fed_n": fed_n,
                "cancelled": fed.get("cancelled"), "restored_fed": fed.get("restored", 0),
                "cancelled_ok": cancelled_ok, "wire_ok": wire_texts == expected_wire,
                "wire_texts": wire_texts,
            }
        if line.startswith(b"@@ERR"):
            raise RuntimeError(f"{mode} prefill cancel got {line!r}")


# --------------------------------------------------------------------------------------------------
# Worker KP cancel helper (reuses _worker_prefill_generate + _ObservedEngineWorker via WorkerBackendClient)
# --------------------------------------------------------------------------------------------------
def run_worker_kp_cancel(worker_client: p0.WorkerBackendClient, ids: Sequence[int],
                         delay_s: float) -> dict[str, Any]:
    p0._check_client_abort(worker_client)
    worker: _ObservedEngineWorker = worker_client.worker
    worker.reset()
    cancel = threading.Event()
    holder: dict[str, int] = {}
    orig_set = cancel.set

    def timed_set() -> None:
        holder["t_set_ns"] = time.monotonic_ns()
        orig_set()

    cancel.set = timed_set  # type: ignore[method-assign]
    tmr = threading.Timer(delay_s, cancel.set)
    tmr.daemon = True
    tmr.start()
    try:
        res = _worker_prefill_generate(worker, list(ids), 8, cancel_event=cancel)
    finally:
        tmr.cancel()
        tmr.join(timeout=2.0)
    fed = res["fed"]
    fed_ns = res.get("fed_ns")
    t_set_ns = holder.get("t_set_ns")
    cancel_ms = ((fed_ns - t_set_ns) / 1e6) if (fed_ns is not None and t_set_ns is not None) else 1e9
    engine_cancelled = bool(res.get("cancelled_exc") and res.get("engine_cancelled")
                            and fed.get("cancelled") == "1" and not res.get("err"))
    wire_texts = [str(w).strip() for w in (res.get("wires") or [])]
    expected_kp_wire = "KP " + " ".join(str(i) for i in ids)
    # Captured wire must carry the expected KP prefill followed by a bare X cancel.
    wire_ok = bool(
        expected_kp_wire in wire_texts and "X" in wire_texts
        and wire_texts.index(expected_kp_wire) < wire_texts.index("X")
    )
    # Confirm worker pipe is still synchronized after cancel.
    p0._check_client_abort(worker_client)
    probe_out: list[int] = []
    synced = False
    try:
        worker.generate_with_reason(list(ids[:16]), 2, [], probe_out.append)
        synced = not worker.broken and bool(probe_out)
    except Exception:
        synced = False
    eval_n = fed.get("eval")
    fed_n = fed.get("n")
    cancelled_ok = bool(engine_cancelled and wire_ok and fed_n == len(ids)
                        and eval_in_partial_range(eval_n, len(ids)) and synced)
    return {
        "cancel_ms": cancel_ms, "cancel_req_ns": t_set_ns, "terminal_fed_ns": fed_ns,
        "eval": eval_n, "fed_n": fed_n, "cancelled": fed.get("cancelled"),
        "cancelled_ok": cancelled_ok, "wire_ok": wire_ok, "synced": synced,
        "engine_cancelled": engine_cancelled, "reason": res.get("reason"),
    }


# --------------------------------------------------------------------------------------------------
# Per-(model, chunk) qualification
# --------------------------------------------------------------------------------------------------
def _raw_launch(binary: Path, model_path: Path, args: argparse.Namespace, chunk: int,
                out_dir: Path, tag: str) -> RawServeClient:
    client = RawServeClient(
        binary, model_path, card=args.card, ctx=args.ctx, kv=args.kv, out_dir=out_dir, tag=tag,
        extra_env={"B70_PREFILL_CHUNK": str(chunk), "B70_HOST_CACHE": "0",
                   **dict(getattr(args, "_extra_env", None) or {})},
    )
    return client


def qualify_chunk(model_name: str, chunk: int, base: dict[str, Any] | None,
                  args: argparse.Namespace, pool: list[int],
                  make_raw: Callable[[int, str], RawServeClient],
                  client_holder: list[Any]) -> dict[str, Any]:
    tag = f"w742.{model_name}.chunk{chunk}.raw"
    row: dict[str, Any] = {
        "model": model_name, "chunk": chunk, "status": "FAIL", "pass": False,
        "lossless_ok": False, "budget_60ms_pass": False, "error": None,
    }
    client: RawServeClient | None = None
    close_info: dict[str, Any] = {"clean": True, "unreaped": False}
    prefill_tokens = int(args.prefill_tokens)
    ref_tokens = validate_ref_tokens(args.ref_tokens)
    eff_chunk = effective_chunk_lossless(chunk, str(getattr(args, "mode", "lossless")))
    prompt = _make_ids(pool, prefill_tokens, offset=17)
    ragged_n = int(args.ragged_tokens)
    ragged_ids = _make_ids(pool, max(1, ragged_n), offset=31) if ragged_n > 0 else []
    short_probe = _make_ids(pool, 16, offset=77)

    def reset_greedy() -> None:
        assert client is not None
        client.command("R", timeout=30.0)
        if client.caps.get("sampling") == "1":
            client.command("S reset", timeout=30.0)

    try:
        client = make_raw(chunk, tag)
        client_holder.append(client)
        if not getattr(client, "supports_cancel", False):
            raise RuntimeError("engine @@CAP does not advertise cancel=1")
        if client.caps.get("host_cache") not in (None, "0"):
            raise RuntimeError(f"B70_HOST_CACHE=0 not active: cap={client.caps.get('host_cache')}")
        row["caps"] = dict(client.caps)

        # 2. Uncancelled baseline (F after clean R + S reset).
        reset_greedy()
        fed0 = client.prefill(prompt, mode="F")
        prefill_ms = float(fed0.get("ms") or 0.0)
        if prefill_ms <= 0.0:
            prefill_ms = float(fed0["ttfed_ms"])
        n_base_gen = max(32, ref_tokens)
        gen0 = client.generate(n_base_gen, gen_timeout_s=120.0)
        toks0_full = list(gen0["tokens"])
        toks0 = toks0_full[:32]
        if (gen0.get("reason") == "cancelled" or len(toks0) != 32 or len(toks0_full) < n_base_gen
                or not fed0.get("ok") or fed0.get("cancelled") != "0"):
            raise RuntimeError(f"uncancelled baseline failed: reason={gen0.get('reason')} n_tok={len(toks0)}")
        sha0 = sha_ids(toks0)
        sha_cont_same_ref = sha_ids(toks0_full[:ref_tokens])
        prefill_tok_s = prefill_tokens / (prefill_ms / 1000.0)
        ttft_ms = gen0.get("ttft_from_kp_ms")
        n_chunks = max(1, math.ceil(prefill_tokens / eff_chunk))
        t_chunk_ms = prefill_ms / n_chunks
        row.update({
            "prefill_ms": round(prefill_ms, 3), "prefill_tok_s": round(prefill_tok_s, 2),
            "ttft_ms": round(float(ttft_ms), 3) if ttft_ms is not None else None,
            "fed_ttfed_ms": round(float(fed0["ttfed_ms"]), 3), "n_chunks": n_chunks,
            "eff_chunk": eff_chunk, "base_sha": sha0, "t_chunk_ms": round(t_chunk_ms, 4),
        })

        # 3. Ragged-tail probe (257 tokens by default).
        ragged_sha: str | None = None
        expected_ragged_gen = 16
        if ragged_n > 0:
            reset_greedy()
            fr = client.prefill(ragged_ids, mode="F")
            gr = client.generate(expected_ragged_gen, gen_timeout_s=60.0)
            ragged_toks = list(gr.get("tokens") or [])
            if (fr.get("cancelled") == "1" or gr.get("reason") == "cancelled"
                    or len(ragged_toks) != expected_ragged_gen):
                raise RuntimeError(
                    f"ragged probe failed: reason={gr.get('reason')} "
                    f"n_tok={len(ragged_toks)} expected={expected_ragged_gen}"
                )
            ragged_sha = sha_ids(ragged_toks)
        row["ragged_sha"] = ragged_sha

        # Baseline references are owned ONLY by a passing chunk-256 control (never self-promoted).
        if chunk == 256:
            base["base_256_sha"] = sha0
            base["base_256_toks_full"] = toks0_full
            base["base_256_prefill_ms"] = prefill_ms
            base["base_256_ragged_sha"] = ragged_sha
        base_sha_256 = base.get("base_256_sha")
        base_prefill_256 = base.get("base_256_prefill_ms")
        base_ragged_256 = base.get("base_256_ragged_sha")
        has_base_256 = bool(
            base_sha_256 is not None and isinstance(base_prefill_256, (int, float))
            and not isinstance(base_prefill_256, bool) and float(base_prefill_256) > 0.0
        )
        ragged_exact: bool | None = (
            bool(has_base_256 and base_ragged_256 is not None and ragged_sha == base_ragged_256)
            if ragged_n > 0 else None
        )
        row["ragged_sha_exact_vs_256"] = ragged_exact

        overhead_pct = ((prefill_ms / float(base_prefill_256) - 1.0) * 100.0
                        if has_base_256 else None)
        sha_exact_256 = bool(has_base_256 and sha0 == base_sha_256)
        row["overhead_pct_vs_256"] = round(overhead_pct, 3) if overhead_pct is not None else None
        row["sha_exact_vs_256"] = sha_exact_256

        # 5a. Partial-prefix continuation on live VRAM (NO reset/mutation between cancel and KP).
        reset_greedy()
        cont_delay_s = delay_s_from_ms(planned_delay_ms("mid", t_chunk_ms, prefill_ms))
        cont_c = raw_prefill_cancel(client, prompt, mode="KP", delay_s=cont_delay_s)
        fed_c = cont_c["fed"]
        k = int(cont_c["eval"] if isinstance(cont_c["eval"], int) else -1)
        cont_cancel_ok = bool(cont_c.get("cancelled_ok") and cont_c["cancelled"] == "1"
                              and eval_in_partial_range(k, prefill_tokens)
                              and int(cont_c["restored_fed"] or 0) == 0)
        fed_cont = client.prefill(prompt, mode="KP")
        gen_cont = client.generate(ref_tokens, gen_timeout_s=120.0)
        cont_toks = list(gen_cont.get("tokens") or [])
        cont_sha = sha_ids(cont_toks)
        base_toks_256 = list(base.get("base_256_toks_full") or []) if has_base_256 else []
        cont_sha_ref_256 = (sha_ids(base_toks_256[:ref_tokens])
                            if len(base_toks_256) >= ref_tokens else None)
        cont_restored_ok = (fed_cont.get("restored") == k and fed_cont.get("restore_ms") == 0.0
                            and fed_cont.get("cancelled") != "1"
                            and isinstance(fed_cont.get("eval"), int)
                            and k + int(fed_cont.get("eval", -1)) == prefill_tokens)
        cont_same = bool(cont_sha == sha_cont_same_ref and len(cont_toks) == ref_tokens
                         and ref_tokens >= 1 and cont_cancel_ok and cont_restored_ok
                         and gen_cont.get("reason") != "cancelled")
        cont_256 = bool(has_base_256 and cont_sha_ref_256 is not None
                        and cont_cancel_ok and cont_restored_ok and len(cont_toks) == ref_tokens
                        and cont_sha == cont_sha_ref_256 and gen_cont.get("reason") != "cancelled")
        row["continuation"] = {
            "k": k, "eval": cont_c["eval"], "cancelled": cont_c["cancelled"],
            "cont_cancel_ok": cont_cancel_ok, "cont_restored": fed_cont.get("restored"),
            "cont_eval": fed_cont.get("eval"), "restore_ms": fed_cont.get("restore_ms"),
            "cancelled_after": fed_cont.get("cancelled"), "cont_restore_ok": cont_restored_ok,
            "cont_sha": cont_sha, "cont_n_tok": len(cont_toks),
            "cont_sha_exact_same_chunk": cont_same, "cont_sha_exact_vs_256": cont_256,
        }
        row["cont_sha_exact_same_chunk"] = cont_same
        row["cont_sha_exact_vs_256"] = cont_256

        # 5b. Stale X while idle -> R -> F on 16-token probe + 4 greedy tokens.
        client.send("X\n")
        client.command("R", timeout=30.0)
        f_stale = client.prefill(short_probe, mode="F")
        g_stale = client.generate(4, gen_timeout_s=60.0)
        stale_toks = list(g_stale["tokens"])
        stale_x_ok = bool(
            f_stale.get("cancelled") != "1" and g_stale.get("reason") != "cancelled"
            and not g_stale.get("x_sent") and not g_stale.get("unsolicited_after_done")
            and 0 < len(stale_toks) <= 4
        )
        row["stale_x_ok"] = stale_x_ok

        # 5c. Sampling rewind (only if engine advertises sampling=1):
        # cancel sampled KP, immediately continue on live VRAM WITHOUT R / S reset, then verify post-reset greedy.
        sampling_cap = client.caps.get("sampling") == "1"
        sr_exact: bool | None = None
        sr_live_ok: bool = True
        sr_ok: bool = True
        if sampling_cap:
            client.command("R", timeout=30.0)
            client.command("S temp=0.7", timeout=30.0)
            sr_c = raw_prefill_cancel(client, prompt, mode="KP",
                                      delay_s=delay_s_from_ms(planned_delay_ms("mid", t_chunk_ms, prefill_ms)))
            eval_k = int(sr_c["eval"]) if isinstance(sr_c["eval"], int) else -1
            sr_cancel_ok = bool(sr_c.get("cancelled_ok") and sr_c.get("cancelled") == "1"
                                and eval_in_partial_range(eval_k, prefill_tokens))
            # (b) Immediate live-VRAM continuation (NO R / S reset before this KP or 4-token probe).
            fsr_live = client.prefill(prompt, mode="KP")
            gsr_live = client.generate(4, gen_timeout_s=60.0)
            toks_sr_live = list(gsr_live.get("tokens") or [])
            sr_live_restored_ok = bool(
                isinstance(fsr_live.get("restored"), int) and fsr_live.get("restored") == eval_k
                and fsr_live.get("restore_ms") == 0.0 and fsr_live.get("cancelled") != "1"
            )
            sr_live_ok = bool(
                sr_cancel_ok and sr_live_restored_ok
                and gsr_live.get("reason") != "cancelled"
                and not gsr_live.get("x_sent") and not gsr_live.get("unsolicited_after_done")
                and isinstance(gsr_live.get("tokens"), list)
                and 0 < len(toks_sr_live) <= 4
                and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in toks_sr_live)
            )
            # (c) Now reset and check full-prompt greedy 32-token parity against 256 and local baseline.
            client.command("R", timeout=30.0)
            client.command("S reset", timeout=30.0)
            fsr = client.prefill(prompt, mode="F")
            gsr = client.generate(32, gen_timeout_s=120.0)
            sr_toks = list(gsr.get("tokens") or [])
            sr_sha = sha_ids(sr_toks)
            sr_exact = bool(has_base_256 and sr_sha == base_sha_256 and sr_sha == sha0)
            sr_ok = bool(sr_live_ok and fsr.get("cancelled") != "1" and sr_exact
                         and gsr.get("reason") != "cancelled" and len(sr_toks) == 32)
            row["sampling_rewind_detail"] = {
                "cancel_eval": eval_k, "cancelled": sr_c.get("cancelled"), "sr_cancel_ok": sr_cancel_ok,
                "live_restored": fsr_live.get("restored"), "live_restore_ms": fsr_live.get("restore_ms"),
                "live_restored_ok": sr_live_restored_ok, "live_n_tok": len(toks_sr_live),
                "live_reason": gsr_live.get("reason"), "live_ok": sr_live_ok,
            }
        row["sampling_rewind_post_reset_sha_exact_vs_256"] = sr_exact
        row["sampling_rewind_sha_exact_vs_256"] = sr_exact
        row["sampling_rewind_live_ok"] = sr_live_ok
        row["sampling_rewind_ok"] = sr_ok

        # 4. Deterministic phase-injected cancel cells in balanced AB/BA order.
        schedule = ab_ba_schedule(PHASES, int(args.reps))
        trials_by_phase: dict[str, list[dict[str, Any]]] = {p: [] for p in PHASES}
        schedule_plan: list[dict[str, Any]] = []
        rep_seen = {p: 0 for p in PHASES}
        for phase in schedule:
            target_off_ms = phase_target_offset_ms(phase, t_chunk_ms)
            p_delay_ms = planned_delay_ms(phase, t_chunk_ms, prefill_ms)
            rep_idx = rep_seen[phase]
            rep_seen[phase] += 1
            reset_greedy()
            c = raw_prefill_cancel(client, prompt, mode="KP", delay_s=delay_s_from_ms(p_delay_ms))
            # Check fault tally / stderr after each cancel trial; never run follow-ups on a faulted engine.
            p0._check_client_abort(client)
            ratio = (float(c["cancel_ms"]) / t_chunk_ms) if t_chunk_ms > 0 else float("inf")
            eval_tokens = c["eval"] if isinstance(c["eval"], int) and not isinstance(c["eval"], bool) else None
            tr = {
                "phase": phase, "rep": rep_idx, "target_offset_ms": round(target_off_ms, 4),
                "scheduled_delay_ms": round(p_delay_ms, 4),
                "planned_delay_ms": round(p_delay_ms, 4), "cancel_req_ns": c["cancel_req_ns"],
                "terminal_fed_ns": c["terminal_fed_ns"], "cancel_ms": round(float(c["cancel_ms"]), 4),
                "eval": c["eval"], "eval_tokens": eval_tokens,
                "eval_chunks": (round(eval_tokens / eff_chunk, 2) if eval_tokens is not None else None),
                "chunk_idx_at_stop": (eval_tokens // eff_chunk) if eval_tokens is not None else None,
                "phase_note": "delay_scheduled_from_avg_t_chunk",
                "fed_n": c["fed_n"], "cancelled": c["cancelled"],
                "cancelled_ok": c["cancelled_ok"], "ratio_to_t_chunk": round(ratio, 4),
            }
            trials_by_phase[phase].append(tr)
            schedule_plan.append({"phase": phase, "rep": rep_idx})

        phases_out: dict[str, Any] = {}
        all_ms: list[float] = []
        all_ratios: list[float] = []
        for phase in PHASES:
            trs = trials_by_phase[phase]
            st = summarize_latencies([t["cancel_ms"] for t in trs],
                                     [t["ratio_to_t_chunk"] for t in trs])
            st["target_offset_ms"] = round(phase_target_offset_ms(phase, t_chunk_ms), 4)
            st["planned_delay_ms"] = round(planned_delay_ms(phase, t_chunk_ms, prefill_ms), 4)
            st["scheduled_delay_ms"] = round(planned_delay_ms(phase, t_chunk_ms, prefill_ms), 4)
            st["phase_note"] = "delay_scheduled_from_avg_t_chunk"
            st["unique_eval_chunks"] = sorted({
                int(t["chunk_idx_at_stop"]) for t in trs if isinstance(t.get("chunk_idx_at_stop"), int)
            })
            st["cancelled_ok_all"] = all(bool(t["cancelled_ok"]) for t in trs)
            st["trials"] = trs
            phases_out[phase] = st
            all_ms.extend(float(t["cancel_ms"]) for t in trs)
            all_ratios.extend(float(t["ratio_to_t_chunk"]) for t in trs)
        overall_cancel_stats = summarize_latencies(all_ms, all_ratios)
        kp_cancels_ok = all(phases_out[p]["cancelled_ok_all"] and phases_out[p]["n"] == int(args.reps)
                            for p in PHASES)
        row["schedule"] = [s["phase"] for s in schedule_plan]
        row["phases"] = phases_out
        row["kp_cancel_all_stats"] = overall_cancel_stats

        lossless_checks = {
            "sha_exact_vs_256": sha_exact_256,
            "ragged_sha_exact_vs_256": (ragged_exact if ragged_n > 0 else True),
            "cont_sha_exact_same_chunk": cont_same,
            "cont_sha_exact_vs_256": cont_256,
            "stale_x_ok": stale_x_ok,
            "sampling_rewind_ok": sr_ok,
            "kp_cancels_ok": kp_cancels_ok,
        }
        row["lossless_checks"] = lossless_checks
        row["lossless_ok"] = all(bool(v) for v in lossless_checks.values())
        row["budget_60ms_pass"] = bool(overall_cancel_stats["budget_60ms_pass"])
        row["pass"] = bool(row["lossless_ok"])
        row["status"] = "PASS" if row["pass"] else "FAIL"
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["status"] = "FAIL"
        row["pass"] = False
        row["lossless_ok"] = False
    finally:
        if client is not None:
            close_info = p0._safe_close_client(client)
            if client in client_holder:
                client_holder.remove(client)
        row["close"] = close_info
        if not close_info.get("clean") or close_info.get("unreaped"):
            row["pass"] = False
            row["status"] = "FAIL"
            row["lossless_ok"] = False
        if chunk == 256 and not row.get("pass"):
            for ref_key in ("base_256_sha", "base_256_toks_full", "base_256_prefill_ms", "base_256_ragged_sha"):
                base[ref_key] = None
    print(f"{row['status']} w742 {model_name} chunk={chunk} "
          f"prefill_tok_s={row.get('prefill_tok_s')} p95_ms={row.get('kp_cancel_all_stats', {}).get('p95_ms') if isinstance(row.get('kp_cancel_all_stats'), dict) else None} "
          f"sha_exact={row.get('sha_exact_vs_256')} cont_exact={row.get('cont_sha_exact_vs_256')} "
          f"({row.get('error') or ''})", flush=True)
    return row


def run_aux_cancel_cells(model_name: str, wchunks: Sequence[int], args: argparse.Namespace,
                         pool: list[int], make_raw: Callable[[int, str], RawServeClient],
                         make_worker: Callable[[int, str], p0.WorkerBackendClient],
                         note_client: Callable[[Any], None],
                         forget_client: Callable[[Any], None],
                         can_launch: Callable[[], bool]) -> list[dict[str, Any]]:
    """Raw F cancel + EngineWorker KP cancel for each chunk in --worker-chunks."""
    out: list[dict[str, Any]] = []
    prefill_tokens = int(args.prefill_tokens)
    ids = _make_ids(pool, prefill_tokens, offset=53)
    for wchunk in wchunks:
        # Approximate T_chunk from a quick uncancelled reference on the raw F client itself.
        raw_row: dict[str, Any] = {"model": model_name, "chunk": wchunk, "kind": "raw_F_cancel"}
        client: RawServeClient | None = None
        try:
            client = make_raw(wchunk, f"w742.{model_name}.auxF.chunk{wchunk}.raw")
            note_client(client)
            if not client.supports_cancel:
                raise RuntimeError("raw F client lacks cancel=1")
            client.command("R", timeout=30.0)
            f0 = client.prefill(ids, mode="F")
            pre_ms = float(f0.get("ms") or f0["ttfed_ms"])
            if not (pre_ms > 0.0) or not math.isfinite(pre_ms):
                raise RuntimeError(f"raw F calibration prefill timing invalid: ms={pre_ms}")
            eff_wchunk = effective_chunk_lossless(wchunk, str(getattr(args, "mode", "lossless")))
            t_chunk = pre_ms / max(1, math.ceil(prefill_tokens / eff_wchunk))
            d_ms = planned_delay_ms("mid", t_chunk, pre_ms)
            cells = []
            for _ in range(max(1, int(args.reps))):
                client.command("R", timeout=30.0)
                c = raw_prefill_cancel(client, ids, mode="F", delay_s=delay_s_from_ms(d_ms))
                cells.append(c)
            synced = (client.command("R", timeout=30.0) == "@@OK")
            lats = [float(c["cancel_ms"]) for c in cells]
            raw_row.update({
                "status": "PASS" if all(c["cancelled_ok"] for c in cells) and synced else "FAIL",
                "pass": all(c["cancelled_ok"] for c in cells) and synced,
                "planned_delay_ms": round(d_ms, 4), **summarize_latencies(lats),
                "cancelled_ok_all": all(c["cancelled_ok"] for c in cells),
                "cells": [{"cancel_ms": round(float(c["cancel_ms"]), 4), "eval": c["eval"],
                           "fed_n": c["fed_n"], "cancelled_ok": c["cancelled_ok"]} for c in cells],
            })
        except Exception as exc:  # noqa: BLE001
            raw_row.update({"status": "FAIL", "pass": False, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            if client is not None:
                info = p0._safe_close_client(client)
                forget_client(client)
                if not info.get("clean") or info.get("unreaped"):
                    raw_row["pass"] = False
                    raw_row["status"] = "FAIL"
                    raw_row["close"] = info
        out.append(raw_row)

        wrow: dict[str, Any] = {"model": model_name, "chunk": wchunk, "kind": "worker_KP_cancel"}
        wclient: p0.WorkerBackendClient | None = None
        if not can_launch():
            wrow.update({"status": "FAIL", "pass": False, "error": "aborted before worker launch"})
            out.append(wrow)
            continue
        try:
            wclient = make_worker(wchunk, f"w742.{model_name}.worker.chunk{wchunk}.worker")
            note_client(wclient)
            if not wclient.supports_cancel:
                raise RuntimeError("EngineWorker client lacks cancel=1")
            # Measure per-chunk prefill floor from an uncancelled observed prefill on this worker.
            wclient.worker.reset()
            res_ref = _worker_prefill_generate(wclient.worker, list(ids), 1)
            fed_ref = res_ref.get("fed") or {}
            fed_ms_raw = res_ref.get("fed_ms")
            fed_ms = float(fed_ms_raw if fed_ms_raw is not None else (fed_ref.get("ms") or 0.0))
            if (res_ref.get("err") or not (fed_ms > 0.0) or not math.isfinite(fed_ms)
                    or fed_ref.get("cancelled") == "1" or fed_ref.get("ok") is False):
                raise RuntimeError(
                    f"worker calibration prefill failed/invalid: err={res_ref.get('err')} fed_ms={fed_ms}"
                )
            pre_ms_w = fed_ms
            if res_ref.get("fed_ns") and res_ref.get("t0_ns"):
                wall_ms = (res_ref["fed_ns"] - res_ref["t0_ns"]) / 1e6
                if wall_ms > 0.0 and math.isfinite(wall_ms):
                    pre_ms_w = max(pre_ms_w, wall_ms)
            eff_wchunk_w = effective_chunk_lossless(wchunk, str(getattr(args, "mode", "lossless")))
            t_chunk_w = pre_ms_w / max(1, math.ceil(prefill_tokens / eff_wchunk_w))
            d_ms_w = planned_delay_ms("mid", t_chunk_w, pre_ms_w)
            cells_w = [run_worker_kp_cancel(wclient, ids, delay_s=delay_s_from_ms(d_ms_w))
                       for _ in range(max(1, int(args.reps)))]
            ok_w = all(bool(c["cancelled_ok"]) for c in cells_w)
            lats_w = [float(c["cancel_ms"]) for c in cells_w]
            wrow.update({
                "status": "PASS" if ok_w else "FAIL", "pass": ok_w,
                "planned_delay_ms": round(d_ms_w, 4), **summarize_latencies(lats_w),
                "cancelled_ok_all": ok_w,
                "cells": [{"cancel_ms": round(float(c["cancel_ms"]), 4), "eval": c["eval"],
                           "fed_n": c["fed_n"], "cancelled_ok": c["cancelled_ok"],
                           "reason": c["reason"]} for c in cells_w],
            })
        except Exception as exc:  # noqa: BLE001
            wrow.update({"status": "FAIL", "pass": False, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            if wclient is not None:
                info = p0._safe_close_client(wclient)
                forget_client(wclient)
                if not info.get("clean") or info.get("unreaped"):
                    wrow["pass"] = False
                    wrow["status"] = "FAIL"
                    wrow["close"] = info
        out.append(wrow)
        print(f"{wrow['status']} w742 {model_name} worker KP chunk={wchunk} "
              f"p50_ms={wrow.get('p50_ms')} ({wrow.get('error') or ''})", flush=True)
    return out


# --------------------------------------------------------------------------------------------------
# Receipt rendering (JSON + Markdown)
# --------------------------------------------------------------------------------------------------
def render_markdown(receipt: dict[str, Any]) -> str:
    def fmt(v: Any, nd: int = 2) -> str:
        if v is None:
            return "—"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:.{nd}f}"
        return str(v).replace("|", "/")

    lines = [
        "# Wave 742 Prefill Chunk Lossless Qualification Receipt", "",
        f"- Overall OK: `{receipt['overall_ok']}`",
        f"- Card: `{receipt['card']}`, ctx=`{receipt['ctx']}`, kv=`{receipt['kv']}`, mode=`{receipt['mode']}`",
        f"- Binary: `{receipt['binary']}`",
        f"- Cancel budget: `<= {BUDGET_60MS:.1f} ms` (p95 nearest-rank; never loosened)",
        f"- Budget <=60ms all pass (main + raw F + worker KP): `{receipt.get('budget_60ms_all_pass')}`",
        f"- Total new GPU faults: {receipt.get('total_new_gpu_faults')} "
        f"(faults_clean={receipt.get('faults_clean')}, journal_ok={receipt.get('journal_ok')})",
        f"- Unreaped processes: `{receipt['unreaped_processes']}` "
        f"(leftover={receipt['leftover_processes']}, unsuccessful_teardowns={receipt['unsuccessful_teardowns']})",
        f"- Aborted: `{receipt['aborted']}` {'; '.join(receipt['abort_reasons'])}",
        "",
        "Main cancel columns below are KP phase-cancel stats aggregated over early/mid/late/p0_30ms "
        "(reps x 4 trials). `cont_sha_exact` requires BOTH same-chunk and vs-256 greedy parity.",
        "",
    ]
    for mres in receipt.get("models", []):
        mname = mres["model"]
        lines += [f"## Model `{mname}`", ""]
        if mres.get("error"):
            lines += [f"Model error: `{mres['error']}`", ""]
        lines += [
            "| Chunk | Prefill tok/s | Prefill ms | Overhead vs 256 (%) | T_chunk (ms) | TTFT (ms) | "
            "Cancel p50 (ms) | Cancel p95 (ms) | Cancel max (ms) | <=60ms | Cancel/T_chunk med/max | "
            "sha_exact_vs_256 | cont_sha_exact | ragged_sha_exact | Status |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in mres.get("chunks", []):
            cs = r.get("kp_cancel_all_stats") or {}
            rmed, rmax = cs.get("ratio_median"), cs.get("ratio_max")
            ratio_str = f"{fmt(rmed)} / {fmt(rmax)}" if rmed is not None else "—"
            cont_both = (bool(r.get("cont_sha_exact_same_chunk")) and bool(r.get("cont_sha_exact_vs_256"))
                         if "cont_sha_exact_same_chunk" in r else None)
            status = r.get("status", "FAIL")
            if r.get("pass") and not r.get("budget_60ms_pass"):
                status = "LOSSLESS OK (>60ms)"
            lines.append(
                f"| {r.get('chunk')} | {fmt(r.get('prefill_tok_s'), 1)} | {fmt(r.get('prefill_ms'))} | "
                f"{fmt(r.get('overhead_pct_vs_256'))} | {fmt(r.get('t_chunk_ms'))} | {fmt(r.get('ttft_ms'))} | "
                f"{fmt(cs.get('p50_ms'))} | {fmt(cs.get('p95_ms'))} | {fmt(cs.get('max_ms'))} | "
                f"{fmt(r.get('budget_60ms_pass'))} | {ratio_str} | {fmt(r.get('sha_exact_vs_256'))} | "
                f"{fmt(cont_both)} | {fmt(r.get('ragged_sha_exact_vs_256'))} | {status} |"
            )
        # Per-phase detail table for the four named phases.
        lines += [
            "", "### Phase-injected cancel detail (AB/BA balanced)", "",
            "Delays are `phase_note=delay_scheduled_from_avg_t_chunk` (scheduled from average T_chunk, "
            "not an exact intra-chunk hardware timestamp). `unique_eval_chunks` lists the distinct "
            "`chunk_idx_at_stop` values (`eval_tokens // eff_chunk`) observed across trials.", "",
            "| Chunk | Phase | Scheduled delay (ms) | n | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | "
            "unique_eval_chunks | ratio med | ratio max | <=60ms |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in mres.get("chunks", []):
            for ph in PHASES:
                pst = (r.get("phases") or {}).get(ph, {})
                uec = pst.get("unique_eval_chunks") or []
                uec_str = ", ".join(str(x) for x in uec) if uec else None
                s_delay = pst.get("scheduled_delay_ms", pst.get("planned_delay_ms"))
                lines.append(
                    f"| {r.get('chunk')} | {ph} | {fmt(s_delay)} | {pst.get('n', 0)} | "
                    f"{fmt(pst.get('p50_ms'))} | {fmt(pst.get('p95_ms'))} | {fmt(pst.get('p99_ms'))} | "
                    f"{fmt(pst.get('max_ms'))} | {fmt(uec_str)} | {fmt(pst.get('ratio_median'))} | "
                    f"{fmt(pst.get('ratio_max'))} | {fmt(pst.get('budget_60ms_pass'))} |"
                )
        aux = mres.get("aux_cancel_cells") or []
        if aux:
            lines += [
                "", "### Raw F cancel and EngineWorker KP cancel (`--worker-chunks`)", "",
                "| Chunk | Path | n | p50 (ms) | p95 (ms) | max (ms) | cancelled_ok_all | <=60ms | Status |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for a in aux:
                label = "raw F" if a.get("kind") == "raw_F_cancel" else "EngineWorker KP"
                lines.append(
                    f"| {a.get('chunk')} | {label} | {a.get('n', 0)} | {fmt(a.get('p50_ms'))} | "
                    f"{fmt(a.get('p95_ms'))} | {fmt(a.get('max_ms'))} | {fmt(a.get('cancelled_ok_all'))} | "
                    f"{fmt(a.get('budget_60ms_pass'))} | {a.get('status')} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def _write_receipts(out_dir: Path, receipt: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "wave742_prefill_chunk_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path = out_dir / "wave742_prefill_chunk_receipt.md"
    md_path.write_text(render_markdown(receipt), encoding="utf-8")
    return receipt_path


# --------------------------------------------------------------------------------------------------
# Full run
# --------------------------------------------------------------------------------------------------
def run_all(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    validate_ref_tokens(args.ref_tokens)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    binary: Path = Path(args.binary)
    close_start_idx = len(p0._CLOSE_RECORDS)
    with p0._ACTIVE_LOCK:
        preexisting_procs = set(p0._ACTIVE_PROCS)

    rows: list[dict[str, Any]] = []
    model_results: list[dict[str, Any]] = []
    aux_rows: list[dict[str, Any]] = []
    tags: list[str] = []
    tag_backends: dict[str, str] = {}
    abort_reasons: list[str] = []
    unreaped_any = False
    leftover_leaked = 0
    interrupted = False
    journal: FaultJournal | None = getattr(args, "_journal_override", None)
    journal_init_error: str | None = None
    if journal is None:
        try:
            journal = FaultJournal(fake=bool(getattr(args, "_fake_journal", False)))
        except Exception as exc:  # noqa: BLE001
            journal_init_error = f"{type(exc).__name__}: {exc}"

    def current_closes() -> list[dict[str, Any]]:
        return p0._CLOSE_RECORDS[close_start_idx:]

    def unreaped_now() -> bool:
        return any(bool(r.get("unreaped")) for r in current_closes())

    def check_hygiene() -> list[str]:
        reasons: list[str] = []
        if journal_init_error is not None:
            reasons.append(f"FaultJournal cursor init failed: {journal_init_error}")
        tally = collect_fault_tally(journal, out_dir, list(dict.fromkeys(tags)),
                                    tag_backends=tag_backends)
        reasons.extend(p0._evaluate_abort_reasons(tally=tally, has_unreaped=unreaped_now()))
        return reasons

    def note_abort(reasons: Sequence[str]) -> None:
        for r in reasons:
            if r not in abort_reasons:
                abort_reasons.append(r)

    def can_launch() -> bool:
        reasons = check_hygiene()
        if reasons:
            note_abort(reasons)
        return not abort_reasons

    def client_abort_check() -> list[str]:
        reasons = check_hygiene()
        if reasons:
            note_abort(reasons)
        return list(abort_reasons)

    def register_tag(tag: str, backend: str) -> None:
        if tag not in tags:
            tags.append(tag)
        tag_backends[tag] = backend

    def make_raw(model_path: Path, chunk: int, tag: str) -> RawServeClient:
        if not can_launch():
            raise p0._CampaignAbortError("; ".join(abort_reasons))
        register_tag(tag, "raw")
        client = _raw_launch(binary, model_path, args, chunk, out_dir, tag)
        # Keep abort_check live between commands across all trials on this client.
        client.abort_check = client_abort_check
        return client

    def make_worker(model_path: Path, wchunk: int, tag: str) -> p0.WorkerBackendClient:
        if not can_launch():
            raise p0._CampaignAbortError("; ".join(abort_reasons))
        register_tag(tag, "worker")
        extra = {"B70_PREFILL_CHUNK": str(wchunk), "B70_HOST_CACHE": "0",
                 **dict(getattr(args, "_extra_env", None) or {})}
        wclient = p0.WorkerBackendClient(
            binary, model_path, card=args.card, ctx=args.ctx, kv=args.kv, out_dir=out_dir, tag=tag,
            extra_env=extra, startup_timeout_s=float(getattr(args, "worker_startup_timeout_s", 300.0)),
        )
        wclient.abort_check = client_abort_check
        return wclient

    try:
        if args.mode != "lossless":
            note_abort([f"strict lossless qualification requires --mode lossless (got {args.mode!r})"])
        if str(args.kv).lower() not in ("f16", "fp16"):
            note_abort([f"strict lossless qualification requires 16-bit KV (--kv f16), got {args.kv!r}"])
        if journal_init_error is not None:
            note_abort([f"FaultJournal cursor init failed: {journal_init_error}"])
        if int(args.prefill_tokens) < 16:
            note_abort(["--prefill-tokens must be >= 16 for cancel/continuation gates"])
        if int(args.reps) < 1:
            note_abort(["--reps must be >= 1"])
        note_abort(check_hygiene())

        models = list(args.models) if args.models else list(MODELS.keys())
        chunks_req = (parse_int_list(args.chunks, name="chunks")
                      if isinstance(args.chunks, str) else list(args.chunks))
        chunk_list = ordered_chunks(chunks_req)
        wchunks = (parse_int_list(args.worker_chunks, name="worker-chunks", allow_empty=True)
                   if isinstance(args.worker_chunks, str) else list(args.worker_chunks))
        max_req_chunk = max([*chunk_list, *wchunks], default=0)
        if int(args.prefill_tokens) <= max_req_chunk:
            msg = (f"--prefill-tokens ({int(args.prefill_tokens)}) must be > max(chunks) "
                   f"({max_req_chunk}) for partial prefill cancel (0 < eval < len(prompt))")
            print(f"FAIL {msg}", file=sys.stderr, flush=True)
            note_abort([msg])

        for model_name in models:
            if abort_reasons:
                break
            mres: dict[str, Any] = {"model": model_name, "chunks": [], "aux_cancel_cells": [], "error": None}
            model_results.append(mres)
            model_path = (getattr(args, "_model_path_overrides", None) or {}).get(model_name, MODELS[model_name])
            model_path = Path(model_path)
            if not model_path.is_file():
                mres["error"] = f"model weights not found: {model_path}"
                mres["chunks"].append({"model": model_name, "status": "SKIPPED", "pass": False,
                                      "error": mres["error"]})
                print(f"SKIPPED model {model_name}: missing {model_path}", flush=True)
                continue

            # Token pool via a short-lived chunk-256 client (host cache off).
            pool: list[int] = []
            pool_client: RawServeClient | None = None
            pool_open: list[Any] = []
            try:
                pool_client = make_raw(model_path, 256, f"w742.pool.{model_name}.raw")
                pool_open.append(pool_client)
                pool = _build_pool(pool_client)
            except Exception as exc:  # noqa: BLE001
                mres["error"] = f"token pool build failed: {type(exc).__name__}: {exc}"
            finally:
                if pool_client is not None:
                    _safe = p0._safe_close_client(pool_client)
                    if pool_client in pool_open:
                        pool_open.remove(pool_client)
                    if not _safe.get("clean") or _safe.get("unreaped"):
                        note_abort(["pool client teardown not clean"])
            note_abort(check_hygiene())
            if not pool or mres["error"]:
                mres["chunks"] = [{"model": model_name, "status": "FAIL", "pass": False,
                                   "error": mres["error"] or "empty token pool"}]
                continue

            # Shared per-model baseline state; chunk 256 always runs first and seeds it.
            base_state: dict[str, Any] = {"base_256_sha": None, "base_256_prefill_ms": None,
                                          "base_256_ragged_sha": None, "base_256_toks_full": None}
            for chunk in chunk_list:
                if abort_reasons:
                    mres["chunks"].append({"model": model_name, "chunk": chunk, "status": "FAIL",
                                          "pass": False, "aborted": True,
                                          "error": "aborted before chunk launch: " + "; ".join(abort_reasons)})
                    continue
                holder: list[Any] = []
                r = qualify_chunk(
                    model_name, int(chunk), base_state, args, pool,
                    lambda ch, tag, mp=model_path: make_raw(mp, ch, tag), holder,
                )
                mres["chunks"].append(r)
                rows.append(r)
                if chunk == 256 and not r.get("pass"):
                    for ref_key in ("base_256_sha", "base_256_prefill_ms", "base_256_ragged_sha"):
                        base_state[ref_key] = None
                    base_state["base_256_toks_full"] = None
                note_abort(check_hygiene())

            if wchunks and not abort_reasons:
                live_clients: list[Any] = []

                def note_c(c: Any) -> None:
                    live_clients.append(c)

                def forget_c(c: Any) -> None:
                    if c in live_clients:
                        live_clients.remove(c)

                aux = run_aux_cancel_cells(
                    model_name, wchunks, args, pool,
                    lambda ch, tag, mp=model_path: make_raw(mp, ch, tag),
                    lambda ch, tag, mp=model_path: make_worker(mp, ch, tag),
                    note_c, forget_c, can_launch,
                )
                mres["aux_cancel_cells"] = aux
                aux_rows.extend(aux)
                note_abort(check_hygiene())
            elif wchunks and abort_reasons:
                mres["aux_cancel_cells"] = [
                    {"model": model_name, "chunk": wc, "status": "SKIPPED", "pass": False,
                     "reason": "campaign aborted"}
                    for wc in wchunks
                ]
    except (Exception, server._StartupCancelled) as exc:  # noqa: BLE001
        note_abort([f"fatal runner exception: {type(exc).__name__}: {exc}"])
        rows.append({"name": "fatal::run_all", "status": "FAIL", "pass": False,
                     "error": f"{type(exc).__name__}: {exc}"})
    except BaseException as exc:  # KeyboardInterrupt / SystemExit must never yield PASS
        interrupted = True
        note_abort([f"interrupted runner abort: {type(exc).__name__}: {exc}"])
    finally:
        with p0._ACTIVE_LOCK:
            leftover = [p for p in p0._ACTIVE_PROCS if p not in preexisting_procs]
        for proc in leftover:
            leftover_leaked += 1
            try:
                _, unr = reap_bounded(proc, close_stdin=True, grace_s=3.0, term_s=3.0, kill_wait_s=3.0)
            except Exception:
                unr = True
            unreaped_any = unreaped_any or unr

        closes = current_closes()
        unreaped_any = bool(unreaped_any or any(c.get("unreaped") for c in closes))
        unsuccessful_teardowns = sum(1 for c in closes if c.get("unreaped") or not c.get("clean"))
        faults = collect_fault_tally(journal, out_dir, list(dict.fromkeys(tags)), tag_backends=tag_backends)
        all_model_rows = [r for mr in model_results for r in mr.get("chunks", [])]
        all_aux_rows = [a for mr in model_results for a in mr.get("aux_cancel_cells", [])]
        failed_model_rows = [r for r in all_model_rows if not r.get("pass")]
        failed_aux_rows = [a for a in all_aux_rows if not a.get("pass")]
        overall_ok = bool(
            not failed_model_rows and not failed_aux_rows and all_model_rows
            and faults["faults_clean"] and not unreaped_any and leftover_leaked == 0
            and unsuccessful_teardowns == 0 and not abort_reasons and not interrupted
        )
        budget_all = compute_budget_60ms_all_pass(all_model_rows, all_aux_rows)
        receipt = {
            "binary": str(binary),
            "binary_sha256": p0.sha256_file(binary) if binary.is_file() else None,
            "card": args.card, "ctx": args.ctx, "kv": args.kv, "mode": args.mode,
            "prefill_tokens": args.prefill_tokens, "ragged_tokens": args.ragged_tokens,
            "ref_tokens": args.ref_tokens, "reps": args.reps, "worker_chunks": args.worker_chunks,
            "budget_ms": BUDGET_60MS,
            "overall_ok": overall_ok,
            "budget_60ms_all_pass": budget_all,
            "models": model_results,
            "rows": all_model_rows,
            "aux_rows": all_aux_rows,
            "passed": sum(1 for r in all_model_rows if r.get("pass")),
            "failed": len(failed_model_rows) + len(failed_aux_rows),
            "aborted": bool(abort_reasons),
            "abort_reasons": list(abort_reasons),
            "interrupted": interrupted,
            "unreaped_processes": bool(unreaped_any),
            "leftover_processes": int(leftover_leaked),
            "unsuccessful_teardowns": int(unsuccessful_teardowns),
            "journal_init_error": journal_init_error,
            **faults,
        }
        receipt_path = _write_receipts(out_dir, receipt)
        print(f"TOTAL_NEW_GPU_FAULTS={receipt['total_new_gpu_faults']} faults_clean={receipt['faults_clean']}",
              flush=True)
        print(f"WAVE_742_PASS={1 if overall_ok else 0} budget_60ms_all_pass={int(budget_all)} "
              f"receipt={receipt_path}", flush=True)
    return (0 if receipt["overall_ok"] else 1), receipt


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY,
                    help=f"b70_engine binary (default: {DEFAULT_BINARY})")
    ap.add_argument("--card", type=int, default=0, help="Card index (default: 0)")
    ap.add_argument("--ctx", type=int, default=16384, help="Context size (default: 16384)")
    ap.add_argument("--kv", default="f16", help="KV cache precision (default: f16; lossless requires 16-bit)")
    ap.add_argument("--mode", default="lossless", help="Engine mode (default: lossless; required for lossless)")
    ap.add_argument("--models", nargs="*", default=None,
                    help=f"Subset of model keys ({', '.join(MODELS)}), space- or comma-separated")
    ap.add_argument("--chunks", default="8,16,32,64,128,256",
                    help="Comma-separated prefill chunks (256 control always runs first)")
    ap.add_argument("--prefill-tokens", type=int, default=4096, help="Baseline prefill length (default: 4096)")
    ap.add_argument("--ragged-tokens", type=int, default=257, help="Ragged-tail prompt length (0 skips)")
    ap.add_argument("--ref-tokens", type=int, default=32, help="Continuation greedy tokens (default: 32)")
    ap.add_argument("--reps", type=int, default=2, help="Reps per phase in AB/BA order (default: 2)")
    ap.add_argument("--worker-chunks", default="16,32,64",
                    help="Chunks for raw F + EngineWorker KP cancels (default: 16,32,64; '' skips)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help=f"Receipt/log directory (default: {DEFAULT_OUT_DIR})")
    ap.add_argument("--self-test", action="store_true",
                    help="Strictly CPU-only self-test; never touches GPU, journalctl, or model weights")
    return ap


# --------------------------------------------------------------------------------------------------
# CPU-only self-test
# --------------------------------------------------------------------------------------------------
def self_test() -> int:
    checks = 0
    failures = 0

    def ck(cond: bool, label: str) -> None:
        nonlocal checks, failures
        checks += 1
        if not cond:
            failures += 1
            print(f"SELF-TEST FAIL: {label}", flush=True)

    # Never allow journalctl or real model files to be touched during self-test.
    def forbidden_journal(*a: Any, **kw: Any) -> str:
        raise AssertionError("journalctl invoked during CPU-only self-test")

    with patch.object(p0, "_journal_run", side_effect=forbidden_journal):
        # 1. CLI defaults and parsing.
        ns = build_parser().parse_args([])
        ck(ns.binary == DEFAULT_BINARY and ns.card == 0 and ns.ctx == 16384, "CLI binary/card/ctx defaults")
        ck(ns.kv == "f16" and ns.mode == "lossless" and ns.models is None, "CLI kv/mode/models defaults")
        ck(parse_int_list(ns.chunks, name="chunks") == [8, 16, 32, 64, 128, 256], "CLI chunks default")
        ck(ns.prefill_tokens == 4096 and ns.ragged_tokens == 257 and ns.ref_tokens == 32, "token count defaults")
        ck(ns.reps == 2 and parse_int_list(ns.worker_chunks, name="worker-chunks") == [16, 32, 64],
           "reps/worker-chunks defaults")
        ck(ns.out_dir == Path("/tmp/wave742_live") and ns.self_test is False, "out-dir default & self-test flag")
        ns2 = build_parser().parse_args(["--models", "qwen35-4b,muse-glimmer-30b", "--chunks", "32,16",
                                         "--ragged-tokens", "0", "--worker-chunks", ""])
        ck(parse_models_arg(ns2.models) == ["qwen35-4b", "muse-glimmer-30b"], "models comma/subset parse")
        ck(parse_int_list(ns2.worker_chunks, name="worker-chunks", allow_empty=True) == [], "empty worker-chunks")
        bad_models = False
        try:
            parse_models_arg(["not-a-model"])
        except ValueError:
            bad_models = True
        bad_chunks = False
        try:
            parse_int_list("0,8", name="chunks")
        except ValueError:
            bad_chunks = True
        ck(bad_models and bad_chunks, "invalid model key and non-positive chunk rejected")

        # 2. AB/BA schedule + delay clamping + percentiles.
        sched2 = ab_ba_schedule(PHASES, 2)
        ck(sched2 == ["early", "mid", "late", "p0_30ms", "p0_30ms", "late", "mid", "early"],
           f"AB/BA reps=2 matches canonical schedule: {sched2}")
        balanced_ok = True
        for r in (1, 2, 3, 4):
            s = ab_ba_schedule(PHASES, r)
            if len(s) != r * len(PHASES) or any(s.count(p) != r for p in PHASES):
                balanced_ok = False
        ck(balanced_ok, "AB/BA exact reps per phase for reps 1..4")
        ck(ordered_chunks([32, 8, 256, 64]) == [256, 32, 8, 64], "256 control ordered first")

        t_c, pre_ms = 10.0, 1000.0
        ck(abs(planned_delay_ms("early", t_c, pre_ms) - 11.5) < 1e-6
           and abs(planned_delay_ms("mid", t_c, pre_ms) - 15.0) < 1e-6
           and abs(planned_delay_ms("late", t_c, pre_ms) - 18.5) < 1e-6
           and abs(planned_delay_ms("p0_30ms", t_c, pre_ms) - 30.0) < 1e-6,
           "uncapped phase delays use 1.0*t_chunk + frac*t_chunk and 30ms")
        capped = [planned_delay_ms(p, 20.0, 40.0) for p in PHASES]
        ck(all(0.0 <= d < 0.6 * 40.0 for d in capped)
           and delay_s_from_ms(0.0) == 0.0 and abs(delay_s_from_ms(0.2) - 0.0002) < 1e-12
           and delay_s_from_ms(-5.0) == 0.0,
           f"phase delays clamp below 0.6*prefill_ms with no 1ms floor on delay_s: {capped}")
        ck(effective_chunk_lossless(512) == 256 and effective_chunk_lossless(128) == 128
           and effective_chunk_lossless(512, mode="perf") == 512,
           "effective_chunk_lossless caps lossless chunks at 256 (512 -> 256)")

        # 2b. Strict partial cancel verdicts (raw + worker), wire checks and budget/ref-token gates.
        u_ids = list(range(1000, 1064))  # prompt len 64

        class _CancelRawStub:
            def __init__(self, eval_val: int) -> None:
                self.sent_lines: list[str] = []
                self._line = (
                    f"@@FED 64 -1 2.00 restored=0 eval={eval_val} restore_ms=0.00 cancelled=1"
                ).encode("utf-8")

            def send(self, text: str, *a: Any, **kw: Any) -> None:
                self.sent_lines.extend(ln.strip() for ln in text.splitlines() if ln.strip())

            def receive_line(self, deadline: float) -> tuple[bytes, int]:
                return self._line, time.monotonic_ns()

        raw_ok = raw_prefill_cancel(_CancelRawStub(32), u_ids, mode="KP", delay_s=0.0)
        raw_e0 = raw_prefill_cancel(_CancelRawStub(0), u_ids, mode="KP", delay_s=0.0)
        raw_efull = raw_prefill_cancel(_CancelRawStub(len(u_ids)), u_ids, mode="KP", delay_s=0.0)
        raw_eover = raw_prefill_cancel(_CancelRawStub(len(u_ids) + 3), u_ids, mode="KP", delay_s=0.0)
        ck(raw_ok["cancelled_ok"] is True and raw_e0["cancelled_ok"] is False
           and raw_efull["cancelled_ok"] is False and raw_eover["cancelled_ok"] is False,
           "raw cancel verdict rejects eval<=0 and eval>=len(prompt), accepts 0<eval<len(prompt)")

        class _WorkerStub:
            broken = False

            def reset(self) -> None:
                pass

            def generate_with_reason(self, ids: list[int], n: int, stop: Any, on_tok: Any,
                                     *a: Any, **kw: Any) -> tuple[int, str]:
                for i in range(n):
                    on_tok(5000 + i)
                return n, "length"

        class _WorkerClientStub:
            def __init__(self) -> None:
                self.worker = _WorkerStub()
                self.abort_check: Callable[[], list[str]] | None = None
                self.supports_cancel = True

            def close(self) -> dict[str, Any]:
                return {"clean": True, "unreaped": False, "forced": False}

        kp_wire = "KP " + " ".join(str(i) for i in u_ids)
        wcfg: dict[str, Any] = {"eval": 32, "wires": [kp_wire, "X"]}

        def fake_wpg(worker_arg: Any, prompt_arg: list[int], n_arg: int,
                     cancel_event: threading.Event | None = None, **kw: Any) -> dict[str, Any]:
            if cancel_event is not None:
                cancel_event.set()
            ev = wcfg["eval"]
            return {
                "fed": {"ok": True, "n": len(prompt_arg), "eval": ev, "cancelled": "1"},
                "fed_ns": time.monotonic_ns(), "t0_ns": time.monotonic_ns() - 1_000_000,
                "cancelled_exc": True, "engine_cancelled": True, "err": None,
                "reason": "cancelled", "wires": list(wcfg["wires"]),
            }

        with patch.object(sys.modules[__name__], "_worker_prefill_generate", side_effect=fake_wpg):
            w_valid = run_worker_kp_cancel(_WorkerClientStub(), u_ids, delay_s=0.0)
            wcfg["eval"] = 0
            w_e0 = run_worker_kp_cancel(_WorkerClientStub(), u_ids, delay_s=0.0)
            wcfg["eval"] = len(u_ids)
            w_efull = run_worker_kp_cancel(_WorkerClientStub(), u_ids, delay_s=0.0)
            wcfg["eval"] = len(u_ids) + 2
            w_eover = run_worker_kp_cancel(_WorkerClientStub(), u_ids, delay_s=0.0)
            wcfg["eval"] = 32
            wcfg["wires"] = [kp_wire]  # missing bare X
            w_nox = run_worker_kp_cancel(_WorkerClientStub(), u_ids, delay_s=0.0)
            wcfg["wires"] = ["X"]  # missing expected KP
            w_nokp = run_worker_kp_cancel(_WorkerClientStub(), u_ids, delay_s=0.0)
            wcfg["wires"] = [kp_wire, "X 1"]  # not bare X
            w_xargs = run_worker_kp_cancel(_WorkerClientStub(), u_ids, delay_s=0.0)
        ck(w_valid["cancelled_ok"] is True and w_valid["wire_ok"] is True
           and w_e0["cancelled_ok"] is False and w_efull["cancelled_ok"] is False
           and w_eover["cancelled_ok"] is False,
           "worker KP cancel verdict rejects eval==0 and eval>=len(prompt)")
        ck(not w_nox["cancelled_ok"] and not w_nox["wire_ok"]
           and not w_nokp["cancelled_ok"] and not w_nokp["wire_ok"]
           and not w_xargs["cancelled_ok"],
           "worker KP missing expected KP, bare X, or non-bare X wire is rejected")

        m_ok_row = {"budget_60ms_pass": True}
        wk_over = {"kind": "worker_KP_cancel", **summarize_latencies([72.0, 80.0])}
        wk_ok = {"kind": "worker_KP_cancel", **summarize_latencies([5.0, 6.0])}
        rf_over = {"kind": "raw_F_cancel", **summarize_latencies([61.0, 62.0])}
        ck(compute_budget_60ms_all_pass([m_ok_row], [wk_ok]) is True
           and wk_over["budget_60ms_pass"] is False
           and compute_budget_60ms_all_pass([m_ok_row], [wk_over]) is False
           and compute_budget_60ms_all_pass([m_ok_row], [rf_over]) is False
           and compute_budget_60ms_all_pass([m_ok_row], [{"kind": "worker_KP_cancel"}]) is False,
           "budget_60ms_all_pass fails when auxiliary worker KP or raw F exceeds 60ms")

        ref0_val_err = False
        try:
            validate_ref_tokens(0)
        except ValueError:
            ref0_val_err = True
        ck(ref0_val_err and main(["--ref-tokens", "0"]) == 2, "--ref-tokens 0 rejected with ValueError / rc=2")

        class _ScriptedRawClient:
            """In-process RawServeClient stand-in for qualify_chunk CPU tests (no subprocess)."""

            def __init__(self, *, ragged_short: bool = False, prefill_ms: float = 40.0) -> None:
                self.caps = {"cancel": "1", "host_cache": "0", "sampling": "1"}
                self.supports_cancel = True
                self.sent_lines: list[str] = []
                self._kv_ids: list[int] = []
                self._last_ids: list[int] = []
                self._prompt_len = 0
                self._ragged_short = ragged_short
                self._prefill_ms = prefill_ms
                self._cancel_fed: bytes | None = None

            def command(self, cmd: str, *a: Any, **kw: Any) -> str:
                if cmd == "R":
                    self._kv_ids = []
                return "@@OK"

            def send(self, text: str, *a: Any, **kw: Any) -> None:
                for ln in text.splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    self.sent_lines.append(ln)
                    parts = ln.split()
                    if parts[0] in ("F", "KP"):
                        self._last_ids = [int(x) for x in parts[1:]]
                        self._prompt_len = len(self._last_ids)
                    elif parts[0] == "X":
                        n = len(self._last_ids)
                        k = max(1, min(n - 1, n // 8))
                        self._kv_ids = self._last_ids[:k]
                        self._cancel_fed = (
                            f"@@FED {n} -1 3.00 restored=0 eval={k} restore_ms=0.00 cancelled=1"
                        ).encode("utf-8")

            def receive_line(self, deadline: float) -> tuple[bytes, int]:
                assert self._cancel_fed is not None
                line, self._cancel_fed = self._cancel_fed, None
                return line, time.monotonic_ns()

            def prefill(self, ids: Sequence[int], *, mode: str = "KP") -> dict[str, Any]:
                ids_l = list(ids)
                rest = 0
                if (mode == "KP" and self._kv_ids and len(self._kv_ids) < len(ids_l)
                        and ids_l[:len(self._kv_ids)] == self._kv_ids):
                    rest = len(self._kv_ids)
                self._kv_ids = list(ids_l)
                self._prompt_len = len(ids_l)
                eval_n = len(ids_l) - rest
                return {
                    "ok": True, "n": len(ids_l), "ms": self._prefill_ms, "ttfed_ms": self._prefill_ms,
                    "cancelled": "0", "restored": rest, "eval": eval_n, "restore_ms": 0.0,
                }

            def generate(self, n: int, **kw: Any) -> dict[str, Any]:
                count = 5 if (self._ragged_short and n == 16) else n
                vals = [1000 + ((j * 131 + self._prompt_len * 17) % 20000) for j in range(count)]
                return {"tokens": vals, "reason": "length", "ttft_from_kp_ms": 1.0,
                        "x_sent": False, "unsolicited_after_done": False}

            def close(self) -> dict[str, Any]:
                return {"clean": True, "unreaped": False, "forced": False}

        unit_args = build_parser().parse_args([
            "--prefill-tokens", "512", "--ragged-tokens", "257", "--ref-tokens", "8", "--reps", "1",
        ])
        unit_pool = list(range(2000, 6000))
        # (a) 256 control fails on truncated ragged generation -> base stays None, never promoted.
        base_fail: dict[str, Any] = {"base_256_sha": None, "base_256_prefill_ms": None,
                                     "base_256_ragged_sha": None, "base_256_toks_full": None}
        r256_short = qualify_chunk(
            "unit", 256, base_fail, unit_args, unit_pool,
            lambda ch, tag: _ScriptedRawClient(ragged_short=True), [],
        )
        r32_after_fail = qualify_chunk(
            "unit", 32, base_fail, unit_args, unit_pool,
            lambda ch, tag: _ScriptedRawClient(ragged_short=False), [],
        )
        ck(r256_short["pass"] is False and r256_short["error"] is not None
           and "ragged probe failed" in str(r256_short["error"]),
           "truncated ragged generation (len(toks) != expected) rejected")
        ck(base_fail["base_256_sha"] is None and base_fail["base_256_prefill_ms"] is None
           and r32_after_fail["sha_exact_vs_256"] is False
           and r32_after_fail["overhead_pct_vs_256"] is None
           and r32_after_fail["pass"] is False and r32_after_fail["lossless_ok"] is False,
           "failed 256 control leaves base_sha_256/base_prefill_ms None; next chunk never promoted")
        # (b) 256 passes and seeds base; later healthy 32 then passes parity vs 256.
        base_ok: dict[str, Any] = {"base_256_sha": None, "base_256_prefill_ms": None,
                                   "base_256_ragged_sha": None, "base_256_toks_full": None}
        r256_ok = qualify_chunk("unit", 256, base_ok, unit_args, unit_pool,
                                lambda ch, tag: _ScriptedRawClient(), [])
        r32_ok = qualify_chunk("unit", 32, base_ok, unit_args, unit_pool,
                               lambda ch, tag: _ScriptedRawClient(), [])
        ck(r256_ok["pass"] is True and base_ok["base_256_sha"] is not None
           and r32_ok["pass"] is True and r32_ok["overhead_pct_vs_256"] is not None
           and r32_ok["sampling_rewind_post_reset_sha_exact_vs_256"] is True
           and r32_ok["sampling_rewind_live_ok"] is True,
           f"healthy 256 baseline seeds reference; sampling live rewind + post-reset pass: {r256_ok.get('error')} / {r32_ok.get('error')}")

        # (c) Worker calibration error / zero timing fails cleanly without fabricated 1ms floor.
        aux_args = build_parser().parse_args(["--prefill-tokens", "256", "--reps", "1"])
        for cal_res in (
            {"err": RuntimeError("simulated calibration boom"), "fed": {"ok": False, "ms": 0.0}},
            {"err": None, "fed": {"ok": True, "ms": 0.0}},
        ):
            with patch.object(sys.modules[__name__], "_worker_prefill_generate", return_value=cal_res):
                aux_cal = run_aux_cancel_cells(
                    "unit", [32], aux_args, unit_pool,
                    lambda ch, tag: _ScriptedRawClient(),
                    lambda ch, tag: _WorkerClientStub(),
                    lambda c: None, lambda c: None, lambda: True,
                )
            w_cal_row = [a for a in aux_cal if a.get("kind") == "worker_KP_cancel"][0]
            ck(w_cal_row["pass"] is False and w_cal_row["status"] == "FAIL"
               and "worker calibration" in str(w_cal_row.get("error"))
               and "planned_delay_ms" not in w_cal_row,
               f"worker calibration error/zero timing fails cleanly (no 1ms floor): {cal_res.get('err')}")

        st1 = summarize_latencies([1, 2, 3, 4, 100], [0.1, 0.2, 0.3, 0.4, 10.0])
        st2 = summarize_latencies([61.0, 62.0, 63.0, 64.0, 1.0])
        ck(st1["p50_ms"] == 3 and st1["p95_ms"] == 100 and st1["p99_ms"] == 100 and st1["max_ms"] == 100
           and st1["budget_60ms_pass"] is False and st1["ratio_max"] == 10.0
           and not st2["budget_60ms_pass"] and summarize_latencies([60.0])["budget_60ms_pass"] is True,
           "percentile stats p50/p95/p99/max, ratio_max and exact 60ms budget gate")

        # 3. End-to-end CPU run against a tiny fake --serve stub in TemporaryDirectory.
        with tempfile.TemporaryDirectory(prefix="w742_selftest_") as td:
            tmp = Path(td)
            fake_bin = tmp / "fake_b70_engine"
            fake_bin.write_text(p0.FAKE_ENGINE_SOURCE, encoding="utf-8")
            fake_bin.chmod(0o755)
            fake_model = tmp / "dummy.gguf"
            fake_model.write_bytes(b"GGUF-fake-wave742-selftest")

            def make_fake_args(out_dir: Path) -> argparse.Namespace:
                a = build_parser().parse_args([
                    "--binary", str(fake_bin), "--out-dir", str(out_dir),
                    "--models", "qwen35-4b", "--chunks", "32",
                    "--prefill-tokens", "512", "--ref-tokens", "8",
                    "--worker-chunks", "32", "--reps", "2",
                ])
                a._fake_journal = True
                a._model_path_overrides = {"qwen35-4b": fake_model}
                a._extra_env = {"FAKE_CHUNK_MS": "2.0", "FAKE_STEP_MS": "0.3"}
                return a

            # Never read MODELS weight paths: assert only tmp files are passed to clients.
            real_raw_init = RawServeClient.__init__

            def checked_raw_init(self: RawServeClient, binary: Path, model: Path, *a: Any,
                                 **kw: Any) -> None:
                if not str(model).startswith(str(tmp)):
                    raise AssertionError(f"self-test touched non-tmp model path {model}")
                real_raw_init(self, binary, model, *a, **kw)

            pos_dir = tmp / "positive"
            with patch.object(RawServeClient, "__init__", checked_raw_init):
                rc_pos, rec_pos = run_all(make_fake_args(pos_dir))
            ck(rc_pos == 0 and rec_pos["overall_ok"] is True, f"positive e2e overall_ok (rc={rc_pos}, abort={rec_pos['abort_reasons']})")
            ck(rec_pos["unreaped_processes"] is False and rec_pos["leftover_processes"] == 0
               and rec_pos["unsuccessful_teardowns"] == 0 and rec_pos["faults_clean"] is True
               and rec_pos["total_new_gpu_faults"] == 0, "positive e2e 0 faults / 0 unreaped / 0 leftover")
            ck(len(rec_pos["models"]) == 1 and [r["chunk"] for r in rec_pos["models"][0]["chunks"]] == [256, 32],
               "256 control ran first then requested chunk 32")
            ck(rec_pos.get("budget_60ms_all_pass") is True, "positive e2e budget_60ms_all_pass True")
            for r in rec_pos["models"][0]["chunks"]:
                ck(r.get("sha_exact_vs_256") and r.get("cont_sha_exact_vs_256")
                   and r.get("cont_sha_exact_same_chunk") and r.get("ragged_sha_exact_vs_256")
                   and r.get("stale_x_ok") and r.get("sampling_rewind_sha_exact_vs_256")
                   and r.get("sampling_rewind_post_reset_sha_exact_vs_256")
                   and r.get("sampling_rewind_live_ok")
                   and r.get("lossless_ok") and r.get("budget_60ms_pass"), f"chunk {r.get('chunk')} strict gates pass")
                srd = r.get("sampling_rewind_detail") or {}
                ck(isinstance(srd.get("cancel_eval"), int) and srd.get("cancel_eval", 0) > 0
                   and srd.get("live_restored") == srd.get("cancel_eval")
                   and srd.get("live_restored_ok") is True and srd.get("live_n_tok") == 4
                   and srd.get("live_reason") != "cancelled",
                   f"chunk {r.get('chunk')} sampling rewind live-VRAM continuation non-vacuous")
                ck(len(r.get("schedule", [])) == 8
                   and r["schedule"] == ["early", "mid", "late", "p0_30ms", "p0_30ms", "late", "mid", "early"]
                   and all(r["phases"][p]["n"] == 2 for p in PHASES), "executed AB/BA order and reps recorded")
                eff_c = r.get("eff_chunk")
                ck(eff_c == effective_chunk_lossless(r["chunk"], rec_pos["mode"])
                   and all(
                       p["phase_note"] == "delay_scheduled_from_avg_t_chunk"
                       and isinstance(p["unique_eval_chunks"], list) and len(p["unique_eval_chunks"]) >= 1
                       and all(
                           isinstance(t.get("scheduled_delay_ms"), (int, float))
                           and isinstance(t.get("eval_tokens"), int)
                           and t.get("eval_chunks") == round(t["eval_tokens"] / eff_c, 2)
                           and t.get("chunk_idx_at_stop") == (t["eval_tokens"] // eff_c)
                           and t.get("phase_note") == "delay_scheduled_from_avg_t_chunk"
                           and t.get("chunk_idx_at_stop") in p["unique_eval_chunks"]
                           for t in p["trials"]
                       )
                       for p in (r.get("phases") or {}).values()
                   ),
                   f"chunk {r.get('chunk')} per-trial scheduled/eval/chunk_idx fields and unique_eval_chunks honest")
            aux_pos = rec_pos["models"][0]["aux_cancel_cells"]
            ck(len(aux_pos) == 2 and all(a.get("pass") for a in aux_pos)
               and {a.get("kind") for a in aux_pos} == {"raw_F_cancel", "worker_KP_cancel"},
               f"raw F and EngineWorker KP aux cancel cells pass: {[(a.get('kind'), a.get('error')) for a in aux_pos]}")

            json_p = pos_dir / "wave742_prefill_chunk_receipt.json"
            md_p = pos_dir / "wave742_prefill_chunk_receipt.md"
            loaded = json.loads(json_p.read_text(encoding="utf-8")) if json_p.is_file() else {}
            md_text = md_p.read_text(encoding="utf-8") if md_p.is_file() else ""
            ck(loaded.get("overall_ok") is True and "| Chunk |" in md_text
               and "Overhead vs 256" in md_text and "T_chunk" in md_text and "sha_exact_vs_256" in md_text
               and "cont_sha_exact" in md_text and "ragged_sha_exact" in md_text
               and "| 256 |" in md_text and "| 32 |" in md_text
               and "unique_eval_chunks" in md_text and "delay_scheduled_from_avg_t_chunk" in md_text,
               "receipt JSON + Markdown render with required comparison columns and unique_eval_chunks")

            # Direct run_all --ref-tokens 0 raises ValueError before any launch.
            ref0_args = make_fake_args(tmp / "ref0_direct")
            ref0_args.ref_tokens = 0
            ref0_run_err = False
            try:
                run_all(ref0_args)
            except ValueError:
                ref0_run_err = True
            ck(ref0_run_err, "run_all raises ValueError for ref_tokens=0 before launching")

            # prefill_tokens <= max(chunks) fails clearly at preflight (no GPU/server launch).
            small_args = make_fake_args(tmp / "small_prefill")
            small_args.prefill_tokens = 64
            small_args.chunks = "64"
            rc_sm, rec_sm = run_all(small_args)
            ck(rc_sm != 0 and rec_sm["overall_ok"] is False and rec_sm["aborted"] is True
               and any("max(chunks)" in r for r in rec_sm["abort_reasons"])
               and rec_sm["leftover_processes"] == 0 and rec_sm["unreaped_processes"] is False,
               "prefill_tokens <= max(chunks) fails clearly at preflight")
            # Also exercise pure renderer on an independent minimal receipt.
            mini_md = render_markdown({**rec_pos, "overall_ok": False})
            ck("# Wave 742 Prefill Chunk" in mini_md and "Overall OK: `False`" in mini_md,
               "render_markdown handles overall_ok=False")

            # Fault fail-closed: injected engine stderr XE fault -> overall_ok=False, no further launches.
            fj_dir = tmp / "fault_inject"
            fj_args = make_fake_args(fj_dir)
            fj_args._extra_env = {**fj_args._extra_env, "FAKE_INJECT_FAULT": "1"}
            rc_fj, rec_fj = run_all(fj_args)
            ck(rc_fj != 0 and rec_fj["overall_ok"] is False and rec_fj["faults_clean"] is False
               and rec_fj["total_new_gpu_faults"] >= 1 and rec_fj["aborted"] is True
               and rec_fj["leftover_processes"] == 0 and rec_fj["unreaped_processes"] is False
               and (fj_dir / "wave742_prefill_chunk_receipt.json").is_file()
               and (fj_dir / "wave742_prefill_chunk_receipt.md").is_file(),
               f"fault injection fails closed with receipts and 0 orphans (faults={rec_fj['total_new_gpu_faults']})")

            # Unreadable journal (since_cursor -> None) fails closed even with zero stderr faults.
            jn_dir = tmp / "journal_unreadable"

            class _UnreadableJournal:
                def since_cursor(self) -> None:
                    return None

            jn_args = make_fake_args(jn_dir)
            jn_args._journal_override = _UnreadableJournal()
            jn_args._extra_env = {"FAKE_CHUNK_MS": "0.2", "FAKE_STEP_MS": "0.1"}
            # Abort before heavy work is expected from pre-launch hygiene check.
            rc_jn, rec_jn = run_all(jn_args)
            ck(rc_jn != 0 and rec_jn["overall_ok"] is False and rec_jn["journal_ok"] is False
               and rec_jn["faults_clean"] is False and (jn_dir / "wave742_prefill_chunk_receipt.json").is_file()
               and rec_jn["leftover_processes"] == 0,
               "unreadable journal fails closed (journal_ok=False, overall_ok=False)")

            # FaultJournal cursor init exception also writes fail-closed JSON+MD receipts.
            jc_dir = tmp / "journal_cursor_raise"
            jc_args = make_fake_args(jc_dir)
            with patch.object(sys.modules[__name__], "FaultJournal",
                              side_effect=RuntimeError("simulated cursor failure")):
                rc_jc, rec_jc = run_all(jc_args)
            ck(rc_jc != 0 and rec_jc["overall_ok"] is False and rec_jc["journal_ok"] is False
               and (jc_dir / "wave742_prefill_chunk_receipt.json").is_file()
               and (jc_dir / "wave742_prefill_chunk_receipt.md").is_file(),
               "FaultJournal cursor init failure still writes fail-closed JSON+MD receipts")

            ck(not p0._ACTIVE_PROCS, "zero _ACTIVE_PROCS orphan processes remain after self-test")
            try:
                os.waitpid(-1, os.WNOHANG)
                stray_child = True
            except ChildProcessError:
                stray_child = False
            ck(not stray_child, "zero unwaited child processes remain (os.waitpid check)")


    if failures == 0:
        print(f"bench_wave_742_prefill_chunk self-test OK: {checks} checks", flush=True)
    else:
        print(f"bench_wave_742_prefill_chunk self-test: checks={checks} failures={failures}", flush=True)
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    try:
        args.models = parse_models_arg(args.models)
        parse_int_list(args.chunks, name="chunks")
        parse_int_list(args.worker_chunks, name="worker-chunks", allow_empty=True)
        validate_ref_tokens(args.ref_tokens)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    rc, _ = run_all(args)
    return rc


if __name__ == "__main__":
    sys.exit(main())
