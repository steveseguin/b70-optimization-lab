#!/usr/bin/env python3
"""Wave-2AO Track B live long-context and FP4 KV benchmark for Muse Glimmer 1.5.

Sections (--section golden|abba_m1|fp4_niah|fp4_quality|all):
  golden      bench_muse_suite.py --sections golden --kv f16 on UD-Q5_K_XL and UD-Q4_K_XL
              (default B70_MUSE_GQA16_M1_FAST=1 plus =0 rollback), exact SHA invariance.
  abba_m1     Fresh-server 0->1->1->0 ABBA on B70_MUSE_GQA16_M1_FAST (--kv q8_0, hybrid KV,
              host embed) at configurable --lens (default 131072,262144; e.g. 524288).
  fp4_niah    Compressed-KV FP4 global layers (39xf16 SWA + 13xfp4 global) multi-depth NIAH
              (10%, 50%, 90%) at configurable --lens (default 262144,524288,1048576).
  fp4_quality FP4 toolcall 6/6 JSON/schema, 8K Balanced DFlash-2 acceptance delta vs hyb_q8
              (<=2% drop gate), and UD-Q5_K_XL --slots 8 --ctx 262144 live load/smoke.

All FP4 rows are explicitly labeled compressed-kv:39xf16+13xfp4 (non-lossless KV).
Teardown is graceful and leader-only (Q drain for workers, proc.terminate() fallback;
never os.killpg(SIGTERM)). Any new kernel-journal or engine-log GPU fault aborts the
campaign immediately with TOTAL_NEW_GPU_FAULTS=0 required to pass.
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import arcane_probe as probe  # noqa: E402
import bench_muse_suite as bms  # noqa: E402
import bench_muse_multislot as bmm  # noqa: E402

DEFAULT_BINARY = str(HERE.parent / "build" / "b70_engine")
DEFAULT_MODEL_DIR = Path(
    os.environ.get(
        "B70_MUSE_MODEL_DIR",
        "/home/steve/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF",
    )
)
DEFAULT_Q5 = str(DEFAULT_MODEL_DIR / "Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf")
DEFAULT_Q4 = str(DEFAULT_MODEL_DIR / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
DEFAULT_DRAFT = str(DEFAULT_MODEL_DIR / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
SUITE_SCRIPT = HERE / "bench_muse_suite.py"

NEEDLE = "BLUE-FALCON-7429"
FP4_LABEL = "compressed-kv:39xf16+13xfp4"
HYB_Q8_LABEL = "compressed-kv:39xf16+13xq8_0"
RE_M1_BANNER = re.compile(r"\bgqa16_m1_fast=(on|off)\b")
RE_FP4_BANNER = re.compile(r"\bfp4_global_fmt=(off|f16|e8m0)\b")

# Verified Lossless f16 greedy (effort=low) golden SHAs from the 3-quant scorecard.
GOLDEN_SHAS: dict[str, dict[str, str]] = {
    "UD-Q5_K_XL": dict(bms.BUILTIN_GOLDEN["UD-Q5_K_XL"]),
    "UD-Q4_K_XL": {
        "code": "6c48b26035f1",
        "math": "99a6573e921d",
        "prose": "8696824e2324",
        "P2048_prose": "0f095ae84a0d",
        "P4096_prose": "e3e04cea2f5e",
        "df2_ll_math_g128": "580691e9c241",
    },
}

ALL_SECTIONS = ("golden", "abba_m1", "fp4_niah", "fp4_quality")

_ACTIVE_PROCS: set[subprocess.Popen[Any]] = set()
_ACTIVE_LOCK = threading.Lock()
CAMPAIGN_STDERR_FAULTS = 0


class GpuFaultError(RuntimeError):
    """Raised on a new kernel-journal or engine-log GPU fault; aborts the campaign."""


def extract_user_reply(text: str) -> str:
    """Extract final user-facing reply (rightmost to=user segment, stop tags stripped)."""
    marker = "to=user<|message|>"
    idx = text.rfind(marker)
    if idx != -1:
        body = text[idx + len(marker):]
        for stop in ("<|eom|>", "<|start|>", "<|eot|>", "<|end_of_text|>"):
            s_idx = body.find(stop)
            if s_idx != -1:
                body = body[:s_idx]
        return body.strip()
    if "to=self<|message|>" in text or "<|message|>" in text:
        return ""
    return text.strip()


def make_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    merged: dict[str, str] = {"B70_MUSE_GLOBAL_KV_FP4": "0"}
    if extra:
        merged.update(extra)
    return bms.make_env(merged)


def _register_proc(proc: subprocess.Popen[Any]) -> None:
    with _ACTIVE_LOCK:
        _ACTIVE_PROCS.add(proc)


def _unregister_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is not None:
        with _ACTIVE_LOCK:
            _ACTIVE_PROCS.discard(proc)


def terminate_leader_graceful(proc: subprocess.Popen[Any] | None, grace_s: float = 30.0) -> None:
    """Signal the process leader only (proc.terminate); never os.killpg(SIGTERM)."""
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
        else:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
    finally:
        _unregister_proc(proc)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except OSError:
                pass


def cleanup_all_procs() -> None:
    with _ACTIVE_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        terminate_leader_graceful(proc, grace_s=15.0)


atexit.register(cleanup_all_procs)


def journal_cursor_safe() -> str:
    """Return a kernel journal cursor or fail closed (never run with unverified faults)."""
    return probe.journal_cursor()


def journal_faults_since(cursor: str) -> tuple[int, list[str]]:
    n, lines = bms.count_journal_faults(cursor)
    return n, lines


def log_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def stderr_faults(path: Path) -> tuple[int, list[str]]:
    hits = [ln for ln in log_text(path).splitlines() if probe.FAULT.search(ln)]
    return len(hits), hits


def wait_idle(timeout_s: float = 45.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            probe.check_idle()
            return
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1.0)


def parse_csv_ints(raw: str, name: str, min_val: int = 1, max_val: int = 1048576) -> list[int]:
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            val = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid integer {part!r} in {name}") from exc
        if val < min_val or val > max_val:
            raise ValueError(f"{name} values must be in [{min_val}, {max_val}] (got {val})")
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError(f"{name} must contain at least one integer")
    return out


def card_list(cards: str) -> list[str]:
    out = [c.strip() for c in cards.split(",") if c.strip()]
    if not out:
        raise ValueError("Empty --cards list")
    return out


def build_niah_prompt(
    binary: str,
    model: str,
    prose_ids: list[int],
    ctx_len: int,
    depth: float,
    env_tok: dict[str, str],
    needle: str = NEEDLE,
) -> tuple[list[int], str]:
    if not 0.0 < depth < 1.0:
        raise ValueError(f"Needle depth must be in (0, 1), got {depth}")
    n_toks = probe.tokenize(binary, model, f"\nRemember this secret code verbatim: {needle}.\n", env_tok, effort="low")
    q_toks = probe.tokenize(
        binary,
        model,
        "\nWhat was the secret code mentioned earlier? Answer with just the code.",
        env_tok,
        effort="low",
    )
    filler_len = max(128, ctx_len - 192 - len(n_toks) - len(q_toks))
    body = bms.make_unique_filler(prose_ids, filler_len)
    cut = min(filler_len, max(0, int(round(filler_len * depth))))
    ids = body[:cut] + n_toks + body[cut:] + q_toks
    if len(ids) > ctx_len - 160:
        raise ValueError(f"NIAH prompt too long ({len(ids)} > {ctx_len - 160}) for ctx={ctx_len}")
    return ids, needle


def run_cmd_monitored(
    cmd: list[str],
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    timeout_s: float,
    *,
    fault_poll_s: float = 3.0,
) -> dict[str, Any]:
    """Run a non-interactive child with bounded wall time and fail-fast journal polling."""
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    cursor = journal_cursor_safe()
    out_f = stdout_path.open("wb")
    err_f = stderr_path.open("wb")
    proc: subprocess.Popen[bytes] | None = None
    t0 = time.monotonic()
    timed_out = False
    gpu_fault: str | None = None
    rc: int | None = None
    last_poll = t0 - fault_poll_s
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out_f, stderr=err_f, env=env)
        _register_proc(proc)
        deadline = t0 + timeout_s
        while True:
            now = time.monotonic()
            rc = proc.poll()
            if rc is not None:
                break
            if now >= deadline:
                timed_out = True
                break
            if now - last_poll >= fault_poll_s:
                jn, jlines = journal_faults_since(cursor)
                if jn > 0:
                    raise GpuFaultError(f"New kernel GPU fault during {cmd[0]} ({jn}): {jlines[:3]}")
                last_poll = now
            time.sleep(min(0.5, max(0.02, min(deadline - now, fault_poll_s - (now - last_poll)))))
    except GpuFaultError as exc:
        gpu_fault = str(exc)
        raise
    finally:
        if proc is not None and proc.poll() is None:
            terminate_leader_graceful(proc, grace_s=20.0)
        _unregister_proc(proc)
        out_f.close()
        err_f.close()

    wall_s = round(time.monotonic() - t0, 3)
    if proc is not None:
        rc = proc.returncode
    jn, jlines = journal_faults_since(cursor)
    sn, slines = stderr_faults(stderr_path)
    globals()["CAMPAIGN_STDERR_FAULTS"] += sn
    if jn or sn:
        raise GpuFaultError(
            f"GPU fault after command rc={rc} (journal={jn}, stderr={sn}): {(jlines + slines)[:3]}"
        )
    return {
        "returncode": rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "journal_faults": jn,
        "stderr_faults": sn,
        "gpu_fault": gpu_fault,
    }


def run_worker_jobs(
    *,
    tag: str,
    binary: str,
    model: str,
    ctx: int,
    kv: str,
    mode: str,
    cards: str,
    extra_env: dict[str, str] | None,
    jobs: list[tuple[str, list[int], int]],
    timeout_s: float,
    log_dir: Path,
    draft: str | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run uncached jobs on one fresh b70_engine --serve worker with fault/banner accounting."""
    log_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)
    log_path = log_dir / f"{safe_tag}.log"
    cmd = [
        binary, "--model", model, "--ctx", str(ctx), "--kv", kv,
        "--mode", mode, "--cards", ",".join(card_list(cards)),
    ]
    if draft:
        cmd += ["--draft", draft]
    if extra_args:
        cmd += extra_args

    env = make_env(extra_env)
    arm_cursor = journal_cursor_safe()
    t0 = time.monotonic()
    env_tok = make_env({})
    job_out: dict[str, Any] = {}
    ready_line: str | None = None
    load_s: float | None = None
    error: str | None = None
    ok = True

    wait_idle()
    try:
        with bms.BenchServe(
            cmd, env, log_path, arm_cursor,
            expected_kv=bms.normalize_kv(kv),
            expected_tp=len(card_list(cards)),
            ready_timeout=max(360.0, float(timeout_s)),
        ) as w:
            ready_line = w.ready
            load_s = w.load_s
            for name, ids, gen_n in jobs:
                prev_log = log_text(log_path)
                prev_df2_count = len(bms.RE_DF2.findall(prev_log))
                r = w.generate(ids, gen_n, timeout_s=max(1, int(math.ceil(timeout_s))))
                # finish_request_impl prints one DFlash-2 line per speculative request.
                df2_rows: list[dict[str, int]] = []
                if draft:
                    poll_deadline = time.monotonic() + 3.0
                    while True:
                        all_df2 = [
                            {"steps": int(a), "guessed": int(b_), "kept": int(c_)}
                            for a, b_, c_ in bms.RE_DF2.findall(log_text(log_path))
                        ]
                        df2_rows = all_df2[prev_df2_count:]
                        if df2_rows or time.monotonic() >= poll_deadline:
                            break
                        time.sleep(0.1)
                raw_txt = bms.decode_tokens(binary, model, r["gen_ids"], env_tok, eos=r["eos"])
                reply_txt = extract_user_reply(raw_txt)
                n_tok = max(1, int(r["n"]))
                job_out[name] = {
                    "prompt_tokens": r["prompt_tokens"],
                    "gen_tokens": r["n"],
                    "eos": r["eos"],
                    "prefill_ms": r["prefill_ms"],
                    "prefill_tok_s": r["prefill_tok_s"],
                    "decode_ms": r["decode_ms"],
                    "decode_ms_per_tok": round(r["decode_ms"] / n_tok, 4),
                    "ms_per_tok": round(r["decode_ms"] / n_tok, 4),
                    "decode_tok_s": r["decode_tok_s"],
                    "sha12": r["sha256"][:12],
                    "gen_ids_sha256": r["sha256"],
                    "distinct_2": bms.distinct_2(r["gen_ids"]),
                    "raw_preview": raw_txt[:140],
                    "reply_preview": reply_txt[:140],
                    "reply_text": reply_txt,
                    "df2_stats": df2_rows,
                }
    except Exception as exc:  # noqa: BLE001 - classify fault vs ordinary arm failure below
        error = f"{type(exc).__name__}: {str(exc)[:500]}"
        ok = False

    jn, jlines = journal_faults_since(arm_cursor)
    sn, slines = stderr_faults(log_path)
    globals()["CAMPAIGN_STDERR_FAULTS"] += sn
    txt = log_text(log_path)
    meta = bms.parse_log_meta(log_path)
    if jn or sn:
        raise GpuFaultError(f"GPU fault in {tag} (journal={jn}, stderr={sn}): {(jlines + slines)[:3]}")
    if isinstance(error, str) and ("GPU fault" in error or "Fault response" in error):
        raise GpuFaultError(f"GPU fault in {tag}: {error}")
    if error is not None:
        ok = False

    m1_banners = RE_M1_BANNER.findall(txt)
    fp4_banners = RE_FP4_BANNER.findall(txt)
    oom_detected = bool(bms.RE_OOM.search(txt))

    return {
        "tag": tag,
        "ok": ok,
        "error": error,
        "cmd": [*cmd, "--serve"],
        "ready": ready_line,
        "load_s": load_s,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "vram_gib": meta.get("vram_gib"),
        "oom_detected": oom_detected,
        "m1_banners": m1_banners,
        "fp4_banners": fp4_banners,
        "journal_faults": jn,
        "stderr_faults": sn,
        "faults": jn + sn,
        "log": str(log_path),
        "jobs": job_out,
    }


def summarize_arm_stats(runs: list[dict[str, Any]], job_name: str) -> dict[str, Any]:
    vals_p = [r["jobs"][job_name]["prefill_tok_s"] for r in runs if job_name in r.get("jobs", {})]
    vals_d = [r["jobs"][job_name]["decode_tok_s"] for r in runs if job_name in r.get("jobs", {})]
    vals_ms = [r["jobs"][job_name]["decode_ms_per_tok"] for r in runs if job_name in r.get("jobs", {})]
    return {
        "n_servers": len(runs),
        "prefill_tok_s_mean": round(statistics.mean(vals_p), 3) if vals_p else None,
        "decode_tok_s_mean": round(statistics.mean(vals_d), 3) if vals_d else None,
        "decode_ms_per_tok_mean": round(statistics.mean(vals_ms), 4) if vals_ms else None,
        "ms_per_tok_mean": round(statistics.mean(vals_ms), 4) if vals_ms else None,
    }


# ---------------------------------------------------------------------------
# 1. golden
# ---------------------------------------------------------------------------


def run_golden_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    manifest_path = log_dir / "golden_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(GOLDEN_SHAS, indent=2) + "\n", encoding="utf-8")

    models = [("UD-Q5_K_XL", args.model_q5), ("UD-Q4_K_XL", args.model_q4)]
    runs: list[dict[str, Any]] = []
    comparisons: dict[str, Any] = {}
    overall_ok = True

    for quant_key, model_path in models:
        pair: dict[str, dict[str, Any]] = {}
        for label, flag in (("default_m1_1", "1"), ("rollback_m1_0", "0")):
            tag = f"golden_{quant_key}_{label}"
            out_json = log_dir / f"{tag}.json"
            out_md = log_dir / f"{tag}.md"
            cmd = [
                sys.executable, str(SUITE_SCRIPT),
                "--sections", "golden",
                "--kv", "f16",
                "--model", model_path,
                "--binary", args.binary,
                "--cards", args.cards,
                "--timeout-s", str(max(1, int(math.ceil(args.timeout_s)))),
                "--golden-manifest", str(manifest_path),
                "--out-json", str(out_json),
                "--out-md", str(out_md),
            ]
            if args.draft:
                cmd += ["--draft", args.draft]
            env = make_env({
                "B70_MUSE_GQA16_M1_FAST": flag,
                "B70_MUSE_HYBRID_KV": "0",
            })
            print(f"[golden] {quant_key} {label} (B70_MUSE_GQA16_M1_FAST={flag}) ...", flush=True)
            proc_res = run_cmd_monitored(
                cmd, env, log_dir / f"{tag}.stdout.log", log_dir / f"{tag}.stderr.log",
                timeout_s=max(1800.0, float(args.timeout_s)) * 4.0,
            )
            suite_receipt: dict[str, Any] = {}
            if out_json.exists():
                suite_receipt = json.loads(out_json.read_text(encoding="utf-8"))
            gsec = (suite_receipt.get("sections") or {}).get("golden") or {}
            plain_shas = {
                k: v.get("sha12") for k, v in ((gsec.get("plain_a") or {}).get("jobs") or {}).items()
            }
            df2_shas = {
                k: v.get("sha12") for k, v in ((gsec.get("df2_ll") or {}).get("jobs") or {}).items()
            }
            expected = GOLDEN_SHAS[quant_key]
            shas_match = all(plain_shas.get(k) == v for k, v in expected.items() if k != "df2_ll_math_g128")
            df2_sha_match = (
                df2_shas.get("math") == expected["df2_ll_math_g128"]
                if args.draft else True
            )
            nested_faults = int(suite_receipt.get("total_new_gpu_faults", 0) or 0)
            if nested_faults > 0 or proc_res["journal_faults"] > 0 or proc_res["stderr_faults"] > 0:
                raise GpuFaultError(
                    f"GPU fault in golden {quant_key} {label}: nested={nested_faults} "
                    f"journal={proc_res['journal_faults']} stderr={proc_res['stderr_faults']}"
                )
            run_ok = (
                proc_res["returncode"] == 0
                and not proc_res["timed_out"]
                and suite_receipt.get("pass") is True
                and gsec.get("pass") is True
                and (gsec.get("df2_parity") is True if args.draft else True)
                and shas_match
                and df2_sha_match
            )
            row = {
                "label": label,
                "model": model_path,
                "quant_key": quant_key,
                "B70_MUSE_GQA16_M1_FAST": flag,
                "kv": "f16",
                "returncode": proc_res["returncode"],
                "timed_out": proc_res["timed_out"],
                "suite_pass": suite_receipt.get("pass"),
                "golden_pass": gsec.get("pass"),
                "df2_parity": gsec.get("df2_parity"),
                "plain_shas": plain_shas,
                "df2_shas": df2_shas,
                "expected_shas": expected,
                "shas_match_expected": shas_match and df2_sha_match,
                "new_gpu_faults": proc_res["journal_faults"] + proc_res["stderr_faults"],
                "receipt_json": str(out_json),
                "receipt_md": str(out_md),
                "pass": run_ok,
            }
            runs.append(row)
            pair[label] = row
            print(f"[golden] {quant_key} {label}: pass={run_ok} shas_ok={row['shas_match_expected']} faults={row['new_gpu_faults']}", flush=True)

        a = pair["default_m1_1"]
        b = pair["rollback_m1_0"]
        cross_invariant = (
            a["plain_shas"] == b["plain_shas"]
            and a["df2_shas"] == b["df2_shas"]
            and a["shas_match_expected"]
            and b["shas_match_expected"]
        )
        comparisons[quant_key] = {
            "default_vs_rollback_shas_equal": cross_invariant,
            "pass": bool(a["pass"] and b["pass"] and cross_invariant),
        }
        overall_ok = overall_ok and comparisons[quant_key]["pass"]

    return {
        "kv": "f16",
        "mode": "lossless",
        "models": [m[0] for m in models],
        "runs": runs,
        "comparisons": comparisons,
        "pass": overall_ok,
    }


# ---------------------------------------------------------------------------
# 2. abba_m1
# ---------------------------------------------------------------------------


def run_abba_m1_section(
    args: argparse.Namespace,
    lens: list[int],
    log_dir: Path,
) -> dict[str, Any]:
    env_tok = make_env({})
    quants = [q.strip() for q in args.abba_quants.split(",") if q.strip()]
    model_map = {"UD-Q4_K_XL": args.model_q4, "UD-Q5_K_XL": args.model_q5}
    for q in quants:
        if q not in model_map:
            raise ValueError(f"Unknown --abba-quants entry {q!r}; allowed: {sorted(model_map)}")

    cells: list[dict[str, Any]] = []
    all_ok = True
    for quant_key in quants:
        model_path = model_map[quant_key]
        for clen in lens:
            prose_ids = probe.tokenize(args.binary, model_path, probe.PROMPTS["prose"], env_tok, effort="low")
            pids, needle = build_niah_prompt(
                args.binary, model_path, prose_ids, clen, 0.50, env_tok
            )
            seq = ("0", "1", "1", "0")
            runs: list[dict[str, Any]] = []
            for idx, flag in enumerate(seq):
                want_banner = "on" if flag == "1" else "off"
                r = run_worker_jobs(
                    tag=f"abba_m1_{quant_key}_ctx{clen}_arm{idx}_f{flag}",
                    binary=args.binary,
                    model=model_path,
                    ctx=clen,
                    kv="q8_0",
                    mode="balanced",
                    cards=args.cards,
                    extra_env={
                        "B70_MUSE_GQA16_M1_FAST": flag,
                        "B70_MUSE_HYBRID_KV": "1",
                        "B70_MUSE_HOST_EMBED": "1",
                        "B70_MUSE_GLOBAL_KV_FP4": "0",
                    },
                    jobs=[("niah", pids, args.gen_tokens)],
                    timeout_s=args.timeout_s,
                    log_dir=log_dir / "abba_m1",
                    draft=None,
                )
                banners = r["m1_banners"]
                fp4_b = r.get("fp4_banners", [])
                banner_ok = (bool(banners) and all(x == want_banner for x in banners)
                             and all(x == "off" for x in fp4_b))
                j = r["jobs"].get("niah")
                niah_pass = bool(j and needle in j["reply_text"])
                arm_ok = (
                    r["ok"]
                    and banner_ok
                    and niah_pass
                    and not r["oom_detected"]
                    and r["faults"] == 0
                )
                if j is not None:
                    j["niah_pass"] = niah_pass
                    j["niah_hit"] = niah_pass
                    j["needle"] = needle
                run_row = {
                    "seq_index": idx,
                    "flag": flag,
                    "expected_banner": want_banner,
                    "banner_values": banners,
                    "banner_ok": banner_ok,
                    "model": model_path,
                    "quant_key": quant_key,
                    "ctx": clen,
                    "kv": "q8_0",
                    "label": HYB_Q8_LABEL,
                    "pass": arm_ok,
                    "faults": r["faults"],
                    **{k: v for k, v in r.items() if k != "jobs"},
                    "jobs": r["jobs"],
                }
                runs.append(run_row)
                jj = j or {}
                print(
                    f"[abba_m1] {quant_key} ctx={clen} arm={idx} flag={flag}: "
                    f"banner={banners} ok_b={banner_ok} P={jj.get('prefill_tok_s')} "
                    f"D={jj.get('decode_tok_s')} ms/tok={jj.get('decode_ms_per_tok')} "
                    f"niah={niah_pass} pass={arm_ok}",
                    flush=True,
                )

            off_runs = [r for r in runs if r["flag"] == "0"]
            on_runs = [r for r in runs if r["flag"] == "1"]
            s0 = summarize_arm_stats(off_runs, "niah")
            s1 = summarize_arm_stats(on_runs, "niah")
            both_complete = (
                len(off_runs) == 2 and len(on_runs) == 2
                and all(r["pass"] for r in off_runs + on_runs)
            )
            sp_ratio = (
                round(s1["prefill_tok_s_mean"] / s0["prefill_tok_s_mean"], 4)
                if both_complete and s1["prefill_tok_s_mean"] and s0["prefill_tok_s_mean"] else None
            )
            dec_ratio = (
                round(s1["decode_tok_s_mean"] / s0["decode_tok_s_mean"], 4)
                if both_complete and s1["decode_tok_s_mean"] and s0["decode_tok_s_mean"] else None
            )
            ms_ratio = (
                round(s1["decode_ms_per_tok_mean"] / s0["decode_ms_per_tok_mean"], 4)
                if both_complete and s1["decode_ms_per_tok_mean"] and s0["decode_ms_per_tok_mean"] else None
            )
            off_sha = {r["jobs"]["niah"]["sha12"] for r in off_runs if "niah" in r["jobs"]}
            on_sha = {r["jobs"]["niah"]["sha12"] for r in on_runs if "niah" in r["jobs"]}
            sha_eq = (off_sha == on_sha and len(off_sha) == 1) if off_sha and on_sha else False
            cell_pass = (
                len(runs) == 4
                and [r["flag"] for r in runs] == list(seq)
                and both_complete
            )
            summary = {
                "flag_0": {**s0, "niah_all_pass": all(r["jobs"]["niah"]["niah_pass"] for r in off_runs if "niah" in r["jobs"]) and len(off_runs) == 2,
                           "banners_all_ok": all(r["banner_ok"] for r in off_runs) and len(off_runs) == 2},
                "flag_1": {**s1, "niah_all_pass": all(r["jobs"]["niah"]["niah_pass"] for r in on_runs if "niah" in r["jobs"]) and len(on_runs) == 2,
                           "banners_all_ok": all(r["banner_ok"] for r in on_runs) and len(on_runs) == 2},
                "prefill_tok_s_ratio_1_over_0": sp_ratio,
                "decode_tok_s_ratio_1_over_0": dec_ratio,
                "decode_tok_s_speedup": dec_ratio,
                "ms_per_tok_ratio_1_over_0": ms_ratio,
                "sha12_equal_0_vs_1": sha_eq,
                "output_label": "unchanged" if sha_eq else "output_changing",
            }
            cells.append({
                "quant_key": quant_key,
                "model": model_path,
                "ctx": clen,
                "kv": "q8_0",
                "mode": "balanced",
                "label": HYB_Q8_LABEL,
                "abba_order": list(seq),
                "env_common": {"B70_MUSE_HYBRID_KV": "1", "B70_MUSE_HOST_EMBED": "1"},
                "runs": runs,
                "summary": summary,
                "pass": cell_pass,
            })
            all_ok = all_ok and cell_pass
            if not cell_pass:
                print(f"[abba_m1] cell {quant_key} ctx={clen} FAILED quality/banner/fault gate", flush=True)

    return {
        "kv": "q8_0",
        "mode": "balanced",
        "env_common": {"B70_MUSE_HYBRID_KV": "1", "B70_MUSE_HOST_EMBED": "1"},
        "lens": lens,
        "quants": quants,
        "cells": cells,
        "pass": bool(cells) and all_ok,
    }


# ---------------------------------------------------------------------------
# 3. fp4_niah
# ---------------------------------------------------------------------------


def run_fp4_niah_section(
    args: argparse.Namespace,
    lens: list[int],
    log_dir: Path,
) -> dict[str, Any]:
    model_map = {"UD-Q4_K_XL": args.model_q4, "UD-Q5_K_XL": args.model_q5}
    if args.fp4_quant not in model_map:
        raise ValueError(f"--fp4-quant must be one of {sorted(model_map)}")
    model_path = model_map[args.fp4_quant]
    env_tok = make_env({})
    prose_ids = probe.tokenize(args.binary, model_path, probe.PROMPTS["prose"], env_tok, effort="low")
    depths = ((0.10, "10"), (0.50, "50"), (0.90, "90"))

    rows: list[dict[str, Any]] = []
    by_len: list[dict[str, Any]] = []
    all_ok = True
    for clen in lens:
        jobs: list[tuple[str, list[int], int]] = []
        depth_meta: dict[str, tuple[int, float]] = {}
        for frac, tag_d in depths:
            pids, needle = build_niah_prompt(
                args.binary, model_path, prose_ids, clen, frac, env_tok
            )
            jname = f"niah_d{tag_d}"
            jobs.append((jname, pids, args.gen_tokens))
            depth_meta[jname] = (int(round(frac * 100)), frac)

        r = run_worker_jobs(
            tag=f"fp4_niah_{args.fp4_quant}_ctx{clen}_{args.fp4_fmt}",
            binary=args.binary,
            model=model_path,
            ctx=clen,
            kv="q8_0",
            mode="balanced",
            cards=args.cards,
            extra_env={
                "B70_MUSE_GLOBAL_KV_FP4": "1",
                "B70_MUSE_GLOBAL_KV_FP4_FMT": args.fp4_fmt,
                "B70_MUSE_HYBRID_KV": "1",
                "B70_MUSE_HOST_EMBED": "1",
            },
            jobs=jobs,
            timeout_s=args.timeout_s,
            log_dir=log_dir / "fp4_niah",
            draft=None,
        )
        fp4_banners = r["fp4_banners"]
        banner_ok = bool(fp4_banners) and all(x == args.fp4_fmt for x in fp4_banners)
        len_rows: list[dict[str, Any]] = []
        for jname, _, _ in jobs:
            depth_pct, frac = depth_meta[jname]
            j = r["jobs"].get(jname)
            niah_hit = bool(j and NEEDLE in j["reply_text"])
            row_ok = (
                r["ok"]
                and j is not None
                and niah_hit
                and banner_ok
                and not r["oom_detected"]
                and r["faults"] == 0
            )
            row = {
                "label": FP4_LABEL,
                "kv_label": FP4_LABEL,
                "kv_format": FP4_LABEL,
                "compressed_kv": True,
                "kv": "q8_0",
                "swa_kv": "f16",
                "global_kv": "fp4",
                "fp4_fmt": args.fp4_fmt,
                "mode": "balanced",
                "quant_key": args.fp4_quant,
                "model": model_path,
                "ctx": clen,
                "needle_depth_pct": depth_pct,
                "needle_depth": frac,
                "needle": NEEDLE,
                "prefill_tok_s": j["prefill_tok_s"] if j else None,
                "prefill_ms": j["prefill_ms"] if j else None,
                "decode_tok_s": j["decode_tok_s"] if j else None,
                "decode_ms": j["decode_ms"] if j else None,
                "ms_per_tok": j["decode_ms_per_tok"] if j else None,
                "decode_ms_per_tok": j["decode_ms_per_tok"] if j else None,
                "gen_tokens": j["gen_tokens"] if j else 0,
                "niah_hit": niah_hit,
                "niah_pass": niah_hit,
                "reply_preview": j["reply_preview"] if j else None,
                "raw_preview": j["raw_preview"] if j else None,
                "fp4_banners": fp4_banners,
                "banner_ok": banner_ok,
                "vram_gib": r["vram_gib"],
                "load_s": r["load_s"],
                "oom": r["oom_detected"],
                "oom_detected": r["oom_detected"],
                "faults": r["faults"],
                "journal_faults": r["journal_faults"],
                "stderr_faults": r["stderr_faults"],
                "error": r["error"],
                "log": r["log"],
                "status": "OK" if row_ok else ("OOM" if r["oom_detected"] else "FAIL"),
                "pass": row_ok,
            }
            rows.append(row)
            len_rows.append(row)
            print(
                f"[fp4_niah] {FP4_LABEL} {args.fp4_quant} ctx={clen} depth={depth_pct}%: "
                f"P={row['prefill_tok_s']} D={row['decode_tok_s']} ms/tok={row['ms_per_tok']} "
                f"niah={niah_hit} banner_ok={banner_ok} oom={row['oom']} faults={row['faults']} pass={row_ok}",
                flush=True,
            )

        hits = sum(1 for x in len_rows if x["niah_hit"])
        # Scout gate: 3/3 at <=512K, >=1 targeted retrieval at 1M (all rows still must be OOM/fault-free).
        min_hits = 1 if clen >= 1048576 else 3
        len_pass = (
            len(len_rows) == 3
            and hits >= min_hits
            and all(x["banner_ok"] and not x["oom"] and x["faults"] == 0 and x["error"] is None for x in len_rows)
        )
        by_len.append({
            "label": FP4_LABEL,
            "ctx": clen,
            "hits": hits,
            "total": len(len_rows),
            "min_hits_required": min_hits,
            "pass": len_pass,
        })
        all_ok = all_ok and len_pass

    return {
        "label": FP4_LABEL,
        "kv_label": FP4_LABEL,
        "compressed_kv": True,
        "kv": "q8_0",
        "mode": "balanced",
        "quant_key": args.fp4_quant,
        "model": model_path,
        "fp4_fmt": args.fp4_fmt,
        "env": {
            "B70_MUSE_GLOBAL_KV_FP4": "1",
            "B70_MUSE_HYBRID_KV": "1",
            "B70_MUSE_HOST_EMBED": "1",
            "B70_MUSE_GLOBAL_KV_FP4_FMT": args.fp4_fmt,
        },
        "lens": lens,
        "depths_pct": [10, 50, 90],
        "rows": rows,
        "by_len": by_len,
        "pass": bool(rows) and all_ok,
    }


# ---------------------------------------------------------------------------
# 4. fp4_quality
# ---------------------------------------------------------------------------


def run_fp4_worker_arm(
    args: argparse.Namespace,
    *,
    tag: str,
    model: str,
    ctx: int,
    jobs: list[tuple[str, list[int], int]],
    fp4_on: bool,
    draft: str | None,
    log_dir: Path,
) -> dict[str, Any]:
    r = run_worker_jobs(
        tag=tag,
        binary=args.binary,
        model=model,
        ctx=ctx,
        kv="q8_0",
        mode="balanced",
        cards=args.cards,
        extra_env={
            "B70_MUSE_GLOBAL_KV_FP4": "1" if fp4_on else "0",
            "B70_MUSE_GLOBAL_KV_FP4_FMT": args.fp4_fmt,
            "B70_MUSE_HYBRID_KV": "1",
            "B70_MUSE_HOST_EMBED": "1",
        },
        jobs=jobs,
        timeout_s=args.timeout_s,
        log_dir=log_dir,
        draft=draft,
    )
    r["label"] = FP4_LABEL if fp4_on else HYB_Q8_LABEL
    r["kv_label"] = r["label"]
    r["fp4_enabled"] = fp4_on
    if fp4_on:
        r["fp4_banner_ok"] = bool(r["fp4_banners"]) and all(x == args.fp4_fmt for x in r["fp4_banners"])
    else:
        r["fp4_banner_ok"] = True
    return r


def run_toolcall_part(args: argparse.Namespace, model: str, log_dir: Path) -> dict[str, Any]:
    env_tok = make_env({})
    jobs = [
        (name, probe.tokenize(args.binary, model, text, env_tok, effort=args.effort), 384)
        for name, _, text in bms.TOOLCALL_PROMPTS
    ]
    arm = run_fp4_worker_arm(
        args, tag=f"fp4_toolcall_{args.fp4_quant}", model=model, ctx=args.quality_ctx,
        jobs=jobs, fp4_on=True, draft=args.draft, log_dir=log_dir,
    )
    jv, sp, evaluated = 0, 0, 0
    details: dict[str, Any] = {}
    for name, kind, _ in bms.TOOLCALL_PROMPTS:
        jr = arm["jobs"].get(name)
        if jr is not None:
            reply_txt = jr["reply_text"]
            is_json, is_ok = bms.validate_toolcall_output(kind, reply_txt)
            jv += int(is_json)
            sp += int(is_ok)
            evaluated += 1
            details[name] = {
                "json_valid": is_json,
                "schema_pass": is_ok,
                "text": reply_txt[:240],
                "raw_preview": jr["raw_preview"],
            }
    total = len(bms.TOOLCALL_PROMPTS)
    tc_ok = (
        arm["ok"]
        and arm["fp4_banner_ok"]
        and evaluated == total
        and jv == total
        and sp == total
        and arm["faults"] == 0
        and not arm["oom_detected"]
    )
    return {
        "label": FP4_LABEL,
        "kv_label": FP4_LABEL,
        "json_valid": jv,
        "schema_pass": sp,
        "total": total,
        "evaluated": evaluated,
        "arm_ok": arm["ok"],
        "banner_ok": arm["fp4_banner_ok"],
        "oom": arm["oom_detected"],
        "faults": arm["faults"],
        "details": details,
        "arm": {k: v for k, v in arm.items() if k != "jobs"},
        "pass": tc_ok,
    }


def run_acceptance_part(args: argparse.Namespace, model: str, log_dir: Path) -> dict[str, Any]:
    env_tok = make_env({})
    cats = ("code", "math", "prose")
    jobs = [(k, probe.tokenize(args.binary, model, probe.PROMPTS[k], env_tok, effort=args.effort), args.acceptance_gen) for k in cats]
    arms: dict[str, Any] = {}
    for key, fp4_on in (("hyb_q8", False), ("hyb_fp4", True)):
        arm = run_fp4_worker_arm(
            args, tag=f"fp4_accept_{key}_{args.fp4_quant}", model=model, ctx=args.quality_ctx,
            jobs=jobs, fp4_on=fp4_on, draft=args.draft, log_dir=log_dir,
        )
        by_job: dict[str, Any] = {}
        for k in cats:
            jr = arm["jobs"].get(k)
            stats_rows = (jr or {}).get("df2_stats") or []
            steps = sum(s["steps"] for s in stats_rows)
            guessed = sum(s["guessed"] for s in stats_rows)
            kept = sum(s["kept"] for s in stats_rows)
            acc = round(kept / guessed, 6) if guessed > 0 else None
            tps = round((kept + steps) / steps, 6) if steps > 0 else None
            by_job[k] = {
                "steps": steps,
                "guessed": guessed,
                "kept": kept,
                "accept_rate": acc,
                "tok_per_step": tps,
                "decode_tok_s": jr["decode_tok_s"] if jr else None,
                "prefill_tok_s": jr["prefill_tok_s"] if jr else None,
            }
        acc_rates = [by_job[k]["accept_rate"] for k in cats if by_job[k]["accept_rate"] is not None]
        tps_vals = [by_job[k]["tok_per_step"] for k in cats if by_job[k]["tok_per_step"] is not None]
        tot_g = sum(by_job[k]["guessed"] for k in cats)
        tot_k = sum(by_job[k]["kept"] for k in cats)
        arm_ok = (
            arm["ok"]
            and arm["fp4_banner_ok"]
            and len(acc_rates) == 3
            and len(tps_vals) == 3
            and arm["faults"] == 0
            and not arm["oom_detected"]
        )
        arms[key] = {
            "label": arm["label"],
            "kv_label": arm["label"],
            "fp4_enabled": fp4_on,
            "arm_ok": arm_ok,
            "banner_ok": arm["fp4_banner_ok"],
            "faults": arm["faults"],
            "by_job": by_job,
            "accept_rate_mean": round(statistics.mean(acc_rates), 6) if len(acc_rates) == 3 else None,
            "accept_rate_aggregate": round(tot_k / tot_g, 6) if tot_g > 0 else None,
            "tok_per_step_mean": round(statistics.mean(tps_vals), 6) if len(tps_vals) == 3 else None,
            "decode_tok_s_mean": round(statistics.mean([by_job[k]["decode_tok_s"] for k in cats]), 3) if arm_ok else None,
            "run": {k: v for k, v in arm.items() if k != "jobs"},
        }

    q8_acc = arms["hyb_q8"]["accept_rate_mean"]
    fp4_acc = arms["hyb_fp4"]["accept_rate_mean"]
    acc_delta_pct = round((fp4_acc / q8_acc - 1.0) * 100.0, 4) if (q8_acc and fp4_acc is not None) else None
    acc_pp_delta = round((fp4_acc - q8_acc) * 100.0, 4) if (q8_acc is not None and fp4_acc is not None) else None
    tps0 = arms["hyb_q8"]["tok_per_step_mean"]
    tps1 = arms["hyb_fp4"]["tok_per_step_mean"]
    tps_delta_pct = round((tps1 / tps0 - 1.0) * 100.0, 4) if (tps0 and tps1) else None
    per_cat_delta_pct: dict[str, float | None] = {}
    for k in cats:
        a0 = arms["hyb_q8"]["by_job"][k]["accept_rate"]
        a1 = arms["hyb_fp4"]["by_job"][k]["accept_rate"]
        per_cat_delta_pct[k] = round((a1 / a0 - 1.0) * 100.0, 4) if (a0 and a1 is not None) else None

    gate_ok = (
        acc_delta_pct is not None
        and acc_delta_pct >= -float(args.acceptance_max_delta_pct)
        and arms["hyb_q8"]["arm_ok"]
        and arms["hyb_fp4"]["arm_ok"]
    )
    return {
        "ctx": args.quality_ctx,
        "mode": "balanced",
        "kv": "q8_0",
        "draft": args.draft,
        "gen_tokens": args.acceptance_gen,
        "max_allowed_accept_drop_pct": float(args.acceptance_max_delta_pct),
        "accept_rate_delta_pct": acc_delta_pct,
        "accept_rate_delta_pp": acc_pp_delta,
        "tok_per_step_delta_pct": tps_delta_pct,
        "per_category_accept_rate_delta_pct": per_cat_delta_pct,
        "arms": arms,
        "pass": gate_ok,
    }


def run_s8_smoke_part(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    """UD-Q5_K_XL --slots 8 --ctx 262144 FP4 live load + 8-slot wide smoke."""
    log_dir.mkdir(parents=True, exist_ok=True)
    model = args.model_q5
    cmd = [
        args.binary,
        "--model", model,
        "--cards", ",".join(card_list(args.cards)),
        "--ctx", str(args.smoke_ctx),
        "--kv", "q8_0",
        "--mode", "balanced",
        "--slots", "8",
        "--wide-bench", "8",
        "--gen", str(args.smoke_gen_tokens),
    ]
    env = make_env({
        "B70_MUSE_GLOBAL_KV_FP4": "1",
        "B70_MUSE_GLOBAL_KV_FP4_FMT": args.fp4_fmt,
        "B70_MUSE_HYBRID_KV": "1",
        "B70_MUSE_HOST_EMBED": "1",
        # Non-lossless wide-bench compares M=1 vs M=8 arithmetic; skip bit-parity gate exit.
        "B70_WIDE_PARITY_STEPS": "0",
    })
    stdout_path = log_dir / "s8_smoke.stdout.log"
    stderr_path = log_dir / "s8_smoke.stderr.log"
    proc_res = run_cmd_monitored(
        cmd, env, stdout_path, stderr_path, timeout_s=float(args.timeout_s), fault_poll_s=3.0
    )
    stdout_lines = log_text(stdout_path).splitlines()
    stderr_txt = log_text(stderr_path)
    parsed = bmm.parse_wide_stdout(stdout_lines)
    meta = bmm.parse_stderr_meta(stderr_txt)
    ready = parsed.get("ready") or {}

    def _int_or_none(v: Any) -> int | None:
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    obs_slots = _int_or_none(ready.get("slots"))
    if obs_slots is None:
        obs_slots = parsed.get("decode_slots") if parsed.get("decode_slots") is not None else meta.get("loaded_slots")
    obs_ctx = _int_or_none(ready.get("ctx"))
    if obs_ctx is None:
        obs_ctx = parsed.get("decode_ctx") if parsed.get("decode_ctx") is not None else meta.get("loaded_ctx")
    obs_kv = ready.get("kv") or parsed.get("decode_kv") or meta.get("loaded_kv")

    fp4_banners = RE_FP4_BANNER.findall(stderr_txt)
    m1_banners = RE_M1_BANNER.findall(stderr_txt)
    banner_ok = bool(fp4_banners) and all(x == args.fp4_fmt for x in fp4_banners)
    oom = bool(meta.get("oom_detected")) or bool(bms.RE_OOM.search(log_text(stdout_path)))
    sn, _ = stderr_faults(stderr_path)
    faults = proc_res["journal_faults"] + sn
    ok = (
        proc_res["returncode"] == 0
        and not proc_res["timed_out"]
        and not oom
        and faults == 0
        and obs_slots == 8
        and obs_ctx == args.smoke_ctx
        and banner_ok
        and parsed.get("agg_tok_s") is not None
    )
    print(
        f"[fp4_quality] S=8 smoke {FP4_LABEL} ctx={args.smoke_ctx}: rc={proc_res['returncode']} "
        f"agg_tok_s={parsed.get('agg_tok_s')} vram={meta.get('vram_gib')} oom={oom} faults={faults} pass={ok}",
        flush=True,
    )
    return {
        "label": FP4_LABEL,
        "kv_label": FP4_LABEL,
        "model": model,
        "quant_key": "UD-Q5_K_XL",
        "mode": "balanced",
        "kv": "q8_0",
        "slots": 8,
        "ctx": args.smoke_ctx,
        "gen_tokens": args.smoke_gen_tokens,
        "cmd": cmd,
        "env_overrides": {
            "B70_MUSE_GLOBAL_KV_FP4": "1",
            "B70_MUSE_HYBRID_KV": "1",
            "B70_MUSE_HOST_EMBED": "1",
            "B70_MUSE_GLOBAL_KV_FP4_FMT": args.fp4_fmt,
        },
        "returncode": proc_res["returncode"],
        "timed_out": proc_res["timed_out"],
        "wall_s": proc_res["wall_s"],
        "observed_slots": obs_slots,
        "observed_ctx": obs_ctx,
        "observed_kv": obs_kv,
        "load_s": meta.get("load_s"),
        "vram_gib": meta.get("vram_gib"),
        "prefill_agg_tok_s": parsed.get("prefill_agg_tok_s"),
        "agg_tok_s": parsed.get("agg_tok_s"),
        "slot_tok_s": parsed.get("slot_tok_s"),
        "ms_per_step": parsed.get("ms_per_step"),
        "fp4_banners": fp4_banners,
        "m1_banners": m1_banners,
        "banner_ok": banner_ok,
        "oom": oom,
        "oom_detected": oom,
        "faults": faults,
        "journal_faults": proc_res["journal_faults"],
        "stderr_faults": sn,
        "new_gpu_faults": faults,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "pass": ok,
    }


def run_fp4_quality_section(args: argparse.Namespace, log_dir: Path) -> dict[str, Any]:
    model_map = {"UD-Q4_K_XL": args.model_q4, "UD-Q5_K_XL": args.model_q5}
    model = model_map[args.fp4_quant]
    qlog = log_dir / "fp4_quality"
    tc = run_toolcall_part(args, model, qlog)
    print(
        f"[fp4_quality] toolcall: json_valid={tc['json_valid']}/{tc['total']} "
        f"schema_pass={tc['schema_pass']}/{tc['total']} pass={tc['pass']}",
        flush=True,
    )
    acc = run_acceptance_part(args, model, qlog) if args.draft else {
        "pass": False, "error": "DFlash-2 acceptance delta requires --draft",
    }
    if args.draft:
        print(
            f"[fp4_quality] DF2 accept: hyb_q8={acc['arms']['hyb_q8']['accept_rate_mean']} "
            f"fp4={acc['arms']['hyb_fp4']['accept_rate_mean']} "
            f"delta_pct={acc['accept_rate_delta_pct']}% pass={acc['pass']}",
            flush=True,
        )
    smoke = run_s8_smoke_part(args, qlog)
    ok = bool(tc["pass"] and acc.get("pass") and smoke["pass"])
    return {
        "label": FP4_LABEL,
        "quant_key": args.fp4_quant,
        "model": model,
        "toolcall": tc,
        "acceptance": acc,
        "s8_smoke": smoke,
        "pass": ok,
    }


# ---------------------------------------------------------------------------
# Markdown rendering & CLI
# ---------------------------------------------------------------------------


def _fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _esc(s: Any) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def render_md(receipt: dict[str, Any]) -> str:
    cfg = receipt["config"]
    lines = [
        "# Wave-2AO Muse Glimmer 1.5 Long-Context & FP4 KV Benchmark (Track B)",
        "",
        f"- Pass: **`{receipt['pass']}`**",
        f"- Section selection: `{cfg['section']}`",
        f"- Host / cards: `{receipt['host']}` / `--cards {cfg['cards']}`",
        f"- Binary SHA-256: `{receipt.get('binary_sha256')}`",
        f"- Total new GPU faults: **`{receipt['total_new_gpu_faults']}`** (engine log fault hits: `{receipt['total_engine_log_fault_hits']}`)",
        f"- Journal checked: `{receipt['journal_checked']}`",
        f"- Elapsed: `{_fmt(receipt.get('elapsed_s'), 1)}s`",
        f"- Scope: `golden`/`abba_m1` run on `q8_0`/`f16` KV as labeled; every FP4 row is explicitly **`{FP4_LABEL}`** (compressed KV, non-lossless, Balanced only).",
        "",
    ]
    if receipt.get("fault_abort"):
        lines += [f"**GPU FAULT ABORT (no subsequent GPU launches):** `{_esc(receipt['fault_abort'])}`", ""]
    if receipt.get("fatal_error") and not receipt.get("fault_abort"):
        lines += [f"**ERROR:** `{_esc(receipt['fatal_error'])}`", ""]

    sec = receipt["sections"]

    if "golden" in sec:
        g = sec["golden"]
        lines += [
            "## 1. Lossless `--kv f16` Golden Invariance (`B70_MUSE_GQA16_M1_FAST` 1 vs 0)",
            "",
            "| Model | Arm | Flag | Pass | DF2 parity | SHAs match golden | Faults |",
            "|---|---|---:|---|---|---|---:|",
        ]
        for r in g["runs"]:
            lines.append(
                f"| {r['quant_key']} | {r['label']} | {r['B70_MUSE_GQA16_M1_FAST']} | `{r['pass']}` | "
                f"`{r['df2_parity']}` | `{r['shas_match_expected']}` | {r['new_gpu_faults']} |"
            )
        for qk, cmp_ in g.get("comparisons", {}).items():
            lines.append(f"- `{qk}` default vs rollback SHAs identical: **`{cmp_['default_vs_rollback_shas_equal']}`** (pass=`{cmp_['pass']}`)")
        lines.append("")

    if "abba_m1" in sec:
        a = sec["abba_m1"]
        lines += [
            "## 2. `B70_MUSE_GQA16_M1_FAST` Fresh-Server ABBA (`0 -> 1 -> 1 -> 0`, `--kv q8_0`, Hybrid)",
            "",
            "| Model | Ctx | Flag | Banner ok | Prefill tok/s | Decode tok/s | ms/tok | NIAH | Faults | Pass |",
            "|---|---:|---|---|---:|---:|---:|---|---:|---|",
        ]
        for cell in a["cells"]:
            for r in cell["runs"]:
                j = (r.get("jobs") or {}).get("niah") or {}
                lines.append(
                    f"| {cell['quant_key']} | {cell['ctx']} | {r['flag']} | `{r['banner_ok']}` | "
                    f"{_fmt(j.get('prefill_tok_s'))} | {_fmt(j.get('decode_tok_s'))} | {_fmt(j.get('ms_per_tok'), 3)} | "
                    f"`{j.get('niah_pass')}` | {r.get('faults', 0)} | `{r['pass']}` |"
                )
        lines += [
            "",
            "### ABBA Summary (mean of 2 fresh servers per arm)",
            "",
            "| Model | Ctx | P 0->1 tok/s | P ratio | D 0->1 tok/s | D ratio | ms/tok 0->1 | NIAH all | Banners all | Pass |",
            "|---|---:|---|---:|---|---:|---|---|---|---|",
        ]
        for cell in a["cells"]:
            s = cell["summary"]
            s0, s1 = s["flag_0"], s["flag_1"]
            lines.append(
                f"| {cell['quant_key']} | {cell['ctx']} | {_fmt(s0['prefill_tok_s_mean'])} -> {_fmt(s1['prefill_tok_s_mean'])} | "
                f"{_fmt(s['prefill_tok_s_ratio_1_over_0'], 4)} | {_fmt(s0['decode_tok_s_mean'])} -> {_fmt(s1['decode_tok_s_mean'])} | "
                f"{_fmt(s['decode_tok_s_ratio_1_over_0'], 4)} | {_fmt(s0['ms_per_tok_mean'], 3)} -> {_fmt(s1['ms_per_tok_mean'], 3)} | "
                f"`{s0['niah_all_pass'] and s1['niah_all_pass']}` | `{s0['banners_all_ok'] and s1['banners_all_ok']}` | `{cell['pass']}` |"
            )
        lines.append("")

    if "fp4_niah" in sec:
        n = sec["fp4_niah"]
        lines += [
            f"## 3. FP4 Global KV Multi-Depth NIAH (`{FP4_LABEL}`)",
            "",
            f"Label: **`{FP4_LABEL}`** · `--kv {n['kv']}` · `--mode {n['mode']}` · `B70_MUSE_GLOBAL_KV_FP4=1` · `B70_MUSE_HYBRID_KV=1` · `B70_MUSE_HOST_EMBED=1`",
            "",
            "| Label | Model | Ctx | Depth | Prefill tok/s | Decode tok/s | ms/tok | NIAH | VRAM GiB | OOM | Faults | Status |",
            "|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|",
        ]
        for r in n["rows"]:
            lines.append(
                f"| `{r['label']}` | {r['quant_key']} | {r['ctx']} | {r['needle_depth_pct']}% | "
                f"{_fmt(r['prefill_tok_s'], 1)} | {_fmt(r['decode_tok_s'])} | {_fmt(r['ms_per_tok'], 3)} | "
                f"`{r['niah_hit']}` | {_fmt(r['vram_gib'])} | `{r['oom']}` | {r['faults']} | {r['status']} |"
            )
        lines.append("")

    if "fp4_quality" in sec:
        q = sec["fp4_quality"]
        tc = q["toolcall"]
        lines += [
            f"## 4. FP4 Quality & Multi-Slot Smoke (`{FP4_LABEL}`)",
            "",
            f"- **Toolcall:** JSON valid `{tc['json_valid']}/{tc['total']}`, schema pass `{tc['schema_pass']}/{tc['total']}`, pass=`{tc['pass']}`",
            "",
            "| Toolcase | JSON valid | Schema pass | Reply preview |",
            "|---|---|---|---|",
        ]
        for name, d in tc["details"].items():
            lines.append(f"| {name} | `{d['json_valid']}` | `{d['schema_pass']}` | `{_esc(d['text'][:100])}` |")
        acc = q.get("acceptance") or {}
        lines.append("")
        if acc.get("arms"):
            lines += [
                "### 8K Balanced DFlash-2 Acceptance vs `hyb_q8` (`<= 2%` drop gate)",
                "",
                "| Arm | Label | Accept rate (mean) | Accept rate (agg) | tok/step (mean) | Decode tok/s |",
                "|---|---|---:|---:|---:|---:|",
            ]
            for k in ("hyb_q8", "hyb_fp4"):
                ar = acc["arms"][k]
                lines.append(
                    f"| {k} | `{ar['label']}` | {_fmt(ar['accept_rate_mean'], 4)} | {_fmt(ar['accept_rate_aggregate'], 4)} | "
                    f"{_fmt(ar['tok_per_step_mean'], 4)} | {_fmt(ar['decode_tok_s_mean'])} |"
                )
            lines += [
                f"- Acceptance relative delta: **`{_fmt(acc['accept_rate_delta_pct'], 3)}%`** (`{_fmt(acc['accept_rate_delta_pp'], 3)}` pp); tok/step delta `{_fmt(acc['tok_per_step_delta_pct'], 3)}%`; gate pass=`{acc['pass']}`",
                "",
            ]
        sm = q.get("s8_smoke") or {}
        if sm:
            lines += [
                "### UD-Q5_K_XL `--slots 8 --ctx 262144` Live Load/Smoke",
                "",
                f"- Label: **`{sm.get('label')}`** · slots `{sm.get('observed_slots')}` · ctx `{sm.get('observed_ctx')}` · VRAM `{_fmt(sm.get('vram_gib'))}` GiB · agg `{_fmt(sm.get('agg_tok_s'))}` tok/s · `oom={sm.get('oom')}` · `faults={sm.get('faults')}` · pass=`{sm.get('pass')}`",
                "",
            ]

    if receipt.get("skipped_sections"):
        lines += ["## Skipped Sections", ""]
        for s in receipt["skipped_sections"]:
            lines.append(f"- SKIPPED: `{_esc(s)}`")
        lines.append("")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Wave-2AO Track B Muse long-context / FP4 KV / M=1 attention benchmark.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--section", choices=("golden", "abba_m1", "fp4_niah", "fp4_quality", "all"), default="all")
    ap.add_argument("--binary", default=DEFAULT_BINARY, help="Path to b70_engine")
    ap.add_argument("--model-q5", default=DEFAULT_Q5, help="UD-Q5_K_XL GGUF path")
    ap.add_argument("--model-q4", default=DEFAULT_Q4, help="UD-Q4_K_XL GGUF path")
    ap.add_argument("--draft", default=DEFAULT_DRAFT, help="DFlash-2 draft GGUF (empty string disables)")
    ap.add_argument("--cards", default="0", help="Cards passed as --cards")
    ap.add_argument(
        "--lens", default=None,
        help="Comma-separated context lengths. Defaults: abba_m1=131072,262144; fp4_niah=262144,524288,1048576.",
    )
    ap.add_argument("--abba-quants", default="UD-Q4_K_XL,UD-Q5_K_XL", help="Comma-separated quants for abba_m1")
    ap.add_argument("--fp4-quant", choices=("UD-Q4_K_XL", "UD-Q5_K_XL"), default="UD-Q4_K_XL",
                    help="Target quant for fp4_niah and toolcall/acceptance parts of fp4_quality")
    ap.add_argument("--fp4-fmt", choices=("f16", "e8m0"), default="f16", help="B70_MUSE_GLOBAL_KV_FP4_FMT")
    ap.add_argument("--timeout-s", type=float, default=4200.0,
                    help="Per-request / per-arm timeout seconds (4200s default covers targeted 1M prefill)")
    ap.add_argument("--gen-tokens", type=int, default=128, help="Generated tokens for NIAH/ABBA prompts")
    ap.add_argument("--effort", default="low", help="Reasoning effort for tokenization/toolcalls")
    ap.add_argument("--quality-ctx", type=int, default=8192, help="Context for toolcall and acceptance checks (8K)")
    ap.add_argument("--acceptance-gen", type=int, default=256, help="Generated tokens per acceptance job")
    ap.add_argument("--acceptance-max-delta-pct", type=float, default=2.0,
                    help="Max allowed DFlash-2 acceptance drop vs hyb_q8 in percent")
    ap.add_argument("--smoke-ctx", type=int, default=262144, help="Context for S=8 FP4 smoke (UD-Q5_K_XL)")
    ap.add_argument("--smoke-gen-tokens", type=int, default=16, help="Decode tokens per slot in S=8 wide smoke")
    ap.add_argument("--out-json", default="/tmp/bench_muse_2ao_longctx.json", help="JSON receipt output path")
    ap.add_argument("--out-md", default="/tmp/bench_muse_2ao_longctx.md", help="Markdown receipt output path")
    ap.add_argument("--log-dir", default=None, help="Log directory (default: <out-json stem>_logs)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    args.draft = args.draft or None

    try:
        card_list(args.cards)
        abba_lens = parse_csv_ints(args.lens, "--lens") if args.lens else parse_csv_ints("131072,262144", "default abba lens")
        fp4_lens = parse_csv_ints(args.lens, "--lens") if args.lens else parse_csv_ints("262144,524288,1048576", "default fp4 lens")
    except ValueError as exc:
        ap.error(str(exc))
    if args.timeout_s <= 0 or args.gen_tokens < 1 or args.acceptance_gen < 1 or args.smoke_gen_tokens < 1:
        ap.error("--timeout-s, --gen-tokens, --acceptance-gen and --smoke-gen-tokens must be positive")
    if args.quality_ctx < 1024 or args.smoke_ctx < 1024:
        ap.error("--quality-ctx and --smoke-ctx must be >= 1024")
    if args.acceptance_max_delta_pct < 0:
        ap.error("--acceptance-max-delta-pct must be >= 0")

    section = args.section
    do = {s: section in ("all", s) for s in ALL_SECTIONS}
    for s, enabled in do.items():
        if not enabled:
            msg = f"{s} (--section {section})"
            print(f"SKIPPED: {msg}", flush=True)

    if not os.path.isfile(args.binary):
        ap.error(f"--binary not found: {args.binary}")
    needed_models: list[str] = []
    if do["golden"] or do["abba_m1"] or do["fp4_quality"]:
        needed_models.extend([args.model_q5, args.model_q4])
    if do["fp4_niah"]:
        needed_models.append(args.model_q4 if args.fp4_quant == "UD-Q4_K_XL" else args.model_q5)
    for m in needed_models:
        if not os.path.isfile(m):
            ap.error(f"Model file not found: {m}")
    if args.draft and not os.path.isfile(args.draft):
        ap.error(f"--draft file not found: {args.draft}")

    def _sig_handler(signum: int, _frame: Any) -> None:
        # Avoid acquiring non-reentrant _ACTIVE_LOCK in signal context; finally block performs graceful cleanup.
        raise KeyboardInterrupt(f"received signal {signum}")

    old_handlers: dict[int, Any] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old_handlers[sig] = signal.signal(sig, _sig_handler)
        except (ValueError, OSError):
            pass

    out_json = Path(args.out_json).resolve()
    out_md = Path(args.out_md).resolve()
    log_dir = Path(args.log_dir).resolve() if args.log_dir else out_json.parent / (out_json.stem + "_logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.monotonic()
    global_cursor: str | None = None
    try:
        global_cursor = journal_cursor_safe()
        probe.check_health(global_cursor)
        wait_idle()
    except Exception as exc:
        print(f"Preflight health/journal check failed: {exc}", file=sys.stderr, flush=True)
        ap.error(f"Preflight health/journal check failed: {exc}")

    receipt: dict[str, Any] = {
        "suite": "muse_2ao_longctx_trackb",
        "wave": "2AO",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "config": {
            "section": args.section,
            "binary": args.binary,
            "model_q5": args.model_q5,
            "model_q4": args.model_q4,
            "draft": args.draft,
            "cards": args.cards,
            "lens_arg": args.lens,
            "abba_lens": abba_lens,
            "fp4_lens": fp4_lens,
            "abba_quants": args.abba_quants,
            "fp4_quant": args.fp4_quant,
            "fp4_fmt": args.fp4_fmt,
            "timeout_s": args.timeout_s,
            "gen_tokens": args.gen_tokens,
            "quality_ctx": args.quality_ctx,
            "acceptance_max_delta_pct": args.acceptance_max_delta_pct,
        },
        "fp4_quality_label": FP4_LABEL,
        "binary_sha256": bms.file_sha256_prefix(args.binary),
        "sections": {},
        "skipped_sections": [f"{s} (--section {section})" for s, en in do.items() if not en],
        "total_new_gpu_faults": 0,
        "total_new_journal_gpu_faults": 0,
        "total_engine_log_fault_hits": 0,
        "journal_checked": True,
        "aborted_on_gpu_fault": False,
        "fault_abort": None,
        "fatal_error": None,
        "elapsed_s": 0.0,
        "pass": False,
    }

    def _final_fault_totals() -> None:
        try:
            jn, jlines = journal_faults_since(global_cursor) if global_cursor else (0, [])
            receipt["total_new_journal_gpu_faults"] = jn
            if jlines:
                receipt["journal_fault_lines"] = jlines[:20]
        except Exception as exc:  # noqa: BLE001
            receipt["journal_checked"] = False
            receipt["journal_error"] = str(exc)
        receipt["total_engine_log_fault_hits"] = CAMPAIGN_STDERR_FAULTS
        receipt["total_new_gpu_faults"] = int(receipt["total_new_journal_gpu_faults"]) + CAMPAIGN_STDERR_FAULTS

    abort_campaign = False
    try:
        runners = [
            ("golden", lambda: run_golden_section(args, log_dir / "golden")),
            ("abba_m1", lambda: run_abba_m1_section(args, abba_lens, log_dir)),
            ("fp4_niah", lambda: run_fp4_niah_section(args, fp4_lens, log_dir)),
            ("fp4_quality", lambda: run_fp4_quality_section(args, log_dir)),
        ]
        for name, fn in runners:
            if not do[name] or abort_campaign:
                continue
            try:
                res = fn()
                receipt["sections"][name] = res
                _final_fault_totals()
                if not receipt.get("journal_checked", False):
                    raise GpuFaultError(f"Kernel journal delta unavailable after {name}")
                if receipt["total_new_gpu_faults"] > 0:
                    raise GpuFaultError(
                        f"Post-section GPU fault count={receipt['total_new_gpu_faults']} after {name}"
                    )
            except GpuFaultError as exc:
                abort_campaign = True
                receipt["aborted_on_gpu_fault"] = True
                receipt["fault_abort"] = str(exc)
                print(f"GPU FAULT ABORT after/in {name}: {exc}", file=sys.stderr, flush=True)
            except KeyboardInterrupt as exc:
                abort_campaign = True
                receipt["fatal_error"] = f"Interrupted: {exc}"
            except Exception as exc:  # noqa: BLE001
                import traceback
                receipt["fatal_error"] = f"{name}: {type(exc).__name__}: {exc}"
                receipt["fatal_traceback"] = traceback.format_exc()[-4000:]
                print(f"ERROR in {name}: {exc}", file=sys.stderr, flush=True)
                abort_campaign = True

            if abort_campaign:
                remaining = [n2 for n2, _ in runners if do[n2] and n2 not in receipt["sections"]]
                for rem in remaining:
                    msg = f"{rem} (suppressed after abort in {name})"
                    print(f"SKIPPED: {msg}", flush=True)
                    receipt["skipped_sections"].append(msg)
                break
    finally:
        cleanup_all_procs()
        for sig, h in old_handlers.items():
            try:
                signal.signal(sig, h)
            except (ValueError, OSError):
                pass
        _final_fault_totals()

    receipt["elapsed_s"] = round(time.monotonic() - t_all, 3)
    expected_sections = [s for s, en in do.items() if en]
    receipt["pass"] = (
        not abort_campaign
        and receipt["journal_checked"]
        and receipt["total_new_gpu_faults"] == 0
        and all(k in receipt["sections"] for k in expected_sections)
        and all(bool(receipt["sections"][k].get("pass")) for k in expected_sections)
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(render_md(receipt), encoding="utf-8")

    print(f"TOTAL_NEW_GPU_FAULTS={receipt['total_new_gpu_faults']}", flush=True)
    print(
        f"BENCH_MUSE_2AO_LONGCTX_DONE pass={receipt['pass']} faults={receipt['total_new_gpu_faults']} "
        f"elapsed_s={receipt['elapsed_s']} json={out_json} md={out_md}",
        flush=True,
    )
    return 0 if receipt["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
