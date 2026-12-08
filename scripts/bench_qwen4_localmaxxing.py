#!/usr/bin/env python3
"""bench_qwen4_localmaxxing.py — Cold 12-prompt realistic suite benchmark & LocalMaxxing
dry-run / submission harness for Qwen4-35B-A3B on Intel Arc Pro B70 (pure native b70_engine).

Zero external dependencies (Python 3 stdlib only).
Security: API key is loaded ONLY at runtime from LMX_API_KEY, ~/.config/localmaxxing/config.json,
or ~/.config/localmaxxing/api_key and is NEVER printed, logged, or written to disk.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shlex
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITE_PATH = REPO_ROOT / "repro" / "gemma4-26b-a4b-q8-b70" / "realistic-suite-v1.json"

API_URL = "https://www.localmaxxing.com/api/speed-tests"
API_DRY_RUN_URL = f"{API_URL}/dry-run"
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "localmaxxing" / "config.json"
DEFAULT_KEY_PATH = Path.home() / ".config" / "localmaxxing" / "api_key"

DEFAULT_HF_ID = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_MODEL_REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"
DEFAULT_QUANTIZATION = "UD-Q4_K_XL"
DEFAULT_MODEL_FILE = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"

PRIMARY_METRIC = "median_of_prompt_class_medians_tok_s_1_100_intervals_after_ttft"
PROMOTION_OUTPUT_TOKENS = 512
MIN_PROMOTION_PROMPT_CLASSES = 5

PROMOTION_PROMPT_CLASSES: dict[str, str] = {
    "incident-retrospective": "operations",
    "code-review": "code",
    "customer-email": "prose",
    "sql-debugging": "code",
    "release-plan": "operations",
    "benchmark-analysis": "analysis",
    "architecture-tradeoff": "analysis",
    "bug-report-synthesis": "operations",
    "technical-guide": "documentation",
    "risk-register": "structured-writing",
    "performance-hypotheses": "analysis",
    "decision-memo": "prose",
}

API_KV_CACHE_DTYPES = frozenset({"q8_0", "q4_0", "fp8", "fp16", "auto"})
API_ATTENTION_BACKENDS = frozenset({"flash_attn", "xformers", "sdpa", "triton"})
API_STRING_LIMITS: dict[str, int] = {
    "hfId": 256,
    "modelRevision": 128,
    "engineName": 64,
    "engineVersion": 512,
    "quantization": 64,
    "backend": 64,
    "notes": 2000,
}


def load_localmaxxing_api_key(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    key_path: Path = DEFAULT_KEY_PATH,
) -> str | None:
    """Load LocalMaxxing API key strictly at runtime without ever printing or logging it."""
    env_key = os.environ.get("LMX_API_KEY", "").strip()
    if env_key:
        return env_key
    if config_path.is_file():
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                for field in ("apiKey", "api_key", "token", "key"):
                    val = cfg.get(field)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
        except (OSError, json.JSONDecodeError):
            pass
    if key_path.is_file():
        try:
            raw = key_path.read_text(encoding="utf-8").strip()
            if raw:
                return raw
        except OSError:
            pass
    return None


def _git_short_rev() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=10", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def detect_host_hardware(gpu_count: int) -> dict[str, Any]:
    cpu = "Intel/AMD x86_64"
    ram_gb = 64
    os_name = platform.platform()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gb = max(1, int(round(kb / (1024 * 1024))))
                break
    except OSError:
        pass
    try:
        os_rel = Path("/etc/os-release").read_text(encoding="utf-8")
        for line in os_rel.splitlines():
            if line.startswith("PRETTY_NAME="):
                os_name = line.split("=", 1)[1].strip().strip('"')
                break
    except OSError:
        pass
    return {
        "hwClass": "DISCRETE_GPU",
        "gpuName": "Intel Arc Pro B70",
        "gpuCount": max(1, int(gpu_count)),
        "vramGb": 32,
        "cpu": cpu,
        "ramGb": ram_gb,
        "os": os_name,
    }


def load_realistic_suite(path: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        meta: dict[str, Any] = {"suite_id": path.stem, "version": 1}
        prompts = raw
    else:
        meta = {k: v for k, v in raw.items() if k != "prompts"}
        prompts = raw["prompts"]
    out: list[dict[str, str]] = []
    for idx, item in enumerate(prompts):
        if isinstance(item, dict):
            pid = str(item.get("id") or f"prompt-{idx:02d}")
            ptxt = str(item["prompt"])
            pcls = str(item.get("prompt_class") or PROMOTION_PROMPT_CLASSES.get(pid) or "unclassified")
        else:
            pid = f"prompt-{idx:02d}"
            ptxt = str(item)
            pcls = PROMOTION_PROMPT_CLASSES.get(pid, "unclassified")
        out.append({"id": pid, "prompt": ptxt, "prompt_class": pcls})
    return meta, out


def event_window_interval_rate(offsets: list[float], event_count: int = 100) -> float | None:
    """Compute conventional inter-token interval rate over (event_count - 1) intervals after TTFT."""
    if event_count <= 1 or len(offsets) < event_count:
        return None
    duration = offsets[event_count - 1] - offsets[0]
    if duration <= 0.0:
        return None
    return (event_count - 1) / duration


def compute_class_balanced_metric(
    rows: list[dict[str, Any]],
    value_key: str = "tok_s_1_100_intervals_after_ttft",
) -> dict[str, Any]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        pcls = row.get("prompt_class")
        val = row.get(value_key)
        if isinstance(pcls, str) and pcls and pcls != "unclassified" and isinstance(val, (int, float)):
            grouped.setdefault(pcls, []).append(float(val))
    class_medians = {
        cls: statistics.median(vals)
        for cls, vals in sorted(grouped.items())
    }
    vals_list = list(class_medians.values())
    return {
        "aggregation": "median-of-prompt-class-medians",
        "count": len(vals_list),
        "median": statistics.median(vals_list) if vals_list else None,
        "mean": statistics.fmean(vals_list) if vals_list else None,
        "min": min(vals_list) if vals_list else None,
        "max": max(vals_list) if vals_list else None,
        "class_medians": class_medians,
        "class_prompt_counts": {cls: len(grouped[cls]) for cls in class_medians},
    }


def _safe_request_id(val: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.:-]+", "-", val).strip("-")[:180]


def probe_server_health(base_url: str, timeout: float = 10.0) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, dict):
                    return data
    except Exception:
        pass
    return {}


def probe_server_model_id(base_url: str, timeout: float = 10.0) -> str | None:
    url = f"{base_url.rstrip('/')}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                items = data.get("data") if isinstance(data, dict) else None
                if isinstance(items, list) and items and isinstance(items[0], dict):
                    mid = items[0].get("id")
                    if isinstance(mid, str) and mid:
                        return mid
    except Exception:
        pass
    return None


def post_stream_prompt(
    *,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: int,
    api_mode: str = "chat",
    enable_thinking: bool = False,
    system_prompt: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if api_mode == "chat":
        endpoint = "chat/completions"
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})
        payload["messages"] = msgs
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    else:
        endpoint = "completions"
        payload["prompt"] = prompt

    headers = {"Content-Type": "application/json"}
    if request_id:
        headers["X-Request-Id"] = request_id

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    started = time.perf_counter()
    first_at: float | None = None
    first_reasoning_s: float | None = None
    visible_offsets_s: list[float] = []
    done_s: float | None = None
    chunk_offsets: list[float] = []
    text_parts: list[str] = []
    finish_reasons: list[str] = []
    usage: dict[str, Any] = {}
    stream_done_received = False
    stream_error_received = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                done_s = time.perf_counter() - started
                stream_done_received = raw.endswith(b"\n")
                break
            ev = json.loads(body)
            if ev.get("error") is not None:
                # A successful HTTP status may already have been sent. Keep
                # the partial timings without retaining the server error text.
                stream_error_received = True
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            for choice in ev.get("choices") or []:
                fr = choice.get("finish_reason")
                if isinstance(fr, str):
                    finish_reasons.append(fr)
                reasoning = ""
                visible = ""
                if api_mode == "chat":
                    delta = choice.get("delta") or {}
                    # The closing think marker can leave both fragments in one delta.
                    # Preserve the full text without counting that delta twice for timing.
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    visible = delta.get("content") or ""
                    piece = reasoning + visible
                else:
                    piece = choice.get("text") or ""
                if piece:
                    now = time.perf_counter()
                    if first_at is None:
                        first_at = now
                    text_parts.append(piece)
                    offset = now - started
                    chunk_offsets.append(offset)
                    if first_reasoning_s is None and reasoning.strip():
                        first_reasoning_s = offset
                    if visible.strip():
                        visible_offsets_s.append(offset)

    ended = time.perf_counter()
    full_text = "".join(text_parts)
    elapsed_s = max(1e-9, ended - started)
    ttft_s = None if first_at is None else (first_at - started)
    post_ttft_s = None if first_at is None else max(1e-9, ended - first_at)

    reported_completion = usage.get("completion_tokens")
    reported_prompt = usage.get("prompt_tokens")
    has_completion = type(reported_completion) is int and reported_completion >= 0
    has_prompt = type(reported_prompt) is int and reported_prompt > 0
    comp_toks = reported_completion if has_completion else len(chunk_offsets)
    prompt_toks = reported_prompt if has_prompt else max(1, len(prompt.split()))

    ptd = usage.get("prompt_tokens_details")
    cached = ptd.get("cached_tokens") if isinstance(ptd, dict) else None
    if type(cached) is not int or cached < 0:
        cached = None

    tok_s_wall = (comp_toks / elapsed_s) if comp_toks > 0 else None
    tok_s_after_ttft = (comp_toks / post_ttft_s) if (comp_toks > 0 and post_ttft_s) else None

    # These are client-side SSE delivery times, not token-commit timestamps.
    visible_gaps_ms = sorted(
        (b - a) * 1000.0 for a, b in zip(visible_offsets_s, visible_offsets_s[1:])
    )

    def visible_gap_percentile(percent: int) -> float | None:
        # Nearest rank; one visible event does not yield a gap observation.
        n = len(visible_gaps_ms)
        return visible_gaps_ms[(percent * n + 99) // 100 - 1] if n else None

    return {
        "elapsed_s": elapsed_s,
        "sse_done_s": done_s,
        "chat_delivery": {
            "first_reasoning_s": first_reasoning_s,
            "first_visible_content_s": visible_offsets_s[0] if visible_offsets_s else None,
            "last_visible_content_s": visible_offsets_s[-1] if visible_offsets_s else None,
            "visible_content_events": len(visible_offsets_s),
            "visible_gap_p95_ms": visible_gap_percentile(95),
            "visible_gap_p99_ms": visible_gap_percentile(99),
        } if api_mode == "chat" else None,
        "ttft_s": ttft_s,
        "post_ttft_s": post_ttft_s,
        "chunk_count": len(chunk_offsets),
        "chunk_offsets_s": chunk_offsets,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "cached_tokens": cached,
        "usage_reported": has_completion and has_prompt and cached is not None,
        "finish_reasons": finish_reasons,
        "stream_done_received": stream_done_received,
        "stream_error_received": stream_error_received,
        "tok_s_wall_full": tok_s_wall,
        "tok_s_after_ttft_full": tok_s_after_ttft,
        "output_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "text_preview": full_text[:240],
    }


def evaluate_promotion_gate(
    *,
    rows: list[dict[str, Any]],
    suite_prompt_count: int,
    max_tokens: int,
    metric_tokens: int,
) -> dict[str, Any]:
    failures: list[str] = []
    if len(rows) != suite_prompt_count:
        failures.append("fixed_suite_incomplete")
    if suite_prompt_count < 12:
        failures.append("fixed_suite_has_fewer_than_12_prompts")
    if max_tokens != PROMOTION_OUTPUT_TOKENS:
        failures.append("max_tokens_must_equal_512")
    if metric_tokens != 100:
        failures.append("metric_window_must_equal_100_events")

    prompt_hashes = [r.get("prompt_sha256") for r in rows]
    if len(set(prompt_hashes)) != len(prompt_hashes):
        failures.append("duplicate_prompts_detected")

    if not rows or any(r.get("stream_done_received") is not True for r in rows):
        failures.append("missing_stream_done_marker")
    if not rows or any(r.get("stream_error_received") is not False for r in rows):
        failures.append("stream_error_or_unrecorded_error_status")
    if not rows or any(r.get("finish_reasons") not in (["length"], ["stop"]) for r in rows):
        failures.append("missing_or_unexpected_finish_reason")

    # Older saved results cannot distinguish server usage from diagnostic estimates.
    if not rows or any(r.get("usage_reported") is not True for r in rows):
        failures.append("missing_server_reported_usage")
    cached_vals = [r.get("cached_tokens") for r in rows]
    cached_tokens_all_zero = bool(rows) and all(type(v) is int and v == 0 for v in cached_vals)
    if not cached_tokens_all_zero:
        failures.append("nonzero_or_missing_cached_tokens")

    comp_counts = [r.get("completion_tokens") for r in rows]
    if not rows or any(not isinstance(v, int) or v < metric_tokens for v in comp_counts):
        failures.append("every_completion_must_cover_100_event_metric")

    interval_vals = [r.get("tok_s_1_100_intervals_after_ttft") for r in rows]
    if not rows or any(not isinstance(v, (int, float)) or v <= 0 for v in interval_vals):
        failures.append("missing_1_100_interval_rates")

    classes = {
        r.get("prompt_class")
        for r in rows
        if isinstance(r.get("prompt_class"), str) and r.get("prompt_class") not in ("", "unclassified")
    }
    if len(classes) < MIN_PROMOTION_PROMPT_CLASSES:
        failures.append("fixed_suite_lacks_varied_prompt_classes")

    return {
        "passed": len(failures) == 0,
        "promotion_failures": failures,
        "suite_prompt_count": suite_prompt_count,
        "completed_prompt_count": len(rows),
        "prompt_classes": sorted(classes),
        "cached_tokens_all_zero": cached_tokens_all_zero,
    }


def _normalize_api_kv_dtype(kv: str) -> str:
    low = kv.strip().lower()
    if low in ("q8", "q8_0", "balanced"):
        return "q8_0"
    if low in ("q4", "q4_0"):
        return "q4_0"
    if low in ("fp8", "f8"):
        return "fp8"
    if low in ("f16", "fp16", "lossless"):
        return "fp16"
    return "auto"


def build_localmaxxing_submission_item(
    *,
    result: dict[str, Any],
    hf_id: str = DEFAULT_HF_ID,
    model_revision: str = DEFAULT_MODEL_REVISION,
    quantization: str = DEFAULT_QUANTIZATION,
    cards: list[int],
    model_file: str = DEFAULT_MODEL_FILE,
    kv: str = "f16",
    ctx: int = 8192,
    mtp: int = 0,
    mtp_adaptive: bool = False,
    slots: int = 1,
    engine_version: str = "",
    engine_commit: str = "",
    notes: str = "",
    benchmark_json_rel: str = "",
) -> dict[str, Any]:
    rows = result["rows"]
    gate = result["realistic_final_gate"]
    cb = result["summary"]["class_balanced_tok_s_1_100_intervals_after_ttft"]
    wall_stats = result["summary"]["tok_s_wall_full"]
    ttft_stats = result["summary"]["ttft_ms"]

    prompt_counts = [int(r["prompt_tokens"]) for r in rows]
    output_counts = [int(r["completion_tokens"]) for r in rows]
    cached_counts = [r.get("cached_tokens") for r in rows]
    prompt_hashes = [str(r["prompt_sha256"]) for r in rows]
    output_hashes = [str(r["output_sha256"]) for r in rows]

    median_prompt = int(statistics.median(prompt_counts)) if prompt_counts else 0
    median_output = int(statistics.median(output_counts)) if output_counts else 0
    tok_s_out = float(cb["median"] or 0.0)
    tok_s_total = float(wall_stats["median"] or tok_s_out)
    ttft_ms = float(ttft_stats["median"] or 0.0)

    tp = max(1, len(cards))
    commit = engine_commit or _git_short_rev()
    kv_api = _normalize_api_kv_dtype(kv)
    kv_cli = "q8" if kv_api == "q8_0" else "f16"
    mtp_tag = f"mtp{mtp}" + ("-adaptive" if mtp_adaptive else "")
    date_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    label = (
        f"qwen4-35b-a3b-{quantization.lower().replace('_', '')}"
        f"-ownrt-tp{tp}-{mtp_tag}-kv{kv_cli}-c{ctx}-realistic-{date_tag}"
    )

    eng_ver = engine_version.strip() or (
        f"Arcane v1.0-universal ({commit}); "
        f"pure native Xe2 SYCL/ESIMD/XMX + native tokenizer (GGUF/HF/tiktoken); "
        f"TP={tp}, kv={kv_api}, mtp={mtp}{' (adaptive)' if mtp_adaptive else ''}, slots={slots}"
    )
    eng_ver = eng_ver[: API_STRING_LIMITS["engineVersion"]]

    cards_csv = ",".join(str(c) for c in cards)
    cmd_parts = [
        "b70_engine",
        f"--model {shlex.quote(model_file)}",
        f"--cards {cards_csv}" if tp > 1 else f"--card {cards[0]}",
        f"--ctx {ctx}",
        f"--kv {kv_cli}",
        f"--mtp {mtp}",
    ]
    if mtp_adaptive:
        cmd_parts.append("--mtp-adaptive")
    if slots > 1:
        cmd_parts.append(f"--slots {slots}")
    cmd_parts.append("--serve")
    command_snippet = " ".join(cmd_parts)

    default_notes = (
        f"Qwen4-35B-A3B ({quantization}) on {tp}x Intel Arc Pro B70 via pure native "
        f"own-xpu-runtime b70_engine (zero llama.cpp, native GGUF tokenizer). "
        f"Cold 12-prompt/6-class realistic suite, max_tokens=512, cached_tokens=0, "
        f"primary metric {PRIMARY_METRIC}={tok_s_out:.2f} tok/s (99 intervals over tokens 1-100)."
        if gate["passed"] else "Diagnostic result only: LocalMaxxing promotion requirements were not met."
    )
    final_notes = (notes.strip() or default_notes)[: API_STRING_LIMITS["notes"]]

    engine_flags: dict[str, Any] = {
        "commandSnippet": command_snippet,
        "kvCacheDtype": kv_api.upper(),
        "apiKvCacheDtype": kv_api,
        "attentionBackend": "b70_engine Xe2 QSA + GDN",
        "apiAttentionBackend": "flash_attn",
        "flashAttn": True,
        "gpuLayers": 99,
        "concurrency": max(1, int(slots)),
        "maxRunningSeqs": max(1, int(slots)),
        "tensorParallel": tp,
        "prefixCaching": False,
        "historyAccelerated": False,
        "responseReuse": False,
        "specDecoding": bool(mtp > 0),
        "mtpEnabled": bool(mtp > 0),
        "specMethod": "MTP" if mtp > 0 else None,
        "specNumTokens": int(mtp) if mtp > 0 else None,
        "mtpAdaptive": bool(mtp_adaptive),
        "targetModelVerifiedAcceptedTokens": True,
        "temperature": 0,
        "topP": 1.0,
        "primaryMetricName": PRIMARY_METRIC,
        "primaryMetricAccounting": "inter-token-intervals",
        "primaryMetricAggregation": "median-of-prompt-class-medians",
        "metricWindowGeneratedTokens": 100,
        "metricWindowIntervals": 99,
        "tokenTimingSource": "openai_stream_content_or_reasoning_delta",
        "realisticSuiteId": str(result.get("suite_id") or "gemma4-26b-a4b-q8-b70-realistic-v1"),
        "realisticSuiteGatePassed": bool(gate["passed"]),
        "realisticSuiteCachedTokensAllZero": bool(gate["cached_tokens_all_zero"]),
        "realisticSuiteCachedTokens": cached_counts,
        "realisticPromptTokenCounts": prompt_counts,
        "realisticOutputTokenCounts": output_counts,
        "promptSha256": prompt_hashes,
        "outputSha256": output_hashes,
        "benchmarkJson": benchmark_json_rel or None,
        "githubResultPacket": "https://github.com/steveseguin/b70-optimization-lab",
    }

    payload: dict[str, Any] = {
        "hfId": hf_id,
        "modelRevision": model_revision,
        "engineName": "custom",
        "engineVersion": eng_ver,
        "engineRepository": "https://github.com/steveseguin/b70-optimization-lab",
        "engineCommit": commit,
        "backend": "xpu",
        "quantization": quantization,
        "hardware": result.get("hardware") or detect_host_hardware(tp),
        "contextLength": int(ctx),
        "batchSize": 1,
        "promptTokens": median_prompt,
        "outputTokens": median_output,
        "tokSOut": tok_s_out,
        "tokSTotal": tok_s_total,
        "ttftMs": ttft_ms,
        "notes": final_notes,
        "engineFlags": engine_flags,
    }
    return {"label": label, "payload": payload}


def project_api_engine_flags(engine_flags: dict[str, Any]) -> dict[str, Any]:
    """Project rich local engineFlags into the exact LocalMaxxing API engineFlags schema."""
    api_kv = _normalize_api_kv_dtype(
        str(engine_flags.get("apiKvCacheDtype") or engine_flags.get("kvCacheDtype") or "fp16")
    )
    api_attn = str(engine_flags.get("apiAttentionBackend") or "flash_attn")
    extra_obj = {
        "benchmarkJson": engine_flags.get("benchmarkJson"),
        "realisticSuiteGatePassed": engine_flags.get("realisticSuiteGatePassed"),
        "realisticSuiteCachedTokensAllZero": engine_flags.get("realisticSuiteCachedTokensAllZero"),
        "primaryMetricName": engine_flags.get("primaryMetricName"),
        "primaryMetricAccounting": engine_flags.get("primaryMetricAccounting"),
        "primaryMetricAggregation": engine_flags.get("primaryMetricAggregation"),
        "metricWindowGeneratedTokens": engine_flags.get("metricWindowGeneratedTokens"),
        "metricWindowIntervals": engine_flags.get("metricWindowIntervals"),
        "tokenTimingSource": engine_flags.get("tokenTimingSource"),
        "githubResultPacket": engine_flags.get("githubResultPacket"),
        "specMethod": engine_flags.get("specMethod"),
        "specNumTokens": engine_flags.get("specNumTokens"),
        "mtpEnabled": engine_flags.get("mtpEnabled"),
        "mtpAdaptive": engine_flags.get("mtpAdaptive"),
        "targetModelVerifiedAcceptedTokens": engine_flags.get("targetModelVerifiedAcceptedTokens"),
        "kvCacheDtypeActual": engine_flags.get("kvCacheDtype"),
        "attentionBackendActual": engine_flags.get("attentionBackend"),
        "requestPolicy": "cache_prompt=false; no prefix/KV/history/response reuse",
    }
    extra_text = json.dumps({k: v for k, v in extra_obj.items() if v is not None}, sort_keys=True)
    if len(extra_text) > 1000:
        extra_text = extra_text[:997] + "..."

    api_flags: dict[str, Any] = {
        "commandSnippet": str(engine_flags.get("commandSnippet") or ""),
        "kvCacheDtype": api_kv,
        "flashAttn": bool(engine_flags.get("flashAttn", True)),
        "attentionBackend": api_attn,
        "concurrency": int(engine_flags.get("concurrency") or 1),
        "prefixCaching": bool(engine_flags.get("prefixCaching", False)),
        "specDecoding": bool(engine_flags.get("specDecoding", False) or engine_flags.get("mtpEnabled", False)),
        "mtpEnabled": bool(engine_flags.get("mtpEnabled", False)),
        "gpuLayers": int(engine_flags.get("gpuLayers", 99)),
        "temperature": float(engine_flags.get("temperature") or 0.0),
        "topP": float(engine_flags.get("topP") or 1.0),
        "extraFlags": extra_text,
    }
    if engine_flags.get("tensorParallel") is not None:
        api_flags["tensorParallel"] = int(engine_flags["tensorParallel"])
    if engine_flags.get("maxRunningSeqs") is not None:
        api_flags["maxRunningSeqs"] = int(engine_flags["maxRunningSeqs"])
    if engine_flags.get("specNumTokens") is not None:
        api_flags["specNumTokens"] = int(engine_flags["specNumTokens"])
    if engine_flags.get("specMethod"):
        api_flags["specMethod"] = str(engine_flags["specMethod"])
    return api_flags


def project_api_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the exact JSON payload body posted to LocalMaxxing /api/speed-tests[/dry-run]."""
    out = dict(payload)
    ef = out.get("engineFlags")
    if isinstance(ef, dict):
        out["engineFlags"] = project_api_engine_flags(ef)
    return out


def validate_localmaxxing_payload(item: dict[str, Any]) -> list[str]:
    """Strict offline validator matching LocalMaxxing API constraints and lab promotion rules."""
    problems: list[str] = []
    if not isinstance(item, dict):
        return ["submission item must be a JSON object"]
    label = str(item.get("label") or "")
    if not label:
        problems.append("missing non-empty label")
    payload = item.get("payload")
    if not isinstance(payload, dict):
        return ["missing payload object"]
    engine = payload.get("engineFlags")
    if not isinstance(engine, dict):
        return ["missing payload.engineFlags object"]

    # String length limits
    for key, limit in API_STRING_LIMITS.items():
        val = payload.get(key)
        if key in ("hfId", "engineName", "engineVersion", "quantization", "backend") and not val:
            problems.append(f"missing required string field '{key}'")
        elif val is not None and len(str(val)) > limit:
            problems.append(f"{key} exceeds LocalMaxxing API limit of {limit} chars")

    # Numeric sanity
    for num_key in ("tokSOut", "contextLength", "batchSize", "promptTokens", "outputTokens"):
        val = payload.get(num_key)
        if not isinstance(val, (int, float)) or val <= 0:
            problems.append(f"{num_key} must be > 0")
    ttft = payload.get("ttftMs")
    if not isinstance(ttft, (int, float)) or ttft < 0:
        problems.append("ttftMs must be >= 0")

    # Hardware schema
    hw = payload.get("hardware")
    if not isinstance(hw, dict):
        problems.append("missing hardware object")
    else:
        if hw.get("hwClass") != "DISCRETE_GPU":
            problems.append("hardware.hwClass must be DISCRETE_GPU")
        if not hw.get("gpuName"):
            problems.append("hardware.gpuName must be non-empty")
        if not isinstance(hw.get("gpuCount"), int) or hw["gpuCount"] < 1:
            problems.append("hardware.gpuCount must be integer >= 1")

    # Realistic fresh-response policy checks
    if engine.get("realisticSuiteGatePassed") is not True:
        problems.append("realisticSuiteGatePassed must be True")
    if engine.get("realisticSuiteCachedTokensAllZero") is not True:
        problems.append("realisticSuiteCachedTokensAllZero must be True")
    if engine.get("primaryMetricName") != PRIMARY_METRIC:
        problems.append(f"primaryMetricName must be {PRIMARY_METRIC}")
    if engine.get("primaryMetricAccounting") != "inter-token-intervals":
        problems.append("primaryMetricAccounting must be inter-token-intervals")
    if engine.get("primaryMetricAggregation") != "median-of-prompt-class-medians":
        problems.append("primaryMetricAggregation must be median-of-prompt-class-medians")
    if engine.get("metricWindowGeneratedTokens") != 100:
        problems.append("metricWindowGeneratedTokens must be 100")
    if engine.get("metricWindowIntervals") != 99:
        problems.append("metricWindowIntervals must be 99")
    if engine.get("prefixCaching") is not False:
        problems.append("prefixCaching must be False")
    if engine.get("historyAccelerated") is True or engine.get("responseReuse") is True:
        problems.append("historyAccelerated/responseReuse must be False")

    # Suite counts & medians
    for top_k, list_k in (
        ("promptTokens", "realisticPromptTokenCounts"),
        ("outputTokens", "realisticOutputTokenCounts"),
    ):
        counts = engine.get(list_k)
        if not isinstance(counts, list) or len(counts) < 12:
            problems.append(f"{list_k} must have >= 12 entries")
        else:
            expected_med = int(statistics.median(int(x) for x in counts))
            if int(payload.get(top_k, -1)) != expected_med:
                problems.append(f"{top_k} ({payload.get(top_k)}) must equal integer median ({expected_med})")

    for hash_k in ("promptSha256", "outputSha256"):
        hashes = engine.get(hash_k)
        if not isinstance(hashes, list) or len(hashes) < 12:
            problems.append(f"{hash_k} must have >= 12 SHA-256 digests")

    # Projected API engineFlags checks
    projected = project_api_engine_flags(engine)
    if projected.get("kvCacheDtype") not in API_KV_CACHE_DTYPES:
        problems.append(f"projected kvCacheDtype {projected.get('kvCacheDtype')!r} not in {sorted(API_KV_CACHE_DTYPES)}")
    if projected.get("attentionBackend") not in API_ATTENTION_BACKENDS:
        problems.append(
            f"projected attentionBackend {projected.get('attentionBackend')!r} not in {sorted(API_ATTENTION_BACKENDS)}"
        )
    if len(str(projected.get("extraFlags") or "")) > 1000:
        problems.append("projected extraFlags exceeds 1000-char API cap")

    return problems


def post_to_localmaxxing(
    *,
    api_key: str,
    payload: dict[str, Any],
    dry_run_endpoint: bool = True,
) -> tuple[int, str]:
    url = API_DRY_RUN_URL if dry_run_endpoint else API_URL
    body = json.dumps(project_api_payload(payload)).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "curl/8.5.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def run_benchmark_suite(
    *,
    base_url: str,
    model: str,
    suite_path: Path,
    max_tokens: int,
    metric_tokens: int,
    api_mode: str,
    enable_thinking: bool,
    timeout: int,
    cards: list[int],
) -> dict[str, Any]:
    suite_meta, prompts = load_realistic_suite(suite_path)
    suite_id = str(suite_meta.get("suite_id") or suite_path.stem)
    system_prompt = suite_meta.get("system_prompt")
    if system_prompt is not None and not isinstance(system_prompt, str):
        system_prompt = None

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(prompts):
        req_id = _safe_request_id(f"q4-lmx-{suite_id}-{idx:02d}-{item['id']}")
        row = post_stream_prompt(
            base_url=base_url,
            model=model,
            prompt=item["prompt"],
            max_tokens=max_tokens,
            timeout=timeout,
            api_mode=api_mode,
            enable_thinking=enable_thinking,
            system_prompt=system_prompt,
            request_id=req_id,
        )
        row["prompt_index"] = idx
        row["prompt_id"] = item["id"]
        row["prompt_class"] = item["prompt_class"]
        row["prompt_sha256"] = hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest()
        row["tok_s_1_100_intervals_after_ttft"] = event_window_interval_rate(
            row["chunk_offsets_s"], metric_tokens
        )
        rows.append(row)
        rate_s = (
            f"{row['tok_s_1_100_intervals_after_ttft']:.2f} tok/s"
            if row["tok_s_1_100_intervals_after_ttft"] is not None
            else "N/A"
        )
        ttft_ms = (row["ttft_s"] * 1000.0) if row["ttft_s"] is not None else 0.0
        print(
            f"  [{idx + 1:2d}/{len(prompts)}] {item['id']:<24} ({item['prompt_class']:<18}) "
            f"in={row['prompt_tokens']:>3}t out={row['completion_tokens']:>3}t "
            f"cached={row['cached_tokens']} ttft={ttft_ms:6.1f}ms 1-100={rate_s}",
            file=sys.stderr,
            flush=True,
        )

    gate = evaluate_promotion_gate(
        rows=rows,
        suite_prompt_count=len(prompts),
        max_tokens=max_tokens,
        metric_tokens=metric_tokens,
    )
    cb_stats = compute_class_balanced_metric(rows, "tok_s_1_100_intervals_after_ttft")
    wall_vals = [float(r["tok_s_wall_full"]) for r in rows if isinstance(r.get("tok_s_wall_full"), (int, float))]
    ttft_vals = [float(r["ttft_s"]) * 1000.0 for r in rows if isinstance(r.get("ttft_s"), (int, float))]
    interval_vals = [
        float(r["tok_s_1_100_intervals_after_ttft"])
        for r in rows
        if isinstance(r.get("tok_s_1_100_intervals_after_ttft"), (int, float))
    ]

    visible_vals = [
        row["chat_delivery"]["first_visible_content_s"] * 1000.0
        for row in rows
        if row["chat_delivery"] is not None
        and row["chat_delivery"]["first_visible_content_s"] is not None
    ]

    return {
        "suite_id": suite_id,
        "suite_version": suite_meta.get("version", 1),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_url": base_url,
        "model": model,
        "api_mode": api_mode,
        "max_tokens": max_tokens,
        "metric_tokens": metric_tokens,
        "hardware": detect_host_hardware(len(cards)),
        "realistic_final_gate": gate,
        "summary": {
            "chat_first_visible_content_ms": {
                "count": len(visible_vals),
                "missing": len(rows) - len(visible_vals),
                "median": statistics.median(visible_vals) if visible_vals else None,
            } if api_mode == "chat" else None,
            "class_balanced_tok_s_1_100_intervals_after_ttft": cb_stats,
            "tok_s_1_100_intervals_after_ttft": {
                "count": len(interval_vals),
                "median": statistics.median(interval_vals) if interval_vals else None,
                "mean": statistics.fmean(interval_vals) if interval_vals else None,
            },
            "tok_s_wall_full": {
                "count": len(wall_vals),
                "median": statistics.median(wall_vals) if wall_vals else None,
                "mean": statistics.fmean(wall_vals) if wall_vals else None,
            },
            "ttft_ms": {
                "count": len(ttft_vals),
                "median": statistics.median(ttft_vals) if ttft_vals else None,
                "mean": statistics.fmean(ttft_vals) if ttft_vals else None,
            },
        },
        "rows": rows,
    }


def _parse_cards_csv(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip() != ""]
    return vals if vals else [0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Qwen4-35B-A3B LocalMaxxing realistic 12-prompt benchmark & dry-run/submit harness"
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:8001", help="OpenAI server base URL")
    ap.add_argument("--model", default="", help="Model id for API calls (auto-detected from /v1/models if omitted)")
    ap.add_argument("--hf-id", default=DEFAULT_HF_ID, help=f"HuggingFace model ID (default: {DEFAULT_HF_ID})")
    ap.add_argument("--model-revision", default=None, help="HuggingFace revision commit (required for non-default model variants)")
    ap.add_argument("--model-file", default=None, help="Model filename used in the recorded launch command; use the first shard for split GGUFs (required for non-default model variants)")
    ap.add_argument("--quantization", default=DEFAULT_QUANTIZATION, help=f"Quantization label (default: {DEFAULT_QUANTIZATION})")
    ap.add_argument("--cards", default="0", help="Comma-separated B70 card indices (e.g. 0 or 0,1 or 0,1,2,3)")
    ap.add_argument("--mtp", type=int, default=None, help="MTP draft depth 0..7 (auto-detected from /health if omitted)")
    ap.add_argument("--mtp-adaptive", action="store_true", help="Record adaptive MTP mode in submission metadata")
    ap.add_argument("--kv", choices=("f16", "q8"), default=None, help="KV cache dtype (auto-detected from /health if omitted)")
    ap.add_argument("--ctx", type=int, default=None, help="Context length (auto-detected from /health if omitted)")
    ap.add_argument("--slots", type=int, default=None, help="Engine slots (auto-detected from /health if omitted)")
    ap.add_argument("--suite", type=Path, default=DEFAULT_SUITE_PATH, help="12-prompt realistic suite JSON")
    ap.add_argument("--max-tokens", type=int, default=PROMOTION_OUTPUT_TOKENS, help="Max output tokens (512 for promotion)")
    ap.add_argument("--metric-tokens", type=int, default=100, help="Metric window event count (default: 100)")
    ap.add_argument("--api-mode", choices=("chat", "completions"), default="chat")
    ap.add_argument("--enable-thinking", action="store_true", help="Enable <think> mode for Qwen4 chat")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--engine-version", default="", help="Override LocalMaxxing engineVersion string")
    ap.add_argument("--notes", default="", help="Override LocalMaxxing notes field")
    ap.add_argument("--out", type=Path, default=None, help="Write full benchmark result + payload JSON to this path")
    ap.add_argument("--from-result", type=Path, default=None, help="Skip HTTP benchmark and load saved result JSON")
    ap.add_argument("--dry-run", action="store_true", help="Validate payload locally and print JSON without submitting")
    ap.add_argument(
        "--server-dry-run",
        action="store_true",
        help="POST projected payload to LocalMaxxing /api/speed-tests/dry-run (authenticated, no DB write)",
    )
    ap.add_argument("--submit", action="store_true", help="POST validated payload to LocalMaxxing /api/speed-tests")
    args = ap.parse_args(argv)

    if args.submit and (args.dry_run or args.server_dry_run):
        ap.error("--submit is mutually exclusive with --dry-run / --server-dry-run")

    default_variant = (args.hf_id, args.quantization) == (DEFAULT_HF_ID, DEFAULT_QUANTIZATION)
    if not default_variant and not (args.model_revision and args.model_file):
        ap.error("--model-revision and --model-file are required with a non-default --hf-id or --quantization")

    cards = _parse_cards_csv(args.cards)
    health: dict[str, Any] = {}
    if args.from_result:
        loaded = json.loads(args.from_result.read_text(encoding="utf-8"))
        result = loaded.get("benchmark_result", loaded)
        stored_gate = result.get("realistic_final_gate", {})
        result["realistic_final_gate"] = evaluate_promotion_gate(
            rows=result["rows"],
            suite_prompt_count=stored_gate.get("suite_prompt_count", 0),
            max_tokens=result.get("max_tokens", 0),
            metric_tokens=result.get("metric_tokens", 0),
        )
        model_id = args.model or str(result.get("model") or "qwen4-35b-a3b")
    else:
        health = probe_server_health(args.base_url)
        model_id = args.model or str(health.get("model") or probe_server_model_id(args.base_url) or "qwen4-35b-a3b")
        result = run_benchmark_suite(
            base_url=args.base_url,
            model=model_id,
            suite_path=args.suite,
            max_tokens=args.max_tokens,
            metric_tokens=args.metric_tokens,
            api_mode=args.api_mode,
            enable_thinking=args.enable_thinking,
            timeout=args.timeout,
            cards=cards,
        )

        # Save the allowlisted startup evidence so --from-result cannot lose a known
        # DFlash-2 mode when no live server is reachable. Legacy health lacks observed fields.
        startup = {
            key: health[key]
            for key in ("spec", "observed_spec_kind")
            if isinstance(health.get(key), str)
        }
        if startup:
            result["spec_startup"] = startup

        # Preserve known topology without copying mutable worker stats or arbitrary health metadata.
        topology: dict[str, Any] = {}
        if type(health.get("replicas")) is int and health["replicas"] > 0:
            topology["replicas"] = health["replicas"]
        status = health.get("replica_status")
        if isinstance(status, list) and status:
            topology["reported_groups"] = len(status)
        spec = health.get("cards")
        if isinstance(spec, str) and re.fullmatch(r"[0-9]+(?:[,;][0-9]+)*", spec):
            topology["card_groups"] = spec.split(";")
        if topology:
            result["replica_topology"] = topology

    problems = []
    startup = result.get("spec_startup", {})
    if isinstance(startup, dict) and any(
        startup.get(key) == "dflash2" for key in ("spec", "observed_spec_kind")
    ):
        problems.append(
            "DFlash-2 is diagnostic-only in this harness: its submission builder describes "
            "MTP, not a separate DFlash-2 drafter."
        )
    topology = result.get("replica_topology")
    if isinstance(topology, dict) and (
        any(type(topology.get(key)) is int and topology[key] > 1 for key in ("replicas", "reported_groups"))
        or (isinstance(topology.get("card_groups"), list) and len(topology["card_groups"]) > 1)
    ):
        problems.append(
            "Multi-replica timing is diagnostic-only in this harness: the submission builder "
            "describes one GPU group and one tensor-parallel width."
        )
    if problems:
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            diagnostic = {"benchmark_result": result, "validation_problems": problems}
            args.out.write_text(json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8")
        for problem in problems:
            print(problem, file=sys.stderr)
        return 2

    eff_kv = args.kv or str(health.get("kv") or "f16")
    eff_ctx = args.ctx if args.ctx is not None else int(health.get("max_context") or 8192)
    eff_mtp = args.mtp if args.mtp is not None else int(health.get("mtp") or 0)
    eff_mtp_adapt = bool(args.mtp_adaptive or health.get("mtp_adaptive", False))
    eff_slots = args.slots if args.slots is not None else int(health.get("slots") or 1)

    bench_rel = ""
    if args.out is not None:
        try:
            bench_rel = str(args.out.resolve().relative_to(REPO_ROOT))
        except ValueError:
            bench_rel = str(args.out)

    submission_item = build_localmaxxing_submission_item(
        result=result,
        hf_id=args.hf_id,
        model_revision=args.model_revision or DEFAULT_MODEL_REVISION,
        model_file=args.model_file or DEFAULT_MODEL_FILE,
        quantization=args.quantization,
        cards=cards,
        kv=eff_kv,
        ctx=eff_ctx,
        mtp=eff_mtp,
        mtp_adaptive=eff_mtp_adapt,
        slots=eff_slots,
        engine_version=args.engine_version,
        notes=args.notes,
        benchmark_json_rel=bench_rel,
    )
    problems = validate_localmaxxing_payload(submission_item)
    problems.extend(result["realistic_final_gate"]["promotion_failures"])

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out_doc = {
            "benchmark_result": result,
            "localmaxxing_item": submission_item,
            "localmaxxing_api_payload": project_api_payload(submission_item["payload"]),
            "validation_problems": problems,
        }
        args.out.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")

    tok_s = submission_item["payload"]["tokSOut"]
    ttft_ms = submission_item["payload"]["ttftMs"]
    print(
        f"[bench_qwen4_localmaxxing] {submission_item['label']} | "
        f"{PRIMARY_METRIC}={tok_s:.2f} tok/s | ttft={ttft_ms:.1f} ms | "
        f"gate={'PASS' if not problems else 'FAIL'}",
        file=sys.stderr,
        flush=True,
    )

    if problems:
        print("Validation problems:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        if args.submit or args.server_dry_run:
            return 2

    if args.dry_run or (not args.submit and not args.server_dry_run):
        print(json.dumps(project_api_payload(submission_item["payload"]), indent=2))
        return 0 if not problems else 2

    api_key = load_localmaxxing_api_key()
    if not api_key:
        print(
            "LocalMaxxing API key not found (set LMX_API_KEY or configure ~/.config/localmaxxing/config.json or api_key).",
            file=sys.stderr,
        )
        return 2

    is_srv_dry = bool(args.server_dry_run)
    status, resp_text = post_to_localmaxxing(
        api_key=api_key,
        payload=submission_item["payload"],
        dry_run_endpoint=is_srv_dry,
    )
    expected = 200 if is_srv_dry else 201
    print(f"LocalMaxxing {'dry-run' if is_srv_dry else 'submit'}: HTTP {status}")
    try:
        parsed = json.loads(resp_text)
        if status != expected:
            print(json.dumps({k: parsed.get(k) for k in ("valid", "error", "errors", "details") if parsed.get(k) is not None}))
        elif is_srv_dry:
            print(json.dumps({"valid": parsed.get("valid"), "errors": parsed.get("errors")}))
        else:
            print(json.dumps({"id": parsed.get("id"), "status": parsed.get("status")}))
    except json.JSONDecodeError:
        print(resp_text[:500], file=sys.stderr)
    return 0 if status == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
