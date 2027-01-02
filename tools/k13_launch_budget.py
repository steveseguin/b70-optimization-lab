#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""k13_launch_budget.py — CI Kernel Launch-Count Budget Gate (Backlog K13).

Parses Level Zero / SYCL / engine launch-trace JSON or CSV receipts and static
9-tuple baseline manifests:
  (model, quant, hardware, ctx_bucket, temp_mode, drafter_class,
   precision_mode, kv_dtype, scope)

Strictly enforces:
  - Zero cross-bucket comparisons (Balanced vs Lossless, ViT-only vs E2E,
    cached/adaptive vs fresh, T=0 vs T>0, native silicon vs --vram-cap sims).
  - Fail-closed rejection on +1 injected decode/prefill/ViT/host-sync launch
    regression, missing telemetry fields, NaN/Inf, duplicate keys, ragged CSV,
    contradictory labels, GPU fault deltas, or gpu_guard timeouts.
  - SARIF v2.1.0 output compatible with audit_xe2_pack.py and GitHub Code Scanning.

Pure Python 3.12 standard library; zero third-party or GPU dependencies.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
TOOL_NAME = "k13_launch_budget"
TOOL_VERSION = "1.0.0"
MANIFEST_SCHEMA_VERSION = "arcane.launch_budget.v1"

BUCKET_KEY_FIELDS: tuple[str, ...] = (
    "model",
    "quant",
    "hardware",
    "ctx_bucket",
    "temp_mode",
    "drafter_class",
    "precision_mode",
    "kv_dtype",
    "scope",
)

ALLOWED_TEMP_MODES = frozenset({"T=0", "T>0"})
ALLOWED_PRECISION_MODES = frozenset({"lossless", "balanced", "speed", "bit_exact_fixed"})
ALLOWED_KV_DTYPES = frozenset(
    {"fp16", "bf16", "q8_0", "int8", "k8v4", "int4", "fp4", "int4_kvqsa", "n/a"}
)
LOSSY_KV_DTYPES = frozenset({"q8_0", "int8", "k8v4", "int4", "fp4", "int4_kvqsa"})
ALLOWED_SILICON_KINDS = frozenset({"native", "vram_cap_sim", "na_unverified"})
ALLOWED_BASELINE_STATUSES = frozenset({"active", "N/A"})
ALLOWED_CACHE_MODES = frozenset({"fresh", "cached", "adaptive", "slice_cache", "n/a"})
ALLOWED_EVENT_PHASES = frozenset({"decode", "prefill", "vit", "other"})

KERNEL_LAUNCH_APIS = frozenset(
    {
        "zeCommandListAppendLaunchKernel",
        "zeCommandListAppendLaunchCooperativeKernel",
        "zeCommandListAppendLaunchKernelIndirect",
        "zeCommandListAppendLaunchKernelWithArguments",
        "zeCommandListAppendLaunchKernelWithParameters",
        "sycl_kernel_launch",
        "kernel_launch",
        "cudaLaunchKernel",
        "hipModuleLaunchKernel",
        "clEnqueueNDRangeKernel",
        "vkCmdDispatch",
    }
)
BATCH_SUBMIT_APIS = frozenset({"zeCommandListImmediateAppendCommandListsExp"})
HOT_SYNC_APIS = frozenset(
    {
        "zeEventHostSynchronize",
        "zeCommandQueueSynchronize",
        "zeFenceHostSynchronize",
        "zeContextSystemBarrier",
        "clFinish",
        "cudaDeviceSynchronize",
        "hipDeviceSynchronize",
    }
)

SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-+:=]*$")
CAP_SIM_RE = re.compile(r"(cap_sim|vram[-_]?cap|--vram-cap)", re.IGNORECASE)
EPS = 1e-9

RULES: dict[str, dict[str, str]] = {
    "LCH001": {
        "name": "KernelLaunchBudgetExceeded",
        "shortDescription": "Decode, prefill, ViT, or hot-sync launch count exceeds the matched 9-tuple baseline budget.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/BACKLOG_2027.md",
        "defaultLevel": "error",
    },
    "LCH002": {
        "name": "MissingOrInvalidTelemetry",
        "shortDescription": "Missing required telemetry field, NaN/Inf, malformed JSON/CSV, invalid type, or zero-launch anomaly.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/research/spec_ci_and_test_matrix_2027.md",
        "defaultLevel": "error",
    },
    "LCH003": {
        "name": "CrossBucketComparisonForbidden",
        "shortDescription": "Candidate receipt lacks an exact 9-tuple baseline match or mixes distinct benchmark buckets.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/research/spec_b65_super_and_bline_parity_2027.md",
        "defaultLevel": "error",
    },
    "LCH004": {
        "name": "ContradictoryQualityOrModeLabel",
        "shortDescription": "Receipt labels contradict each other (e.g., lossless+int4 KV, T=0+temp>0, fresh+cached/vit_only).",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/research/spec_b65_super_and_bline_parity_2027.md",
        "defaultLevel": "error",
    },
    "LCH005": {
        "name": "SimulationVsNativeSiliconViolation",
        "shortDescription": "Simulated --vram-cap run mixed with native silicon, falsely tagged native, or matched against an N/A baseline.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/research/spec_b65_super_and_bline_parity_2027.md",
        "defaultLevel": "error",
    },
    "LCH006": {
        "name": "GpuGuardOrFaultViolation",
        "shortDescription": "Non-zero gpu_fault_delta, device_lost_events, or gpu_guard timeout recorded in receipt.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/research/spec_ci_and_test_matrix_2027.md",
        "defaultLevel": "error",
    },
}


@dataclass(frozen=True)
class Finding:
    rule_id: str
    message: str
    file_path: Path
    line: int = 1
    level: str = "error"


@dataclass(frozen=True)
class LaunchReceipt:
    bucket: dict[str, str]
    silicon_kind: str
    decode_launches_per_tok: float | None
    prefill_launches_per_tok: float | None
    vit_launches_per_frame: float | None
    host_sync_calls_per_tok: float | None
    batch_submits_per_tok: float | None
    decode_tokens: int | None
    prefill_tokens: int | None
    vit_frames: int | None
    gpu_fault_delta: int | None
    device_lost_events: int | None
    gpu_guard_timed_out: bool | None
    source_path: Path
    source_line: int = 1
    receipt_id: str = ""
    raw_trace_events: int = 0

    def bucket_key(self) -> tuple[str, ...]:
        return tuple(self.bucket[k] for k in BUCKET_KEY_FIELDS)


@dataclass(frozen=True)
class BaselineEntry:
    bucket: dict[str, str]
    silicon_kind: str
    status: str
    decode_launches_per_tok_budget: float | None
    prefill_launches_per_tok_budget: float | None
    vit_launches_per_frame_budget: float | None
    host_sync_calls_per_tok_budget: float | None
    source_path: Path
    source_line: int = 1
    notes: str = ""

    def bucket_key(self) -> tuple[str, ...]:
        return tuple(self.bucket[k] for k in BUCKET_KEY_FIELDS)


@dataclass
class GateSummary:
    checked: int = 0
    passed: int = 0
    failed: int = 0
    na_skipped: int = 0
    comparisons: list[dict[str, Any]] = field(default_factory=list)


def normalize_uri(path: Path, repo_root: Path | None) -> str:
    resolved = path.resolve()
    if repo_root is not None:
        try:
            return resolved.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            pass
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.name


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON object key rejected: {key!r}")
        obj[key] = val
    return obj


def load_strict_json(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8")
    return json.loads(
        raw,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _find_line(text: str, needle: str) -> int:
    if not text or not needle:
        return 1
    for idx, line in enumerate(text.splitlines(), start=1):
        if needle in line:
            return idx
    return 1


def _is_clean_str(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    if not val or val != val.strip():
        return False
    if any(ord(ch) < 32 for ch in val):
        return False
    return True


def _parse_finite_nonneg_float(val: Any, field_name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"Field '{field_name}' must be numeric, not boolean.")
    if isinstance(val, (int, float)):
        num = float(val)
    elif isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Field '{field_name}' is empty.")
        try:
            num = float(s)
        except ValueError as exc:
            raise ValueError(f"Field '{field_name}' is not a valid number: {val!r}") from exc
    else:
        raise ValueError(f"Field '{field_name}' must be numeric, got {type(val).__name__}.")
    if not math.isfinite(num):
        raise ValueError(f"Field '{field_name}' must be finite (got {num!r}).")
    if num < 0.0:
        raise ValueError(f"Field '{field_name}' must be >= 0 (got {num}).")
    return num


def _parse_nonneg_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"Field '{field_name}' must be an integer, not boolean.")
    if isinstance(val, int):
        num = val
    elif isinstance(val, str):
        s = val.strip()
        if not re.fullmatch(r"\d+", s):
            raise ValueError(f"Field '{field_name}' must be a non-negative integer, got {val!r}.")
        num = int(s)
    else:
        raise ValueError(f"Field '{field_name}' must be an integer, got {type(val).__name__}.")
    if num < 0:
        raise ValueError(f"Field '{field_name}' must be >= 0 (got {num}).")
    return num


def _parse_optional_bool(val: Any, field_name: str) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "":
            return None
        if low in {"true", "1", "yes"}:
            return True
        if low in {"false", "0", "no"}:
            return False
    raise ValueError(f"Field '{field_name}' must be a boolean, got {val!r}.")


def _format_bucket(bucket: dict[str, str]) -> str:
    return "(" + ", ".join(f"{k}={bucket[k]}" for k in BUCKET_KEY_FIELDS) + ")"


def validate_bucket_and_labels(
    raw: dict[str, Any],
    source_path: Path,
    source_line: int,
    *,
    require_silicon_kind: bool = True,
) -> tuple[dict[str, str] | None, str | None, list[Finding]]:
    findings: list[Finding] = []
    bucket_src = raw.get("bucket")
    if bucket_src is None:
        bucket_src = raw
    elif not isinstance(bucket_src, dict):
        findings.append(
            Finding("LCH002", "'bucket' must be a JSON object containing the 9-tuple fields.", source_path, source_line)
        )
        return None, None, findings

    bucket: dict[str, str] = {}
    missing: list[str] = []
    for key in BUCKET_KEY_FIELDS:
        if key not in bucket_src or bucket_src[key] is None or bucket_src[key] == "":
            missing.append(key)
            continue
        val = bucket_src[key]
        if not _is_clean_str(val):
            findings.append(
                Finding("LCH002", f"Bucket field '{key}' must be a trimmed non-empty string (got {val!r}).", source_path, source_line)
            )
            continue
        if key == "temp_mode":
            if val not in ALLOWED_TEMP_MODES:
                findings.append(
                    Finding(
                        "LCH002",
                        f"Invalid temp_mode {val!r}; must be strictly one of {sorted(ALLOWED_TEMP_MODES)} (no T_unspec).",
                        source_path,
                        source_line,
                    )
                )
                continue
        elif not SLUG_RE.fullmatch(val):
            findings.append(
                Finding("LCH002", f"Bucket field '{key}' contains invalid characters: {val!r}.", source_path, source_line)
            )
            continue
        bucket[key] = val

    if missing:
        findings.append(
            Finding("LCH002", f"Missing required 9-tuple bucket field(s): {', '.join(missing)}.", source_path, source_line)
        )
        return None, None, findings

    if len(bucket) != len(BUCKET_KEY_FIELDS):
        return None, None, findings

    # Enum checks on strict honesty axes
    if bucket["temp_mode"] not in ALLOWED_TEMP_MODES:
        findings.append(
            Finding(
                "LCH002",
                f"Invalid temp_mode {bucket['temp_mode']!r}; must be strictly one of {sorted(ALLOWED_TEMP_MODES)} (no T_unspec).",
                source_path,
                source_line,
            )
        )
    if bucket["precision_mode"] not in ALLOWED_PRECISION_MODES:
        findings.append(
            Finding(
                "LCH002",
                f"Invalid precision_mode {bucket['precision_mode']!r}; expected one of {sorted(ALLOWED_PRECISION_MODES)}.",
                source_path,
                source_line,
            )
        )
    if bucket["kv_dtype"] not in ALLOWED_KV_DTYPES:
        findings.append(
            Finding(
                "LCH002",
                f"Invalid kv_dtype {bucket['kv_dtype']!r}; expected one of {sorted(ALLOWED_KV_DTYPES)}.",
                source_path,
                source_line,
            )
        )

    # Silicon kind
    silicon_kind = raw.get("silicon_kind")
    if silicon_kind is None or silicon_kind == "":
        if require_silicon_kind:
            findings.append(
                Finding(
                    "LCH002",
                    f"Missing required 'silicon_kind' (must be one of {sorted(ALLOWED_SILICON_KINDS)}).",
                    source_path,
                    source_line,
                )
            )
        silicon_kind_str: str | None = None
    elif not isinstance(silicon_kind, str) or silicon_kind not in ALLOWED_SILICON_KINDS:
        findings.append(
            Finding(
                "LCH002",
                f"Invalid silicon_kind {silicon_kind!r}; expected one of {sorted(ALLOWED_SILICON_KINDS)}.",
                source_path,
                source_line,
            )
        )
        silicon_kind_str = None
    else:
        silicon_kind_str = silicon_kind

    # Contradictory label checks (LCH004)
    if bucket["precision_mode"] in {"lossless", "bit_exact_fixed"} and bucket["kv_dtype"] in LOSSY_KV_DTYPES:
        findings.append(
            Finding(
                "LCH004",
                f"Contradictory labels: precision_mode={bucket['precision_mode']!r} cannot use lossy kv_dtype={bucket['kv_dtype']!r}.",
                source_path,
                source_line,
            )
        )

    if "temperature" in raw and raw["temperature"] is not None and raw["temperature"] != "":
        try:
            temp_val = _parse_finite_nonneg_float(raw["temperature"], "temperature")
            if bucket["temp_mode"] == "T=0" and temp_val != 0.0:
                findings.append(
                    Finding(
                        "LCH004",
                        f"Contradictory labels: temp_mode='T=0' but temperature={temp_val}.",
                        source_path,
                        source_line,
                    )
                )
            elif bucket["temp_mode"] == "T>0" and temp_val <= 0.0:
                findings.append(
                    Finding(
                        "LCH004",
                        f"Contradictory labels: temp_mode='T>0' but temperature={temp_val}.",
                        source_path,
                        source_line,
                    )
                )
        except ValueError as exc:
            findings.append(Finding("LCH002", str(exc), source_path, source_line))

    scope_low = bucket["scope"].lower()
    try:
        vit_only_flag = _parse_optional_bool(raw.get("vit_only"), "vit_only")
    except ValueError as exc:
        findings.append(Finding("LCH002", str(exc), source_path, source_line))
        vit_only_flag = None
    try:
        is_fresh_flag = _parse_optional_bool(raw.get("is_fresh"), "is_fresh")
    except ValueError as exc:
        findings.append(Finding("LCH002", str(exc), source_path, source_line))
        is_fresh_flag = None

    cache_mode_raw = raw.get("cache_mode")
    if cache_mode_raw is not None and cache_mode_raw != "":
        if not isinstance(cache_mode_raw, str) or cache_mode_raw not in ALLOWED_CACHE_MODES:
            findings.append(
                Finding(
                    "LCH002",
                    f"Invalid cache_mode {cache_mode_raw!r}; expected one of {sorted(ALLOWED_CACHE_MODES)}.",
                    source_path,
                    source_line,
                )
            )
            cache_mode = None
        else:
            cache_mode = cache_mode_raw
    else:
        cache_mode = None

    if vit_only_flag is True and ("e2e" in scope_low):
        findings.append(
            Finding(
                "LCH004",
                f"Contradictory labels: vit_only=true cannot be tagged with E2E scope={bucket['scope']!r}.",
                source_path,
                source_line,
            )
        )
    if vit_only_flag is False and ("vit_only" in scope_low):
        findings.append(
            Finding(
                "LCH004",
                f"Contradictory labels: vit_only=false contradicts scope={bucket['scope']!r}.",
                source_path,
                source_line,
            )
        )
    if "fresh" in scope_low:
        if is_fresh_flag is False:
            findings.append(
                Finding(
                    "LCH004",
                    f"Contradictory labels: is_fresh=false contradicts fresh scope={bucket['scope']!r}.",
                    source_path,
                    source_line,
                )
            )
        if cache_mode in {"cached", "adaptive", "slice_cache"}:
            findings.append(
                Finding(
                    "LCH004",
                    f"Contradictory labels: cache_mode={cache_mode!r} contradicts fresh scope={bucket['scope']!r}.",
                    source_path,
                    source_line,
                )
            )
    if "cached" in scope_low and is_fresh_flag is True:
        findings.append(
            Finding(
                "LCH004",
                f"Contradictory labels: is_fresh=true contradicts cached scope={bucket['scope']!r}.",
                source_path,
                source_line,
            )
        )

    # Simulation honesty checks (LCH005)
    try:
        is_sim_flag = _parse_optional_bool(raw.get("is_simulated"), "is_simulated")
    except ValueError as exc:
        findings.append(Finding("LCH002", str(exc), source_path, source_line))
        is_sim_flag = None

    has_vram_cap_field = raw.get("vram_cap_mib") not in (None, "")
    flags_text = " ".join(
        str(raw.get(k, ""))
        for k in ("command_line", "engine_flags", "flags", "notes")
        if raw.get(k) not in (None, "")
    )
    hw_has_sim = bool(CAP_SIM_RE.search(bucket["hardware"]))
    flags_have_sim = bool(CAP_SIM_RE.search(flags_text)) if flags_text else False

    if silicon_kind_str == "native" and (
        hw_has_sim or is_sim_flag is True or has_vram_cap_field or flags_have_sim
    ):
        findings.append(
            Finding(
                "LCH005",
                f"Receipt claims silicon_kind='native' but shows simulated/vram-cap marker "
                f"(hardware={bucket['hardware']!r}, is_simulated={is_sim_flag}, vram_cap_mib={raw.get('vram_cap_mib')!r}).",
                source_path,
                source_line,
            )
        )
    if silicon_kind_str == "vram_cap_sim" and is_sim_flag is False:
        findings.append(
            Finding(
                "LCH005",
                "Contradictory labels: silicon_kind='vram_cap_sim' with is_simulated=false.",
                source_path,
                source_line,
            )
        )

    return bucket, silicon_kind_str, findings


def _compute_metrics_from_events(
    events: list[Any],
    decode_tokens: int | None,
    prefill_tokens: int | None,
    vit_frames: int | None,
    source_path: Path,
    source_line: int,
) -> tuple[dict[str, float | None], list[Finding]]:
    findings: list[Finding] = []
    phase_launches = {"decode": 0, "prefill": 0, "vit": 0, "other": 0}
    phase_syncs = {"decode": 0, "prefill": 0, "vit": 0, "other": 0}
    phase_batches = {"decode": 0, "prefill": 0, "vit": 0, "other": 0}

    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            findings.append(
                Finding("LCH002", f"events[{idx}] must be an object.", source_path, source_line)
            )
            continue
        phase = ev.get("phase")
        api = ev.get("api")
        if not isinstance(phase, str) or phase not in ALLOWED_EVENT_PHASES:
            findings.append(
                Finding(
                    "LCH002",
                    f"events[{idx}] invalid or missing 'phase' {phase!r}; expected {sorted(ALLOWED_EVENT_PHASES)}.",
                    source_path,
                    source_line,
                )
            )
            continue
        if not _is_clean_str(api):
            findings.append(
                Finding("LCH002", f"events[{idx}] missing non-empty string 'api'.", source_path, source_line)
            )
            continue
        if "duration_us" in ev and ev["duration_us"] is not None and ev["duration_us"] != "":
            try:
                _parse_finite_nonneg_float(ev["duration_us"], f"events[{idx}].duration_us")
            except ValueError as exc:
                findings.append(Finding("LCH002", str(exc), source_path, source_line))
                continue
        if api in KERNEL_LAUNCH_APIS:
            phase_launches[phase] += 1
        elif api in BATCH_SUBMIT_APIS:
            phase_batches[phase] += 1
        elif api in HOT_SYNC_APIS:
            phase_syncs[phase] += 1

    out: dict[str, float | None] = {
        "decode_launches_per_tok": None,
        "prefill_launches_per_tok": None,
        "vit_launches_per_frame": None,
        "host_sync_calls_per_tok": None,
        "batch_submits_per_tok": None,
    }

    if decode_tokens is not None:
        if decode_tokens == 0:
            findings.append(Finding("LCH002", "decode_tokens must be > 0 when deriving per-token launch counts.", source_path, source_line))
        else:
            out["decode_launches_per_tok"] = phase_launches["decode"] / decode_tokens
            out["host_sync_calls_per_tok"] = phase_syncs["decode"] / decode_tokens
            out["batch_submits_per_tok"] = phase_batches["decode"] / decode_tokens
    elif phase_launches["decode"] > 0 or phase_syncs["decode"] > 0:
        findings.append(
            Finding("LCH002", "Trace contains decode events but 'decode_tokens' is missing.", source_path, source_line)
        )

    if prefill_tokens is not None:
        if prefill_tokens == 0:
            findings.append(Finding("LCH002", "prefill_tokens must be > 0 when deriving per-token launch counts.", source_path, source_line))
        else:
            out["prefill_launches_per_tok"] = phase_launches["prefill"] / prefill_tokens
    elif phase_launches["prefill"] > 0:
        findings.append(
            Finding("LCH002", "Trace contains prefill events but 'prefill_tokens' is missing.", source_path, source_line)
        )

    if vit_frames is not None:
        if vit_frames == 0:
            findings.append(Finding("LCH002", "vit_frames must be > 0 when deriving ViT launches/frame.", source_path, source_line))
        else:
            out["vit_launches_per_frame"] = phase_launches["vit"] / vit_frames
    elif phase_launches["vit"] > 0:
        findings.append(
            Finding("LCH002", "Trace contains vit events but 'vit_frames' is missing.", source_path, source_line)
        )

    return out, findings


def parse_receipt_dict(
    raw: dict[str, Any],
    source_path: Path,
    source_line: int = 1,
    *,
    require_fault_fields: bool = True,
) -> tuple[LaunchReceipt | None, list[Finding]]:
    findings: list[Finding] = []
    bucket, silicon_kind, label_findings = validate_bucket_and_labels(raw, source_path, source_line)
    findings.extend(label_findings)

    def _opt_int(key: str) -> int | None:
        if key not in raw or raw[key] is None or raw[key] == "":
            return None
        try:
            return _parse_nonneg_int(raw[key], key)
        except ValueError as exc:
            findings.append(Finding("LCH002", str(exc), source_path, source_line))
            return None

    def _opt_float(key: str) -> float | None:
        if key not in raw or raw[key] is None or raw[key] == "":
            return None
        try:
            return _parse_finite_nonneg_float(raw[key], key)
        except ValueError as exc:
            findings.append(Finding("LCH002", str(exc), source_path, source_line))
            return None

    decode_tokens = _opt_int("decode_tokens")
    prefill_tokens = _opt_int("prefill_tokens")
    vit_frames = _opt_int("vit_frames")

    decode_lpt = _opt_float("decode_launches_per_tok")
    prefill_lpt = _opt_float("prefill_launches_per_tok")
    vit_lpf = _opt_float("vit_launches_per_frame")
    host_sync_lpt = _opt_float("host_sync_calls_per_tok")
    batch_spt = _opt_float("batch_submits_per_tok")

    total_decode = _opt_int("total_decode_launches")
    total_prefill = _opt_int("total_prefill_launches")
    total_vit = _opt_int("total_vit_launches")
    total_sync = _opt_int("total_host_sync_calls")

    raw_trace_events = 0
    if "events" in raw and raw["events"] is not None:
        events = raw["events"]
        if not isinstance(events, list) or len(events) == 0:
            findings.append(
                Finding("LCH002", "'events' must be a non-empty array when provided.", source_path, source_line)
            )
        else:
            raw_trace_events = len(events)
            derived, ev_findings = _compute_metrics_from_events(
                events, decode_tokens, prefill_tokens, vit_frames, source_path, source_line
            )
            findings.extend(ev_findings)
            # Cross-check if both aggregated and raw events are supplied
            if decode_lpt is not None and derived["decode_launches_per_tok"] is not None:
                if abs(decode_lpt - derived["decode_launches_per_tok"]) > 1e-6:
                    findings.append(
                        Finding(
                            "LCH002",
                            f"Aggregated decode_launches_per_tok={decode_lpt} mismatches event trace={derived['decode_launches_per_tok']}.",
                            source_path,
                            source_line,
                        )
                    )
            elif decode_lpt is None:
                decode_lpt = derived["decode_launches_per_tok"]

            if prefill_lpt is None:
                prefill_lpt = derived["prefill_launches_per_tok"]
            elif derived["prefill_launches_per_tok"] is not None and abs(prefill_lpt - derived["prefill_launches_per_tok"]) > 1e-6:
                findings.append(
                    Finding(
                        "LCH002",
                        f"Aggregated prefill_launches_per_tok={prefill_lpt} mismatches event trace={derived['prefill_launches_per_tok']}.",
                        source_path,
                        source_line,
                    )
                )

            if vit_lpf is None:
                vit_lpf = derived["vit_launches_per_frame"]
            if host_sync_lpt is None:
                host_sync_lpt = derived["host_sync_calls_per_tok"]
            if batch_spt is None:
                batch_spt = derived["batch_submits_per_tok"]

    # Derive or cross-check totals vs per-token rates
    for label, total, denom, per_val in (
        ("decode_launches_per_tok", total_decode, decode_tokens, decode_lpt),
        ("prefill_launches_per_tok", total_prefill, prefill_tokens, prefill_lpt),
        ("vit_launches_per_frame", total_vit, vit_frames, vit_lpf),
        ("host_sync_calls_per_tok", total_sync, decode_tokens, host_sync_lpt),
    ):
        if total is not None and denom is not None:
            if denom == 0:
                findings.append(Finding("LCH002", f"Denominator for {label} must be > 0.", source_path, source_line))
                continue
            computed = total / denom
            if per_val is not None and abs(per_val - computed) > 1e-6:
                findings.append(
                    Finding("LCH002", f"{label}={per_val} disagrees with total/count={computed:.6f}.", source_path, source_line)
                )
            elif per_val is None:
                if label == "decode_launches_per_tok":
                    decode_lpt = computed
                elif label == "prefill_launches_per_tok":
                    prefill_lpt = computed
                elif label == "vit_launches_per_frame":
                    vit_lpf = computed
                elif label == "host_sync_calls_per_tok":
                    host_sync_lpt = computed

    # At least one metric must be present; for standard non-vit-only scopes require decode or prefill
    scope_low = bucket["scope"].lower() if bucket else ""
    if scope_low == "vit_only":
        if vit_lpf is None:
            findings.append(
                Finding("LCH002", "vit_only receipt must provide 'vit_launches_per_frame' (or vit trace events + vit_frames).", source_path, source_line)
            )
    else:
        if decode_lpt is None and prefill_lpt is None:
            findings.append(
                Finding(
                    "LCH002",
                    "Missing required launch telemetry: provide 'decode_launches_per_tok' and/or 'prefill_launches_per_tok' (or raw 'events' trace).",
                    source_path,
                    source_line,
                )
            )
        if decode_lpt is not None and decode_lpt == 0.0:
            findings.append(
                Finding("LCH002", "decode_launches_per_tok=0 is invalid (missing/dropped trace suspected).", source_path, source_line)
            )
        if prefill_lpt is not None and prefill_lpt == 0.0:
            findings.append(
                Finding("LCH002", "prefill_launches_per_tok=0 is invalid (missing/dropped trace suspected).", source_path, source_line)
            )
    if vit_lpf is not None and vit_lpf == 0.0:
        findings.append(
            Finding("LCH002", "vit_launches_per_frame=0 is invalid (missing/dropped trace suspected).", source_path, source_line)
        )

    gpu_fault_delta = _opt_int("gpu_fault_delta")
    device_lost_events = _opt_int("device_lost_events")
    try:
        gpu_guard_timed_out = _parse_optional_bool(raw.get("gpu_guard_timed_out"), "gpu_guard_timed_out")
    except ValueError as exc:
        findings.append(Finding("LCH002", str(exc), source_path, source_line))
        gpu_guard_timed_out = None

    if require_fault_fields:
        if gpu_fault_delta is None:
            findings.append(
                Finding("LCH002", "Missing required telemetry field 'gpu_fault_delta'.", source_path, source_line)
            )
        if gpu_guard_timed_out is None:
            findings.append(
                Finding("LCH002", "Missing required telemetry field 'gpu_guard_timed_out'.", source_path, source_line)
            )

    if gpu_fault_delta is not None and gpu_fault_delta > 0:
        findings.append(
            Finding("LCH006", f"gpu_fault_delta={gpu_fault_delta} > 0 (must be 0).", source_path, source_line)
        )
    if device_lost_events is not None and device_lost_events > 0:
        findings.append(
            Finding("LCH006", f"device_lost_events={device_lost_events} > 0 (must be 0).", source_path, source_line)
        )
    if gpu_guard_timed_out is True:
        findings.append(
            Finding("LCH006", "gpu_guard_timed_out=true (watchdog aborted run).", source_path, source_line)
        )

    if bucket is None or silicon_kind is None:
        return None, findings

    receipt_id = str(raw.get("id", raw.get("receipt_id", "")))
    receipt = LaunchReceipt(
        bucket=bucket,
        silicon_kind=silicon_kind,
        decode_launches_per_tok=decode_lpt,
        prefill_launches_per_tok=prefill_lpt,
        vit_launches_per_frame=vit_lpf,
        host_sync_calls_per_tok=host_sync_lpt,
        batch_submits_per_tok=batch_spt,
        decode_tokens=decode_tokens,
        prefill_tokens=prefill_tokens,
        vit_frames=vit_frames,
        gpu_fault_delta=gpu_fault_delta,
        device_lost_events=device_lost_events,
        gpu_guard_timed_out=gpu_guard_timed_out,
        source_path=source_path,
        source_line=source_line,
        receipt_id=receipt_id,
        raw_trace_events=raw_trace_events,
    )
    return receipt, findings


def load_receipts_from_json(
    path: Path,
    *,
    require_fault_fields: bool = True,
) -> tuple[list[LaunchReceipt], list[Finding]]:
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(
            raw_text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return [], [Finding("LCH002", f"Invalid JSON receipt {path.name}: {exc}", path, 1)]

    items: list[Any]
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict) and "receipts" in data:
        if not isinstance(data["receipts"], list):
            return [], [Finding("LCH002", "'receipts' must be an array.", path, 1)]
        items = data["receipts"]
    elif isinstance(data, dict):
        items = [data]
    else:
        return [], [Finding("LCH002", "JSON receipt must be an object or array of objects.", path, 1)]

    if not items:
        return [], [Finding("LCH002", "Receipt file contains zero receipt entries.", path, 1)]

    receipts: list[LaunchReceipt] = []
    findings: list[Finding] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            findings.append(Finding("LCH002", f"receipts[{idx}] must be an object.", path, 1))
            continue
        rid = str(item.get("id", item.get("receipt_id", "")))
        line = _find_line(raw_text, f'"{rid}"') if rid else 1
        r, f_list = parse_receipt_dict(item, path, line, require_fault_fields=require_fault_fields)
        findings.extend(f_list)
        if r is not None:
            receipts.append(r)
    return receipts, findings


def load_receipts_from_csv(
    path: Path,
    meta_json_path: Path | None = None,
    *,
    require_fault_fields: bool = True,
) -> tuple[list[LaunchReceipt], list[Finding]]:
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [], [Finding("LCH002", f"Unable to read CSV {path.name}: {exc}", path, 1)]

    if not raw_text.strip():
        return [], [Finding("LCH002", f"CSV file {path.name} is empty.", path, 1)]

    reader = csv.reader(io.StringIO(raw_text, newline=""))
    rows = list(reader)
    if len(rows) < 2:
        return [], [Finding("LCH002", f"CSV file {path.name} must have a header row and at least one data row.", path, 1)]

    header = [h.strip() for h in rows[0]]
    if any(not h for h in header) or len(set(header)) != len(header):
        return [], [Finding("LCH002", f"CSV header in {path.name} has empty or duplicate column names.", path, 1)]

    header_set = set(header)
    is_event_csv = {"phase", "api"}.issubset(header_set) and not set(BUCKET_KEY_FIELDS).issubset(header_set)

    findings: list[Finding] = []
    if is_event_csv:
        if meta_json_path is None:
            return [], [
                Finding(
                    "LCH002",
                    f"Event-trace CSV {path.name} requires --meta-json supplying the 9-tuple bucket, silicon_kind, and token counts.",
                    path,
                    1,
                )
            ]
        try:
            meta = load_strict_json(meta_json_path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            return [], [Finding("LCH002", f"Invalid --meta-json {meta_json_path.name}: {exc}", meta_json_path, 1)]
        if not isinstance(meta, dict):
            return [], [Finding("LCH002", "--meta-json top-level must be an object.", meta_json_path, 1)]

        events: list[dict[str, Any]] = []
        for row_idx, row in enumerate(rows[1:], start=2):
            if not any(cell.strip() for cell in row):
                continue
            if len(row) != len(header):
                findings.append(
                    Finding(
                        "LCH002",
                        f"Ragged CSV row {row_idx}: expected {len(header)} columns, got {len(row)}.",
                        path,
                        row_idx,
                    )
                )
                continue
            ev_obj = {header[c]: row[c].strip() for c in range(len(header))}
            events.append(ev_obj)

        if not events:
            findings.append(Finding("LCH002", f"Event-trace CSV {path.name} has zero event rows.", path, 1))
            return [], findings

        merged = dict(meta)
        merged["events"] = events
        r, f_list = parse_receipt_dict(merged, path, 2, require_fault_fields=require_fault_fields)
        findings.extend(f_list)
        return ([r] if r is not None else []), findings

    # Aggregated receipt CSV
    receipts: list[LaunchReceipt] = []
    for row_idx, row in enumerate(rows[1:], start=2):
        if not any(cell.strip() for cell in row):
            continue
        if len(row) != len(header):
            findings.append(
                Finding(
                    "LCH002",
                    f"Ragged CSV row {row_idx}: expected {len(header)} columns, got {len(row)}.",
                    path,
                    row_idx,
                )
            )
            continue
        obj: dict[str, Any] = {header[c]: row[c].strip() for c in range(len(header))}
        # Convert empty strings to None for optional fields
        for k in list(obj.keys()):
            if obj[k] == "":
                obj[k] = None
        r, f_list = parse_receipt_dict(obj, path, row_idx, require_fault_fields=require_fault_fields)
        findings.extend(f_list)
        if r is not None:
            receipts.append(r)

    if not receipts and not findings:
        findings.append(Finding("LCH002", f"CSV file {path.name} contained no valid data rows.", path, 1))
    return receipts, findings


def load_baseline_manifest(path: Path) -> tuple[dict[tuple[str, ...], BaselineEntry], list[Finding]]:
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(
            raw_text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return {}, [Finding("LCH002", f"Invalid baseline manifest {path.name}: {exc}", path, 1)]

    if not isinstance(data, dict):
        return {}, [Finding("LCH002", f"Baseline manifest {path.name} must be a JSON object.", path, 1)]

    findings: list[Finding] = []
    schema_ver = data.get("schema_version")
    if schema_ver != MANIFEST_SCHEMA_VERSION:
        findings.append(
            Finding(
                "LCH002",
                f"Baseline manifest schema_version must be {MANIFEST_SCHEMA_VERSION!r}, got {schema_ver!r}.",
                path,
                _find_line(raw_text, '"schema_version"'),
            )
        )

    entries_raw = data.get("entries")
    if not isinstance(entries_raw, list) or len(entries_raw) == 0:
        findings.append(
            Finding("LCH002", "Baseline manifest must contain a non-empty 'entries' array.", path, 1)
        )
        return {}, findings

    entries: dict[tuple[str, ...], BaselineEntry] = {}
    for idx, item in enumerate(entries_raw):
        if not isinstance(item, dict):
            findings.append(Finding("LCH002", f"entries[{idx}] must be an object.", path, 1))
            continue
        model_hint = ""
        if isinstance(item.get("bucket"), dict):
            model_hint = str(item["bucket"].get("model", ""))
        elif "model" in item:
            model_hint = str(item["model"])
        line = _find_line(raw_text, f'"{model_hint}"') if model_hint else 1

        bucket, silicon_kind, label_findings = validate_bucket_and_labels(item, path, line)
        findings.extend(label_findings)

        status = item.get("status", "active")
        if not isinstance(status, str) or status not in ALLOWED_BASELINE_STATUSES:
            findings.append(
                Finding(
                    "LCH002",
                    f"entries[{idx}] invalid status {status!r}; expected {sorted(ALLOWED_BASELINE_STATUSES)}.",
                    path,
                    line,
                )
            )
            continue

        def _opt_budget(key: str) -> float | None:
            if key not in item or item[key] is None or item[key] == "N/A":
                return None
            try:
                return _parse_finite_nonneg_float(item[key], key)
            except ValueError as exc:
                findings.append(Finding("LCH002", str(exc), path, line))
                return None

        dec_b = _opt_budget("decode_launches_per_tok_budget")
        pre_b = _opt_budget("prefill_launches_per_tok_budget")
        vit_b = _opt_budget("vit_launches_per_frame_budget")
        syn_b = _opt_budget("host_sync_calls_per_tok_budget")

        if status == "active":
            if silicon_kind == "na_unverified":
                findings.append(
                    Finding("LCH005", f"entries[{idx}] status='active' cannot use silicon_kind='na_unverified'.", path, line)
                )
            if dec_b is None and pre_b is None and vit_b is None:
                findings.append(
                    Finding("LCH002", f"entries[{idx}] active baseline must define at least one numeric launch budget.", path, line)
                )
            if dec_b == 0.0 or pre_b == 0.0 or vit_b == 0.0:
                findings.append(
                    Finding("LCH002", f"entries[{idx}] active baseline launch budget must be > 0.", path, line)
                )
        elif status == "N/A":
            if dec_b is not None or pre_b is not None or vit_b is not None:
                findings.append(
                    Finding(
                        "LCH005",
                        f"entries[{idx}] status='N/A' must not publish numeric launch budgets (use null or 'N/A').",
                        path,
                        line,
                    )
                )

        if bucket is None or silicon_kind is None:
            continue

        key = tuple(bucket[k] for k in BUCKET_KEY_FIELDS)
        if key in entries:
            findings.append(
                Finding("LCH002", f"Duplicate 9-tuple baseline entry detected: {_format_bucket(bucket)}.", path, line)
            )
            continue

        entries[key] = BaselineEntry(
            bucket=bucket,
            silicon_kind=silicon_kind,
            status=status,
            decode_launches_per_tok_budget=dec_b,
            prefill_launches_per_tok_budget=pre_b,
            vit_launches_per_frame_budget=vit_b,
            host_sync_calls_per_tok_budget=syn_b,
            source_path=path,
            source_line=line,
            notes=str(item.get("notes", "")),
        )
    return entries, findings


def receipt_to_baseline_entry(receipt: LaunchReceipt) -> BaselineEntry:
    status = "N/A" if receipt.silicon_kind == "na_unverified" else "active"
    return BaselineEntry(
        bucket=receipt.bucket,
        silicon_kind=receipt.silicon_kind,
        status=status,
        decode_launches_per_tok_budget=receipt.decode_launches_per_tok if status == "active" else None,
        prefill_launches_per_tok_budget=receipt.prefill_launches_per_tok if status == "active" else None,
        vit_launches_per_frame_budget=receipt.vit_launches_per_frame if status == "active" else None,
        host_sync_calls_per_tok_budget=receipt.host_sync_calls_per_tok if status == "active" else None,
        source_path=receipt.source_path,
        source_line=receipt.source_line,
    )


def _describe_bucket_diff(cand: dict[str, str], base: dict[str, str]) -> list[str]:
    diffs: list[str] = []
    for k in BUCKET_KEY_FIELDS:
        if cand[k] != base[k]:
            diffs.append(f"{k}: cand={cand[k]!r} != base={base[k]!r}")
    return diffs


def evaluate_receipt_against_baselines(
    receipt: LaunchReceipt,
    baselines: dict[tuple[str, ...], BaselineEntry],
    *,
    max_decode_delta: float,
    max_prefill_delta: float,
    max_vit_delta: float,
    max_host_sync_delta: float,
    allow_na_baseline: bool,
) -> tuple[list[Finding], dict[str, Any]]:
    findings: list[Finding] = []
    key = receipt.bucket_key()
    entry = baselines.get(key)

    comparison: dict[str, Any] = {
        "receipt_id": receipt.receipt_id,
        "bucket": receipt.bucket,
        "silicon_kind": receipt.silicon_kind,
        "status": "FAIL",
        "metrics": {},
    }

    if entry is None:
        # Help the operator pinpoint the closest bucket mismatch (single-field diff)
        hint = ""
        if len(baselines) == 1:
            only_base = next(iter(baselines.values()))
            diffs = _describe_bucket_diff(receipt.bucket, only_base.bucket)
            hint = " Mismatched field(s): " + "; ".join(diffs)
        else:
            best_diffs: list[str] | None = None
            for base_entry in baselines.values():
                diffs = _describe_bucket_diff(receipt.bucket, base_entry.bucket)
                if best_diffs is None or len(diffs) < len(best_diffs):
                    best_diffs = diffs
            if best_diffs:
                hint = f" Closest baseline differs in {len(best_diffs)} field(s): " + "; ".join(best_diffs)
        findings.append(
            Finding(
                "LCH003",
                f"No exact 9-tuple baseline found for {_format_bucket(receipt.bucket)}.{hint}",
                receipt.source_path,
                receipt.source_line,
            )
        )
        return findings, comparison

    # Strictly forbid mixing native silicon vs --vram-cap simulation vs unverified N/A
    if receipt.silicon_kind != entry.silicon_kind:
        findings.append(
            Finding(
                "LCH005",
                f"Cannot compare silicon_kind={receipt.silicon_kind!r} against baseline silicon_kind={entry.silicon_kind!r}.",
                receipt.source_path,
                receipt.source_line,
            )
        )
        return findings, comparison

    if entry.status == "N/A":
        if allow_na_baseline:
            findings.append(
                Finding(
                    "LCH005",
                    f"Baseline for {_format_bucket(receipt.bucket)} is 'N/A' (no native silicon receipt yet); not counted as verified pass.",
                    receipt.source_path,
                    receipt.source_line,
                    level="warning",
                )
            )
            comparison["status"] = "N/A"
        else:
            findings.append(
                Finding(
                    "LCH005",
                    f"Baseline for {_format_bucket(receipt.bucket)} is 'N/A' (no real silicon receipt yet). Failing closed.",
                    receipt.source_path,
                    receipt.source_line,
                )
            )
        return findings, comparison

    if receipt.silicon_kind == "vram_cap_sim":
        findings.append(
            Finding(
                "LCH005",
                f"Simulated --vram-cap receipt for {_format_bucket(receipt.bucket)} cannot pass native silicon launch gate.",
                receipt.source_path,
                receipt.source_line,
                level="warning" if allow_na_baseline else "error",
            )
        )

    checks = [
        ("decode_launches_per_tok", receipt.decode_launches_per_tok, entry.decode_launches_per_tok_budget, max_decode_delta),
        ("prefill_launches_per_tok", receipt.prefill_launches_per_tok, entry.prefill_launches_per_tok_budget, max_prefill_delta),
        ("vit_launches_per_frame", receipt.vit_launches_per_frame, entry.vit_launches_per_frame_budget, max_vit_delta),
        ("host_sync_calls_per_tok", receipt.host_sync_calls_per_tok, entry.host_sync_calls_per_tok_budget, max_host_sync_delta),
    ]

    compared_any = False
    for metric_name, cand_val, base_val, max_delta in checks:
        if base_val is None:
            continue
        if cand_val is None:
            findings.append(
                Finding(
                    "LCH002",
                    f"Baseline requires '{metric_name}' (budget={base_val}), but candidate receipt omitted it.",
                    receipt.source_path,
                    receipt.source_line,
                )
            )
            continue
        compared_any = True
        delta = cand_val - base_val
        comparison["metrics"][metric_name] = {
            "candidate": cand_val,
            "baseline_budget": base_val,
            "delta": delta,
            "max_allowed_delta": max_delta,
        }
        if delta > max_delta + EPS:
            findings.append(
                Finding(
                    "LCH001",
                    f"Launch-count regression on {metric_name}: candidate={cand_val:g} > "
                    f"budget={base_val:g} + tol={max_delta:g} (delta={delta:+g}).",
                    receipt.source_path,
                    receipt.source_line,
                )
            )

    if not compared_any:
        findings.append(
            Finding(
                "LCH002",
                f"Zero comparable launch metrics found between candidate and baseline for {_format_bucket(receipt.bucket)}.",
                receipt.source_path,
                receipt.source_line,
            )
        )

    has_error = any(f.level == "error" for f in findings)
    comparison["status"] = "FAIL" if has_error else "PASS"
    return findings, comparison


def build_sarif(findings: list[Finding], repo_root: Path | None) -> dict[str, Any]:
    rules_list = [
        {
            "id": rule_id,
            "name": meta["name"],
            "shortDescription": {"text": meta["shortDescription"]},
            "helpUri": meta["helpUri"],
            "defaultConfiguration": {"level": meta["defaultLevel"]},
        }
        for rule_id, meta in RULES.items()
    ]
    results = [
        {
            "ruleId": f.rule_id,
            "level": f.level,
            "message": {"text": f.message},
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": {"uri": normalize_uri(f.file_path, repo_root)},
                        "region": {"startLine": max(1, f.line)},
                    }
                }
            ],
        }
        for f in findings
    ]
    return {
        "$schema": SARIF_SCHEMA_URL,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": TOOL_VERSION,
                        "informationUri": "https://github.com/steveseguin/b70-optimization-lab",
                        "rules": rules_list,
                    }
                },
                "results": results,
            }
        ],
    }


def _load_candidate_path(
    path: Path,
    meta_json: Path | None,
    *,
    require_fault_fields: bool,
) -> tuple[list[LaunchReceipt], list[Finding]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return load_receipts_from_csv(path, meta_json_path=meta_json, require_fault_fields=require_fault_fields)
    if suffix == ".json":
        return load_receipts_from_json(path, require_fault_fields=require_fault_fields)
    return [], [Finding("LCH002", f"Unsupported candidate file format {path.name!r}; expected .json or .csv.", path, 1)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="K13 CI kernel launch-count budget gate (9-tuple strict buckets + SARIF v2.1.0)."
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        action="append",
        required=True,
        help="Candidate launch-trace/receipt file (.json or .csv). May be passed multiple times.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--baseline-manifest",
        type=Path,
        help="Static baseline manifest JSON (schema_version=arcane.launch_budget.v1).",
    )
    group.add_argument(
        "--baseline-receipt",
        type=Path,
        help="Single baseline receipt (.json or .csv) to compare against directly.",
    )
    parser.add_argument(
        "--meta-json",
        type=Path,
        default=None,
        help="Companion metadata JSON for event-level CSV launch traces.",
    )
    parser.add_argument(
        "--max-decode-delta",
        type=float,
        default=0.0,
        help="Max allowed extra decode launches/token above baseline budget (default: 0).",
    )
    parser.add_argument(
        "--max-prefill-delta",
        type=float,
        default=0.0,
        help="Max allowed extra prefill launches/token above baseline budget (default: 0).",
    )
    parser.add_argument(
        "--max-vit-delta",
        type=float,
        default=0.0,
        help="Max allowed extra ViT launches/frame above baseline budget (default: 0).",
    )
    parser.add_argument(
        "--max-host-sync-delta",
        type=float,
        default=0.0,
        help="Max allowed extra hot-path host sync calls/token above baseline budget (default: 0).",
    )
    parser.add_argument(
        "--allow-na-baseline",
        action="store_true",
        default=False,
        help="Warn (do not fail) when baseline entry is status='N/A' or sim-only; never counts as verified pass.",
    )
    parser.add_argument(
        "--no-require-fault-fields",
        dest="require_fault_fields",
        action="store_false",
        default=True,
        help="Allow receipts without gpu_fault_delta / gpu_guard_timed_out fields (still fails if non-zero/true).",
    )
    parser.add_argument(
        "--sarif",
        type=Path,
        default=None,
        help="Write SARIF v2.1.0 output to this path.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Write structured JSON gate report to this path.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional root path for relative SARIF artifact URIs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for tol_name, tol_val in (
        ("--max-decode-delta", args.max_decode_delta),
        ("--max-prefill-delta", args.max_prefill_delta),
        ("--max-vit-delta", args.max_vit_delta),
        ("--max-host-sync-delta", args.max_host_sync_delta),
    ):
        if not math.isfinite(tol_val) or tol_val < 0.0:
            print(f"[ERROR] {tol_name} must be finite and >= 0 (got {tol_val!r}).", file=sys.stderr)
            return 2

    all_findings: list[Finding] = []
    baselines: dict[tuple[str, ...], BaselineEntry] = {}

    if args.baseline_manifest is not None:
        baselines, b_findings = load_baseline_manifest(args.baseline_manifest)
        all_findings.extend(b_findings)
    else:
        b_receipts, b_findings = _load_candidate_path(
            args.baseline_receipt, meta_json=args.meta_json, require_fault_fields=args.require_fault_fields
        )
        all_findings.extend(b_findings)
        for br in b_receipts:
            key = br.bucket_key()
            if key in baselines:
                all_findings.append(
                    Finding(
                        "LCH002",
                        f"Duplicate 9-tuple key in baseline receipt: {_format_bucket(br.bucket)}.",
                        br.source_path,
                        br.source_line,
                    )
                )
            else:
                baselines[key] = receipt_to_baseline_entry(br)

    summary = GateSummary()
    for cand_path in args.candidate:
        receipts, c_findings = _load_candidate_path(
            cand_path, meta_json=args.meta_json, require_fault_fields=args.require_fault_fields
        )
        all_findings.extend(c_findings)
        for rec in receipts:
            summary.checked += 1
            cmp_findings, cmp_row = evaluate_receipt_against_baselines(
                rec,
                baselines,
                max_decode_delta=args.max_decode_delta,
                max_prefill_delta=args.max_prefill_delta,
                max_vit_delta=args.max_vit_delta,
                max_host_sync_delta=args.max_host_sync_delta,
                allow_na_baseline=args.allow_na_baseline,
            )
            all_findings.extend(cmp_findings)
            summary.comparisons.append(cmp_row)
            if cmp_row["status"] == "PASS":
                summary.passed += 1
            elif cmp_row["status"] == "N/A":
                summary.na_skipped += 1
            else:
                summary.failed += 1

    if summary.checked == 0 and not any(f.level == "error" for f in all_findings):
        all_findings.append(
            Finding("LCH002", "No valid candidate receipts evaluated.", args.candidate[0], 1)
        )

    if args.sarif is not None:
        args.sarif.parent.mkdir(parents=True, exist_ok=True)
        args.sarif.write_text(json.dumps(build_sarif(all_findings, args.repo_root), indent=2) + "\n", encoding="utf-8")

    has_error = any(f.level == "error" for f in all_findings)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "tool": TOOL_NAME,
            "version": TOOL_VERSION,
            "passed": not has_error,
            "checked": summary.checked,
            "passed_count": summary.passed,
            "failed_count": summary.failed,
            "na_skipped_count": summary.na_skipped,
            "comparisons": summary.comparisons,
            "findings": [
                {
                    "ruleId": f.rule_id,
                    "level": f.level,
                    "file": normalize_uri(f.file_path, args.repo_root),
                    "line": f.line,
                    "message": f.message,
                }
                for f in all_findings
            ],
        }
        args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for f in all_findings:
        tag = "FAIL" if f.level == "error" else f.level.upper()
        print(f"[{tag}] {f.rule_id} {f.file_path}:{f.line} - {f.message}", file=sys.stderr)

    if has_error:
        return 1

    print(
        f"[OK] {TOOL_NAME} passed: checked={summary.checked} pass={summary.passed} "
        f"na_skipped={summary.na_skipped} errors=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
