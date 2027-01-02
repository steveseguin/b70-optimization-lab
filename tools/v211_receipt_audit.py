#!/usr/bin/env python3
"""Wave 8 / post-v2.10 receipt cross-validator and release-notes staging auditor.

Audits post-v2.10 receipt JSON files in `results/` with strictly read-only checks:
  (a) Strict JSON parsing rejecting NaN / Infinity / -Infinity (and allow_nan=False output).
  (b) Zero absolute local user or mount path leaks (/home/, /mnt/, /Users/, /root/, C:\\Users\\, etc.).
  (c) Independent arithmetic recomputation on per-request arrays where present
      (sum(completion_tokens) / wall_s, pass counts, HTTP 200 counts, error counts).
  (d) #790 / #795 vision cohort non-mixing and stage-FPS separation checks
      (vit_only/image_encode vs raw_frame_e2e_fed vs committed_turn_done; never mixing
       fresh_full_detail vs exact_slice_cache vs adaptive).
  (e) Clean `--summary-md` staging report ready for Wave 8 `arcane-v2.11-universal`
      release notes (stdout or `--out`, refusing to overwrite site HTML or existing receipts).
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_REF = "arcane-v2.10-universal"

# Match local absolute user/mount/home paths across POSIX and Windows.
_PATH_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "posix_home",
        re.compile(r"(?<![A-Za-z0-9_.-])/home/[A-Za-z0-9._-]+(?:/[^\s\"'`<>|]*)?"),
    ),
    (
        "posix_users",
        re.compile(r"(?<![A-Za-z0-9_.-])/Users/[A-Za-z0-9._-]+(?:/[^\s\"'`<>|]*)?"),
    ),
    (
        "posix_mnt",
        re.compile(r"(?<![A-Za-z0-9_.-])/mnt/[A-Za-z0-9._-]+(?:/[^\s\"'`<>|]*)?"),
    ),
    (
        "posix_root",
        re.compile(r"(?<![A-Za-z0-9_.-])/root/[^\s\"'`<>|]+"),
    ),
    (
        "windows_user_path",
        re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/)Users(?:\\|/)[A-Za-z0-9._ -]+(?:(?:\\|/)[^\s\"'`<>|]*)?", re.IGNORECASE),
    ),
    (
        "windows_local_root",
        re.compile(
            r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/)(?:models|code|work|scratch|Program Files)(?:\\|/)[^\s\"'`<>|]*",
            re.IGNORECASE,
        ),
    ),
)

_FORBIDDEN_OVERWRITE_SUFFIXES = (".html", ".htm")
_FORBIDDEN_OVERWRITE_RELPATHS = frozenset({
    "data/arcane-live-benchmarks.json",
})

# Category rules in priority order for Wave 8 release-notes grouping.
_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("3-Model Co-Residency, #810 Hot-Swap & Mixed Soak", ("waveey", "wavefd", "wavefg", "804-810", "hotswap", "coresidency", "3model", "mixed-soak")),
    ("Packaging (env -i), Graceful SIGTERM & #804 Budget", ("waveev", "waveew", "wavefa-wavefi", "wavefi", "autoclamp", "sigterm", "env-i", "waveel", "host-cache-811", "811-self-eviction")),
    ("#580 DPAS & Attention", ("attn-580", "580-")),
    ("Qwen4-35B-A3B 6x B70 Burst & Chaos", ("qwen4-35b", "qwen4-")),
    ("Inkling-2-Mini 6x B70 Burst & Chaos", ("inkling2-", "inkling-")),
    ("#715 LFM2.5 Planar/DPAS", ("lfm25-715", "715-", "lfm25-")),
    ("#668 DeepSeek-V4.1 1M/8M", ("668", "1m", "8m", "504k-agent")),
    ("4x B70 EP4", ("ep4",)),
    ("DeepSeek-V4.1 64-slot & Multi-slot", ("deepseek41", "dsv41")),
    ("Muse 1.5 48-slot & 128K Lossless", ("muse-",)),
    ("MiniCPM-o Stage 5A-5F Speech", ("stage5a", "stage5b", "stage5c", "stage5d", "stage5e", "stage5f")),
    ("MiniCPM-o Stage 5G-5M & Vision", ("minicpmo55", "w75m5g", "w75m5i", "w75m5j", "w75m5k", "w75m5l", "w75m5m", "vision", "waveeb-waveec")),
    ("Win11 & Multi-Vendor IKC", ("ikc-", "win11-", "windows-", "xelpg-")),
)


@dataclass
class AuditFinding:
    check: str  # "strict_json" | "path_leak" | "arithmetic" | "vision_cohort"
    severity: str  # "error" | "warning"
    location: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "severity": self.severity,
            "location": self.location,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class FileAuditResult:
    rel_path: str
    category: str
    strict_json_ok: bool
    path_leaks: list[AuditFinding] = field(default_factory=list)
    arithmetic_checks: int = 0
    arithmetic_passed: int = 0
    arithmetic_findings: list[AuditFinding] = field(default_factory=list)
    verified_metrics: list[dict[str, Any]] = field(default_factory=list)
    vision_checked: bool = False
    vision_checks: int = 0
    vision_findings: list[AuditFinding] = field(default_factory=list)
    semantic_checked: bool = False
    semantic_checks: int = 0
    semantic_findings: list[AuditFinding] = field(default_factory=list)
    semantic_reports: list[dict[str, Any]] = field(default_factory=list)
    release_highlights: list[dict[str, Any]] = field(default_factory=list)
    json_findings: list[AuditFinding] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def arithmetic_status(self) -> str:
        if self.arithmetic_findings:
            return "FAIL"
        if self.arithmetic_checks == 0:
            return "UNVERIFIED_SCHEMA"
        return "PASS"

    @property
    def all_findings(self) -> list[AuditFinding]:
        return (
            self.json_findings
            + self.path_leaks
            + self.arithmetic_findings
            + self.vision_findings
            + self.semantic_findings
        )

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.all_findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.all_findings if f.severity == "warning")

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "category": self.category,
            "passed": self.passed,
            "strict_json_ok": self.strict_json_ok,
            "path_leak_count": len(self.path_leaks),
            "arithmetic_status": self.arithmetic_status,
            "arithmetic_checks": self.arithmetic_checks,
            "arithmetic_passed": self.arithmetic_passed,
            "arithmetic_discrepancy_count": len(self.arithmetic_findings),
            "verified_metrics": self.verified_metrics,
            "vision_checked": self.vision_checked,
            "vision_checks": self.vision_checks,
            "vision_violation_count": len(self.vision_findings),
            "semantic_checked": self.semantic_checked,
            "semantic_checks": self.semantic_checks,
            "semantic_error_count": sum(1 for f in self.semantic_findings if f.severity == "error"),
            "semantic_warning_count": sum(1 for f in self.semantic_findings if f.severity == "warning"),
            "semantic_reports": self.semantic_reports,
            "release_highlights": self.release_highlights,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "metadata": self.metadata,
            "findings": [f.to_dict() for f in self.all_findings],
        }


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def parse_json_strict(raw_text: str) -> Any:
    """Parse JSON rejecting NaN, Infinity, and -Infinity."""
    data = json.loads(raw_text, parse_constant=_reject_non_finite_constant)
    _verify_all_floats_finite(data, "$")
    return data


def _verify_all_floats_finite(obj: Any, loc: str) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {loc}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _verify_all_floats_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _verify_all_floats_finite(item, f"{loc}[{idx}]")


def classify_receipt(rel_path: str) -> str:
    name = Path(rel_path).name.lower()
    for category, tokens in _CATEGORY_RULES:
        if any(tok in name for tok in tokens):
            return category
    return "Other Post-v2.10 Receipts"


def _redact_snippet(text: str, max_len: int = 120) -> str:
    flat = " ".join(text.split())
    if len(flat) <= max_len:
        return flat
    return flat[: max_len - 3] + "..."


def scan_path_leaks(obj: Any, loc: str = "$") -> list[AuditFinding]:
    """Recursively scan JSON strings and keys for absolute local user/mount paths."""
    findings: list[AuditFinding] = []

    def _check_str(val: str, where: str) -> None:
        for leak_kind, pattern in _PATH_LEAK_PATTERNS:
            m = pattern.search(val)
            if m:
                findings.append(
                    AuditFinding(
                        check="path_leak",
                        severity="error",
                        location=where,
                        message=f"Local absolute path leak ({leak_kind}): {m.group(0)}",
                        details={"leak_kind": leak_kind, "match": m.group(0), "sample": _redact_snippet(val)},
                    )
                )
                return

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, str):
            _check_str(node, path)
        elif isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str):
                    _check_str(k, f"{path}.<key:{k[:40]}>")
                _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _walk(item, f"{path}[{i}]")

    _walk(obj, loc)
    return findings


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _extract_req_completion_tokens(rec: dict[str, Any]) -> int | None:
    for key in ("completion_tokens", "ct", "out_tokens", "output_tokens", "gen_tokens"):
        val = rec.get(key)
        if _is_int(val) and val >= 0:
            return int(val)
    usage = rec.get("usage")
    if isinstance(usage, dict):
        val = usage.get("completion_tokens")
        if _is_int(val) and val >= 0:
            return int(val)
    return None


def _extract_req_prompt_tokens(rec: dict[str, Any]) -> int | None:
    for key in ("prompt_tokens", "pt", "in_tokens", "input_tokens"):
        val = rec.get(key)
        if _is_int(val) and val >= 0:
            return int(val)
    usage = rec.get("usage")
    if isinstance(usage, dict):
        val = usage.get("prompt_tokens")
        if _is_int(val) and val >= 0:
            return int(val)
    return None


def _extract_req_passed(rec: dict[str, Any]) -> bool | None:
    for key in ("passed", "pass", "ok", "graded_pass"):
        val = rec.get(key)
        if isinstance(val, bool):
            return val
    return None


def _extract_req_http_status(rec: dict[str, Any]) -> int | None:
    for key in ("http_status", "status_code", "http"):
        val = rec.get(key)
        if _is_int(val):
            return int(val)
    return None


def _extract_req_has_error(rec: dict[str, Any]) -> bool | None:
    if "error" in rec:
        err = rec["error"]
        if err is None or err == "" or err is False:
            return False
        return True
    if "fail_reason" in rec:
        fr = rec["fail_reason"]
        if fr is None or fr == "":
            return False
        return True
    return None


def _first_present_num(container: dict[str, Any], keys: tuple[str, ...]) -> tuple[str, float] | None:
    for key in keys:
        if key in container and _is_num(container[key]):
            return key, float(container[key])
    return None


def _all_present_nums(container: dict[str, Any], keys: tuple[str, ...]) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for key in keys:
        if key in container and _is_num(container[key]):
            out.append((key, float(container[key])))
    return out


def _all_present_ints(container: dict[str, Any], keys: tuple[str, ...]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for key in keys:
        if key in container and _is_int(container[key]):
            out.append((key, int(container[key])))
    return out


_TOTAL_REQ_KEYS = ("total_count", "total_reqs", "total_requests", "n_requests")
_CT_SUM_KEYS = ("total_completion_tokens", "sum_completion_tokens", "completion_tokens_total", "total_ct")
_PT_SUM_KEYS = ("total_prompt_tokens", "sum_prompt_tokens", "prompt_tokens_total", "total_pt")
_WALL_S_KEYS = ("burst_wall_s", "wall_s", "elapsed_s", "total_wall_s")
_COMPLETION_RATE_KEYS = (
    "aggregate_tok_s",
    "aggregate_completion_tok_s",
    "agg_completion_tok_s",
    "agg_decode_goodput_tok_s",
    "agg_tok_s",
    "goodput_tok_s",
    "completion_goodput_tok_s",
    "aggregate_usage_tok_s",
    "completion_tok_s",
)
# Note: prompt aggregate rate = sum(prompt_tokens) / wall_s (end-to-end input goodput, NOT isolated prefill rate).
_PROMPT_RATE_KEYS = (
    "agg_prompt_tok_s",
    "aggregate_prompt_tok_s",
    "prompt_goodput_tok_s",
    "e2e_input_goodput_tok_s",
)
_PASS_COUNT_KEYS = ("pass_count", "passed_count", "ok_count", "graded_pass_count")
_HTTP_200_KEYS = ("http_200_count", "http_ok_count")
_ERROR_COUNT_KEYS = ("error_count", "failed_count", "client_errors")


def _check_duplicate_aliases_consistent(
    matches: list[tuple[str, float]] | list[tuple[str, int]],
    loc: str,
    label: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    *,
    is_float: bool = False,
) -> None:
    """Reject contradictory duplicate aliases on the same container (#799)."""
    if len(matches) < 2:
        return
    k0, v0 = matches[0]
    for k_i, v_i in matches[1:]:
        stats["checks"] += 1
        if is_float:
            tol = max(0.05, 0.005 * max(abs(float(v0)), abs(float(v_i))))
            ok = abs(float(v_i) - float(v0)) <= tol
        else:
            ok = int(v_i) == int(v0)
        if ok:
            stats["passed"] += 1
        else:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.{k_i}",
                    message=f"Contradictory duplicate {label} aliases: {k0}={v0} vs {k_i}={v_i}",
                    details={"first_key": k0, "first_value": v0, "other_key": k_i, "other_value": v_i},
                )
            )


def _check_rate_aliases(
    container: dict[str, Any],
    rate_keys: tuple[str, ...],
    wall_matches: list[tuple[str, float]],
    token_sum: int,
    loc: str,
    metric_label: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Verify EVERY present rate alias against token_sum / wall_s; fail invalid/missing wall if rate asserted."""
    rate_matches = _all_present_nums(container, rate_keys)
    if not rate_matches:
        return
    _check_duplicate_aliases_consistent(rate_matches, loc, metric_label, stats, findings, is_float=True)

    # Check whether wall denominator is missing or non-positive when a rate is asserted (#799).
    valid_walls = [(wk, wv) for wk, wv in wall_matches if wv > 0.0]
    if not valid_walls:
        for rk, rv in rate_matches:
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.{rk}",
                    message=(
                        f"Asserted {metric_label} ({rk}={rv}) has missing or non-positive wall denominator "
                        f"(observed walls={wall_matches})"
                    ),
                    details={"reported": rv, "walls": wall_matches},
                )
            )
        return

    wall_key, wall_s = valid_walls[0]
    recomputed = token_sum / wall_s
    for rk, reported in rate_matches:
        tol = max(0.05, 0.005 * abs(reported))
        stats["checks"] += 1
        if abs(recomputed - reported) <= tol:
            stats["passed"] += 1
            verified.append({
                "location": f"{loc}.{rk}",
                "metric": metric_label,
                "reported": reported,
                "recomputed": round(recomputed, 4),
            })
        else:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.{rk}",
                    message=(
                        f"{metric_label} mismatch: reported {reported:.4f} != "
                        f"{token_sum}/{wall_key} ({wall_s:.4f}s) = {recomputed:.4f}"
                    ),
                    details={
                        "reported": reported,
                        "recomputed": round(recomputed, 6),
                        "token_sum": token_sum,
                        "wall_s": wall_s,
                        "tolerance": round(tol, 6),
                    },
                )
            )


def _derive_summary_prefixes(top_container_key: str) -> list[str]:
    """Derive matching top-level `$.summary` prefixes for a top-level raw container key (#799)."""
    if top_container_key == "raw":
        return [""]
    prefixes: list[str] = []
    # Strip common raw/hash/qualifier suffixes cleanly.
    candidates = [top_container_key]
    for suffix in ("_raw", "_unstaggered"):
        if top_container_key.endswith(suffix):
            candidates.append(top_container_key[: -len(suffix)])
    # Also strip trailing `_<8-hex>` commit suffix (e.g. pre_fix_15ms_staggered_bf705ae6 -> pre_fix_15ms_staggered)
    m_hex = re.match(r"^(.+)_[0-9a-f]{7,12}$", top_container_key)
    if m_hex:
        candidates.append(m_hex.group(1))
    for c in candidates:
        pref = c if c.endswith("_") else f"{c}_"
        if pref not in prefixes:
            prefixes.append(pref)
    return prefixes


def _extract_prefixed_summary_view(top_summary: dict[str, Any], prefixes: list[str]) -> tuple[dict[str, Any], dict[str, str]]:
    """Build a normalized dict of matching summary keys plus map normalized_key -> original summary key."""
    view: dict[str, Any] = {}
    orig_key_map: dict[str, str] = {}
    all_target_keys = (
        _TOTAL_REQ_KEYS
        + _CT_SUM_KEYS
        + _PT_SUM_KEYS
        + _WALL_S_KEYS
        + _COMPLETION_RATE_KEYS
        + _PROMPT_RATE_KEYS
        + _PASS_COUNT_KEYS
        + _HTTP_200_KEYS
        + _ERROR_COUNT_KEYS
        + ("pass",)
    )
    for pref in prefixes:
        for base_k in all_target_keys:
            full_k = f"{pref}{base_k}"
            if full_k in top_summary and base_k not in view:
                view[base_k] = top_summary[full_k]
                orig_key_map[base_k] = full_k
    return view, orig_key_map


def _recompute_container_vs_records(
    container: dict[str, Any],
    records: list[dict[str, Any]],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
    extra_summary: dict[str, Any] | None = None,
    summary_key_map: dict[str, str] | None = None,
    summary_loc: str = "$.summary",
) -> None:
    """Recompute totals, pass/HTTP/error counts, and ALL completion & prompt aggregate rate aliases."""
    if not records:
        return
    has_req_signal = any(
        _extract_req_completion_tokens(r) is not None
        or _extract_req_prompt_tokens(r) is not None
        or _extract_req_passed(r) is not None
        or _extract_req_http_status(r) is not None
        for r in records
    )
    if not has_req_signal:
        return

    n = len(records)
    # 1. Total count checks (all present aliases)
    total_matches = _all_present_ints(container, _TOTAL_REQ_KEYS)
    _check_duplicate_aliases_consistent(total_matches, loc, "total_reqs", stats, findings)
    for k, reported_total in total_matches:
        stats["checks"] += 1
        if reported_total == n:
            stats["passed"] += 1
            verified.append({"location": f"{loc}.{k}", "metric": "total_reqs", "reported": reported_total, "recomputed": n})
        else:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.{k}",
                    message=f"Total count mismatch: reported {reported_total} != len(records) {n}",
                    details={"reported": reported_total, "recomputed": n},
                )
            )

    # Wall denominators (check all aliases + consistency with burst_wall_ms when both present)
    wall_matches = _all_present_nums(container, _WALL_S_KEYS)
    _check_duplicate_aliases_consistent(wall_matches, loc, "wall_s", stats, findings, is_float=True)
    if wall_matches and "burst_wall_ms" in container and _is_num(container["burst_wall_ms"]):
        w_ms = float(container["burst_wall_ms"]) / 1000.0
        _check_duplicate_aliases_consistent(
            [wall_matches[0], ("burst_wall_ms/1000", w_ms)], loc, "wall_s", stats, findings, is_float=True
        )

    # 2. Completion token sum + ALL completion rate aliases (fail closed if numeric metrics asserted with incomplete raw counts!)
    cts = [_extract_req_completion_tokens(r) for r in records]
    missing_ct_indices = [idx for idx, v in enumerate(cts) if v is None]
    sum_ct: int | None = sum(int(v) for v in cts if v is not None) if not missing_ct_indices else None
    ct_matches = _all_present_ints(container, _CT_SUM_KEYS)
    ct_rate_matches = _all_present_nums(container, _COMPLETION_RATE_KEYS)
    if sum_ct is not None:
        _check_duplicate_aliases_consistent(ct_matches, loc, "total_completion_tokens", stats, findings)
        for k, reported_ct in ct_matches:
            stats["checks"] += 1
            if reported_ct == sum_ct:
                stats["passed"] += 1
                verified.append({"location": f"{loc}.{k}", "metric": "total_completion_tokens", "reported": reported_ct, "recomputed": sum_ct})
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.{k}",
                        message=f"Completion token sum mismatch: reported {reported_ct} != sum(ct) {sum_ct}",
                        details={"reported": reported_ct, "recomputed": sum_ct},
                    )
                )
        _check_rate_aliases(
            container,
            _COMPLETION_RATE_KEYS,
            wall_matches,
            sum_ct,
            loc,
            "aggregate_completion_tok_s",
            stats,
            findings,
            verified,
        )
    else:
        for k, rep_val in (*ct_matches, *ct_rate_matches):
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.{k}",
                    message=(
                        f"Asserted numeric completion metric {k}={rep_val} cannot be verified: "
                        f"{len(missing_ct_indices)}/{n} request record(s) have missing/null/malformed completion_tokens"
                    ),
                    details={"reported": rep_val, "missing_indices": missing_ct_indices[:8], "total_records": n},
                )
            )

    # 2b. Prompt token sum + ALL prompt end-to-end input goodput rate aliases (NOT isolated prefill!)
    pts = [_extract_req_prompt_tokens(r) for r in records]
    missing_pt_indices = [idx for idx, v in enumerate(pts) if v is None]
    sum_pt: int | None = sum(int(v) for v in pts if v is not None) if not missing_pt_indices else None
    pt_matches = _all_present_ints(container, _PT_SUM_KEYS)
    pt_rate_matches = _all_present_nums(container, _PROMPT_RATE_KEYS)
    if sum_pt is not None:
        _check_duplicate_aliases_consistent(pt_matches, loc, "total_prompt_tokens", stats, findings)
        for k, reported_pt in pt_matches:
            stats["checks"] += 1
            if reported_pt == sum_pt:
                stats["passed"] += 1
                verified.append({"location": f"{loc}.{k}", "metric": "total_prompt_tokens", "reported": reported_pt, "recomputed": sum_pt})
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.{k}",
                        message=f"Prompt token sum mismatch: reported {reported_pt} != sum(pt) {sum_pt}",
                        details={"reported": reported_pt, "recomputed": sum_pt},
                    )
                )
        _check_rate_aliases(
            container,
            _PROMPT_RATE_KEYS,
            wall_matches,
            sum_pt,
            loc,
            "e2e_input_goodput_tok_s",
            stats,
            findings,
            verified,
        )
    else:
        for k, rep_val in (*pt_matches, *pt_rate_matches):
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.{k}",
                    message=(
                        f"Asserted numeric prompt metric {k}={rep_val} cannot be verified: "
                        f"{len(missing_pt_indices)}/{n} request record(s) have missing/null/malformed prompt_tokens"
                    ),
                    details={"reported": rep_val, "missing_indices": missing_pt_indices[:8], "total_records": n},
                )
            )

    # 3. Pass count checks (all present aliases)
    passes = [_extract_req_passed(r) for r in records]
    recomputed_pass: int | None = sum(1 for v in passes if v is True) if all(v is not None for v in passes) else None
    if recomputed_pass is not None:
        pass_matches = _all_present_ints(container, _PASS_COUNT_KEYS)
        _check_duplicate_aliases_consistent(pass_matches, loc, "pass_count", stats, findings)
        for k, reported_pass in pass_matches:
            stats["checks"] += 1
            if reported_pass == recomputed_pass:
                stats["passed"] += 1
                verified.append({"location": f"{loc}.{k}", "metric": "pass_count", "reported": reported_pass, "recomputed": recomputed_pass})
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.{k}",
                        message=f"Pass count mismatch: reported {reported_pass} != recomputed {recomputed_pass}",
                        details={"reported": reported_pass, "recomputed": recomputed_pass},
                    )
                )

    # 4. HTTP 200 count checks
    statuses = [_extract_req_http_status(r) for r in records]
    recomputed_200: int | None = sum(1 for v in statuses if v == 200) if all(v is not None for v in statuses) else None
    if recomputed_200 is not None:
        http_matches = _all_present_ints(container, _HTTP_200_KEYS)
        _check_duplicate_aliases_consistent(http_matches, loc, "http_200_count", stats, findings)
        for k, reported_200 in http_matches:
            stats["checks"] += 1
            if reported_200 == recomputed_200:
                stats["passed"] += 1
                verified.append({"location": f"{loc}.{k}", "metric": "http_200_count", "reported": reported_200, "recomputed": recomputed_200})
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.{k}",
                        message=f"HTTP 200 count mismatch: reported {reported_200} != recomputed {recomputed_200}",
                        details={"reported": reported_200, "recomputed": recomputed_200},
                    )
                )

    # 5. Error count checks
    errs = [_extract_req_has_error(r) for r in records]
    recomputed_err: int | None = sum(1 for v in errs if v is True) if all(v is not None for v in errs) else None
    if recomputed_err is not None:
        err_matches = _all_present_ints(container, _ERROR_COUNT_KEYS)
        _check_duplicate_aliases_consistent(err_matches, loc, "error_count", stats, findings)
        for k, reported_err in err_matches:
            stats["checks"] += 1
            if reported_err == recomputed_err:
                stats["passed"] += 1
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.{k}",
                        message=f"Error count mismatch: reported {reported_err} != recomputed {recomputed_err}",
                        details={"reported": reported_err, "recomputed": recomputed_err},
                    )
                )

    # 6. Cross-check paired summary block (top-level prefixed/unprefixed `$.summary` OR sibling `burst_summary`)
    if isinstance(extra_summary, dict) and extra_summary:
        kmap = summary_key_map or {}

        def _s_loc(norm_k: str) -> str:
            return f"{summary_loc}.{kmap.get(norm_k, norm_k)}"

        sum_wall_matches = _all_present_nums(extra_summary, _WALL_S_KEYS)
        _check_duplicate_aliases_consistent(sum_wall_matches, summary_loc, "summary_wall_s", stats, findings, is_float=True)
        # If BOTH summary wall and container wall exist, they MUST agree!
        if sum_wall_matches and wall_matches:
            swk, swv = sum_wall_matches[0]
            cwk, cwv = wall_matches[0]
            stats["checks"] += 1
            if abs(swv - cwv) <= max(0.01, 0.002 * max(abs(swv), abs(cwv))):
                stats["passed"] += 1
                verified.append({"location": _s_loc(swk), "metric": "summary_wall_s", "reported": swv, "recomputed": cwv})
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=_s_loc(swk),
                        message=f"Summary wall_s contradicts {loc}.{cwk}: summary={swv} vs raw={cwv}",
                        details={"summary": swv, "raw": cwv},
                    )
                )

        eff_walls = sum_wall_matches if sum_wall_matches else wall_matches

        sum_ct_ints = _all_present_ints(extra_summary, _CT_SUM_KEYS)
        sum_ct_rates = _all_present_nums(extra_summary, _COMPLETION_RATE_KEYS)
        if sum_ct is not None:
            for k, rep_ct in sum_ct_ints:
                stats["checks"] += 1
                if rep_ct == sum_ct:
                    stats["passed"] += 1
                    verified.append({"location": _s_loc(k), "metric": "summary_completion_tokens", "reported": rep_ct, "recomputed": sum_ct})
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=_s_loc(k),
                            message=f"Summary completion token sum mismatch: reported {rep_ct} != sum(ct) {sum_ct}",
                            details={"reported": rep_ct, "recomputed": sum_ct},
                        )
                    )
            if sum_ct_rates:
                # Re-map keys so findings/verified cite exact summary field names!
                remapped = {kmap.get(k, k): v for k, v in sum_ct_rates}
                _check_rate_aliases(
                    remapped,
                    tuple(remapped.keys()),
                    eff_walls,
                    sum_ct,
                    summary_loc,
                    "summary_aggregate_completion_tok_s",
                    stats,
                    findings,
                    verified,
                )
        else:
            for k, rep_val in (*sum_ct_ints, *sum_ct_rates):
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=_s_loc(k),
                        message=(
                            f"Asserted summary completion metric {_s_loc(k)}={rep_val} cannot be verified: "
                            f"{len(missing_ct_indices)}/{n} request record(s) have missing/null/malformed completion_tokens"
                        ),
                        details={"reported": rep_val, "missing_indices": missing_ct_indices[:8], "total_records": n},
                    )
                )

        sum_pt_ints = _all_present_ints(extra_summary, _PT_SUM_KEYS)
        sum_pt_rates = _all_present_nums(extra_summary, _PROMPT_RATE_KEYS)
        if sum_pt is not None:
            for k, rep_pt in sum_pt_ints:
                stats["checks"] += 1
                if rep_pt == sum_pt:
                    stats["passed"] += 1
                    verified.append({"location": _s_loc(k), "metric": "summary_prompt_tokens", "reported": rep_pt, "recomputed": sum_pt})
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=_s_loc(k),
                            message=f"Summary prompt token sum mismatch: reported {rep_pt} != sum(pt) {sum_pt}",
                            details={"reported": rep_pt, "recomputed": sum_pt},
                        )
                    )
            if sum_pt_rates:
                remapped_p = {kmap.get(k, k): v for k, v in sum_pt_rates}
                _check_rate_aliases(
                    remapped_p,
                    tuple(remapped_p.keys()),
                    eff_walls,
                    sum_pt,
                    summary_loc,
                    "summary_e2e_input_goodput_tok_s",
                    stats,
                    findings,
                    verified,
                )
        else:
            for k, rep_val in (*sum_pt_ints, *sum_pt_rates):
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=_s_loc(k),
                        message=(
                            f"Asserted summary prompt metric {_s_loc(k)}={rep_val} cannot be verified: "
                            f"{len(missing_pt_indices)}/{n} request record(s) have missing/null/malformed prompt_tokens"
                        ),
                        details={"reported": rep_val, "missing_indices": missing_pt_indices[:8], "total_records": n},
                    )
                )

        if recomputed_pass is not None:
            for k, rep_pass in _all_present_ints(extra_summary, _PASS_COUNT_KEYS):
                stats["checks"] += 1
                if rep_pass == recomputed_pass:
                    stats["passed"] += 1
                    verified.append({"location": _s_loc(k), "metric": "summary_pass_count", "reported": rep_pass, "recomputed": recomputed_pass})
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=_s_loc(k),
                            message=f"Summary pass count mismatch: reported {rep_pass} != recomputed {recomputed_pass}",
                            details={"reported": rep_pass, "recomputed": recomputed_pass},
                        )
                    )
            # Check string `"K/N"` summary pass ratio (e.g. `part2_dp6_pass = "6/6"`, `post_fix_barrier48_pass = "48/48"`)
            if isinstance(extra_summary.get("pass"), str):
                m_ratio = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", extra_summary["pass"])
                if m_ratio:
                    rep_p, rep_n = int(m_ratio.group(1)), int(m_ratio.group(2))
                    stats["checks"] += 1
                    if rep_p == recomputed_pass and rep_n == n:
                        stats["passed"] += 1
                        verified.append({
                            "location": _s_loc("pass"),
                            "metric": "summary_pass_ratio",
                            "reported": extra_summary["pass"],
                            "recomputed": f"{recomputed_pass}/{n}",
                        })
                    else:
                        findings.append(
                            AuditFinding(
                                check="arithmetic",
                                severity="error",
                                location=_s_loc("pass"),
                                message=f"Summary pass ratio mismatch: reported {extra_summary['pass']!r} != {recomputed_pass}/{n}",
                                details={"reported": extra_summary["pass"], "recomputed": f"{recomputed_pass}/{n}"},
                            )
                        )

        if recomputed_200 is not None:
            for k, rep_200 in _all_present_ints(extra_summary, _HTTP_200_KEYS):
                stats["checks"] += 1
                if rep_200 == recomputed_200:
                    stats["passed"] += 1
                    verified.append({"location": _s_loc(k), "metric": "summary_http_200_count", "reported": rep_200, "recomputed": recomputed_200})
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=_s_loc(k),
                            message=f"Summary HTTP 200 count mismatch: reported {rep_200} != recomputed {recomputed_200}",
                            details={"reported": rep_200, "recomputed": recomputed_200},
                        )
                    )


def _verify_close(
    reported: float,
    recomputed: float,
    tol: float,
    loc: str,
    metric: str,
    detail_msg: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    stats["checks"] += 1
    if abs(recomputed - reported) <= tol:
        stats["passed"] += 1
        verified.append({
            "location": loc,
            "metric": metric,
            "reported": reported,
            "recomputed": round(recomputed, 4),
        })
    else:
        findings.append(
            AuditFinding(
                check="arithmetic",
                severity="error",
                location=loc,
                message=f"{metric} mismatch: {detail_msg} (reported {reported:.4f} != recomputed {recomputed:.4f})",
                details={
                    "reported": reported,
                    "recomputed": round(recomputed, 6),
                    "tolerance": round(tol, 6),
                },
            )
        )


_SHARED_TURN_TELEMETRY_KEYS: tuple[str, ...] = (
    "req_id",
    "label",
    "turn",
    "http_status",
    "pass",
    "finish_reason",
    "prompt_tokens",
    "cached_tokens",
    "cached_pct",
    "x_arcane_prefix_restored",
    "completion_tokens",
    "ttft_ms",
    "decode_span_ms",
    "total_ms",
    "sustained_decode_tok_s_excl_first",
    "response_text",
    "content",
    "tool_name",
    "tool_args",
)


def _telemetry_values_equal(a: Any, b: Any) -> bool:
    """Strict type-safe equality for cross-copy turn telemetry (bool != int; finite floats exact to 1e-9)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if _is_int(a) and _is_int(b):
        return int(a) == int(b)
    if _is_num(a) and _is_num(b):
        return abs(float(a) - float(b)) <= 1e-9
    return type(a) is type(b) and a == b


def _canonical_rung_turns(node: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Return canonical 1-indexed turn map used identically by arithmetic checks and --summary-md headlines."""
    trace = node.get("all_turns_trace")
    if isinstance(trace, list) and trace and all(isinstance(r, dict) for r in trace):
        return {idx + 1: row for idx, row in enumerate(trace)}

    cold = node.get("cold_audit_turn")
    turns = node.get("turns")
    if isinstance(cold, dict) and isinstance(turns, list) and all(isinstance(r, dict) for r in turns):
        out: dict[int, dict[str, Any]] = {1: cold}
        for idx, row in enumerate(turns):
            out[idx + 2] = row
        return out

    if isinstance(turns, list) and turns and all(isinstance(r, dict) for r in turns):
        out = {}
        for idx, row in enumerate(turns):
            tnum = row.get("turn") if _is_int(row.get("turn")) and int(row["turn"]) >= 1 else idx + 1
            out[int(tnum)] = row
        return out
    return {}


def _check_single_turn_arithmetic(
    t: dict[str, Any],
    tloc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Validate single-turn timing, sustained decode, cached_tokens bounds, and cached_pct."""
    ttft_ms = t.get("ttft_ms")
    dec_ms = t.get("decode_span_ms")
    total_ms = t.get("total_ms")
    if _is_num(ttft_ms) and _is_num(dec_ms) and _is_num(total_ms):
        recomp_total = float(ttft_ms) + float(dec_ms)
        _verify_close(
            float(total_ms),
            recomp_total,
            max(1.0, 0.01 * abs(float(total_ms))),
            f"{tloc}.total_ms",
            "turn_total_ms",
            "ttft_ms + decode_span_ms",
            stats,
            findings,
            verified,
        )

    if "sustained_decode_tok_s_excl_first" in t and _is_num(t["sustained_decode_tok_s_excl_first"]):
        rep_dec = float(t["sustained_decode_tok_s_excl_first"])
        ct = _extract_req_completion_tokens(t)
        if ct is None or ct <= 1 or not _is_num(dec_ms) or float(dec_ms) <= 0.0:
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{tloc}.sustained_decode_tok_s_excl_first",
                    message=(
                        f"Asserted sustained_decode_tok_s_excl_first={rep_dec} has invalid "
                        f"completion_tokens ({ct}) or decode_span_ms ({dec_ms})"
                    ),
                    details={"reported": rep_dec, "completion_tokens": ct, "decode_span_ms": dec_ms},
                )
            )
        else:
            recomp_dec = (ct - 1) / (float(dec_ms) / 1000.0)
            _verify_close(
                rep_dec,
                recomp_dec,
                max(0.1, 0.005 * abs(rep_dec)),
                f"{tloc}.sustained_decode_tok_s_excl_first",
                "turn_sustained_decode_tok_s",
                f"({ct}-1)/({float(dec_ms):.2f}ms/1000)",
                stats,
                findings,
                verified,
            )

    if "e2e_prefill_tok_s" in t and t["e2e_prefill_tok_s"] is not None:
        raw_epf = t["e2e_prefill_tok_s"]
        pt_epf = _extract_req_prompt_tokens(t)
        if not _is_num(raw_epf) or float(raw_epf) <= 0.0 or pt_epf is None or pt_epf <= 0 or not _is_num(ttft_ms) or float(ttft_ms) <= 0.0:
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{tloc}.e2e_prefill_tok_s",
                    message=(
                        f"Asserted e2e_prefill_tok_s={raw_epf!r} has invalid prompt_tokens ({pt_epf}) or ttft_ms ({ttft_ms})"
                    ),
                )
            )
        else:
            recomp_epf = pt_epf / (float(ttft_ms) / 1000.0)
            _verify_close(
                float(raw_epf),
                recomp_epf,
                max(0.5, 0.005 * abs(float(raw_epf))),
                f"{tloc}.e2e_prefill_tok_s",
                "turn_e2e_prefill_tok_s",
                f"{pt_epf}/({float(ttft_ms):.2f}ms/1000)",
                stats,
                findings,
                verified,
            )

    # #799 comment #4: validate 0 <= cached_tokens <= prompt_tokens whenever cached_tokens
    # is asserted, INDEPENDENT of whether cached_pct is numeric, null, or omitted, and reject
    # non-numeric non-null cached_pct values (e.g. strings/booleans).
    pt = _extract_req_prompt_tokens(t)
    has_ctok = "cached_tokens" in t and t.get("cached_tokens") is not None
    ctok = t.get("cached_tokens")
    ctok_valid = False
    if has_ctok:
        stats["checks"] += 1
        if not _is_int(ctok) or int(ctok) < 0 or pt is None or pt < 0 or int(ctok) > pt:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{tloc}.cached_tokens",
                    message=(
                        f"Asserted cached_tokens={ctok!r} violates bounds against prompt_tokens ({pt!r}); "
                        "must be an integer satisfying 0 <= cached_tokens <= prompt_tokens"
                    ),
                    details={"cached_tokens": ctok, "prompt_tokens": pt},
                )
            )
        else:
            ctok_valid = True
            stats["passed"] += 1
            verified.append({
                "location": f"{tloc}.cached_tokens",
                "metric": "turn_cached_tokens_bounds",
                "reported": int(ctok),
                "recomputed": int(ctok),
            })

    if "cached_pct" in t and t["cached_pct"] is not None:
        raw_cp = t["cached_pct"]
        if not _is_num(raw_cp):
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{tloc}.cached_pct",
                    message=f"Asserted non-numeric cached_pct={raw_cp!r} (must be finite number or null)",
                    details={"reported": raw_cp},
                )
            )
        else:
            rep_cp = float(raw_cp)
            if (
                pt is None
                or pt <= 0
                or not ctok_valid
                or rep_cp < 0.0
                or rep_cp > 100.0 + 1e-6
            ):
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{tloc}.cached_pct",
                        message=(
                            f"Asserted cached_pct={rep_cp} has invalid or out-of-range "
                            f"prompt_tokens ({pt}) / cached_tokens ({ctok}; must satisfy 0 <= cached_tokens <= prompt_tokens)"
                        ),
                    )
                )
            else:
                recomp_cp = 100.0 * int(ctok) / pt
                _verify_close(
                    rep_cp,
                    recomp_cp,
                    0.15,
                    f"{tloc}.cached_pct",
                    "turn_cached_pct",
                    f"100*{ctok}/{pt}",
                    stats,
                    findings,
                    verified,
                )


def _check_rung_cross_copy_consistency(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Enforce exact cross-copy telemetry equality across all_turns_trace, cold_audit_turn, and turns (#799)."""
    trace_raw = node.get("all_turns_trace")
    if not isinstance(trace_raw, list):
        return

    cold_raw = node.get("cold_audit_turn")
    turns_raw = node.get("turns")
    has_copies = isinstance(cold_raw, dict) or isinstance(turns_raw, list)
    if not has_copies:
        return

    # 1. Index all_turns_trace by unique non-empty req_id
    trace_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    for idx, row in enumerate(trace_raw):
        rloc = f"{loc}.all_turns_trace[{idx}]"
        if not isinstance(row, dict):
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=rloc,
                    message=f"all_turns_trace[{idx}] is not an object (got {type(row).__name__})",
                )
            )
            continue
        rid = row.get("req_id")
        stats["checks"] += 1
        if not isinstance(rid, str) or not rid.strip():
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{rloc}.req_id",
                    message=f"Missing or invalid req_id in all_turns_trace[{idx}]: {rid!r}",
                )
            )
            continue
        if rid in trace_by_id:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{rloc}.req_id",
                    message=f"Duplicate req_id {rid!r} in all_turns_trace (first at {trace_by_id[rid][0]})",
                )
            )
            continue
        stats["passed"] += 1
        trace_by_id[rid] = (rloc, row)

    # 2. Index copy rows (cold_audit_turn + turns) by unique non-empty req_id
    copy_entries: list[tuple[str, Any]] = []
    if cold_raw is not None:
        copy_entries.append((f"{loc}.cold_audit_turn", cold_raw))
    if isinstance(turns_raw, list):
        for idx, row in enumerate(turns_raw):
            copy_entries.append((f"{loc}.turns[{idx}]", row))

    copy_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    for cloc, row in copy_entries:
        if not isinstance(row, dict):
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=cloc,
                    message=f"Cross-copy turn row at {cloc} is not an object (got {type(row).__name__})",
                )
            )
            continue
        rid = row.get("req_id")
        stats["checks"] += 1
        if not isinstance(rid, str) or not rid.strip():
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{cloc}.req_id",
                    message=f"Missing or invalid req_id in {cloc}: {rid!r}",
                )
            )
            continue
        if rid in copy_by_id:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{cloc}.req_id",
                    message=f"Duplicate req_id {rid!r} across cold_audit_turn/turns (first at {copy_by_id[rid][0]})",
                )
            )
            continue
        stats["passed"] += 1
        copy_by_id[rid] = (cloc, row)

    # 3. Require exact set equality between all_turns_trace req_ids and {cold_audit_turn} U turns req_ids
    for rid, (cloc, _) in copy_by_id.items():
        stats["checks"] += 1
        if rid not in trace_by_id:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=cloc,
                    message=f"Copy row req_id={rid!r} is missing from {loc}.all_turns_trace",
                )
            )
        else:
            stats["passed"] += 1

    for rid, (tloc, _) in trace_by_id.items():
        stats["checks"] += 1
        if rid not in copy_by_id:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=tloc,
                    message=f"Trace row req_id={rid!r} is missing from {loc}.cold_audit_turn / {loc}.turns",
                )
            )
        else:
            stats["passed"] += 1

    # 4. Require exact equality on EVERY shared telemetry field for each matched req_id
    for rid, (cloc, crow) in copy_by_id.items():
        if rid not in trace_by_id:
            continue
        tloc, trow = trace_by_id[rid]
        mismatches: list[str] = []
        for field_k in _SHARED_TURN_TELEMETRY_KEYS:
            in_c = field_k in crow
            in_t = field_k in trow
            if not in_c and not in_t:
                continue
            stats["checks"] += 1
            if in_c != in_t:
                mismatches.append(f"{field_k}(copy={crow.get(field_k)!r} vs trace={trow.get(field_k)!r})")
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{cloc}.{field_k}",
                        message=(
                            f"Cross-copy telemetry presence mismatch for req_id={rid!r}: "
                            f"{cloc} has {field_k}={in_c}, {tloc} has {field_k}={in_t}"
                        ),
                    )
                )
            elif not _telemetry_values_equal(crow[field_k], trow[field_k]):
                mismatches.append(f"{field_k}({crow[field_k]!r}!={trow[field_k]!r})")
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{cloc}.{field_k}",
                        message=(
                            f"Cross-copy telemetry mismatch for req_id={rid!r}: "
                            f"{cloc}.{field_k}={crow[field_k]!r} != {tloc}.{field_k}={trow[field_k]!r}"
                        ),
                        details={"req_id": rid, "copy": crow[field_k], "trace": trow[field_k]},
                    )
                )
            else:
                stats["passed"] += 1
        if not mismatches:
            verified.append({
                "location": cloc,
                "metric": "cross_copy_telemetry_eq_trace",
                "reported": rid,
                "recomputed": rid,
            })


def _check_multiturn_agent_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Verify multi-turn agent receipts (`turns`, `cold_audit_turn`, `all_turns_trace`, and TTFT speedups)."""
    turns = node.get("turns")
    trace_turns = node.get("all_turns_trace")
    cold_turn = node.get("cold_audit_turn")
    has_turns = isinstance(turns, list) and bool(turns) and all(isinstance(t, dict) for t in turns)
    has_trace = isinstance(trace_turns, list) and bool(trace_turns) and all(isinstance(t, dict) for t in trace_turns)
    has_cold = isinstance(cold_turn, dict)
    if not (has_turns or has_trace or has_cold):
        return

    turn_by_num: dict[int, dict[str, Any]] = {}
    if has_turns:
        for idx, t in enumerate(turns):
            tloc = f"{loc}.turns[{idx}]"
            tnum = t.get("turn") if _is_int(t.get("turn")) else idx + 1
            turn_by_num[int(tnum)] = t
            _check_single_turn_arithmetic(t, tloc, stats, findings, verified)

    if has_cold:
        _check_single_turn_arithmetic(cold_turn, f"{loc}.cold_audit_turn", stats, findings, verified)

    if has_trace:
        for idx, t in enumerate(trace_turns):
            _check_single_turn_arithmetic(t, f"{loc}.all_turns_trace[{idx}]", stats, findings, verified)

    # Enforce exact cross-copy equality across all_turns_trace, cold_audit_turn, and turns (#799)
    _check_rung_cross_copy_consistency(node, loc, stats, findings, verified)

    # ttft_speedups_vs_t1_cold (e.g., Wave EC 64K/252K/EP4 & Wave EE 504K)
    sp_cold = node.get("ttft_speedups_vs_t1_cold")
    if isinstance(sp_cold, dict):
        t1 = turn_by_num.get(1)
        t1_ttft = float(t1["ttft_ms"]) if isinstance(t1, dict) and _is_num(t1.get("ttft_ms")) else None
        for sk, sval in sp_cold.items():
            m = re.fullmatch(r"t(\d+)_speedup_vs_t1_cold", str(sk))
            if not m or sval is None:
                continue
            tk_num = int(m.group(1))
            if tk_num < 1 or not _is_num(sval) or float(sval) <= 0.0:
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.ttft_speedups_vs_t1_cold.{sk}",
                        message=f"Invalid asserted {sk}={sval!r} (turn index must be >= 1 and value must be a finite positive number)",
                    )
                )
                continue
            tk = turn_by_num.get(tk_num)
            tk_ttft = float(tk["ttft_ms"]) if isinstance(tk, dict) and _is_num(tk.get("ttft_ms")) else None
            if t1_ttft is None or t1_ttft <= 0.0 or tk_ttft is None or tk_ttft <= 0.0:
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.ttft_speedups_vs_t1_cold.{sk}",
                        message=f"Asserted {sk}={sval} has invalid T1 ({t1_ttft}) or T{tk_num} ({tk_ttft}) ttft_ms",
                    )
                )
            else:
                recomp_sp = t1_ttft / tk_ttft
                _verify_close(
                    float(sval),
                    recomp_sp,
                    max(0.05, 0.005 * abs(float(sval))),
                    f"{loc}.ttft_speedups_vs_t1_cold.{sk}",
                    "ttft_speedup_vs_t1_cold",
                    f"T1({t1_ttft:.2f}ms)/T{tk_num}({tk_ttft:.2f}ms)",
                    stats,
                    findings,
                    verified,
                )

    # Flat per-rung t<k>_vs_t1_ttft_speedup_x (e.g., #805-verified EP6 256K/504K & EP4 64K/252K rungs)
    # Validate asserted flat speedups independently of numeric type, reject t0 (< 1), and use canonical turns (#799).
    canonical_turns = _canonical_rung_turns(node)
    for sk, sval in node.items():
        m_flat = re.fullmatch(r"t(\d+)_vs_t1_ttft_speedup_x", str(sk))
        if not m_flat or sval is None:
            continue
        tk_num = int(m_flat.group(1))
        if tk_num < 1:
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.{sk}",
                    message=f"Invalid flat speedup turn index t{tk_num} in {sk}={sval!r} (must be >= 1)",
                )
            )
            continue
        if not _is_num(sval) or float(sval) <= 0.0:
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.{sk}",
                    message=f"Invalid non-numeric or non-positive asserted {sk}={sval!r}",
                )
            )
            continue
        t1_src = canonical_turns.get(1)
        tk_src = canonical_turns.get(tk_num)
        t1_ttft = float(t1_src["ttft_ms"]) if isinstance(t1_src, dict) and _is_num(t1_src.get("ttft_ms")) else None
        tk_ttft = float(tk_src["ttft_ms"]) if isinstance(tk_src, dict) and _is_num(tk_src.get("ttft_ms")) else None
        if t1_ttft is None or t1_ttft <= 0.0 or tk_ttft is None or tk_ttft <= 0.0:
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.{sk}",
                    message=f"Asserted {sk}={sval} has invalid T1 ({t1_ttft}) or T{tk_num} ({tk_ttft}) ttft_ms",
                )
            )
        else:
            _verify_close(
                float(sval),
                t1_ttft / tk_ttft,
                max(0.05, 0.005 * abs(float(sval))),
                f"{loc}.{sk}",
                "ttft_speedup_vs_t1_cold",
                f"T1({t1_ttft:.2f}ms)/T{tk_num}({tk_ttft:.2f}ms)",
                stats,
                findings,
                verified,
            )

    # ttft_speedups_vs_projected_cold (e.g., Wave EB/EC unified 4-header session cache)
    # Reconstruct projected_cold_ttft_ms directly from (T1.ttft_ms / T1.prompt_tokens) * T<k>.prompt_tokens
    # so jointly scaling projected TTFT and speedup fails closed (#799 comment #3).
    sp_proj = node.get("ttft_speedups_vs_projected_cold")
    if isinstance(sp_proj, dict):
        t1 = turn_by_num.get(1)
        t1_ttft_raw = t1.get("ttft_ms") if isinstance(t1, dict) else None
        t1_ttft = float(t1_ttft_raw) if _is_num(t1_ttft_raw) and float(t1_ttft_raw) > 0.0 else None
        t1_pt = _extract_req_prompt_tokens(t1) if isinstance(t1, dict) else None
        t1_ms_per_tok = (t1_ttft / t1_pt) if (t1_ttft is not None and t1_pt is not None and t1_pt > 0) else None

        if "t1_ms_per_prompt_tok" in sp_proj and sp_proj.get("t1_ms_per_prompt_tok") is not None:
            rep_t1_rate = sp_proj.get("t1_ms_per_prompt_tok")
            if not _is_num(rep_t1_rate) or t1_ms_per_tok is None:
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.ttft_speedups_vs_projected_cold.t1_ms_per_prompt_tok",
                        message=(
                            f"Asserted t1_ms_per_prompt_tok={rep_t1_rate!r} has invalid T1 "
                            f"ttft_ms ({t1_ttft}) or prompt_tokens ({t1_pt})"
                        ),
                    )
                )
            else:
                _verify_close(
                    float(rep_t1_rate),
                    t1_ms_per_tok,
                    0.005,
                    f"{loc}.ttft_speedups_vs_projected_cold.t1_ms_per_prompt_tok",
                    "t1_ms_per_prompt_tok_measured",
                    f"{t1_ttft:.2f}/{t1_pt}",
                    stats,
                    findings,
                    verified,
                )

        # Collect all turn indices referenced by either projected_cold_ttft_ms or speedup_vs_projected_cold.
        proj_turns: set[int] = set()
        for sk in sp_proj:
            m_p = re.fullmatch(r"t(\d+)_(?:projected_cold_ttft_ms|speedup_vs_projected_cold)", str(sk))
            if m_p:
                proj_turns.add(int(m_p.group(1)))

        for tk_num in sorted(proj_turns):
            proj_key = f"t{tk_num}_projected_cold_ttft_ms"
            sp_key = f"t{tk_num}_speedup_vs_projected_cold"
            tk = turn_by_num.get(tk_num)
            tk_pt = _extract_req_prompt_tokens(tk) if isinstance(tk, dict) else None
            tk_ttft_raw = tk.get("ttft_ms") if isinstance(tk, dict) else None
            tk_ttft = float(tk_ttft_raw) if _is_num(tk_ttft_raw) and float(tk_ttft_raw) > 0.0 else None
            recomp_proj_ms = (
                t1_ms_per_tok * tk_pt
                if (t1_ms_per_tok is not None and tk_pt is not None and tk_pt > 0)
                else None
            )

            if proj_key in sp_proj and sp_proj.get(proj_key) is not None:
                rep_proj = sp_proj.get(proj_key)
                if not _is_num(rep_proj) or float(rep_proj) <= 0.0 or recomp_proj_ms is None:
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.ttft_speedups_vs_projected_cold.{proj_key}",
                            message=(
                                f"Asserted {proj_key}={rep_proj!r} cannot be reconstructed from "
                                f"T1(ttft={t1_ttft}, pt={t1_pt}) and T{tk_num}(pt={tk_pt})"
                            ),
                        )
                    )
                else:
                    _verify_close(
                        float(rep_proj),
                        recomp_proj_ms,
                        max(1.0, 0.005 * abs(recomp_proj_ms)),
                        f"{loc}.ttft_speedups_vs_projected_cold.{proj_key}",
                        "projected_cold_ttft_ms_from_t1",
                        f"projected (T1 {t1_ttft:.2f}ms/{t1_pt})*T{tk_num}({tk_pt} tok)",
                        stats,
                        findings,
                        verified,
                    )

            if sp_key in sp_proj and sp_proj.get(sp_key) is not None:
                rep_sp = sp_proj.get(sp_key)
                if not _is_num(rep_sp) or float(rep_sp) <= 0.0 or recomp_proj_ms is None or tk_ttft is None:
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.ttft_speedups_vs_projected_cold.{sp_key}",
                            message=(
                                f"Asserted {sp_key}={rep_sp!r} has invalid reconstructed projected TTFT "
                                f"({recomp_proj_ms}) or measured T{tk_num} ttft_ms ({tk_ttft})"
                            ),
                        )
                    )
                else:
                    _verify_close(
                        float(rep_sp),
                        recomp_proj_ms / tk_ttft,
                        max(0.05, 0.005 * abs(recomp_proj_ms / tk_ttft)),
                        f"{loc}.ttft_speedups_vs_projected_cold.{sp_key}",
                        "ttft_speedup_vs_projected_cold_from_t1",
                        f"projected({recomp_proj_ms:.2f}ms)/measured_T{tk_num}({tk_ttft:.2f}ms)",
                        stats,
                        findings,
                        verified,
                    )


def _check_baseline_speedups_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Verify baseline-vs-current speedup/delta ratios (e.g., Wave EC 6x Muse 2.55x, Wave DX 48-slot +4.38%)."""
    baselines: dict[str, dict[str, Any]] = {}
    for k, v in node.items():
        if isinstance(v, dict):
            m = re.fullmatch(r"(?:pre_ec_baseline|baseline_ref)_([A-Za-z0-9_]+)", str(k))
            if m:
                baselines[m.group(1)] = v

    if not baselines:
        return

    # Case A: turn_summaries + speedups vs baseline
    ts_list = node.get("turn_summaries")
    speedups = node.get("speedups")
    if isinstance(ts_list, list) and isinstance(speedups, dict):
        turn_map = {int(t["turn"]): t for t in ts_list if isinstance(t, dict) and _is_int(t.get("turn"))}
        for sk, sval in speedups.items():
            if not _is_num(sval):
                continue
            m_ttft = re.fullmatch(r"t(\d+)_vs_([A-Za-z0-9_]+)_ttft_speedup", str(sk))
            if m_ttft and m_ttft.group(2) in baselines:
                tnum = int(m_ttft.group(1))
                b_turn = baselines[m_ttft.group(2)].get(f"t{tnum}")
                c_turn = turn_map.get(tnum)
                b_ms = b_turn.get("mean_ttft_ms") if isinstance(b_turn, dict) else None
                c_ms = c_turn.get("mean_ttft_ms") if isinstance(c_turn, dict) else None
                if not _is_num(b_ms) or not _is_num(c_ms) or float(c_ms) <= 0.0:
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.speedups.{sk}",
                            message=f"Asserted {sk}={sval} has invalid baseline ({b_ms}) or current ({c_ms}) mean_ttft_ms",
                        )
                    )
                else:
                    _verify_close(
                        float(sval),
                        float(b_ms) / float(c_ms),
                        max(0.02, 0.005 * abs(float(sval))),
                        f"{loc}.speedups.{sk}",
                        "ttft_speedup_vs_baseline",
                        f"base_t{tnum}({float(b_ms):.2f}ms)/cur_t{tnum}({float(c_ms):.2f}ms)",
                        stats,
                        findings,
                        verified,
                    )
                continue

            m_wall = re.fullmatch(r"t(\d+)_vs_([A-Za-z0-9_]+)_wall_reduction_pct", str(sk))
            if m_wall and m_wall.group(2) in baselines:
                tnum = int(m_wall.group(1))
                b_turn = baselines[m_wall.group(2)].get(f"t{tnum}")
                c_turn = turn_map.get(tnum)
                b_w = b_turn.get("wall_s") if isinstance(b_turn, dict) else None
                c_w = c_turn.get("wall_s") if isinstance(c_turn, dict) else None
                if not _is_num(b_w) or float(b_w) <= 0.0 or not _is_num(c_w):
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.speedups.{sk}",
                            message=f"Asserted {sk}={sval} has invalid baseline ({b_w}) or current ({c_w}) wall_s",
                        )
                    )
                else:
                    recomp_red = (1.0 - float(c_w) / float(b_w)) * 100.0
                    _verify_close(
                        float(sval),
                        recomp_red,
                        0.15,
                        f"{loc}.speedups.{sk}",
                        "wall_reduction_pct_vs_baseline",
                        f"(1 - {float(c_w):.3f}/{float(b_w):.3f})*100",
                        stats,
                        findings,
                        verified,
                    )

    # Case B: agg_tok_s_delta_pct_vs_<ref> vs baseline_ref_<ref>.agg_tok_s
    cur_rate = _first_present_num(node, _COMPLETION_RATE_KEYS)
    for k, v in node.items():
        m_delta = re.fullmatch(r"agg_tok_s_delta_pct_vs_([A-Za-z0-9_]+)", str(k))
        if not m_delta or not _is_num(v) or m_delta.group(1) not in baselines:
            continue
        base_agg = baselines[m_delta.group(1)].get("agg_tok_s")
        if cur_rate is None or not _is_num(base_agg) or float(base_agg) <= 0.0:
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.{k}",
                    message=f"Asserted {k}={v} has invalid current rate ({cur_rate}) or baseline agg_tok_s ({base_agg})",
                )
            )
        else:
            recomp_pct = ((cur_rate[1] - float(base_agg)) / float(base_agg)) * 100.0
            _verify_close(
                float(v),
                recomp_pct,
                0.15,
                f"{loc}.{k}",
                "agg_tok_s_delta_pct_vs_baseline",
                f"({cur_rate[1]:.2f}-{float(base_agg):.2f})/{float(base_agg):.2f}*100",
                stats,
                findings,
                verified,
            )


def _check_vision_abba_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Verify Wave 3 / Wave 4 ABBA vision summaries against raw ABBA legs and speedup ratios."""
    legs = node.get("legs")
    summ = node.get("summary")
    if isinstance(legs, list) and legs and isinstance(summ, dict):
        if all(isinstance(lg, dict) and isinstance(lg.get("cases"), dict) for lg in legs):
            for res, row in summ.items():
                if not isinstance(row, dict):
                    continue
                rloc = f"{loc}.summary.{res}"
                b_cold: list[float] = []
                n_cold: list[float] = []
                b_seq: list[float] = []
                n_seq: list[float] = []
                for lg in legs:
                    lbl = str(lg.get("label") or lg.get("leg") or "").lower()
                    case = lg["cases"].get(res)
                    if not isinstance(case, dict):
                        continue
                    if lbl.startswith("base"):
                        if _is_num(case.get("encode_cold_ms")):
                            b_cold.append(float(case["encode_cold_ms"]))
                        if _is_num(case.get("seq_burst_reuse_avg_ms")):
                            b_seq.append(float(case["seq_burst_reuse_avg_ms"]))
                    elif lbl.startswith("new"):
                        if _is_num(case.get("encode_cold_ms")):
                            n_cold.append(float(case["encode_cold_ms"]))
                        if _is_num(case.get("seq_burst_reuse_avg_ms")):
                            n_seq.append(float(case["seq_burst_reuse_avg_ms"]))

                for rep_key, vals, metric_name in (
                    ("base_encode_cold_ms", b_cold, "abba_base_encode_cold_ms"),
                    ("new_encode_cold_ms", n_cold, "abba_new_encode_cold_ms"),
                    ("base_seq_avg_ms", b_seq, "abba_base_seq_avg_ms"),
                    ("new_seq_avg_ms", n_seq, "abba_new_seq_avg_ms"),
                ):
                    if rep_key in row and _is_num(row[rep_key]):
                        if not vals:
                            stats["checks"] += 1
                            findings.append(
                                AuditFinding(
                                    check="arithmetic",
                                    severity="error",
                                    location=f"{rloc}.{rep_key}",
                                    message=f"Asserted {rep_key}={row[rep_key]} has no matching raw ABBA leg values",
                                )
                            )
                        else:
                            mean_v = sum(vals) / len(vals)
                            _verify_close(
                                float(row[rep_key]),
                                mean_v,
                                max(0.05, 0.005 * abs(mean_v)),
                                f"{rloc}.{rep_key}",
                                metric_name,
                                f"mean({vals})",
                                stats,
                                findings,
                                verified,
                            )

                # Verify cold_speedup_x and seq_speedup_x / seq_avg_speedup_x
                if "cold_speedup_x" in row and _is_num(row["cold_speedup_x"]):
                    b_v = row.get("base_encode_cold_ms")
                    n_v = row.get("new_encode_cold_ms")
                    if not _is_num(b_v) or not _is_num(n_v) or float(n_v) <= 0.0:
                        stats["checks"] += 1
                        findings.append(
                            AuditFinding(
                                check="arithmetic",
                                severity="error",
                                location=f"{rloc}.cold_speedup_x",
                                message=f"Asserted cold_speedup_x={row['cold_speedup_x']} has invalid base ({b_v}) or new ({n_v}) encode_cold_ms",
                            )
                        )
                    else:
                        _verify_close(
                            float(row["cold_speedup_x"]),
                            float(b_v) / float(n_v),
                            max(0.005, 0.003 * abs(float(row["cold_speedup_x"]))),
                            f"{rloc}.cold_speedup_x",
                            "abba_cold_speedup_x",
                            f"{float(b_v):.3f}/{float(n_v):.3f}",
                            stats,
                            findings,
                            verified,
                        )

                for seq_sp_key in ("seq_speedup_x", "seq_avg_speedup_x"):
                    if seq_sp_key in row and _is_num(row[seq_sp_key]):
                        b_v = row.get("base_seq_avg_ms")
                        n_v = row.get("new_seq_avg_ms")
                        if not _is_num(b_v) or not _is_num(n_v) or float(n_v) <= 0.0:
                            stats["checks"] += 1
                            findings.append(
                                AuditFinding(
                                    check="arithmetic",
                                    severity="error",
                                    location=f"{rloc}.{seq_sp_key}",
                                    message=f"Asserted {seq_sp_key}={row[seq_sp_key]} has invalid base ({b_v}) or new ({n_v}) seq_avg_ms",
                                )
                            )
                        else:
                            _verify_close(
                                float(row[seq_sp_key]),
                                float(b_v) / float(n_v),
                                max(0.005, 0.003 * abs(float(row[seq_sp_key]))),
                                f"{rloc}.{seq_sp_key}",
                                "abba_seq_speedup_x",
                                f"{float(b_v):.3f}/{float(n_v):.3f}",
                                stats,
                                findings,
                                verified,
                            )

    # Also verify lossless anchor token count & digest consistency if present
    if (
        isinstance(node.get("raw_token_ids"), list)
        and _is_int(node.get("tokens_checked"))
    ):
        stats["checks"] += 1
        actual_len = len(node["raw_token_ids"])
        if actual_len == int(node["tokens_checked"]):
            stats["passed"] += 1
            verified.append({
                "location": f"{loc}.tokens_checked",
                "metric": "anchor_tokens_checked",
                "reported": int(node["tokens_checked"]),
                "recomputed": actual_len,
            })
        else:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.tokens_checked",
                    message=f"Anchor tokens_checked mismatch: reported {node['tokens_checked']} != len(raw_token_ids) {actual_len}",
                )
            )
    if (
        isinstance(node.get("expected"), str)
        and isinstance(node.get("actual"), str)
        and isinstance(node.get("exact_match"), bool)
    ):
        stats["checks"] += 1
        expected_bool = node["expected"] == node["actual"]
        if expected_bool == node["exact_match"]:
            stats["passed"] += 1
        else:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.exact_match",
                    message=f"Anchor exact_match={node['exact_match']} contradicts expected==actual ({expected_bool})",
                )
            )


def _check_dspark_spec_pair_row(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Verify paired s0 vs s5 DSpark rows and single-arm run rows (504K / 1M 50.66 tok/s / EP4)."""
    # Single-arm raw run check (prefill_ms -> prefill_tok_s, decode_ms -> decode_tok_s)
    pt = node.get("prompt_tokens")
    gc = node.get("generated_count")
    if "prefill_tok_s" in node and _is_num(node["prefill_tok_s"]) and "prefill_ms" in node and "prompt_tokens" in node:
        ms_v = node.get("prefill_ms")
        if not _is_int(pt) or int(pt) <= 0 or not _is_num(ms_v) or float(ms_v) <= 0.0:
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.prefill_tok_s",
                    message=f"Asserted prefill_tok_s={node['prefill_tok_s']} has invalid prompt_tokens ({pt}) or prefill_ms ({ms_v})",
                )
            )
        else:
            _verify_close(
                float(node["prefill_tok_s"]),
                int(pt) / (float(ms_v) / 1000.0),
                max(0.5, 0.005 * abs(float(node["prefill_tok_s"]))),
                f"{loc}.prefill_tok_s",
                "arm_prefill_tok_s",
                f"{pt}/({float(ms_v):.2f}ms/1000)",
                stats,
                findings,
                verified,
            )
    if "decode_tok_s" in node and _is_num(node["decode_tok_s"]) and "decode_ms" in node and "generated_count" in node:
        ms_v = node.get("decode_ms")
        if not _is_int(gc) or int(gc) <= 0 or not _is_num(ms_v) or float(ms_v) <= 0.0:
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.decode_tok_s",
                    message=f"Asserted decode_tok_s={node['decode_tok_s']} has invalid generated_count ({gc}) or decode_ms ({ms_v})",
                )
            )
        else:
            _verify_close(
                float(node["decode_tok_s"]),
                int(gc) / (float(ms_v) / 1000.0),
                max(0.05, 0.005 * abs(float(node["decode_tok_s"]))),
                f"{loc}.decode_tok_s",
                "arm_decode_tok_s",
                f"{gc}/({float(ms_v):.2f}ms/1000)",
                stats,
                findings,
                verified,
            )

    has_pair = (
        "s0_decode_tok_s" in node
        or "s5_decode_tok_s" in node
        or "s0_prefill_tok_s" in node
        or "s5_prefill_tok_s" in node
    )
    if not has_pair:
        return

    for prefix in ("s0", "s5"):
        pf_rate_k = f"{prefix}_prefill_tok_s"
        pf_ms_k = f"{prefix}_prefill_ms"
        if pf_rate_k in node and _is_num(node[pf_rate_k]) and pf_ms_k in node:
            ms_v = node.get(pf_ms_k)
            if not _is_int(pt) or int(pt) <= 0 or not _is_num(ms_v) or float(ms_v) <= 0.0:
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.{pf_rate_k}",
                        message=f"Asserted {pf_rate_k}={node[pf_rate_k]} has invalid prompt_tokens ({pt}) or {pf_ms_k} ({ms_v})",
                    )
                )
            else:
                _verify_close(
                    float(node[pf_rate_k]),
                    int(pt) / (float(ms_v) / 1000.0),
                    max(0.5, 0.005 * abs(float(node[pf_rate_k]))),
                    f"{loc}.{pf_rate_k}",
                    f"dspark_{prefix}_prefill_tok_s",
                    f"{pt}/({float(ms_v):.2f}ms/1000)",
                    stats,
                    findings,
                    verified,
                )

        dec_rate_k = f"{prefix}_decode_tok_s"
        dec_ms_k = f"{prefix}_decode_ms"
        if dec_rate_k in node and _is_num(node[dec_rate_k]) and dec_ms_k in node:
            ms_v = node.get(dec_ms_k)
            if not _is_int(gc) or int(gc) <= 0 or not _is_num(ms_v) or float(ms_v) <= 0.0:
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.{dec_rate_k}",
                        message=f"Asserted {dec_rate_k}={node[dec_rate_k]} has invalid generated_count ({gc}) or {dec_ms_k} ({ms_v})",
                    )
                )
            else:
                _verify_close(
                    float(node[dec_rate_k]),
                    int(gc) / (float(ms_v) / 1000.0),
                    max(0.05, 0.005 * abs(float(node[dec_rate_k]))),
                    f"{loc}.{dec_rate_k}",
                    f"dspark_{prefix}_decode_tok_s",
                    f"{gc}/({float(ms_v):.2f}ms/1000)",
                    stats,
                    findings,
                    verified,
                )

    if "decode_speedup" in node and _is_num(node["decode_speedup"]):
        d0 = node.get("s0_decode_tok_s")
        d5 = node.get("s5_decode_tok_s")
        if not _is_num(d0) or float(d0) <= 0.0 or not _is_num(d5) or float(d5) <= 0.0:
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.decode_speedup",
                    message=f"Asserted decode_speedup={node['decode_speedup']} has invalid s0 ({d0}) or s5 ({d5}) decode_tok_s",
                )
            )
        else:
            _verify_close(
                float(node["decode_speedup"]),
                float(d5) / float(d0),
                max(0.02, 0.008 * abs(float(node["decode_speedup"]))),
                f"{loc}.decode_speedup",
                "dspark_decode_speedup",
                f"{float(d5):.2f}/{float(d0):.2f}",
                stats,
                findings,
                verified,
            )

    if (
        isinstance(node.get("sha256_s0"), str)
        and isinstance(node.get("sha256_s5"), str)
        and isinstance(node.get("bit_exact_s5_eq_s0"), bool)
    ):
        stats["checks"] += 1
        eq = node["sha256_s0"] == node["sha256_s5"]
        if eq == node["bit_exact_s5_eq_s0"]:
            stats["passed"] += 1
        else:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.bit_exact_s5_eq_s0",
                    message=f"bit_exact_s5_eq_s0={node['bit_exact_s5_eq_s0']} contradicts sha256_s0==sha256_s5 ({eq})",
                )
            )

    ds = node.get("dspark_stats")
    if isinstance(ds, dict):
        drafted = ds.get("drafted")
        accepted = ds.get("accepted")
        steps = ds.get("verify_steps")
        if "accept_pct" in ds and _is_num(ds["accept_pct"]):
            if not _is_int(drafted) or int(drafted) <= 0 or not _is_int(accepted) or int(accepted) < 0:
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.dspark_stats.accept_pct",
                        message=f"Asserted accept_pct={ds['accept_pct']} has invalid accepted ({accepted}) or drafted ({drafted})",
                    )
                )
            else:
                _verify_close(
                    float(ds["accept_pct"]),
                    100.0 * int(accepted) / int(drafted),
                    0.15,
                    f"{loc}.dspark_stats.accept_pct",
                    "dspark_accept_pct",
                    f"100*{accepted}/{drafted}",
                    stats,
                    findings,
                    verified,
                )
        if "tok_per_step" in ds and _is_num(ds["tok_per_step"]):
            if not _is_int(steps) or int(steps) <= 0 or not _is_int(accepted) or int(accepted) < 0:
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.dspark_stats.tok_per_step",
                        message=f"Asserted tok_per_step={ds['tok_per_step']} has invalid accepted ({accepted}) or verify_steps ({steps})",
                    )
                )
            else:
                _verify_close(
                    float(ds["tok_per_step"]),
                    (int(accepted) + int(steps)) / int(steps),
                    0.05,
                    f"{loc}.dspark_stats.tok_per_step",
                    "dspark_tok_per_step",
                    f"({accepted}+{steps})/{steps}",
                    stats,
                    findings,
                    verified,
                )


def _check_tp2_parity_row(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Verify TP2-vs-TP1 prefill & decode speedup rows (e.g., Muse TP2 128K anchor)."""
    for kind, k1, k2, ksp in (
        ("tp2_vs_tp1_pf_speedup", "tp1_pf_tok_s", "tp2_pf_tok_s", "tp2_vs_tp1_pf_speedup"),
        ("tp2_vs_tp1_dec_speedup", "tp1_dec_tok_s", "tp2_dec_tok_s", "tp2_vs_tp1_dec_speedup"),
    ):
        if ksp in node and _is_num(node[ksp]):
            v1 = node.get(k1)
            v2 = node.get(k2)
            if not _is_num(v1) or float(v1) <= 0.0 or not _is_num(v2) or float(v2) <= 0.0:
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.{ksp}",
                        message=f"Asserted {ksp}={node[ksp]} has invalid {k1} ({v1}) or {k2} ({v2})",
                    )
                )
            else:
                _verify_close(
                    float(node[ksp]),
                    float(v2) / float(v1),
                    max(0.01, 0.005 * abs(float(node[ksp]))),
                    f"{loc}.{ksp}",
                    kind,
                    f"{float(v2):.2f}/{float(v1):.2f}",
                    stats,
                    findings,
                    verified,
                )


def _check_wave8_flagship_ratios(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Verify Wave 8 hot-swap latency speedups, mixed-soak pass rate, and shared-prefix restore ratio."""
    # 1. Wave EY hot-swap before-vs-after ratios
    pre_max = node.get("pre_fix_omni_ws_max_during_swap_ms")
    new_max = node.get("wave_ey_omni_ws_max_during_swap_ms")
    new_p50 = node.get("wave_ey_omni_ws_p50_during_swap_ms")
    if _is_num(pre_max) and _is_num(new_max) and float(new_max) > 0.0 and float(pre_max) > 0.0:
        if "max_latency_speedup_x" in node and _is_num(node["max_latency_speedup_x"]):
            _verify_close(
                float(node["max_latency_speedup_x"]),
                float(pre_max) / float(new_max),
                max(0.05, 0.005 * abs(float(node["max_latency_speedup_x"]))),
                f"{loc}.max_latency_speedup_x",
                "hotswap_max_latency_speedup_x",
                f"{float(pre_max):.2f}/{float(new_max):.2f}",
                stats,
                findings,
                verified,
            )
        if "max_latency_reduction_pct" in node and _is_num(node["max_latency_reduction_pct"]):
            _verify_close(
                float(node["max_latency_reduction_pct"]),
                (1.0 - float(new_max) / float(pre_max)) * 100.0,
                0.15,
                f"{loc}.max_latency_reduction_pct",
                "hotswap_max_latency_reduction_pct",
                f"(1 - {float(new_max):.2f}/{float(pre_max):.2f})*100",
                stats,
                findings,
                verified,
            )
        if "p50_vs_old_max_ratio_x" in node and _is_num(node["p50_vs_old_max_ratio_x"]) and _is_num(new_p50) and float(new_p50) > 0.0:
            _verify_close(
                float(node["p50_vs_old_max_ratio_x"]),
                float(pre_max) / float(new_p50),
                max(0.1, 0.005 * abs(float(node["p50_vs_old_max_ratio_x"]))),
                f"{loc}.p50_vs_old_max_ratio_x",
                "hotswap_p50_vs_old_max_ratio_x",
                f"{float(pre_max):.2f}/{float(new_p50):.2f}",
                stats,
                findings,
                verified,
            )

    # 2. Mixed-soak / chaos normal_pass_rate_pct
    if (
        "normal_pass_rate_pct" in node
        and _is_num(node["normal_pass_rate_pct"])
        and _is_int(node.get("normal_pass_count"))
        and _is_int(node.get("normal_requests"))
        and int(node["normal_requests"]) > 0
    ):
        _verify_close(
            float(node["normal_pass_rate_pct"]),
            100.0 * int(node["normal_pass_count"]) / int(node["normal_requests"]),
            0.15,
            f"{loc}.normal_pass_rate_pct",
            "soak_normal_pass_rate_pct",
            f"100*{node['normal_pass_count']}/{node['normal_requests']}",
            stats,
            findings,
            verified,
        )

    # 2b. Multi-turn / ladder totals.pass_rate_pct (e.g. Muse 24/24 ladder, DSV4.1 #805 5/5)
    if (
        "pass_rate_pct" in node
        and _is_num(node["pass_rate_pct"])
        and _is_int(node.get("passed_turns"))
        and _is_int(node.get("total_turns"))
        and int(node["total_turns"]) > 0
    ):
        _verify_close(
            float(node["pass_rate_pct"]),
            100.0 * int(node["passed_turns"]) / int(node["total_turns"]),
            0.15,
            f"{loc}.pass_rate_pct",
            "turns_pass_rate_pct",
            f"100*{node['passed_turns']}/{node['total_turns']}",
            stats,
            findings,
            verified,
        )

    # 3. Shared-prefix cache restore ratio
    if (
        "prefix_cache_restore_ratio_pct" in node
        and _is_num(node["prefix_cache_restore_ratio_pct"])
        and _is_int(node.get("wide_cache_restored_tokens"))
        and _is_int(node.get("total_prompt_tokens"))
        and int(node["total_prompt_tokens"]) > 0
    ):
        _verify_close(
            float(node["prefix_cache_restore_ratio_pct"]),
            100.0 * int(node["wide_cache_restored_tokens"]) / int(node["total_prompt_tokens"]),
            0.15,
            f"{loc}.prefix_cache_restore_ratio_pct",
            "prefix_cache_restore_ratio_pct",
            f"100*{node['wide_cache_restored_tokens']}/{node['total_prompt_tokens']}",
            stats,
            findings,
            verified,
        )


def _check_interleaved_switch_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile interleaved_switch_metrics, session_a/session_b copies, and totals against interleaved_execution_trace (#799 c6)."""
    ism = node.get("interleaved_switch_metrics")
    trace = node.get("interleaved_execution_trace")
    if not (isinstance(ism, dict) or isinstance(trace, list)):
        return
    if not isinstance(trace, list) or not trace:
        stats["checks"] += 1
        findings.append(
            AuditFinding(
                check="arithmetic",
                severity="error",
                location=f"{loc}.interleaved_execution_trace",
                message="interleaved_switch_metrics asserted without non-empty interleaved_execution_trace",
            )
        )
        return

    # 1. Index interleaved_execution_trace by unique non-empty req_id and check per-row arithmetic
    trace_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    trace_order: list[str] = []
    for idx, row in enumerate(trace):
        rloc = f"{loc}.interleaved_execution_trace[{idx}]"
        if not isinstance(row, dict):
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=rloc,
                    message=f"interleaved_execution_trace[{idx}] is not an object",
                )
            )
            continue
        _check_single_turn_arithmetic(row, rloc, stats, findings, verified)
        rid = row.get("req_id")
        stats["checks"] += 1
        if not isinstance(rid, str) or not rid.strip():
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{rloc}.req_id",
                    message=f"Missing or invalid req_id in interleaved_execution_trace[{idx}]: {rid!r}",
                )
            )
            continue
        if rid in trace_by_id:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{rloc}.req_id",
                    message=f"Duplicate req_id {rid!r} in interleaved_execution_trace (first at {trace_by_id[rid][0]})",
                )
            )
            continue
        stats["passed"] += 1
        trace_by_id[rid] = (rloc, row)
        trace_order.append(rid)

    # 2. Check exec_order and all 3 transitions (b1_to_a2, a2_to_b2, b2_to_a3) against trace_by_id
    if isinstance(ism, dict):
        if "exec_order" in ism:
            stats["checks"] += 1
            if ism["exec_order"] == trace_order:
                stats["passed"] += 1
                verified.append({
                    "location": f"{loc}.interleaved_switch_metrics.exec_order",
                    "metric": "interleaved_exec_order",
                    "reported": len(trace_order),
                    "recomputed": len(trace_order),
                })
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.interleaved_switch_metrics.exec_order",
                        message=f"exec_order {ism['exec_order']!r} != interleaved_execution_trace order {trace_order!r}",
                    )
                )

        transitions = (
            ("b1_to_a2", "A1", "A2", "b1_to_a2_speedup_vs_a1_x"),
            ("a2_to_b2", "B1", "B2", "a2_to_b2_speedup_vs_b1_x"),
            ("b2_to_a3", "A1", "A3", "b2_to_a3_speedup_vs_a1_x"),
        )
        for pref, base_id, tgt_id, sp_key in transitions:
            base_row = trace_by_id.get(base_id, (None, None))[1]
            tgt_row = trace_by_id.get(tgt_id, (None, None))[1]
            ttft_k = f"{pref}_ttft_ms"
            ctok_k = f"{pref}_cached_tokens"
            cpct_k = f"{pref}_cached_pct"

            if ttft_k in ism and ism[ttft_k] is not None:
                rep = ism[ttft_k]
                tgt_ttft = tgt_row.get("ttft_ms") if isinstance(tgt_row, dict) else None
                if not _is_num(rep) or not _is_num(tgt_ttft):
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.interleaved_switch_metrics.{ttft_k}",
                            message=f"Invalid {ttft_k}={rep!r} or missing trace {tgt_id}.ttft_ms={tgt_ttft!r}",
                        )
                    )
                else:
                    _verify_close(
                        float(rep),
                        float(tgt_ttft),
                        0.05,
                        f"{loc}.interleaved_switch_metrics.{ttft_k}",
                        "interleaved_switch_ttft_ms",
                        f"trace[{tgt_id}].ttft_ms",
                        stats,
                        findings,
                        verified,
                    )

            if sp_key in ism and ism[sp_key] is not None:
                rep = ism[sp_key]
                b_ttft = base_row.get("ttft_ms") if isinstance(base_row, dict) else None
                t_ttft = tgt_row.get("ttft_ms") if isinstance(tgt_row, dict) else None
                if (
                    not _is_num(rep)
                    or float(rep) <= 0.0
                    or not _is_num(b_ttft)
                    or float(b_ttft) <= 0.0
                    or not _is_num(t_ttft)
                    or float(t_ttft) <= 0.0
                ):
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.interleaved_switch_metrics.{sp_key}",
                            message=f"Invalid {sp_key}={rep!r} vs trace {base_id}({b_ttft!r})/{tgt_id}({t_ttft!r})",
                        )
                    )
                else:
                    _verify_close(
                        float(rep),
                        float(b_ttft) / float(t_ttft),
                        max(0.05, 0.005 * abs(float(rep))),
                        f"{loc}.interleaved_switch_metrics.{sp_key}",
                        "ttft_speedup_vs_t1_cold",
                        f"trace[{base_id}]({float(b_ttft):.2f}ms)/trace[{tgt_id}]({float(t_ttft):.2f}ms)",
                        stats,
                        findings,
                        verified,
                    )

            if ctok_k in ism and ism[ctok_k] is not None:
                rep = ism[ctok_k]
                t_ct = tgt_row.get("cached_tokens") if isinstance(tgt_row, dict) else None
                stats["checks"] += 1
                if not _is_int(rep) or not _is_int(t_ct) or int(rep) != int(t_ct):
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.interleaved_switch_metrics.{ctok_k}",
                            message=f"{ctok_k}={rep!r} != trace[{tgt_id}].cached_tokens={t_ct!r}",
                        )
                    )
                else:
                    stats["passed"] += 1
                    verified.append({
                        "location": f"{loc}.interleaved_switch_metrics.{ctok_k}",
                        "metric": "interleaved_switch_cached_tokens",
                        "reported": int(rep),
                        "recomputed": int(t_ct),
                    })

            if cpct_k in ism and ism[cpct_k] is not None:
                rep = ism[cpct_k]
                t_ct = tgt_row.get("cached_tokens") if isinstance(tgt_row, dict) else None
                t_pt = _extract_req_prompt_tokens(tgt_row) if isinstance(tgt_row, dict) else None
                if (
                    not _is_num(rep)
                    or float(rep) < 0.0
                    or float(rep) > 100.0 + 1e-6
                    or not _is_int(t_ct)
                    or t_pt is None
                    or t_pt <= 0
                    or int(t_ct) < 0
                    or int(t_ct) > t_pt
                ):
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.interleaved_switch_metrics.{cpct_k}",
                            message=f"Invalid {cpct_k}={rep!r} vs trace[{tgt_id}] cached={t_ct!r}/prompt={t_pt!r}",
                        )
                    )
                else:
                    _verify_close(
                        float(rep),
                        100.0 * int(t_ct) / t_pt,
                        0.15,
                        f"{loc}.interleaved_switch_metrics.{cpct_k}",
                        "interleaved_switch_cached_pct",
                        f"100*{t_ct}/{t_pt}",
                        stats,
                        findings,
                        verified,
                    )

    # 3. Cross-check session_a & session_b copies against interleaved_execution_trace by unique req_id
    copy_entries: list[tuple[str, Any]] = []
    for sk in ("session_a", "session_b"):
        sobj = node.get(sk)
        if not isinstance(sobj, dict):
            continue
        if sobj.get("cold_audit_turn") is not None:
            copy_entries.append((f"{loc}.{sk}.cold_audit_turn", sobj["cold_audit_turn"]))
        if isinstance(sobj.get("turns"), list):
            for idx, tr in enumerate(sobj["turns"]):
                copy_entries.append((f"{loc}.{sk}.turns[{idx}]", tr))

    if copy_entries:
        copy_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
        for cloc, row in copy_entries:
            if not isinstance(row, dict):
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=cloc,
                        message=f"Session copy row at {cloc} is not an object",
                    )
                )
                continue
            rid = row.get("req_id")
            stats["checks"] += 1
            if not isinstance(rid, str) or not rid.strip():
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{cloc}.req_id",
                        message=f"Missing or invalid req_id in {cloc}: {rid!r}",
                    )
                )
                continue
            if rid in copy_by_id:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{cloc}.req_id",
                        message=f"Duplicate req_id {rid!r} across session_a/session_b (first at {copy_by_id[rid][0]})",
                    )
                )
                continue
            stats["passed"] += 1
            copy_by_id[rid] = (cloc, row)

        for rid, (cloc, _) in copy_by_id.items():
            stats["checks"] += 1
            if rid not in trace_by_id:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=cloc,
                        message=f"Session row req_id={rid!r} missing from interleaved_execution_trace",
                    )
                )
            else:
                stats["passed"] += 1
        for rid, (tloc, _) in trace_by_id.items():
            stats["checks"] += 1
            if rid not in copy_by_id:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=tloc,
                        message=f"Trace row req_id={rid!r} missing from session_a/session_b copies",
                    )
                )
            else:
                stats["passed"] += 1

        for rid, (cloc, crow) in copy_by_id.items():
            if rid not in trace_by_id:
                continue
            tloc, trow = trace_by_id[rid]
            ok_row = True
            for fk in _SHARED_TURN_TELEMETRY_KEYS:
                in_c = fk in crow
                in_t = fk in trow
                if not in_c and not in_t:
                    continue
                stats["checks"] += 1
                if in_c != in_t or not _telemetry_values_equal(crow[fk], trow[fk]):
                    ok_row = False
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{cloc}.{fk}",
                            message=(
                                f"Interleaved cross-copy mismatch for req_id={rid!r}: "
                                f"{cloc}.{fk}={crow.get(fk)!r} != {tloc}.{fk}={trow.get(fk)!r}"
                            ),
                        )
                    )
                else:
                    stats["passed"] += 1
            if ok_row:
                verified.append({
                    "location": cloc,
                    "metric": "interleaved_session_eq_trace",
                    "reported": rid,
                    "recomputed": rid,
                })

    # 4. Reconcile totals against trace pass bounds
    tot = node.get("totals")
    if isinstance(tot, dict):
        if "total_turns" in tot and tot["total_turns"] is not None:
            stats["checks"] += 1
            if _is_int(tot["total_turns"]) and int(tot["total_turns"]) == len(trace):
                stats["passed"] += 1
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.totals.total_turns",
                        message=f"totals.total_turns={tot['total_turns']!r} != len(interleaved_execution_trace)={len(trace)}",
                    )
                )
        if "passed_turns" in tot and tot["passed_turns"] is not None:
            recomp_pass = sum(1 for r in trace if isinstance(r, dict) and r.get("pass") is True)
            stats["checks"] += 1
            if _is_int(tot["passed_turns"]) and int(tot["passed_turns"]) == recomp_pass:
                stats["passed"] += 1
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.totals.passed_turns",
                        message=f"totals.passed_turns={tot['passed_turns']!r} != trace pass count {recomp_pass}",
                    )
                )


def _check_muse_h2h_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile Muse 3-arm head_to_head_highlights & totals directly against raw arms/phases/turn_results."""
    h2h = node.get("head_to_head_highlights")
    arms = node.get("arms")
    if not (isinstance(h2h, dict) and isinstance(arms, dict) and arms):
        return

    # 1. Reconcile arm-level counts & turn-level usage_cached_pct
    sum_reqs = 0
    sum_pass = 0
    sum_err = 0
    turn_lookup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for arm_k, arm_v in arms.items():
        if not isinstance(arm_v, dict):
            continue
        phases = arm_v.get("phases") if isinstance(arm_v.get("phases"), dict) else {}
        arm_reqs = 0
        arm_pass = 0
        arm_err = 0
        for ph_k, ph_v in phases.items():
            if not isinstance(ph_v, dict):
                continue
            trs = ph_v.get("turn_results") if isinstance(ph_v.get("turn_results"), list) else []
            ph_reqs = 0
            ph_pass = 0
            ph_err = 0
            for idx, tr in enumerate(trs):
                if not isinstance(tr, dict):
                    continue
                tnum = tr.get("turn")
                if _is_int(tnum):
                    turn_lookup[(arm_k, ph_k, int(tnum))] = tr
                reqs = tr.get("requests")
                if isinstance(reqs, list):
                    ph_reqs += len(reqs)
                    ph_pass += sum(1 for r in reqs if isinstance(r, dict) and r.get("pass") is True)
                    ph_err += sum(1 for r in reqs if isinstance(r, dict) and bool(r.get("errors")))
                if "usage_cached_pct" in tr and tr["usage_cached_pct"] is not None:
                    uc_sum = tr.get("usage_cached_tokens_sum")
                    pt_sum = tr.get("total_prompt_tokens")
                    if (
                        not _is_num(tr["usage_cached_pct"])
                        or not _is_int(uc_sum)
                        or not _is_int(pt_sum)
                        or int(pt_sum) <= 0
                        or int(uc_sum) < 0
                        or int(uc_sum) > int(pt_sum)
                    ):
                        stats["checks"] += 1
                        findings.append(
                            AuditFinding(
                                check="arithmetic",
                                severity="error",
                                location=f"{loc}.arms.{arm_k}.phases.{ph_k}.turn_results[{idx}].usage_cached_pct",
                                message=f"Invalid usage_cached_pct={tr['usage_cached_pct']!r} vs {uc_sum!r}/{pt_sum!r}",
                            )
                        )
                    else:
                        _verify_close(
                            float(tr["usage_cached_pct"]),
                            100.0 * int(uc_sum) / int(pt_sum),
                            0.15,
                            f"{loc}.arms.{arm_k}.phases.{ph_k}.turn_results[{idx}].usage_cached_pct",
                            "h2h_turn_cached_pct",
                            f"100*{uc_sum}/{pt_sum}",
                            stats,
                            findings,
                            verified,
                        )
            arm_reqs += ph_reqs
            arm_pass += ph_pass
            arm_err += ph_err
        sum_reqs += arm_reqs
        sum_pass += arm_pass
        sum_err += arm_err
        for fld, recomp in (("total_requests", arm_reqs), ("pass_count", arm_pass), ("error_count", arm_err)):
            if fld in arm_v and arm_v[fld] is not None:
                stats["checks"] += 1
                if _is_int(arm_v[fld]) and int(arm_v[fld]) == recomp:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.arms.{arm_k}.{fld}",
                            message=f"arms.{arm_k}.{fld}={arm_v[fld]!r} != recomputed {recomp}",
                        )
                    )

    tot = node.get("totals")
    if isinstance(tot, dict):
        for fld, recomp in (("arms", len(arms)), ("total_requests", sum_reqs), ("pass_count", sum_pass), ("error_count", sum_err)):
            if fld in tot and tot[fld] is not None:
                stats["checks"] += 1
                if _is_int(tot[fld]) and int(tot[fld]) == recomp:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.totals.{fld}",
                            message=f"totals.{fld}={tot[fld]!r} != recomputed {recomp}",
                        )
                    )

    # 2. Cross-check every head_to_head_highlights map directly against raw turn_results & arm totals
    hl_specs = (
        ("u6_t2_ttft_p50_ms", "u6", 2, "ttft_p50_ms"),
        ("u6_t2_cached_pct", "u6", 2, "usage_cached_pct"),
        ("u6_t2_agg_decode_tok_s", "u6", 2, "agg_decode_goodput_tok_s"),
        ("u6_t3_agg_decode_tok_s", "u6", 3, "agg_decode_goodput_tok_s"),
        ("u12_t2_ttft_p50_ms", "u12", 2, "ttft_p50_ms"),
        ("u12_t2_cached_pct", "u12", 2, "usage_cached_pct"),
        ("u12_t2_agg_decode_tok_s", "u12", 2, "agg_decode_goodput_tok_s"),
    )
    for hl_k, ph_k, tnum, src_field in hl_specs:
        hl_map = h2h.get(hl_k)
        if not isinstance(hl_map, dict):
            continue
        for arm_k, rep_v in hl_map.items():
            if rep_v is None:
                continue
            tr = turn_lookup.get((arm_k, ph_k, tnum))
            src_v = tr.get(src_field) if isinstance(tr, dict) else None
            if not _is_num(rep_v) or not _is_num(src_v):
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{loc}.head_to_head_highlights.{hl_k}.{arm_k}",
                        message=f"Invalid {hl_k}.{arm_k}={rep_v!r} or missing arms.{arm_k}.{ph_k}.T{tnum}.{src_field}={src_v!r}",
                    )
                )
            else:
                _verify_close(
                    float(rep_v),
                    float(src_v),
                    0.05,
                    f"{loc}.head_to_head_highlights.{hl_k}.{arm_k}",
                    f"h2h_{hl_k}",
                    f"arms.{arm_k}.{ph_k}.T{tnum}.{src_field}",
                    stats,
                    findings,
                    verified,
                )

    sticky_map = h2h.get("sticky_hits_vs_fallbacks")
    if isinstance(sticky_map, dict):
        for arm_k, srow in sticky_map.items():
            if not isinstance(srow, dict):
                continue
            arm_v = arms.get(arm_k) if isinstance(arms.get(arm_k), dict) else {}
            for sk, arm_fk in (("hits", "sticky_hits_total"), ("fallbacks", "sticky_fallbacks_total")):
                if sk in srow and srow[sk] is not None:
                    stats["checks"] += 1
                    src_v = arm_v.get(arm_fk)
                    if _is_int(srow[sk]) and _is_int(src_v) and int(srow[sk]) == int(src_v):
                        stats["passed"] += 1
                        verified.append({
                            "location": f"{loc}.head_to_head_highlights.sticky_hits_vs_fallbacks.{arm_k}.{sk}",
                            "metric": f"h2h_sticky_{sk}",
                            "reported": int(srow[sk]),
                            "recomputed": int(src_v),
                        })
                    else:
                        findings.append(
                            AuditFinding(
                                check="arithmetic",
                                severity="error",
                                location=f"{loc}.head_to_head_highlights.sticky_hits_vs_fallbacks.{arm_k}.{sk}",
                                message=f"sticky {sk}={srow[sk]!r} != arms.{arm_k}.{arm_fk}={src_v!r}",
                            )
                        )


def _check_dspark_vs_plain_ab_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile DSpark vs plain A/B comparisons[] & totals directly against raw plain_<rung>/dspark_k5_<rung> turns (#799)."""
    comps = node.get("comparisons")
    arms_meta = node.get("arms_meta")
    has_ab_arms = any(str(k).startswith("plain_") for k in node) and any(str(k).startswith("dspark_k5_") for k in node)
    if not (isinstance(comps, list) and (isinstance(arms_meta, dict) or has_ab_arms)):
        return
    if not comps:
        stats["checks"] += 1
        findings.append(
            AuditFinding(
                check="arithmetic",
                severity="error",
                location=f"{loc}.comparisons",
                message="DSpark vs plain A/B receipt has empty comparisons[]",
            )
        )
        return

    # Index all raw plain_<rung>.turns and dspark_k5_<rung>.turns with strict non-empty unique req_id enforcement.
    raw_plain: dict[str, dict[str, Any]] = {}
    raw_dspark: dict[str, dict[str, Any]] = {}
    for k, blk in node.items():
        ks = str(k)
        if not (isinstance(blk, dict) and isinstance(blk.get("turns"), list)):
            continue
        target_map = raw_plain if ks.startswith("plain_") else (raw_dspark if ks.startswith("dspark_k5_") else None)
        if target_map is None:
            continue
        for ti, turn in enumerate(blk["turns"]):
            stats["checks"] += 1
            if not isinstance(turn, dict):
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.{ks}.turns[{ti}]", message="Non-dict raw turn in A/B arm"))
                continue
            rid = turn.get("req_id")
            if not isinstance(rid, str) or not rid.strip():
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.{ks}.turns[{ti}].req_id", message="Missing or empty req_id in raw A/B turn"))
                continue
            if rid in target_map:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.{ks}.turns[{ti}].req_id", message=f"Duplicate req_id {rid!r} in {ks}.turns"))
                continue
            stats["passed"] += 1
            target_map[rid] = turn

    expected_pair_ids = set(raw_plain.keys()) & set(raw_dspark.keys())
    seen_comp_ids: set[str] = set()
    recomp_passed = 0
    recomp_parity = 0
    dec_speedups: list[float] = []
    e2e_speedups: list[float] = []

    for idx, c in enumerate(comps):
        cloc = f"{loc}.comparisons[{idx}]"
        stats["checks"] += 1
        if not isinstance(c, dict) or "plain_decode_tok_s" not in c or "dspark_decode_tok_s" not in c:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=cloc,
                    message="Malformed DSpark vs plain comparison row (missing dict or decode rate keys)",
                )
            )
            continue
        rung = str(c.get("rung") or "").strip()
        kind = str(c.get("kind") or "").strip()
        req_id = f"{rung}_{kind}" if (rung and kind) else ""
        if not req_id or req_id in seen_comp_ids:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=cloc,
                    message=f"Missing or duplicate comparison pair req_id={req_id!r}",
                )
            )
            continue
        seen_comp_ids.add(req_id)
        p_turn = raw_plain.get(req_id)
        d_turn = raw_dspark.get(req_id)
        if p_turn is None or d_turn is None:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=cloc,
                    message=f"Comparison {req_id!r} missing raw turn in plain_{rung} or dspark_k5_{rung}",
                )
            )
            continue
        stats["passed"] += 1

        # Exact cross-copy checks against raw turns
        int_checks = (
            ("prompt_tokens", p_turn.get("prompt_tokens"), "plain.prompt_tokens"),
            ("prompt_tokens", d_turn.get("prompt_tokens"), "dspark.prompt_tokens"),
            ("plain_cached_tokens", p_turn.get("cached_tokens"), "plain.cached_tokens"),
            ("dspark_cached_tokens", d_turn.get("cached_tokens"), "dspark.cached_tokens"),
            ("completion_tokens_plain", p_turn.get("completion_tokens"), "plain.completion_tokens"),
            ("completion_tokens_dspark", d_turn.get("completion_tokens"), "dspark.completion_tokens"),
        )
        for ck, src_v, label in int_checks:
            if ck in c and c[ck] is not None:
                stats["checks"] += 1
                if _is_int(c[ck]) and _is_int(src_v) and int(c[ck]) == int(src_v):
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{cloc}.{ck}",
                            message=f"{ck}={c[ck]!r} != {label}={src_v!r}",
                        )
                    )

        float_checks = (
            ("plain_decode_tok_s", p_turn.get("sustained_decode_tok_s_excl_first"), "plain.sustained_decode"),
            ("dspark_decode_tok_s", d_turn.get("sustained_decode_tok_s_excl_first"), "dspark.sustained_decode"),
            ("plain_decode_span_ms", p_turn.get("decode_span_ms"), "plain.decode_span_ms"),
            ("dspark_decode_span_ms", d_turn.get("decode_span_ms"), "dspark.decode_span_ms"),
            ("plain_ttft_ms", p_turn.get("ttft_ms"), "plain.ttft_ms"),
            ("dspark_ttft_ms", d_turn.get("ttft_ms"), "dspark.ttft_ms"),
            ("plain_total_ms", p_turn.get("total_ms"), "plain.total_ms"),
            ("dspark_total_ms", d_turn.get("total_ms"), "dspark.total_ms"),
        )
        for ck, src_v, label in float_checks:
            if ck in c and c[ck] is not None:
                if not _is_num(c[ck]) or not _is_num(src_v):
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{cloc}.{ck}",
                            message=f"Invalid {ck}={c[ck]!r} vs {label}={src_v!r}",
                        )
                    )
                else:
                    _verify_close(
                        float(c[ck]),
                        float(src_v),
                        0.05,
                        f"{cloc}.{ck}",
                        f"ab_{ck}",
                        label,
                        stats,
                        findings,
                        verified,
                    )

        # Speedup ratios (validated independently of numeric type)
        ratio_specs = (
            ("decode_speedup_x", d_turn.get("sustained_decode_tok_s_excl_first"), p_turn.get("sustained_decode_tok_s_excl_first"), "dspark_decode_speedup"),
            ("decode_span_speedup_x", p_turn.get("decode_span_ms"), d_turn.get("decode_span_ms"), "ab_decode_span_speedup"),
            ("total_e2e_speedup_x", p_turn.get("total_ms"), d_turn.get("total_ms"), "ab_total_e2e_speedup"),
        )
        for rk, num_v, den_v, metric_name in ratio_specs:
            if rk in c and c[rk] is not None:
                if not _is_num(c[rk]) or float(c[rk]) <= 0.0 or not _is_num(num_v) or not _is_num(den_v) or float(den_v) <= 0.0:
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{cloc}.{rk}",
                            message=f"Invalid {rk}={c[rk]!r} vs {num_v!r}/{den_v!r}",
                        )
                    )
                else:
                    recomp_r = float(num_v) / float(den_v)
                    _verify_close(
                        float(c[rk]),
                        recomp_r,
                        max(0.02, 0.008 * abs(float(c[rk]))),
                        f"{cloc}.{rk}",
                        metric_name,
                        f"{float(num_v):.2f}/{float(den_v):.2f}",
                        stats,
                        findings,
                        verified,
                    )
                    if rk == "decode_speedup_x":
                        dec_speedups.append(float(c[rk]))
                    elif rk == "total_e2e_speedup_x":
                        e2e_speedups.append(float(c[rk]))

        # Visible output parity & summary-vs-raw SHA-256 binding (#799 comment #9)
        p_sha = c.get("plain_response_sha256")
        d_sha = c.get("dspark_response_sha256")
        raw_p_sha = p_turn.get("response_sha256")
        raw_d_sha = d_turn.get("response_sha256")
        for ck, comp_sha, raw_sha, raw_turn, arm_lbl in (
            ("plain_response_sha256", p_sha, raw_p_sha, p_turn, "plain"),
            ("dspark_response_sha256", d_sha, raw_d_sha, d_turn, "dspark"),
        ):
            if comp_sha is not None or raw_sha is not None:
                stats["checks"] += 1
                if isinstance(comp_sha, str) and isinstance(raw_sha, str) and comp_sha == raw_sha:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{cloc}.{ck}",
                            message=f"{ck}={comp_sha!r} != raw {arm_lbl}.response_sha256={raw_sha!r}",
                        )
                    )
            rt = raw_turn.get("response_text")
            if isinstance(rt, str) and rt and raw_turn.get("finish_reason") != "tool_calls" and isinstance(raw_sha, str):
                stats["checks"] += 1
                recomp_sha = hashlib.sha256(rt.encode("utf-8")).hexdigest()
                if recomp_sha == raw_sha:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{cloc}.{ck}",
                            message=f"raw {arm_lbl}.response_sha256={raw_sha!r} != sha256(response_text)={recomp_sha!r}",
                        )
                    )
        if isinstance(raw_p_sha, str) and isinstance(raw_d_sha, str) and isinstance(c.get("exact_greedy_parity"), bool):
            vis_eq = (
                raw_p_sha == raw_d_sha
                and p_turn.get("response_text") == d_turn.get("response_text")
                and p_turn.get("tool_name") == d_turn.get("tool_name")
                and p_turn.get("tool_args") == d_turn.get("tool_args")
            )
            if vis_eq:
                recomp_parity += 1
            stats["checks"] += 1
            if vis_eq == c["exact_greedy_parity"]:
                stats["passed"] += 1
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{cloc}.exact_greedy_parity",
                        message=f"exact_greedy_parity={c['exact_greedy_parity']} contradicts raw visible output parity ({vis_eq})",
                    )
                )

        p_ok = p_turn.get("pass") is True
        d_ok = d_turn.get("pass") is True
        recomp_passed += int(p_ok) + int(d_ok)
        if isinstance(c.get("both_pass"), bool):
            stats["checks"] += 1
            if (p_ok and d_ok) == c["both_pass"]:
                stats["passed"] += 1
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{cloc}.both_pass",
                        message=f"both_pass={c['both_pass']} contradicts raw turns pass=({p_ok}, {d_ok})",
                    )
                )

    # Exact 1-to-1 bijection between comparisons[] and all matched raw turn pairs
    stats["checks"] += 1
    if seen_comp_ids == expected_pair_ids and len(comps) == len(expected_pair_ids):
        stats["passed"] += 1
    else:
        missing_ids = sorted(expected_pair_ids - seen_comp_ids)
        extra_ids = sorted(seen_comp_ids - expected_pair_ids)
        findings.append(
            AuditFinding(
                check="arithmetic",
                severity="error",
                location=f"{loc}.comparisons",
                message=f"comparisons[] bijection mismatch (missing={missing_ids}, extra={extra_ids}, len={len(comps)} vs expected={len(expected_pair_ids)})",
            )
        )

    tot = node.get("totals")
    if isinstance(tot, dict):
        for fld, recomp in (
            ("total_requests", 2 * len(expected_pair_ids)),
            ("passed_requests", recomp_passed),
            ("exact_greedy_parity_total", len(expected_pair_ids)),
            ("exact_greedy_parity_count", recomp_parity),
        ):
            if fld in tot and tot[fld] is not None:
                stats["checks"] += 1
                if _is_int(tot[fld]) and int(tot[fld]) == recomp:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.totals.{fld}",
                            message=f"totals.{fld}={tot[fld]!r} != recomputed {recomp}",
                        )
                    )
        if dec_speedups:
            for fld, recomp in (("decode_speedup_min_x", min(dec_speedups)), ("decode_speedup_max_x", max(dec_speedups))):
                if fld in tot and tot[fld] is not None:
                    if not _is_num(tot[fld]):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.totals.{fld}", message=f"Non-numeric {fld}={tot[fld]!r}"))
                    else:
                        _verify_close(float(tot[fld]), recomp, 0.02, f"{loc}.totals.{fld}", f"ab_{fld}", "comparisons", stats, findings, verified)
        if e2e_speedups:
            for fld, recomp in (("total_e2e_speedup_min_x", min(e2e_speedups)), ("total_e2e_speedup_max_x", max(e2e_speedups))):
                if fld in tot and tot[fld] is not None:
                    if not _is_num(tot[fld]):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.totals.{fld}", message=f"Non-numeric {fld}={tot[fld]!r}"))
                    else:
                        _verify_close(float(tot[fld]), recomp, 0.02, f"{loc}.totals.{fld}", f"ab_{fld}", "comparisons", stats, findings, verified)


def _check_6x_tp1_burst_and_chaos_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile 6x TP1 burst & TCP-RST chaos receipts (Qwen4-35B-A3B, Inkling-2-Mini, etc.) against raw arms."""
    arms = node.get("arms")
    if not (isinstance(arms, dict) and arms) or isinstance(node.get("head_to_head_highlights"), dict):
        return
    has_burst_or_phase = any(
        isinstance(av, dict)
        and any(
            isinstance(pv, dict) and isinstance(pv.get("requests"), list) and pv["requests"]
            for ck in ("bursts", "phases")
            if isinstance(av.get(ck), dict)
            for pv in av[ck].values()
        )
        for av in arms.values()
    )
    if not has_burst_or_phase:
        return

    total_normal_reqs = 0
    total_http_200 = 0
    total_errors = 0
    total_rst_aborts = 0
    arm_chaos_drifts: list[float] = []

    for ak, av in arms.items():
        if not isinstance(av, dict):
            continue
        aloc = f"{loc}.arms.{ak}"

        # Optional 1x anchor turn(s) (e.g., anchor_4k)
        for fk, fv in av.items():
            if not (str(fk).startswith("anchor") and isinstance(fv, dict) and "prompt_tokens" in fv):
                continue
            floc = f"{aloc}.{fk}"
            total_normal_reqs += 1
            if fv.get("http_status") == 200:
                total_http_200 += 1
            if fv.get("errors"):
                total_errors += len(fv["errors"])
            ct = fv.get("completion_tokens")
            dec_ms = fv.get("decode_span_ms")
            ttft_ms = fv.get("ttft_ms")
            tot_ms = fv.get("total_ms")
            rep_dec = fv.get("sustained_decode_tok_s_excl_first")
            if rep_dec is not None:
                if not (_is_num(rep_dec) and _is_int(ct) and int(ct) > 1 and _is_num(dec_ms) and float(dec_ms) > 0.0):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{floc}.sustained_decode_tok_s_excl_first", message=f"Invalid anchor decode rate={rep_dec!r}"))
                else:
                    recomp_dec = (int(ct) - 1) / (float(dec_ms) / 1000.0)
                    _verify_close(float(rep_dec), recomp_dec, max(0.25, 0.005 * abs(recomp_dec)), f"{floc}.sustained_decode_tok_s_excl_first", "turn_sustained_decode_tok_s", f"({int(ct)}-1)/({float(dec_ms):.2f}ms/1000)", stats, findings, verified)
            if _is_num(tot_ms) and _is_num(ttft_ms) and _is_num(dec_ms):
                recomp_tot = float(ttft_ms) + float(dec_ms)
                _verify_close(float(tot_ms), recomp_tot, max(0.1, 0.002 * abs(recomp_tot)), f"{floc}.total_ms", "turn_total_ms", "ttft+decode", stats, findings, verified)
            ast_v = fv.get("ast_verdict")
            if isinstance(ast_v, dict) and ast_v.get("status") == "PASS":
                vc, vp = ast_v.get("vectors_checked"), ast_v.get("vectors_passed")
                stats["checks"] += 1
                if _is_int(vc) and _is_int(vp) and int(vc) > 0 and int(vp) == int(vc):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{floc}.ast_verdict", message=f"AST PASS requires vectors_passed==vectors_checked>0 (got {vp!r}/{vc!r})"))

        # Chaos VRAM drift reconciliation per arm
        if _is_num(av.get("chaos_vram_drift_gib")):
            arm_chaos_drifts.append(float(av["chaos_vram_drift_gib"]))
            if _is_num(av.get("fdinfo_post_chaos_total_gib")) and _is_num(av.get("fdinfo_post_clean_total_gib")):
                recomp_drift = float(av["fdinfo_post_chaos_total_gib"]) - float(av["fdinfo_post_clean_total_gib"])
                _verify_close(float(av["chaos_vram_drift_gib"]), recomp_drift, 0.02, f"{aloc}.chaos_vram_drift_gib", "chaos_vram_drift_gib", "post_chaos-post_clean", stats, findings, verified)

        # Bursts & Phases dicts
        for container_k in ("bursts", "phases"):
            cdict = av.get(container_k)
            if not isinstance(cdict, dict):
                continue
            for pk, pv in cdict.items():
                if not isinstance(pv, dict):
                    continue
                reqs = pv.get("requests")
                if not (isinstance(reqs, list) and reqs):
                    continue
                ploc = f"{aloc}.{container_k}.{pk}"
                if any(not isinstance(r, dict) for r in reqs):
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{ploc}.requests",
                            message="Malformed non-dict entry in requests[]",
                        )
                    )
                    continue
                seen_rids: set[str] = set()
                dup_rids: list[str] = []
                for r in reqs:
                    rid = r.get("request_id") or r.get("req_id")
                    if isinstance(rid, str) and rid.strip():
                        if rid in seen_rids:
                            dup_rids.append(rid)
                        seen_rids.add(rid)
                if dup_rids:
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{ploc}.requests",
                            message=f"Duplicate request_id(s) in requests[]: {sorted(set(dup_rids))[:5]}",
                        )
                    )
                total_normal_reqs += len(reqs)
                total_http_200 += sum(1 for r in reqs if r.get("http_status") == 200)
                total_errors += sum(1 for r in reqs if r.get("errors"))

                aborts = pv.get("aborts")
                rst_cnt = pv.get("rst_sent_count")
                if isinstance(aborts, list):
                    recomp_rst = sum(1 for a in aborts if isinstance(a, dict) and a.get("rst_sent") is True)
                    total_rst_aborts += recomp_rst
                    if rst_cnt is not None:
                        stats["checks"] += 1
                        if _is_int(rst_cnt) and int(rst_cnt) == recomp_rst == len(aborts):
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{ploc}.rst_sent_count", message=f"rst_sent_count={rst_cnt!r} != aborts({len(aborts)}, rst_sent={recomp_rst})"))
                    if "total_incl_aborts" in pv and pv["total_incl_aborts"] is not None:
                        stats["checks"] += 1
                        if _is_int(pv["total_incl_aborts"]) and int(pv["total_incl_aborts"]) == len(reqs) + len(aborts):
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{ploc}.total_incl_aborts", message=f"total_incl_aborts={pv['total_incl_aborts']!r} != {len(reqs)}+{len(aborts)}"))
                elif _is_int(rst_cnt):
                    total_rst_aborts += int(rst_cnt)

                rep_delta = pv.get("per_replica_requests_delta")
                if isinstance(rep_delta, list) and all(_is_int(x) for x in rep_delta):
                    expected_disp = len(reqs) + (len(aborts) if isinstance(aborts, list) else 0)
                    stats["checks"] += 1
                    if sum(int(x) for x in rep_delta) == expected_disp:
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{ploc}.per_replica_requests_delta", message=f"sum(per_replica_requests_delta)={sum(int(x) for x in rep_delta)} != {expected_disp}"))

                if "stop_count" in pv and pv["stop_count"] is not None:
                    recomp_stop = sum(1 for r in reqs if r.get("finish_reason") == "stop")
                    stats["checks"] += 1
                    if _is_int(pv["stop_count"]) and int(pv["stop_count"]) == recomp_stop:
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{ploc}.stop_count", message=f"stop_count={pv['stop_count']!r} != recomputed {recomp_stop}"))

                per_user_rates = [float(r["per_user_decode_tok_s"]) for r in reqs if _is_num(r.get("per_user_decode_tok_s"))]
                if len(per_user_rates) == len(reqs):
                    for fk, recomp_v, mname in (
                        ("per_user_decode_mean_tok_s", sum(per_user_rates) / len(per_user_rates), "burst_per_user_decode_mean"),
                        ("per_user_decode_min_tok_s", min(per_user_rates), "burst_per_user_decode_min"),
                        ("per_user_decode_max_tok_s", max(per_user_rates), "burst_per_user_decode_max"),
                    ):
                        if fk in pv and _is_num(pv[fk]):
                            _verify_close(float(pv[fk]), recomp_v, 0.15, f"{ploc}.{fk}", mname, f"from {len(reqs)} requests", stats, findings, verified)

    tot = node.get("totals")
    if isinstance(tot, dict):
        for fld, recomp in (
            ("total_requests", total_normal_reqs),
            ("normal_requests", total_normal_reqs),
            ("http_200_count", total_http_200),
            ("error_count", total_errors),
            ("tcp_rst_aborts_isolated", total_rst_aborts),
        ):
            if fld in tot and tot[fld] is not None:
                stats["checks"] += 1
                if _is_int(tot[fld]) and int(tot[fld]) == recomp:
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.totals.{fld}", message=f"totals.{fld}={tot[fld]!r} != recomputed {recomp}"))
        if "chaos_vram_drift_gib" in tot and tot["chaos_vram_drift_gib"] is not None and arm_chaos_drifts:
            if not _is_num(tot["chaos_vram_drift_gib"]):
                stats["checks"] += 1
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.totals.chaos_vram_drift_gib", message=f"Non-numeric chaos_vram_drift_gib={tot['chaos_vram_drift_gib']!r}"))
            else:
                _verify_close(float(tot["chaos_vram_drift_gib"]), max(arm_chaos_drifts), 0.02, f"{loc}.totals.chaos_vram_drift_gib", "totals_chaos_vram_drift_gib", "max(arm_drifts)", stats, findings, verified)


def _check_lfm25_burst_and_dspark_ab_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile LFM2.5-24B-A2B 1x plain turns, direct DSpark A/B speedups/parity, and 6x TP1 burst24 stats."""
    p1a = node.get("part1a_1x_card4_http_plain")
    if isinstance(p1a, dict) and isinstance(p1a.get("turns"), dict):
        for rk, turn in p1a["turns"].items():
            if not isinstance(turn, dict):
                continue
            tloc = f"{loc}.part1a_1x_card4_http_plain.turns.{rk}"
            ct = turn.get("completion_tokens")
            dec_ms = turn.get("decode_span_ms")
            ttft_ms = turn.get("ttft_ms")
            tot_ms = turn.get("total_ms")
            rep_dec = turn.get("sustained_decode_tok_s_excl_first")
            if rep_dec is not None:
                if not (_is_num(rep_dec) and _is_int(ct) and int(ct) > 1 and _is_num(dec_ms) and float(dec_ms) > 0.0):
                    stats["checks"] += 1
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{tloc}.sustained_decode_tok_s_excl_first",
                            message=f"Invalid LFM2.5 plain decode rate={rep_dec!r} vs ct={ct!r}, decode_span_ms={dec_ms!r}",
                        )
                    )
                else:
                    recomp_dec = (int(ct) - 1) / (float(dec_ms) / 1000.0)
                    _verify_close(
                        float(rep_dec),
                        recomp_dec,
                        max(0.2, 0.005 * abs(recomp_dec)),
                        f"{tloc}.sustained_decode_tok_s_excl_first",
                        "turn_sustained_decode_tok_s",
                        f"({int(ct)}-1)/({float(dec_ms):.2f}ms/1000)",
                        stats,
                        findings,
                        verified,
                    )
            if _is_num(tot_ms) and _is_num(ttft_ms) and _is_num(dec_ms):
                recomp_tot = float(ttft_ms) + float(dec_ms)
                _verify_close(
                    float(tot_ms),
                    recomp_tot,
                    max(0.1, 0.002 * abs(recomp_tot)),
                    f"{tloc}.total_ms",
                    "turn_total_ms",
                    f"ttft({float(ttft_ms):.2f})+decode({float(dec_ms):.2f})",
                    stats,
                    findings,
                    verified,
                )
            ast_v = turn.get("ast_verdict")
            if isinstance(ast_v, dict) and ast_v.get("status") == "PASS":
                vc = ast_v.get("vectors_checked")
                vp = ast_v.get("vectors_passed")
                stats["checks"] += 1
                if _is_int(vc) and _is_int(vp) and int(vc) > 0 and int(vp) == int(vc):
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{tloc}.ast_verdict",
                            message=f"AST PASS requires vectors_passed==vectors_checked>0 (got {vp!r}/{vc!r})",
                        )
                    )

    p1b = node.get("part1b_1x_card4_direct_engine_dspark_ab")
    if isinstance(p1b, dict) and isinstance(p1b.get("comparison"), list):
        # #799 c11: summary-row internal arithmetic check only; never drop internal label on empty/unreconciled run lists.
        suffix = "_internal_summary"
        for idx, row in enumerate(p1b["comparison"]):
            if not isinstance(row, dict):
                continue
            rloc = f"{loc}.part1b_1x_card4_direct_engine_dspark_ab.comparison[{idx}]"
            for sp_k, d_k, p_k, met in (
                ("prefill_speedup_x", "dspark_prefill_tok_s", "plain_prefill_tok_s", f"lfm25_dspark_prefill_speedup{suffix}"),
                ("decode_speedup_x", "dspark_decode_tok_s", "plain_decode_tok_s", f"lfm25_dspark_decode_speedup{suffix}"),
            ):
                if sp_k in row and row[sp_k] is not None:
                    dv, pv, rv = row.get(d_k), row.get(p_k), row[sp_k]
                    if not (_is_num(rv) and float(rv) > 0.0 and _is_num(dv) and _is_num(pv) and float(pv) > 0.0):
                        stats["checks"] += 1
                        findings.append(
                            AuditFinding(
                                check="arithmetic",
                                severity="error",
                                location=f"{rloc}.{sp_k}",
                                message=f"Invalid {sp_k}={rv!r} vs {dv!r}/{pv!r}",
                            )
                        )
                    else:
                        recomp_sp = float(dv) / float(pv)
                        _verify_close(
                            float(rv),
                            recomp_sp,
                            max(0.02, 0.01 * abs(recomp_sp)),
                            f"{rloc}.{sp_k}",
                            met,
                            f"{float(dv):.2f}/{float(pv):.2f}",
                            stats,
                            findings,
                            verified,
                        )
            p_sha = row.get("plain_gen_ids_sha256")
            d_sha = row.get("dspark_gen_ids_sha256")
            if isinstance(p_sha, str) and isinstance(d_sha, str) and isinstance(row.get("exact_token_parity"), bool):
                eq_sha = p_sha == d_sha
                stats["checks"] += 1
                if eq_sha == row["exact_token_parity"]:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{rloc}.exact_token_parity",
                            message=f"exact_token_parity={row['exact_token_parity']} contradicts gen_ids_sha256 equality ({eq_sha})",
                        )
                    )

    p2 = node.get("part2_6x_tp1_managed_b70d_bursts")
    if isinstance(p2, dict):
        for bname, barm in p2.items():
            if not isinstance(barm, dict) or not isinstance(barm.get("burst24"), dict):
                continue
            b = barm["burst24"]
            bloc = f"{loc}.part2_6x_tp1_managed_b70d_bursts.{bname}.burst24"
            reqs = b.get("requests")
            if not (isinstance(reqs, list) and reqs):
                continue
            if any(not isinstance(r, dict) for r in reqs):
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{bloc}.requests",
                        message="Malformed non-dict entry in burst24.requests[]",
                    )
                )
                continue
            seen_rids: set[str] = set()
            dup_rids: list[str] = []
            for r in reqs:
                rid = r.get("request_id") or r.get("req_id")
                if isinstance(rid, str) and rid.strip():
                    if rid in seen_rids:
                        dup_rids.append(rid)
                    seen_rids.add(rid)
            if dup_rids:
                stats["checks"] += 1
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{bloc}.requests",
                        message=f"Duplicate request_id(s) in burst24.requests[]: {sorted(set(dup_rids))[:5]}",
                    )
                )
            rep_delta = b.get("per_replica_requests_delta")
            if isinstance(rep_delta, list) and all(_is_int(x) for x in rep_delta):
                stats["checks"] += 1
                if sum(int(x) for x in rep_delta) == len(reqs):
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{bloc}.per_replica_requests_delta",
                            message=f"sum(per_replica_requests_delta)={sum(int(x) for x in rep_delta)} != len(requests)={len(reqs)}",
                        )
                    )
            if "stop_count" in b and b["stop_count"] is not None:
                recomp_stop = sum(1 for r in reqs if r.get("finish_reason") == "stop")
                stats["checks"] += 1
                if _is_int(b["stop_count"]) and int(b["stop_count"]) == recomp_stop:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{bloc}.stop_count",
                            message=f"stop_count={b['stop_count']!r} != recomputed {recomp_stop}",
                        )
                    )
            per_user_rates = [float(r["per_user_decode_tok_s"]) for r in reqs if _is_num(r.get("per_user_decode_tok_s"))]
            if len(per_user_rates) == len(reqs):
                mean_r = sum(per_user_rates) / len(per_user_rates)
                for fk, recomp_v, mname in (
                    ("per_user_decode_mean_tok_s", mean_r, "burst_per_user_decode_mean"),
                    ("per_user_decode_min_tok_s", min(per_user_rates), "burst_per_user_decode_min"),
                    ("per_user_decode_max_tok_s", max(per_user_rates), "burst_per_user_decode_max"),
                ):
                    if fk in b and _is_num(b[fk]):
                        _verify_close(
                            float(b[fk]),
                            recomp_v,
                            0.1,
                            f"{bloc}.{fk}",
                            mname,
                            f"from {len(reqs)} requests",
                            stats,
                            findings,
                            verified,
                        )


def _check_fdinfo_total(
    container: dict[str, Any],
    dict_key: str,
    total_key: str,
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    fd = container.get(dict_key)
    tot = container.get(total_key)
    if isinstance(fd, dict) and fd and tot is not None and all(_is_num(v) for v in fd.values()):
        if not _is_num(tot):
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.{total_key}",
                    message=f"Non-numeric {total_key}={tot!r}",
                )
            )
            return
        recomp = sum(float(v) for v in fd.values())
        _verify_close(
            float(tot),
            recomp,
            0.02,
            f"{loc}.{total_key}",
            total_key,
            f"sum({dict_key})",
            stats,
            findings,
            verified,
        )


def _check_burst_requests_extra(
    b: dict[str, Any],
    bloc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile burst request uniqueness, stop/reasoning/ast/strict-rsn0/pass-only rates, aborts, replica deltas, and per-user decode."""
    reqs = b.get("requests")
    if not isinstance(reqs, list) or not reqs:
        if (
            any(b.get(k) is not None for k in ("ast_ok_count", "strict_rsn0_pass_count", "reasoning_empty_count", "think_tag_count"))
            or (_is_int(b.get("total_requests")) and int(b["total_requests"]) > 0)
        ):
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{bloc}.requests",
                    message="Missing or empty requests[] in burst container with summary counters",
                )
            )
        return
    if any(not isinstance(r, dict) for r in reqs):
        stats["checks"] += 1
        findings.append(
            AuditFinding(
                check="arithmetic",
                severity="error",
                location=f"{bloc}.requests",
                message="Malformed non-dict entry in requests[]",
            )
        )
        return
    seen_rids: set[str] = set()
    dup_rids: list[str] = []
    for r in reqs:
        rid = r.get("request_id") or r.get("req_id")
        if isinstance(rid, str) and rid.strip():
            if rid in seen_rids:
                dup_rids.append(rid)
            seen_rids.add(rid)
    if dup_rids:
        stats["checks"] += 1
        findings.append(
            AuditFinding(
                check="arithmetic",
                severity="error",
                location=f"{bloc}.requests",
                message=f"Duplicate request_id(s) in requests[]: {sorted(set(dup_rids))[:5]}",
            )
        )

    aborts = b.get("aborts")
    abort_n = len(aborts) if isinstance(aborts, list) else 0
    if isinstance(aborts, list):
        recomp_rst = sum(1 for a in aborts if isinstance(a, dict) and a.get("rst_sent") is True)
        if b.get("abort_requests") is not None:
            stats["checks"] += 1
            if _is_int(b["abort_requests"]) and int(b["abort_requests"]) == abort_n:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.abort_requests", message=f"abort_requests={b['abort_requests']!r} != len(aborts)={abort_n}"))
        if b.get("rst_sent_count") is not None:
            stats["checks"] += 1
            if _is_int(b["rst_sent_count"]) and int(b["rst_sent_count"]) == recomp_rst:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.rst_sent_count", message=f"rst_sent_count={b['rst_sent_count']!r} != recomputed {recomp_rst}"))
        if b.get("total_launched_requests") is not None:
            stats["checks"] += 1
            if _is_int(b["total_launched_requests"]) and int(b["total_launched_requests"]) == len(reqs) + abort_n:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.total_launched_requests", message=f"total_launched_requests={b['total_launched_requests']!r} != {len(reqs)}+{abort_n}"))
    if b.get("normal_requests") is not None:
        stats["checks"] += 1
        if _is_int(b["normal_requests"]) and int(b["normal_requests"]) == len(reqs):
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.normal_requests", message=f"normal_requests={b['normal_requests']!r} != len(requests)={len(reqs)}"))

    rep_delta = b.get("per_replica_requests_delta")
    if isinstance(rep_delta, list) and all(_is_int(x) for x in rep_delta):
        expected_disp = len(reqs) + abort_n
        stats["checks"] += 1
        if sum(int(x) for x in rep_delta) == expected_disp:
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.per_replica_requests_delta", message=f"sum(per_replica_requests_delta)={sum(int(x) for x in rep_delta)} != {expected_disp}"))

    if b.get("stop_count") is not None:
        recomp_stop = sum(1 for r in reqs if r.get("finish_reason") == "stop")
        stats["checks"] += 1
        if _is_int(b["stop_count"]) and int(b["stop_count"]) == recomp_stop:
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.stop_count", message=f"stop_count={b['stop_count']!r} != recomputed {recomp_stop}"))

    is_ast_suite = (
        "ast_ok_count" in b
        or "strict_rsn0_pass_count" in b
        or any("ast_ok" in r or "strict_rsn0_pass" in r for r in reqs)
    )
    require_think_bool = "think_tag_count" in b or any("has_think_tag" in r for r in reqs)
    require_strict_row = "strict_rsn0_pass_count" in b or any("strict_rsn0_pass" in r for r in reqs)
    require_rsn_fields = is_ast_suite or require_strict_row or ("reasoning_empty_count" in b)

    # Per-row typed validation & cross-checks (#799 c12: never trust strict_rsn0_pass without checking raw evidence)
    row_evidence_ok = True
    for idx, r in enumerate(reqs):
        rloc = f"{bloc}.requests[{idx}]"
        rc = r.get("reasoning_chars")
        re_flag = r.get("reasoning_empty")
        rc_valid = _is_int(rc) and int(rc) >= 0
        re_valid = isinstance(re_flag, bool)

        if require_rsn_fields or "reasoning_chars" in r or "reasoning_empty" in r:
            if "reasoning_chars" in r or is_ast_suite or require_strict_row:
                stats["checks"] += 1
                if rc_valid:
                    stats["passed"] += 1
                else:
                    row_evidence_ok = False
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.reasoning_chars", message=f"Invalid or missing nonnegative int reasoning_chars={rc!r}"))
            if "reasoning_empty" in r or is_ast_suite or require_strict_row:
                stats["checks"] += 1
                if re_valid:
                    stats["passed"] += 1
                else:
                    row_evidence_ok = False
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.reasoning_empty", message=f"Invalid or missing bool reasoning_empty={re_flag!r}"))
            if rc_valid and re_valid:
                stats["checks"] += 1
                if re_flag == (int(rc) == 0):
                    stats["passed"] += 1
                else:
                    row_evidence_ok = False
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.reasoning_empty", message=f"reasoning_empty={re_flag} contradicts reasoning_chars={rc}"))

        if is_ast_suite or "ast_ok" in r:
            stats["checks"] += 1
            if isinstance(r.get("ast_ok"), bool):
                stats["passed"] += 1
            else:
                row_evidence_ok = False
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.ast_ok", message=f"Invalid or missing bool ast_ok={r.get('ast_ok')!r}"))

        if require_think_bool:
            stats["checks"] += 1
            if isinstance(r.get("has_think_tag"), bool):
                stats["passed"] += 1
            else:
                row_evidence_ok = False
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.has_think_tag", message=f"Invalid or missing bool has_think_tag={r.get('has_think_tag')!r}"))

        if require_strict_row:
            s_flag = r.get("strict_rsn0_pass")
            p_flag = r.get("pass")
            a_flag = r.get("ast_ok")
            fin = r.get("finish_reason")
            ht_flag = r.get("has_think_tag")
            stats["checks"] += 1
            if not (
                isinstance(s_flag, bool)
                and isinstance(p_flag, bool)
                and isinstance(a_flag, bool)
                and isinstance(fin, str)
                and rc_valid
                and re_valid
                and (not require_think_bool or isinstance(ht_flag, bool))
            ):
                row_evidence_ok = False
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.strict_rsn0_pass", message=f"Incomplete/invalid typed evidence for strict_rsn0_pass={s_flag!r}"))
            else:
                expected_strict = (
                    p_flag is True
                    and a_flag is True
                    and fin == "stop"
                    and int(rc) == 0
                    and re_flag is True
                    and (ht_flag is not True)
                )
                if s_flag == expected_strict:
                    stats["passed"] += 1
                else:
                    row_evidence_ok = False
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{rloc}.strict_rsn0_pass",
                            message=(
                                f"strict_rsn0_pass={s_flag} contradicts raw evidence "
                                f"(pass={p_flag}, ast_ok={a_flag}, finish_reason={fin!r}, "
                                f"reasoning_chars={rc}, reasoning_empty={re_flag}, has_think_tag={ht_flag!r})"
                            ),
                        )
                    )

    if b.get("reasoning_empty_count") is not None:
        stats["checks"] += 1
        if is_ast_suite or require_strict_row:
            all_rsn_typed = all(
                _is_int(r.get("reasoning_chars")) and int(r["reasoning_chars"]) >= 0 and isinstance(r.get("reasoning_empty"), bool)
                for r in reqs
            )
            recomp_rsn = sum(1 for r in reqs if _is_int(r.get("reasoning_chars")) and int(r["reasoning_chars"]) == 0 and r.get("reasoning_empty") is True)
            if all_rsn_typed and _is_int(b["reasoning_empty_count"]) and int(b["reasoning_empty_count"]) == recomp_rsn:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.reasoning_empty_count", message=f"reasoning_empty_count={b['reasoning_empty_count']!r} != recomputed {recomp_rsn} (all_typed={all_rsn_typed})"))
        else:
            recomp_rsn = sum(1 for r in reqs if r.get("reasoning_empty") is True or (_is_int(r.get("reasoning_chars")) and int(r["reasoning_chars"]) == 0 and "reasoning_empty" not in r))
            if _is_int(b["reasoning_empty_count"]) and int(b["reasoning_empty_count"]) == recomp_rsn:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.reasoning_empty_count", message=f"reasoning_empty_count={b['reasoning_empty_count']!r} != recomputed {recomp_rsn}"))

    if b.get("strict_rsn0_pass_count") is not None:
        recomp_strict_rsn0 = sum(
            1
            for r in reqs
            if r.get("pass") is True
            and r.get("ast_ok") is True
            and r.get("finish_reason") == "stop"
            and _is_int(r.get("reasoning_chars"))
            and int(r["reasoning_chars"]) == 0
            and r.get("reasoning_empty") is True
            and r.get("has_think_tag") is not True
        )
        stats["checks"] += 1
        if row_evidence_ok and _is_int(b["strict_rsn0_pass_count"]) and int(b["strict_rsn0_pass_count"]) == recomp_strict_rsn0:
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.strict_rsn0_pass_count", message=f"strict_rsn0_pass_count={b['strict_rsn0_pass_count']!r} != evidence-recomputed {recomp_strict_rsn0} (row_evidence_ok={row_evidence_ok})"))

    if b.get("think_tag_count") is not None:
        all_ht_typed = all(isinstance(r.get("has_think_tag"), bool) for r in reqs)
        recomp_think_tag = sum(1 for r in reqs if r.get("has_think_tag") is True)
        stats["checks"] += 1
        if all_ht_typed and _is_int(b["think_tag_count"]) and int(b["think_tag_count"]) == recomp_think_tag:
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.think_tag_count", message=f"think_tag_count={b['think_tag_count']!r} != recomputed {recomp_think_tag} (all_typed={all_ht_typed})"))

    if b.get("ast_ok_count") is not None:
        all_ast_typed = all(isinstance(r.get("ast_ok"), bool) for r in reqs)
        recomp_ast = sum(1 for r in reqs if r.get("ast_ok") is True)
        stats["checks"] += 1
        if all_ast_typed and _is_int(b["ast_ok_count"]) and int(b["ast_ok_count"]) == recomp_ast:
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.ast_ok_count", message=f"ast_ok_count={b['ast_ok_count']!r} != recomputed {recomp_ast} (all_typed={all_ast_typed})"))

    pass_reqs = [r for r in reqs if r.get("pass") is True]
    pass_ct = sum(int(r["completion_tokens"]) for r in pass_reqs if _is_int(r.get("completion_tokens")))
    wall_s = float(b["wall_s"]) if _is_num(b.get("wall_s")) and float(b["wall_s"]) > 0.0 else None
    if b.get("pass_completion_tokens") is not None:
        stats["checks"] += 1
        if _is_int(b["pass_completion_tokens"]) and int(b["pass_completion_tokens"]) == pass_ct:
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.pass_completion_tokens", message=f"pass_completion_tokens={b['pass_completion_tokens']!r} != recomputed {pass_ct}"))
    if b.get("pass_only_decode_tok_s") is not None:
        if not (_is_num(b["pass_only_decode_tok_s"]) and wall_s is not None):
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.pass_only_decode_tok_s", message=f"Invalid pass_only_decode_tok_s={b['pass_only_decode_tok_s']!r} (wall_s={wall_s!r})"))
        else:
            recomp_po = pass_ct / wall_s
            _verify_close(float(b["pass_only_decode_tok_s"]), recomp_po, max(0.08, 0.005 * abs(recomp_po)), f"{bloc}.pass_only_decode_tok_s", "pass_only_decode_tok_s", f"{pass_ct}/{wall_s:.3f}s", stats, findings, verified)
    if b.get("pass_only_tasks_per_s") is not None:
        if not (_is_num(b["pass_only_tasks_per_s"]) and wall_s is not None):
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.pass_only_tasks_per_s", message=f"Invalid pass_only_tasks_per_s={b['pass_only_tasks_per_s']!r} (wall_s={wall_s!r})"))
        else:
            recomp_ts = len(pass_reqs) / wall_s
            _verify_close(float(b["pass_only_tasks_per_s"]), recomp_ts, max(0.01, 0.005 * abs(recomp_ts)), f"{bloc}.pass_only_tasks_per_s", "pass_only_tasks_per_s", f"{len(pass_reqs)}/{wall_s:.3f}s", stats, findings, verified)

    per_user_rates = [float(r["per_user_decode_tok_s"]) for r in reqs if _is_num(r.get("per_user_decode_tok_s"))]
    if len(per_user_rates) == len(reqs):
        for fk, recomp_v, mname in (
            ("per_user_decode_mean_tok_s", sum(per_user_rates) / len(per_user_rates), "burst_per_user_decode_mean"),
            ("per_user_decode_min_tok_s", min(per_user_rates), "burst_per_user_decode_min"),
            ("per_user_decode_max_tok_s", max(per_user_rates), "burst_per_user_decode_max"),
        ):
            if fk in b and _is_num(b[fk]):
                _verify_close(float(b[fk]), recomp_v, 0.15, f"{bloc}.{fk}", mname, f"from {len(reqs)} requests", stats, findings, verified)

    _check_fdinfo_total(b, "fdinfo_after_gib", "fdinfo_after_total_gib", bloc, stats, findings, verified)


def _check_lfm25_wavefq_fr_thinking_off_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile Wave FQ/FR LFM2.5 #813 thinking-off Card-4 AST, managed DSpark exact text/speedup, and 6x TP1 burst24."""
    p1 = node.get("part1_card4_thinking_off_clean_ast")
    p2 = node.get("part2_card4_dspark_managed_daemon")
    p3 = node.get("part3_6x_tp1_verified_goodput")
    if not (isinstance(p1, dict) and isinstance(p2, dict) and isinstance(p3, dict)):
        return

    def _check_card4_case(case: dict[str, Any], cloc: str) -> None:
        rtxt = case.get("response_text")
        rbytes = case.get("response_bytes")
        if isinstance(rtxt, str) and rbytes is not None:
            actual_b = len(rtxt.encode("utf-8"))
            stats["checks"] += 1
            if _is_int(rbytes) and int(rbytes) == actual_b:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.response_bytes", message=f"response_bytes={rbytes!r} != utf8 len {actual_b}"))
        rchars = case.get("reasoning_chars")
        rempty = case.get("reasoning_empty")
        if _is_int(rchars) and isinstance(rempty, bool):
            stats["checks"] += 1
            if rempty == (int(rchars) == 0):
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.reasoning_empty", message=f"reasoning_empty={rempty} contradicts reasoning_chars={rchars}"))
        ast_v = case.get("ast_verdict")
        if isinstance(ast_v, dict) and ast_v.get("status") == "PASS":
            vc, vp = ast_v.get("vectors_checked"), ast_v.get("vectors_passed")
            stats["checks"] += 1
            if _is_int(vc) and _is_int(vp) and int(vc) > 0 and int(vp) == int(vc):
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.ast_verdict", message=f"AST PASS requires vectors_passed==vectors_checked>0 (got {vp!r}/{vc!r})"))
            if isinstance(rtxt, str) and rtxt.strip():
                indep = evaluate_coding_agent_python_ast(rtxt)
                stats["checks"] += 1
                if indep.get("status") == "PASS":
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.response_text", message=f"Independent AST check disagreed with reported PASS: {indep.get('status')} ({indep.get('diagnosis')})"))

    _check_fdinfo_total(p1, "fdinfo_ready_gib", "fdinfo_ready_total_gib", f"{loc}.part1_card4_thinking_off_clean_ast", stats, findings, verified)
    cases = p1.get("cases")
    if isinstance(cases, dict):
        for ck, cv in cases.items():
            if isinstance(cv, dict):
                _check_card4_case(cv, f"{loc}.part1_card4_thinking_off_clean_ast.cases.{ck}")

    _check_fdinfo_total(p2, "fdinfo_ready_gib", "fdinfo_ready_total_gib", f"{loc}.part2_card4_dspark_managed_daemon", stats, findings, verified)
    dcase = p2.get("case")
    if isinstance(dcase, dict):
        _check_card4_case(dcase, f"{loc}.part2_card4_dspark_managed_daemon.case")
        p1a = cases.get("1a_reasoning_effort_none") if isinstance(cases, dict) else None
        if isinstance(p1a, dict):
            if isinstance(p2.get("plain_vs_dspark_exact_text_match"), bool) and isinstance(p1a.get("response_text"), str) and isinstance(dcase.get("response_text"), str):
                p_sha = hashlib.sha256(p1a["response_text"].encode("utf-8")).hexdigest()
                d_sha = hashlib.sha256(dcase["response_text"].encode("utf-8")).hexdigest()
                eq_txt = p_sha == d_sha
                stats["checks"] += 1
                if eq_txt == p2["plain_vs_dspark_exact_text_match"]:
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.part2_card4_dspark_managed_daemon.plain_vs_dspark_exact_text_match", message=f"plain_vs_dspark_exact_text_match={p2['plain_vs_dspark_exact_text_match']} contradicts sha256 equality ({eq_txt})"))
            rep_sp = p2.get("plain_vs_dspark_decode_speedup_x")
            if rep_sp is not None:
                pv = p1a.get("sustained_decode_tok_s_excl_first")
                dv = dcase.get("sustained_decode_tok_s_excl_first")
                if not (_is_num(rep_sp) and _is_num(pv) and float(pv) > 0.0 and _is_num(dv)):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.part2_card4_dspark_managed_daemon.plain_vs_dspark_decode_speedup_x", message=f"Invalid plain_vs_dspark_decode_speedup_x={rep_sp!r}"))
                else:
                    recomp_sp = float(dv) / float(pv)
                    _verify_close(float(rep_sp), recomp_sp, 0.02, f"{loc}.part2_card4_dspark_managed_daemon.plain_vs_dspark_decode_speedup_x", "lfm25_managed_dspark_speedup_x", f"{float(dv):.2f}/{float(pv):.2f}", stats, findings, verified)

    _check_fdinfo_total(p3, "fdinfo_ready_gib", "fdinfo_ready_total_gib", f"{loc}.part3_6x_tp1_verified_goodput", stats, findings, verified)
    if isinstance(p3.get("burst24"), dict):
        _check_burst_requests_extra(p3["burst24"], f"{loc}.part3_6x_tp1_verified_goodput.burst24", stats, findings, verified)


def _check_lfm25_dspark_6x_verified_goodput_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile LFM2.5-24B-A2B 6x TP1 DSpark explicit-spec, terse chaos, VRAM drift, and Card-4 [DSPARK_STATS]."""
    tmeta = node.get("terse_burst24_suite_meta")
    b_r1 = node.get("burst24_r1")
    b_exp = node.get("burst24_explicit_r1")
    if not (isinstance(tmeta, dict) and isinstance(b_r1, dict) and isinstance(b_exp, dict)):
        return

    _check_fdinfo_total(tmeta, "fdinfo_ready_gib", "fdinfo_ready_total_gib", f"{loc}.terse_burst24_suite_meta", stats, findings, verified)
    for bk in ("burst24_r1", "burst24_r2", "burst24_rst", "post_chaos_6req", "burst24_explicit_r1"):
        bv = node.get(bk)
        if isinstance(bv, dict):
            _check_burst_requests_extra(bv, f"{loc}.{bk}", stats, findings, verified)

    b_rst = node.get("burst24_rst") if isinstance(node.get("burst24_rst"), dict) else {}
    b_post = node.get("post_chaos_6req") if isinstance(node.get("post_chaos_6req"), dict) else {}
    for drift_k, end_c, start_c in (
        ("vram_ready_to_post_r1_lazy_alloc_gib", b_r1.get("fdinfo_after_total_gib"), tmeta.get("fdinfo_ready_total_gib")),
        ("vram_post_r1_to_post_recovery_drift_gib", b_post.get("fdinfo_after_total_gib"), b_r1.get("fdinfo_after_total_gib")),
        ("vram_post_rst_to_post_recovery_drift_gib", b_post.get("fdinfo_after_total_gib"), b_rst.get("fdinfo_after_total_gib")),
    ):
        if drift_k in tmeta and tmeta[drift_k] is not None and _is_num(end_c) and _is_num(start_c):
            if not _is_num(tmeta[drift_k]):
                stats["checks"] += 1
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.terse_burst24_suite_meta.{drift_k}", message=f"Non-numeric {drift_k}={tmeta[drift_k]!r}"))
            else:
                _verify_close(float(tmeta[drift_k]), float(end_c) - float(start_c), 0.02, f"{loc}.terse_burst24_suite_meta.{drift_k}", drift_k, f"{float(end_c):.3f}-{float(start_c):.3f}", stats, findings, verified)

    emeta = node.get("explicit_spec_6x_meta")
    if isinstance(emeta, dict):
        _check_fdinfo_total(emeta, "fdinfo_ready_gib", "fdinfo_ready_total_gib", f"{loc}.explicit_spec_6x_meta", stats, findings, verified)
        imp = emeta.get("implied_6x_steady_state_decode_tok_s")
        p50 = b_exp.get("per_user_decode_p50_tok_s")
        if imp is not None and _is_num(p50):
            if not _is_num(imp):
                stats["checks"] += 1
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.explicit_spec_6x_meta.implied_6x_steady_state_decode_tok_s", message=f"Non-numeric implied_6x={imp!r}"))
            else:
                _verify_close(float(imp), 6.0 * float(p50), 0.5, f"{loc}.explicit_spec_6x_meta.implied_6x_steady_state_decode_tok_s", "implied_6x_steady_state_decode_tok_s", f"6*{float(p50):.2f}", stats, findings, verified)

    rc = node.get("root_cause_card4")
    ds = rc.get("dspark_stats_k7_vs_k5") if isinstance(rc, dict) else None
    if isinstance(ds, dict):
        for arm_k in ("k7_default", "k5_explicit"):
            arm_v = ds.get(arm_k)
            if not isinstance(arm_v, dict) or not isinstance(arm_v.get("cases"), list):
                continue
            for idx, c in enumerate(arm_v["cases"]):
                if not isinstance(c, dict) or not isinstance(c.get("dspark_stats"), dict):
                    continue
                st = c["dspark_stats"]
                cloc = f"{loc}.root_cause_card4.dspark_stats_k7_vs_k5.{arm_k}.cases[{idx}].dspark_stats"
                steps, drafted, accepted = st.get("steps"), st.get("drafted"), st.get("accepted")
                if _is_int(drafted) and int(drafted) > 0 and _is_int(accepted) and _is_num(st.get("accept_rate")):
                    _verify_close(float(st["accept_rate"]), int(accepted) / int(drafted), 0.002, f"{cloc}.accept_rate", "dspark_accept_rate", f"{accepted}/{drafted}", stats, findings, verified)
                if _is_int(steps) and int(steps) > 0 and _is_int(accepted) and _is_num(st.get("al")):
                    _verify_close(float(st["al"]), (int(accepted) + int(steps)) / int(steps), 0.002, f"{cloc}.al", "dspark_accept_length", f"({accepted}+{steps})/{steps}", stats, findings, verified)


def _check_6x_ast_verified_goodput_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile 6x B70 AST-verified goodput receipts (Qwen4, Inkling-2-Mini, Muse-1.5, DeepSeek-V4.1 EP6, etc.)."""
    # Avoid double-checking the LFM2.5 DSpark 6x receipt or Qwen4 1x->6x DP scaling ladder.
    if isinstance(node.get("terse_burst24_suite_meta"), dict) or isinstance(node.get("scaling_ladder_summary"), list):
        return
    ast_bursts = [
        (k, v)
        for k, v in node.items()
        if str(k).startswith("burst")
        and isinstance(v, dict)
        and isinstance(v.get("requests"), list)
        and "ast_ok_count" in v
    ]
    if not ast_bursts:
        return

    for meta_k in ("server_meta", "part1_card4_thinking_off_anchor", "part2_6x_s8_meta", "part3_6x_s16_meta"):
        mv = node.get(meta_k)
        if isinstance(mv, dict):
            _check_fdinfo_total(mv, "fdinfo_ready_gib", "fdinfo_ready_total_gib", f"{loc}.{meta_k}", stats, findings, verified)

    p1 = node.get("part1_card4_thinking_off_anchor")
    if isinstance(p1, dict) and isinstance(p1.get("cases"), dict):
        for ck, cv in p1["cases"].items():
            if not isinstance(cv, dict):
                continue
            cloc = f"{loc}.part1_card4_thinking_off_anchor.cases.{ck}"
            rc, re_flag = cv.get("reasoning_chars"), cv.get("reasoning_empty")
            if _is_int(rc) and isinstance(re_flag, bool):
                stats["checks"] += 1
                if re_flag == (int(rc) == 0):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.reasoning_empty", message=f"reasoning_empty={re_flag} contradicts reasoning_chars={rc}"))
            ast_v = cv.get("ast_verdict")
            if isinstance(ast_v, dict) and ast_v.get("status") == "PASS":
                vc, vp = ast_v.get("vectors_checked"), ast_v.get("vectors_passed")
                stats["checks"] += 1
                if _is_int(vc) and _is_int(vp) and int(vc) > 0 and int(vp) == int(vc):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.ast_verdict", message=f"AST PASS requires vectors_passed==vectors_checked>0 (got {vp!r}/{vc!r})"))

    for bk, bv in ast_bursts:
        _check_burst_requests_extra(bv, f"{loc}.{bk}", stats, findings, verified)


def _check_wavefv_ep4_scaling_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile Wave FV b70d --spec live seal + 4x EP4 AST bursts + EP6-vs-EP4 H2H scaling ratios."""
    p1 = node.get("part1_wavefv_b70d_spec_proof")
    p2 = node.get("part2_4x_b70_ep4_meta")
    h2h = node.get("ep6_vs_ep4_h2h_comparison")
    if not (isinstance(p1, dict) and isinstance(p2, dict) and isinstance(h2h, dict)):
        return

    _check_fdinfo_total(p1, "fdinfo_ready_gib", "fdinfo_ready_total_gib", f"{loc}.part1_wavefv_b70d_spec_proof", stats, findings, verified)
    _check_fdinfo_total(p2, "fdinfo_ready_gib", "fdinfo_ready_total_gib", f"{loc}.part2_4x_b70_ep4_meta", stats, findings, verified)

    for case_k, case_obj in (
        ("spec5_pre_invalid_switch", p1.get("spec5_pre_invalid_switch")),
        (
            "invalid_spec8_server_rejection.post_rejection_case",
            (p1.get("invalid_spec8_server_rejection") or {}).get("post_rejection_case")
            if isinstance(p1.get("invalid_spec8_server_rejection"), dict)
            else None,
        ),
    ):
        if not isinstance(case_obj, dict):
            continue
        cloc = f"{loc}.part1_wavefv_b70d_spec_proof.{case_k}"
        rc, re_flag = case_obj.get("reasoning_chars"), case_obj.get("reasoning_empty")
        if _is_int(rc) and isinstance(re_flag, bool):
            stats["checks"] += 1
            if re_flag == (int(rc) == 0):
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.reasoning_empty", message=f"reasoning_empty={re_flag} contradicts reasoning_chars={rc}"))
        ast_v = case_obj.get("ast_verdict")
        if isinstance(ast_v, dict) and ast_v.get("status") == "PASS":
            vc, vp = ast_v.get("vectors_checked"), ast_v.get("vectors_passed")
            stats["checks"] += 1
            if _is_int(vc) and _is_int(vp) and int(vc) > 0 and int(vp) == int(vc):
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.ast_verdict", message=f"AST PASS requires vectors_passed==vectors_checked>0 (got {vp!r}/{vc!r})"))

    for ep4_k, h2h_k in (("ep4_burst32_ast", "burst32_ast"), ("ep4_burst64_ast", "burst64_ast")):
        bv = node.get(ep4_k)
        if isinstance(bv, dict):
            _check_burst_requests_extra(bv, f"{loc}.{ep4_k}", stats, findings, verified)
        hv = h2h.get(h2h_k)
        if isinstance(hv, dict):
            hloc = f"{loc}.ep6_vs_ep4_h2h_comparison.{h2h_k}"
            if isinstance(bv, dict):
                if hv.get("completion_tokens") is not None and _is_int(bv.get("total_completion_tokens")):
                    stats["checks"] += 1
                    if _is_int(hv["completion_tokens"]) and int(hv["completion_tokens"]) == int(bv["total_completion_tokens"]):
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{hloc}.completion_tokens", message=f"completion_tokens={hv['completion_tokens']!r} != {ep4_k}.total_completion_tokens={bv['total_completion_tokens']}"))
                if hv.get("ep4_agg_tok_s") is not None and _is_num(bv.get("agg_decode_goodput_tok_s")):
                    if not _is_num(hv["ep4_agg_tok_s"]):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{hloc}.ep4_agg_tok_s", message=f"Non-numeric ep4_agg_tok_s={hv['ep4_agg_tok_s']!r}"))
                    else:
                        _verify_close(float(hv["ep4_agg_tok_s"]), float(bv["agg_decode_goodput_tok_s"]), 0.05, f"{hloc}.ep4_agg_tok_s", "ep4_h2h_agg_tok_s", f"{ep4_k}.agg_decode_goodput_tok_s", stats, findings, verified)
                if hv.get("ep4_tasks_per_s") is not None and _is_num(bv.get("pass_only_tasks_per_s")):
                    if not _is_num(hv["ep4_tasks_per_s"]):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{hloc}.ep4_tasks_per_s", message=f"Non-numeric ep4_tasks_per_s={hv['ep4_tasks_per_s']!r}"))
                    else:
                        _verify_close(float(hv["ep4_tasks_per_s"]), float(bv["pass_only_tasks_per_s"]), 0.005, f"{hloc}.ep4_tasks_per_s", "ep4_h2h_tasks_per_s", f"{ep4_k}.pass_only_tasks_per_s", stats, findings, verified)
            sp = hv.get("ep6_over_ep4_speedup")
            ep6_r = hv.get("ep6_agg_tok_s")
            ep4_r = hv.get("ep4_agg_tok_s")
            if sp is not None:
                if not (_is_num(sp) and _is_num(ep6_r) and _is_num(ep4_r) and float(ep4_r) > 0.0):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{hloc}.ep6_over_ep4_speedup", message=f"Invalid ep6_over_ep4_speedup={sp!r} vs {ep6_r!r}/{ep4_r!r}"))
                else:
                    recomp_sp = float(ep6_r) / float(ep4_r)
                    _verify_close(float(sp), recomp_sp, 0.02, f"{hloc}.ep6_over_ep4_speedup", "ep6_over_ep4_speedup", f"{float(ep6_r):.2f}/{float(ep4_r):.2f}", stats, findings, verified)


def _check_qwen4_dp_scaling_ladder_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile matched 1x->2x->4x->6x TP1 DP scaling ladders (Qwen4+DBlaze-V4 & Muse-Glimmer-1.5), fdinfo totals, and speedup/efficiency arithmetic."""
    ladder_key = (
        "scaling_ladder_summary"
        if isinstance(node.get("scaling_ladder_summary"), list)
        else ("muse_scaling_ladder_summary" if isinstance(node.get("muse_scaling_ladder_summary"), list) else None)
    )
    if ladder_key is None or not isinstance(node.get("rung_1x_meta"), dict):
        return
    ladder = node[ladder_key]
    if not ladder:
        stats["checks"] += 1
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.{ladder_key}", message=f"Empty {ladder_key}[]"))
        return

    for meta_k in ("rung_1x_meta", "rung_2x_meta", "rung_4x_meta"):
        mv = node.get(meta_k)
        if isinstance(mv, dict):
            _check_fdinfo_total(mv, "fdinfo_ready_gib", "fdinfo_ready_total_gib", f"{loc}.{meta_k}", stats, findings, verified)

    for bk in ("burst16_ast", "burst32_ast", "burst64_ast"):
        bv = node.get(bk)
        if isinstance(bv, dict):
            _check_burst_requests_extra(bv, f"{loc}.{bk}", stats, findings, verified)

    ref6_key = next((k for k, v in node.items() if k.startswith("ref_6x_burst96_ast_") and isinstance(v, dict)), None)
    ref6 = node.get(ref6_key) if ref6_key else None
    if isinstance(ref6, dict) and ref6_key:
        rloc = f"{loc}.{ref6_key}"
        w6 = ref6.get("wall_s")
        ct6 = ref6.get("total_completion_tokens")
        agg6 = ref6.get("agg_decode_goodput_tok_s")
        if _is_num(w6) and float(w6) > 0.0 and _is_int(ct6) and _is_num(agg6):
            recomp6 = int(ct6) / float(w6)
            _verify_close(float(agg6), recomp6, max(1.0, 0.005 * abs(recomp6)), f"{rloc}.agg_decode_goodput_tok_s", "ref_6x_agg_decode_goodput", f"{ct6}/{float(w6):.3f}s", stats, findings, verified)
        if _is_num(w6) and float(w6) > 0.0 and _is_int(ref6.get("pass_count")) and _is_num(ref6.get("pass_only_tasks_per_s")):
            recomp_t6 = int(ref6["pass_count"]) / float(w6)
            _verify_close(float(ref6["pass_only_tasks_per_s"]), recomp_t6, max(0.05, 0.005 * abs(recomp_t6)), f"{rloc}.pass_only_tasks_per_s", "ref_6x_pass_only_tasks_per_s", f"{ref6['pass_count']}/{float(w6):.3f}s", stats, findings, verified)
        rep6 = ref6.get("per_replica_requests_delta")
        if isinstance(rep6, list) and all(_is_int(x) for x in rep6) and _is_int(ref6.get("total_requests")):
            stats["checks"] += 1
            if sum(int(x) for x in rep6) == int(ref6["total_requests"]):
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.per_replica_requests_delta", message=f"sum(per_replica_requests_delta)={sum(int(x) for x in rep6)} != total_requests={ref6['total_requests']}"))

    src_by_cards: dict[int, tuple[str, dict[str, Any]]] = {}
    for c_n, key_n in ((1, "burst16_ast"), (2, "burst32_ast"), (4, "burst64_ast")):
        bv = node.get(key_n)
        if isinstance(bv, dict):
            src_by_cards[c_n] = (key_n, bv)
    if ref6_key and isinstance(ref6, dict):
        src_by_cards[6] = (ref6_key, ref6)

    b1 = node.get("burst16_ast")
    base_1x_agg = float(b1["agg_decode_goodput_tok_s"]) if isinstance(b1, dict) and _is_num(b1.get("agg_decode_goodput_tok_s")) and float(b1["agg_decode_goodput_tok_s"]) > 0.0 else None
    seen_cards: set[int] = set()
    observed_cards_order: list[int] = []
    metric_prefix = "muse_dp" if ladder_key == "muse_scaling_ladder_summary" else "qwen4_dp"

    for idx, row in enumerate(ladder):
        rloc = f"{loc}.{ladder_key}[{idx}]"
        if not isinstance(row, dict) or not _is_int(row.get("cards")) or int(row["cards"]) <= 0:
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=rloc, message=f"Malformed {ladder_key} row: {row!r}"))
            continue
        cards = int(row["cards"])
        stats["checks"] += 1
        if cards in seen_cards:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.cards", message=f"Duplicate cards={cards} in {ladder_key}"))
            continue
        seen_cards.add(cards)
        observed_cards_order.append(cards)
        stats["passed"] += 1

        src = src_by_cards.get(cards)
        if src is None:
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=rloc, message=f"No backing burst object for cards={cards}"))
            continue
        src_k, src_b = src

        tot_r = src_b.get("total_requests")
        ast_r = src_b.get("ast_ok_count")
        rsn_r = src_b.get("reasoning_empty_count")
        if isinstance(row.get("ast_pass"), str) and _is_int(ast_r) and _is_int(tot_r):
            exp_ast = f"{int(ast_r)}/{int(tot_r)}"
            stats["checks"] += 1
            if row["ast_pass"] == exp_ast:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.ast_pass", message=f"ast_pass={row['ast_pass']!r} != {src_k} {exp_ast!r}"))
        if isinstance(row.get("rsn0"), str) and _is_int(rsn_r) and _is_int(tot_r):
            exp_rsn = f"{int(rsn_r)}/{int(tot_r)}"
            stats["checks"] += 1
            if row["rsn0"] == exp_rsn:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.rsn0", message=f"rsn0={row['rsn0']!r} != {src_k} {exp_rsn!r}"))

        for row_k, src_fk, tol, mname in (
            ("agg_tok_s", "agg_decode_goodput_tok_s", 0.05, f"{metric_prefix}_rung_agg_tok_s"),
            ("tasks_per_s", "pass_only_tasks_per_s", 0.005, f"{metric_prefix}_rung_tasks_per_s"),
            ("usr_p50_tok_s", "per_user_decode_p50_tok_s", 0.05, f"{metric_prefix}_rung_usr_p50"),
        ):
            rv, sv = row.get(row_k), src_b.get(src_fk)
            if rv is not None and sv is not None:
                if not (_is_num(rv) and _is_num(sv)):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.{row_k}", message=f"Non-numeric {row_k}={rv!r} vs {src_k}.{src_fk}={sv!r}"))
                else:
                    _verify_close(float(rv), float(sv), tol, f"{rloc}.{row_k}", mname, f"{src_k}.{src_fk}", stats, findings, verified)

        if base_1x_agg is not None and _is_num(src_b.get("agg_decode_goodput_tok_s")):
            rung_agg = float(src_b["agg_decode_goodput_tok_s"])
            recomp_sp = rung_agg / base_1x_agg
            recomp_eff = 100.0 * recomp_sp / float(cards)
            sp_v = row.get("speedup_vs_1x")
            if sp_v is not None:
                if not _is_num(sp_v):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.speedup_vs_1x", message=f"Non-numeric speedup_vs_1x={sp_v!r}"))
                else:
                    _verify_close(float(sp_v), recomp_sp, 0.02, f"{rloc}.speedup_vs_1x", f"{metric_prefix}_scaling_speedup_vs_1x", f"{rung_agg:.2f}/{base_1x_agg:.2f}", stats, findings, verified)
            eff_v = row.get("efficiency_pct")
            if eff_v is not None:
                if not _is_num(eff_v):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.efficiency_pct", message=f"Non-numeric efficiency_pct={eff_v!r}"))
                else:
                    _verify_close(float(eff_v), recomp_eff, 0.25, f"{rloc}.efficiency_pct", f"{metric_prefix}_scaling_efficiency_pct", f"100*({rung_agg:.2f}/{base_1x_agg:.2f})/{cards}", stats, findings, verified)

    # #799 c20: require exact complete ordered {1, 2, 4, 6} rung set (never silently accept dropped or reordered rungs).
    expected_rung_order = [1, 2, 4, 6]
    stats["checks"] += 1
    if observed_cards_order == expected_rung_order and all(c in src_by_cards for c in expected_rung_order):
        stats["passed"] += 1
    else:
        findings.append(
            AuditFinding(
                check="arithmetic",
                severity="error",
                location=f"{loc}.{ladder_key}",
                message=f"Incomplete or out-of-order scaling ladder rungs: observed={observed_cards_order}, backing={sorted(src_by_cards.keys())}, expected={expected_rung_order}",
            )
        )


def _check_qwen4_longctx_coding_ladder_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile 1x Card-4 Qwen4 long-context #805 coding ladder (32K/64K/120K T1/T2/T3, AST, tool contract, TTFT speedups)."""
    rungs = node.get("rungs")
    smeta = node.get("server_meta")
    if not (
        isinstance(rungs, dict)
        and rungs
        and isinstance(smeta, dict)
        and any(
            isinstance(rv, dict) and isinstance(rv.get("t1"), dict) and isinstance(rv.get("t2"), dict) and isinstance(rv.get("t3"), dict)
            for rv in rungs.values()
        )
    ):
        return

    if smeta.get("ink_snap_max_mb") is not None:
        stats["checks"] += 1
        if _is_int(smeta["ink_snap_max_mb"]) and int(smeta["ink_snap_max_mb"]) > 0:
            stats["passed"] += 1
        else:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.server_meta.ink_snap_max_mb",
                    message=f"Invalid ink_snap_max_mb={smeta['ink_snap_max_mb']!r} (expected positive integer MiB)",
                )
            )

    _check_fdinfo_total(smeta, "fdinfo_ready_gib", "fdinfo_ready_total_gib", f"{loc}.server_meta", stats, findings, verified)
    _check_fdinfo_total(smeta, "fdinfo_post_gib", "fdinfo_post_total_gib", f"{loc}.server_meta", stats, findings, verified)
    if smeta.get("vram_drift_gib") is not None and _is_num(smeta.get("fdinfo_ready_total_gib")) and _is_num(smeta.get("fdinfo_post_total_gib")):
        if not _is_num(smeta["vram_drift_gib"]):
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.server_meta.vram_drift_gib", message=f"Non-numeric vram_drift_gib={smeta['vram_drift_gib']!r}"))
        else:
            _verify_close(
                float(smeta["vram_drift_gib"]),
                float(smeta["fdinfo_post_total_gib"]) - float(smeta["fdinfo_ready_total_gib"]),
                0.02,
                f"{loc}.server_meta.vram_drift_gib",
                "vram_drift_gib",
                f"{float(smeta['fdinfo_post_total_gib']):.3f}-{float(smeta['fdinfo_ready_total_gib']):.3f}",
                stats,
                findings,
                verified,
            )

    for rk, rv in rungs.items():
        if not isinstance(rv, dict):
            continue
        rloc = f"{loc}.rungs.{rk}"
        for tk in ("t1", "t2", "t3"):
            tv = rv.get(tk)
            if not isinstance(tv, dict):
                continue
            tloc = f"{rloc}.{tk}"
            pt, ct = tv.get("prompt_tokens"), tv.get("completion_tokens")
            cached = tv.get("cached_tokens")
            if _is_int(pt) and int(pt) > 0 and _is_int(cached):
                le_ok = 0 <= int(cached) <= int(pt)
                stats["checks"] += 1
                if le_ok:
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.cached_tokens", message=f"cached_tokens={cached} out of [0, prompt_tokens={pt}]"))
                if isinstance(tv.get("cached_le_prompt"), bool):
                    stats["checks"] += 1
                    if tv["cached_le_prompt"] == le_ok:
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.cached_le_prompt", message=f"cached_le_prompt={tv['cached_le_prompt']} != {le_ok}"))
                if tv.get("cached_pct") is not None:
                    if not _is_num(tv["cached_pct"]):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.cached_pct", message=f"Non-numeric cached_pct={tv['cached_pct']!r}"))
                    else:
                        _verify_close(float(tv["cached_pct"]), 100.0 * int(cached) / int(pt), 0.1, f"{tloc}.cached_pct", "cached_pct", f"100*{cached}/{pt}", stats, findings, verified)

            ttft, dspan, tot_ms = tv.get("ttft_ms"), tv.get("decode_span_ms"), tv.get("total_ms")
            if _is_num(ttft) and _is_num(dspan) and _is_num(tot_ms):
                _verify_close(float(tot_ms), float(ttft) + float(dspan), 0.5, f"{tloc}.total_ms", "turn_total_ms", f"{float(ttft):.2f}+{float(dspan):.2f}", stats, findings, verified)
            if _is_int(pt) and _is_num(ttft) and float(ttft) > 0.0 and tv.get("e2e_prefill_tok_s") is not None:
                if not _is_num(tv["e2e_prefill_tok_s"]):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.e2e_prefill_tok_s", message=f"Non-numeric e2e_prefill_tok_s={tv['e2e_prefill_tok_s']!r}"))
                else:
                    recomp_pf = int(pt) / (float(ttft) / 1000.0)
                    _verify_close(float(tv["e2e_prefill_tok_s"]), recomp_pf, max(1.0, 0.005 * abs(recomp_pf)), f"{tloc}.e2e_prefill_tok_s", "e2e_prefill_tok_s", f"{pt}/({float(ttft):.2f}ms)", stats, findings, verified)
            if tv.get("sustained_decode_tok_s_excl_first") is not None:
                if not (_is_num(tv["sustained_decode_tok_s_excl_first"]) and _is_int(ct) and int(ct) > 1 and _is_num(dspan) and float(dspan) > 0.0):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.sustained_decode_tok_s_excl_first", message=f"Invalid sustained_decode_tok_s_excl_first={tv['sustained_decode_tok_s_excl_first']!r}"))
                else:
                    recomp_dec = (int(ct) - 1) / (float(dspan) / 1000.0)
                    _verify_close(float(tv["sustained_decode_tok_s_excl_first"]), recomp_dec, max(0.5, 0.005 * abs(recomp_dec)), f"{tloc}.sustained_decode_tok_s_excl_first", "turn_sustained_decode_tok_s", f"({ct}-1)/({float(dspan):.2f}ms)", stats, findings, verified)
            if tv.get("e2e_output_tok_s_incl_prefill") is not None:
                if not (_is_num(tv["e2e_output_tok_s_incl_prefill"]) and _is_int(ct) and _is_num(tot_ms) and float(tot_ms) > 0.0):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.e2e_output_tok_s_incl_prefill", message=f"Invalid e2e_output_tok_s_incl_prefill={tv['e2e_output_tok_s_incl_prefill']!r}"))
                else:
                    recomp_out = int(ct) / (float(tot_ms) / 1000.0)
                    _verify_close(float(tv["e2e_output_tok_s_incl_prefill"]), recomp_out, max(0.5, 0.005 * abs(recomp_out)), f"{tloc}.e2e_output_tok_s_incl_prefill", "e2e_output_tok_s_incl_prefill", f"{ct}/({float(tot_ms):.2f}ms)", stats, findings, verified)

            rtxt = tv.get("response_text")
            rbytes = tv.get("response_bytes")
            if isinstance(rtxt, str) and rbytes is not None:
                actual_b = len(rtxt.encode("utf-8"))
                stats["checks"] += 1
                if _is_int(rbytes) and int(rbytes) == actual_b:
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.response_bytes", message=f"response_bytes={rbytes!r} != utf8 len {actual_b}"))

            ast_v = tv.get("ast_verdict")
            if isinstance(ast_v, dict) and ast_v.get("status") == "PASS":
                vc, vp = ast_v.get("vectors_checked"), ast_v.get("vectors_passed")
                stats["checks"] += 1
                if _is_int(vc) and _is_int(vp) and int(vc) > 0 and int(vp) == int(vc):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.ast_verdict", message=f"AST PASS requires vectors_passed==vectors_checked>0 (got {vp!r}/{vc!r})"))
                if isinstance(rtxt, str) and rtxt.strip():
                    indep = evaluate_coding_agent_python_ast(rtxt)
                    stats["checks"] += 1
                    if indep.get("status") == "PASS":
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.response_text", message=f"Independent AST check disagreed with reported PASS: {indep.get('status')} ({indep.get('diagnosis')})"))

            exp_tool = tv.get("expected_tool")
            if not isinstance(exp_tool, dict):
                exp_tool = tv.get("requested_tool_contract")
            if isinstance(exp_tool, dict):
                tool_ok = (
                    tv.get("finish_reason") == "tool_calls"
                    and tv.get("tool_name") == exp_tool.get("name")
                    and tv.get("tool_args") == exp_tool.get("args")
                )
                rep_pass = tv.get("pass")
                stats["checks"] += 1
                if isinstance(rep_pass, bool):
                    if rep_pass == tool_ok:
                        stats["passed"] += 1
                    else:
                        findings.append(
                            AuditFinding(
                                check="arithmetic",
                                severity="error",
                                location=f"{tloc}.tool_args",
                                message=(
                                    f"Tool call pass={rep_pass} contradicts contract match={tool_ok}: "
                                    f"got ({tv.get('finish_reason')!r}, {tv.get('tool_name')!r}, {tv.get('tool_args')!r}) "
                                    f"vs expected {exp_tool!r}"
                                ),
                            )
                        )
                elif tool_ok:
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.tool_args", message=f"Tool call mismatch: got ({tv.get('finish_reason')!r}, {tv.get('tool_name')!r}, {tv.get('tool_args')!r}) != expected {exp_tool!r}"))

            raw_tcs = tv.get("raw_tool_calls_snippet")
            tc_cnt = tv.get("tool_calls_count")
            if isinstance(raw_tcs, list):
                if tc_cnt is not None:
                    stats["checks"] += 1
                    if _is_int(tc_cnt) and int(tc_cnt) == len(raw_tcs):
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.tool_calls_count", message=f"tool_calls_count={tc_cnt!r} != len(raw_tool_calls_snippet)={len(raw_tcs)}"))

                def _parse_tc_fn(tc_item: Any) -> tuple[str | None, Any]:
                    if not isinstance(tc_item, dict):
                        return None, None
                    if isinstance(tc_item.get("function"), dict):
                        fn_obj = tc_item["function"]
                        fn_name = fn_obj.get("name")
                        raw_args = fn_obj.get("arguments")
                    else:
                        fn_name = tc_item.get("name")
                        raw_args = tc_item.get("raw_arguments", tc_item.get("arguments"))
                    if isinstance(raw_args, str):
                        try:
                            return fn_name, json.loads(raw_args)
                        except ValueError:
                            return fn_name, raw_args
                    return fn_name, raw_args

                first_phantom = tv.get("first_tool_call_args_phantom_empty")
                if first_phantom is not None and raw_tcs:
                    _, first_args = _parse_tc_fn(raw_tcs[0])
                    stats["checks"] += 1
                    if isinstance(first_phantom, bool):
                        ok_p = first_phantom == (first_args == {})
                    elif isinstance(first_phantom, dict):
                        ok_p = (first_phantom == {}) and (first_args == first_phantom)
                    else:
                        ok_p = False
                    if ok_p:
                        stats["passed"] += 1
                    else:
                        findings.append(
                            AuditFinding(
                                check="arithmetic",
                                severity="error",
                                location=f"{tloc}.first_tool_call_args_phantom_empty",
                                message=f"first_tool_call_args_phantom_empty={first_phantom!r} contradicts raw_tool_calls_snippet[0] args={first_args!r}",
                            )
                        )
                second_exact = tv.get("second_tool_call_args_exact_match")
                if second_exact is not None:
                    if len(raw_tcs) >= 2:
                        sec_name, sec_args = _parse_tc_fn(raw_tcs[1])
                    else:
                        sec_name, sec_args = None, None
                    stats["checks"] += 1
                    if isinstance(second_exact, bool) and isinstance(exp_tool, dict):
                        ok_s = second_exact == (sec_name == exp_tool.get("name") and sec_args == exp_tool.get("args"))
                    elif isinstance(second_exact, dict) and bool(second_exact):
                        ok_s = (len(raw_tcs) >= 2 and sec_args == second_exact)
                        if isinstance(exp_tool, dict) and isinstance(exp_tool.get("args"), dict):
                            ok_s = ok_s and (sec_name == exp_tool.get("name") and sec_args == exp_tool.get("args"))
                    else:
                        ok_s = False
                    if ok_s:
                        stats["passed"] += 1
                    else:
                        findings.append(
                            AuditFinding(
                                check="arithmetic",
                                severity="error",
                                location=f"{tloc}.second_tool_call_args_exact_match",
                                message=f"second_tool_call_args_exact_match={second_exact!r} contradicts raw_tool_calls_snippet[1]=({sec_name!r}, {sec_args!r})",
                            )
                        )

        t1, t2, t3 = rv.get("t1"), rv.get("t2"), rv.get("t3")
        t1_ttft = t1.get("ttft_ms") if isinstance(t1, dict) else None
        for sk, target_t in (("t2_ttft_speedup_vs_t1", t2), ("t3_ttft_speedup_vs_t1", t3)):
            sv = rv.get(sk)
            tgt_ttft = target_t.get("ttft_ms") if isinstance(target_t, dict) else None
            if sv is not None:
                if not (_is_num(sv) and _is_num(t1_ttft) and _is_num(tgt_ttft) and float(tgt_ttft) > 0.0):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.{sk}", message=f"Invalid {sk}={sv!r} vs {t1_ttft!r}/{tgt_ttft!r}"))
                else:
                    recomp_sp = float(t1_ttft) / float(tgt_ttft)
                    _verify_close(float(sv), recomp_sp, max(0.05, 0.005 * abs(recomp_sp)), f"{rloc}.{sk}", "ttft_speedup_vs_t1_cold", f"{float(t1_ttft):.2f}/{float(tgt_ttft):.2f}", stats, findings, verified)

    hc_off_disc = node.get("host_cache_off_disclosure")
    effective_hc_off = (
        str(smeta.get("effective_host_cache") or "").strip().lower() == "off"
        or (isinstance(hc_off_disc, dict) and str(hc_off_disc.get("effective_host_cache") or "").strip().lower() == "off")
    )
    if isinstance(hc_off_disc, dict):
        dloc = f"{loc}.host_cache_off_disclosure"
        req_disc = hc_off_disc.get("requested_b70_host_cache_mb")
        req_meta = smeta.get("requested_host_cache_mb")
        if _is_int(req_disc) and _is_int(req_meta):
            stats["checks"] += 1
            if int(req_disc) == int(req_meta):
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{dloc}.requested_b70_host_cache_mb", message=f"requested_b70_host_cache_mb={req_disc} != server_meta.requested_host_cache_mb={req_meta}"))
        if hc_off_disc.get("cached_tokens_all_warm_turns") is not None:
            warm_cached = sum(
                int(rv[tk]["cached_tokens"])
                for rv in rungs.values()
                if isinstance(rv, dict)
                for tk in ("t2", "t3")
                if isinstance(rv.get(tk), dict) and _is_int(rv[tk].get("cached_tokens"))
            )
            stats["checks"] += 1
            if _is_int(hc_off_disc["cached_tokens_all_warm_turns"]) and int(hc_off_disc["cached_tokens_all_warm_turns"]) == warm_cached:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{dloc}.cached_tokens_all_warm_turns", message=f"cached_tokens_all_warm_turns={hc_off_disc['cached_tokens_all_warm_turns']!r} != actual warm cached sum {warm_cached}"))
    if effective_hc_off:
        for rk, rv in rungs.items():
            if not isinstance(rv, dict):
                continue
            for tk in ("t1", "t2", "t3"):
                tv = rv.get(tk)
                if isinstance(tv, dict) and _is_int(tv.get("cached_tokens")):
                    stats["checks"] += 1
                    if int(tv["cached_tokens"]) == 0:
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.rungs.{rk}.{tk}.cached_tokens", message=f"effective_host_cache='off' contradicts cached_tokens={tv['cached_tokens']}"))

    prior_top = node.get("prior_d5f7063d7_cold_comparison")
    if isinstance(prior_top, dict) and prior_top:
        ploc = f"{loc}.prior_d5f7063d7_cold_comparison"
        for pk, pv in prior_top.items():
            stats["checks"] += 1
            if _is_num(pv) and float(pv) > 0.0:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{ploc}.{pk}", message=f"Invalid prior_d5f7063d7_cold_comparison.{pk}={pv!r} (expected positive ms)"))

    pvd = node.get("plain_vs_dspark_comparison")
    if isinstance(pvd, dict) and pvd:
        for rk, pv in pvd.items():
            if not isinstance(pv, dict):
                continue
            ploc = f"{loc}.plain_vs_dspark_comparison.{rk}"
            rv = rungs.get(rk) if isinstance(rungs.get(rk), dict) else {}
            for tk, pf_plain_k, pf_ds_k, pf_sp_k, dec_plain_k, dec_ds_k, dec_sp_k in (
                ("t1", "t1_ttft_ms_plain", "t1_ttft_ms_dspark_spec5", "plain_vs_dspark_t1_prefill_speedup", "t1_dec_tps_plain", "t1_dec_tps_dspark_spec5", "plain_vs_dspark_t1_decode_speedup"),
                ("t2", "t2_ttft_ms_plain", "t2_ttft_ms_dspark_spec5", "plain_vs_dspark_t2_prefill_speedup", "t2_dec_tps_plain", "t2_dec_tps_dspark_spec5", "plain_vs_dspark_t2_decode_speedup"),
                ("t3", "t3_ttft_ms_plain", "t3_ttft_ms_dspark_spec5", "plain_vs_dspark_t3_prefill_speedup", "t3_dec_tps_plain", "t3_dec_tps_dspark_spec5", "plain_vs_dspark_t3_decode_speedup"),
            ):
                tv = rv.get(tk) if isinstance(rv.get(tk), dict) else {}
                if pv.get(pf_plain_k) is not None and _is_num(tv.get("ttft_ms")):
                    if not _is_num(pv[pf_plain_k]):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{ploc}.{pf_plain_k}", message=f"Non-numeric {pf_plain_k}={pv[pf_plain_k]!r}"))
                    else:
                        _verify_close(float(pv[pf_plain_k]), float(tv["ttft_ms"]), 0.1, f"{ploc}.{pf_plain_k}", pf_plain_k, f"rungs.{rk}.{tk}.ttft_ms", stats, findings, verified)
                if pv.get(pf_sp_k) is not None:
                    ds_v, pl_v = pv.get(pf_ds_k), pv.get(pf_plain_k)
                    if not (_is_num(pv[pf_sp_k]) and _is_num(ds_v) and _is_num(pl_v) and float(pl_v) > 0.0):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{ploc}.{pf_sp_k}", message=f"Invalid {pf_sp_k}={pv[pf_sp_k]!r}"))
                    else:
                        recomp = float(ds_v) / float(pl_v)
                        _verify_close(float(pv[pf_sp_k]), recomp, max(0.05, 0.005 * abs(recomp)), f"{ploc}.{pf_sp_k}", pf_sp_k, f"{float(ds_v):.2f}/{float(pl_v):.2f}", stats, findings, verified)
                if pv.get(dec_plain_k) is not None and _is_num(tv.get("sustained_decode_tok_s_excl_first")):
                    if not _is_num(pv[dec_plain_k]):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{ploc}.{dec_plain_k}", message=f"Non-numeric {dec_plain_k}={pv[dec_plain_k]!r}"))
                    else:
                        _verify_close(float(pv[dec_plain_k]), float(tv["sustained_decode_tok_s_excl_first"]), 0.1, f"{ploc}.{dec_plain_k}", dec_plain_k, f"rungs.{rk}.{tk}.sustained_decode", stats, findings, verified)
                if pv.get(dec_sp_k) is not None:
                    ds_v, pl_v = pv.get(dec_ds_k), pv.get(dec_plain_k)
                    if not (_is_num(pv[dec_sp_k]) and _is_num(ds_v) and _is_num(pl_v) and float(ds_v) > 0.0):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{ploc}.{dec_sp_k}", message=f"Invalid {dec_sp_k}={pv[dec_sp_k]!r}"))
                    else:
                        recomp = float(pl_v) / float(ds_v)
                        _verify_close(float(pv[dec_sp_k]), recomp, max(0.05, 0.005 * abs(recomp)), f"{ploc}.{dec_sp_k}", dec_sp_k, f"{float(pl_v):.2f}/{float(ds_v):.2f}", stats, findings, verified)


def _check_w75m5m_e2e_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile MiniCPM-o 5.5 Wave 7 (arcane-minicpmo-w75m5m-e2e/v1) Suites A/B/C/D arithmetic, parity & #790/#795 scopes."""
    if node.get("schema") != "arcane-minicpmo-w75m5m-e2e/v1":
        return
    suites = node.get("suites")
    if not isinstance(suites, dict) or not suites:
        stats["checks"] += 1
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.suites", message="W75M5M receipt missing non-empty suites dict"))
        return

    # Top-level ok & full_qualification_complete reconciliation
    suite_oks = [isinstance(sv, dict) and sv.get("ok") is True for sv in suites.values()]
    stats["checks"] += 1
    if isinstance(node.get("ok"), bool) and node["ok"] == all(suite_oks):
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.ok", message=f"W75M5M top-level ok={node.get('ok')!r} disagrees with suites ok={ {k: (v.get('ok') if isinstance(v, dict) else None) for k, v in suites.items()} }"))

    fqc_claimed = node.get("full_qualification_complete") is True
    _req_ev_classes = frozenset({
        "suite_a_pipe_and_shm",
        "suite_b_http_stage_telemetry",
        "suite_c_native_exact_cache",
        "suite_d_realtime_cancel_and_reset",
    })
    if "full_qualification_complete" in node:
        fqc = node["full_qualification_complete"]
        ev_cls = node.get("evidence_classes") if isinstance(node.get("evidence_classes"), dict) else {}
        expected_fqc = (
            node.get("mode") == "live"
            and set(suites.keys()) >= {"A", "B", "C", "D"}
            and all(suite_oks)
            and all(
                isinstance(suites.get(sk), dict) and suites[sk].get("uses_synthetic_mock") is False
                for sk in ("A", "B", "C", "D")
            )
            and set(ev_cls.keys()) >= _req_ev_classes
            and all(ev_cls.get(ek) is True for ek in _req_ev_classes)
        )
        stats["checks"] += 1
        if isinstance(fqc, bool) and (not fqc or expected_fqc):
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.full_qualification_complete", message=f"full_qualification_complete={fqc!r} invalid for mode={node.get('mode')!r} / evidence_classes={ev_cls!r}"))

    # Suite A: #797 protocol gate (pipe_I / pipe_IS collision & 1080p 66/246/578 cap row counts)
    sa = suites.get("A")
    if isinstance(sa, dict):
        aloc = f"{loc}.suites.A"
        transports = sa.get("transports")
        if not isinstance(transports, dict) or not transports:
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{aloc}.transports", message="Suite A missing non-empty transports"))
        else:
            if fqc_claimed or sa.get("shm_qualified") is True:
                stats["checks"] += 1
                if {"pipe_I", "pipe_IS"}.issubset(set(transports.keys())) and sa.get("shm_qualified") is True:
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{aloc}.transports", message=f"Suite A full/SHM qualification requires pipe_I and pipe_IS with shm_qualified=True (got {sorted(transports.keys())}, shm_qualified={sa.get('shm_qualified')!r})"))
            elif sa.get("ok") is True:
                stats["checks"] += 1
                if "pipe_I" in transports:
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{aloc}.transports", message=f"Suite A ok=True requires at least pipe_I transport (got {sorted(transports.keys())})"))
            is_1080p = sa.get("resolution") == "1920x1080"
            exp_1080p = {"cap1": 66, "cap4": 246, "cap9": 578}
            for tr_k, tr_v in transports.items():
                if not isinstance(tr_v, dict):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{aloc}.transports.{tr_k}", message="Non-dict Suite A transport entry"))
                    continue
                tloc = f"{aloc}.transports.{tr_k}"
                require_tr_fields = fqc_claimed or sa.get("ok") is True or tr_v.get("ok") is True
                for col_k in ("forward_9_to_1", "reverse_1_to_9"):
                    cv = tr_v.get(col_k)
                    if isinstance(cv, dict):
                        stats["checks"] += 1
                        if isinstance(cv.get("rejected"), bool) and (not tr_v.get("ok") or (cv["rejected"] is True and cv.get("exact_collision_error") is True)):
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.{col_k}", message=f"Suite A {col_k} contradicts transport ok={tr_v.get('ok')!r}: {cv!r}"))
                    elif require_tr_fields:
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.{col_k}", message=f"Suite A transport {tr_k!r} missing required {col_k} collision proof"))
                dc = tr_v.get("distinct_caps")
                if isinstance(dc, dict):
                    if require_tr_fields:
                        stats["checks"] += 1
                        if {"cap1", "cap4", "cap9"}.issubset(set(dc.keys())):
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.distinct_caps", message=f"Suite A transport {tr_k!r} missing required caps cap1/cap4/cap9 (got {sorted(dc.keys())})"))
                    for ck, cv in dc.items():
                        if not isinstance(cv, dict):
                            continue
                        cloc = f"{tloc}.distinct_caps.{ck}"
                        obs_r, exp_r = cv.get("observed_rows"), cv.get("expected_rows")
                        if _is_int(obs_r) and _is_int(exp_r):
                            stats["checks"] += 1
                            ok_rows = (int(obs_r) == int(exp_r)) and (not is_1080p or ck not in exp_1080p or int(obs_r) == exp_1080p[ck])
                            if not tr_v.get("ok") or ok_rows:
                                stats["passed"] += 1
                            else:
                                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.observed_rows", message=f"{ck} observed_rows={obs_r} != expected {exp_r}"))
                        elif require_tr_fields:
                            stats["checks"] += 1
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=cloc, message=f"Suite A {ck} missing integer observed_rows/expected_rows"))
                        obs_ch = cv.get("observed_chunks")
                        if isinstance(obs_ch, list) and obs_ch and all(_is_int(x) for x in obs_ch) and _is_int(obs_r):
                            stats["checks"] += 1
                            if sum(int(x) for x in obs_ch) == int(obs_r):
                                stats["passed"] += 1
                            else:
                                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.observed_chunks", message=f"sum(observed_chunks)={sum(int(x) for x in obs_ch)} != observed_rows={obs_r}"))
                elif require_tr_fields:
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.distinct_caps", message=f"Suite A transport {tr_k!r} missing required distinct_caps"))

    # Suite B: #795 per-cap I/IS/HTTP + content scores + #790 non-mixed FPS timing cohorts
    sb = suites.get("B")
    if isinstance(sb, dict):
        bloc = f"{loc}.suites.B"
        cohorts = sb.get("cohorts")
        if not isinstance(cohorts, list) or not cohorts:
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.cohorts", message="Suite B missing non-empty cohorts[]"))
        else:
            csep = sb.get("cohort_separation")
            if isinstance(csep, dict) and csep.get("cohort_count") is not None:
                stats["checks"] += 1
                if _is_int(csep["cohort_count"]) and int(csep["cohort_count"]) == len(cohorts):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{bloc}.cohort_separation.cohort_count", message=f"cohort_count={csep['cohort_count']!r} != len(cohorts)={len(cohorts)}"))
            seen_b_ids: set[str] = set()
            for ci, coh in enumerate(cohorts):
                cloc = f"{bloc}.cohorts[{ci}]"
                if not isinstance(coh, dict):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=cloc, message="Non-dict cohort in Suite B"))
                    continue
                cid = coh.get("cohort_id")
                stats["checks"] += 1
                if isinstance(cid, str) and cid.strip() and cid not in seen_b_ids:
                    seen_b_ids.add(cid)
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.cohort_id", message=f"Missing or duplicate Suite B cohort_id={cid!r}"))
                recs = coh.get("records")
                if not isinstance(recs, list) or not recs or any(not isinstance(r, dict) for r in recs):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.records", message="Suite B cohort missing valid records[]"))
                    continue
                for ri, r in enumerate(recs):
                    rloc = f"{cloc}.records[{ri}]"
                    if fqc_claimed or sb.get("ok") is True:
                        has_typed_meta = (
                            isinstance(r.get("scope"), str) and bool(r["scope"].strip())
                            and isinstance(r.get("transport"), str) and bool(r["transport"].strip())
                            and _is_int(r.get("cap")) and int(r["cap"]) > 0
                            and _is_int(r.get("rows")) and int(r["rows"]) > 0
                        )
                        has_timing_metric = any(
                            _is_num(r.get(mk))
                            for mk in ("raw_frame_e2e_fed_fps", "committed_turn_done_fps", "arrival_to_fed_ms", "arrival_to_done_ms")
                        )
                        stats["checks"] += 1
                        if has_typed_meta and has_timing_metric:
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=rloc, message="Suite B record missing required typed scope/transport/cap/rows or timing/FPS evidence"))
                    for fk in ("scope", "transport", "cap"):
                        if coh.get(fk) is not None and r.get(fk) != coh.get(fk):
                            stats["checks"] += 1
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.{fk}", message=f"Cohort conflation: record.{fk}={r.get(fk)!r} != cohort.{fk}={coh.get(fk)!r}"))
                    ch, rw = r.get("chunks"), r.get("rows")
                    if isinstance(ch, list) and ch and all(_is_int(x) for x in ch) and _is_int(rw):
                        stats["checks"] += 1
                        if sum(int(x) for x in ch) == int(rw):
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.chunks", message=f"sum(chunks)={sum(int(x) for x in ch)} != rows={rw}"))
                    for ms_k, fps_k, mname in (
                        ("vit_gpu_ms", "vit_only_fps", "w75m5m_vit_only_fps"),
                        ("engine_encode_ms", "engine_encode_fps", "w75m5m_engine_encode_fps"),
                        ("arrival_to_fed_ms", "raw_frame_e2e_fed_fps", "w75m5m_raw_frame_e2e_fed_fps"),
                        ("arrival_to_done_ms", "committed_turn_done_fps", "w75m5m_committed_turn_done_fps"),
                    ):
                        mv, fv = r.get(ms_k), r.get(fps_k)
                        if mv is not None and fv is not None:
                            if not (_is_num(mv) and float(mv) > 0.0 and _is_num(fv)):
                                stats["checks"] += 1
                                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.{fps_k}", message=f"Invalid {fps_k}={fv!r} vs {ms_k}={mv!r}"))
                            else:
                                recomp = 1000.0 / float(mv)
                                _verify_close(float(fv), recomp, max(0.05, 0.005 * abs(recomp)), f"{rloc}.{fps_k}", mname, f"1000/{float(mv):.4f}ms", stats, findings, verified)
                    fed_ms, done_ms, ttft_ms = r.get("arrival_to_fed_ms"), r.get("arrival_to_done_ms"), r.get("ttft_ms")
                    if _is_num(fed_ms) and _is_num(done_ms):
                        stats["checks"] += 1
                        if float(done_ms) + 0.01 >= float(fed_ms):
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.arrival_to_done_ms", message=f"arrival_to_done_ms={done_ms} < arrival_to_fed_ms={fed_ms}"))
                    if _is_num(ttft_ms) and _is_num(done_ms):
                        stats["checks"] += 1
                        if float(done_ms) + 0.01 >= float(ttft_ms):
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.arrival_to_done_ms", message=f"arrival_to_done_ms={done_ms} < ttft_ms={ttft_ms}"))
                    cs = r.get("content_scores")
                    if isinstance(cs, dict) and _is_int(cs.get("expected_token_count")):
                        ntok = int(cs["expected_token_count"])
                        for rec_k, cnt_k, match_k, miss_k in (
                            ("strict_exact_recall", "strict_matched_count", "strict_exact_match", "strict_missing_tokens"),
                            ("ws_ci_recall", "ws_ci_matched_count", "ws_ci_exact_match", "ws_ci_missing_tokens"),
                        ):
                            if _is_num(cs.get(rec_k)) and _is_int(cs.get(cnt_k)):
                                exp_rec = (int(cs[cnt_k]) / ntok) if ntok > 0 else 1.0
                                _verify_close(float(cs[rec_k]), exp_rec, 0.002, f"{rloc}.content_scores.{rec_k}", f"w75m5m_{rec_k}", f"{cs[cnt_k]}/{ntok}", stats, findings, verified)
                            if isinstance(cs.get(match_k), bool) and isinstance(cs.get(miss_k), list):
                                stats["checks"] += 1
                                if cs[match_k] == (len(cs[miss_k]) == 0):
                                    stats["passed"] += 1
                                else:
                                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.content_scores.{match_k}", message=f"{match_k}={cs[match_k]} contradicts len({miss_k})={len(cs[miss_k])}"))

                summ = coh.get("summary")
                if isinstance(summ, dict):
                    for sk, getter in (
                        ("vit_only_fps", lambda x: x.get("vit_only_fps")),
                        ("engine_encode_fps", lambda x: x.get("engine_encode_fps")),
                        ("raw_frame_e2e_fed_fps", lambda x: x.get("raw_frame_e2e_fed_fps")),
                        ("ttft_ms", lambda x: x.get("ttft_ms")),
                        ("committed_turn_done_fps", lambda x: x.get("committed_turn_done_fps")),
                        ("strict_exact_recall", lambda x: (x.get("content_scores") or {}).get("strict_exact_recall")),
                        ("ws_ci_recall", lambda x: (x.get("content_scores") or {}).get("ws_ci_recall")),
                    ):
                        sv = summ.get(sk)
                        vals = [float(getter(r)) for r in recs if _is_num(getter(r))]
                        if sv is not None and vals:
                            if not _is_num(sv):
                                stats["checks"] += 1
                                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.summary.{sk}", message=f"Non-numeric summary.{sk}={sv!r}"))
                            else:
                                recomp_m = sum(vals) / len(vals)
                                _verify_close(float(sv), recomp_m, max(0.05, 0.005 * abs(recomp_m)), f"{cloc}.summary.{sk}", f"w75m5m_suite_b_{sk}", f"mean({len(vals)} recs)", stats, findings, verified)

    # Suite C: Wave 7 W75M5M 3-policy matrix (full vs exact_slice_cache vs adaptive_overview)
    sc = suites.get("C")
    if isinstance(sc, dict):
        cloc_root = f"{loc}.suites.C"
        cohorts_c = sc.get("cohorts")
        if not isinstance(cohorts_c, list) or not cohorts_c:
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc_root}.cohorts", message="Suite C missing non-empty cohorts[]"))
        else:
            policy_contracts = {
                "full": ("fresh_full_detail", False, True),
                "exact_slice_cache": ("cached", True, True),
                "adaptive_overview": ("adaptive", True, False),
            }
            by_policy: dict[str, dict[str, Any]] = {}
            recomp_by_policy: dict[str, tuple[int | None, int | None, str | None]] = {}
            for ci, coh in enumerate(cohorts_c):
                cloc = f"{cloc_root}.cohorts[{ci}]"
                if not isinstance(coh, dict):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=cloc, message="Non-dict cohort in Suite C"))
                    continue
                pol = str(coh.get("policy") or "")
                if pol not in policy_contracts:
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.policy", message=f"Suite C unknown/unsupported policy={pol!r} (expected one of {sorted(policy_contracts)})"))
                    continue
                if pol in by_policy:
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.policy", message=f"Suite C duplicate policy={pol!r}"))
                by_policy[pol] = coh
                exp_scope, exp_opt_in, exp_lossless = policy_contracts[pol]
                stats["checks"] += 1
                if (
                    coh.get("scope") == exp_scope
                    and coh.get("opt_in_non_default") is exp_opt_in
                    and coh.get("lossless_full_detail") is exp_lossless
                ):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=cloc, message=f"Suite C policy {pol!r} contract violation: scope={coh.get('scope')!r}, opt_in={coh.get('opt_in_non_default')!r}, lossless={coh.get('lossless_full_detail')!r}"))
                recs = coh.get("records")
                summ = coh.get("summary")
                if not isinstance(recs, list) or not recs or any(not isinstance(r, dict) for r in recs) or not isinstance(summ, dict):
                    stats["checks"] += 1
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.records", message="Suite C cohort missing valid records[] or summary"))
                    continue
                # Per-record scope/policy non-mixing + slice_total / slice_cache_ms checks
                for ri, r in enumerate(recs):
                    rloc = f"{cloc}.records[{ri}]"
                    if r.get("policy") != coh.get("policy") or r.get("scope") != coh.get("scope"):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=rloc, message=f"Suite C record conflation: policy/scope ({r.get('policy')!r}/{r.get('scope')!r}) != cohort ({coh.get('policy')!r}/{coh.get('scope')!r})"))
                    sh, sm, stot = r.get("slice_hits"), r.get("slice_misses"), r.get("slice_total")
                    if _is_int(sh) and _is_int(sm):
                        stats["checks"] += 1
                        if int(sh) >= 0 and int(sm) >= 0:
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=rloc, message=f"Negative slice_hits/slice_misses: {sh}/{sm}"))
                        if stot is not None:
                            stats["checks"] += 1
                            if _is_int(stot) and int(sh) + int(sm) == int(stot):
                                stats["passed"] += 1
                            else:
                                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.slice_total", message=f"slice_hits({sh})+slice_misses({sm}) != slice_total({stot!r})"))
                    scms = r.get("slice_cache_ms")
                    if scms is not None:
                        stats["checks"] += 1
                        if _is_num(scms) and float(scms) >= 0.0:
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.slice_cache_ms", message=f"Invalid slice_cache_ms={scms!r}"))

                if summ.get("n_frames") is not None:
                    stats["checks"] += 1
                    if _is_int(summ["n_frames"]) and int(summ["n_frames"]) == len(recs):
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.summary.n_frames", message=f"n_frames={summ['n_frames']!r} != len(records)={len(recs)}"))
                walls = [float(r["wall_ms"]) for r in recs if _is_num(r.get("wall_ms"))]
                if summ.get("mean_frame_ms") is not None and len(walls) == len(recs):
                    recomp_w = sum(walls) / len(walls)
                    _verify_close(float(summ["mean_frame_ms"]), recomp_w, max(0.05, 0.005 * abs(recomp_w)), f"{cloc}.summary.mean_frame_ms", "w75m5m_suite_c_mean_frame_ms", f"mean({len(walls)} frames)", stats, findings, verified)

                # Reconcile total_cache_hits, total_cache_misses, steady_state_hit_rate across all 3 Suite C modes
                any_slice_key = any(("slice_hits" in r or "slice_misses" in r) for r in recs)
                counter_kind: str | None = None
                if any_slice_key:
                    if all(_is_int(r.get("slice_hits")) and _is_int(r.get("slice_misses")) for r in recs):
                        recomp_hits = sum(int(r["slice_hits"]) for r in recs)
                        recomp_misses = sum(int(r["slice_misses"]) for r in recs)
                        recomp_rate = recomp_hits / max(1, recomp_hits + recomp_misses)
                        counter_kind = "slice"
                    else:
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.records", message="Suite C per-slice records must provide explicit integer slice_hits AND slice_misses (missing counter is not coerced to 0)"))
                        recomp_hits = None
                        recomp_misses = None
                        recomp_rate = None
                elif all(_is_int(r.get("cache_hits")) and _is_int(r.get("cache_misses")) for r in recs):
                    recomp_hits = sum(int(r["cache_hits"]) for r in recs)
                    recomp_misses = sum(int(r["cache_misses"]) for r in recs)
                    st_h = sum(int(r["cache_hits"]) for r in recs[1:])
                    st_m = sum(int(r["cache_misses"]) for r in recs[1:])
                    recomp_rate = st_h / max(1, st_h + st_m) if len(recs) > 1 else recomp_hits / max(1, recomp_hits + recomp_misses)
                    counter_kind = "cache"
                elif all(isinstance(r.get("cached"), bool) for r in recs):
                    recomp_hits = sum(1 for r in recs if r["cached"] is True)
                    recomp_misses = len(recs) - recomp_hits
                    recomp_rate = recomp_hits / max(1, recomp_hits + recomp_misses)
                    counter_kind = "cached_bool"
                else:
                    recomp_hits = None
                    recomp_misses = None
                    recomp_rate = None
                    if (
                        fqc_claimed
                        or sc.get("ok") is True
                        or sc.get("native_slice_cache_verified") is True
                        or summ.get("total_cache_hits") is not None
                        or summ.get("total_cache_misses") is not None
                    ):
                        stats["checks"] += 1
                        findings.append(
                            AuditFinding(
                                check="arithmetic",
                                severity="error",
                                location=f"{cloc}.records",
                                message="Suite C cohort missing raw per-record cache counters (slice_hits/slice_misses, cache_hits/cache_misses, or cached bool); cannot verify summary from raw records",
                            )
                        )
                recomp_by_policy[pol] = (recomp_hits, recomp_misses, counter_kind)

                if recomp_hits is not None and summ.get("total_cache_hits") is not None:
                    stats["checks"] += 1
                    if _is_int(summ["total_cache_hits"]) and int(summ["total_cache_hits"]) == recomp_hits:
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.summary.total_cache_hits", message=f"total_cache_hits={summ['total_cache_hits']!r} != recomputed {recomp_hits}"))
                if recomp_misses is not None and summ.get("total_cache_misses") is not None:
                    stats["checks"] += 1
                    if _is_int(summ["total_cache_misses"]) and int(summ["total_cache_misses"]) == recomp_misses:
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.summary.total_cache_misses", message=f"total_cache_misses={summ['total_cache_misses']!r} != recomputed {recomp_misses}"))
                if recomp_rate is not None and summ.get("steady_state_hit_rate") is not None:
                    if not _is_num(summ["steady_state_hit_rate"]):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc}.summary.steady_state_hit_rate", message=f"Non-numeric steady_state_hit_rate={summ['steady_state_hit_rate']!r}"))
                    else:
                        _verify_close(float(summ["steady_state_hit_rate"]), recomp_rate, 0.002, f"{cloc}.summary.steady_state_hit_rate", "w75m5m_suite_c_hit_rate", f"recomp_rate={recomp_rate:.4f}", stats, findings, verified)

            if fqc_claimed or sc.get("ok") is True:
                stats["checks"] += 1
                if set(policy_contracts.keys()).issubset(set(by_policy.keys())):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc_root}.cohorts", message=f"Suite C requires all 3 policies {sorted(policy_contracts.keys())} (got {sorted(by_policy.keys())})"))

            # Live-mode / full-qualification Suite C top-level reconciliation (#799 c16: bind directly to recomputed raw counters)
            if (sc.get("mode") == "live_engine" or fqc_claimed or sc.get("native_slice_cache_verified") is True) and "exact_slice_cache" in by_policy:
                ex_c = by_policy["exact_slice_cache"]
                ex_s = ex_c.get("summary") or {}
                ex_r = ex_c.get("records") or []
                full_c = by_policy.get("full") or {}
                full_s = full_c.get("summary") or {}
                recomp_ex_hits, recomp_ex_misses, ex_kind = recomp_by_policy.get("exact_slice_cache", (None, None, None))
                recomp_full_hits, _, _ = recomp_by_policy.get("full", (None, None, None))
                if sc.get("exact_cache_measured_hits") is not None:
                    if recomp_ex_hits is not None:
                        stats["checks"] += 1
                        if _is_int(sc["exact_cache_measured_hits"]) and int(sc["exact_cache_measured_hits"]) == recomp_ex_hits:
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc_root}.exact_cache_measured_hits", message=f"exact_cache_measured_hits={sc['exact_cache_measured_hits']!r} != recomputed raw hits {recomp_ex_hits}"))
                    if _is_int(ex_s.get("total_cache_hits")):
                        stats["checks"] += 1
                        if _is_int(sc["exact_cache_measured_hits"]) and int(sc["exact_cache_measured_hits"]) == int(ex_s["total_cache_hits"]):
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc_root}.exact_cache_measured_hits", message=f"exact_cache_measured_hits={sc['exact_cache_measured_hits']!r} != cohort summary {ex_s['total_cache_hits']}"))
                if sc.get("exact_cache_measured_misses") is not None:
                    if recomp_ex_misses is not None:
                        stats["checks"] += 1
                        if _is_int(sc["exact_cache_measured_misses"]) and int(sc["exact_cache_measured_misses"]) == recomp_ex_misses:
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc_root}.exact_cache_measured_misses", message=f"exact_cache_measured_misses={sc['exact_cache_measured_misses']!r} != recomputed raw misses {recomp_ex_misses}"))
                    if _is_int(ex_s.get("total_cache_misses")):
                        stats["checks"] += 1
                        if _is_int(sc["exact_cache_measured_misses"]) and int(sc["exact_cache_measured_misses"]) == int(ex_s["total_cache_misses"]):
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc_root}.exact_cache_measured_misses", message=f"exact_cache_measured_misses={sc['exact_cache_measured_misses']!r} != cohort summary {ex_s['total_cache_misses']}"))
                recomp_par = bool(ex_r) and all(isinstance(r, dict) and r.get("parity_vs_full") is True for r in ex_r)
                if isinstance(sc.get("exact_cache_parity_ok"), bool):
                    stats["checks"] += 1
                    if sc["exact_cache_parity_ok"] == recomp_par:
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc_root}.exact_cache_parity_ok", message=f"exact_cache_parity_ok={sc['exact_cache_parity_ok']} != recomputed {recomp_par}"))
                if sc.get("native_slice_cache_verified") is True or fqc_claimed:
                    ex_raw_ok = bool(ex_r) and ex_kind in ("slice", "cache")
                    raw_pos_ok = (
                        recomp_ex_hits is not None
                        and recomp_ex_hits > 0
                        and recomp_ex_misses is not None
                        and recomp_ex_misses >= 0
                    )
                    full_raw_zero = (recomp_full_hits == 0) and (
                        full_s.get("total_cache_hits") is None
                        or (_is_int(full_s.get("total_cache_hits")) and int(full_s["total_cache_hits"]) == 0)
                    )
                    stats["checks"] += 1
                    if (
                        sc.get("mode") == "live_engine"
                        and sc.get("native_slice_cache_supported") is True
                        and sc.get("native_slice_cache_verified") is True
                        and ex_raw_ok
                        and raw_pos_ok
                        and _is_int(sc.get("exact_cache_measured_hits"))
                        and int(sc["exact_cache_measured_hits"]) == recomp_ex_hits
                        and _is_int(sc.get("exact_cache_measured_misses"))
                        and int(sc["exact_cache_measured_misses"]) == recomp_ex_misses
                        and recomp_par
                        and full_raw_zero
                    ):
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc_root}.native_slice_cache_verified", message="native_slice_cache_verified/full qualification requires live_engine mode, explicit raw per-record slice/cache hit+miss counters with raw hits>0 matching measured totals, parity, and full.total_cache_hits==0 (raw hits==0)"))
                if sc.get("per_slice_cache_verified") is True or fqc_claimed:
                    stats["checks"] += 1
                    if (
                        ex_kind == "slice"
                        and sc.get("cache_granularity") != "whole_image_key_repeat"
                        and recomp_ex_hits is not None
                        and recomp_ex_hits > 0
                    ):
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{cloc_root}.per_slice_cache_verified", message="per_slice_cache_verified/full qualification requires explicit raw per-slice slice_hits/slice_misses counters with hits>0 (whole-key cached bools cannot substitute for per-slice proof)"))

    # Suite D: #796 / Wave 7 /v1/realtime WebSocket MiniCpmOEngineVideoAdapter gate
    sd = suites.get("D")
    if isinstance(sd, dict):
        dloc = f"{loc}.suites.D"
        dchecks = sd.get("checks")
        if not isinstance(dchecks, dict) or not dchecks:
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{dloc}.checks", message="Suite D missing non-empty checks dict"))
        else:
            all_d_ok = all(isinstance(v, dict) and v.get("ok") is True for v in dchecks.values())
            stats["checks"] += 1
            if isinstance(sd.get("ok"), bool) and sd["ok"] == all_d_ok:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{dloc}.ok", message=f"Suite D ok={sd.get('ok')!r} != all(checks.ok)={all_d_ok}"))
            if sd.get("mode") == "live_remote" or fqc_claimed:
                req_d_checks = (
                    "ordered_frames_and_real_adapter_prefill",
                    "response_cancellation_and_recovery",
                    "session_reset_epoch_isolation",
                )
                stats["checks"] += 1
                if all(isinstance(dchecks.get(ck), dict) and dchecks[ck].get("ok") is True for ck in req_d_checks):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{dloc}.checks", message=f"Suite D live/full qualification requires passing checks {list(req_d_checks)} (got {sorted(dchecks.keys())})"))
                for fld, chk_k in (
                    ("cancel_verified", "response_cancellation_and_recovery"),
                    ("reset_isolation_verified", "session_reset_epoch_isolation"),
                ):
                    if isinstance(sd.get(fld), bool) and isinstance(dchecks.get(chk_k), dict):
                        stats["checks"] += 1
                        if sd[fld] == (dchecks[chk_k].get("ok") is True):
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{dloc}.{fld}", message=f"{fld}={sd[fld]} != checks.{chk_k}.ok={dchecks[chk_k].get('ok')!r}"))
                # #799 c17: full live Suite D qualification explicitly requires prompt_id_proof_verified == True
                # reconciled with both consumed_registered_ids_ok and negative_leakage_ok.
                stats["checks"] += 1
                if sd.get("prompt_id_proof_verified") is True:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{dloc}.prompt_id_proof_verified",
                            message=f"Suite D live/full qualification requires prompt_id_proof_verified=True (got {sd.get('prompt_id_proof_verified')!r})",
                        )
                    )
            if isinstance(sd.get("prompt_id_proof_verified"), bool):
                ord_chk = dchecks.get("ordered_frames_and_real_adapter_prefill")
                rst_chk = dchecks.get("session_reset_epoch_isolation")
                expected_proof = (
                    isinstance(ord_chk, dict)
                    and ord_chk.get("consumed_registered_ids_ok") is True
                    and isinstance(rst_chk, dict)
                    and rst_chk.get("negative_leakage_ok") is True
                )
                stats["checks"] += 1
                if sd["prompt_id_proof_verified"] == expected_proof:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{dloc}.prompt_id_proof_verified",
                            message=(
                                f"Suite D prompt_id_proof_verified={sd['prompt_id_proof_verified']} != "
                                f"(consumed_registered_ids_ok={ord_chk.get('consumed_registered_ids_ok') if isinstance(ord_chk, dict) else None!r} "
                                f"and negative_leakage_ok={rst_chk.get('negative_leakage_ok') if isinstance(rst_chk, dict) else None!r})"
                            ),
                        )
                    )


def _check_release_env_i_smoke_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile Wave 8C strict env -i release tarball smoke receipt fail-closed (#799 c19)."""
    sha = node.get("sha256_verification")
    off = node.get("env_i_offline_smoke")
    imp = node.get("env_i_serve_module_imports")
    live = node.get("live_card4_env_i_smoke")
    if not any(isinstance(x, dict) for x in (sha, off, imp, live)):
        return
    if not (
        isinstance(sha, dict)
        and isinstance(off, dict)
        and isinstance(imp, dict)
        and isinstance(live, dict)
    ):
        # Require all 4 sections whenever any release env-i smoke section is present (fail closed on partial evidence).
        if any(k in node for k in ("sha256_verification", "env_i_offline_smoke", "env_i_serve_module_imports", "live_card4_env_i_smoke")):
            stats["checks"] += 1
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=loc,
                    message="Incomplete release env -i smoke receipt: requires sha256_verification, env_i_offline_smoke, env_i_serve_module_imports, and live_card4_env_i_smoke dicts",
                )
            )
        return

    is_pinned_v211 = node.get("release_archive") == "arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64.tar.gz"

    # 1. SHA-256 verification flags, digests & positive expected file inventory (all required, fail closed if omitted)
    for k in (
        "release_root_checksums_pass",
        "internal_checksums_pass",
        "tarball_matches_expected",
        "manifest_matches_expected",
        "bin_arcane_matches_expected",
    ):
        stats["checks"] += 1
        if sha.get(k) is True:
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.sha256_verification.{k}", message=f"Release SHA-256 check {k}={sha.get(k)!r} must be True"))
    for k in ("tarball_sha256", "manifest_sha256", "bin_arcane_sha256"):
        v = sha.get(k)
        stats["checks"] += 1
        if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v):
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.sha256_verification.{k}", message=f"Missing or invalid SHA-256 hex digest: {v!r}"))
    root_n = sha.get("release_root_files_checked")
    int_n = sha.get("internal_files_checked")
    stats["checks"] += 1
    if _is_int(root_n) and ((root_n == 2) if is_pinned_v211 else (root_n >= 2)):
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.sha256_verification.release_root_files_checked", message=f"release_root_files_checked={root_n!r} must be {'2' if is_pinned_v211 else '>=2'}"))
    stats["checks"] += 1
    if _is_int(int_n) and ((int_n == 29) if is_pinned_v211 else (int_n > 0)):
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.sha256_verification.internal_files_checked", message=f"internal_files_checked={int_n!r} must be {'29' if is_pinned_v211 else '>0'}"))

    # 2. Offline env -i smoke, zero oneAPI leaks, and unique ELF inventory (all required)
    for k, want in (("smoke_test_sh_rc", 0), ("ldd_oneapi_leaks_with_bundled_lib", 0), ("ldd_missing_with_bundled_lib", 0)):
        stats["checks"] += 1
        if _is_int(off.get(k)) and off[k] == want:
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.env_i_offline_smoke.{k}", message=f"Offline env -i smoke {k}={off.get(k)!r} != {want}"))
    elfs = off.get("elf_binaries_scanned")
    stats["checks"] += 1
    if (
        isinstance(elfs, list)
        and elfs
        and all(isinstance(x, str) and x.strip() for x in elfs)
        and len(set(elfs)) == len(elfs)
        and (len(elfs) >= 4 if is_pinned_v211 else len(elfs) >= 1)
    ):
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.env_i_offline_smoke.elf_binaries_scanned", message=f"elf_binaries_scanned must be a non-empty unique list ({'>=4' if is_pinned_v211 else '>=1'}): {elfs!r}"))
    lib_cnt = off.get("bundled_lib_so_count")
    stats["checks"] += 1
    if _is_int(lib_cnt) and lib_cnt > 0:
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.env_i_offline_smoke.bundled_lib_so_count", message=f"bundled_lib_so_count={lib_cnt!r} must be a positive int"))

    # 3. serve/*.py import parity (positive unique module inventory; exact 9 for pinned v2.11 archive)
    mods = imp.get("modules")
    mc = imp.get("modules_checked")
    mp = imp.get("modules_passed")
    all_str_mods = isinstance(mods, list) and all(isinstance(m, str) and m.strip() for m in mods)
    unique_mods_len = len(set(mods)) if all_str_mods else None
    unique_mods = bool(all_str_mods and len(mods) > 0 and unique_mods_len == len(mods))
    stats["checks"] += 1
    if unique_mods and _is_int(mc) and _is_int(mp) and mc == len(mods) and mp == len(mods) and ((len(mods) == 9) if is_pinned_v211 else (len(mods) > 0)):
        stats["passed"] += 1
        verified.append({"location": f"{loc}.env_i_serve_module_imports", "metric": "serve_module_imports", "reported": mp, "recomputed": len(mods)})
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.env_i_serve_module_imports", message=f"Invalid/incomplete serve module inventory: modules_passed={mp!r}, modules_checked={mc!r}, unique_len={unique_mods_len!r}, raw_len={len(mods) if isinstance(mods, list) else None!r}"))
    stats["checks"] += 1
    if imp.get("all_passed") is True and unique_mods and mp == mc == len(mods):
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.env_i_serve_module_imports.all_passed", message=f"all_passed={imp.get('all_passed')!r} must be True with complete unique module imports"))

    # 4. Live Card-4 health, fdinfo sum, chat_completion success/rate/bytes, SIGTERM, and independent zero faults/orphans
    stats["checks"] += 1
    if _is_int(live.get("health_http_status")) and live["health_http_status"] == 200 and live.get("health_status_field") == "ready":
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.live_card4_env_i_smoke.health_http_status", message=f"Live /health gate failed: status={live.get('health_http_status')!r}, field={live.get('health_status_field')!r} (expected 200/'ready')"))

    _check_fdinfo_total(live, "fdinfo_ready_gib", "fdinfo_ready_total_gib", f"{loc}.live_card4_env_i_smoke", stats, findings, verified)
    stats["checks"] += 1
    if _is_num(live.get("fdinfo_ready_total_gib")) and float(live["fdinfo_ready_total_gib"]) > 0.0:
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.live_card4_env_i_smoke.fdinfo_ready_total_gib", message=f"Missing or non-positive fdinfo_ready_total_gib={live.get('fdinfo_ready_total_gib')!r}"))

    chat = live.get("chat_completion")
    if not isinstance(chat, dict):
        stats["checks"] += 1
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.live_card4_env_i_smoke.chat_completion", message="Missing chat_completion dict"))
    else:
        stats["checks"] += 1
        if (
            _is_int(chat.get("http_status"))
            and chat["http_status"] == 200
            and chat.get("finish_reason") == "stop"
            and chat.get("non_empty_valid") is True
            and _is_int(chat.get("prompt_tokens"))
            and chat["prompt_tokens"] > 0
            and _is_int(chat.get("completion_tokens"))
            and chat["completion_tokens"] > 0
            and _is_num(chat.get("total_ms"))
            and float(chat["total_ms"]) > 0.0
        ):
            stats["passed"] += 1
        else:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{loc}.live_card4_env_i_smoke.chat_completion",
                    message=(
                        f"Live chat_completion failed success contract: http_status={chat.get('http_status')!r}, "
                        f"finish_reason={chat.get('finish_reason')!r}, non_empty_valid={chat.get('non_empty_valid')!r}, "
                        f"pt={chat.get('prompt_tokens')!r}, ct={chat.get('completion_tokens')!r}, total_ms={chat.get('total_ms')!r}"
                    ),
                )
            )
        ct = chat.get("completion_tokens")
        tot_ms = chat.get("total_ms")
        rep_tps = chat.get("e2e_completion_tok_s")
        stats["checks"] += 1
        if _is_int(ct) and ct > 0 and _is_num(tot_ms) and float(tot_ms) > 0.0 and _is_num(rep_tps):
            recomp = float(ct) / (float(tot_ms) / 1000.0)
            if abs(float(rep_tps) - recomp) <= max(0.05, 0.005 * max(abs(float(rep_tps)), abs(recomp))):
                stats["passed"] += 1
                verified.append({"location": f"{loc}.live_card4_env_i_smoke.chat_completion.e2e_completion_tok_s", "metric": "env_i_chat_e2e_tok_s", "reported": float(rep_tps), "recomputed": round(recomp, 4)})
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.live_card4_env_i_smoke.chat_completion.e2e_completion_tok_s", message=f"e2e_completion_tok_s={rep_tps} != {ct}/({tot_ms}/1000)={recomp:.4f}"))
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.live_card4_env_i_smoke.chat_completion.e2e_completion_tok_s", message=f"Missing/invalid completion rate inputs: ct={ct!r}, total_ms={tot_ms!r}, e2e_completion_tok_s={rep_tps!r}"))

        stats["checks"] += 1
        if isinstance(chat.get("response_text"), str) and chat["response_text"].strip() and _is_int(chat.get("response_bytes")):
            exp_b = len(chat["response_text"].encode("utf-8"))
            if chat["response_bytes"] == exp_b and exp_b > 0:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.live_card4_env_i_smoke.chat_completion.response_bytes", message=f"response_bytes={chat['response_bytes']} != utf8_len(response_text)={exp_b}"))
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.live_card4_env_i_smoke.chat_completion.response_bytes", message="Missing non-empty response_text or integer response_bytes"))

    sig = live.get("sigterm")
    stats["checks"] += 1
    if isinstance(sig, dict) and _is_int(sig.get("returncode")) and sig["returncode"] == 0 and sig.get("forced_sigkill") is False and _is_num(sig.get("sigterm_to_exit_s")) and float(sig["sigterm_to_exit_s"]) >= 0.0:
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.live_card4_env_i_smoke.sigterm", message=f"SIGTERM missing or unclean: {sig!r}"))

    hyg = node.get("hygiene")
    if not isinstance(hyg, dict):
        stats["checks"] += 1
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.hygiene", message="Missing hygiene dict"))
    else:
        # #799 c19: require BOTH live and hygiene journal_fault_delta == 0 and orphans_after_exit == 0 independently
        # (matched nonzero faults/orphans MUST fail closed; keep dmesg_fault_delta=null honestly unknown).
        for k in ("journal_fault_delta", "orphans_after_exit"):
            lv, hv = live.get(k), hyg.get(k)
            stats["checks"] += 1
            if _is_int(lv) and lv == 0 and _is_int(hv) and hv == 0:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.hygiene.{k}", message=f"Zero-fault/zero-orphan gate failed: live.{k}={lv!r}, hygiene.{k}={hv!r} (both must be 0)"))


_LFM25_817_EXPECTED_TURNS: dict[str, tuple[tuple[str, int], ...]] = {
    "balanced_q8_0": (
        ("32k_off", 1),
        ("32k_off", 2),
        ("32k_off", 3),
        ("64k_off", 1),
        ("64k_off", 2),
        ("64k_off", 3),
        ("32k_on", 1),
        ("32k_on", 2),
    ),
    "q8_0_xmx_prefill_on": (
        ("32k_off", 1),
        ("32k_off", 2),
        ("64k_off", 1),
        ("64k_off", 2),
    ),
    "exact_q8_0_noxmx": (
        ("4k_off", 1),
        ("4k_off", 2),
        ("4k_off", 3),
        ("4k_on", 1),
        ("4k_on", 2),
        ("32k_off", 1),
        ("32k_off", 2),
    ),
    "lossless_f16_4k": (
        ("4k_off", 1),
        ("4k_off", 2),
        ("4k_off", 3),
        ("4k_on", 1),
        ("4k_on", 2),
    ),
}


def _is_lfm25_817_think_tail_receipt(node: dict[str, Any]) -> bool:
    if node.get("wave") == "b70-issue817-lfm3-host-cache-think-tail" or node.get("issue") == "#817":
        return True
    suites = node.get("suites")
    return isinstance(suites, dict) and any(k in suites for k in _LFM25_817_EXPECTED_TURNS)


def _check_lfm25_817_think_tail_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile #817 LFM2.5 host-cache pre-<think> boundary cut receipt fail-closed (#799 c21)."""
    if not _is_lfm25_817_think_tail_receipt(node):
        return
    suites = node.get("suites")
    if not isinstance(suites, dict):
        stats["checks"] += 1
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.suites", message="Missing suites dict on #817 receipt"))
        return

    tok_ids = node.get("tokenizer_ids") if isinstance(node.get("tokenizer_ids"), dict) else {}
    tail_off = tok_ids.get("tail_thinking_off") if isinstance(tok_ids.get("tail_thinking_off"), list) else None
    tail_on = tok_ids.get("tail_thinking_on") if isinstance(tok_ids.get("tail_thinking_on"), list) else None

    def _check_turn_row(
        skey: str,
        idx: int,
        row: dict[str, Any],
        *,
        is_balanced: bool,
        prev_by_case: dict[str, tuple[int, int]],
    ) -> None:
        tloc = f"{loc}.suites.{skey}.turns[{idx}]"
        pt = row.get("prompt_tokens")
        nr = row.get("new_restored")
        ne = row.get("new_evaluated")
        nhp = row.get("new_hit_pct")
        np_ms = row.get("new_prefill_ms")

        stats["checks"] += 1
        if _is_int(pt) and pt > 0 and _is_int(nr) and 0 <= nr <= pt and _is_int(ne) and 0 <= ne <= pt and (nr + ne == pt):
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.new_restored", message=f"new_restored({nr!r}) + new_evaluated({ne!r}) != prompt_tokens({pt!r})"))

        stats["checks"] += 1
        if _is_num(np_ms) and float(np_ms) > 0.0:
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.new_prefill_ms", message=f"Missing or non-positive new_prefill_ms={np_ms!r}"))

        if _is_int(pt) and pt > 0 and _is_int(nr) and _is_num(nhp):
            _verify_close(float(nhp), 100.0 * nr / pt, 0.01, f"{tloc}.new_hit_pct", "lfm25_817_new_hit_pct", f"100*{nr}/{pt}", stats, findings, verified)
        else:
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.new_hit_pct", message=f"Missing/invalid new_hit_pct={nhp!r}"))

        if is_balanced:
            br = row.get("base_restored")
            bhp = row.get("base_hit_pct")
            bp_ms = row.get("base_prefill_ms")
            off_ms = row.get("off_prefill_ms")
            nrest_ms = row.get("new_restore_ms")
            sp_b = row.get("speedup_vs_base_raw")
            exp_cut = row.get("expected_restored_from_prev_cut")
            stats["checks"] += 1
            if _is_num(bp_ms) and float(bp_ms) > 0.0 and _is_num(off_ms) and float(off_ms) > 0.0 and _is_num(nrest_ms) and float(nrest_ms) >= 0.0:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.base_prefill_ms", message=f"Invalid balanced timings: base={bp_ms!r}, off={off_ms!r}, restore={nrest_ms!r}"))
            if _is_int(pt) and pt > 0 and _is_int(br) and 0 <= br <= pt and _is_num(bhp):
                _verify_close(float(bhp), 100.0 * br / pt, 0.01, f"{tloc}.base_hit_pct", "lfm25_817_base_hit_pct", f"100*{br}/{pt}", stats, findings, verified)
            else:
                stats["checks"] += 1
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.base_hit_pct", message=f"Missing/invalid base_restored={br!r} or base_hit_pct={bhp!r}"))
            # #799 c21: bind expected_restored_from_prev_cut directly to prior turn's (prompt_tokens - tail_len)
            case_name = row.get("case")
            turn_num = row.get("turn")
            tlen = row.get("tail_len")
            if isinstance(case_name, str) and _is_int(turn_num):
                expected_from_prev = 0 if turn_num == 1 else (
                    prev_by_case[case_name][0] - prev_by_case[case_name][1]
                    if case_name in prev_by_case
                    else None
                )
                stats["checks"] += 1
                if (
                    expected_from_prev is not None
                    and _is_int(exp_cut)
                    and _is_int(nr)
                    and exp_cut == expected_from_prev
                    and nr == exp_cut
                ):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.expected_restored_from_prev_cut", message=f"expected_restored_from_prev_cut={exp_cut!r} / new_restored={nr!r} != prev_prompt-prev_tail ({expected_from_prev!r})"))
                if _is_int(pt) and pt > 0 and _is_int(tlen) and tlen in (1, 3):
                    prev_by_case[case_name] = (pt, tlen)
            if _is_num(bp_ms) and float(bp_ms) > 0.0 and _is_num(np_ms) and float(np_ms) > 0.0 and _is_num(sp_b):
                recomp_sp = float(bp_ms) / float(np_ms)
                _verify_close(float(sp_b), recomp_sp, max(0.01, 0.002 * abs(recomp_sp)), f"{tloc}.speedup_vs_base_raw", "lfm25_817_speedup_vs_base", f"{bp_ms}/{np_ms}", stats, findings, verified)
            else:
                stats["checks"] += 1
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.speedup_vs_base_raw", message=f"Missing/invalid speedup_vs_base_raw={sp_b!r}"))
            tids = row.get("tail_ids")
            stats["checks"] += 1
            want_tail = tail_off if tlen == 3 else (tail_on if tlen == 1 else None)
            if isinstance(tids, list) and _is_int(tlen) and want_tail is not None and len(tids) >= tlen and tids[-tlen:] == want_tail:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.tail_ids", message=f"tail_ids={tids!r} (tail_len={tlen!r}) does not match expected {want_tail!r}"))
        else:
            op_ms = row.get("off_prefill_ms")
            sp_o = row.get("speedup_vs_off_raw")
            if _is_num(op_ms) and float(op_ms) > 0.0 and _is_num(np_ms) and float(np_ms) > 0.0 and _is_num(sp_o):
                recomp_sp = float(op_ms) / float(np_ms)
                _verify_close(float(sp_o), recomp_sp, max(0.01, 0.002 * abs(recomp_sp)), f"{tloc}.speedup_vs_off_raw", "lfm25_817_speedup_vs_off", f"{op_ms}/{np_ms}", stats, findings, verified)
            else:
                stats["checks"] += 1
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.speedup_vs_off_raw", message=f"Missing/invalid speedup_vs_off_raw={sp_o!r} or off_prefill_ms={op_ms!r}"))

        ep = row.get("exact_parity_vs_off")
        fd = row.get("first_diff")
        stats["checks"] += 1
        if isinstance(ep, bool) and _is_int(fd) and (ep == (fd == -1)):
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.exact_parity_vs_off", message=f"exact_parity_vs_off={ep!r} contradicts first_diff={fd!r}"))

    # 1. Require ALL FOUR suites with exact unique (case, turn) tables (#799 c21)
    for skey, expected_ct in _LFM25_817_EXPECTED_TURNS.items():
        sobj = suites.get(skey)
        if not isinstance(sobj, dict):
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.suites.{skey}", message=f"Missing required #817 suite dict {skey!r}"))
            continue
        turns = sobj.get("turns")
        if not isinstance(turns, list) or not turns:
            stats["checks"] += 1
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.suites.{skey}.turns", message=f"Missing or empty turns[] in {skey}"))
            continue
        observed_ct: list[tuple[Any, Any]] = []
        prev_by_case: dict[str, tuple[int, int]] = {}
        for idx, row in enumerate(turns):
            if isinstance(row, dict):
                observed_ct.append((row.get("case"), row.get("turn")))
                _check_turn_row(skey, idx, row, is_balanced=(skey == "balanced_q8_0"), prev_by_case=prev_by_case)
            else:
                stats["checks"] += 1
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.suites.{skey}.turns[{idx}]", message="Non-dict turn row"))

        stats["checks"] += 1
        if tuple(observed_ct) == expected_ct:
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.suites.{skey}.turns", message=f"Incomplete/duplicate/out-of-order {skey} (case, turn) table: observed={observed_ct!r}, expected={list(expected_ct)!r}"))

        if skey == "balanced_q8_0":
            ex_cnt = sum(1 for r in turns if isinstance(r, dict) and r.get("exact_parity_vs_off") is True)
            stats["checks"] += 1
            if sobj.get("total_turns") == len(turns) == len(expected_ct) and sobj.get("exact_matches") == ex_cnt:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.suites.balanced_q8_0.exact_matches", message=f"exact_matches={sobj.get('exact_matches')!r}/total_turns={sobj.get('total_turns')!r} != recomputed {ex_cnt}/{len(expected_ct)}"))

            # #817 c1 retries in balanced_q8_0 (all positive typed fields + nonnegative timings required)
            retries = sobj.get("retries_817_c1")
            if not isinstance(retries, dict) or not {"64k_retry", "32k_retry"}.issubset(retries.keys()):
                stats["checks"] += 1
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.suites.balanced_q8_0.retries_817_c1", message="Missing required 64k_retry and 32k_retry in retries_817_c1"))
            else:
                for rk in ("64k_retry", "32k_retry"):
                    rv = retries[rk]
                    rloc = f"{loc}.suites.balanced_q8_0.retries_817_c1.{rk}"
                    if not isinstance(rv, dict):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=rloc, message="Non-dict retry block"))
                        continue
                    for p_k, r_k, e_k, hp_k in (
                        ("prompt_tokens_t1", "new_retry_restored", "new_retry_evaluated", "new_retry_hit_pct"),
                        ("prompt_tokens_t2", "new_t2_restored", "new_t2_evaluated", "new_t2_hit_pct"),
                    ):
                        pv, rsv, ev, hpv = rv.get(p_k), rv.get(r_k), rv.get(e_k), rv.get(hp_k)
                        stats["checks"] += 1
                        if _is_int(pv) and pv > 0 and _is_int(rsv) and 0 <= rsv <= pv and _is_int(ev) and 0 <= ev <= pv and (rsv + ev == pv):
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.{r_k}", message=f"{r_k}({rsv!r}) + {e_k}({ev!r}) != {p_k}({pv!r})"))
                        if _is_int(pv) and pv > 0 and _is_int(rsv) and _is_num(hpv):
                            _verify_close(float(hpv), 100.0 * rsv / pv, 0.01, f"{rloc}.{hp_k}", "lfm25_817_retry_hit_pct", f"100*{rsv}/{pv}", stats, findings, verified)
                        else:
                            stats["checks"] += 1
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.{hp_k}", message=f"Missing/invalid {hp_k}={hpv!r}"))
                    bt2, nt2, sp2 = rv.get("base_t2_prefill_ms"), rv.get("new_t2_prefill_ms"), rv.get("t2_speedup_vs_base_raw")
                    if _is_num(bt2) and float(bt2) > 0.0 and _is_num(nt2) and float(nt2) > 0.0 and _is_num(sp2):
                        recomp_sp2 = float(bt2) / float(nt2)
                        _verify_close(float(sp2), recomp_sp2, max(0.01, 0.002 * abs(recomp_sp2)), f"{rloc}.t2_speedup_vs_base_raw", "lfm25_817_retry_t2_speedup", f"{bt2}/{nt2}", stats, findings, verified)
                    else:
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.t2_speedup_vs_base_raw", message=f"Missing/invalid retry speedup inputs: base={bt2!r}, new={nt2!r}, sp={sp2!r}"))
                    stats["checks"] += 1
                    if (
                        _is_num(rv.get("new_retry_prefill_ms")) and float(rv["new_retry_prefill_ms"]) > 0.0
                        and _is_num(rv.get("new_retry_restore_ms")) and float(rv["new_retry_restore_ms"]) >= 0.0
                        and _is_num(rv.get("new_t2_restore_ms")) and float(rv["new_t2_restore_ms"]) >= 0.0
                    ):
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.new_retry_prefill_ms", message="Missing/negative retry prefill or restore timings"))
                    stats["checks"] += 1
                    if rv.get("retry_next_tok_match") is True and _is_int(rv.get("new_t1_next_tok")) and rv.get("new_t1_next_tok") == rv.get("new_retry_next_tok"):
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.retry_next_tok_match", message=f"retry_next_tok_match={rv.get('retry_next_tok_match')!r}, t1={rv.get('new_t1_next_tok')!r} vs retry={rv.get('new_retry_next_tok')!r}"))
        elif skey in ("exact_q8_0_noxmx", "lossless_f16_4k"):
            r4 = sobj.get("retry_4k")
            r4_ok = False
            if not isinstance(r4, dict):
                stats["checks"] += 1
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.suites.{skey}.retry_4k", message=f"Missing retry_4k dict in {skey}"))
            else:
                rloc = f"{loc}.suites.{skey}.retry_4k"
                p1, rr, rh = r4.get("prompt_tokens_t1"), r4.get("new_retry_restored"), r4.get("new_retry_hit_pct")
                p2, t2r, t2h = r4.get("prompt_tokens_t2"), r4.get("new_t2_restored"), r4.get("new_t2_hit_pct")
                # #799 c21: positive typed prompt_tokens_t1/t2 & constrained restored required (never accept None == None!)
                stats["checks"] += 1
                if _is_int(p1) and p1 > 0 and _is_int(rr) and 0 <= rr <= p1 and _is_num(rh):
                    stats["passed"] += 1
                    _verify_close(float(rh), 100.0 * rr / p1, 0.01, f"{rloc}.new_retry_hit_pct", "lfm25_817_exact_retry_hit_pct", f"100*{rr}/{p1}", stats, findings, verified)
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.new_retry_restored", message=f"Missing/invalid retry_4k T1 inputs: p1={p1!r}, restored={rr!r}, hit_pct={rh!r}"))
                stats["checks"] += 1
                if _is_int(p2) and p2 > 0 and _is_int(t2r) and 0 <= t2r <= p2 and _is_num(t2h):
                    stats["passed"] += 1
                    _verify_close(float(t2h), 100.0 * t2r / p2, 0.01, f"{rloc}.new_t2_hit_pct", "lfm25_817_exact_t2_hit_pct", f"100*{t2r}/{p2}", stats, findings, verified)
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.new_t2_restored", message=f"Missing/invalid retry_4k T2 inputs: p2={p2!r}, restored={t2r!r}, hit_pct={t2h!r}"))
                stats["checks"] += 1
                if (
                    _is_num(r4.get("new_retry_prefill_ms")) and float(r4["new_retry_prefill_ms"]) > 0.0
                    and _is_num(r4.get("new_t2_prefill_ms")) and float(r4["new_t2_prefill_ms"]) > 0.0
                    and _is_num(r4.get("off_t2_prefill_ms")) and float(r4["off_t2_prefill_ms"]) > 0.0
                ):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.new_retry_prefill_ms", message="Missing or non-positive retry_4k prefill timings"))
                stats["checks"] += 1
                if r4.get("exact_full_retry") is True and _is_int(p1) and p1 > 0 and _is_int(rr) and rr == p1:
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.exact_full_retry", message=f"exact_full_retry={r4.get('exact_full_retry')!r} with restored={rr!r} vs p1={p1!r}"))
                r4_ok = r4.get("exact_parity_vs_off") is True
            all_turns_exact = (
                tuple(observed_ct) == expected_ct
                and all(isinstance(r, dict) and r.get("exact_parity_vs_off") is True for r in turns)
                and r4_ok
            )
            stats["checks"] += 1
            if sobj.get("all_exact") is True and all_turns_exact:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.suites.{skey}.all_exact", message=f"all_exact={sobj.get('all_exact')!r} contradicts complete turns/retry exact parity ({all_turns_exact})"))

    # 2. v2 dmesg zero-diff/zero-new-faults + honest v1 SIGINT reset disclosure
    dm = node.get("dmesg")
    if not isinstance(dm, dict):
        stats["checks"] += 1
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.dmesg", message="Missing dmesg dict"))
    else:
        for pref in ("v2_3suite", "q8_noxmx"):
            lb, la, ld = dm.get(f"{pref}_lines_before"), dm.get(f"{pref}_lines_after"), dm.get(f"{pref}_diff")
            fb, fa, fn = dm.get(f"{pref}_faults_before"), dm.get(f"{pref}_faults_after"), dm.get(f"{pref}_new_faults")
            stats["checks"] += 1
            if _is_int(lb) and _is_int(la) and _is_int(ld) and (la - lb == ld) and ld == 0:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.dmesg.{pref}_diff", message=f"{pref} dmesg lines {lb!r}->{la!r} diff={ld!r} must be 0"))
            stats["checks"] += 1
            if _is_int(fb) and _is_int(fa) and _is_int(fn) and (fa - fb == fn) and fn == 0:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.dmesg.{pref}_new_faults", message=f"{pref} dmesg faults {fb!r}->{fa!r} new={fn!r} must be 0"))
        stats["checks"] += 1
        if isinstance(dm.get("v1_prior_disclosure"), str) and dm["v1_prior_disclosure"].strip():
            stats["passed"] += 1
        else:
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.dmesg.v1_prior_disclosure", message="Missing v1_prior_disclosure documenting prior v1 SIGINT teardown reset"))


_HOST_CACHE_811_EXPECTED_SUITES: tuple[str, ...] = (
    "qwen3_4b__balanced__kvq8_0",
    "qwen3_4b__lossless__kvf16",
    "qwen35_9b__balanced__kvq8_0",
    "qwen35_9b__lossless__kvf16",
)
_HOST_CACHE_811_EXPECTED_ARMS: tuple[str, ...] = (
    "OFF",
    "BASE_tight",
    "NEW_tight",
    "BASE_generous",
    "NEW_generous",
)
_HOST_CACHE_811_EXPECTED_GEN_TOKENS = 64
_HEX64_811_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _is_host_cache_811_receipt(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    if node.get("wave") == "b70-issue811-host-cache-self-eviction-fix":
        return True
    suites = node.get("suites")
    return isinstance(suites, dict) and any(k in suites for k in _HOST_CACHE_811_EXPECTED_SUITES)


def _check_host_cache_811_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile Wave #811 host-cache self-eviction fix receipt (daa328a20a steve-b70s) fail-closed."""
    if not _is_host_cache_811_receipt(node):
        return

    suites = node.get("suites")
    if not isinstance(suites, dict):
        stats["checks"] += 1
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.suites", message="Missing suites dict in #811 receipt"))
        return

    # 1. All 4 suites & all 5 arms per suite required; verify probe budgets, per-turn arithmetic,
    #    OFF sha256 ground-truth parity, warm prefix reuse, and NEW hc_req_done telemetry.
    for skey in _HOST_CACHE_811_EXPECTED_SUITES:
        sloc = f"{loc}.suites.{skey}"
        sobj = suites.get(skey)
        stats["checks"] += 1
        if not isinstance(sobj, dict):
            findings.append(AuditFinding(check="arithmetic", severity="error", location=sloc, message=f"Missing required #811 suite {skey}"))
            continue
        stats["passed"] += 1

        probe = sobj.get("probe")
        stats["checks"] += 1
        if not isinstance(probe, dict):
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{sloc}.probe", message="Missing probe dict"))
            continue
        snap_b = probe.get("snap_bytes")
        tight_mb = probe.get("tight_mb")
        gen_mb = probe.get("generous_mb")
        if (
            _is_int(snap_b) and snap_b > 0
            and _is_int(tight_mb) and tight_mb > 0
            and _is_int(gen_mb) and gen_mb > 0
            and snap_b <= tight_mb * 1024 * 1024 < 2 * snap_b
            and gen_mb * 1024 * 1024 >= 2 * snap_b
        ):
            stats["passed"] += 1
        else:
            findings.append(
                AuditFinding(
                    check="arithmetic",
                    severity="error",
                    location=f"{sloc}.probe",
                    message=f"Invalid tight/generous budget bounds: snap_bytes={snap_b!r}, tight_mb={tight_mb!r}, generous_mb={gen_mb!r}",
                )
            )

        arms = sobj.get("arms")
        stats["checks"] += 1
        if not isinstance(arms, dict):
            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{sloc}.arms", message="Missing arms dict"))
            continue
        stats["passed"] += 1

        off_by_turn: dict[int, dict[str, Any]] = {}
        for akey in _HOST_CACHE_811_EXPECTED_ARMS:
            aloc = f"{sloc}.arms.{akey}"
            aobj = arms.get(akey)
            stats["checks"] += 1
            if not isinstance(aobj, dict):
                findings.append(AuditFinding(check="arithmetic", severity="error", location=aloc, message=f"Missing required arm {akey}"))
                continue
            stats["passed"] += 1

            expected_mb = tight_mb if akey in ("OFF", "BASE_tight", "NEW_tight") else gen_mb
            cache_mb = aobj.get("cache_mb")
            stats["checks"] += 1
            if _is_int(cache_mb) and _is_int(expected_mb) and cache_mb == expected_mb:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{aloc}.cache_mb", message=f"cache_mb={cache_mb!r} != expected {expected_mb!r}"))

            stats["checks"] += 1
            if aobj.get("graceful_exit") is True and _is_int(aobj.get("exit_code")) and aobj["exit_code"] == 0:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{aloc}.graceful_exit", message=f"Arm did not exit gracefully with code 0: graceful={aobj.get('graceful_exit')!r}, exit_code={aobj.get('exit_code')!r}"))

            turns = aobj.get("turns")
            stats["checks"] += 1
            if not isinstance(turns, list) or len(turns) != 3 or not all(isinstance(t, dict) for t in turns):
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{aloc}.turns", message=f"Expected exactly 3 turn dicts, got {len(turns) if isinstance(turns, list) else type(turns).__name__}"))
                continue
            turn_nums = [t.get("turn") for t in turns]
            if turn_nums != [1, 2, 3]:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{aloc}.turns", message=f"Expected turns [1, 2, 3], got {turn_nums!r}"))
                continue
            stats["passed"] += 1

            all_turns_exact = True
            prev_prompt: int | None = None
            for idx, trow in enumerate(turns):
                tnum = idx + 1
                tloc = f"{aloc}.turns[{idx}]"
                pt = trow.get("prompt_tokens")
                rs = trow.get("restored")
                ev = trow.get("evaluated")
                hp = trow.get("hit_pct")
                pf_ms = trow.get("prefill_ms")
                rs_ms = trow.get("restore_ms")
                dc_ms = trow.get("decode_ms")
                gcnt = trow.get("generated_count")
                gsha = trow.get("generated_sha256")
                ex_flag = trow.get("exact_token_stream_vs_off")

                # Prompt/restored/evaluated conservation + hit_pct
                stats["checks"] += 1
                if _is_int(pt) and pt > 0 and _is_int(rs) and rs >= 0 and _is_int(ev) and ev >= 0 and (rs + ev == pt):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=tloc, message=f"Invalid prompt/restored/evaluated: pt={pt!r}, restored={rs!r}, evaluated={ev!r}"))

                stats["checks"] += 1
                if _is_int(pt) and pt > 0 and _is_int(rs) and _is_num(hp):
                    stats["checks"] -= 1
                    _verify_close(float(hp), 100.0 * rs / pt, 1e-3, f"{tloc}.hit_pct", "host_cache_811_hit_pct", f"100*{rs}/{pt}", stats, findings, verified)
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.hit_pct", message=f"Missing/invalid hit_pct={hp!r}"))

                # Positive/nonnegative timings
                stats["checks"] += 1
                if (
                    _is_num(pf_ms) and float(pf_ms) > 0.0
                    and _is_num(rs_ms) and float(rs_ms) >= 0.0
                    and _is_num(dc_ms) and float(dc_ms) > 0.0
                    and (not (_is_int(rs) and rs == 0) or float(rs_ms) == 0.0)
                ):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=tloc, message=f"Invalid timings: prefill_ms={pf_ms!r}, restore_ms={rs_ms!r}, decode_ms={dc_ms!r}"))

                # Generated count (pinned 64-token #811 experiment) + 64-hex sha256 + OFF ground-truth cross-check
                stats["checks"] += 1
                sha_ok = isinstance(gsha, str) and bool(_HEX64_811_RE.match(gsha))
                if _is_int(gcnt) and gcnt == _HOST_CACHE_811_EXPECTED_GEN_TOKENS and sha_ok and isinstance(ex_flag, bool):
                    stats["passed"] += 1
                else:
                    findings.append(AuditFinding(check="arithmetic", severity="error", location=tloc, message=f"Invalid generated_count/sha256/exact flag: cnt={gcnt!r} (expected {_HOST_CACHE_811_EXPECTED_GEN_TOKENS}), sha={gsha!r}, exact={ex_flag!r}"))

                if akey == "OFF":
                    off_by_turn[tnum] = trow
                    stats["checks"] += 1
                    if ex_flag is True:
                        stats["passed"] += 1
                    else:
                        all_turns_exact = False
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.exact_token_stream_vs_off", message="OFF baseline turn must have exact_token_stream_vs_off=True"))
                else:
                    off_row = off_by_turn.get(tnum)
                    stats["checks"] += 1
                    if isinstance(off_row, dict):
                        off_sha = off_row.get("generated_sha256")
                        sha_matches = isinstance(gsha, str) and isinstance(off_sha, str) and (gsha == off_sha)
                        dims_match = (pt == off_row.get("prompt_tokens")) and (gcnt == off_row.get("generated_count"))
                        if dims_match and isinstance(ex_flag, bool) and (ex_flag is sha_matches) and (ex_flag is True):
                            stats["passed"] += 1
                        else:
                            all_turns_exact = False
                            findings.append(
                                AuditFinding(
                                    check="arithmetic",
                                    severity="error",
                                    location=f"{tloc}.exact_token_stream_vs_off",
                                    message=f"OFF parity mismatch: exact={ex_flag!r}, sha_matches={sha_matches}, dims_match={dims_match}",
                                )
                            )
                    else:
                        all_turns_exact = False
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=tloc, message="Missing OFF reference turn for parity verification"))

                # Expected restored-token behavior per arm & turn
                stats["checks"] += 1
                if akey in ("OFF", "BASE_tight"):
                    if _is_int(rs) and rs == 0:
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.restored", message=f"{akey} T{tnum} expected restored=0, got {rs!r}"))
                else:
                    expected_rs = 0 if tnum == 1 else prev_prompt
                    if _is_int(rs) and expected_rs is not None and rs == expected_rs:
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{tloc}.restored", message=f"{akey} T{tnum} restored={rs!r} != expected prev prompt {expected_rs!r}"))

                # NEW arms must include reconciled hc_req_done telemetry
                if akey in ("NEW_tight", "NEW_generous"):
                    hcd = trow.get("hc_req_done")
                    hloc = f"{tloc}.hc_req_done"
                    stats["checks"] += 1
                    if not isinstance(hcd, dict):
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=hloc, message=f"Missing hc_req_done dict on {akey} T{tnum}"))
                    else:
                        entries = hcd.get("entries")
                        used_b = hcd.get("used_bytes")
                        max_b = hcd.get("max_bytes")
                        hits = hcd.get("hits")
                        misses = hcd.get("misses")
                        evicts = hcd.get("evictions")
                        sk_ov = hcd.get("skips_oversize")
                        sk_pr = hcd.get("skips_protected")
                        prot_l = hcd.get("prot_len")
                        fin_ms = hcd.get("finish_keep_ms")
                        common_ok = (
                            _is_int(entries) and _is_int(used_b) and _is_int(max_b)
                            and _is_int(hits) and _is_int(misses) and _is_int(evicts)
                            and _is_int(sk_ov) and _is_int(sk_pr) and _is_int(prot_l)
                            and _is_num(fin_ms)
                            and _is_int(cache_mb) and max_b == cache_mb * 1024 * 1024
                            and 0 < used_b <= max_b
                            and _is_int(pt) and prot_l == pt
                            and sk_ov == 0
                            and hits == tnum - 1
                            and misses == 1
                        )
                        if common_ok:
                            if akey == "NEW_tight":
                                mode_ok = (
                                    entries == 1
                                    and evicts == tnum - 1
                                    and sk_pr == tnum
                                    and float(fin_ms) == 0.0
                                )
                            else:
                                mode_ok = (
                                    entries == 2
                                    and evicts == 2 * (tnum - 1)
                                    and sk_pr == 0
                                    and float(fin_ms) > 0.0
                                )
                        else:
                            mode_ok = False
                        if common_ok and mode_ok:
                            stats["passed"] += 1
                        else:
                            findings.append(
                                AuditFinding(
                                    check="arithmetic",
                                    severity="error",
                                    location=hloc,
                                    message=f"hc_req_done invariant violation on {akey} T{tnum}: {hcd!r}",
                                )
                            )

                if _is_int(pt) and pt > 0:
                    prev_prompt = pt

            stats["checks"] += 1
            if aobj.get("exact_all_turns_vs_off") is True and all_turns_exact:
                stats["passed"] += 1
            else:
                findings.append(
                    AuditFinding(
                        check="arithmetic",
                        severity="error",
                        location=f"{aloc}.exact_all_turns_vs_off",
                        message=f"exact_all_turns_vs_off={aobj.get('exact_all_turns_vs_off')!r} inconsistent with per-turn OFF parity ({all_turns_exact})",
                    )
                )

    # 2. Top-level dmesg, binary, ze_info, and honest live_coverage_note gates
    dm = node.get("dmesg")
    stats["checks"] += 1
    if (
        isinstance(dm, dict)
        and _is_int(dm.get("lines_before")) and _is_int(dm.get("lines_after")) and _is_int(dm.get("diff"))
        and _is_int(dm.get("faults_before")) and _is_int(dm.get("faults_after")) and _is_int(dm.get("new_faults"))
        and (dm["lines_after"] - dm["lines_before"] == dm["diff"]) and dm["diff"] == 0
        and (dm["faults_after"] - dm["faults_before"] == dm["new_faults"]) and dm["new_faults"] == 0
    ):
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.dmesg", message=f"Invalid or nonzero dmesg diff/faults: {dm!r}"))

    bn = node.get("binary")
    stats["checks"] += 1
    if (
        isinstance(bn, dict)
        and isinstance(bn.get("sha256"), str) and bool(_HEX64_811_RE.match(bn["sha256"]))
        and isinstance(bn.get("baseline_sha256"), str) and bool(_HEX64_811_RE.match(bn["baseline_sha256"]))
        and bn["sha256"] != bn["baseline_sha256"]
        and bn.get("dual_install_synced") is True
    ):
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.binary", message=f"Invalid binary metadata: {bn!r}"))

    zi = node.get("ze_info")
    stats["checks"] += 1
    if (
        isinstance(zi, dict)
        and isinstance(zi.get("tuple"), list) and len(zi["tuple"]) == 5 and all(_is_int(x) and x >= 0 for x in zi["tuple"])
        and isinstance(zi.get("new_or_changed"), list) and len(zi["new_or_changed"]) == 0
    ):
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.ze_info", message=f"Invalid or drifting .ze_info: {zi!r}"))

    note = node.get("live_coverage_note")
    stats["checks"] += 1
    if isinstance(note, str) and note.strip():
        stats["passed"] += 1
    else:
        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{loc}.live_coverage_note", message="Missing honest live_coverage_note disclosing Muse/DeepSeek weight scope"))


def _check_w75m5kl_abba_duplex_slab_block(
    node: dict[str, Any],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    verified: list[dict[str, Any]],
) -> None:
    """Reconcile Wave 5/6 (W75M5K / W75M5L) results.abba.modes summaries, duplex SNAP/REWIND exactness, and slab/packing blocks."""
    results_obj = node.get("results")
    if not isinstance(results_obj, dict):
        return

    # 1. results.abba.modes.<mode>.summary.<res> FPS, speedup & hash-parity checks
    abba = results_obj.get("abba")
    modes = abba.get("modes") if isinstance(abba, dict) else None
    if isinstance(modes, dict):
        for mode_k, mobj in modes.items():
            summ = mobj.get("summary") if isinstance(mobj, dict) else None
            if not isinstance(summ, dict):
                continue
            for res_k, row in summ.items():
                if not isinstance(row, dict):
                    continue
                rloc = f"{loc}.results.abba.modes.{mode_k}.summary.{res_k}"
                for ms_k, fps_k, mname in (
                    ("base_encode_cold_ms", "base_image_encode_fps", "w75m5kl_base_encode_fps"),
                    ("new_encode_cold_ms", "new_image_encode_fps", "w75m5kl_new_encode_fps"),
                    ("base_arrival_to_fed_ms", "base_raw_frame_e2e_fps", "w75m5kl_base_raw_e2e_fps"),
                    ("new_arrival_to_fed_ms", "new_raw_frame_e2e_fps", "w75m5kl_new_raw_e2e_fps"),
                    ("base_cold_image_ttft_wall_ms", "base_ttft_fps", "w75m5kl_base_ttft_fps"),
                    ("new_cold_image_ttft_wall_ms", "new_ttft_fps", "w75m5kl_new_ttft_fps"),
                ):
                    mv, fv = row.get(ms_k), row.get(fps_k)
                    if mv is not None and fv is not None:
                        if not (_is_num(mv) and float(mv) > 0.0 and _is_num(fv)):
                            stats["checks"] += 1
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.{fps_k}", message=f"Invalid {fps_k}={fv!r} vs {ms_k}={mv!r}"))
                        else:
                            recomp = 1000.0 / float(mv)
                            _verify_close(float(fv), recomp, max(0.05, 0.005 * abs(recomp)), f"{rloc}.{fps_k}", mname, f"1000/{float(mv):.3f}ms", stats, findings, verified)
                b_cold, n_cold, sp_cold = row.get("base_encode_cold_ms"), row.get("new_encode_cold_ms"), row.get("cold_speedup_x")
                if sp_cold is not None and _is_num(b_cold) and _is_num(n_cold) and float(n_cold) > 0.0:
                    if not _is_num(sp_cold):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.cold_speedup_x", message=f"Non-numeric cold_speedup_x={sp_cold!r}"))
                    else:
                        _verify_close(float(sp_cold), float(b_cold) / float(n_cold), 0.01, f"{rloc}.cold_speedup_x", "abba_cold_speedup_x", f"{float(b_cold):.3f}/{float(n_cold):.3f}", stats, findings, verified)
                b_fed, n_fed, sp_fed = row.get("base_arrival_to_fed_ms"), row.get("new_arrival_to_fed_ms"), row.get("fed_speedup_x")
                if sp_fed is not None and _is_num(b_fed) and _is_num(n_fed) and float(n_fed) > 0.0:
                    if not _is_num(sp_fed):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.fed_speedup_x", message=f"Non-numeric fed_speedup_x={sp_fed!r}"))
                    else:
                        _verify_close(float(sp_fed), float(b_fed) / float(n_fed), 0.01, f"{rloc}.fed_speedup_x", "w75m5kl_fed_speedup_x", f"{float(b_fed):.3f}/{float(n_fed):.3f}", stats, findings, verified)
                b_sha, n_sha, bex = row.get("base_generated_ids_sha256"), row.get("new_generated_ids_sha256"), row.get("bit_exact_all_4_legs")
                if isinstance(bex, bool) and isinstance(b_sha, str) and isinstance(n_sha, str):
                    stats["checks"] += 1
                    if not bex or b_sha == n_sha:
                        stats["passed"] += 1
                    else:
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.bit_exact_all_4_legs", message=f"bit_exact_all_4_legs=True contradicts sha256 mismatch ({b_sha[:12]} != {n_sha[:12]})"))

    # 2. results.anchors.duplex_snap_rewind (W75M5K / W75M5L VRAM duplex SNAP/REWIND exactness & speedups)
    anchors = results_obj.get("anchors")
    dsr = anchors.get("duplex_snap_rewind") if isinstance(anchors, dict) else None
    if isinstance(dsr, dict):
        dloc = f"{loc}.results.anchors.duplex_snap_rewind"
        runs = dsr.get("runs")
        if isinstance(runs, dict):
            for rk, rv in runs.items():
                if not isinstance(rv, dict):
                    continue
                rloc = f"{dloc}.runs.{rk}"
                snap_line = rv.get("snap")
                if isinstance(snap_line, str) and snap_line.startswith("@@SNAP "):
                    sparts = snap_line.split()
                    if len(sparts) >= 4 and sparts[2].isdigit() and sparts[3].isdigit():
                        if rv.get("snap_pos") is not None:
                            stats["checks"] += 1
                            if _is_int(rv["snap_pos"]) and int(rv["snap_pos"]) == int(sparts[2]):
                                stats["passed"] += 1
                            else:
                                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.snap_pos", message=f"snap_pos={rv['snap_pos']!r} != @@SNAP pos {sparts[2]}"))
                        if rv.get("snap_bytes") is not None:
                            stats["checks"] += 1
                            if _is_int(rv["snap_bytes"]) and int(rv["snap_bytes"]) == int(sparts[3]):
                                stats["passed"] += 1
                            else:
                                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.snap_bytes", message=f"snap_bytes={rv['snap_bytes']!r} != @@SNAP bytes {sparts[3]}"))
                for ms_k in ("snap_ms", "rw1_ms", "rw2_ms"):
                    if rv.get(ms_k) is not None:
                        stats["checks"] += 1
                        if _is_num(rv[ms_k]) and float(rv[ms_k]) >= 0.0:
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.{ms_k}", message=f"Invalid {ms_k}={rv[ms_k]!r}"))
                pre_t, p1_t, p2_t = rv.get("pre_tokens"), rv.get("post1_tokens"), rv.get("post2_tokens")
                if isinstance(pre_t, list) and isinstance(p1_t, list):
                    tok_eq = (pre_t == p1_t) and (not isinstance(p2_t, list) or pre_t == p2_t)
                    if isinstance(rv.get("exact"), bool):
                        stats["checks"] += 1
                        if rv["exact"] == tok_eq:
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{rloc}.exact", message=f"duplex exact={rv['exact']} contradicts token list equality ({tok_eq})"))
                    elif dsr.get("passed") is True:
                        stats["checks"] += 1
                        if tok_eq:
                            stats["passed"] += 1
                        else:
                            findings.append(AuditFinding(check="arithmetic", severity="error", location=rloc, message="duplex_snap_rewind.passed=True but pre_tokens != post1/post2_tokens"))
        # Optional W75M5L base-vs-new SNAP/REWIND speedup summary checks
        summ_d = dsr.get("summary")
        if isinstance(summ_d, dict):
            for sp_k, b_k, n_k, mname in (
                ("snap_speedup_x", "base_snap_ms", "new_snap_ms", "w75m5l_snap_speedup_x"),
                ("rw1_speedup_x", "base_rw1_ms", "new_rw1_ms", "w75m5l_rw1_speedup_x"),
                ("rw2_speedup_x", "base_rw2_ms", "new_rw2_ms", "w75m5l_rw2_speedup_x"),
                ("rewind_speedup_x", "base_rewind_ms", "new_rewind_ms", "w75m5l_rewind_speedup_x"),
            ):
                spv, bv_m, nv_m = summ_d.get(sp_k), summ_d.get(b_k), summ_d.get(n_k)
                if spv is not None and _is_num(bv_m) and _is_num(nv_m) and float(nv_m) > 0.0:
                    if not _is_num(spv):
                        stats["checks"] += 1
                        findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{dloc}.summary.{sp_k}", message=f"Non-numeric {sp_k}={spv!r}"))
                    else:
                        recomp_sp = float(bv_m) / float(nv_m)
                        _verify_close(float(spv), recomp_sp, max(0.05, 0.01 * abs(recomp_sp)), f"{dloc}.summary.{sp_k}", mname, f"{float(bv_m):.3f}/{float(nv_m):.3f}", stats, findings, verified)

    # 3. Optional W75M5L picture_slab / frame_packing blocks (D2D copy & single-forward packing parity)
    for sub_k in ("picture_slab", "slab", "frame_packing", "packing"):
        sub = results_obj.get(sub_k)
        if not isinstance(sub, dict):
            continue
        sloc = f"{loc}.results.{sub_k}"
        if sub.get("scratch_alias_count") is not None and sub.get("passed") is True:
            stats["checks"] += 1
            if _is_int(sub["scratch_alias_count"]) and int(sub["scratch_alias_count"]) == 0:
                stats["passed"] += 1
            else:
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{sloc}.scratch_alias_count", message=f"passed=True but scratch_alias_count={sub['scratch_alias_count']!r} != 0"))
        if _is_num(sub.get("base_ms")) and _is_num(sub.get("new_ms")) and float(sub["new_ms"]) > 0.0 and sub.get("speedup_x") is not None:
            if not _is_num(sub["speedup_x"]):
                stats["checks"] += 1
                findings.append(AuditFinding(check="arithmetic", severity="error", location=f"{sloc}.speedup_x", message=f"Non-numeric speedup_x={sub['speedup_x']!r}"))
            else:
                recomp_sp = float(sub["base_ms"]) / float(sub["new_ms"])
                _verify_close(float(sub["speedup_x"]), recomp_sp, max(0.02, 0.01 * abs(recomp_sp)), f"{sloc}.speedup_x", f"w75m5l_{sub_k}_speedup_x", f"{float(sub['base_ms']):.3f}/{float(sub['new_ms']):.3f}", stats, findings, verified)


def check_arithmetic(data: Any) -> tuple[int, int, list[AuditFinding], list[dict[str, Any]]]:
    """Walk JSON and independently recompute per-request aggregates, counts, speedups, and paired headline summaries."""
    stats = {"checks": 0, "passed": 0}
    findings: list[AuditFinding] = []
    verified: list[dict[str, Any]] = []

    top_summary = data.get("summary") if isinstance(data, dict) and isinstance(data.get("summary"), dict) else None

    def _walk(node: Any, loc: str) -> None:
        if isinstance(node, dict):
            sibling_summary = (
                node.get("burst_summary")
                if isinstance(node.get("burst_summary"), dict)
                else (node.get("summary") if isinstance(node.get("summary"), dict) and loc != "$" else None)
            )
            for list_key in (
                "requests",
                "burst_requests",
                "records",
                "per_req",
                "results",
                "runs",
                "trials",
                "items",
                "samples",
                "raw",
                "turns",
            ):
                val = node.get(list_key)
                if isinstance(val, list) and val and all(isinstance(x, dict) for x in val):
                    extra: dict[str, Any] | None = None
                    s_map: dict[str, str] | None = None
                    s_loc = f"{loc}.burst_summary" if isinstance(node.get("burst_summary"), dict) else f"{loc}.summary"
                    if sibling_summary is not None:
                        extra = sibling_summary
                    elif top_summary is not None and loc == "$":
                        extra = top_summary
                        s_loc = "$.summary"
                    elif top_summary is not None and loc.startswith("$.") and loc.count(".") == 1:
                        top_key = loc[2:]
                        prefixes = _derive_summary_prefixes(top_key)
                        view, orig_map = _extract_prefixed_summary_view(top_summary, prefixes)
                        if view:
                            extra = view
                            s_map = orig_map
                            s_loc = "$.summary"
                    _recompute_container_vs_records(
                        node,
                        val,
                        loc,
                        stats,
                        findings,
                        verified,
                        extra_summary=extra,
                        summary_key_map=s_map,
                        summary_loc=s_loc,
                    )
            _check_multiturn_agent_block(node, loc, stats, findings, verified)
            _check_baseline_speedups_block(node, loc, stats, findings, verified)
            _check_vision_abba_block(node, loc, stats, findings, verified)
            _check_dspark_spec_pair_row(node, loc, stats, findings, verified)
            _check_tp2_parity_row(node, loc, stats, findings, verified)
            _check_wave8_flagship_ratios(node, loc, stats, findings, verified)
            _check_interleaved_switch_block(node, loc, stats, findings, verified)
            _check_muse_h2h_block(node, loc, stats, findings, verified)
            _check_dspark_vs_plain_ab_block(node, loc, stats, findings, verified)
            _check_lfm25_burst_and_dspark_ab_block(node, loc, stats, findings, verified)
            _check_lfm25_wavefq_fr_thinking_off_block(node, loc, stats, findings, verified)
            _check_lfm25_dspark_6x_verified_goodput_block(node, loc, stats, findings, verified)
            _check_6x_ast_verified_goodput_block(node, loc, stats, findings, verified)
            _check_wavefv_ep4_scaling_block(node, loc, stats, findings, verified)
            _check_qwen4_dp_scaling_ladder_block(node, loc, stats, findings, verified)
            _check_qwen4_longctx_coding_ladder_block(node, loc, stats, findings, verified)
            _check_w75m5m_e2e_block(node, loc, stats, findings, verified)
            _check_release_env_i_smoke_block(node, loc, stats, findings, verified)
            _check_lfm25_817_think_tail_block(node, loc, stats, findings, verified)
            _check_host_cache_811_block(node, loc, stats, findings, verified)
            _check_w75m5kl_abba_duplex_slab_block(node, loc, stats, findings, verified)
            _check_6x_tp1_burst_and_chaos_block(node, loc, stats, findings, verified)
            for k, v in node.items():
                _walk(v, f"{loc}.{k}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _walk(item, f"{loc}[{i}]")

    _walk(data, "$")
    return stats["checks"], stats["passed"], findings, verified


def _is_vision_receipt(rel_path: str, data: Any) -> bool:
    low = Path(rel_path).name.lower()
    if any(tok in low for tok in ("vision", "w75m5g", "w75m5gh", "w75m5i", "w75m5j", "w75m5k", "w75m5l", "w75m5m")):
        return True
    if not isinstance(data, dict):
        return False
    # Check for explicit vision FPS/scope keys anywhere in top 2 levels.
    vision_keys = {
        "scope_summary",
        "vit_only_fps",
        "vit_gpu_fps",
        "image_encode_fps",
        "raw_frame_e2e_fps",
        "raw_frame_e2e_fed_fps",
        "committed_turn_fps",
        "committed_turn_done_fps",
        "frame_scope",
    }
    stack = [data]
    seen = 0
    while stack and seen < 200:
        cur = stack.pop()
        seen += 1
        if isinstance(cur, dict):
            if vision_keys.intersection(cur.keys()):
                return True
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(cur, list):
            for item in cur[:8]:
                if isinstance(item, (dict, list)):
                    stack.append(item)
    return False


_FRESH_FULL_SCOPES = frozenset({"fresh_full_detail", "full", "full_detail"})
_CACHE_SCOPES = frozenset({"exact_slice_cache", "slice_cache", "warm_cache", "warm_cached"})
_ADAPTIVE_SCOPES = frozenset({
    "adaptive",
    "adaptive_overview",
    "adaptive_overview_ms1",
    "adaptive_ondemand_hd",
    "adaptive_ondemand_hd_ms9",
    "reduced_slice",
    "reduced_slices",
    "adaptive_reduced",
})


def check_vision_cohorts(rel_path: str, data: Any) -> tuple[bool, int, list[AuditFinding]]:
    """Enforce #790/#795 FPS stage separation and cohort non-mixing on vision receipts."""
    if not _is_vision_receipt(rel_path, data):
        return False, 0, []

    checks = 0
    findings: list[AuditFinding] = []

    def _walk(node: Any, loc: str) -> None:
        nonlocal checks
        if isinstance(node, dict):
            # 1. Explicit `scope_summary` contamination check (bench_vision.py contract)
            if "scope_summary" in node and isinstance(node["scope_summary"], dict):
                ss = node["scope_summary"]
                checks += 1
                if ss.get("contaminated") is True:
                    findings.append(
                        AuditFinding(
                            check="vision_cohort",
                            severity="error",
                            location=f"{loc}.scope_summary.contaminated",
                            message="#790/#795 scope_summary reports contaminated=True",
                            details={"scope_summary": ss},
                        )
                    )
                buckets = ss.get("buckets")
                if isinstance(buckets, dict):
                    checks += 1
                    mixed_keys = [
                        k for k in buckets
                        if ("full" in k.lower() and ("adaptive" in k.lower() or "cache" in k.lower()))
                    ]
                    if mixed_keys:
                        findings.append(
                            AuditFinding(
                                check="vision_cohort",
                                severity="error",
                                location=f"{loc}.scope_summary.buckets",
                                message=f"#790/#795 mixed cohort bucket key(s): {mixed_keys}",
                                details={"mixed_keys": mixed_keys},
                            )
                        )

            # 2. Explicit `cohorts` container check: never mix full / exact_slice_cache / adaptive
            if "cohorts" in node and isinstance(node["cohorts"], dict):
                cohorts = node["cohorts"]
                for cname, cval in cohorts.items():
                    checks += 1
                    clow = str(cname).lower()
                    if isinstance(cval, dict):
                        scopes_seen = set()
                        runs = cval.get("runs") or cval.get("records") or cval.get("items")
                        if isinstance(runs, list):
                            for r in runs:
                                if isinstance(r, dict):
                                    sc = str(r.get("frame_scope") or r.get("cohort") or "").lower()
                                    if sc:
                                        scopes_seen.add(sc)
                        if len(scopes_seen) > 1:
                            findings.append(
                                AuditFinding(
                                    check="vision_cohort",
                                    severity="error",
                                    location=f"{loc}.cohorts.{cname}",
                                    message=f"#790/#795 cohort {cname!r} mixes multiple scopes: {sorted(scopes_seen)}",
                                    details={"cohort": cname, "scopes_seen": sorted(scopes_seen)},
                                )
                            )
                        # Check bucket label vs contents
                        if clow in _FRESH_FULL_SCOPES and scopes_seen.intersection(_CACHE_SCOPES | _ADAPTIVE_SCOPES):
                            findings.append(
                                AuditFinding(
                                    check="vision_cohort",
                                    severity="error",
                                    location=f"{loc}.cohorts.{cname}",
                                    message=f"#790/#795 fresh/full cohort {cname!r} contains cache/adaptive runs: {sorted(scopes_seen)}",
                                    details={"cohort": cname, "scopes_seen": sorted(scopes_seen)},
                                )
                            )

            # 2b. List-formatted `cohorts` container check (e.g. bench_minicpmo_w75m5m_e2e.py Suite B/C receipts)
            if "cohorts" in node and isinstance(node["cohorts"], list):
                seen_cids: set[str] = set()
                for cidx, cval in enumerate(node["cohorts"]):
                    if not isinstance(cval, dict):
                        continue
                    checks += 1
                    cloc = f"{loc}.cohorts[{cidx}]"
                    cid = str(cval.get("cohort_id") or f"cohort_{cidx}")
                    if cid in seen_cids:
                        findings.append(
                            AuditFinding(
                                check="vision_cohort",
                                severity="error",
                                location=cloc,
                                message=f"#790/#795 duplicate cohort_id {cid!r} in list cohorts",
                            )
                        )
                    seen_cids.add(cid)
                    c_scope = str(cval.get("scope") or cval.get("frame_scope") or "").lower()
                    c_policy = str(cval.get("policy") or "").lower()
                    runs = cval.get("records") or cval.get("runs") or cval.get("items")
                    if isinstance(runs, list):
                        scopes_seen: set[str] = set()
                        policies_seen: set[str] = set()
                        for r in runs:
                            if not isinstance(r, dict):
                                continue
                            rs = str(r.get("scope") or r.get("frame_scope") or "").lower()
                            rp = str(r.get("policy") or "").lower()
                            if rs:
                                scopes_seen.add(rs)
                            if rp:
                                policies_seen.add(rp)
                            if c_scope in _FRESH_FULL_SCOPES:
                                r_cap = r.get("max_slice_nums")
                                if (
                                    r.get("cached") is True
                                    or r.get("is_fresh_full_detail") is False
                                    or (isinstance(r.get("slice_hits"), int) and r["slice_hits"] > 0)
                                    or (isinstance(r.get("slice_cache_hits"), int) and r["slice_cache_hits"] > 0)
                                ):
                                    findings.append(
                                        AuditFinding(
                                            check="vision_cohort",
                                            severity="error",
                                            location=cloc,
                                            message=f"#790/#795 fresh_full_detail cohort {cid!r} contains cached or non-fresh record",
                                        )
                                    )
                                if _is_int(r_cap) and r_cap < 9:
                                    findings.append(
                                        AuditFinding(
                                            check="vision_cohort",
                                            severity="error",
                                            location=cloc,
                                            message=f"#790/#795 fresh_full_detail cohort {cid!r} contains reduced cap={r_cap} (<9)",
                                        )
                                    )
                        if len(scopes_seen) > 1 or (c_scope and scopes_seen and scopes_seen != {c_scope}):
                            findings.append(
                                AuditFinding(
                                    check="vision_cohort",
                                    severity="error",
                                    location=cloc,
                                    message=f"#790/#795 list cohort {cid!r} mixes scopes {sorted(scopes_seen)} (declared {c_scope!r})",
                                )
                            )
                        if len(policies_seen) > 1 or (c_policy and policies_seen and policies_seen != {c_policy}):
                            findings.append(
                                AuditFinding(
                                    check="vision_cohort",
                                    severity="error",
                                    location=cloc,
                                    message=f"#790/#795 list cohort {cid!r} mixes policies {sorted(policies_seen)} (declared {c_policy!r})",
                                )
                            )

            # 3. Single run/record frame_scope consistency (adaptive / reduced / slice_cache != fresh_full_detail)
            scope_val = node.get("frame_scope") or node.get("cohort")
            if isinstance(scope_val, str) and scope_val.lower() in _FRESH_FULL_SCOPES:
                checks += 1
                is_adaptive = node.get("adaptive") is True
                is_cache_hit = node.get("slice_cache_hit") is True or node.get("cache_hit") is True
                eff_cap = node.get("effective_max_slice_nums")
                if not _is_int(eff_cap):
                    eff_cap = node.get("requested_max_slice_nums")
                if is_adaptive:
                    findings.append(
                        AuditFinding(
                            check="vision_cohort",
                            severity="error",
                            location=f"{loc}.frame_scope",
                            message=f"#790/#795 run labeled {scope_val!r} has adaptive=True",
                            details={"frame_scope": scope_val, "adaptive": True},
                        )
                    )
                if is_cache_hit:
                    findings.append(
                        AuditFinding(
                            check="vision_cohort",
                            severity="error",
                            location=f"{loc}.frame_scope",
                            message=f"#790/#795 run labeled {scope_val!r} has slice/cache hit=True",
                            details={"frame_scope": scope_val, "cache_hit": True},
                        )
                    )
                if _is_int(eff_cap) and eff_cap < 9 and "minicpmo" in (rel_path.lower() + loc.lower()):
                    findings.append(
                        AuditFinding(
                            check="vision_cohort",
                            severity="error",
                            location=f"{loc}.frame_scope",
                            message=f"#790/#795 MiniCPM-o run labeled {scope_val!r} has reduced slice cap={eff_cap} (<9)",
                            details={"frame_scope": scope_val, "cap": eff_cap},
                        )
                    )

            # 4. Stage-FPS separation & monotonic ordering check:
            #    committed_turn_done_fps <= raw_frame_e2e_fed_fps <= vit_only_fps (or image_encode_fps)
            vit_fps = _first_present_num(node, ("vit_only_fps", "vit_gpu_fps", "image_encode_fps", "new_image_encode_fps"))
            fed_fps = _first_present_num(node, ("raw_frame_e2e_fed_fps", "raw_frame_e2e_fps", "new_raw_frame_e2e_fps"))
            done_fps = _first_present_num(node, ("committed_turn_done_fps", "committed_turn_fps", "new_committed_turn_fps"))

            fps_present = [x for x in (vit_fps, fed_fps, done_fps) if x is not None]
            if len(fps_present) >= 2:
                checks += 1
                for k, v in fps_present:
                    if v <= 0:
                        findings.append(
                            AuditFinding(
                                check="vision_cohort",
                                severity="error",
                                location=f"{loc}.{k}",
                                message=f"#790/#795 non-positive FPS value: {k}={v}",
                                details={"key": k, "value": v},
                            )
                        )
                if fed_fps is not None and done_fps is not None:
                    # Committed turn includes decode after @@FED, so done_fps must not exceed fed_fps.
                    if done_fps[1] > fed_fps[1] * 1.02 + 1e-6:
                        findings.append(
                            AuditFinding(
                                check="vision_cohort",
                                severity="error",
                                location=loc,
                                message=(
                                    f"#790/#795 stage-FPS inversion: {done_fps[0]} ({done_fps[1]:.4f}) > "
                                    f"{fed_fps[0]} ({fed_fps[1]:.4f})"
                                ),
                                details={"done_fps": done_fps[1], "fed_fps": fed_fps[1]},
                            )
                        )
                if vit_fps is not None and fed_fps is not None:
                    # Raw-frame E2E includes encode/ViT + prefill/IPC, so fed_fps must not exceed vit/encode FPS.
                    if fed_fps[1] > vit_fps[1] * 1.02 + 1e-6:
                        findings.append(
                            AuditFinding(
                                check="vision_cohort",
                                severity="error",
                                location=loc,
                                message=(
                                    f"#790/#795 stage-FPS inversion: {fed_fps[0]} ({fed_fps[1]:.4f}) > "
                                    f"{vit_fps[0]} ({vit_fps[1]:.4f})"
                                ),
                                details={"fed_fps": fed_fps[1], "vit_fps": vit_fps[1]},
                            )
                        )

            # Reject conflated generic single `fps` key alongside vision cases when no separated FPS exists.
            if "fps" in node and _is_num(node["fps"]) and not fps_present and any(
                k in node for k in ("frame_scope", "vit_gpu_ms", "arrival_to_fed_ms", "arrival_to_done_ms")
            ):
                checks += 1
                findings.append(
                    AuditFinding(
                        check="vision_cohort",
                        severity="error",
                        location=f"{loc}.fps",
                        message="#790/#795 conflated generic 'fps' without separated stage FPS keys",
                        details={"fps": node["fps"]},
                    )
                )

            for k, v in node.items():
                _walk(v, f"{loc}.{k}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _walk(item, f"{loc}[{i}]")

    _walk(data, "$")
    return True, checks, findings


# ---------------------------------------------------------------------------
# #805 Coding-Agent Semantic Arithmetic & DSML Tool Separation (Safe AST Only)
# ---------------------------------------------------------------------------

# Exact bounded reference vectors for ShardAllocator / ShardPlanner arithmetic:
# (num_shards, vram_gib_per_shard, reserve_gib, max_slots_per_shard)
# Expected:
#   usable_gib = num_shards * (vram_gib_per_shard - reserve_gib)  (reserve PER shard!)
#   total_slots = num_shards * max_slots_per_shard
# Catches wrong precedence `num_shards * vram_gib_per_shard - reserve_gib` (188 != 168)
# AND constant hardcoding `return 168` (fails zero-reserve, 1-shard, and varying vectors).
SHARD_ALLOCATOR_REFERENCE_VECTORS: tuple[tuple[int, int, int, int], ...] = (
    (6, 32, 4, 16),   # canonical 6x B70 prompt spec -> usable=168 (wrong precedence=188), slots=96
    (6, 32, 0, 16),   # zero reserve -> usable=192
    (1, 32, 4, 16),   # one shard -> usable=28
    (4, 32, 4, 8),    # 4x B70 EP4 -> usable=112, slots=32
    (8, 24, 2, 12),   # 8 shards x 24 GiB -> usable=176, slots=96
    (3, 16, 4, 4),    # small capacity -> usable=36, slots=12
    (2, 48, 8, 10),   # 48 GiB cards -> usable=80, slots=20
    (6, 32, 32, 16),  # full reserve boundary -> usable=0
)

_ALLOCATOR_CLASS_NAMES = ("ShardAllocator", "ShardPlanner")
_USABLE_METHOD_NAMES = ("usable_gib", "usable_vram_gib", "total_usable_gib", "usable_capacity_gib")
_SLOTS_METHOD_NAMES = ("total_slots", "max_slots", "total_max_slots")
_PER_SHARD_METHOD_NAMES = ("usable_per_shard_gib", "per_shard_usable_gib")

_DANGEROUS_IMPORT_ROOTS = frozenset({
    "os", "sys", "subprocess", "builtins", "importlib", "shutil", "socket",
    "pathlib", "ctypes", "pickle", "marshal", "pty", "signal", "webbrowser",
    "urllib", "http", "ftplib", "tempfile", "glob", "inspect", "code", "runpy",
})
_DANGEROUS_CALL_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "open", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "dir", "breakpoint", "input", "type",
})
_SAFE_PURE_BUILTINS = frozenset({"max", "min", "abs", "int", "float", "round", "sum"})
_FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FULL_CODE_KEYS = ("content", "response_text", "full_content", "code", "generated_code")


_MAX_AST_NODES = 2000
_MAX_AST_EVAL_STEPS = 5000
_MAX_AST_ABS_NUM = 10**18


class _UnsafeAstError(Exception):
    """Raised when generated code contains disallowed/unsafe AST constructs or exceeds safety budgets."""


class _AstRuntimeError(Exception):
    """Raised on bounded runtime/contract failures inside safe AST (signature mismatch, ValueError, etc.)."""


@dataclass
class _EvalBudget:
    max_steps: int = _MAX_AST_EVAL_STEPS
    max_abs_num: float = float(_MAX_AST_ABS_NUM)
    steps: int = 0

    def tick(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise _UnsafeAstError(f"AST evaluation step budget exceeded (>{self.max_steps} steps)")

    def check_num(self, val: Any) -> Any:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            try:
                fval = float(val)
            except OverflowError as exc:
                raise _UnsafeAstError(f"numeric overflow: {exc}") from exc
            if not math.isfinite(fval) or abs(fval) > self.max_abs_num:
                raise _UnsafeAstError(f"numeric magnitude limit exceeded ({val!r})")
        return val


def extract_python_code_blocks(text: str) -> list[str]:
    """Extract fenced Python blocks (or raw Python text) without executing anything."""
    if not isinstance(text, str) or not text.strip():
        return []
    blocks = [m.group(1).strip() for m in _FENCED_PY_RE.finditer(text) if m.group(1).strip()]
    if blocks:
        return blocks
    stripped = text.strip()
    # Handle truncated fenced block (e.g. capped at finish_reason='length' before closing ```)
    m_open = re.search(r"```(?:python|py)?\s*\n(.*)\Z", stripped, re.DOTALL | re.IGNORECASE)
    if m_open and m_open.group(1).strip():
        return [m_open.group(1).strip()]
    if re.search(r"^\s*(?:class|def|from|import)\s+", stripped, re.MULTILINE):
        return [stripped]
    return []


def _scan_module_for_unsafe_nodes(tree: ast.AST) -> str | None:
    """Reject dangerous imports, dunder access, or host-execution calls anywhere in parsed module."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _DANGEROUS_IMPORT_ROOTS:
                    return f"disallowed import {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod in _DANGEROUS_IMPORT_ROOTS:
                return f"disallowed from-import {node.module!r}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _DANGEROUS_CALL_NAMES:
                return f"disallowed builtin call {node.func.id!r}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in _DANGEROUS_CALL_NAMES:
                return f"disallowed attribute call {node.func.attr!r}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr != "__init__":
                return f"disallowed dunder attribute {node.attr!r}"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id not in ("__init__",):
                return f"disallowed dunder name {node.id!r}"
    return None


def _eval_safe_expr(
    node: ast.AST,
    env: dict[str, Any],
    self_attrs: dict[str, Any],
    cls_attrs: dict[str, Any],
    methods: dict[str, ast.FunctionDef],
    depth: int = 0,
    budget: _EvalBudget | None = None,
) -> Any:
    """Pure-AST arithmetic evaluator. Zero exec/eval; strictly whitelisted nodes, depth & step budgets."""
    if budget is None:
        budget = _EvalBudget()
    budget.tick()
    if depth > 24:
        raise _UnsafeAstError("expression/call recursion depth limit exceeded")

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool, str)) or node.value is None:
            return budget.check_num(node.value)
        raise _UnsafeAstError(f"unsupported constant type {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in cls_attrs:
            return cls_attrs[node.id]
        raise _AstRuntimeError(f"unresolved identifier {node.id!r}")

    if isinstance(node, ast.Attribute):
        if node.attr.startswith("__"):
            raise _UnsafeAstError(f"disallowed dunder attribute {node.attr!r}")
        if isinstance(node.value, ast.Name):
            if node.value.id == "self":
                if node.attr in self_attrs:
                    return self_attrs[node.attr]
                if node.attr in cls_attrs:
                    return cls_attrs[node.attr]
                raise _AstRuntimeError(f"unresolved self.{node.attr}")
            if node.value.id in ("cls", *_ALLOCATOR_CLASS_NAMES) or node.value.id == cls_attrs.get("__class_name__"):
                if node.attr in cls_attrs:
                    return cls_attrs[node.attr]
                raise _AstRuntimeError(f"unresolved class attribute {node.value.id}.{node.attr}")
        raise _UnsafeAstError("attribute access outside self/cls is disallowed")

    if isinstance(node, ast.UnaryOp):
        val = _eval_safe_expr(node.operand, env, self_attrs, cls_attrs, methods, depth + 1, budget)
        try:
            if isinstance(node.op, ast.UAdd):
                return budget.check_num(+val)
            if isinstance(node.op, ast.USub):
                return budget.check_num(-val)
            if isinstance(node.op, ast.Not):
                return not val
        except (ValueError, TypeError, OverflowError, ArithmeticError) as exc:
            raise _AstRuntimeError(f"{type(exc).__name__}: {exc}") from exc
        raise _UnsafeAstError(f"unsupported unary op {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _eval_safe_expr(node.left, env, self_attrs, cls_attrs, methods, depth + 1, budget)
        right = _eval_safe_expr(node.right, env, self_attrs, cls_attrs, methods, depth + 1, budget)
        if not isinstance(left, (int, float)) or isinstance(left, bool):
            raise _AstRuntimeError(f"TypeError: non-numeric binary left operand ({type(left).__name__})")
        if not isinstance(right, (int, float)) or isinstance(right, bool):
            raise _AstRuntimeError(f"TypeError: non-numeric binary right operand ({type(right).__name__})")
        try:
            if isinstance(node.op, ast.Add):
                return budget.check_num(left + right)
            if isinstance(node.op, ast.Sub):
                return budget.check_num(left - right)
            if isinstance(node.op, ast.Mult):
                return budget.check_num(left * right)
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise _AstRuntimeError("ZeroDivisionError: division by zero")
                return budget.check_num(left / right)
            if isinstance(node.op, ast.FloorDiv):
                if right == 0:
                    raise _AstRuntimeError("ZeroDivisionError: floor division by zero")
                return budget.check_num(left // right)
            if isinstance(node.op, ast.Mod):
                if right == 0:
                    raise _AstRuntimeError("ZeroDivisionError: modulo by zero")
                return budget.check_num(left % right)
            if isinstance(node.op, ast.Pow):
                if abs(float(right)) > 16 or abs(float(left)) > 10000:
                    raise _UnsafeAstError("exponent out of bounded safe range")
                return budget.check_num(left ** right)
        except (ValueError, TypeError, ZeroDivisionError, OverflowError, ArithmeticError) as exc:
            raise _AstRuntimeError(f"{type(exc).__name__}: {exc}") from exc
        raise _UnsafeAstError(f"unsupported binary op {type(node.op).__name__}")

    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            res: Any = True
            for val_node in node.values:
                res = _eval_safe_expr(val_node, env, self_attrs, cls_attrs, methods, depth + 1, budget)
                if not res:
                    return res
            return res
        if isinstance(node.op, ast.Or):
            res = False
            for val_node in node.values:
                res = _eval_safe_expr(val_node, env, self_attrs, cls_attrs, methods, depth + 1, budget)
                if res:
                    return res
            return res
        raise _UnsafeAstError(f"unsupported bool op {type(node.op).__name__}")

    if isinstance(node, ast.Compare):
        left = _eval_safe_expr(node.left, env, self_attrs, cls_attrs, methods, depth + 1, budget)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_safe_expr(comp, env, self_attrs, cls_attrs, methods, depth + 1, budget)
            try:
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                else:
                    raise _UnsafeAstError(f"unsupported comparison {type(op).__name__}")
            except TypeError as exc:
                raise _AstRuntimeError(f"TypeError: {exc}") from exc
            if not ok:
                return False
            left = right
        return True

    if isinstance(node, ast.IfExp):
        cond = _eval_safe_expr(node.test, env, self_attrs, cls_attrs, methods, depth + 1, budget)
        branch = node.body if cond else node.orelse
        return _eval_safe_expr(branch, env, self_attrs, cls_attrs, methods, depth + 1, budget)

    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_eval_safe_expr(el, env, self_attrs, cls_attrs, methods, depth + 1, budget) for el in node.elts)

    if isinstance(node, ast.Call):
        if node.keywords and not (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"):
            raise _UnsafeAstError("keyword args on builtin calls disallowed")
        args = [_eval_safe_expr(a, env, self_attrs, cls_attrs, methods, depth + 1, budget) for a in node.args]
        if isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname not in _SAFE_PURE_BUILTINS:
                raise _UnsafeAstError(f"disallowed call {fname!r}")
            try:
                if fname == "max":
                    if not args:
                        raise _AstRuntimeError("TypeError: max() expected at least 1 argument")
                    return budget.check_num(max(*args) if len(args) > 1 else max(args[0]))
                if fname == "min":
                    if not args:
                        raise _AstRuntimeError("TypeError: min() expected at least 1 argument")
                    return budget.check_num(min(*args) if len(args) > 1 else min(args[0]))
                if fname == "abs" and len(args) == 1:
                    return budget.check_num(abs(args[0]))
                if fname == "int" and len(args) == 1:
                    if isinstance(args[0], str) and len(args[0]) > 64:
                        raise _UnsafeAstError("int() string operand exceeds bounded length")
                    return budget.check_num(int(args[0]))
                if fname == "float" and len(args) == 1:
                    if isinstance(args[0], str) and len(args[0]) > 64:
                        raise _UnsafeAstError("float() string operand exceeds bounded length")
                    return budget.check_num(float(args[0]))
                if fname == "round" and 1 <= len(args) <= 2:
                    return budget.check_num(round(*args))
                if fname == "sum" and len(args) == 1:
                    return budget.check_num(sum(args[0]))
            except (ValueError, TypeError, ZeroDivisionError, OverflowError, ArithmeticError) as exc:
                raise _AstRuntimeError(f"{type(exc).__name__}: {exc}") from exc
            raise _AstRuntimeError(f"TypeError: unsupported arity for {fname!r}")
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
            mname = node.func.attr
            if mname not in methods:
                raise _AstRuntimeError(f"AttributeError: unknown self method {mname!r}")
            kwargs = {
                kw.arg: _eval_safe_expr(kw.value, env, self_attrs, cls_attrs, methods, depth + 1, budget)
                for kw in node.keywords
                if kw.arg is not None
            }
            return _eval_safe_method(methods[mname], args, kwargs, self_attrs, cls_attrs, methods, depth + 1, budget=budget)
        raise _UnsafeAstError("disallowed call target")

    raise _UnsafeAstError(f"disallowed AST expression {type(node).__name__}")


def _bind_func_params(
    func: ast.FunctionDef,
    pos_args: list[Any],
    kw_args: dict[str, Any],
    cls_attrs: dict[str, Any],
    methods: dict[str, ast.FunctionDef],
    depth: int,
    budget: _EvalBudget | None = None,
) -> dict[str, Any]:
    """Strict Python signature binding: rejects unexpected positional or keyword arguments (#805 comment #2)."""
    arg_defs = list(func.args.args)
    if arg_defs and arg_defs[0].arg in ("self", "cls"):
        arg_defs = arg_defs[1:]
    defaults = list(func.args.defaults)
    n_req = len(arg_defs) - len(defaults)
    if len(pos_args) > len(arg_defs) and func.args.vararg is None:
        raise _AstRuntimeError(
            f"TypeError: {func.name}() takes at most {len(arg_defs)} positional argument(s) but {len(pos_args)} were given"
        )
    allowed_kw_names = {a.arg for a in arg_defs} | {a.arg for a in func.args.kwonlyargs}
    if func.args.kwarg is None:
        for k in kw_args:
            if k not in allowed_kw_names:
                raise _AstRuntimeError(f"TypeError: {func.name}() got an unexpected keyword argument {k!r}")
    local_env: dict[str, Any] = {}
    for i, a in enumerate(arg_defs):
        if i < len(pos_args):
            if a.arg in kw_args:
                raise _AstRuntimeError(f"TypeError: {func.name}() got multiple values for argument {a.arg!r}")
            local_env[a.arg] = pos_args[i]
        elif a.arg in kw_args:
            local_env[a.arg] = kw_args[a.arg]
        elif i >= n_req:
            d_node = defaults[i - n_req]
            local_env[a.arg] = _eval_safe_expr(d_node, local_env, {}, cls_attrs, methods, depth + 1, budget)
        else:
            raise _AstRuntimeError(f"TypeError: {func.name}() missing required argument {a.arg!r}")
    # Keyword-only arguments (required or defaulted)
    for kw_a, kw_d in zip(func.args.kwonlyargs, func.args.kw_defaults):
        if kw_a.arg in kw_args:
            local_env[kw_a.arg] = kw_args[kw_a.arg]
        elif kw_d is not None:
            local_env[kw_a.arg] = _eval_safe_expr(kw_d, local_env, {}, cls_attrs, methods, depth + 1, budget)
        else:
            raise _AstRuntimeError(f"TypeError: {func.name}() missing required keyword-only argument {kw_a.arg!r}")
    return local_env


def _eval_safe_stmts(
    stmts: list[ast.stmt],
    local_env: dict[str, Any],
    self_attrs: dict[str, Any],
    cls_attrs: dict[str, Any],
    methods: dict[str, ast.FunctionDef],
    depth: int,
    *,
    allow_self_assign: bool = False,
    budget: _EvalBudget | None = None,
) -> tuple[bool, Any]:
    if budget is None:
        budget = _EvalBudget()
    for stmt in stmts:
        budget.tick()
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr):
            # Allow string docstrings or super().__init__(...) in __init__
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            if (
                allow_self_assign
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "__init__"
                and isinstance(stmt.value.func.value, ast.Call)
                and isinstance(stmt.value.func.value.func, ast.Name)
                and stmt.value.func.value.func.id == "super"
                and "__super_init__" in methods
            ):
                s_args = [_eval_safe_expr(a, local_env, self_attrs, cls_attrs, methods, depth + 1, budget) for a in stmt.value.args]
                s_kw = {
                    kw.arg: _eval_safe_expr(kw.value, local_env, self_attrs, cls_attrs, methods, depth + 1, budget)
                    for kw in stmt.value.keywords
                    if kw.arg is not None
                }
                _eval_safe_method(
                    methods["__super_init__"],
                    s_args,
                    s_kw,
                    self_attrs,
                    cls_attrs,
                    methods,
                    depth + 1,
                    allow_self_assign=True,
                    budget=budget,
                )
                continue
            raise _UnsafeAstError("disallowed bare expression statement")
        if isinstance(stmt, ast.Return):
            val = None if stmt.value is None else _eval_safe_expr(stmt.value, local_env, self_attrs, cls_attrs, methods, depth + 1, budget)
            return True, val
        if isinstance(stmt, ast.Assign):
            val = _eval_safe_expr(stmt.value, local_env, self_attrs, cls_attrs, methods, depth + 1, budget)
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    local_env[tgt.id] = val
                elif allow_self_assign and isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                    if tgt.attr.startswith("__"):
                        raise _UnsafeAstError(f"disallowed dunder attr assign {tgt.attr!r}")
                    self_attrs[tgt.attr] = val
                else:
                    raise _UnsafeAstError("disallowed assignment target")
            continue
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is None:
                continue
            val = _eval_safe_expr(stmt.value, local_env, self_attrs, cls_attrs, methods, depth + 1, budget)
            tgt = stmt.target
            if isinstance(tgt, ast.Name):
                local_env[tgt.id] = val
            elif allow_self_assign and isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                if tgt.attr.startswith("__"):
                    raise _UnsafeAstError(f"disallowed dunder attr assign {tgt.attr!r}")
                self_attrs[tgt.attr] = val
            else:
                raise _UnsafeAstError("disallowed annotated assignment target")
            continue
        if isinstance(stmt, ast.If):
            cond = _eval_safe_expr(stmt.test, local_env, self_attrs, cls_attrs, methods, depth + 1, budget)
            branch = stmt.body if cond else stmt.orelse
            returned, val = _eval_safe_stmts(
                branch, local_env, self_attrs, cls_attrs, methods, depth + 1, allow_self_assign=allow_self_assign, budget=budget
            )
            if returned:
                return True, val
            continue
        raise _UnsafeAstError(f"disallowed statement {type(stmt).__name__}")
    return False, None


def _eval_safe_method(
    func: ast.FunctionDef,
    pos_args: list[Any],
    kw_args: dict[str, Any],
    self_attrs: dict[str, Any],
    cls_attrs: dict[str, Any],
    methods: dict[str, ast.FunctionDef],
    depth: int = 0,
    *,
    allow_self_assign: bool = False,
    budget: _EvalBudget | None = None,
) -> Any:
    if budget is None:
        budget = _EvalBudget()
    budget.tick()
    if depth > 24:
        raise _UnsafeAstError("method recursion depth limit exceeded")
    local_env = _bind_func_params(func, pos_args, kw_args, cls_attrs, methods, depth, budget)
    returned, val = _eval_safe_stmts(
        func.body,
        local_env,
        self_attrs,
        cls_attrs,
        methods,
        depth + 1,
        allow_self_assign=allow_self_assign,
        budget=budget,
    )
    return val if returned else None


def _func_declared_param_names(func: ast.FunctionDef) -> set[str]:
    arg_defs = list(func.args.args)
    if arg_defs and arg_defs[0].arg in ("self", "cls"):
        arg_defs = arg_defs[1:]
    return {a.arg for a in arg_defs} | {a.arg for a in func.args.kwonlyargs}


def evaluate_coding_agent_python_ast(
    source_text: str,
    target_classes: tuple[str, ...] = _ALLOCATOR_CLASS_NAMES,
    required_methods: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Safely evaluate ShardAllocator / ShardPlanner arithmetic via pure AST (zero exec/eval).

    #805 comment #2 guarantees:
      - Zero pre-seeding of `self_attrs` before `__init__` (must initialize state via constructor!).
      - Strict constructor & method signature binding (unexpected/missing kwargs fail cleanly).
      - Bounded AST node count (`<= 2000`), evaluation steps (`<= 5000`), and numeric magnitude.
      - Runtime conversion/math errors (`ValueError`, `TypeError`, `ZeroDivisionError`, etc.)
        return structured `FAIL` rather than unhandled exceptions.

    Returns a structured verdict dict:
      - status: "PASS" | "FAIL" | "UNSAFE_AST" | "SYNTAX_ERROR" | "MISSING_TARGET"
      - class_name, method_name, vectors_checked, vectors_passed, failures, diagnosis
    """
    blocks = extract_python_code_blocks(source_text)
    if not blocks:
        return {
            "status": "MISSING_TARGET",
            "class_name": None,
            "method_name": None,
            "vectors_checked": 0,
            "vectors_passed": 0,
            "failures": [],
            "diagnosis": "no Python code block found",
        }

    # Combine candidate blocks in order; parse each strictly via ast.parse with node-count cap.
    classes_by_name: dict[str, ast.ClassDef] = {}
    parse_errors: list[str] = []
    total_nodes = 0
    for blk in blocks:
        try:
            tree = ast.parse(blk)
        except SyntaxError as exc:
            parse_errors.append(f"SyntaxError line {exc.lineno}: {exc.msg}")
            continue
        total_nodes += sum(1 for _ in ast.walk(tree))
        if total_nodes > _MAX_AST_NODES:
            return {
                "status": "UNSAFE_AST",
                "class_name": None,
                "method_name": None,
                "vectors_checked": 0,
                "vectors_passed": 0,
                "failures": [],
                "diagnosis": f"AST node budget exceeded ({total_nodes} > {_MAX_AST_NODES})",
            }
        unsafe_reason = _scan_module_for_unsafe_nodes(tree)
        if unsafe_reason is not None:
            return {
                "status": "UNSAFE_AST",
                "class_name": None,
                "method_name": None,
                "vectors_checked": 0,
                "vectors_passed": 0,
                "failures": [],
                "diagnosis": unsafe_reason,
            }
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                classes_by_name[stmt.name] = stmt

    if not classes_by_name and parse_errors:
        return {
            "status": "SYNTAX_ERROR",
            "class_name": None,
            "method_name": None,
            "vectors_checked": 0,
            "vectors_passed": 0,
            "failures": [],
            "diagnosis": "; ".join(parse_errors),
        }

    target_cls: ast.ClassDef | None = None
    for cname in target_classes:
        if cname in classes_by_name:
            target_cls = classes_by_name[cname]
            break
    if target_cls is None:
        return {
            "status": "MISSING_TARGET",
            "class_name": None,
            "method_name": None,
            "vectors_checked": 0,
            "vectors_passed": 0,
            "failures": [],
            "diagnosis": f"none of {list(target_classes)} found in parsed AST",
        }

    # Resolve single-level inheritance inside the snippet (e.g. class ShardPlanner(ShardAllocator): ...)
    chain: list[ast.ClassDef] = []
    for base in target_cls.bases:
        if isinstance(base, ast.Name) and base.id in classes_by_name:
            chain.append(classes_by_name[base.id])
    chain.append(target_cls)

    budget = _EvalBudget()
    cls_attrs: dict[str, Any] = {"__class_name__": target_cls.name}
    methods: dict[str, ast.FunctionDef] = {}
    try:
        for cdef in chain:
            for stmt in cdef.body:
                if isinstance(stmt, ast.FunctionDef):
                    if stmt.name == "__init__" and "__init__" in methods:
                        methods["__super_init__"] = methods["__init__"]
                    methods[stmt.name] = stmt
                elif isinstance(stmt, ast.Assign):
                    val = _eval_safe_expr(stmt.value, {}, {}, cls_attrs, methods, budget=budget)
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            cls_attrs[tgt.id] = val
                elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None and isinstance(stmt.target, ast.Name):
                    cls_attrs[stmt.target.id] = _eval_safe_expr(stmt.value, {}, {}, cls_attrs, methods, budget=budget)
    except _UnsafeAstError as exc:
        return {
            "status": "UNSAFE_AST",
            "class_name": target_cls.name,
            "method_name": None,
            "vectors_checked": 0,
            "vectors_passed": 0,
            "failures": [],
            "diagnosis": str(exc),
        }
    except _AstRuntimeError as exc:
        return {
            "status": "FAIL",
            "class_name": target_cls.name,
            "method_name": None,
            "vectors_checked": 0,
            "vectors_passed": 0,
            "failures": [{"method": "<class_body>", "error": str(exc)}],
            "diagnosis": str(exc),
        }

    if required_methods:
        missing_req = [m for m in required_methods if m not in methods]
        if missing_req:
            return {
                "status": "MISSING_TARGET",
                "class_name": target_cls.name,
                "method_name": None,
                "vectors_checked": 0,
                "vectors_passed": 0,
                "failures": [],
                "diagnosis": f"{target_cls.name} missing required method(s): {missing_req} (found: {sorted(methods)})",
            }

    usable_name = next((m for m in _USABLE_METHOD_NAMES if m in methods), None)
    if usable_name is None:
        return {
            "status": "MISSING_TARGET",
            "class_name": target_cls.name,
            "method_name": None,
            "vectors_checked": 0,
            "vectors_passed": 0,
            "failures": [],
            "diagnosis": f"{target_cls.name} missing usable_gib() method (found methods: {sorted(methods)})",
        }

    slots_name = next((m for m in _SLOTS_METHOD_NAMES if m in methods), None)
    per_shard_name = next((m for m in _PER_SHARD_METHOD_NAMES if m in methods), None)

    vectors_checked = 0
    vectors_passed = 0
    failures: list[dict[str, Any]] = []
    precedence_bug_hits = 0
    hardcoded_168_hits = 0

    for num_shards, vram_per_shard, reserve_gib, max_slots in SHARD_ALLOCATOR_REFERENCE_VECTORS:
        expected_usable = num_shards * (vram_per_shard - reserve_gib)
        wrong_prec = num_shards * vram_per_shard - reserve_gib
        all_inputs = {
            "num_shards": num_shards,
            "vram_gib_per_shard": vram_per_shard,
            "reserve_gib": reserve_gib,
            "max_slots_per_shard": max_slots,
        }
        # NEVER pre-seed self_attrs before __init__ (#805 comment #2)!
        self_attrs: dict[str, Any] = {}
        try:
            if "__init__" in methods:
                init_fn = methods["__init__"]
                init_params = _func_declared_param_names(init_fn)
                init_kw = {
                    "num_shards": num_shards,
                    "vram_gib_per_shard": vram_per_shard,
                    "reserve_gib": reserve_gib,
                }
                if slots_name is not None or "max_slots_per_shard" in init_params:
                    init_kw["max_slots_per_shard"] = max_slots
                _eval_safe_method(
                    init_fn, [], init_kw, self_attrs, cls_attrs, methods, allow_self_assign=True, budget=budget
                )

            def _call_target_method(mname: str) -> Any:
                mfn = methods[mname]
                if "__init__" in methods:
                    # Instance already initialized: pass no args unless method declares explicit params.
                    mparams = _func_declared_param_names(mfn)
                    m_kw = {k: v for k, v in all_inputs.items() if k in mparams} if mparams else {}
                else:
                    # Stateless class without __init__: method must accept required inputs or rely on class attrs.
                    mparams = _func_declared_param_names(mfn)
                    m_kw = {k: v for k, v in all_inputs.items() if k in mparams} if mparams else {}
                return _eval_safe_method(mfn, [], m_kw, self_attrs, cls_attrs, methods, budget=budget)

            actual = _call_target_method(usable_name)
        except _UnsafeAstError as exc:
            return {
                "status": "UNSAFE_AST",
                "class_name": target_cls.name,
                "method_name": usable_name,
                "vectors_checked": vectors_checked,
                "vectors_passed": vectors_passed,
                "failures": failures,
                "diagnosis": str(exc),
            }
        except _AstRuntimeError as exc:
            vectors_checked += 1
            failures.append({
                "method": usable_name,
                "inputs": all_inputs,
                "expected": expected_usable,
                "actual": None,
                "error": str(exc),
            })
            return {
                "status": "FAIL",
                "class_name": target_cls.name,
                "method_name": usable_name,
                "vectors_checked": vectors_checked,
                "vectors_passed": vectors_passed,
                "failures": failures,
                "diagnosis": str(exc),
            }

        vectors_checked += 1
        if _is_num(actual) and abs(float(actual) - float(expected_usable)) <= 1e-6:
            vectors_passed += 1
        else:
            if _is_num(actual) and abs(float(actual) - float(wrong_prec)) <= 1e-6 and wrong_prec != expected_usable:
                precedence_bug_hits += 1
            if _is_num(actual) and abs(float(actual) - 168.0) <= 1e-6 and expected_usable != 168:
                hardcoded_168_hits += 1
            failures.append({
                "method": usable_name,
                "inputs": all_inputs,
                "expected": expected_usable,
                "actual": actual,
            })

        if slots_name is not None:
            expected_slots = num_shards * max_slots
            try:
                actual_slots = _call_target_method(slots_name)
            except _UnsafeAstError as exc:
                return {
                    "status": "UNSAFE_AST",
                    "class_name": target_cls.name,
                    "method_name": slots_name,
                    "vectors_checked": vectors_checked,
                    "vectors_passed": vectors_passed,
                    "failures": failures,
                    "diagnosis": str(exc),
                }
            except _AstRuntimeError as exc:
                vectors_checked += 1
                failures.append({
                    "method": slots_name,
                    "inputs": all_inputs,
                    "expected": expected_slots,
                    "actual": None,
                    "error": str(exc),
                })
                return {
                    "status": "FAIL",
                    "class_name": target_cls.name,
                    "method_name": slots_name,
                    "vectors_checked": vectors_checked,
                    "vectors_passed": vectors_passed,
                    "failures": failures,
                    "diagnosis": str(exc),
                }
            vectors_checked += 1
            if _is_num(actual_slots) and abs(float(actual_slots) - float(expected_slots)) <= 1e-6:
                vectors_passed += 1
            else:
                failures.append({
                    "method": slots_name,
                    "inputs": all_inputs,
                    "expected": expected_slots,
                    "actual": actual_slots,
                })

        if per_shard_name is not None:
            expected_ps = vram_per_shard - reserve_gib
            try:
                actual_ps = _call_target_method(per_shard_name)
            except _UnsafeAstError as exc:
                return {
                    "status": "UNSAFE_AST",
                    "class_name": target_cls.name,
                    "method_name": per_shard_name,
                    "vectors_checked": vectors_checked,
                    "vectors_passed": vectors_passed,
                    "failures": failures,
                    "diagnosis": str(exc),
                }
            except _AstRuntimeError as exc:
                vectors_checked += 1
                failures.append({
                    "method": per_shard_name,
                    "inputs": all_inputs,
                    "expected": expected_ps,
                    "actual": None,
                    "error": str(exc),
                })
                return {
                    "status": "FAIL",
                    "class_name": target_cls.name,
                    "method_name": per_shard_name,
                    "vectors_checked": vectors_checked,
                    "vectors_passed": vectors_passed,
                    "failures": failures,
                    "diagnosis": str(exc),
                }
            vectors_checked += 1
            if _is_num(actual_ps) and abs(float(actual_ps) - float(expected_ps)) <= 1e-6:
                vectors_passed += 1
            else:
                failures.append({
                    "method": per_shard_name,
                    "inputs": all_inputs,
                    "expected": expected_ps,
                    "actual": actual_ps,
                })

    diagnosis = "all bounded reference vectors passed"
    if failures:
        if precedence_bug_hits >= 2:
            diagnosis = (
                "wrong operator precedence: computed num_shards * vram_gib_per_shard - reserve_gib "
                "instead of num_shards * (vram_gib_per_shard - reserve_gib)"
            )
        elif hardcoded_168_hits >= 2:
            diagnosis = "constant hardcoding detected (returned 168 regardless of shard/vram/reserve inputs)"
        else:
            diagnosis = f"{len(failures)}/{vectors_checked} reference vector(s) failed"

    return {
        "status": "PASS" if not failures else "FAIL",
        "class_name": target_cls.name,
        "method_name": usable_name,
        "vectors_checked": vectors_checked,
        "vectors_passed": vectors_passed,
        "failures": failures,
        "diagnosis": diagnosis,
    }


def _caveat_discloses_turn_failure(caveat: str, turn_num: int) -> bool:
    """Return True if a block-level quality_caveat explicitly discloses a semantic miss for turn_num."""
    if not isinstance(caveat, str) or not caveat.strip():
        return False
    low = caveat.lower()
    turn_re = re.compile(rf"\b(?:turn\s*{turn_num}|t{turn_num})\b", re.IGNORECASE)
    if not turn_re.search(caveat):
        return False
    return any(tok in low for tok in ("instead of", "wrong", "incorrect", "fail", "bug", "188", "missed", "semantic"))


def _is_coding_agent_block(node: dict[str, Any]) -> bool:
    turns = node.get("turns")
    if not (isinstance(turns, list) and turns and all(isinstance(t, dict) for t in turns)):
        return False
    if isinstance(node.get("tool_dialect"), str) and node["tool_dialect"].strip():
        return True
    for t in turns:
        lbl = str(t.get("label") or "").lower()
        if any(tok in lbl for tok in ("code", "edit", "tool")):
            return True
        if t.get("tool_name") is not None or t.get("expected_tool") is not None:
            return True
        for k in (*_FULL_CODE_KEYS, "content_preview"):
            v = t.get(k)
            if isinstance(v, str) and any(cls in v for cls in _ALLOCATOR_CLASS_NAMES):
                return True
    return False


def _verify_dsml_tool_turn(
    turn: dict[str, Any],
    tloc: str,
    findings: list[AuditFinding],
) -> tuple[int, str, dict[str, Any]]:
    """Independent DSML tool-call verification gate separating CONTRACT_PASS vs SHAPE_PASS_UNVERIFIED_CONTRACT (#805 comment #2)."""
    checks = 1
    finish_reason = turn.get("finish_reason")
    tool_name = turn.get("tool_name")
    tool_args = turn.get("tool_args")
    issues: list[str] = []

    if finish_reason != "tool_calls":
        issues.append(f"finish_reason={finish_reason!r} (expected 'tool_calls')")
    if not isinstance(tool_name, str) or not tool_name.strip():
        issues.append(f"missing/empty tool_name ({tool_name!r})")
    if not isinstance(tool_args, dict) or not tool_args:
        issues.append(f"missing/non-dict tool_args ({type(tool_args).__name__})")

    # Check explicit expected tool contract when provided in fixture/future receipt
    exp_tool = turn.get("expected_tool")
    exp_name = turn.get("expected_tool_name")
    exp_args = turn.get("expected_tool_args")
    if isinstance(exp_tool, dict):
        if exp_name is None and isinstance(exp_tool.get("name"), str):
            exp_name = exp_tool["name"]
        if exp_args is None and isinstance(exp_tool.get("args"), dict):
            exp_args = exp_tool["args"]
    has_explicit_contract = isinstance(exp_name, str) and bool(exp_name) and isinstance(exp_args, dict)
    if isinstance(exp_name, str) and exp_name:
        checks += 1
        if tool_name != exp_name:
            issues.append(f"tool_name={tool_name!r} != expected {exp_name!r}")
    if isinstance(exp_args, dict):
        checks += 1
        if not isinstance(tool_args, dict) or tool_args != exp_args:
            issues.append(f"tool_args={tool_args!r} != expected {exp_args!r}")
    elif tool_name == "create_ticket" and isinstance(tool_args, dict):
        checks += 1
        for req_k in ("service", "priority", "summary"):
            val = tool_args.get(req_k)
            if not isinstance(val, str) or not val.strip():
                issues.append(f"create_ticket missing non-empty string arg {req_k!r}")

    if issues:
        status = "FAIL"
    elif has_explicit_contract:
        status = "CONTRACT_PASS"
    else:
        status = "SHAPE_PASS_UNVERIFIED_CONTRACT"

    asserted_pass = turn.get("tool_pass") is True or turn.get("pass") is True
    if issues and asserted_pass:
        findings.append(
            AuditFinding(
                check="semantic_quality",
                severity="error",
                location=tloc,
                message=f"#805 DSML tool gate failed while turn asserted pass: {'; '.join(issues)}",
                details={"tool_name": tool_name, "tool_args": tool_args, "finish_reason": finish_reason, "issues": issues},
            )
        )
    return checks, status, {
        "tool_name": tool_name,
        "finish_reason": finish_reason,
        "status": status,
        "contract_verified": has_explicit_contract and not issues,
        "issues": issues,
    }


def check_coding_agent_semantics(rel_path: str, data: Any) -> tuple[bool, int, list[AuditFinding], list[dict[str, Any]]]:
    """Enforce #805 separation of protocol/marker pass, AST semantic correctness, and DSML tool gate."""
    checked = False
    checks = 0
    findings: list[AuditFinding] = []
    reports: list[dict[str, Any]] = []

    def _walk(node: Any, loc: str) -> None:
        nonlocal checked, checks
        if isinstance(node, dict):
            if _is_coding_agent_block(node):
                checked = True
                turns = node["turns"]
                caveat = str(node.get("quality_caveat") or "")
                protocol_passes = sum(1 for t in turns if _extract_req_passed(t) is True)
                finish_reasons = [t.get("finish_reason") for t in turns]
                turn_verdicts: list[dict[str, Any]] = []
                tool_verdicts: list[dict[str, Any]] = []

                # Future native receipt retention metadata check (#805)
                missing_retention: list[str] = []
                if not isinstance(node.get("model"), str) or not str(node.get("model")).strip():
                    missing_retention.append("model")
                if not any(isinstance(node.get(k), str) and str(node.get(k)).strip() for k in ("spec", "draft", "draft_model")):
                    missing_retention.append("spec/draft")

                for idx, t in enumerate(turns):
                    tloc = f"{loc}.turns[{idx}]"
                    tnum = int(t["turn"]) if _is_int(t.get("turn")) else idx + 1
                    lbl = str(t.get("label") or f"turn_{tnum}")
                    fr = t.get("finish_reason")
                    is_tool_turn = (
                        fr == "tool_calls"
                        or t.get("tool_name") is not None
                        or t.get("expected_tool") is not None
                        or t.get("expected_tool_name") is not None
                        or "tool" in lbl.lower()
                    )

                    # Validate optional future-receipt token_ids / response_bytes fields when present
                    if "token_ids" in t and t["token_ids"] is not None:
                        checks += 1
                        tids = t["token_ids"]
                        ct = _extract_req_completion_tokens(t)
                        if not (isinstance(tids, list) and all(_is_int(x) for x in tids)):
                            findings.append(
                                AuditFinding(
                                    check="semantic_quality",
                                    severity="error",
                                    location=f"{tloc}.token_ids",
                                    message="#805 token_ids must be a list of integers when present",
                                )
                            )
                        elif ct is not None and len(tids) != ct:
                            findings.append(
                                AuditFinding(
                                    check="semantic_quality",
                                    severity="error",
                                    location=f"{tloc}.token_ids",
                                    message=f"#805 len(token_ids)={len(tids)} != completion_tokens={ct}",
                                )
                            )
                    if "response_bytes" in t and t["response_bytes"] is not None:
                        checks += 1
                        rb = t["response_bytes"]
                        if not _is_int(rb) or int(rb) < 0:
                            findings.append(
                                AuditFinding(
                                    check="semantic_quality",
                                    severity="error",
                                    location=f"{tloc}.response_bytes",
                                    message=f"#805 invalid response_bytes={rb!r}",
                                )
                            )

                    if is_tool_turn:
                        tc, t_status, t_info = _verify_dsml_tool_turn(t, tloc, findings)
                        checks += tc
                        tool_verdicts.append({"turn": tnum, "label": lbl, **t_info})
                        turn_verdicts.append({"turn": tnum, "label": lbl, "kind": "dsml_tool", "status": t_status, "finish_reason": fr})
                        continue

                    # Code/edit turn: locate full generated code if retained, else preview-only
                    full_code_key = next((k for k in _FULL_CODE_KEYS if isinstance(t.get(k), str) and t[k].strip()), None)
                    preview_text = t.get("content_preview") if isinstance(t.get("content_preview"), str) else ""
                    checks += 1

                    if full_code_key is not None:
                        exp_cls_raw = t.get("expected_class")
                        if isinstance(exp_cls_raw, str) and exp_cls_raw.strip():
                            t_classes: tuple[str, ...] = (exp_cls_raw.strip(),)
                        elif isinstance(exp_cls_raw, list) and all(isinstance(x, str) and x.strip() for x in exp_cls_raw) and exp_cls_raw:
                            t_classes = tuple(x.strip() for x in exp_cls_raw)
                        else:
                            t_classes = _ALLOCATOR_CLASS_NAMES
                        req_m_raw = t.get("required_methods")
                        req_methods: tuple[str, ...] | None = (
                            tuple(x.strip() for x in req_m_raw)
                            if isinstance(req_m_raw, list) and req_m_raw and all(isinstance(x, str) and x.strip() for x in req_m_raw)
                            else None
                        )
                        ast_res = evaluate_coding_agent_python_ast(
                            t[full_code_key], target_classes=t_classes, required_methods=req_methods
                        )
                        sem_status = ast_res["status"]
                        if fr == "length" and sem_status in ("SYNTAX_ERROR", "MISSING_TARGET"):
                            sem_status = "CAPPED"
                        turn_verdicts.append({
                            "turn": tnum,
                            "label": lbl,
                            "kind": "code",
                            "status": sem_status,
                            "finish_reason": fr,
                            "source_field": full_code_key,
                            "ast": ast_res,
                        })
                        claimed_sem = t.get("semantic_pass")
                        if claimed_sem is True and sem_status != "PASS":
                            findings.append(
                                AuditFinding(
                                    check="semantic_quality",
                                    severity="error",
                                    location=f"{tloc}.semantic_pass",
                                    message=f"#805 turn asserted semantic_pass=True but AST verdict is {sem_status} ({ast_res['diagnosis']})",
                                    details={"ast": ast_res, "finish_reason": fr},
                                )
                            )
                        elif claimed_sem is False and sem_status == "PASS":
                            findings.append(
                                AuditFinding(
                                    check="semantic_quality",
                                    severity="error",
                                    location=f"{tloc}.semantic_pass",
                                    message="#805 turn asserted semantic_pass=False but AST verdict is PASS",
                                    details={"ast": ast_res},
                                )
                            )
                        elif sem_status in ("FAIL", "UNSAFE_AST") and claimed_sem is not False and not _caveat_discloses_turn_failure(caveat, tnum):
                            if _extract_req_passed(t) is True:
                                findings.append(
                                    AuditFinding(
                                        check="semantic_quality",
                                        severity="error",
                                        location=tloc,
                                        message=(
                                            f"#805 false-positive quality grade: turn asserted pass=True on full code "
                                            f"that failed AST semantic check ({sem_status}: {ast_res['diagnosis']})"
                                        ),
                                        details={"ast": ast_res, "finish_reason": fr},
                                    )
                                )
                    else:
                        # Historical preview-only record: NEVER silently mark semantic PASS from preview alone!
                        if _caveat_discloses_turn_failure(caveat, tnum):
                            sem_status = "DISCLOSED_FAIL"
                            findings.append(
                                AuditFinding(
                                    check="semantic_quality",
                                    severity="warning",
                                    location=f"{tloc}",
                                    message=(
                                        f"#805 historical turn T{tnum} has explicitly disclosed semantic failure in "
                                        f"quality_caveat (protocol pass preserved; NOT a clean quality pass)"
                                    ),
                                    details={"quality_caveat": _redact_snippet(caveat, 200)},
                                )
                            )
                        elif fr == "length":
                            sem_status = "CAPPED"
                        else:
                            sem_status = "UNVERIFIED_PREVIEW"

                        turn_verdicts.append({
                            "turn": tnum,
                            "label": lbl,
                            "kind": "code",
                            "status": sem_status,
                            "finish_reason": fr,
                            "source_field": "content_preview" if preview_text else None,
                        })
                        if t.get("semantic_pass") is True:
                            findings.append(
                                AuditFinding(
                                    check="semantic_quality",
                                    severity="error",
                                    location=f"{tloc}.semantic_pass",
                                    message=(
                                        f"#805 turn asserted semantic_pass=True without full gradable code "
                                        f"(observed status={sem_status})"
                                    ),
                                )
                            )

                code_statuses = [tv["status"] for tv in turn_verdicts if tv["kind"] == "code"]
                tool_statuses = [tv["status"] for tv in tool_verdicts]
                if any(s in ("FAIL", "UNSAFE_AST", "SYNTAX_ERROR") for s in code_statuses):
                    block_sem_status = "FAIL"
                elif any(s == "DISCLOSED_FAIL" for s in code_statuses):
                    block_sem_status = "DISCLOSED_FAIL"
                elif code_statuses and all(s == "PASS" for s in code_statuses):
                    block_sem_status = "PASS"
                elif any(s == "CAPPED" for s in code_statuses):
                    block_sem_status = "CAPPED_OR_UNVERIFIED"
                elif code_statuses:
                    block_sem_status = "UNVERIFIED_PREVIEW"
                else:
                    block_sem_status = "NO_CODE_TURNS"

                if any(s == "FAIL" for s in tool_statuses):
                    tool_gate_status = "FAIL"
                elif tool_statuses and all(s == "CONTRACT_PASS" for s in tool_statuses):
                    tool_gate_status = "CONTRACT_PASS"
                elif tool_statuses:
                    tool_gate_status = "SHAPE_PASS_UNVERIFIED_CONTRACT"
                else:
                    tool_gate_status = "N/A"
                clean_quality_pass = (
                    block_sem_status == "PASS"
                    and tool_gate_status in ("CONTRACT_PASS", "N/A")
                    and all(fr != "length" for fr in finish_reasons)
                    and protocol_passes == len(turns)
                )

                # Reject false block-level semantic/clean-quality assertions!
                if node.get("clean_quality_pass") is True and not clean_quality_pass:
                    checks += 1
                    findings.append(
                        AuditFinding(
                            check="semantic_quality",
                            severity="error",
                            location=f"{loc}.clean_quality_pass",
                            message=(
                                f"#805 block asserted clean_quality_pass=True but semantic_status={block_sem_status}, "
                                f"tool_gate={tool_gate_status}, finish_reasons={finish_reasons}"
                            ),
                        )
                    )
                if node.get("semantic_pass") is True and block_sem_status != "PASS":
                    checks += 1
                    findings.append(
                        AuditFinding(
                            check="semantic_quality",
                            severity="error",
                            location=f"{loc}.semantic_pass",
                            message=f"#805 block asserted semantic_pass=True but semantic_status={block_sem_status}",
                        )
                    )

                reports.append({
                    "rel_path": rel_path,
                    "location": loc,
                    "protocol_pass": f"{protocol_passes}/{len(turns)}",
                    "semantic_status": block_sem_status,
                    "dsml_tool_gate": tool_gate_status,
                    "clean_quality_pass": clean_quality_pass,
                    "finish_reasons": finish_reasons,
                    "quality_caveat_present": bool(caveat.strip()),
                    "missing_retention_fields": missing_retention,
                    "turns": turn_verdicts,
                })

            for k, v in node.items():
                _walk(v, f"{loc}.{k}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _walk(item, f"{loc}[{i}]")

    _walk(data, "$")
    return checked, checks, findings, reports


def _sanitize_md_text(text: str, max_len: int = 160) -> str:
    """Keep Markdown highlight strings single-line and free of local path leaks."""
    clean = _redact_snippet(str(text), max_len=max_len).replace("|", "/")
    for _, pat in _PATH_LEAK_PATTERNS:
        clean = pat.sub("<redacted-path>", clean)
    return clean


def _fmt_num(val: Any, digits: int = 2) -> str:
    if isinstance(val, bool) or not _is_num(val):
        return "n/a"
    fval = float(val)
    if digits == 0 or (isinstance(val, int) and abs(fval) >= 1000):
        return f"{int(round(fval)):,}"
    return f"{fval:,.{digits}f}"


def _burst_quality_stats(burst: dict[str, Any]) -> dict[str, Any]:
    """Derive stop/pass/length-cap/visible-bytes/pass-only rates dynamically from raw rows (#799 c10/c11, #805 c8/c9).

    Never fabricates zero for missing counters, never sets length=total-stop (ignoring tool_calls/errors/cancels),
    never derives pass from stop, and requires complete per-row AST/code grade evidence before suppressing
    heuristic-only caveats.
    """
    reqs = burst.get("requests")
    wall_s = float(burst["wall_s"]) if _is_num(burst.get("wall_s")) and float(burst["wall_s"]) > 0.0 else None
    has_raw_list = isinstance(reqs, list) and len(reqs) > 0
    malformed_rows = (reqs is not None and not isinstance(reqs, list)) or (
        isinstance(reqs, list) and any(not isinstance(r, dict) for r in reqs)
    )
    if has_raw_list and not malformed_rows:
        total: int | None = len(reqs)
        seen_rids: set[str] = set()
        dup_rids: list[str] = []
        for r in reqs:
            rid = r.get("request_id") or r.get("req_id")
            if isinstance(rid, str) and rid.strip():
                if rid in seen_rids:
                    dup_rids.append(rid)
                seen_rids.add(rid)

        finish_vals = [r.get("finish_reason") for r in reqs]
        finish_missing_n = sum(1 for v in finish_vals if not (isinstance(v, str) and v.strip()))
        stop_n: int | None = sum(1 for v in finish_vals if v == "stop") if finish_missing_n == 0 else None
        len_cap_n: int | None = sum(1 for v in finish_vals if v == "length") if finish_missing_n == 0 else None
        tool_calls_n: int | None = sum(1 for v in finish_vals if v == "tool_calls") if finish_missing_n == 0 else None
        other_finish_n: int | None = (
            sum(1 for v in finish_vals if v not in ("stop", "length", "tool_calls"))
            if finish_missing_n == 0
            else None
        )

        pass_vals = [r.get("pass") for r in reqs]
        pass_missing_n = sum(1 for v in pass_vals if not isinstance(v, bool))
        pass_n: int | None = sum(1 for v in pass_vals if v is True) if pass_missing_n == 0 else None

        vis_vals = [r.get("response_bytes") for r in reqs]
        vis_missing_n = sum(1 for v in vis_vals if not (_is_int(v) and int(v) >= 0))
        vis_bytes: int | None = (
            sum(int(v) for v in vis_vals) if vis_missing_n == 0 else None
        )
        zero_vis_bytes_n: int | None = (
            sum(1 for v in vis_vals if int(v) == 0) if vis_missing_n == 0 else None
        )

        if pass_n is not None:
            passing_rows = [r for r in reqs if r.get("pass") is True]
            if all(_is_int(r.get("completion_tokens")) and int(r["completion_tokens"]) >= 0 for r in passing_rows):
                pass_ct: int | None = sum(int(r["completion_tokens"]) for r in passing_rows)
            else:
                pass_ct = None
        else:
            pass_ct = None

        ast_graded_n = sum(
            1 for r in reqs if isinstance(r.get("ast_verdict"), dict) or isinstance(r.get("ast_ok"), bool)
        )
        ast_pass_n = sum(
            1
            for r in reqs
            if (isinstance(r.get("ast_verdict"), dict) and r["ast_verdict"].get("status") == "PASS")
            or r.get("ast_ok") is True
        )
        code_retained_n = sum(
            1 for r in reqs if isinstance(r.get("response_text"), str) and bool(r["response_text"].strip())
        )
        all_rows_ast_graded = total > 0 and ast_graded_n == total
        all_rows_code_retained = total > 0 and code_retained_n == total
        has_ast_or_code = all_rows_ast_graded or all_rows_code_retained
        has_raw_rows = True
    else:
        total = int(burst["total_requests"]) if _is_int(burst.get("total_requests")) else None
        stop_n = int(burst["stop_count"]) if _is_int(burst.get("stop_count")) else None
        pass_n = int(burst["pass_count"]) if _is_int(burst.get("pass_count")) else None
        len_cap_n = int(burst["length_cap_count"]) if _is_int(burst.get("length_cap_count")) else None
        tool_calls_n = None
        other_finish_n = None
        finish_missing_n = total or 0
        vis_bytes = None
        vis_missing_n = total or 0
        zero_vis_bytes_n = None
        pass_ct = int(burst["pass_completion_tokens"]) if _is_int(burst.get("pass_completion_tokens")) else None
        ast_graded_n = 0
        ast_pass_n = 0
        code_retained_n = 0
        all_rows_ast_graded = False
        all_rows_code_retained = False
        has_ast_or_code = False
        has_raw_rows = False
        dup_rids = []

    return {
        "has_raw_rows": has_raw_rows,
        "malformed_rows": malformed_rows,
        "duplicate_request_ids": sorted(set(dup_rids)),
        "total": total,
        "stop_n": stop_n,
        "pass_n": pass_n,
        "len_cap_n": len_cap_n,
        "tool_calls_n": tool_calls_n,
        "other_finish_n": other_finish_n,
        "finish_missing_n": finish_missing_n,
        "vis_bytes": vis_bytes,
        "vis_bytes_missing_n": vis_missing_n,
        "zero_vis_bytes_n": zero_vis_bytes_n,
        "pass_ct": pass_ct,
        "pass_only_tok_s": (pass_ct / wall_s) if (wall_s is not None and pass_ct is not None) else None,
        "pass_tasks_s": (pass_n / wall_s) if (wall_s is not None and pass_n is not None) else None,
        "ast_graded_n": ast_graded_n,
        "ast_pass_n": ast_pass_n,
        "code_retained_n": code_retained_n,
        "all_rows_ast_graded": all_rows_ast_graded,
        "all_rows_code_retained": all_rows_code_retained,
        "has_ast_or_code": has_ast_or_code,
    }


def extract_wave8_highlights(
    rel_path: str,
    data: Any,
    semantic_reports: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract Wave 8 (`arcane-v2.11-universal`) flagship highlights live from parsed JSON (zero hardcoded math)."""
    if not isinstance(data, dict):
        return []
    highlights: list[dict[str, Any]] = []
    name_low = Path(rel_path).name.lower()

    # Map semantic report caveats by location for automatic #805 carry-forward.
    sem_by_loc = {str(sr.get("location", "")): sr for sr in semantic_reports}

    # 1. MiniCPM-o 5.5 Speech (Stage 5A-5F)
    if any(tok in name_low for tok in ("stage5a", "stage5b", "stage5c", "stage5d", "stage5e", "stage5f")) or (
        _is_num(data.get("rtf")) and ("turn_ms" in data or "audio_ms_per_unit_25" in data or "speedup" in data)
    ):
        parts: list[str] = []
        if _is_num(data.get("rtf")):
            parts.append(f"RTF={float(data['rtf']):.5f}")
        if _is_num(data.get("base_rtf")):
            parts.append(f"base_RTF={float(data['base_rtf']):.5f}")
        tms = data.get("turn_ms")
        if isinstance(tms, dict) and _is_num(tms.get("median")):
            parts.append(f"turn_median={float(tms['median']):.2f} ms")
        sp = data.get("speedup")
        if isinstance(sp, dict):
            if _is_num(sp.get("pooled_median")):
                parts.append(f"ABBA_speedup={float(sp['pooled_median']):.2f}x")
            if _is_num(sp.get("vs_stage4b_122_11ms_median")):
                parts.append(f"vs_stage4b={float(sp['vs_stage4b_122_11ms_median']):.2f}x")
        par = data.get("parity")
        if isinstance(par, dict) and _is_num(par.get("cos")):
            parts.append(f"cos={float(par['cos']):.9f}")
        if _is_int(data.get("gpu_faults_diff")):
            parts.append(f"gpu_faults_diff={int(data['gpu_faults_diff'])}")
        if parts:
            label = str(data.get("component") or data.get("wave") or Path(rel_path).stem)
            highlights.append({
                "group": "MiniCPM-o 5.5 Speech (Stage 5A-5F)",
                "rel_path": rel_path,
                "label": _sanitize_md_text(label, 64),
                "summary": "; ".join(parts),
                "caveat": "",
            })

    # 2. MiniCPM-o 5.5 Vision (Waves 1..7, strictly preserving #790 non-mixed scopes)
    abba = data.get("gate2_unprofiled_5res_abba")
    if isinstance(abba, dict):
        for prof_name, prof_obj in abba.items():
            if not isinstance(prof_obj, dict) or not isinstance(prof_obj.get("summary"), dict):
                continue
            row_bits: list[str] = []
            for res_key, row in prof_obj["summary"].items():
                if not isinstance(row, dict):
                    continue
                if res_key not in ("minicpmo_1080p", "minicpmo_448x448", "minicpmo_720p"):
                    continue
                r_parts: list[str] = []
                if _is_num(row.get("new_seq_avg_ms")):
                    r_parts.append(f"seq={float(row['new_seq_avg_ms']):.2f} ms")
                if _is_num(row.get("seq_speedup_x")):
                    r_parts.append(f"{float(row['seq_speedup_x']):.2f}x seq")
                if _is_num(row.get("new_encode_cold_ms")):
                    r_parts.append(f"cold={float(row['new_encode_cold_ms']):.2f} ms")
                if _is_num(row.get("cold_speedup_x")):
                    r_parts.append(f"{float(row['cold_speedup_x']):.2f}x cold")
                if r_parts:
                    row_bits.append(f"{res_key}: {', '.join(r_parts)}")
            if row_bits:
                highlights.append({
                    "group": "MiniCPM-o 5.5 Vision (Waves 1..7, #790 Non-Mixed Scopes)",
                    "rel_path": rel_path,
                    "label": _sanitize_md_text(f"{data.get('wave') or Path(rel_path).stem} ({prof_name})", 64),
                    "summary": "; ".join(row_bits),
                    "caveat": "ABBA encode-stage legs only (never mixed with full E2E or adaptive slices)",
                })
    res_abba_modes = (
        (data.get("results") or {}).get("abba", {}).get("modes")
        if isinstance(data.get("results"), dict) and isinstance(data["results"].get("abba"), dict)
        else None
    )
    if isinstance(res_abba_modes, dict):
        ze = data.get("zeinfo_diff") if isinstance(data.get("zeinfo_diff"), dict) else {}
        dm = data.get("dmesg") if isinstance(data.get("dmesg"), dict) else {}
        for mode_name, mobj in res_abba_modes.items():
            if not isinstance(mobj, dict) or not isinstance(mobj.get("summary"), dict):
                continue
            row_bits = []
            for res_key in ("minicpmo_1080p", "minicpmo_720p", "minicpmo_448x448"):
                row = mobj["summary"].get(res_key)
                if not isinstance(row, dict):
                    continue
                rp = []
                if _is_num(row.get("new_arrival_to_fed_ms")):
                    rp.append(f"fed={float(row['new_arrival_to_fed_ms']):.2f} ms")
                if _is_num(row.get("new_raw_frame_e2e_fps")):
                    rp.append(f"raw_e2e={float(row['new_raw_frame_e2e_fps']):.2f} FPS")
                if _is_num(row.get("new_committed_turn_fps")):
                    rp.append(f"committed={float(row['new_committed_turn_fps']):.2f} FPS")
                if rp:
                    row_bits.append(f"{res_key}: {', '.join(rp)}")
            if row_bits:
                extra_bits = []
                if isinstance(ze.get("spill_added"), list):
                    extra_bits.append(f"spill_added={len(ze['spill_added'])}")
                if _is_int(dm.get("diff")):
                    extra_bits.append(f"dmesg_diff={int(dm['diff'])}")
                gates = data.get("gates") if isinstance(data.get("gates"), dict) else {}
                for gk in ("picture_slab_passed", "vram_snap_passed", "packed_multiframe_passed"):
                    if isinstance(gates.get(gk), bool):
                        extra_bits.append(f"{gk}={gates[gk]}")
                if extra_bits:
                    row_bits.append(", ".join(extra_bits))
                highlights.append({
                    "group": "MiniCPM-o 5.5 Vision (Waves 1..7, #790 Non-Mixed Scopes)",
                    "rel_path": rel_path,
                    "label": _sanitize_md_text(f"{data.get('wave') or Path(rel_path).stem} ({mode_name})", 64),
                    "summary": "; ".join(row_bits),
                    "caveat": "separated #790 raw_e2e vs committed_turn FPS on full-detail ABBA legs",
                })
    if isinstance(data.get("cohorts"), list) and _is_vision_receipt(rel_path, data):
        for cobj in data["cohorts"]:
            if not isinstance(cobj, dict):
                continue
            cid = str(cobj.get("cohort_id") or "cohort")
            scope = str(cobj.get("scope") or cobj.get("frame_scope") or "unspecified")
            policy = str(cobj.get("policy") or "unspecified")
            c_parts = [f"scope={scope}", f"policy={policy}"]
            for fk in ("vit_only_fps", "image_encode_fps", "raw_frame_e2e_fed_fps", "committed_turn_done_fps"):
                val = cobj.get(fk)
                if val is None and isinstance(cobj.get("summary"), dict):
                    val = cobj["summary"].get(fk)
                if _is_num(val):
                    c_parts.append(f"{fk}={float(val):.2f}")
            hit_pct = cobj.get("slice_cache_hit_rate_pct")
            if hit_pct is None and isinstance(cobj.get("summary"), dict):
                hit_pct = cobj["summary"].get("slice_cache_hit_rate_pct")
            if _is_num(hit_pct):
                c_parts.append(f"slice_cache_hit={float(hit_pct):.1f}%")
            highlights.append({
                "group": "MiniCPM-o 5.5 Vision (Waves 1..7, #790 Non-Mixed Scopes)",
                "rel_path": rel_path,
                "label": _sanitize_md_text(cid, 64),
                "summary": "; ".join(c_parts),
                "caveat": "separated #790 scope/policy cohort",
            })

    # 2b. MiniCPM-o 5.5 Wave 7 (arcane-minicpmo-w75m5m-e2e/v1) E2E Qualification (Suites A/B/C/D)
    if data.get("schema") == "arcane-minicpmo-w75m5m-e2e/v1" and isinstance(data.get("suites"), dict):
        suites_w = data["suites"]
        s_parts_w: list[str] = [f"mode={data.get('mode')}, ok={data.get('ok')}"]
        sa_w = suites_w.get("A") if isinstance(suites_w.get("A"), dict) else {}
        if sa_w:
            trs = sorted((sa_w.get("transports") or {}).keys()) if isinstance(sa_w.get("transports"), dict) else []
            s_parts_w.append(f"Suite A #797={'PASS' if sa_w.get('ok') else 'FAIL'} ({'/'.join(trs)}, qual={sa_w.get('qualification_level')})")
        sb_w = suites_w.get("B") if isinstance(suites_w.get("B"), dict) else {}
        if sb_w and isinstance(sb_w.get("cohorts"), list):
            by_cap_fresh: dict[int | None, list[dict[str, Any]]] = {}
            for c in sb_w["cohorts"]:
                if isinstance(c, dict) and c.get("scope") == "fresh_full_detail" and isinstance(c.get("summary"), dict):
                    cap_k = int(c["cap"]) if _is_int(c.get("cap")) else None
                    by_cap_fresh.setdefault(cap_k, []).append(c)
            cap_bits: list[str] = []
            for cap_k in sorted(by_cap_fresh.keys(), key=lambda x: (x is None, -(x or 0))):
                grp_c = by_cap_fresh[cap_k]
                fed_vals = [float(c["summary"]["raw_frame_e2e_fed_fps"]) for c in grp_c if _is_num(c["summary"].get("raw_frame_e2e_fed_fps"))]
                done_vals = [float(c["summary"]["committed_turn_done_fps"]) for c in grp_c if _is_num(c["summary"].get("committed_turn_done_fps"))]
                if fed_vals and done_vals:
                    cap_lbl = f"cap{cap_k}" if cap_k is not None else "cap=unknown"
                    cap_bits.append(
                        f"fresh_full_detail {cap_lbl} raw_e2e={min(fed_vals):.2f}-{max(fed_vals):.2f} FPS / committed={min(done_vals):.2f}-{max(done_vals):.2f} FPS"
                    )
            fps_bit = (", " + "; ".join(cap_bits)) if cap_bits else ""
            s_parts_w.append(f"Suite B #795={'PASS' if sb_w.get('ok') else 'FAIL'} ({len(sb_w['cohorts'])} non-mixed cohorts{fps_bit})")
        sc_w = suites_w.get("C") if isinstance(suites_w.get("C"), dict) else {}
        if sc_w and isinstance(sc_w.get("cohorts"), list):
            c_map = {str(c.get("policy")): c for c in sc_w["cohorts"] if isinstance(c, dict)}
            c_bits: list[str] = []
            for pk in ("full", "exact_slice_cache", "adaptive_overview"):
                co = c_map.get(pk)
                if not co or not isinstance(co.get("summary"), dict):
                    continue
                sm = co["summary"]
                if pk == "exact_slice_cache":
                    c_bits.append(
                        f"exact_slice_cache={_fmt_num(sm.get('mean_frame_ms'))}ms "
                        f"(hits={sm.get('total_cache_hits')}/{int(sm.get('total_cache_hits') or 0) + int(sm.get('total_cache_misses') or 0)}, "
                        f"gran={co.get('cache_granularity') or sc_w.get('cache_granularity') or 'policy_mock'})"
                    )
                else:
                    c_bits.append(f"{pk}={_fmt_num(sm.get('mean_frame_ms'))}ms")
            s_parts_w.append(f"Suite C W75M5M={'PASS' if sc_w.get('ok') else 'FAIL'} ({', '.join(c_bits)})")
        sd_w = suites_w.get("D") if isinstance(suites_w.get("D"), dict) else {}
        if sd_w and isinstance(sd_w.get("checks"), dict):
            d_pass = sum(1 for v in sd_w["checks"].values() if isinstance(v, dict) and v.get("ok") is True)
            s_parts_w.append(f"Suite D #796={'PASS' if sd_w.get('ok') else 'FAIL'} ({d_pass}/{len(sd_w['checks'])} WS checks)")

        cav_w: list[str] = [
            "#790/#795 strictly non-mixed cohorts: Suite C separates full (default) vs exact_slice_cache (opt-in lossless) vs adaptive_overview (opt-in non-lossless)"
        ]
        if data.get("mode") != "live" or any(isinstance(v, dict) and v.get("uses_synthetic_mock") for v in suites_w.values()):
            cav_w.append(f"non-live/offline qualification run (mode={data.get('mode')!r}; includes synthetic mock harness)")
        elif "full_qualification_complete" in data:
            cav_w.append(f"full_qualification_complete={data['full_qualification_complete']}")
        highlights.append({
            "group": "MiniCPM-o 5.5 Vision (Waves 1..7, #790 Non-Mixed Scopes)",
            "rel_path": rel_path,
            "label": _sanitize_md_text(f"Wave 7 W75M5M E2E ({data.get('mode') or 'unknown'})", 64),
            "summary": "; ".join(s_parts_w),
            "caveat": "; ".join(cav_w),
        })

    # 3. DeepSeek-V4.1 (6x EP6 & 4x EP4) — DSpark, 64-slot/16-slot bursts, EP4 shared-prefix, & #805 multi-turn agents
    top_sum = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    if isinstance(top_sum.get("part1_ep6_504k_1m"), list):
        row_bits = []
        for row in top_sum["part1_ep6_504k_1m"]:
            if not isinstance(row, dict):
                continue
            lbl = str(row.get("label") or "arm")
            if _is_num(row.get("s5_decode_tok_s")) and _is_num(row.get("s0_decode_tok_s")):
                sp_s = f" ({float(row['decode_speedup']):.2f}x)" if _is_num(row.get("decode_speedup")) else ""
                be_s = ", bit-exact" if row.get("bit_exact_s5_eq_s0") is True else ""
                row_bits.append(
                    f"{lbl}: s0={float(row['s0_decode_tok_s']):.2f} -> s5={float(row['s5_decode_tok_s']):.2f} tok/s{sp_s}{be_s}"
                )
        if row_bits:
            highlights.append({
                "group": "DeepSeek-V4.1 (6x EP6 & 4x EP4)",
                "rel_path": rel_path,
                "label": "EP6 504K/1M FP4 + DSpark",
                "summary": "; ".join(row_bits),
                "caveat": "",
            })

    if "deepseek41-64burst" in name_low and _is_num(top_sum.get("goodput_tok_s")):
        highlights.append({
            "group": "DeepSeek-V4.1 (6x EP6 & 4x EP4)",
            "rel_path": rel_path,
            "label": "6x EP6 64-slot burst",
            "summary": (
                f"pass={top_sum.get('pass_count', top_sum.get('pass', 'n/a'))}, "
                f"goodput={_fmt_num(top_sum.get('goodput_tok_s'))} tok/s"
            ),
            "caveat": "",
        })

    if "deepseek41-ep4-longctx-16burst" in name_low and _is_num(top_sum.get("part2_16burst_goodput_tok_s")):
        highlights.append({
            "group": "DeepSeek-V4.1 (6x EP6 & 4x EP4)",
            "rel_path": rel_path,
            "label": "4x EP4 long-ctx 16-slot burst",
            "summary": (
                f"pass={top_sum.get('part2_16burst_pass', 'n/a')}, "
                f"goodput={_fmt_num(top_sum.get('part2_16burst_goodput_tok_s'))} tok/s, "
                f"conn_resets={top_sum.get('part2_16burst_conn_resets', 0)}"
            ),
            "caveat": "",
        })

    if isinstance(data.get("swarm_16_shared_prefix"), dict):
        sw = data["swarm_16_shared_prefix"]
        sig = data.get("sigterm") if isinstance(data.get("sigterm"), dict) else {}
        s_parts = [
            f"HTTP200={sw.get('http_200_count')}/{sw.get('total_requests')}",
            f"pass={sw.get('pass_count')}/{sw.get('total_requests')}",
            f"e2e_input={_fmt_num(sw.get('e2e_input_goodput_tok_s'))} tok/s",
        ]
        if _is_num(sw.get("e2e_input_speedup_vs_cold_1x")):
            s_parts.append(f"{float(sw['e2e_input_speedup_vs_cold_1x']):.2f}x vs cold")
        if _is_num(sw.get("prefix_cache_restore_ratio_pct")):
            s_parts.append(f"prefix_restored={float(sw['prefix_cache_restore_ratio_pct']):.2f}%")
        if _is_num(sig.get("sigterm_to_exit_s")):
            s_parts.append(f"SIGTERM={float(sig['sigterm_to_exit_s']):.3f}s (faults={sig.get('journal_fault_delta_after_sigterm', 'n/a')})")
        cav_bits = []
        if _is_int(sw.get("pass_count")) and _is_int(sw.get("total_requests")) and int(sw["pass_count"]) < int(sw["total_requests"]):
            cav_bits.append(f"{int(sw['total_requests']) - int(sw['pass_count'])} request(s) length-clipped at harness max_tokens")
        if _is_num(sw.get("ttft_p50_ms")):
            cav_bits.append(f"16-user batched TTFT p50={float(sw['ttft_p50_ms']):.1f} ms")
        highlights.append({
            "group": "DeepSeek-V4.1 (6x EP6 & 4x EP4)",
            "rel_path": rel_path,
            "label": "4x EP4 16-slot shared-prefix swarm",
            "summary": "; ".join(s_parts),
            "caveat": "; ".join(cav_bits),
        })

    # DeepSeek-V4.1 #805-verified auto-DSpark k=5 vs plain A/B receipt
    if isinstance(data.get("comparisons"), list) and isinstance(data.get("arms_meta"), dict):
        comps = [c for c in data["comparisons"] if isinstance(c, dict) and "plain_decode_tok_s" in c and "dspark_decode_tok_s" in c]
        if comps:
            tot = data.get("totals") if isinstance(data.get("totals"), dict) else {}
            am = data["arms_meta"]
            p_meta = am.get("plain") if isinstance(am.get("plain"), dict) else {}
            d_meta = am.get("dspark_k5") if isinstance(am.get("dspark_k5"), dict) else {}
            p_sig = p_meta.get("daemon_sigterm") if isinstance(p_meta.get("daemon_sigterm"), dict) else {}
            d_sig = d_meta.get("daemon_sigterm") if isinstance(d_meta.get("daemon_sigterm"), dict) else {}
            rungs_seen: list[str] = []
            rung_bits: list[str] = []
            for c in comps:
                r = str(c.get("rung") or "").upper()
                k = str(c.get("kind") or "")
                if r and r not in rungs_seen:
                    rungs_seen.append(r)
                if _is_num(c.get("dspark_decode_tok_s")) and _is_num(c.get("plain_decode_tok_s")) and _is_num(c.get("decode_speedup_x")):
                    rung_bits.append(
                        f"{r}/{k}: {float(c['plain_decode_tok_s']):.2f}->{float(c['dspark_decode_tok_s']):.2f} t/s ({float(c['decode_speedup_x']):.2f}x)"
                    )
            s_parts = [
                f"pass={tot.get('passed_requests')}/{tot.get('total_requests')}",
                f"exact_parity={tot.get('exact_greedy_parity_count')}/{tot.get('exact_greedy_parity_total')} (SHA-256)",
                f"decode={_fmt_num(tot.get('decode_speedup_min_x'))}x-{_fmt_num(tot.get('decode_speedup_max_x'))}x",
                f"e2e_wall={_fmt_num(tot.get('total_e2e_speedup_min_x'))}x-{_fmt_num(tot.get('total_e2e_speedup_max_x'))}x",
            ]
            if rung_bits:
                s_parts.append(", ".join(rung_bits))
            if _is_num(p_meta.get("fdinfo_ready_total_gib")) and _is_num(d_meta.get("fdinfo_ready_total_gib")):
                s_parts.append(
                    f"VRAM={float(p_meta['fdinfo_ready_total_gib']):.2f} vs {float(d_meta['fdinfo_ready_total_gib']):.2f} GiB"
                )
            if _is_num(p_sig.get("sigterm_to_exit_s")) and _is_num(d_sig.get("sigterm_to_exit_s")):
                s_parts.append(
                    f"SIGTERM={float(p_sig['sigterm_to_exit_s']):.3f}s/{float(d_sig['sigterm_to_exit_s']):.3f}s (faults={tot.get('journal_fault_delta', 0)})"
                )
            clean_blocks = sum(1 for sr in semantic_reports if sr.get("clean_quality_pass") is True)
            cav_parts = [f"#805 {clean_blocks}/{len(semantic_reports)} blocks PASS/CONTRACT_PASS"]
            if isinstance(data.get("cache_note"), str) and data["cache_note"].strip():
                cav_parts.append(_sanitize_md_text(data["cache_note"], 140))
            highlights.append({
                "group": "DeepSeek-V4.1 (6x EP6 & 4x EP4)",
                "rel_path": rel_path,
                "label": f"6x EP6 Auto-DSpark k=5 vs Plain #805 A/B ({'/'.join(rungs_seen)})",
                "summary": "; ".join(s_parts),
                "caveat": "; ".join(cav_parts),
            })

    # DeepSeek-V4.1 #805-verified interleaved coding receipt
    if isinstance(data.get("interleaved_switch_metrics"), dict) and isinstance(data.get("totals"), dict):
        ism = data["interleaved_switch_metrics"]
        tot = data["totals"]
        sig = data.get("daemon_sigterm_teardown") if isinstance(data.get("daemon_sigterm_teardown"), dict) else {}
        s_parts = [
            f"turns={tot.get('passed_turns')}/{tot.get('total_turns')} ({_fmt_num(tot.get('pass_rate_pct'))}%)",
        ]
        if _is_num(ism.get("b1_to_a2_speedup_vs_a1_x")):
            s_parts.append(
                f"B1->A2={_fmt_num(ism.get('b1_to_a2_ttft_ms'))} ms ({float(ism['b1_to_a2_speedup_vs_a1_x']):.2f}x, "
                f"{_fmt_num(ism.get('b1_to_a2_cached_pct'))}% cached)"
            )
        if _is_num(ism.get("a2_to_b2_speedup_vs_b1_x")):
            s_parts.append(
                f"A2->B2={_fmt_num(ism.get('a2_to_b2_ttft_ms'))} ms ({float(ism['a2_to_b2_speedup_vs_b1_x']):.2f}x, "
                f"{_fmt_num(ism.get('a2_to_b2_cached_pct'))}% cached)"
            )
        if _is_num(ism.get("b2_to_a3_speedup_vs_a1_x")):
            s_parts.append(
                f"B2->A3={_fmt_num(ism.get('b2_to_a3_ttft_ms'))} ms ({float(ism['b2_to_a3_speedup_vs_a1_x']):.2f}x, "
                f"{_fmt_num(ism.get('b2_to_a3_cached_pct'))}% cached)"
            )
        if _is_num(sig.get("sigterm_to_exit_s")):
            s_parts.append(f"SIGTERM={float(sig['sigterm_to_exit_s']):.3f}s (faults={sig.get('journal_fault_delta', 0)})")
        ec_blk = data.get("engine_config") if isinstance(data.get("engine_config"), dict) else {}
        if _is_int(ec_blk.get("b70_host_cache_mb")):
            s_parts.append(f"HC={int(ec_blk['b70_host_cache_mb'])} MiB")
        cav_parts: list[str] = []
        for sk in ("session_a", "session_b"):
            sr = sem_by_loc.get(f"$.{sk}")
            if sr is not None:
                cav_parts.append(
                    f"#805 {sk}: semantic={sr['semantic_status']}, DSML={sr['dsml_tool_gate']}, "
                    f"clean_quality={'YES' if sr['clean_quality_pass'] else 'NO'}"
                )
        highlights.append({
            "group": "DeepSeek-V4.1 (6x EP6 & 4x EP4)",
            "rel_path": rel_path,
            "label": "6x EP6 #805-verified 64K interleaved coding",
            "summary": "; ".join(s_parts),
            "caveat": "; ".join(cav_parts),
        })

    # Generic DeepSeek-V4.1 #805-verified multi-rung coding receipts (e.g., EP6 256K/504K & EP4 64K/252K)
    rung_items = [
        (rk, rv) for rk, rv in data.items()
        if rk.startswith("rung_") and isinstance(rv, dict) and isinstance(rv.get("turns"), list)
    ]
    if rung_items:
        ec = data.get("engine_config") if isinstance(data.get("engine_config"), dict) else {}
        tot = data.get("totals") if isinstance(data.get("totals"), dict) else {}
        sig = data.get("daemon_sigterm_teardown") if isinstance(data.get("daemon_sigterm_teardown"), dict) else {}
        ep_val = ec.get("ep")
        ep_prefix = f"{ep_val}x EP{ep_val}" if _is_int(ep_val) else "EP"
        rung_tags: list[str] = []
        s_parts: list[str] = []
        if tot.get("passed_turns") is not None and tot.get("total_turns") is not None:
            s_parts.append(
                f"turns={tot.get('passed_turns')}/{tot.get('total_turns')} ({_fmt_num(tot.get('pass_rate_pct'))}%)"
            )
        sem_bits: list[str] = []
        for rk, rv in rung_items:
            rname = str(rv.get("rung") or rk.removeprefix("rung_")).upper()
            rung_tags.append(rname)
            r_bits: list[str] = []
            t2_sp = rv.get("t2_vs_t1_ttft_speedup_x")
            t3_sp = rv.get("t3_vs_t1_ttft_speedup_x")
            canon_turns = _canonical_rung_turns(rv)
            t2 = canon_turns.get(2, {})
            t3 = canon_turns.get(3, {})
            if _is_num(t2_sp):
                t2_c = f", {_fmt_num(t2.get('cached_pct'))}% cached" if _is_num(t2.get("cached_pct")) else ""
                t2_d = f", {_fmt_num(t2.get('sustained_decode_tok_s_excl_first'))} t/s" if _is_num(t2.get("sustained_decode_tok_s_excl_first")) else ""
                r_bits.append(f"T2={float(t2_sp):.2f}x ({_fmt_num(t2.get('ttft_ms'))} ms{t2_c}{t2_d})")
            if _is_num(t3_sp):
                t3_c = f", {_fmt_num(t3.get('cached_pct'))}% cached" if _is_num(t3.get("cached_pct")) else ""
                t3_d = f", {_fmt_num(t3.get('sustained_decode_tok_s_excl_first'))} t/s" if _is_num(t3.get("sustained_decode_tok_s_excl_first")) else ""
                r_bits.append(f"T3={float(t3_sp):.2f}x ({_fmt_num(t3.get('ttft_ms'))} ms{t3_c}{t3_d})")
            if r_bits:
                s_parts.append(f"{rname}: {', '.join(r_bits)}")
            sr = sem_by_loc.get(f"$.{rk}")
            if sr is not None:
                sem_bits.append(
                    f"{rname}: semantic={sr['semantic_status']}, DSML={sr['dsml_tool_gate']}, "
                    f"clean={'YES' if sr['clean_quality_pass'] else 'NO'}"
                )
        if _is_num(sig.get("sigterm_to_exit_s")):
            s_parts.append(f"SIGTERM={float(sig['sigterm_to_exit_s']):.3f}s (faults={sig.get('journal_fault_delta', 0)})")
        ec_blk = data.get("engine_config") if isinstance(data.get("engine_config"), dict) else {}
        if _is_int(ec_blk.get("b70_host_cache_mb")):
            s_parts.append(f"HC={int(ec_blk['b70_host_cache_mb'])} MiB")
        cav_parts: list[str] = []
        if sem_bits:
            cav_parts.append("#805 " + "; ".join(sem_bits))
        for dk, dv in data.items():
            if dk.startswith("cache_disclosure") and isinstance(dv, str) and dv.strip():
                cav_parts.append(_sanitize_md_text(dv, 140))
        highlights.append({
            "group": "DeepSeek-V4.1 (6x EP6 & 4x EP4)",
            "rel_path": rel_path,
            "label": f"{ep_prefix} #805-verified {'/'.join(rung_tags)} coding",
            "summary": "; ".join(s_parts),
            "caveat": "; ".join(cav_parts),
        })

    # Multi-turn DeepSeek agent sessions (automatically carry forward #805 caveats!)
    for bk, bval in data.items():
        if not isinstance(bval, dict) or not isinstance(bval.get("turns"), list):
            continue
        sp_cold = bval.get("ttft_speedups_vs_t1_cold")
        if not isinstance(sp_cold, dict):
            continue
        sp_bits = [f"{sk}={float(sv):.2f}x" for sk, sv in sp_cold.items() if _is_num(sv)]
        if not sp_bits:
            continue
        t1_pt = _extract_req_prompt_tokens(bval["turns"][0]) if bval["turns"] and isinstance(bval["turns"][0], dict) else None
        pt_s = f"T1={t1_pt:,} tok; " if t1_pt is not None else ""
        sr = sem_by_loc.get(f"$.{bk}")
        cav = ""
        if sr is not None:
            cav = (
                f"#805 protocol={sr['protocol_pass']}, semantic={sr['semantic_status']}, "
                f"DSML={sr['dsml_tool_gate']}, clean_quality={'YES' if sr['clean_quality_pass'] else 'NO'}"
            )
            if isinstance(bval.get("quality_caveat"), str) and bval["quality_caveat"].strip():
                cav += f" ({_sanitize_md_text(bval['quality_caveat'], 110)})"
        highlights.append({
            "group": "DeepSeek-V4.1 (6x EP6 & 4x EP4)",
            "rel_path": rel_path,
            "label": _sanitize_md_text(bk, 48),
            "summary": f"{pt_s}{', '.join(sp_bits)}",
            "caveat": cav,
        })

    # 4. Muse-Glimmer-1.5 Multi-GPU & Chaos
    if isinstance(data.get("part2_48slot_barrier49_saturation"), dict):
        p2 = data["part2_48slot_barrier49_saturation"]
        delta_bits = [
            f"{k}={float(v):+.2f}%" for k, v in p2.items()
            if k.startswith("agg_tok_s_delta_pct_vs_") and _is_num(v)
        ]
        highlights.append({
            "group": "Muse-Glimmer-1.5 Multi-GPU & Chaos",
            "rel_path": rel_path,
            "label": "6x TP1 48-slot Barrier(49)",
            "summary": (
                f"pass={p2.get('pass_count')}/{p2.get('total_requests', p2.get('http_200_count'))}, "
                f"goodput={_fmt_num(p2.get('agg_decode_goodput_tok_s'))} tok/s"
                + (f" ({', '.join(delta_bits)})" if delta_bits else "")
            ),
            "caveat": "",
        })

    if "part2_dp6_agg_completion_tok_s" in top_sum and _is_num(top_sum.get("part2_dp6_agg_completion_tok_s")):
        highlights.append({
            "group": "Muse-Glimmer-1.5 Multi-GPU & Chaos",
            "rel_path": rel_path,
            "label": "6x DP6 128K lossless",
            "summary": (
                f"pass={top_sum.get('part2_dp6_pass')}, "
                f"e2e_input={_fmt_num(top_sum.get('part2_dp6_agg_prompt_tok_s'))} tok/s, "
                f"decode={_fmt_num(top_sum.get('part2_dp6_agg_completion_tok_s'))} tok/s"
            ),
            "caveat": "",
        })

    if "muse-6x-144req-48slot-chaos-soak" in name_low or (
        isinstance(data.get("waves"), list) and "normal_pass_rate_pct" in top_sum and "resets_final" in top_sum
    ):
        verd = data.get("verdict") if isinstance(data.get("verdict"), dict) else {}
        wave_gp = [
            f"W{w.get('wave')}={float(w['goodput_tok_s']):.2f}"
            for w in (data.get("waves") or [])
            if isinstance(w, dict) and _is_num(w.get("goodput_tok_s"))
        ]
        highlights.append({
            "group": "Muse-Glimmer-1.5 Multi-GPU & Chaos",
            "rel_path": rel_path,
            "label": "6x 144-req 48-slot chaos soak",
            "summary": (
                f"normal_pass={top_sum.get('normal_pass_count')}/{top_sum.get('normal_requests')} "
                f"({_fmt_num(top_sum.get('normal_pass_rate_pct'))}%), "
                f"goodput_tok_s=[{', '.join(wave_gp)}], "
                f"resets={top_sum.get('resets_final')}, "
                f"vram_drift={top_sum.get('fdinfo_drift_w3_minus_w1_gib')} GiB, "
                f"zero_faults={verd.get('zero_kernel_faults')}"
            ),
            "caveat": "",
        })

    if isinstance(data.get("tp2_vs_tp1_comparisons"), list) and isinstance(data.get("totals"), dict):
        tot = data["totals"]
        verd = data.get("verdict") if isinstance(data.get("verdict"), dict) else {}
        cmp_bits = []
        for row in data["tp2_vs_tp1_comparisons"]:
            if not isinstance(row, dict):
                continue
            lbl = str(row.get("label") or "rung")
            t1_sp = row.get("tp1_t2_speedup_x")
            t2_sp = row.get("tp2_t2_speedup_x")
            if _is_num(t1_sp) and _is_num(t2_sp):
                cmp_bits.append(f"{lbl}: T2 {float(t1_sp):.1f}x(1x)/{float(t2_sp):.1f}x(TP2)")
        cav = (
            "120K hc=2048 exposed #811 [Muse-HC] decode-end self-eviction (0/3 hits); hc=3600 proved 78.1x/58.0x warm TTFT"
            if verd.get("muse_hc_self_eviction_bug_proved_and_bypassed_at_hc3600") is True
            else ""
        )
        highlights.append({
            "group": "Muse-Glimmer-1.5 Multi-GPU & Chaos",
            "rel_path": rel_path,
            "label": "1x vs 2x TP2 32K/64K/120K coding ladder",
            "summary": (
                f"turns={tot.get('passed_turns')}/{tot.get('total_turns')} ({_fmt_num(tot.get('pass_rate_pct'))}%), "
                f"zero_faults={verd.get('zero_kernel_faults')}"
                + (f"; {'; '.join(cmp_bits)}" if cmp_bits else "")
            ),
            "caveat": cav,
        })

    if isinstance(data.get("part1_muse_tp2_128k"), dict):
        tp2 = data["part1_muse_tp2_128k"].get("tp2_vs_tp1_parity")
        if isinstance(tp2, dict):
            n8 = (tp2.get("balanced") or {}).get("n8k") if isinstance(tp2.get("balanced"), dict) else None
            if isinstance(n8, dict) and _is_num(n8.get("tp2_vs_tp1_pf_speedup")) and _is_num(n8.get("tp2_vs_tp1_dec_speedup")):
                highlights.append({
                    "group": "Muse-Glimmer-1.5 Multi-GPU & Chaos",
                    "rel_path": rel_path,
                    "label": "TP2 128K parity vs TP1",
                    "summary": (
                        f"n8k prefill={float(n8['tp2_vs_tp1_pf_speedup']):.3f}x "
                        f"({_fmt_num(n8.get('tp2_pf_tok_s'))} tok/s), "
                        f"decode={float(n8['tp2_vs_tp1_dec_speedup']):.3f}x "
                        f"({_fmt_num(n8.get('tp2_dec_tok_s'))} tok/s)"
                    ),
                    "caveat": "",
                })

    if isinstance(data.get("part2_muse_3xtp2_dp"), dict):
        p3 = data["part2_muse_3xtp2_dp"]
        dm = p3.get("deployment_matrix_vs_6x_tp1_dp") if isinstance(p3.get("deployment_matrix_vs_6x_tp1_dp"), dict) else {}
        if _is_num(dm.get("tp2_3x_slots1_3slot_goodput_tok_s")):
            highlights.append({
                "group": "Muse-Glimmer-1.5 Multi-GPU & Chaos",
                "rel_path": rel_path,
                "label": "3x TP2 DP (6x B70)",
                "summary": (
                    f"3-slot goodput={_fmt_num(dm.get('tp2_3x_slots1_3slot_goodput_tok_s'))} tok/s, "
                    f"resets={p3.get('resets_post')}, orphans={len(p3.get('orphans_after_exit') or [])}"
                ),
                "caveat": "TP2 is single-slot per replica (slots=1) vs 6x TP1 48-slot DP",
            })

    if isinstance(data.get("head_to_head_highlights"), dict) and isinstance(data.get("arms"), dict):
        h2h = data["head_to_head_highlights"]
        tot = data.get("totals") if isinstance(data.get("totals"), dict) else {}
        u6_p50 = h2h.get("u6_t2_ttft_p50_ms") if isinstance(h2h.get("u6_t2_ttft_p50_ms"), dict) else {}
        u6_c = h2h.get("u6_t2_cached_pct") if isinstance(h2h.get("u6_t2_cached_pct"), dict) else {}
        u6_d = h2h.get("u6_t2_agg_decode_tok_s") if isinstance(h2h.get("u6_t2_agg_decode_tok_s"), dict) else {}
        u6_d3 = h2h.get("u6_t3_agg_decode_tok_s") if isinstance(h2h.get("u6_t3_agg_decode_tok_s"), dict) else {}
        u12_c = h2h.get("u12_t2_cached_pct") if isinstance(h2h.get("u12_t2_cached_pct"), dict) else {}
        u12_d = h2h.get("u12_t2_agg_decode_tok_s") if isinstance(h2h.get("u12_t2_agg_decode_tok_s"), dict) else {}
        st = h2h.get("sticky_hits_vs_fallbacks") if isinstance(h2h.get("sticky_hits_vs_fallbacks"), dict) else {}
        s4_st = st.get("6x_tp1_s4") if isinstance(st.get("6x_tp1_s4"), dict) else {}
        s1_st = st.get("6x_tp1_s1") if isinstance(st.get("6x_tp1_s1"), dict) else {}
        tp2_st = st.get("3x_tp2_s1") if isinstance(st.get("3x_tp2_s1"), dict) else {}
        tp2_rej = data.get("tp2_slots4_plan_rejection") if isinstance(data.get("tp2_slots4_plan_rejection"), dict) else {}
        s_parts = [
            (
                f"pass={tot.get('pass_count')}/{tot.get('total_requests')} "
                f"(bleed={tot.get('cross_bleed_count', 0)}, faults={tot.get('journal_fault_delta', 0)})"
            ),
            (
                f"u6/T2: 6x_s4={_fmt_num(u6_p50.get('6x_tp1_s4'))} ms ({_fmt_num(u6_c.get('6x_tp1_s4'))}% cached, "
                f"{_fmt_num(u6_d.get('6x_tp1_s4'))} tok/s) vs 6x_s1={_fmt_num(u6_p50.get('6x_tp1_s1'))} ms "
                f"({_fmt_num(u6_c.get('6x_tp1_s1'))}%, {_fmt_num(u6_d.get('6x_tp1_s1'))} tok/s) vs "
                f"3x_tp2={_fmt_num(u6_p50.get('3x_tp2_s1'))} ms ({_fmt_num(u6_c.get('3x_tp2_s1'))}%, "
                f"{_fmt_num(u6_d.get('3x_tp2_s1'))} tok/s)"
            ),
            f"u6/T3 decode: s4={_fmt_num(u6_d3.get('6x_tp1_s4'))} vs s1={_fmt_num(u6_d3.get('6x_tp1_s1'))} vs tp2={_fmt_num(u6_d3.get('3x_tp2_s1'))} tok/s",
            f"u12/T2: s4={_fmt_num(u12_c.get('6x_tp1_s4'))}% cached ({_fmt_num(u12_d.get('6x_tp1_s4'))} tok/s)",
            (
                f"sticky(hit/fb): s4={s4_st.get('hits')}/{s4_st.get('fallbacks')}, "
                f"s1={s1_st.get('hits')}/{s1_st.get('fallbacks')}, "
                f"tp2={tp2_st.get('hits')}/{tp2_st.get('fallbacks')}"
            ),
        ]
        cav_parts = []
        if isinstance(h2h.get("slots1_zero_cache_explanation"), str) and h2h["slots1_zero_cache_explanation"].strip():
            cav_parts.append("#811 slots=1 HC=256 self-eviction (~189 MiB/snapshot, 2 > 256 -> 0.0% cached on both slots=1 arms)")
        if tp2_rej.get("returncode") is not None:
            cav_parts.append(f"TP2 --slots 4 rejected rc={tp2_rej['returncode']}")
        highlights.append({
            "group": "Muse-Glimmer-1.5 Multi-GPU & Chaos",
            "rel_path": rel_path,
            "label": "6x TP1 (s1/s4) vs 3x TP2 (s1) Sticky Coding H2H",
            "summary": "; ".join(s_parts),
            "caveat": "; ".join(cav_parts),
        })

    # 4b. LFM2.5-24B-A2B (6x B70 Burst & DSpark A/B) — fully derived from measured finish/pass/ratios (#799 c10 / #805 c7)
    if (
        isinstance(data.get("part1a_1x_card4_http_plain"), dict)
        and isinstance(data.get("part1b_1x_card4_direct_engine_dspark_ab"), dict)
        and isinstance(data.get("part2_6x_tp1_managed_b70d_bursts"), dict)
    ):
        p1a = data["part1a_1x_card4_http_plain"]
        p1b = data["part1b_1x_card4_direct_engine_dspark_ab"]
        p2 = data["part2_6x_tp1_managed_b70d_bursts"]
        b1536 = (p2.get("burst24_max1536") or {}).get("burst24") if isinstance(p2.get("burst24_max1536"), dict) else {}
        b384_1 = (p2.get("burst24_max384_run1") or {}).get("burst24") if isinstance(p2.get("burst24_max384_run1"), dict) else {}
        b384_2 = (p2.get("burst24_max384_run2") or {}).get("burst24") if isinstance(p2.get("burst24_max384_run2"), dict) else {}
        sig2 = (p2.get("burst24_max1536") or {}).get("sigterm") if isinstance(p2.get("burst24_max1536"), dict) else {}
        sig1 = p1a.get("sigterm") if isinstance(p1a.get("sigterm"), dict) else {}
        t1a = p1a.get("turns") if isinstance(p1a.get("turns"), dict) else {}
        t4k = t1a.get("4k") if isinstance(t1a.get("4k"), dict) else {}
        t16k = t1a.get("16k") if isinstance(t1a.get("16k"), dict) else {}
        s_parts: list[str] = []
        cav_parts: list[str] = []

        if _is_num(b384_1.get("agg_decode_goodput_tok_s")) and _is_num(b384_2.get("agg_decode_goodput_tok_s")):
            q1 = _burst_quality_stats(b384_1)
            q2 = _burst_quality_stats(b384_2)
            all_capped = (
                q1["pass_n"] == 0
                and q2["pass_n"] == 0
                and q1["total"] is not None
                and q2["total"] is not None
            )
            any_capped = (
                (q1["len_cap_n"] is not None and q1["len_cap_n"] > 0)
                or (q2["len_cap_n"] is not None and q2["len_cap_n"] > 0)
            )
            vb1_s = f"{q1['vis_bytes']} visible bytes" if q1["vis_bytes"] is not None else "visible bytes unknown"
            if all_capped:
                s_parts.append(
                    f"6x TP1 burst24 capped_gen={_fmt_num(b384_1['agg_decode_goodput_tok_s'])}/"
                    f"{_fmt_num(b384_2['agg_decode_goodput_tok_s'])} tok/s "
                    f"(max384, {q1['stop_n'] if q1['stop_n'] is not None else 'unknown'}/{q1['total']} stop, {vb1_s}, "
                    f"p50={_fmt_num(b384_1.get('per_user_decode_p50_tok_s'))}/"
                    f"{_fmt_num(b384_2.get('per_user_decode_p50_tok_s'))} tok/s, "
                    f"{b384_1.get('http_200_count')}/{b384_1.get('total_requests')} HTTP 200)"
                )
                cav_parts.append(
                    f"#805 burst24 max384 is aggregate capped raw token generation ({q1['pass_n']}/{q1['total']} pass, "
                    f"{vb1_s}), not verified goodput"
                )
            else:
                p1_s = f"{q1['pass_n']}/{q1['total']}" if q1["pass_n"] is not None and q1["total"] is not None else "unknown"
                p2_s = f"{q2['pass_n']}/{q2['total']}" if q2["pass_n"] is not None and q2["total"] is not None else "unknown"
                pt1_s = f"{q1['pass_tasks_s']:.2f}" if q1["pass_tasks_s"] is not None else "unknown"
                pt2_s = f"{q2['pass_tasks_s']:.2f}" if q2["pass_tasks_s"] is not None else "unknown"
                s_parts.append(
                    f"6x TP1 burst24 gen={_fmt_num(b384_1['agg_decode_goodput_tok_s'])}/"
                    f"{_fmt_num(b384_2['agg_decode_goodput_tok_s'])} tok/s "
                    f"(max384, pass={p1_s} & {p2_s}, "
                    f"pass_tasks={pt1_s}/{pt2_s}/s, "
                    f"{b384_1.get('http_200_count')}/{b384_1.get('total_requests')} HTTP 200)"
                )
                if any_capped:
                    cav_parts.append(
                        f"burst24 max384 partial length-caps ({q1['len_cap_n']}/{q1['total']} & {q2['len_cap_n']}/{q2['total']})"
                    )
        if _is_num(b1536.get("agg_decode_goodput_tok_s")):
            q15 = _burst_quality_stats(b1536)
            tok_ct = b1536.get("total_completion_tokens")
            tok_s = f"{int(tok_ct):,} tok" if _is_int(tok_ct) else f"{tok_ct} tok"
            pass_bits = (
                f", pass_only={q15['pass_only_tok_s']:.2f} tok/s, {q15['pass_tasks_s']:.4f} task/s"
                if q15["pass_n"] is not None
                and q15["pass_n"] > 0
                and q15["pass_only_tok_s"] is not None
                and q15["pass_tasks_s"] is not None
                else ""
            )
            st15_s = f"{q15['stop_n'] if q15['stop_n'] is not None else 'unknown'}/{q15['total']}"
            s_parts.append(
                f"sustained_gen={_fmt_num(b1536['agg_decode_goodput_tok_s'])} tok/s "
                f"(max1536, {tok_s}, stop={st15_s}, pass={q15['pass_n'] if q15['pass_n'] is not None else 'unknown'}/{q15['total']}{pass_bits})"
            )
            if q15["len_cap_n"] is not None and q15["len_cap_n"] > 0:
                po15_s = f"{q15['pass_only_tok_s']:.2f} tok/s" if q15["pass_only_tok_s"] is not None else "unknown"
                pt15_s = f"{q15['pass_tasks_s']:.4f} task/s" if q15["pass_tasks_s"] is not None else "unknown"
                cav_parts.append(
                    f"max1536 has {q15['pass_n']}/{q15['total']} pass + {q15['len_cap_n']}/{q15['total']} length-capped "
                    f"(pass-only {po15_s}, {pt15_s})"
                )
        if _is_num(t4k.get("sustained_decode_tok_s_excl_first")) and _is_num(t16k.get("sustained_decode_tok_s_excl_first")):
            ast4 = t4k.get("ast_verdict") if isinstance(t4k.get("ast_verdict"), dict) else {}
            ast16 = t16k.get("ast_verdict") if isinstance(t16k.get("ast_verdict"), dict) else {}
            s_parts.append(
                f"1x Card-4 AST-verified plain={_fmt_num(t4k['sustained_decode_tok_s_excl_first'])} (4K) / "
                f"{_fmt_num(t16k['sustained_decode_tok_s_excl_first'])} (16K) tok/s "
                f"(AST {ast4.get('vectors_passed')}/{ast4.get('vectors_checked')} & "
                f"{ast16.get('vectors_passed')}/{ast16.get('vectors_checked')} PASS)"
            )
        if _is_num(sig2.get("sigterm_to_exit_s")):
            hyg = data.get("hygiene") if isinstance(data.get("hygiene"), dict) else {}
            s_parts.append(
                f"SIGTERM={float(sig2['sigterm_to_exit_s']):.3f}s (1x {sig1.get('sigterm_to_exit_s')}s, "
                f"faults={hyg.get('journal_fault_delta', 0)})"
            )

        comps = p1b.get("comparison") if isinstance(p1b.get("comparison"), list) else []
        if comps:
            dec_ratios = [float(c["decode_speedup_x"]) for c in comps if isinstance(c, dict) and _is_num(c.get("decode_speedup_x"))]
            sp_bits = [
                f"{c.get('rung')}: dec={_fmt_num(c.get('decode_speedup_x'))}x/pf={_fmt_num(c.get('prefill_speedup_x'))}x"
                for c in comps
                if isinstance(c, dict)
            ]
            any_mismatch = any(isinstance(c, dict) and c.get("exact_token_parity") is False for c in comps)
            if dec_ratios and all(r < 1.0 for r in dec_ratios):
                rel_lbl = "slower than plain"
            elif dec_ratios and all(r >= 1.0 for r in dec_ratios):
                rel_lbl = "faster/parity vs plain"
            else:
                rel_lbl = "mixed vs plain"
            # #799 c11: always disclose internal summary-row scope until complete paired raw run records are reconciled.
            scope_note = " [summary-row internal consistency; no reconciled raw paired per-run arrays]"
            cav_parts.append(
                f"direct DSpark k=5 {rel_lbl} ({', '.join(sp_bits)})"
                + (" with exact_token_parity=False under balanced p_min=0.000" if any_mismatch else "")
                + scope_note
            )
        highlights.append({
            "group": "LFM2.5-24B-A2B (6x B70 Burst & DSpark A/B)",
            "rel_path": rel_path,
            "label": "6x TP1 Burst24 & 1x Plain / DSpark A/B",
            "summary": "; ".join(s_parts),
            "caveat": "; ".join(cav_parts),
        })

    # 4b-ii. Wave FQ/FR LFM2.5 #813 Thinking-Off, Managed DSpark & 6x TP1 Plain Burst24 (#805 c9 / #813 c3)
    if (
        isinstance(data.get("part1_card4_thinking_off_clean_ast"), dict)
        and isinstance(data.get("part2_card4_dspark_managed_daemon"), dict)
        and isinstance(data.get("part3_6x_tp1_verified_goodput"), dict)
    ):
        p1 = data["part1_card4_thinking_off_clean_ast"]
        p2 = data["part2_card4_dspark_managed_daemon"]
        p3 = data["part3_6x_tp1_verified_goodput"]
        cases = p1.get("cases") if isinstance(p1.get("cases"), dict) else {}
        off_cases = [c for c in cases.values() if isinstance(c, dict) and c.get("expect_thinking_off") is True]
        ctrl_cases = [c for c in cases.values() if isinstance(c, dict) and c.get("expect_thinking_off") is False]
        off_ast_pass = sum(
            1 for c in off_cases
            if isinstance(c.get("ast_verdict"), dict) and c["ast_verdict"].get("status") == "PASS"
        )
        dcase = p2.get("case") if isinstance(p2.get("case"), dict) else {}
        d_ast = dcase.get("ast_verdict") if isinstance(dcase.get("ast_verdict"), dict) else {}
        b3 = p3.get("burst24") if isinstance(p3.get("burst24"), dict) else {}
        qb3 = _burst_quality_stats(b3) if b3 else {}
        sig3 = p3.get("sigterm") if isinstance(p3.get("sigterm"), dict) else {}
        hyg = data.get("hygiene") if isinstance(data.get("hygiene"), dict) else {}

        s_parts = [
            (
                f"Card-4 #813: {off_ast_pass}/{len(off_cases)} explicit-off AST PASS "
                f"+ {len(ctrl_cases)} thinking control "
                f"(off decode={'/'.join(_fmt_num(c.get('sustained_decode_tok_s_excl_first')) for c in off_cases)} tok/s, rsn=0)"
            ),
            (
                f"Card-4 managed --draft DSpark={_fmt_num(dcase.get('sustained_decode_tok_s_excl_first'))} tok/s "
                f"({_fmt_num(p2.get('plain_vs_dspark_decode_speedup_x'))}x, "
                f"exact_text_match={p2.get('plain_vs_dspark_exact_text_match')}, "
                f"AST {d_ast.get('vectors_passed')}/{d_ast.get('vectors_checked')} PASS)"
            ),
        ]
        if b3:
            po_s = f"{qb3['pass_only_tok_s']:.2f} tok/s" if qb3.get("pass_only_tok_s") is not None else "unknown"
            pt_s = f"{qb3['pass_tasks_s']:.3f} tasks/s" if qb3.get("pass_tasks_s") is not None else "unknown"
            s_parts.append(
                f"6x TP1 plain burst24={_fmt_num(b3.get('agg_decode_goodput_tok_s'))} tok/s total / "
                f"{po_s} pass-only ({pt_s}, {b3.get('http_200_count')}/{b3.get('total_requests')} HTTP 200, "
                f"rsn_empty={b3.get('reasoning_empty_count')}/{b3.get('total_requests')}, "
                f"stop={qb3.get('stop_n')}/{qb3.get('total')}, pass={qb3.get('pass_n')}/{qb3.get('total')}, "
                f"len_cap={qb3.get('len_cap_n')}, usr_p50={_fmt_num(b3.get('per_user_decode_p50_tok_s'))} tok/s)"
            )
        if _is_num(sig3.get("sigterm_to_exit_s")):
            s_parts.append(f"SIGTERM={float(sig3['sigterm_to_exit_s']):.3f}s (faults={hyg.get('journal_fault_delta', 0)})")

        cav_parts = [
            f"#813 Card-4 has {len(off_cases)} explicit-off AST-verified answers + {len(ctrl_cases)} default thinking control (not 4 no-thinking answers)",
            "4K repo note (ct=28, 105B raw tool-call text) is not executed code or tool oracle",
        ]
        if b3 and not qb3.get("has_ast_or_code"):
            cav_parts.append(
                f"#805 6x burst24 retains class/finish/bytes/heuristic pass only (no burst code/AST); "
                f"{_fmt_num(b3.get('agg_decode_goodput_tok_s'))} tok/s includes {qb3.get('len_cap_n')} length-capped row "
                f"(pass-only {_fmt_num(qb3.get('pass_only_tok_s'))} tok/s)"
            )
        highlights.append({
            "group": "LFM2.5-24B-A2B (6x B70 Burst & DSpark A/B)",
            "rel_path": rel_path,
            "label": "Wave FQ/FR #813 Thinking-Off, Managed DSpark & 6x TP1 Plain",
            "summary": "; ".join(s_parts),
            "caveat": "; ".join(cav_parts),
        })

    # 4b-iii. LFM2.5-24B-A2B 6x TP1 DSpark Verified Goodput, Chaos & k=7 vs k=5 Root Cause
    if (
        isinstance(data.get("terse_burst24_suite_meta"), dict)
        and isinstance(data.get("burst24_r1"), dict)
        and isinstance(data.get("burst24_explicit_r1"), dict)
    ):
        tmeta = data["terse_burst24_suite_meta"]
        emeta = data.get("explicit_spec_6x_meta") if isinstance(data.get("explicit_spec_6x_meta"), dict) else {}
        b_exp = data["burst24_explicit_r1"]
        b_r1 = data["burst24_r1"]
        b_r2 = data.get("burst24_r2") if isinstance(data.get("burst24_r2"), dict) else {}
        b_rst = data.get("burst24_rst") if isinstance(data.get("burst24_rst"), dict) else {}
        b_post = data.get("post_chaos_6req") if isinstance(data.get("post_chaos_6req"), dict) else {}
        base_ref = data.get("prior_plain_6x_baseline_4d11d6c4e") if isinstance(data.get("prior_plain_6x_baseline_4d11d6c4e"), dict) else {}
        hyg = data.get("hygiene") if isinstance(data.get("hygiene"), dict) else {}
        sig_t = tmeta.get("sigterm") if isinstance(tmeta.get("sigterm"), dict) else {}
        q_exp = _burst_quality_stats(b_exp)
        q_r1 = _burst_quality_stats(b_r1)

        s_parts = [
            (
                f"explicit-spec 6x TP1={_fmt_num(b_exp.get('agg_decode_goodput_tok_s'))} tok/s total & pass-only "
                f"({b_exp.get('ast_ok_count')}/{b_exp.get('total_requests')} ast_ok, "
                f"{_fmt_num(b_exp.get('pass_only_tasks_per_s'), 3)} tasks/s, "
                f"usr_p50={_fmt_num(b_exp.get('per_user_decode_p50_tok_s'))} tok/s, "
                f"implied_6x={_fmt_num(emeta.get('implied_6x_steady_state_decode_tok_s'))} tok/s)"
            ),
            (
                f"terse burst24 (k=7): r1={_fmt_num(b_r1.get('agg_decode_goodput_tok_s'))} total / "
                f"{_fmt_num(b_r1.get('pass_only_decode_tok_s'))} pass-only ({q_r1.get('pass_n')}/{q_r1.get('total')} pass, "
                f"{_fmt_num(b_r1.get('pass_only_tasks_per_s'), 3)} tasks/s)"
                + (
                    f", r2={_fmt_num(b_r2.get('agg_decode_goodput_tok_s'))}/{_fmt_num(b_r2.get('pass_only_decode_tok_s'))}"
                    if b_r2 else ""
                )
            ),
        ]
        if b_rst:
            s_parts.append(
                f"chaos={_fmt_num(b_rst.get('agg_decode_goodput_tok_s'))}/{_fmt_num(b_rst.get('pass_only_decode_tok_s'))} tok/s "
                f"({b_rst.get('http_200_count')}/{b_rst.get('normal_requests')} survivors, "
                f"{b_rst.get('pass_count')}/{b_rst.get('normal_requests')} pass, "
                f"{b_rst.get('rst_sent_count')} RSTs, post_chaos={b_post.get('pass_count')}/{b_post.get('total_requests')} pass, "
                f"drift={_fmt_num(tmeta.get('vram_post_rst_to_post_recovery_drift_gib'), 3)} GiB)"
            )
        if _is_num(sig_t.get("sigterm_to_exit_s")):
            s_parts.append(f"SIGTERM={float(sig_t['sigterm_to_exit_s']):.3f}s (faults={hyg.get('journal_fault_delta', 0)})")

        ratio_vs_plain = (
            float(b_r1["agg_decode_goodput_tok_s"]) / float(base_ref["agg_decode_goodput_tok_s"])
            if _is_num(b_r1.get("agg_decode_goodput_tok_s")) and _is_num(base_ref.get("agg_decode_goodput_tok_s")) and float(base_ref["agg_decode_goodput_tok_s"]) > 0.0
            else None
        )
        cav_parts = [
            (
                "Prompt-dependent DSpark gain: default k=7 p_min=0.000 hits al=7.91 (98.7%) on explicit-spec code "
                f"but regresses on terse burst24 ({_fmt_num(b_r1.get('agg_decode_goodput_tok_s'))} vs plain "
                f"{_fmt_num(base_ref.get('agg_decode_goodput_tok_s'))}"
                + (f", {ratio_vs_plain:.2f}x" if ratio_vs_plain is not None else "")
                + ") at al=4.09-4.76 (44.3-53.7% accept; break-even al~4.7-4.8; k=5 helps terse +3.8%/+5.0%)"
            ),
            "b24_03_SA diverged from plain greedy stop (194) to length (512) under both k=7 and k=5",
        ]
        if not q_exp.get("all_rows_code_retained"):
            cav_parts.append(
                f"#805 explicit-spec burst is a separate detailed class-prompt workload recording ast_ok={q_exp.get('ast_pass_n')}/{q_exp.get('total')} "
                "without raw response_text or per-method execution vector retention; terse burst rows are heuristic stop/length only"
            )
        highlights.append({
            "group": "LFM2.5-24B-A2B (6x B70 Burst & DSpark A/B)",
            "rel_path": rel_path,
            "label": "6x TP1 DSpark Explicit-Spec Goodput, Terse Chaos & k=7 vs k=5",
            "summary": "; ".join(s_parts),
            "caveat": "; ".join(cav_parts),
        })

    # 4b-iv. 6x B70 Pure-AST Verified Goodput Table (Qwen4, Inkling-2-Mini, Muse-1.5, DeepSeek-V4.1 EP6, etc.)
    if (
        not isinstance(data.get("terse_burst24_suite_meta"), dict)
        and not isinstance(data.get("scaling_ladder_summary"), list)
        and not isinstance(data.get("muse_scaling_ladder_summary"), list)
    ):
        ast_bursts = [
            (k, v)
            for k, v in data.items()
            if str(k).startswith("burst")
            and isinstance(v, dict)
            and isinstance(v.get("requests"), list)
            and "ast_ok_count" in v
        ]
        if ast_bursts:
            model_s = str(data.get("model") or "")
            m_low = model_s.lower()
            if "qwen4" in m_low or "qwen4" in name_low:
                grp = "Qwen4-35B-A3B-XeBit4 (6x B70 Burst & 96-Req Chaos)"
                lbl = "6x TP1 Pure-AST Verified Goodput (s8, DBlaze-V4)"
            elif "inkling" in m_low or "inkling" in name_low:
                grp = "Inkling-2-Mini (6x B70 Burst & Chaos)"
                lbl = "6x TP1 AST-Verified Goodput (s8/s16) & Card-4 #813"
            elif "muse" in m_low or "muse" in name_low:
                grp = "Muse-Glimmer-1.5 Multi-GPU & Chaos"
                lbl = "6x TP1 Pure-AST Verified Goodput (s8, kv=f16)"
            elif "deepseek" in m_low or "dsv41" in name_low:
                grp = "DeepSeek-V4.1 (6x EP6 & 4x EP4)"
                lbl = "6x EP6 748B Pure-AST Verified Goodput (s64, fp4 KV)"
            else:
                grp = "6x B70 Pure-AST Verified Goodput"
                lbl = _sanitize_md_text(f"6x B70 AST-Verified Goodput ({model_s or Path(rel_path).stem})", 64)

            s_parts: list[str] = []
            cav_parts: list[str] = []
            tot_reqs = 0
            tot_ast = 0
            tot_rsn0 = 0
            rsn0_known = True
            tot_think_tags = 0
            think_tags_known = True
            all_code_retained = True
            has_strict_rsn0_field = False
            tot_strict_rsn0 = 0

            # Optional Card-4 #813 anchor (e.g. Inkling-2-Mini)
            p1_anc = data.get("part1_card4_thinking_off_anchor")
            if isinstance(p1_anc, dict) and isinstance(p1_anc.get("cases"), dict):
                cases = p1_anc["cases"]
                off_c = [c for c in cases.values() if isinstance(c, dict) and c.get("expect_thinking_off") is True]
                ctrl_c = [c for c in cases.values() if isinstance(c, dict) and c.get("expect_thinking_off") is False]
                off_ast = sum(
                    1 for c in off_c
                    if isinstance(c.get("ast_verdict"), dict) and c["ast_verdict"].get("status") == "PASS"
                )
                if off_c and ctrl_c:
                    o0, c0 = off_c[0], ctrl_c[0]
                    s_parts.append(
                        f"Card-4 #813: {off_ast}/{len(off_c)} off-aliases AST PASS (ct {o0.get('completion_tokens')} vs ctrl {c0.get('completion_tokens')}, "
                        f"rsn_chars {o0.get('reasoning_chars')} vs {c0.get('reasoning_chars')})"
                    )

            for bk, bv in ast_bursts:
                qb = _burst_quality_stats(bv)
                n_b = qb["total"] or 0
                tot_reqs += n_b
                tot_ast += qb["ast_pass_n"]
                if _is_int(bv.get("reasoning_empty_count")):
                    rsn0_n = int(bv["reasoning_empty_count"])
                    tot_rsn0 += rsn0_n
                    rsn0_b_s = f"{rsn0_n}/{n_b}"
                else:
                    rsn0_known = False
                    rsn0_b_s = f"unknown/{n_b}"
                if _is_int(bv.get("think_tag_count")):
                    tot_think_tags += int(bv["think_tag_count"])
                else:
                    think_tags_known = False
                if _is_int(bv.get("strict_rsn0_pass_count")):
                    has_strict_rsn0_field = True
                    tot_strict_rsn0 += int(bv["strict_rsn0_pass_count"])
                if not qb["all_rows_code_retained"]:
                    all_code_retained = False
                po_s = f"{_fmt_num(qb['pass_only_tok_s'])} tok/s" if qb["pass_only_tok_s"] is not None else "unknown"
                pt_s = f"{qb['pass_tasks_s']:.3f} tasks/s" if qb["pass_tasks_s"] is not None else "unknown"
                s_parts.append(
                    f"{bk}={_fmt_num(bv.get('agg_decode_goodput_tok_s'))} tok/s total / {po_s} pass-only "
                    f"({pt_s}, ast_ok={qb['ast_pass_n']}/{n_b}, rsn0={rsn0_b_s}, "
                    f"usr_p50={_fmt_num(bv.get('per_user_decode_p50_tok_s'))} tok/s, TTFT p95={_fmt_num(bv.get('ttft_p95_ms'))} ms)"
                )

            sig_bits: list[str] = []
            for mk in ("server_meta", "part2_6x_s8_meta", "part3_6x_s16_meta"):
                mv = data.get(mk)
                if isinstance(mv, dict) and isinstance(mv.get("sigterm"), dict) and _is_num(mv["sigterm"].get("sigterm_to_exit_s")):
                    sig_bits.append(f"{float(mv['sigterm']['sigterm_to_exit_s']):.3f}s")
            hyg = data.get("hygiene") if isinstance(data.get("hygiene"), dict) else {}
            faults_s = str(int(hyg["journal_fault_delta"])) if _is_int(hyg.get("journal_fault_delta")) else "unknown"
            rsn0_tot_s = f"{tot_rsn0}/{tot_reqs}" if rsn0_known else f"unknown/{tot_reqs}"
            think_tot_s = str(tot_think_tags) if think_tags_known else "unknown"
            s_parts.append(
                f"total={tot_ast}/{tot_reqs} ast_ok, rsn0={rsn0_tot_s}, think_tags={think_tot_s}"
                + (f", SIGTERM={'/'.join(sig_bits)}" if sig_bits else "")
                + f", faults={faults_s}"
            )

            # VRAM drift across bursts sharing a single server_meta
            if isinstance(data.get("server_meta"), dict) and len(ast_bursts) >= 2:
                v0 = ast_bursts[0][1].get("fdinfo_after_total_gib")
                v1 = ast_bursts[-1][1].get("fdinfo_after_total_gib")
                if _is_num(v0) and _is_num(v1):
                    s_parts.append(f"vram_drift={float(v1) - float(v0):.3f} GiB")

            # #805 c10/c11 & #799 c12 honest scope, unknown-vs-zero telemetry & observed think-tag disclosures
            if not all_code_retained:
                cav_parts.append(
                    "#805 short templated Python class AST workload (ast.parse+class-name checks; "
                    "rows retain ast_ok/ast_reason without raw per-reply source text or per-method execution vectors; "
                    "different prompt suite from prior heuristic/capped runs)"
                )
            think_leak_prose = f"{tot_think_tags} <think> leaks" if think_tags_known else "unknown <think> leaks"
            if isinstance(data.get("thinking_off_disclosure"), str) and data["thinking_off_disclosure"].strip():
                cav_parts.append(_sanitize_md_text(data["thinking_off_disclosure"], 220))
                if think_tags_known and tot_think_tags > 0:
                    cav_parts.append(f"observed {tot_think_tags} <think> leaks across burst rows")
            elif has_strict_rsn0_field and tot_strict_rsn0 < tot_reqs:
                if rsn0_known and tot_rsn0 < tot_reqs:
                    rsn_reason = f"{tot_reqs - tot_rsn0}/{tot_reqs} non-zero reasoning_content"
                elif rsn0_known and tot_rsn0 == tot_reqs:
                    rsn_reason = "strict composite gate failure with zero reasoning_content (AST/stop/pass/think-tag)"
                else:
                    rsn_reason = "reasoning_content unknown"
                cav_parts.append(f"strict_rsn0={tot_strict_rsn0}/{tot_reqs} ({rsn_reason}; {think_leak_prose})")
            elif think_tags_known and tot_think_tags > 0:
                cav_parts.append(f"observed {tot_think_tags} <think> leaks across burst rows")
            if isinstance(p1_anc, dict) and isinstance(p1_anc.get("cases"), dict):
                any_preview_only = any(
                    isinstance(c, dict) and "response_preview" in c and not isinstance(c.get("response_text"), str)
                    for c in p1_anc["cases"].values()
                )
                if any_preview_only:
                    cav_parts.append("Card-4 anchor retains clipped response_preview (not full source text)")

            highlights.append({
                "group": grp,
                "rel_path": rel_path,
                "label": lbl,
                "summary": "; ".join(s_parts),
                "caveat": "; ".join(cav_parts),
            })

    # 4b-v. Wave FV live b70d --spec seal + 4x B70 EP4 vs 6x EP6 748B AST scaling
    if (
        isinstance(data.get("part1_wavefv_b70d_spec_proof"), dict)
        and isinstance(data.get("part2_4x_b70_ep4_meta"), dict)
        and isinstance(data.get("ep6_vs_ep4_h2h_comparison"), dict)
    ):
        p1 = data["part1_wavefv_b70d_spec_proof"]
        p2 = data["part2_4x_b70_ep4_meta"]
        h2h = data["ep6_vs_ep4_h2h_comparison"]
        b32 = data.get("ep4_burst32_ast") if isinstance(data.get("ep4_burst32_ast"), dict) else {}
        b64 = data.get("ep4_burst64_ast") if isinstance(data.get("ep4_burst64_ast"), dict) else {}
        pre_c = p1.get("spec5_pre_invalid_switch") if isinstance(p1.get("spec5_pre_invalid_switch"), dict) else {}
        rej_c = p1.get("invalid_spec8_server_rejection") if isinstance(p1.get("invalid_spec8_server_rejection"), dict) else {}
        post_c = rej_c.get("post_rejection_case") if isinstance(rej_c.get("post_rejection_case"), dict) else {}
        h32 = h2h.get("burst32_ast") if isinstance(h2h.get("burst32_ast"), dict) else {}
        h64 = h2h.get("burst64_ast") if isinstance(h2h.get("burst64_ast"), dict) else {}
        sig2 = p2.get("sigterm") if isinstance(p2.get("sigterm"), dict) else {}
        hyg = data.get("hygiene") if isinstance(data.get("hygiene"), dict) else {}

        q32 = _burst_quality_stats(b32) if b32 else {}
        q64 = _burst_quality_stats(b64) if b64 else {}
        tot_ast = (q32.get("ast_pass_n", 0) or 0) + (q64.get("ast_pass_n", 0) or 0)
        tot_req = (q32.get("total", 0) or 0) + (q64.get("total", 0) or 0)
        tot_rsn0 = (int(b32["reasoning_empty_count"]) if _is_int(b32.get("reasoning_empty_count")) else 0) + (
            int(b64["reasoning_empty_count"]) if _is_int(b64.get("reasoning_empty_count")) else 0
        )
        drift_s = (
            f", vram_drift={float(b64['fdinfo_after_total_gib']) - float(b32['fdinfo_after_total_gib']):.3f} GiB"
            if _is_num(b32.get("fdinfo_after_total_gib")) and _is_num(b64.get("fdinfo_after_total_gib"))
            else ""
        )
        s_parts = [
            (
                f"b70d --spec {p1.get('requested_spec')} Card-4: argv_has_spec5={p1.get('argv_has_spec5')}, "
                f"{_fmt_num(pre_c.get('sustained_decode_tok_s_excl_first'))}->{_fmt_num(post_c.get('sustained_decode_tok_s_excl_first'))} tok/s "
                f"(24/24 AST PASS, rsn=0), spec=8 HTTP 400 same_pid={rej_c.get('same_engine_pid_survived')}"
            ),
            (
                f"4x EP4 s32 fp4: ep4_burst32_ast={_fmt_num(b32.get('agg_decode_goodput_tok_s'))} tok/s "
                f"({_fmt_num(b32.get('pass_only_tasks_per_s'), 3)} tasks/s), "
                f"ep4_burst64_ast={_fmt_num(b64.get('agg_decode_goodput_tok_s'))} tok/s "
                f"({_fmt_num(b64.get('pass_only_tasks_per_s'), 3)} tasks/s), "
                f"{tot_ast}/{tot_req} ast_ok, {tot_rsn0}/{tot_req} rsn0{drift_s}"
            ),
            (
                f"6x EP6 vs 4x EP4: {_fmt_num(h32.get('ep6_over_ep4_speedup'))}x "
                f"({_fmt_num(h32.get('ep6_agg_tok_s'))} vs {_fmt_num(h32.get('ep4_agg_tok_s'))}) & "
                f"{_fmt_num(h64.get('ep6_over_ep4_speedup'))}x "
                f"({_fmt_num(h64.get('ep6_agg_tok_s'))} vs {_fmt_num(h64.get('ep4_agg_tok_s'))}) for 1.5x cards"
            ),
        ]
        if _is_num(sig2.get("sigterm_to_exit_s")):
            s_parts.append(f"SIGTERM={float(sig2['sigterm_to_exit_s']):.3f}s (faults={hyg.get('journal_fault_delta', 0)})")
        cav_parts = [
            "#805 short templated Python class AST workload (ast.parse+class-name checks; rows retain ast_ok/ast_reason without raw per-reply source text or per-method execution vectors)",
            "EP6 comparison figures reference sibling receipt dsv41-ep6-ast-verified-goodput-turind8.json; superlinear 3.28x-4.11x scaling reflects +64 GiB VRAM eliminating EP4 Tier-3 NVMe expert offload",
        ]
        highlights.append({
            "group": "DeepSeek-V4.1 (6x EP6 & 4x EP4)",
            "rel_path": rel_path,
            "label": "Wave FV b70d --spec Seal & 4x EP4 vs 6x EP6 748B AST Scaling",
            "summary": "; ".join(s_parts),
            "caveat": "; ".join(cav_parts),
        })

    # 4b-vi. Matched 1x->2x->4x->6x TP1 DP scaling ladders (Qwen4+DBlaze-V4 & Muse-Glimmer-1.5)
    ladder_hl_key = (
        "scaling_ladder_summary"
        if isinstance(data.get("scaling_ladder_summary"), list) and data["scaling_ladder_summary"]
        else ("muse_scaling_ladder_summary" if isinstance(data.get("muse_scaling_ladder_summary"), list) and data["muse_scaling_ladder_summary"] else None)
    )
    if ladder_hl_key is not None and isinstance(data.get("rung_1x_meta"), dict):
        is_muse_ladder = ladder_hl_key == "muse_scaling_ladder_summary"
        ladder = [r for r in data[ladder_hl_key] if isinstance(r, dict)]
        rung_parts: list[str] = []
        tot_reqs_l = 0
        new_reqs_l = 0
        ref_reqs_l = 0
        tot_ast_l = 0
        tot_rsn0_l = 0
        rsn0_known_l = True
        usr_p50s: list[float] = []
        tasks_ps: list[float] = []
        observed_cards_l: list[int] = []
        for r in ladder:
            cards_n = r.get("cards")
            if _is_int(cards_n):
                observed_cards_l.append(int(cards_n))
            agg_s = _fmt_num(r.get("agg_tok_s"))
            sp_s = f"{float(r['speedup_vs_1x']):.2f}x" if _is_num(r.get("speedup_vs_1x")) else "unknown"
            eff_s = f"{float(r['efficiency_pct']):.1f}%" if _is_num(r.get("efficiency_pct")) else "unknown"
            ast_str = str(r.get("ast_pass") or "unknown")
            rsn_str = str(r.get("rsn0") or "unknown")
            if "/" in ast_str:
                a_p, t_p = ast_str.split("/", 1)
                if a_p.isdigit() and t_p.isdigit():
                    tot_ast_l += int(a_p)
                    tot_reqs_l += int(t_p)
                    if cards_n == 6:
                        ref_reqs_l += int(t_p)
                    else:
                        new_reqs_l += int(t_p)
            if "/" in rsn_str:
                r_p = rsn_str.split("/", 1)[0]
                if r_p.isdigit():
                    tot_rsn0_l += int(r_p)
                else:
                    rsn0_known_l = False
            else:
                rsn0_known_l = False
            if _is_num(r.get("usr_p50_tok_s")):
                usr_p50s.append(float(r["usr_p50_tok_s"]))
            if _is_num(r.get("tasks_per_s")):
                tasks_ps.append(float(r["tasks_per_s"]))
            tag = "6x ref" if cards_n == 6 else f"{cards_n}x"
            rung_parts.append(f"{tag}={agg_s} tok/s ({sp_s}, {eff_s}, {ast_str} ast_ok)")
        sig_l = [
            f"{float(data[mk]['sigterm']['sigterm_to_exit_s']):.3f}s"
            for mk in ("rung_1x_meta", "rung_2x_meta", "rung_4x_meta")
            if isinstance(data.get(mk), dict) and isinstance(data[mk].get("sigterm"), dict) and _is_num(data[mk]["sigterm"].get("sigterm_to_exit_s"))
        ]
        hyg = data.get("hygiene") if isinstance(data.get("hygiene"), dict) else {}
        faults_l = str(int(hyg["journal_fault_delta"])) if _is_int(hyg.get("journal_fault_delta")) else "unknown"
        usr_range = f"{min(usr_p50s):.2f}-{max(usr_p50s):.2f} tok/s" if usr_p50s else "unknown"
        rsn0_l_s = f"{tot_rsn0_l}/{tot_reqs_l}" if rsn0_known_l else f"unknown/{tot_reqs_l}"
        tasks_bit = f", tasks/s={tasks_ps[0]:.3f}->{tasks_ps[-1]:.3f}" if len(tasks_ps) >= 2 else ""
        split_bit = f"({new_reqs_l} new + {ref_reqs_l} ref 6x)" if ref_reqs_l > 0 else f"({new_reqs_l} new)"
        ladder_complete_l = observed_cards_l == [1, 2, 4, 6]
        rung_span_lbl = "1x->2x->4x->6x" if ladder_complete_l else ("->".join(f"{c}x" for c in observed_cards_l) or "empty")
        ladder_prefix_lbl = "Matched" if ladder_complete_l else "Partial"
        s_parts_l = [
            " -> ".join(rung_parts),
            f"total={tot_ast_l}/{tot_reqs_l} ast_ok {split_bit}, rsn0={rsn0_l_s}, usr_p50={usr_range}{tasks_bit}"
            + (f", SIGTERM={'/'.join(sig_l)}" if sig_l else "")
            + f", faults={faults_l}",
        ]
        r4_meta = data.get("rung_4x_meta") if isinstance(data.get("rung_4x_meta"), dict) else {}
        r4_mem = f"{float(r4_meta['mem_avail_min_mib']):,.1f} MiB" if _is_num(r4_meta.get("mem_avail_min_mib")) else "unknown"
        if is_muse_ladder:
            cav_parts_l = [
                "#805 short templated Python class AST workload (ast.parse+class-name checks; rows retain ast_ok/ast_reason without raw per-reply source text or per-method execution vectors; near-linear aggregate scaling under similar load, not strict matched-output ABBA)",
                "Muse ATEM maps reasoning-off to 'low' (0/208 strict rsn0, 0 leaked <think> tags); 6x ref (58e717d41) ran earlier with HC=256 vs HC=0 on 1x/2x/4x; journal_fault_delta=0 is host-scoped (dmesg unavailable)",
            ]
            if not ladder_complete_l:
                cav_parts_l.append(f"partial scaling ladder rungs={observed_cards_l} (expected [1, 2, 4, 6])")
            highlights.append({
                "group": "Muse-Glimmer-1.5 Multi-GPU & Chaos",
                "rel_path": rel_path,
                "label": f"{ladder_prefix_lbl} {rung_span_lbl} TP1 DP Scaling Ladder (Muse-Glimmer-1.5 INT4)",
                "summary": "; ".join(s_parts_l),
                "caveat": "; ".join(cav_parts_l),
            })
        else:
            cav_parts_l = [
                "#805 short templated Python class AST workload (ast.parse+class-name checks; rows retain ast_ok/ast_reason without raw per-reply source text or per-method execution vectors; different prompt suite from prior heuristic/capped runs)",
                f"6x rung references sibling receipt qwen4-35b-a3b-xebit4-6x-tp1-ast-verified-goodput-turind8.json (ref 8d462803d); 4x rung efficiency dip coincided with transient host RAM pressure (mem_min={r4_mem})",
            ]
            if not ladder_complete_l:
                cav_parts_l.append(f"partial scaling ladder rungs={observed_cards_l} (expected [1, 2, 4, 6])")
            highlights.append({
                "group": "Qwen4-35B-A3B-XeBit4 (6x B70 Burst & 96-Req Chaos)",
                "rel_path": rel_path,
                "label": f"{ladder_prefix_lbl} {rung_span_lbl} TP1 DP Scaling Ladder (DBlaze-V4)",
                "summary": "; ".join(s_parts_l),
                "caveat": "; ".join(cav_parts_l),
            })

    # 4b-vii. 1x Card-4 Long-Context #805 Coding-Agent Ladder (Qwen4 / Inkling-2-Mini 32K/64K/120K)
    if (
        isinstance(data.get("rungs"), dict)
        and data["rungs"]
        and isinstance(data.get("server_meta"), dict)
        and any(
            isinstance(rv, dict) and isinstance(rv.get("t1"), dict) and isinstance(rv.get("t2"), dict) and isinstance(rv.get("t3"), dict)
            for rv in data["rungs"].values()
        )
    ):
        rungs_d = data["rungs"]
        smeta = data["server_meta"]
        hyg = data.get("hygiene") if isinstance(data.get("hygiene"), dict) else {}
        model_l = str(data.get("model") or "").lower()
        is_ink_l = "inkling" in model_l or "inkling" in name_low
        is_lfm_l = "lfm" in model_l or "lfm" in name_low
        grp_l = (
            "Inkling-2-Mini (6x B70 Burst & Chaos)"
            if is_ink_l
            else (
                "LFM2.5-24B-A2B (Card-4 Long-Context #805 & Planar/DPAS)"
                if is_lfm_l
                else "Qwen4-35B-A3B-XeBit4 (6x B70 Burst & 96-Req Chaos)"
            )
        )
        hc_mb = smeta.get("host_cache_mb")
        req_hc_mb = smeta.get("requested_host_cache_mb")
        eff_hc = str(smeta.get("effective_host_cache") or "").strip().lower()
        ink_snap_mb = smeta.get("ink_snap_max_mb")
        if eff_hc == "off":
            hc_tag = f"HC=off (req={int(req_hc_mb)})" if _is_int(req_hc_mb) else "HC=off"
        elif _is_int(hc_mb):
            hc_tag = f"HC={int(hc_mb)}"
        elif _is_int(req_hc_mb):
            hc_tag = f"HC={int(req_hc_mb)}" + (f" ({eff_hc})" if eff_hc else "")
        else:
            hc_tag = "HC=unknown"
        if _is_int(ink_snap_mb):
            hc_tag = f"{hc_tag}, INK_SNAP_MAX_MB={int(ink_snap_mb)}"
        rung_bits: list[str] = []
        present_rungs: list[str] = []
        pass_turns = 0
        total_turns = 0
        t3_buffered_null = False
        all_zero_cached = True
        for rk in ("32k", "64k", "120k"):
            rv = rungs_d.get(rk)
            if not isinstance(rv, dict):
                continue
            present_rungs.append(rk.upper())
            t1, t2, t3 = rv.get("t1") or {}, rv.get("t2") or {}, rv.get("t3") or {}
            for tv in (t1, t2, t3):
                if isinstance(tv, dict):
                    total_turns += 1
                    if tv.get("pass") is True:
                        pass_turns += 1
                    if _is_int(tv.get("cached_tokens")) and int(tv["cached_tokens"]) > 0:
                        all_zero_cached = False
            if isinstance(t3, dict) and t3.get("sustained_decode_tok_s_excl_first") is None:
                t3_buffered_null = True
            ast_v = t2.get("ast_verdict") if isinstance(t2.get("ast_verdict"), dict) else {}
            has_dual_phantom = (
                (t3.get("first_tool_call_args_phantom_empty") is True or t3.get("first_tool_call_args_phantom_empty") == {})
                and (
                    t3.get("second_tool_call_args_exact_match") is True
                    or (isinstance(t3.get("second_tool_call_args_exact_match"), dict) and bool(t3.get("second_tool_call_args_exact_match")))
                )
            )
            target_tool_nm = (
                t3.get("tool_name")
                or (t3.get("expected_tool") or {}).get("name")
                or (t3.get("requested_tool_contract") or {}).get("name")
                or "tool"
            )
            if t3.get("pass") is True:
                t3_verdict = f"{target_tool_nm} CONTRACT_PASS"
            elif has_dual_phantom:
                n_keys = (
                    len(t3["second_tool_call_args_exact_match"])
                    if isinstance(t3.get("second_tool_call_args_exact_match"), dict)
                    else 5
                )
                t3_verdict = f"{target_tool_nm} FAIL (dual-call: tcalls[0]={{}} phantom empty, tcalls[1] exact {n_keys}-arg match)"
            elif t3.get("tool_name") is None:
                fr_t3 = t3.get("finish_reason")
                txt_t3 = str(t3.get("response_text") or "")
                if fr_t3 == "length" and "<|tool_call_index>" in txt_t3:
                    t3_verdict = f"{target_tool_nm} FAIL (length={t3.get('completion_tokens')}, tool_call_index loop, tool_calls=[])"
                elif "<|tool_call_name|>" in txt_t3 and "<|tool_call_argument|>" in txt_t3:
                    t3_verdict = f"{target_tool_nm} FAIL (emitted tag-framed tool_call_name/tool_call_argument; dropped by pre-fix _lfm_function_calls)"
                elif fr_t3 == "stop" and txt_t3.strip():
                    t3_verdict = f"{target_tool_nm} FAIL (plain-text response, finish_reason=stop, tool_calls=[])"
                else:
                    t3_verdict = f"{target_tool_nm} FAIL (finish_reason={fr_t3}, tool_calls=[])"
            else:
                t3_verdict = f"{target_tool_nm} FAIL (tool_args={t3.get('tool_args')})"
            rung_bits.append(
                f"{rk.upper()}: T1={_fmt_num(t1.get('ttft_ms'), 1)}ms -> T2={_fmt_num(t2.get('ttft_ms'), 1)}ms "
                f"({_fmt_num(rv.get('t2_ttft_speedup_vs_t1'))}x, {_fmt_num(t2.get('cached_pct'))}% cached, "
                f"{_fmt_num(t2.get('sustained_decode_tok_s_excl_first'))} tok/s, AST {ast_v.get('vectors_passed')}/{ast_v.get('vectors_checked')}) -> "
                f"T3={_fmt_num(t3.get('ttft_ms'), 1)}ms ({_fmt_num(rv.get('t3_ttft_speedup_vs_t1'))}x, {t3_verdict})"
            )
        sig_m = smeta.get("sigterm") if isinstance(smeta.get("sigterm"), dict) else {}
        sig_s = (
            float(sig_m["sigterm_to_exit_s"])
            if _is_num(sig_m.get("sigterm_to_exit_s"))
            else (float(smeta["sigterm_to_exit_s"]) if _is_num(smeta.get("sigterm_to_exit_s")) else None)
        )
        faults_val = hyg.get("journal_fault_delta")
        if not _is_int(faults_val) and _is_int(smeta.get("journal_fault_delta")):
            faults_val = smeta.get("journal_fault_delta")
        faults_m = str(int(faults_val)) if _is_int(faults_val) else "unknown"
        pvd_m = data.get("plain_vs_dspark_comparison")
        pvd_bits: list[str] = []
        if isinstance(pvd_m, dict):
            for rk in ("32k", "64k"):
                pv = pvd_m.get(rk)
                if isinstance(pv, dict) and _is_num(pv.get("plain_vs_dspark_t1_prefill_speedup")) and _is_num(pv.get("plain_vs_dspark_t1_decode_speedup")):
                    pvd_bits.append(
                        f"{rk.upper()} {float(pv['plain_vs_dspark_t1_prefill_speedup']):.2f}x TTFT / {float(pv['plain_vs_dspark_t1_decode_speedup']):.2f}x T1 dec"
                    )
        s_parts_m = [
            f"{pass_turns}/{total_turns} #805 PASS (rsn=0)",
            "; ".join(rung_bits),
            *(["plain vs DSpark k=5: " + ", ".join(pvd_bits)] if pvd_bits else []),
            f"vram_drift={_fmt_num(smeta.get('vram_drift_gib'), 3)} GiB"
            + (f", SIGTERM={sig_s:.3f}s" if sig_s is not None else "")
            + f", faults={faults_m}",
        ]
        cav_parts_m: list[str] = []
        if isinstance(data.get("tokenizer_note"), str) and data["tokenizer_note"].strip():
            cav_parts_m.append(_sanitize_md_text(data["tokenizer_note"], 260))
        if t3_buffered_null:
            cav_parts_m.append(
                "T3 tool_calls SSE payload emitted in single buffered burst (decode_span_ms < 5 ms); decode rate withheld (null) in favor of TTFT/total_ms"
            )
        if isinstance(data.get("host_cache_off_disclosure"), dict):
            hc_d = data["host_cache_off_disclosure"]
            srcs = hc_d.get("source_locations") if isinstance(hc_d.get("source_locations"), list) else []
            src_s = ", ".join(str(s) for s in srcs[:2])
            cav_parts_m.append(
                f"host_cache=off with DSpark ({src_s or 'lfm3_graph.hpp'}; req={hc_d.get('requested_b70_host_cache_mb')} MiB, cached=0%)"
            )
        elif isinstance(data.get("host_cache_disclosure"), str) and data["host_cache_disclosure"].strip():
            cav_parts_m.append(_sanitize_md_text(data["host_cache_disclosure"], 260))
        elif all_zero_cached:
            kv_s = str(smeta.get("kv") or "f16").strip().lower()
            cav_parts_m.append(f"0% warm prefix cache hits across {'/'.join(present_rungs) or '32K/64K/120K'} ({hc_tag}; kv={kv_s})")
        if isinstance(data.get("major_findings"), dict):
            mf_hc = data["major_findings"].get("2_host_cache_enabled_but_zero_hits")
            if isinstance(mf_hc, str) and mf_hc.strip():
                cav_parts_m.append(_sanitize_md_text(mf_hc, 360))
        if isinstance(data.get("t3_tool_calling_diagnosis"), dict):
            diag_bits = [f"{k}: {_sanitize_md_text(str(v), 120)}" for k, v in data["t3_tool_calling_diagnosis"].items() if str(v).strip()]
            if diag_bits:
                cav_parts_m.append("; ".join(diag_bits))
        if isinstance(data.get("skipped_rungs"), dict) and data["skipped_rungs"]:
            sk_str = ", ".join(f"{str(k).upper()} skipped" for k in data["skipped_rungs"].keys())
            mem_min = smeta.get("mem_avail_min_mib")
            mem_bit = f" (MemAvailable min={float(mem_min):.1f} MiB)" if _is_num(mem_min) else ""
            cav_parts_m.append(f"{sk_str} for host RAM safety{mem_bit}")
        elif "120k" not in rungs_d and "120k skipped" in str(data.get("config") or "").lower():
            mem_min = smeta.get("mem_avail_min_mib")
            mem_bit = f" (MemAvailable min={float(mem_min):.1f} MiB)" if _is_num(mem_min) else ""
            cav_parts_m.append(f"120K skipped for host RAM safety{mem_bit}")
        if isinstance(data.get("t3_32k_root_cause_finding"), str) and data["t3_32k_root_cause_finding"].strip():
            cav_parts_m.append(_sanitize_md_text(data["t3_32k_root_cause_finding"], 260))
        if isinstance(data.get("ink_snap_max_mb_independence_proof"), dict) and _is_int(ink_snap_mb):
            cav_parts_m.append(f"Requires explicit INK_SNAP_MAX_MB={int(ink_snap_mb)} (inkling2_tu.cpp default 1024 MiB ignores B70_HOST_CACHE_MB)")
        rung_lbl = "/".join(present_rungs) or "32K/64K/120K"
        highlights.append({
            "group": grp_l,
            "rel_path": rel_path,
            "label": f"1x Card-4 Long-Context #805 Coding Ladder ({rung_lbl}, {hc_tag})",
            "summary": "; ".join(s_parts_m),
            "caveat": "; ".join(cav_parts_m),
        })

    # 4c. Qwen4-35B-A3B-XeBit4 & Inkling-2-Mini (6x B70 Burst & 96-Req TCP-RST Chaos; #805 c8 AST vs heuristic separation)
    arms_6x = data.get("arms")
    if (
        isinstance(arms_6x, dict)
        and not isinstance(data.get("head_to_head_highlights"), dict)
        and any(
            isinstance(av, dict)
            and any(
                isinstance(pv, dict) and isinstance(pv.get("requests"), list) and pv["requests"]
                for ck in ("bursts", "phases")
                if isinstance(av.get(ck), dict)
                for pv in av[ck].values()
            )
            for av in arms_6x.values()
        )
    ):
        model_s = str(data.get("model") or "")
        is_qwen4 = "qwen4" in model_s.lower() or "qwen4" in name_low
        is_inkling = "inkling" in model_s.lower() or "inkling" in name_low
        grp = (
            "Qwen4-35B-A3B-XeBit4 (6x B70 Burst & 96-Req Chaos)"
            if is_qwen4
            else ("Inkling-2-Mini (6x B70 Burst & Chaos)" if is_inkling else "6x B70 TP1 Burst & Chaos")
        )
        tot = data.get("totals") if isinstance(data.get("totals"), dict) else {}
        hyg = data.get("hygiene") if isinstance(data.get("hygiene"), dict) else {}
        has_chaos = any(isinstance(av, dict) and isinstance(av.get("phases"), dict) for av in arms_6x.values())
        s_parts: list[str] = []
        cav_parts: list[str] = []
        sig_times: list[str] = []
        burst_total_reqs = 0
        burst_pass_reqs = 0
        burst_pass_known = True
        burst_len_caps = 0
        burst_len_known = True
        burst_tool_calls = 0
        burst_ast_graded = 0
        burst_has_heuristic_only = False
        anchor_ast_pass_count = 0

        for ak, av in arms_6x.items():
            if not isinstance(av, dict):
                continue
            sig = av.get("sigterm") if isinstance(av.get("sigterm"), dict) else {}
            if _is_num(sig.get("sigterm_to_exit_s")):
                sig_times.append(f"{float(sig['sigterm_to_exit_s']):.3f}s")

            # 1x anchor (strictly distinguish AST-verified PASS from length-capped/unverified anchor)
            for fk, fv in av.items():
                if str(fk).startswith("anchor") and isinstance(fv, dict) and _is_num(fv.get("sustained_decode_tok_s_excl_first")):
                    ast_v = fv.get("ast_verdict") if isinstance(fv.get("ast_verdict"), dict) else {}
                    if ast_v.get("status") == "PASS":
                        anchor_ast_pass_count += 1
                        s_parts.append(
                            f"1x AST-verified anchor={_fmt_num(fv['sustained_decode_tok_s_excl_first'])} tok/s "
                            f"({fv.get('prompt_tokens')} pt, AST {ast_v.get('vectors_passed')}/{ast_v.get('vectors_checked')} PASS)"
                        )
                    else:
                        fin = fv.get("finish_reason") or "unknown"
                        rb_s = f", {int(fv['response_bytes'])}B visible" if _is_int(fv.get("response_bytes")) else ""
                        cap_s = " - capped gen" if fin == "length" else ""
                        s_parts.append(
                            f"1x anchor={_fmt_num(fv['sustained_decode_tok_s_excl_first'])} tok/s "
                            f"({fv.get('prompt_tokens')} pt, finish={fin}{rb_s}{cap_s})"
                        )

            # Accumulate burst/phase heuristic pass vs length-cap stats across all arms
            for ck in ("bursts", "phases"):
                cdict = av.get(ck)
                if not isinstance(cdict, dict):
                    continue
                for pv in cdict.values():
                    if isinstance(pv, dict) and isinstance(pv.get("requests"), list) and pv["requests"]:
                        qs = _burst_quality_stats(pv)
                        if qs["total"] is not None:
                            burst_total_reqs += qs["total"]
                        if qs["pass_n"] is not None:
                            burst_pass_reqs += qs["pass_n"]
                        else:
                            burst_pass_known = False
                        if qs["len_cap_n"] is not None:
                            burst_len_caps += qs["len_cap_n"]
                        else:
                            burst_len_known = False
                        if qs["tool_calls_n"] is not None:
                            burst_tool_calls += qs["tool_calls_n"]
                        burst_ast_graded += qs["ast_graded_n"]
                        if not qs["has_ast_or_code"]:
                            burst_has_heuristic_only = True

            # Multi-burst arms (e.g., s4/s8 burst24/burst48)
            bursts = av.get("bursts")
            if isinstance(bursts, dict):
                best_k, best_b = max(
                    ((bk, bv) for bk, bv in bursts.items() if isinstance(bv, dict) and _is_num(bv.get("agg_decode_goodput_tok_s"))),
                    key=lambda kv: float(kv[1]["agg_decode_goodput_tok_s"]),
                    default=(None, None),
                )
                if best_b is not None:
                    qb = _burst_quality_stats(best_b)
                    po_s = (
                        f", pass_only={_fmt_num(qb['pass_only_tok_s'])} tok/s"
                        if qb["len_cap_n"] is not None and qb["len_cap_n"] > 0 and qb["pass_only_tok_s"] is not None
                        else ""
                    )
                    zv_s = f", {qb['zero_vis_bytes_n']}/{qb['total']} 0B-visible" if qb["zero_vis_bytes_n"] is not None and qb["zero_vis_bytes_n"] > 0 else ""
                    s_parts.append(
                        f"{ak} {best_k}={_fmt_num(best_b['agg_decode_goodput_tok_s'])} tok/s "
                        f"({best_b.get('http_200_count')}/{best_b.get('total_requests')} HTTP 200, "
                        f"stop={qb['stop_n'] if qb['stop_n'] is not None else 'unknown'}/{qb['total']}, "
                        f"pass={qb['pass_n'] if qb['pass_n'] is not None else 'unknown'}/{qb['total']}{po_s}{zv_s}, "
                        f"TTFT p50={_fmt_num(best_b.get('ttft_p50_ms'))} ms, p95={_fmt_num(best_b.get('ttft_p95_ms'))} ms)"
                    )

            # Chaos phase arms (clean + rst + post_chaos)
            phases = av.get("phases")
            if isinstance(phases, dict):
                clean_p = [
                    (pk, pv) for pk, pv in phases.items()
                    if isinstance(pv, dict) and "clean" in str(pk).lower() and _is_num(pv.get("agg_decode_goodput_tok_s"))
                ]
                rst_p = [
                    (pk, pv) for pk, pv in phases.items()
                    if isinstance(pv, dict)
                    and "post_" not in str(pk).lower()
                    and (
                        "_rst" in str(pk).lower()
                        or "chaos" in str(pk).lower()
                        or (_is_int(pv.get("rst_sent_count")) and int(pv["rst_sent_count"]) > 0)
                    )
                    and _is_num(pv.get("agg_decode_goodput_tok_s"))
                ]
                post_p = next(
                    (pv for pk, pv in phases.items() if isinstance(pv, dict) and "post_" in str(pk).lower()),
                    None,
                )
                arm_bits: list[str] = []
                if clean_p:
                    pk, pv = max(clean_p, key=lambda kv: float(kv[1]["agg_decode_goodput_tok_s"]))
                    qc = _burst_quality_stats(pv)
                    po_s = (
                        f", pass_only={_fmt_num(qc['pass_only_tok_s'])} tok/s"
                        if qc["len_cap_n"] is not None and qc["len_cap_n"] > 0 and qc["pass_only_tok_s"] is not None
                        else ""
                    )
                    zv_s = f", {qc['zero_vis_bytes_n']}/{qc['total']} 0B-visible" if qc["zero_vis_bytes_n"] is not None and qc["zero_vis_bytes_n"] > 0 else ""
                    arm_bits.append(
                        f"clean={_fmt_num(pv['agg_decode_goodput_tok_s'])} tok/s "
                        f"({pv.get('http_200_count')}/{pv.get('total_requests')} HTTP 200, "
                        f"stop={qc['stop_n'] if qc['stop_n'] is not None else 'unknown'}/{qc['total']}, "
                        f"pass={qc['pass_n'] if qc['pass_n'] is not None else 'unknown'}/{qc['total']}{po_s}{zv_s}, TTFT p95={_fmt_num(pv.get('ttft_p95_ms'))} ms)"
                    )
                if rst_p:
                    pk, pv = max(rst_p, key=lambda kv: float(kv[1]["agg_decode_goodput_tok_s"]))
                    qr = _burst_quality_stats(pv)
                    po_s = (
                        f", pass_only={_fmt_num(qr['pass_only_tok_s'])} tok/s"
                        if qr["len_cap_n"] is not None and qr["len_cap_n"] > 0 and qr["pass_only_tok_s"] is not None
                        else ""
                    )
                    zv_s = f", {qr['zero_vis_bytes_n']}/{qr['total']} 0B-visible" if qr["zero_vis_bytes_n"] is not None and qr["zero_vis_bytes_n"] > 0 else ""
                    arm_bits.append(
                        f"chaos={_fmt_num(pv['agg_decode_goodput_tok_s'])} tok/s "
                        f"({pv.get('http_200_count')}/{pv.get('total_requests')} survivors, "
                        f"stop={qr['stop_n'] if qr['stop_n'] is not None else 'unknown'}/{qr['total']}, "
                        f"pass={qr['pass_n'] if qr['pass_n'] is not None else 'unknown'}/{qr['total']}{po_s}{zv_s}, {pv.get('rst_sent_count')} RSTs)"
                    )
                if isinstance(post_p, dict) and _is_num(post_p.get("per_user_decode_p50_tok_s")):
                    qp = _burst_quality_stats(post_p)
                    pp_s = f", pass={qp['pass_n']}/{qp['total']}" if qp["pass_n"] is not None and qp["total"] is not None else ""
                    arm_bits.append(
                        f"post-chaos p50={_fmt_num(post_p['per_user_decode_p50_tok_s'])} tok/s / "
                        f"{_fmt_num(post_p.get('ttft_p50_ms'))} ms TTFT{pp_s}"
                    )
                if arm_bits:
                    s_parts.append(f"{ak}: {', '.join(arm_bits)}")

        tot_req = tot.get("normal_requests", tot.get("total_requests"))
        if tot_req is not None and tot.get("http_200_count") is not None:
            if burst_total_reqs > 0:
                p_str = f"{burst_pass_reqs}/{burst_total_reqs}" if burst_pass_known else f"unknown/{burst_total_reqs}"
                lc_str = f"{burst_len_caps} length-capped" if burst_len_known else "length-caps unknown"
                tc_str = f", {burst_tool_calls} tool_calls" if burst_tool_calls > 0 else ""
                pass_summary = f", burst_heuristic_pass={p_str} ({lc_str}{tc_str})"
            else:
                pass_summary = ""
            tot_s = f"{tot['http_200_count']}/{tot_req} HTTP 200{pass_summary}, errors={tot.get('error_count', 0)}, resets={tot.get('worker_resets', 0)}"
            if tot.get("tcp_rst_aborts_isolated"):
                tot_s += f", RSTs_isolated={tot['tcp_rst_aborts_isolated']}, drift={_fmt_num(tot.get('chaos_vram_drift_gib'))} GiB"
            s_parts.append(tot_s)
        if sig_times:
            s_parts.append(f"SIGTERM={'/'.join(sig_times)}, faults={hyg.get('journal_fault_delta', tot.get('journal_fault_delta', 0))}")

        rej = data.get("slots16_dflash_plan_rejection")
        if isinstance(rej, dict) and rej.get("returncode") is not None:
            cav_parts.append(f"--dflash requires --slots 1..8 (--slots 16 rejected rc={rej['returncode']}); s8 burst96 queues 96 reqs across 48 slots")
        verd = data.get("verdict") if isinstance(data.get("verdict"), dict) else {}
        if isinstance(verd.get("thinking_budget_disclosure"), str) and verd["thinking_budget_disclosure"].strip():
            cav_parts.append(_sanitize_md_text(verd["thinking_budget_disclosure"], 240))
        if isinstance(verd.get("ram_note_s16"), str) and verd["ram_note_s16"].strip():
            cav_parts.append(_sanitize_md_text(verd["ram_note_s16"], 130))
        if burst_has_heuristic_only:
            anchor_note = (
                f"{anchor_ast_pass_count} AST-verified 1x anchor vs "
                if anchor_ast_pass_count > 0
                else ""
            )
            partial_ast_note = (
                f" ({burst_ast_graded}/{burst_total_reqs} burst rows AST-graded; remaining {burst_total_reqs - burst_ast_graded} heuristic-only)"
                if burst_ast_graded > 0
                else " (no full code/AST retention)"
            )
            p_str = f"{burst_pass_reqs}/{burst_total_reqs}" if burst_pass_known else f"unknown/{burst_total_reqs}"
            cav_parts.append(
                f"#805 {anchor_note}burst/chaos pass={p_str} are heuristic stop/length checks"
                f"{partial_ast_note}; aggregate tok/s includes capped completions"
            )
        elif isinstance(verd.get("length_note"), str) and verd["length_note"].strip():
            cav_parts.append(_sanitize_md_text(verd["length_note"], 160))

        lbl = (
            "6x TP1 96-Req Clean & TCP-RST Chaos"
            if has_chaos
            else "6x TP1 Burst (s4/s8) & 1x Anchor"
        )
        highlights.append({
            "group": grp,
            "rel_path": rel_path,
            "label": lbl,
            "summary": "; ".join(s_parts),
            "caveat": "; ".join(cav_parts),
        })

    # 5. 3-Model Co-Residency, #810 Hot-Swap & Mixed Soak
    bva_key = next((k for k in data if k.startswith("before_vs_after") and isinstance(data[k], dict)), None)
    if bva_key is not None:
        bva = data[bva_key]
        sig = data.get("daemon_sigterm_teardown") if isinstance(data.get("daemon_sigterm_teardown"), dict) else {}
        post_m = data.get("post_swap_muse_4req") if isinstance(data.get("post_swap_muse_4req"), dict) else {}
        parts = []
        if _is_num(bva.get("pre_fix_omni_ws_max_during_swap_ms")) and _is_num(bva.get("wave_ey_omni_ws_p50_during_swap_ms")):
            parts.append(
                f"Omni WS during Muse swap: pre_fix max={_fmt_num(bva['pre_fix_omni_ws_max_during_swap_ms'])} ms -> "
                f"p50={_fmt_num(bva['wave_ey_omni_ws_p50_during_swap_ms'])} ms / "
                f"p95={_fmt_num(bva.get('wave_ey_omni_ws_p95_during_swap_ms'))} ms / "
                f"max={_fmt_num(bva.get('wave_ey_omni_ws_max_during_swap_ms'))} ms "
                f"({_fmt_num(bva.get('max_latency_speedup_x'))}x lower max)"
            )
        if _is_num(post_m.get("goodput_tok_s")):
            parts.append(f"post_swap_muse={_fmt_num(post_m['goodput_tok_s'])} tok/s")
        if _is_num(sig.get("sigterm_to_exit_s")):
            parts.append(
                f"SIGTERM={float(sig['sigterm_to_exit_s']):.3f}s (rc={sig.get('returncode')}, "
                f"faults={sig.get('journal_fault_delta_after_sigterm')})"
            )
        if parts:
            highlights.append({
                "group": "3-Model Co-Residency, #810 Hot-Swap & Mixed Soak",
                "rel_path": rel_path,
                "label": "#810 Zero-Jitter Hot-Swap (6x B70)",
                "summary": "; ".join(parts),
                "caveat": "",
            })

    if isinstance(data.get("totals"), dict) and "normal_pass_count" in data["totals"] and "tcp_rst_aborts_sent" in data["totals"]:
        tot = data["totals"]
        sig = data.get("daemon_sigterm_teardown") if isinstance(data.get("daemon_sigterm_teardown"), dict) else {}
        parts = [
            f"normal={tot.get('normal_pass_count')}/{tot.get('normal_requests')} ({_fmt_num(tot.get('normal_pass_rate_pct'))}%)",
            f"RSTs_isolated={tot.get('tcp_rst_aborts_sent')}/{tot.get('tcp_rst_aborts_planned')}",
            f"cross_model_errors={tot.get('cross_model_errors')}",
        ]
        if _is_num(sig.get("sigterm_to_exit_s")):
            parts.append(
                f"SIGTERM={float(sig['sigterm_to_exit_s']):.3f}s (rc={sig.get('returncode')}, "
                f"faults={sig.get('journal_fault_delta_after_sigterm')})"
            )
        highlights.append({
            "group": "3-Model Co-Residency, #810 Hot-Swap & Mixed Soak",
            "rel_path": rel_path,
            "label": "3-Model Concurrent Mixed Soak",
            "summary": "; ".join(parts),
            "caveat": "",
        })

    if isinstance(data.get("part1_810_mutating_unloaded_suppression"), dict) and isinstance(data.get("part2a_804_stale_marker_scrub"), dict):
        p1 = data["part1_810_mutating_unloaded_suppression"]
        p2a = data["part2a_804_stale_marker_scrub"]
        p2b = data.get("part2b_804_4b_env_only_override") if isinstance(data.get("part2b_804_4b_env_only_override"), dict) else {}
        verd = data.get("verdict") if isinstance(data.get("verdict"), dict) else {}
        hu = (p1.get("muse_http_unloading") or {}).get("statuses") if isinstance(p1.get("muse_http_unloading"), dict) else {}
        hun = (p1.get("muse_http_unloaded") or {}).get("statuses") if isinstance(p1.get("muse_http_unloaded"), dict) else {}
        hr_d = p1.get("muse_http_reloading") or p1.get("muse_http_loading")
        hl = hr_d.get("statuses") if isinstance(hr_d, dict) else {}
        parts = [
            f"#810_seal={verd.get('seal_810_comment_2_pass')} (unloading_503={hu.get('503', 0)}, unloaded_404={hun.get('404', 0)}, reloading_503={hl.get('503', 0)}, omni_pid_unchanged={p1.get('omni_pid_unchanged')})",
            f"#804_scrub={verd.get('seal_804_stale_scrub_pass')} (child_hc={p2a.get('child_proc_environ_host_cache')}, cap_source={p2a.get('health_cap_source')})",
            f"#804_4b={verd.get('seal_804_4b_env_override_pass')} (cap_source={p2b.get('health_cap_source')})",
            f"sigterm_zero_faults={verd.get('all_3_sigterm_zero_faults')}",
        ]
        highlights.append({
            "group": "3-Model Co-Residency, #810 Hot-Swap & Mixed Soak",
            "rel_path": rel_path,
            "label": "Wave FD Live #810 & #804 Seals (Cards 4..5)",
            "summary": "; ".join(parts),
            "caveat": "Card-4 omni protocol/correctness only (pre-Wave-2/3 pinned binary; NO vision speed claims)",
        })

    if isinstance(data.get("part1_804_comment_11_strtoll_and_canonical_env"), dict) and isinstance(data.get("part2_810_comment_3_tombstone_and_autoswitch"), dict):
        p1 = data["part1_804_comment_11_strtoll_and_canonical_env"]
        p2 = data["part2_810_comment_3_tombstone_and_autoswitch"]
        c1a = p1.get("case_1a_whitespace_plus_256") if isinstance(p1.get("case_1a_whitespace_plus_256"), dict) else {}
        c1b = p1.get("case_1b_negative_one_disabled") if isinstance(p1.get("case_1b_negative_one_disabled"), dict) else {}
        c1c = p1.get("case_1c_bare_source_override_no_planner_mb") if isinstance(p1.get("case_1c_bare_source_override_no_planner_mb"), dict) else {}
        c2a = p2.get("case_2a_unload_all_tombstone") if isinstance(p2.get("case_2a_unload_all_tombstone"), dict) else {}
        c2b = p2.get("case_2b_auto_switch_reload") if isinstance(p2.get("case_2b_auto_switch_reload"), dict) else {}
        sig = c2b.get("daemon_sigterm") if isinstance(c2b.get("daemon_sigterm"), dict) else {}
        verd = data.get("verdict") if isinstance(data.get("verdict"), dict) else {}
        parts = [
            (
                f"#804_c11={verd.get('all_3_804_c11_seals_pass')} "
                f"(+256->{c1a.get('health_per_replica_cap_mib')} MiB {c1a.get('health_cap_source')}, "
                f"-1->{c1b.get('health_per_replica_cap_mib')}/{c1b.get('health_status')}, "
                f"bare_source->{c1c.get('health_per_replica_cap_mib')} {c1c.get('health_cap_source')})"
            ),
            (
                f"#810_c3_tombstone={verd.get('seal_810_c3_unload_all_tombstone_pass')} "
                f"(HTTP {c2a.get('retired_muse_http_status')}/WS {c2a.get('retired_muse_ws_status')}, "
                f"sole_omni={c2a.get('sole_omni_http_status')})"
            ),
            (
                f"auto_switch_reload={verd.get('seal_810_c3_auto_switch_reload_no_misroute_pass')} "
                f"(HTTP {c2b.get('auto_switch_muse_http_status')}, "
                f"{_fmt_num(c2b.get('auto_switch_muse_elapsed_ms'))} ms, "
                f"omni_pid_unchanged={c2b.get('omni_pid_unchanged')})"
            ),
        ]
        if _is_num(sig.get("sigterm_to_exit_s")):
            parts.append(f"SIGTERM={float(sig['sigterm_to_exit_s']):.3f}s (faults={sig.get('journal_fault_delta', 0)})")
        cav_parts: list[str] = []
        if isinstance(c2b.get("ux_caveat"), str) and c2b["ux_caveat"].strip():
            cav_parts.append("auto_switch single-slot replaces Card-4 Omni onto Card-0 LOSSLESS (follow-up UX refinement)")
        if isinstance(data.get("omni_binary_disclosure"), str) and data["omni_binary_disclosure"].strip():
            cav_parts.append(_sanitize_md_text(data["omni_binary_disclosure"], 140))
        highlights.append({
            "group": "3-Model Co-Residency, #810 Hot-Swap & Mixed Soak",
            "rel_path": rel_path,
            "label": "Wave FG Live #804 #11 & #810 #3 Seals (Cards 4..5)",
            "summary": "; ".join(parts),
            "caveat": "; ".join(cav_parts),
        })

    # 6. Zero-oneAPI (env -i), Graceful SIGTERM, & #804 Host-Cache Budget
    if isinstance(data.get("part1_wavefa_card4_video_policies"), dict) and isinstance(data.get("part2_wavefi_clean_machine_standalone"), dict):
        p1 = data["part1_wavefa_card4_video_policies"]
        p2 = data["part2_wavefi_clean_machine_standalone"]
        c1a = p1.get("case_1a_http_full") if isinstance(p1.get("case_1a_http_full"), dict) else {}
        c1c = p1.get("case_1c_ws_adaptive_overview_request_hd") if isinstance(p1.get("case_1c_ws_adaptive_overview_request_hd"), dict) else {}
        c1d = p1.get("case_1d_ws_invalid_policy_400") if isinstance(p1.get("case_1d_ws_invalid_policy_400"), dict) else {}
        fa_sig = p1.get("daemon_sigterm") if isinstance(p1.get("daemon_sigterm"), dict) else {}
        c2b = p2.get("case_2b_env_i_b70_doctor") if isinstance(p2.get("case_2b_env_i_b70_doctor"), dict) else {}
        c2c = p2.get("case_2c_env_i_live_card4_serve") if isinstance(p2.get("case_2c_env_i_live_card4_serve"), dict) else {}
        verd = data.get("verdict") if isinstance(data.get("verdict"), dict) else {}
        tb_bytes = p2.get("tarball_bytes")
        tb_mib = f"{float(tb_bytes) / (1024.0 * 1024.0):.1f} MiB" if _is_num(tb_bytes) else "n/a"
        f3_hd = c1c.get("frame3_after_hd_req") if isinstance(c1c.get("frame3_after_hd_req"), dict) else {}
        parts = [
            (
                f"FA_policies={verd.get('wave_fa_all_4_policies_pass')} "
                f"(HTTP/WS full={c1a.get('header_vision_policy')}, "
                f"adaptive->HD={f3_hd.get('scope_label')}, "
                f"invalid_policy={c1d.get('http_status')}, "
                f"SIGTERM={fa_sig.get('sigterm_to_exit_s')}s)"
            ),
            (
                f"FI_clean_machine={verd.get('wave_fi_all_3_clean_machine_checks_pass')} "
                f"(tarball={tb_mib}, zero_oneAPI={p2.get('zero_oneapi_check_passed')}, "
                f"git_deleted={p2.get('git_checkout_deleted_before_checks')}, "
                f"env -i doctor={c2b.get('gpus_free')}/{c2b.get('gpus_detected')} B70, "
                f"Card-4 serve HTTP {c2c.get('chat_http')}/cap={c2c.get('health_per_replica_cap_mib')} MiB "
                f"{c2c.get('health_cap_source')}, SIGTERM={c2c.get('sigterm_to_exit_s')}s)"
            ),
            f"zero_faults={verd.get('zero_kernel_faults')}",
        ]
        cav_parts = []
        if isinstance(data.get("omni_binary_disclosure"), str) and data["omni_binary_disclosure"].strip():
            cav_parts.append(_sanitize_md_text(data["omni_binary_disclosure"], 140))
        if data.get("vision_speed_claims") is False:
            cav_parts.append("vision_speed_claims=false")
        highlights.append({
            "group": "Zero-oneAPI (env -i), Graceful SIGTERM & #804 Budget",
            "rel_path": rel_path,
            "label": "Wave FA Video Policies & Wave FI Clean-Machine env -i (Card 4)",
            "summary": "; ".join(parts),
            "caveat": "; ".join(cav_parts),
        })
    if isinstance(data.get("fix1_env_i_no_on_card"), dict) and isinstance(data.get("fix3_graceful_sigterm_card4"), dict):
        f1 = data["fix1_env_i_no_on_card"]
        f3 = data["fix3_graceful_sigterm_card4"]
        tb = data.get("tarball") if isinstance(data.get("tarball"), dict) else {}
        verd = data.get("verdict") if isinstance(data.get("verdict"), dict) else {}
        leaks = f1.get("oneapi_leaks") if isinstance(f1.get("oneapi_leaks"), dict) else {}
        omni_s = f3.get("omni_sigterm") if isinstance(f3.get("omni_sigterm"), dict) else {}
        muse_s = f3.get("muse_sigterm") if isinstance(f3.get("muse_sigterm"), dict) else {}
        parts = [
            f"tarball={tb.get('size_mib', 'n/a')} MiB",
            f"oneAPI_leaks={len(leaks.get('oneapi_env_leaks') or [])} env/{len(leaks.get('oneapi_maps_leaks') or [])} maps",
            f"SIGTERM_drain=Omni {omni_s.get('sigterm_to_exit_s')}s / Muse {muse_s.get('sigterm_to_exit_s')}s",
            f"zero_faults={verd.get('zero_kernel_faults')}",
        ]
        highlights.append({
            "group": "Zero-oneAPI (env -i), Graceful SIGTERM & #804 Budget",
            "rel_path": rel_path,
            "label": "Wave EV env -i Tarball & Graceful SIGTERM",
            "summary": "; ".join(parts),
            "caveat": "",
        })

    if isinstance(data.get("test1_6x_tp1_muse_unset"), dict):
        t1 = data["test1_6x_tp1_muse_unset"]
        hcb = t1.get("host_cache_budget") if isinstance(t1.get("host_cache_budget"), dict) else {}
        sig = t1.get("sigterm") if isinstance(t1.get("sigterm"), dict) else {}
        verd = data.get("verdict") if isinstance(data.get("verdict"), dict) else {}
        parts = [
            f"cap_source={hcb.get('cap_source')}",
            f"per_replica_cap={hcb.get('per_replica_cap_mib')} MiB (agg={hcb.get('aggregate_cap_mib')} MiB)",
            f"headroom={hcb.get('headroom_after_cap_mib')} MiB",
            f"SIGTERM={sig.get('sigterm_to_exit_s')}s",
            f"zero_faults={verd.get('zero_kernel_faults')}",
        ]
        highlights.append({
            "group": "Zero-oneAPI (env -i), Graceful SIGTERM & #804 Budget",
            "rel_path": rel_path,
            "label": "#804 6x B70 Host-Cache Auto-Clamp",
            "summary": "; ".join(parts),
            "caveat": "",
        })

    if (
        isinstance(data.get("sha256_verification"), dict)
        and isinstance(data.get("env_i_offline_smoke"), dict)
        and isinstance(data.get("env_i_serve_module_imports"), dict)
        and isinstance(data.get("live_card4_env_i_smoke"), dict)
    ):
        sha_s = data["sha256_verification"]
        off_s = data["env_i_offline_smoke"]
        imp_s = data["env_i_serve_module_imports"]
        live_s = data["live_card4_env_i_smoke"]
        hyg_s = data.get("hygiene") if isinstance(data.get("hygiene"), dict) else {}
        chat_s = live_s.get("chat_completion") if isinstance(live_s.get("chat_completion"), dict) else {}
        sig_s = live_s.get("sigterm") if isinstance(live_s.get("sigterm"), dict) else {}
        # #799 c20: reuse the exact audit predicate so renderer NEVER disagrees with strict audit or crashes on unhashable items.
        env_i_findings: list[AuditFinding] = []
        _check_release_env_i_smoke_block(data, "$", {"checks": 0, "passed": 0}, env_i_findings, [])
        sha_ok = not any(f.location.startswith("$.sha256_verification") for f in env_i_findings)
        sha_lbl = "OK" if sha_ok else "FAIL"
        gate_lbl = "PASS" if not env_i_findings else "FAIL/INCOMPLETE"
        s_parts_e = [
            f"gate={gate_lbl}",
            f"SHA256 {sha_s.get('release_root_files_checked')}/{sha_s.get('release_root_files_checked')} root + {sha_s.get('internal_files_checked')}/{sha_s.get('internal_files_checked')} internal {sha_lbl}",
            f"env -i smoke-test.sh rc={off_s.get('smoke_test_sh_rc')}, {off_s.get('ldd_oneapi_leaks_with_bundled_lib')} oneAPI leaks",
            f"{imp_s.get('modules_passed')}/{imp_s.get('modules_checked')} serve/*.py imports",
            f"live Card-4 {live_s.get('model')} health={live_s.get('health_http_status')} chat HTTP {chat_s.get('http_status')} {_fmt_num(chat_s.get('e2e_completion_tok_s'))} t/s (load={_fmt_num(live_s.get('load_s'))}s, VRAM={_fmt_num(live_s.get('fdinfo_ready_total_gib'), 3)} GiB)",
            f"SIGTERM={_fmt_num(sig_s.get('sigterm_to_exit_s'), 3)}s rc={sig_s.get('returncode')}, faults={live_s.get('journal_fault_delta')}, orphans={live_s.get('orphans_after_exit')}",
        ]
        cav_bits_e = []
        if isinstance(off_s.get("non_blocking_polish_note"), str) and off_s["non_blocking_polish_note"].strip():
            cav_bits_e.append(_sanitize_md_text(off_s["non_blocking_polish_note"], 200))
        if hyg_s.get("dmesg_fault_delta") is None:
            cav_bits_e.append("dmesg_fault_delta=null (unprivileged; host journalctl cursor delta used)")
        highlights.append({
            "group": "Zero-oneAPI (env -i), Graceful SIGTERM & #804 Budget",
            "rel_path": rel_path,
            "label": f"Wave 8C {data.get('release_archive') or 'v2.11'} env -i Card-4 Smoke",
            "summary": "; ".join(s_parts_e),
            "caveat": "; ".join(cav_bits_e),
        })

    # #817 LFM2.5 host prefix cache pre-<think> boundary cut (77611b3b07 steve-b70s; #799 c21 dynamic counts & fail-closed)
    if _is_lfm25_817_think_tail_receipt(data):
        suites_817 = data.get("suites") if isinstance(data.get("suites"), dict) else {}
        f_817: list[AuditFinding] = []
        _check_lfm25_817_think_tail_block(data, "$", {"checks": 0, "passed": 0}, f_817, [])
        gate_817 = "PASS" if not f_817 else "FAIL/INCOMPLETE"
        bal_s = suites_817.get("balanced_q8_0") if isinstance(suites_817.get("balanced_q8_0"), dict) else {}
        xmx_s = suites_817.get("q8_0_xmx_prefill_on") if isinstance(suites_817.get("q8_0_xmx_prefill_on"), dict) else {}
        ex_q8 = suites_817.get("exact_q8_0_noxmx") if isinstance(suites_817.get("exact_q8_0_noxmx"), dict) else {}
        ex_f16 = suites_817.get("lossless_f16_4k") if isinstance(suites_817.get("lossless_f16_4k"), dict) else {}
        bal_turns = [t for t in (bal_s.get("turns") or []) if isinstance(t, dict)]
        xmx_turns = [t for t in (xmx_s.get("turns") or []) if isinstance(t, dict)]
        q8_turns = [t for t in (ex_q8.get("turns") or []) if isinstance(t, dict)]
        f16_turns = [t for t in (ex_f16.get("turns") or []) if isinstance(t, dict)]
        w32 = [t for t in bal_turns if str(t.get("case", "")).startswith("32k_") and _is_int(t.get("turn")) and t["turn"] >= 2]
        w64 = [t for t in bal_turns if str(t.get("case", "")).startswith("64k_") and _is_int(t.get("turn")) and t["turn"] >= 2]
        ret_s = bal_s.get("retries_817_c1") if isinstance(bal_s.get("retries_817_c1"), dict) else {}
        r64 = ret_s.get("64k_retry") if isinstance(ret_s.get("64k_retry"), dict) else {}
        r32 = ret_s.get("32k_retry") if isinstance(ret_s.get("32k_retry"), dict) else {}
        dm_s = data.get("dmesg") if isinstance(data.get("dmesg"), dict) else {}
        s_parts_817 = [f"gate={gate_817}"]
        if w32:
            h32 = [float(t["new_hit_pct"]) for t in w32 if _is_num(t.get("new_hit_pct"))]
            sp32 = [float(t["speedup_vs_base_raw"]) for t in w32 if _is_num(t.get("speedup_vs_base_raw"))]
            if h32 and sp32:
                s_parts_817.append(f"32K warm={min(h32):.2f}%-{max(h32):.2f}% ({min(sp32):.1f}x-{max(sp32):.1f}x vs BASE)")
        if w64:
            h64 = [float(t["new_hit_pct"]) for t in w64 if _is_num(t.get("new_hit_pct"))]
            sp64 = [float(t["speedup_vs_base_raw"]) for t in w64 if _is_num(t.get("speedup_vs_base_raw"))]
            if h64 and sp64:
                s_parts_817.append(f"64K warm={min(h64):.2f}%-{max(h64):.2f}% ({min(sp64):.1f}x-{max(sp64):.1f}x vs BASE)")
        if _is_num(r64.get("t2_speedup_vs_base_raw")) and _is_num(r32.get("t2_speedup_vs_base_raw")):
            s_parts_817.append(f"#817 c1 retries: 64k={float(r64['t2_speedup_vs_base_raw']):.1f}x / 32k={float(r32['t2_speedup_vs_base_raw']):.1f}x")
        bal_ex = sum(1 for t in bal_turns if t.get("exact_parity_vs_off") is True)
        xmx_ex = sum(1 for t in xmx_turns if t.get("exact_parity_vs_off") is True)
        q8_r4 = ex_q8.get("retry_4k") if isinstance(ex_q8.get("retry_4k"), dict) else None
        f16_r4 = ex_f16.get("retry_4k") if isinstance(ex_f16.get("retry_4k"), dict) else None
        q8_tot = len(q8_turns) + (1 if q8_r4 is not None else 0)
        q8_ex = sum(1 for t in q8_turns if t.get("exact_parity_vs_off") is True) + (1 if q8_r4 and q8_r4.get("exact_parity_vs_off") is True else 0)
        f16_tot = len(f16_turns) + (1 if f16_r4 is not None else 0)
        f16_ex = sum(1 for t in f16_turns if t.get("exact_parity_vs_off") is True) + (1 if f16_r4 and f16_r4.get("exact_parity_vs_off") is True else 0)
        s_parts_817.append(
            f"parity: balanced={bal_ex}/{len(bal_turns)}, "
            f"xmx_on={xmx_ex}/{len(xmx_turns)}, "
            f"exact_q8_0_noxmx={q8_ex}/{q8_tot} ({ex_q8.get('all_exact')}), "
            f"lossless_f16_4k={f16_ex}/{f16_tot} ({ex_f16.get('all_exact')})"
        )
        s_parts_817.append(
            f"v2 dmesg DIFF={dm_s.get('v2_3suite_diff')}/{dm_s.get('q8_noxmx_diff')}, "
            f"new_faults={dm_s.get('v2_3suite_new_faults')}/{dm_s.get('q8_noxmx_new_faults')}"
        )
        cav_817: list[str] = [
            f"Direct pipe suite (not HTTP TTFT): balanced {bal_ex}/{len(bal_turns)} & xmx_on {xmx_ex}/{len(xmx_turns)} exact (XMX M>=8 vs M<8 tail split); exact_q8_0_noxmx ({q8_ex}/{q8_tot}) & lossless_f16_4k ({f16_ex}/{f16_tot}) exact token-stream parity"
        ]
        if isinstance(dm_s.get("v1_prior_disclosure"), str) and dm_s["v1_prior_disclosure"].strip():
            cav_817.append(_sanitize_md_text(dm_s["v1_prior_disclosure"], 240))
        highlights.append({
            "group": "LFM2.5-24B-A2B (Card-4 Long-Context #805 & Planar/DPAS)",
            "rel_path": rel_path,
            "label": "Wave #817 Host-Cache Pre-<think> Boundary Cut (1x Card-0)",
            "summary": "; ".join(s_parts_817),
            "caveat": "; ".join(cav_817),
        })

    # #811 Host prefix cache self-eviction fix (daa328a20a steve-b70s; single-source fail-closed predicate)
    if _is_host_cache_811_receipt(data):
        f_811: list[AuditFinding] = []
        _check_host_cache_811_block(data, "$", {"checks": 0, "passed": 0}, f_811, [])
        gate_811 = "PASS" if not f_811 else "FAIL/INCOMPLETE"
        suites_811 = data.get("suites") if isinstance(data.get("suites"), dict) else {}
        present_suites = [k for k in _HOST_CACHE_811_EXPECTED_SUITES if isinstance(suites_811.get(k), dict)]
        base_tight_warm_hits: list[float] = []
        new_tight_warm_hits: list[float] = []
        tight_speedups: list[float] = []
        gen_speedups: list[float] = []
        exact_turns_811 = 0
        total_turns_811 = 0
        graceful_arms_811 = 0
        total_arms_811 = 0
        def _arm_turn_map_811(arms_d: dict[str, Any], ak_name: str) -> dict[int, dict[str, Any]]:
            arm_o = arms_d.get(ak_name)
            if not isinstance(arm_o, dict):
                return {}
            t_list = arm_o.get("turns")
            if not isinstance(t_list, list):
                return {}
            out_m: dict[int, dict[str, Any]] = {}
            for tr_o in t_list:
                if isinstance(tr_o, dict) and _is_int(tr_o.get("turn")):
                    out_m[int(tr_o["turn"])] = tr_o
            return out_m

        for sk in present_suites:
            arms_s = suites_811[sk].get("arms") if isinstance(suites_811[sk].get("arms"), dict) else {}
            off_turns_s = _arm_turn_map_811(arms_s, "OFF")
            for ak in _HOST_CACHE_811_EXPECTED_ARMS:
                ao = arms_s.get(ak)
                if not isinstance(ao, dict):
                    continue
                total_arms_811 += 1
                if ao.get("graceful_exit") is True and _is_int(ao.get("exit_code")) and ao["exit_code"] == 0:
                    graceful_arms_811 += 1
                ao_turns = ao.get("turns") if isinstance(ao.get("turns"), list) else []
                for tr in ao_turns:
                    if not isinstance(tr, dict):
                        continue
                    total_turns_811 += 1
                    tnum = tr.get("turn")
                    off_tr = off_turns_s.get(int(tnum)) if _is_int(tnum) else None
                    if (
                        tr.get("exact_token_stream_vs_off") is True
                        and isinstance(off_tr, dict)
                        and isinstance(tr.get("generated_sha256"), str)
                        and tr.get("generated_sha256") == off_tr.get("generated_sha256")
                    ):
                        exact_turns_811 += 1
            bt_turns = _arm_turn_map_811(arms_s, "BASE_tight")
            nt_turns = _arm_turn_map_811(arms_s, "NEW_tight")
            bg_turns = _arm_turn_map_811(arms_s, "BASE_generous")
            ng_turns = _arm_turn_map_811(arms_s, "NEW_generous")
            for wt in (2, 3):
                bt, nt = bt_turns.get(wt), nt_turns.get(wt)
                if isinstance(bt, dict) and _is_num(bt.get("hit_pct")):
                    base_tight_warm_hits.append(float(bt["hit_pct"]))
                if isinstance(nt, dict) and _is_num(nt.get("hit_pct")):
                    new_tight_warm_hits.append(float(nt["hit_pct"]))
                if isinstance(bt, dict) and isinstance(nt, dict) and _is_num(bt.get("prefill_ms")) and _is_num(nt.get("prefill_ms")) and float(nt["prefill_ms"]) > 0:
                    tight_speedups.append(float(bt["prefill_ms"]) / float(nt["prefill_ms"]))
                bg, ng = bg_turns.get(wt), ng_turns.get(wt)
                if isinstance(bg, dict) and isinstance(ng, dict) and _is_num(bg.get("prefill_ms")) and _is_num(ng.get("prefill_ms")) and float(ng["prefill_ms"]) > 0:
                    gen_speedups.append(float(bg["prefill_ms"]) / float(ng["prefill_ms"]))

        dm_811 = data.get("dmesg") if isinstance(data.get("dmesg"), dict) else {}
        zi_811 = data.get("ze_info") if isinstance(data.get("ze_info"), dict) else {}
        s_parts_811 = [f"gate={gate_811}", f"suites={len(present_suites)}/{len(_HOST_CACHE_811_EXPECTED_SUITES)}"]
        if base_tight_warm_hits and new_tight_warm_hits:
            s_parts_811.append(
                f"tight warm hits: {min(base_tight_warm_hits):.2f}%-{max(base_tight_warm_hits):.2f}% -> {min(new_tight_warm_hits):.2f}%-{max(new_tight_warm_hits):.2f}%"
            )
        if tight_speedups:
            s_parts_811.append(f"tight warm prefill speedup={min(tight_speedups):.1f}x-{max(tight_speedups):.1f}x vs BASE")
        if gen_speedups:
            s_parts_811.append(f"generous warm prefill={min(gen_speedups):.2f}x-{max(gen_speedups):.2f}x")
        s_parts_811.append(f"exact={exact_turns_811}/{total_turns_811} vs OFF, graceful={graceful_arms_811}/{total_arms_811}")
        s_parts_811.append(
            f"dmesg DIFF={dm_811.get('diff')}, new_faults={dm_811.get('new_faults')}, "
            f".ze_info changed={len(zi_811['new_or_changed']) if isinstance(zi_811.get('new_or_changed'), list) else 'unknown'}"
        )
        cav_811: list[str] = ["Direct pipe A/B warm-prefill timings (not whole-turn or HTTP TTFT; Qwen3-4B DenseGraph & Qwen3.5-9B Qwen35Graph)"]
        if isinstance(data.get("live_coverage_note"), str) and data["live_coverage_note"].strip():
            cav_811.append(_sanitize_md_text(data["live_coverage_note"], 240))
        highlights.append({
            "group": "Zero-oneAPI (env -i), Graceful SIGTERM & #804 Budget",
            "rel_path": rel_path,
            "label": "Wave #811 Host-Cache Decode-End Self-Eviction Fix (1x Card-0)",
            "summary": "; ".join(s_parts_811),
            "caveat": "; ".join(cav_811),
        })

    return highlights


def _extract_receipt_metadata(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    meta: dict[str, Any] = {}
    for key in ("host", "host_label", "wave", "lane", "issue", "verdict", "passed", "timestamp_utc", "date_utc", "date"):
        if key in data and isinstance(data[key], (str, bool, int)):
            meta[key] = data[key]
    return meta


def audit_receipt_file(path: Path, rel_path: str | None = None) -> FileAuditResult:
    rel = rel_path or path.as_posix()
    category = classify_receipt(rel)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except Exception as exc:
        res = FileAuditResult(rel_path=rel, category=category, strict_json_ok=False)
        res.json_findings.append(
            AuditFinding(
                check="strict_json",
                severity="error",
                location="$",
                message=f"Failed to read UTF-8 file: {exc}",
            )
        )
        return res

    try:
        data = parse_json_strict(raw_text)
    except Exception as exc:
        res = FileAuditResult(rel_path=rel, category=category, strict_json_ok=False)
        res.json_findings.append(
            AuditFinding(
                check="strict_json",
                severity="error",
                location="$",
                message=f"Strict JSON parse failed: {exc}",
            )
        )
        return res

    path_leaks = scan_path_leaks(data)
    arith_checks, arith_passed, arith_findings, verified_metrics = check_arithmetic(data)
    vision_checked, vision_checks, vision_findings = check_vision_cohorts(rel, data)
    semantic_checked, semantic_checks, semantic_findings, semantic_reports = check_coding_agent_semantics(rel, data)
    release_highlights = extract_wave8_highlights(rel, data, semantic_reports)

    return FileAuditResult(
        rel_path=rel,
        category=category,
        strict_json_ok=True,
        path_leaks=path_leaks,
        arithmetic_checks=arith_checks,
        arithmetic_passed=arith_passed,
        arithmetic_findings=arith_findings,
        verified_metrics=verified_metrics,
        vision_checked=vision_checked,
        vision_checks=vision_checks,
        vision_findings=vision_findings,
        semantic_checked=semantic_checked,
        semantic_checks=semantic_checks,
        semantic_findings=semantic_findings,
        semantic_reports=semantic_reports,
        release_highlights=release_highlights,
        metadata=_extract_receipt_metadata(data),
    )


def discover_post_v210_receipts(
    repo_root: Path = REPO_ROOT,
    base_ref: str = DEFAULT_BASE_REF,
    results_dir: Path | None = None,
    explicit_files: list[Path] | None = None,
) -> tuple[list[tuple[Path, str]], str]:
    """Return sorted list of (abs_path, rel_path) pairs and discovery source description."""
    if explicit_files:
        pairs: list[tuple[Path, str]] = []
        for p in explicit_files:
            ap = p.resolve()
            try:
                rel = ap.relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                rel = ap.name
            pairs.append((ap, rel))
        return sorted(pairs, key=lambda x: x[1]), "explicit --files"

    if results_dir is not None:
        rd = results_dir.resolve()
        pairs = []
        for p in sorted(rd.rglob("*.json")):
            if p.is_file():
                rel = p.relative_to(rd).as_posix()
                pairs.append((p, rel))
        return pairs, f"directory scan ({rd.name})"

    # Default: git diff against arcane-v2.10-universal tag
    try:
        out = subprocess.check_output(
            [
                "git",
                "-C",
                str(repo_root),
                "diff",
                "--name-only",
                "--diff-filter=ACMR",
                f"{base_ref}..HEAD",
                "--",
                "results/*.json",
                "results/**/*.json",
            ],
            text=True,
            encoding="utf-8",
            stderr=subprocess.PIPE,
        )
        pairs = []
        for line in out.splitlines():
            rel = line.strip()
            if not rel:
                continue
            ap = repo_root / rel
            if ap.is_file():
                pairs.append((ap, rel))
        return sorted(pairs, key=lambda x: x[1]), f"git diff {base_ref}..HEAD"
    except Exception:
        # Fallback if tag or git is unavailable (e.g., shallow export)
        rd = repo_root / "results"
        pairs = []
        if rd.is_dir():
            for p in sorted(rd.rglob("*.json")):
                if p.is_file():
                    rel = p.relative_to(repo_root).as_posix()
                    pairs.append((p, rel))
        return pairs, "fallback results/ scan"


def run_audit(
    file_pairs: list[tuple[Path, str]],
    discovery_source: str,
) -> dict[str, Any]:
    file_results = [audit_receipt_file(ap, rel) for ap, rel in file_pairs]

    total_files = len(file_results)
    strict_json_pass = sum(1 for r in file_results if r.strict_json_ok)
    strict_json_fail = total_files - strict_json_pass
    path_leak_files = [r for r in file_results if r.path_leaks]
    total_path_leaks = sum(len(r.path_leaks) for r in file_results)
    total_arith_checks = sum(r.arithmetic_checks for r in file_results)
    total_arith_passed = sum(r.arithmetic_passed for r in file_results)
    arith_verified_files = [r for r in file_results if r.arithmetic_status == "PASS"]
    arith_unverified_files = [r for r in file_results if r.arithmetic_status == "UNVERIFIED_SCHEMA"]
    arith_fail_files = [r for r in file_results if r.arithmetic_findings]
    total_arith_discrepancies = sum(len(r.arithmetic_findings) for r in file_results)
    vision_files = [r for r in file_results if r.vision_checked]
    total_vision_checks = sum(r.vision_checks for r in file_results)
    vision_fail_files = [r for r in file_results if r.vision_findings]
    total_vision_violations = sum(len(r.vision_findings) for r in file_results)
    semantic_files = [r for r in file_results if r.semantic_checked]
    total_semantic_checks = sum(r.semantic_checks for r in file_results)
    total_semantic_errors = sum(
        sum(1 for f in r.semantic_findings if f.severity == "error") for r in file_results
    )
    total_semantic_warnings = sum(
        sum(1 for f in r.semantic_findings if f.severity == "warning") for r in file_results
    )
    total_errors = sum(r.error_count for r in file_results)

    categories: dict[str, dict[str, Any]] = {}
    for r in file_results:
        cat = categories.setdefault(
            r.category,
            {
                "files": 0,
                "passed": 0,
                "path_leak_files": 0,
                "arith_verified_files": 0,
                "arith_unverified_files": 0,
                "arith_checks": 0,
                "arith_discrepancies": 0,
                "vision_files": 0,
                "vision_violations": 0,
                "receipts": [],
            },
        )
        cat["files"] += 1
        if r.passed:
            cat["passed"] += 1
        if r.path_leaks:
            cat["path_leak_files"] += 1
        if r.arithmetic_status == "PASS":
            cat["arith_verified_files"] += 1
        elif r.arithmetic_status == "UNVERIFIED_SCHEMA":
            cat["arith_unverified_files"] += 1
        cat["arith_checks"] += r.arithmetic_checks
        cat["arith_discrepancies"] += len(r.arithmetic_findings)
        if r.vision_checked:
            cat["vision_files"] += 1
        cat["vision_violations"] += len(r.vision_findings)
        cat["receipts"].append(r.rel_path)

    return {
        "schema": "arcane-v211-receipt-audit/v1",
        "discovery_source": discovery_source,
        "summary": {
            "total_files": total_files,
            "files_clean": sum(1 for r in file_results if r.passed),
            "files_with_errors": sum(1 for r in file_results if not r.passed),
            "strict_json_pass": strict_json_pass,
            "strict_json_fail": strict_json_fail,
            "path_leak_file_count": len(path_leak_files),
            "path_leak_total_hits": total_path_leaks,
            "arithmetic_verified_files": len(arith_verified_files),
            "arithmetic_unverified_files": len(arith_unverified_files),
            "arithmetic_checks": total_arith_checks,
            "arithmetic_passed": total_arith_passed,
            "arithmetic_discrepancy_files": len(arith_fail_files),
            "arithmetic_discrepancies": total_arith_discrepancies,
            "vision_files_checked": len(vision_files),
            "vision_checks": total_vision_checks,
            "vision_violation_files": len(vision_fail_files),
            "vision_violations": total_vision_violations,
            "semantic_files_checked": len(semantic_files),
            "semantic_checks": total_semantic_checks,
            "semantic_errors": total_semantic_errors,
            "semantic_warnings": total_semantic_warnings,
            "total_errors": total_errors,
            "all_clean": total_errors == 0 and total_files > 0,
        },
        "categories": categories,
        "files": [r.to_dict() for r in file_results],
    }


def render_summary_markdown(report: dict[str, Any]) -> str:
    """Render a paste-ready Wave 8 `arcane-v2.11-universal` release-notes staging report."""
    s = report["summary"]
    arith_gate_status = (
        "FAIL"
        if s["arithmetic_discrepancies"] > 0
        else ("PASS" if s["arithmetic_checks"] > 0 else "UNVERIFIED")
    )
    vision_gate_status = (
        "FAIL"
        if s["vision_violations"] > 0
        else ("PASS" if s["vision_checks"] > 0 else "UNVERIFIED")
    )
    sem_err = s.get("semantic_errors", 0)
    sem_warn = s.get("semantic_warnings", 0)
    sem_chk = s.get("semantic_checks", 0)
    sem_files = s.get("semantic_files_checked", 0)
    semantic_gate_status = (
        "FAIL"
        if sem_err > 0
        else ("PASS_WITH_DISCLOSED_CAVEATS" if sem_warn > 0 else ("PASS" if sem_chk > 0 else "UNVERIFIED"))
    )
    lines: list[str] = [
        "# Arcane v2.11 Receipt Cross-Validation Staging Report",
        "",
        f"- **Discovery source:** `{report['discovery_source']}`",
        f"- **Receipts audited:** `{s['total_files']}` (`{s['files_clean']}` clean, `{s['files_with_errors']}` with findings)",
        f"- **Arithmetic coverage:** `{s['arithmetic_verified_files']}` files verified (`{s['arithmetic_checks']}` checks), `{s['arithmetic_unverified_files']}` unverified schema (no per-request array)",
        f"- **Overall audit status:** `{'PASS (all clean)' if s['all_clean'] else 'FINDINGS DETECTED'}`",
        "",
        "## Automated Auditor Gate Summary",
        "",
        "| Gate | Checked | Passed | Findings | Status |",
        "|---|---:|---:|---:|---|",
        f"| (a) Strict JSON (no NaN/Infinity) | {s['total_files']} files | {s['strict_json_pass']} | {s['strict_json_fail']} | {'PASS' if s['strict_json_fail'] == 0 else 'FAIL'} |",
        f"| (b) Zero local path leaks (`/home/`, `/mnt/`, `C:\\Users\\`, ...) | {s['total_files']} files | {s['total_files'] - s['path_leak_file_count']} | {s['path_leak_total_hits']} hits in {s['path_leak_file_count']} files | {'PASS' if s['path_leak_total_hits'] == 0 else 'FAIL'} |",
        f"| (c) Per-request arithmetic recomputation (`sum(ct)/wall`, `sum(pt)/wall` e2e input goodput, counts, summary copies) | {s['arithmetic_checks']} checks ({s['arithmetic_verified_files']} verified / {s['arithmetic_unverified_files']} unverified files) | {s['arithmetic_passed']} | {s['arithmetic_discrepancies']} | {arith_gate_status} |",
        f"| (d) `#790`/`#795` Vision FPS separation & cohort non-mixing | {s['vision_checks']} checks ({s['vision_files_checked']} files) | {s['vision_checks'] - s['vision_violations']} | {s['vision_violations']} | {vision_gate_status} |",
        f"| (e) `#805` Coding-agent semantic arithmetic & DSML tool separation | {sem_chk} checks ({sem_files} files) | {sem_chk - sem_err} | {sem_err} err / {sem_warn} disclosed caveat(s) | {semantic_gate_status} |",
        "",
        "## Coverage by Wave 8 Release Category",
        "",
        "| Category | Receipts | Clean | Path-Leak Files | Arith Verified / Unverified | Arith Checks | Arith Discrep. | Vision Files | Vision Viol. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat_name, c in report["categories"].items():
        lines.append(
            f"| {cat_name} | {c['files']} | {c['passed']} | {c['path_leak_files']} | "
            f"{c['arith_verified_files']} / {c['arith_unverified_files']} | "
            f"{c['arith_checks']} | {c['arith_discrepancies']} | {c['vision_files']} | {c['vision_violations']} |"
        )

    # Wave 8 (arcane-v2.11-universal) release-notes flagship highlights extracted live from audited JSON receipts
    _WAVE8_GROUP_ORDER = (
        "MiniCPM-o 5.5 Speech (Stage 5A-5F)",
        "MiniCPM-o 5.5 Vision (Waves 1..7, #790 Non-Mixed Scopes)",
        "DeepSeek-V4.1 (6x EP6 & 4x EP4)",
        "Qwen4-35B-A3B-XeBit4 (6x B70 Burst & 96-Req Chaos)",
        "Inkling-2-Mini (6x B70 Burst & Chaos)",
        "Muse-Glimmer-1.5 Multi-GPU & Chaos",
        "LFM2.5-24B-A2B (6x B70 Burst & DSpark A/B)",
        "3-Model Co-Residency, #810 Hot-Swap & Mixed Soak",
        "Zero-oneAPI (env -i), Graceful SIGTERM & #804 Budget",
    )
    grouped_hl: dict[str, list[dict[str, Any]]] = {}
    for f in report["files"]:
        for hl in f.get("release_highlights") or []:
            grouped_hl.setdefault(str(hl["group"]), []).append(hl)
    if grouped_hl:
        lines.extend([
            "",
            "## Wave 8 (`arcane-v2.11-universal`) Release-Ready Flagship Highlights (Extracted Live From JSON)",
            "",
        ])
        ordered_groups = [g for g in _WAVE8_GROUP_ORDER if g in grouped_hl] + [
            g for g in grouped_hl if g not in _WAVE8_GROUP_ORDER
        ]
        for grp in ordered_groups:
            lines.extend([
                f"### {grp}",
                "",
                "| Receipt | Cohort / Milestone | Verified Numbers (Live JSON) | Disclosed Caveats / Scope |",
                "|---|---|---|---|",
            ])
            for hl in grouped_hl[grp]:
                cav_s = hl.get("caveat") or "-"
                lines.append(
                    f"| `{hl['rel_path']}` | `{hl['label']}` | {hl['summary']} | {cav_s} |"
                )
            lines.append("")

    # Verified release-facing headline rates, pass counts, ABBA speedups, DSpark decode, & multi-turn TTFT speedups
    _HEADLINE_METRICS = frozenset({
        "aggregate_completion_tok_s",
        "ttft_speedup_vs_t1_cold",
        "ttft_speedup_vs_projected_cold",
        "ttft_speedup_vs_baseline",
        "wall_reduction_pct_vs_baseline",
        "agg_tok_s_delta_pct_vs_baseline",
        "turn_sustained_decode_tok_s",
        "abba_new_seq_avg_ms",
        "abba_cold_speedup_x",
        "abba_seq_speedup_x",
        "dspark_s5_decode_tok_s",
        "dspark_decode_speedup",
        "tp2_vs_tp1_pf_speedup",
        "tp2_vs_tp1_dec_speedup",
        "hotswap_max_latency_speedup_x",
        "soak_normal_pass_rate_pct",
        "prefix_cache_restore_ratio_pct",
        "qwen4_dp_scaling_speedup_vs_1x",
        "qwen4_dp_scaling_efficiency_pct",
    })
    headline_rows: list[tuple[str, str, str, Any, Any]] = []
    for f in report["files"]:
        for vm in f.get("verified_metrics") or []:
            loc_s = str(vm.get("location", ""))
            met_s = str(vm.get("metric", ""))
            if loc_s.startswith("$.summary.") or met_s in _HEADLINE_METRICS:
                # Keep aggregate_completion_tok_s scoped to non-summary containers that lack a $.summary copy
                if met_s == "aggregate_completion_tok_s" and not loc_s.endswith(".agg_decode_goodput_tok_s"):
                    continue
                headline_rows.append((f["rel_path"], loc_s, met_s, vm["reported"], vm["recomputed"]))
    if headline_rows:
        lines.extend([
            "",
            "## Verified Release-Facing Headlines (Cross-Checked Against Raw Requests, Legs, Arms & Turns)",
            "",
            "| Receipt | Field | Metric | Reported | Recomputed |",
            "|---|---|---|---:|---:|",
        ])
        for rel_p, loc_s, met_s, rep_v, rec_v in headline_rows:
            lines.append(f"| `{rel_p}` | `{loc_s}` | `{met_s}` | `{rep_v}` | `{rec_v}` |")

    semantic_rows: list[dict[str, Any]] = []
    for f in report["files"]:
        for sr in f.get("semantic_reports") or []:
            semantic_rows.append(sr)
    if semantic_rows:
        lines.extend([
            "",
            "## Coding-Agent Semantic Quality Separation (`#805`)",
            "",
            "| Receipt | Block | Protocol/Marker | Semantic Code | DSML Tool Gate | Clean Quality Pass | Finish Reasons |",
            "|---|---|---|---|---|---|---|",
        ])
        for sr in semantic_rows:
            frs = ", ".join(str(x) for x in sr["finish_reasons"])
            lines.append(
                f"| `{sr['rel_path']}` | `{sr['location']}` | `{sr['protocol_pass']}` | "
                f"`{sr['semantic_status']}` | `{sr['dsml_tool_gate']}` | "
                f"`{'YES' if sr['clean_quality_pass'] else 'NO'}` | `{frs}` |"
            )

    flagged = [f for f in report["files"] if f["error_count"] > 0]
    lines.append("")
    lines.append("## Detailed Findings & Pre-Release Residuals")
    lines.append("")
    if not flagged:
        lines.append("Zero findings across all audited receipts.")
    else:
        for f in flagged:
            lines.append(f"### `{f['rel_path']}` ({f['category']}, {f['error_count']} finding(s))")
            # Group repetitive path leaks compactly while showing exact first 3 locations
            by_check: dict[str, list[dict[str, Any]]] = {}
            for item in f["findings"]:
                by_check.setdefault(item["check"], []).append(item)
            for chk, items in by_check.items():
                lines.append(f"- **{chk}** ({len(items)} hit(s)):")
                for sample in items[:3]:
                    lines.append(f"  - `{sample['location']}`: {sample['message']}")
                if len(items) > 3:
                    lines.append(f"  - *(+{len(items) - 3} additional `{chk}` finding(s) in this file)*")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _validate_safe_out_path(out_path: Path, repo_root: Path = REPO_ROOT) -> None:
    """Refuse to overwrite site HTML, live benchmark JSON, or existing results/*.json."""
    resolved = out_path.resolve()
    if resolved.suffix.lower() in _FORBIDDEN_OVERWRITE_SUFFIXES:
        raise ValueError(f"Refusing to write staging report to HTML file: {out_path}")
    try:
        rel = resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return
    if rel in _FORBIDDEN_OVERWRITE_RELPATHS:
        raise ValueError(f"Refusing to overwrite protected site data file: {rel}")
    if rel.startswith("results/") and resolved.suffix.lower() == ".json" and resolved.exists():
        raise ValueError(f"Refusing to overwrite existing receipt JSON: {rel}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Post-v2.10 / Wave 8 receipt cross-validator and release-notes staging auditor.",
    )
    ap.add_argument(
        "--base-ref",
        default=DEFAULT_BASE_REF,
        help=f"Git base ref for post-release receipt discovery (default: {DEFAULT_BASE_REF})",
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Audit all *.json files under this directory instead of git diff discovery",
    )
    ap.add_argument(
        "--files",
        type=Path,
        nargs="+",
        default=None,
        help="Explicit receipt JSON files to audit",
    )
    ap.add_argument(
        "--summary-md",
        action="store_true",
        help="Emit clean Wave 8 release-notes staging Markdown report (default if no --json-out)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write Markdown staging report to this file (refuses site HTML / existing receipts)",
    )
    ap.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write strict JSON audit report (allow_nan=False) to this file",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any receipt has strict-JSON, path-leak, arithmetic, or cohort findings",
    )
    args = ap.parse_args(argv)

    pairs, source = discover_post_v210_receipts(
        repo_root=REPO_ROOT,
        base_ref=args.base_ref,
        results_dir=args.results_dir,
        explicit_files=args.files,
    )
    report = run_audit(pairs, source)

    if args.json_out is not None:
        _validate_safe_out_path(args.json_out)
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    md = render_summary_markdown(report)
    if args.out is not None:
        _validate_safe_out_path(args.out)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    elif args.summary_md or args.json_out is None:
        sys.stdout.write(md)

    if args.strict and not report["summary"]["all_clean"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
