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
from dataclasses import dataclass, field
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
    ("#580 DPAS & Attention", ("attn-580", "580-")),
    ("#715 LFM2.5 Planar/DPAS", ("lfm25-715", "715-")),
    ("#668 DeepSeek-V4.1 1M/8M", ("668", "1m", "8m")),
    ("4x B70 EP4", ("ep4",)),
    ("DeepSeek-V4.1 64-slot & Multi-slot", ("deepseek41",)),
    ("Muse 1.5 48-slot & 128K Lossless", ("muse-",)),
    ("MiniCPM-o Stage 5A-5F Speech", ("stage5a", "stage5b", "stage5c", "stage5d", "stage5e", "stage5f")),
    ("MiniCPM-o Stage 5G-5M & Vision", ("minicpmo55", "vision")),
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
    vision_checked: bool = False
    vision_checks: int = 0
    vision_findings: list[AuditFinding] = field(default_factory=list)
    json_findings: list[AuditFinding] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def all_findings(self) -> list[AuditFinding]:
        return (
            self.json_findings
            + self.path_leaks
            + self.arithmetic_findings
            + self.vision_findings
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
            "arithmetic_checks": self.arithmetic_checks,
            "arithmetic_passed": self.arithmetic_passed,
            "arithmetic_discrepancy_count": len(self.arithmetic_findings),
            "vision_checked": self.vision_checked,
            "vision_checks": self.vision_checks,
            "vision_violation_count": len(self.vision_findings),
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


def _first_present_int(container: dict[str, Any], keys: tuple[str, ...]) -> tuple[str, int] | None:
    for key in keys:
        if key in container and _is_int(container[key]):
            return key, int(container[key])
    return None


def _recompute_container_vs_records(
    container: dict[str, Any],
    records: list[dict[str, Any]],
    loc: str,
    stats: dict[str, int],
    findings: list[AuditFinding],
    extra_summary: dict[str, Any] | None = None,
) -> None:
    """Recompute totals, pass/HTTP/error counts, and aggregate tok/s against summary fields."""
    if not records:
        return
    # Avoid checking single-element or unrelated non-request arrays.
    has_req_signal = any(
        _extract_req_completion_tokens(r) is not None
        or _extract_req_passed(r) is not None
        or _extract_req_http_status(r) is not None
        for r in records
    )
    if not has_req_signal:
        return

    n = len(records)
    # 1. Total count check
    total_match = _first_present_int(container, ("total_count", "total_reqs", "total_requests", "n_requests"))
    if total_match is not None:
        k, reported_total = total_match
        stats["checks"] += 1
        if reported_total == n:
            stats["passed"] += 1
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

    # 2. Completion token sum + aggregate tok/s check
    cts = [_extract_req_completion_tokens(r) for r in records]
    if all(v is not None for v in cts):
        sum_ct = sum(int(v) for v in cts if v is not None)
        ct_match = _first_present_int(
            container,
            ("total_completion_tokens", "sum_completion_tokens", "completion_tokens_total", "total_ct"),
        )
        if ct_match is not None:
            k, reported_ct = ct_match
            stats["checks"] += 1
            if reported_ct == sum_ct:
                stats["passed"] += 1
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

        # Aggregate tok/s = sum(ct) / burst_wall_s
        wall_match = _first_present_num(
            container,
            ("burst_wall_s", "wall_s", "elapsed_s", "total_wall_s"),
        )
        toks_match = _first_present_num(
            container,
            (
                "aggregate_tok_s",
                "aggregate_completion_tok_s",
                "agg_tok_s",
                "goodput_tok_s",
                "completion_goodput_tok_s",
            ),
        )
        if wall_match is not None and toks_match is not None:
            wall_key, wall_s = wall_match
            toks_key, reported_tok_s = toks_match
            if wall_s > 0:
                recomputed = sum_ct / wall_s
                tol = max(0.05, 0.005 * abs(reported_tok_s))
                stats["checks"] += 1
                if abs(recomputed - reported_tok_s) <= tol:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.{toks_key}",
                            message=(
                                f"Aggregate tok/s mismatch: reported {reported_tok_s:.4f} != "
                                f"sum(ct)/{wall_key} ({sum_ct}/{wall_s:.4f} = {recomputed:.4f})"
                            ),
                            details={
                                "reported": reported_tok_s,
                                "recomputed": round(recomputed, 6),
                                "sum_ct": sum_ct,
                                "wall_s": wall_s,
                                "tolerance": round(tol, 6),
                            },
                        )
                    )

    # 3. Pass count check
    passes = [_extract_req_passed(r) for r in records]
    if all(v is not None for v in passes):
        recomputed_pass = sum(1 for v in passes if v is True)
        pass_match = _first_present_int(container, ("pass_count", "passed_count", "ok_count", "graded_pass_count"))
        if pass_match is not None:
            k, reported_pass = pass_match
            stats["checks"] += 1
            if reported_pass == recomputed_pass:
                stats["passed"] += 1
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

    # 4. HTTP 200 count check
    statuses = [_extract_req_http_status(r) for r in records]
    if all(v is not None for v in statuses):
        recomputed_200 = sum(1 for v in statuses if v == 200)
        http_match = _first_present_int(container, ("http_200_count", "http_ok_count"))
        if http_match is not None:
            k, reported_200 = http_match
            stats["checks"] += 1
            if reported_200 == recomputed_200:
                stats["passed"] += 1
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

    # 5. Error count check
    errs = [_extract_req_has_error(r) for r in records]
    if all(v is not None for v in errs):
        recomputed_err = sum(1 for v in errs if v is True)
        err_match = _first_present_int(container, ("error_count", "failed_count", "client_errors"))
        if err_match is not None:
            k, reported_err = err_match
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

    # 6. Cross-check paired summary block (top-level `summary` or sibling `burst_summary`/`summary`)
    if isinstance(extra_summary, dict):
        if all(v is not None for v in cts):
            sum_ct = sum(int(v) for v in cts if v is not None)
            ct_m = _first_present_int(
                extra_summary,
                ("total_completion_tokens", "sum_completion_tokens", "completion_tokens_total", "total_ct"),
            )
            if ct_m is not None:
                stats["checks"] += 1
                if ct_m[1] == sum_ct:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.summary.{ct_m[0]}",
                            message=f"Summary completion token sum mismatch: reported {ct_m[1]} != sum(ct) {sum_ct}",
                            details={"reported": ct_m[1], "recomputed": sum_ct},
                        )
                    )
            wall_match = _first_present_num(
                extra_summary, ("burst_wall_s", "wall_s", "elapsed_s", "post_fix_barrier48_wall_s")
            ) or _first_present_num(container, ("burst_wall_s", "wall_s", "elapsed_s"))
            toks_match = _first_present_num(
                extra_summary,
                ("aggregate_tok_s", "aggregate_usage_tok_s", "goodput_tok_s", "completion_tok_s", "agg_tok_s"),
            )
            if wall_match is not None and toks_match is not None and wall_match[1] > 0:
                recomputed = sum_ct / wall_match[1]
                reported = toks_match[1]
                tol = max(0.05, 0.005 * abs(reported))
                stats["checks"] += 1
                if abs(recomputed - reported) <= tol:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.summary.{toks_match[0]}",
                            message=(
                                f"Summary tok/s mismatch: reported {reported:.4f} != "
                                f"sum(ct)/wall ({sum_ct}/{wall_match[1]:.4f} = {recomputed:.4f})"
                            ),
                            details={"reported": reported, "recomputed": round(recomputed, 6)},
                        )
                    )
        if all(v is not None for v in passes):
            recomputed_pass = sum(1 for v in passes if v is True)
            pass_m = _first_present_int(extra_summary, ("pass_count", "passed_count", "ok_count", "graded_pass_count"))
            if pass_m is not None:
                stats["checks"] += 1
                if pass_m[1] == recomputed_pass:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.summary.{pass_m[0]}",
                            message=f"Summary pass count mismatch: reported {pass_m[1]} != recomputed {recomputed_pass}",
                            details={"reported": pass_m[1], "recomputed": recomputed_pass},
                        )
                    )
        if all(v is not None for v in statuses):
            recomputed_200 = sum(1 for v in statuses if v == 200)
            http_m = _first_present_int(extra_summary, ("http_200_count", "http_ok_count"))
            if http_m is not None:
                stats["checks"] += 1
                if http_m[1] == recomputed_200:
                    stats["passed"] += 1
                else:
                    findings.append(
                        AuditFinding(
                            check="arithmetic",
                            severity="error",
                            location=f"{loc}.summary.{http_m[0]}",
                            message=f"Summary HTTP 200 count mismatch: reported {http_m[1]} != recomputed {recomputed_200}",
                            details={"reported": http_m[1], "recomputed": recomputed_200},
                        )
                    )


def check_arithmetic(data: Any) -> tuple[int, int, list[AuditFinding]]:
    """Walk JSON and independently recompute per-request aggregates and counts."""
    stats = {"checks": 0, "passed": 0}
    findings: list[AuditFinding] = []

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
            ):
                val = node.get(list_key)
                if isinstance(val, list) and val and all(isinstance(x, dict) for x in val):
                    extra = sibling_summary if sibling_summary is not None else (top_summary if loc in ("$", "$.raw") else None)
                    _recompute_container_vs_records(node, val, loc, stats, findings, extra_summary=extra)
            for k, v in node.items():
                _walk(v, f"{loc}.{k}")
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _walk(item, f"{loc}[{i}]")

    _walk(data, "$")
    return stats["checks"], stats["passed"], findings


def _is_vision_receipt(rel_path: str, data: Any) -> bool:
    low = Path(rel_path).name.lower()
    if any(tok in low for tok in ("vision", "w75m5g", "w75m5m", "w75m5gh")):
        return True
    if not isinstance(data, dict):
        return False
    # Check for explicit vision FPS/scope keys anywhere in top 2 levels.
    vision_keys = {
        "scope_summary",
        "vit_only_fps",
        "vit_gpu_fps",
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
_ADAPTIVE_SCOPES = frozenset({"adaptive", "reduced_slice", "reduced_slices", "adaptive_reduced"})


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
            vit_fps = _first_present_num(node, ("vit_only_fps", "vit_gpu_fps", "image_encode_fps"))
            fed_fps = _first_present_num(node, ("raw_frame_e2e_fed_fps", "raw_frame_e2e_fps"))
            done_fps = _first_present_num(node, ("committed_turn_done_fps", "committed_turn_fps"))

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
    arith_checks, arith_passed, arith_findings = check_arithmetic(data)
    vision_checked, vision_checks, vision_findings = check_vision_cohorts(rel, data)

    return FileAuditResult(
        rel_path=rel,
        category=category,
        strict_json_ok=True,
        path_leaks=path_leaks,
        arithmetic_checks=arith_checks,
        arithmetic_passed=arith_passed,
        arithmetic_findings=arith_findings,
        vision_checked=vision_checked,
        vision_checks=vision_checks,
        vision_findings=vision_findings,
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
    arith_fail_files = [r for r in file_results if r.arithmetic_findings]
    total_arith_discrepancies = sum(len(r.arithmetic_findings) for r in file_results)
    vision_files = [r for r in file_results if r.vision_checked]
    total_vision_checks = sum(r.vision_checks for r in file_results)
    vision_fail_files = [r for r in file_results if r.vision_findings]
    total_vision_violations = sum(len(r.vision_findings) for r in file_results)
    total_errors = sum(r.error_count for r in file_results)

    categories: dict[str, dict[str, Any]] = {}
    for r in file_results:
        cat = categories.setdefault(
            r.category,
            {
                "files": 0,
                "passed": 0,
                "path_leak_files": 0,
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
            "arithmetic_checks": total_arith_checks,
            "arithmetic_passed": total_arith_passed,
            "arithmetic_discrepancy_files": len(arith_fail_files),
            "arithmetic_discrepancies": total_arith_discrepancies,
            "vision_files_checked": len(vision_files),
            "vision_checks": total_vision_checks,
            "vision_violation_files": len(vision_fail_files),
            "vision_violations": total_vision_violations,
            "total_errors": total_errors,
            "all_clean": total_errors == 0 and total_files > 0,
        },
        "categories": categories,
        "files": [r.to_dict() for r in file_results],
    }


def render_summary_markdown(report: dict[str, Any]) -> str:
    """Render a paste-ready Wave 8 `arcane-v2.11-universal` release-notes staging report."""
    s = report["summary"]
    lines: list[str] = [
        "# Arcane v2.11 Receipt Cross-Validation Staging Report",
        "",
        f"- **Discovery source:** `{report['discovery_source']}`",
        f"- **Receipts audited:** `{s['total_files']}` (`{s['files_clean']}` clean, `{s['files_with_errors']}` with findings)",
        f"- **Overall audit status:** `{'PASS (all clean)' if s['all_clean'] else 'FINDINGS DETECTED'}`",
        "",
        "## Automated Auditor Gate Summary",
        "",
        "| Gate | Checked | Passed | Findings | Status |",
        "|---|---:|---:|---:|---|",
        f"| (a) Strict JSON (no NaN/Infinity) | {s['total_files']} files | {s['strict_json_pass']} | {s['strict_json_fail']} | {'PASS' if s['strict_json_fail'] == 0 else 'FAIL'} |",
        f"| (b) Zero local path leaks (`/home/`, `/mnt/`, `C:\\Users\\`, ...) | {s['total_files']} files | {s['total_files'] - s['path_leak_file_count']} | {s['path_leak_total_hits']} hits in {s['path_leak_file_count']} files | {'PASS' if s['path_leak_total_hits'] == 0 else 'FAIL'} |",
        f"| (c) Per-request arithmetic recomputation (`sum(ct)/wall`, counts) | {s['arithmetic_checks']} checks | {s['arithmetic_passed']} | {s['arithmetic_discrepancies']} | {'PASS' if s['arithmetic_discrepancies'] == 0 else 'FAIL'} |",
        f"| (d) `#790`/`#795` Vision FPS separation & cohort non-mixing | {s['vision_checks']} checks ({s['vision_files_checked']} files) | {s['vision_checks'] - s['vision_violations']} | {s['vision_violations']} | {'PASS' if s['vision_violations'] == 0 else 'FAIL'} |",
        "",
        "## Coverage by Wave 8 Release Category",
        "",
        "| Category | Receipts | Clean | Path-Leak Files | Arith Checks | Arith Discrep. | Vision Files | Vision Viol. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat_name, c in report["categories"].items():
        lines.append(
            f"| {cat_name} | {c['files']} | {c['passed']} | {c['path_leak_files']} | "
            f"{c['arith_checks']} | {c['arith_discrepancies']} | {c['vision_files']} | {c['vision_violations']} |"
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
