# SPDX-License-Identifier: Apache-2.0
"""Isolated offline Stage 2A X-Forge external-benchmark bridge adapter (Issue #662).

Fail-closed host callback parser, subprocess runner, and #746 IKC promotion gate.
Lives strictly under tools/ikc/bindings/ so tools/ikc/ core and ikc/ikc.pyz stay
untouched and vendor/orchestrator-free. Reuses existing #746 IKC validation,
offline artifact scanning, plan hashing, receipt verification, and A/A-calibrated
ABBA/BAAB paired confidence intervals (common.py, offline.py, timing.py).
"""
from argparse import Namespace
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import signal
import subprocess
import sys
import tempfile
import time

_TOOLS_DIR = str(Path(__file__).resolve().parents[2])
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from ikc import common, offline, timing  # noqa: E402

ADAPTER_SCHEMA = "ikc.xforge_bridge.stage2a.v1"

# --- Authoritative Stage 2A Verdict Taxonomy ---
VERDICT_ACCEPT_CANDIDATE = "ACCEPT_CANDIDATE"
VERDICT_PROMOTE_ELIGIBLE = "PROMOTE_ELIGIBLE"
VERDICT_REJECT_SLOWER = "REJECT_SLOWER"
VERDICT_INCONCLUSIVE_NOISE = "INCONCLUSIVE_NOISE"
VERDICT_INCONCLUSIVE_UNDERPOWERED = "INCONCLUSIVE_UNDERPOWERED"
VERDICT_INCONCLUSIVE_DISAGREEMENT = "INCONCLUSIVE_DISAGREEMENT"
VERDICT_REJECT_ARTIFACT_MISMATCH = "REJECT_ARTIFACT_MISMATCH"
VERDICT_REJECT_PARTIAL_OUTPUT = "REJECT_PARTIAL_OUTPUT"
VERDICT_REJECT_BAD_STATUS = "REJECT_BAD_STATUS"
VERDICT_REJECT_MISSING_DONE = "REJECT_MISSING_DONE"
VERDICT_REJECT_TIMEOUT = "REJECT_TIMEOUT"
VERDICT_REJECT_MALFORMED_TIMING = "REJECT_MALFORMED_TIMING"
VERDICT_REJECT_GATE_VIOLATION = "REJECT_GATE_VIOLATION"
VERDICT_REJECT_ORACLE_FAIL = "REJECT_ORACLE_FAIL"
VERDICT_REJECT_DUPLICATE_KEY = "REJECT_DUPLICATE_KEY"
VERDICT_REJECT_RARE_SHAPE_REGRESSION = "REJECT_RARE_SHAPE_REGRESSION"
VERDICT_REJECT_PLAN_MISMATCH = "REJECT_PLAN_MISMATCH"

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_STRICT_FLOAT_RE = re.compile(
    r"^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|infinity)$",
    re.IGNORECASE,
)
_STRICT_INT_RE = re.compile(r"^[+-]?\d+$")

# Canonical recognized scalar keys and aliases. Any exact duplicate, case-variant
# duplicate, or alias collision resolving to the same canonical key fails closed.
KEY_ALIASES = {
    "CORRECTNESS": "CORRECTNESS",
    "ORACLE": "CORRECTNESS",
    "ORACLE_STATUS": "CORRECTNESS",
    "VERIFICATION": "CORRECTNESS",
    "BASELINE_MS": "BASELINE_MS",
    "BASE_MS": "BASELINE_MS",
    "REF_MS": "BASELINE_MS",
    "REFERENCE_MS": "BASELINE_MS",
    "CANDIDATE_MS": "CANDIDATE_MS",
    "CAND_MS": "CANDIDATE_MS",
    "KERNEL_MS": "CANDIDATE_MS",
    "OPTIMIZED_MS": "CANDIDATE_MS",
    "OPT_MS": "CANDIDATE_MS",
    "TIME_MS": "CANDIDATE_MS",
    "SPEEDUP": "SPEEDUP",
    "SPEEDUP_X": "SPEEDUP",
    "RATIO": "SPEEDUP",
    "BASELINE_SHA256": "BASELINE_SHA256",
    "BASELINE_ARTIFACT_SHA256": "BASELINE_SHA256",
    "REF_SHA256": "BASELINE_SHA256",
    "CANDIDATE_SHA256": "CANDIDATE_SHA256",
    "CANDIDATE_ARTIFACT_SHA256": "CANDIDATE_SHA256",
    "ARTIFACT_SHA256": "CANDIDATE_SHA256",
    "SHAPE_COVERAGE": "SHAPE_COVERAGE",
    "SHAPES": "SHAPE_COVERAGE",
    "COVERED_SHAPES": "SHAPE_COVERAGE",
    "SCAN_STATUS": "SCAN_STATUS",
    "IKC_SCAN_STATUS": "SCAN_STATUS",
    "SPILL_COUNT": "SPILL_COUNT",
    "SPILLS": "SPILL_COUNT",
    "SPILL_BYTES": "SPILL_COUNT",
    "MODIFIED_FILES": "MODIFIED_FILES",
    "PLAN_SHA256": "PLAN_SHA256",
    "ORACLE_ID": "ORACLE_ID",
    "PROFILE_ID": "PROFILE_ID",
    "HOST_ID": "HOST_ID",
}

MULTI_RECORD_KEYS = frozenset({"SHAPE_RESULT"})

_FORBIDDEN_ENV_KEYS = frozenset({
    "IKC_ALLOW_SPILL",
    "IKC_SKIP_SCAN",
    "IKC_SKIP_ORACLE",
    "IKC_RELAX_ORACLE",
    "IKC_DISABLE_GATES",
    "B70_SKIP_ORACLE",
    "B70_ALLOW_SPILL",
    "B70_RELAX_MODE",
    "XFORGE_SKIP_ORACLE",
    "XFORGE_ALLOW_SPILL",
    "XFORGE_RELAX_TOLERANCE",
})

_FORBIDDEN_FLAG_PATTERNS = (
    re.compile(r"^--(?:allow-spill|skip-spill(?:-check)?|skip-oracle|relax-oracle|no-oracle|disable-gates)$", re.I),
    re.compile(r"^--(?:rtol|atol|tolerance)(?:=|$)", re.I),
    re.compile(r"^--mode=(?:balanced|fast|lossy|approx)$", re.I),
)

_UNSUPPORTED_MARKERS = frozenset({"unsupported", "unknown", "unavailable", "unmeasured"})


def _is_valid_sha256(value) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value.strip()))


def _parse_positive_float(raw, label: str) -> float:
    """Strictly parse a positive finite float via tools/ikc/common.number()."""
    if isinstance(raw, bool):
        raise ValueError(f"invalid numeric value for {label}: {raw!r}")
    if isinstance(raw, (int, float)):
        return float(common.number(raw, label, positive=True))
    if not isinstance(raw, str):
        raise ValueError(f"invalid numeric value for {label}: {raw!r}")
    text = raw.strip()
    if not text or not _STRICT_FLOAT_RE.fullmatch(text):
        raise ValueError(f"malformed numeric value for {label}: {raw!r}")
    val = float(text)
    return float(common.number(val, label, positive=True))


def _parse_nonneg_int(raw, label: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"invalid integer value for {label}: {raw!r}")
    if isinstance(raw, int):
        return int(common.number(raw, label, integer=True, positive=False))
    if isinstance(raw, str):
        text = raw.strip()
        if not _STRICT_INT_RE.fullmatch(text):
            raise ValueError(f"malformed integer value for {label}: {raw!r}")
        return int(common.number(int(text), label, integer=True, positive=False))
    raise ValueError(f"invalid integer value for {label}: {raw!r}")


def _parse_string_list(raw, label: str) -> list[str]:
    """Parse comma-separated or JSON-array string list, rejecting duplicates or empties."""
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError(f"empty {label}")
        if text.startswith("["):
            try:
                parsed = json.loads(text, object_pairs_hook=common.unique_keys)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON list for {label}: {exc}") from exc
            if not isinstance(parsed, list):
                raise ValueError(f"{label} must be a list")
            items = parsed
        else:
            items = [part.strip() for part in text.split(",")]
    else:
        raise ValueError(f"invalid {label}: {raw!r}")
    if not items or any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError(f"{label} contains empty or non-string entries")
    cleaned = [item.strip() for item in items]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"duplicate entries in {label}")
    return cleaned


def _parse_shape_record(raw: str) -> dict:
    """Parse one SHAPE_RESULT stdout line (JSON object or key=value pairs)."""
    text = raw.strip()
    if not text:
        raise ValueError("empty SHAPE_RESULT payload")
    if text.startswith("{"):
        try:
            obj = json.loads(text, object_pairs_hook=common.unique_keys)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"invalid SHAPE_RESULT JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError("SHAPE_RESULT JSON must be an object")
        return obj
    tokens = text.split()
    if len(tokens) < 2:
        raise ValueError(f"truncated SHAPE_RESULT line: {raw!r}")
    rec = {}
    if "=" not in tokens[0]:
        rec["shape"] = tokens[0]
        kv_tokens = tokens[1:]
    else:
        kv_tokens = tokens
    for tok in kv_tokens:
        if "=" not in tok:
            raise ValueError(f"malformed SHAPE_RESULT token: {tok!r}")
        k, v = tok.split("=", 1)
        key = k.strip().lower()
        val = v.strip()
        if not key or not val:
            raise ValueError(f"empty key/value in SHAPE_RESULT token: {tok!r}")
        if key in rec:
            raise ValueError(f"duplicate key {key!r} in SHAPE_RESULT")
        rec[key] = val
    return rec


def parse_xforge_stdout(stdout: str, *, stderr: str = "") -> dict:
    """Parse X-Forge external-benchmark callback stdout ONLY.

    Contract guarantees:
    - Never reads or merges stderr into parsed fields or DONE detection.
    - Requires DONE strictly as the last non-empty stdout line (and no earlier DONE).
    - Enforces unique canonical recognized keys (rejecting exact duplicates,
      case variants, alias collisions, and duplicate SHAPE_RESULT shape IDs).
    """
    if not isinstance(stdout, str):
        return dict(
            ok=False,
            error_verdict=VERDICT_REJECT_PARTIAL_OUTPUT,
            error="stdout must be a string",
            fields={},
            raw_keys={},
            shape_results=[],
            stderr_diagnostics=str(stderr) if stderr is not None else "",
        )
    stderr_diag = stderr if isinstance(stderr, str) else ""
    non_empty = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not non_empty:
        return dict(
            ok=False,
            error_verdict=VERDICT_REJECT_PARTIAL_OUTPUT,
            error="empty stdout",
            fields={},
            raw_keys={},
            shape_results=[],
            stderr_diagnostics=stderr_diag,
        )

    done_indices = [idx for idx, line in enumerate(non_empty) if line == "DONE"]
    if not done_indices:
        return dict(
            ok=False,
            error_verdict=VERDICT_REJECT_MISSING_DONE,
            error="missing DONE sentinel on stdout",
            fields={},
            raw_keys={},
            shape_results=[],
            stderr_diagnostics=stderr_diag,
        )
    if done_indices[-1] != len(non_empty) - 1:
        return dict(
            ok=False,
            error_verdict=VERDICT_REJECT_MISSING_DONE,
            error="trailing non-empty output after DONE sentinel on stdout",
            fields={},
            raw_keys={},
            shape_results=[],
            stderr_diagnostics=stderr_diag,
        )
    if len(done_indices) > 1:
        return dict(
            ok=False,
            error_verdict=VERDICT_REJECT_MISSING_DONE,
            error="duplicate DONE sentinel lines on stdout",
            fields={},
            raw_keys={},
            shape_results=[],
            stderr_diagnostics=stderr_diag,
        )

    fields = {}
    raw_keys = {}
    shape_results = []
    seen_shapes = set()

    for line in non_empty[:-1]:
        if ":" not in line:
            upper_tok = line.strip().upper()
            if upper_tok in KEY_ALIASES or upper_tok in MULTI_RECORD_KEYS or line.startswith("{"):
                return dict(
                    ok=False,
                    error_verdict=VERDICT_REJECT_PARTIAL_OUTPUT,
                    error=f"truncated or malformed stdout line: {line!r}",
                    fields=fields,
                    raw_keys=raw_keys,
                    shape_results=shape_results,
                    stderr_diagnostics=stderr_diag,
                )
            continue

        raw_key, raw_val = line.split(":", 1)
        norm_key = raw_key.strip().upper()
        val = raw_val.strip()

        if norm_key in MULTI_RECORD_KEYS:
            try:
                rec = _parse_shape_record(val)
            except ValueError as exc:
                msg = str(exc)
                verdict = (
                    VERDICT_REJECT_DUPLICATE_KEY
                    if "duplicate" in msg.lower()
                    else VERDICT_REJECT_PARTIAL_OUTPUT
                )
                return dict(
                    ok=False,
                    error_verdict=verdict,
                    error=msg,
                    fields=fields,
                    raw_keys=raw_keys,
                    shape_results=shape_results,
                    stderr_diagnostics=stderr_diag,
                )
            shape_id = rec.get("shape")
            if not isinstance(shape_id, str) or not shape_id.strip():
                return dict(
                    ok=False,
                    error_verdict=VERDICT_REJECT_PARTIAL_OUTPUT,
                    error="SHAPE_RESULT missing non-empty 'shape' identifier",
                    fields=fields,
                    raw_keys=raw_keys,
                    shape_results=shape_results,
                    stderr_diagnostics=stderr_diag,
                )
            shape_id = shape_id.strip()
            if shape_id in seen_shapes:
                return dict(
                    ok=False,
                    error_verdict=VERDICT_REJECT_DUPLICATE_KEY,
                    error=f"duplicate SHAPE_RESULT for shape {shape_id!r}",
                    fields=fields,
                    raw_keys=raw_keys,
                    shape_results=shape_results,
                    stderr_diagnostics=stderr_diag,
                )
            seen_shapes.add(shape_id)
            rec["shape"] = shape_id
            shape_results.append(rec)
            continue

        canonical = KEY_ALIASES.get(norm_key)
        if canonical is None:
            continue

        if canonical in fields:
            prev_raw = raw_keys[canonical]
            return dict(
                ok=False,
                error_verdict=VERDICT_REJECT_DUPLICATE_KEY,
                error=(
                    f"duplicate or colliding canonical key {canonical!r} "
                    f"(first seen as {prev_raw!r}, repeated as {raw_key.strip()!r})"
                ),
                fields=fields,
                raw_keys=raw_keys,
                shape_results=shape_results,
                stderr_diagnostics=stderr_diag,
            )
        fields[canonical] = val
        raw_keys[canonical] = raw_key.strip()

    return dict(
        ok=True,
        error_verdict=None,
        error=None,
        fields=fields,
        raw_keys=raw_keys,
        shape_results=shape_results,
        stderr_diagnostics=stderr_diag,
    )


def _normalize_rel_path(path_str: str) -> str:
    if not isinstance(path_str, str) or not path_str.strip():
        raise ValueError(f"invalid path: {path_str!r}")
    norm = path_str.strip().replace("\\", "/")
    p = PurePosixPath(norm)
    if p.is_absolute() or norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"absolute path not allowed in allowlist check: {path_str!r}")
    if ".." in p.parts:
        raise ValueError(f"path traversal not allowed in allowlist check: {path_str!r}")
    return p.as_posix()


def _check_unsupported_field(container: dict, field: str, scope: str, reasons: list[str]) -> None:
    if field not in container:
        return
    val = container.get(field)
    if val is None:
        reasons.append(f"IKC scan {scope} reported null/unknown {field}")
        return
    if isinstance(val, str) and val.strip().lower() in _UNSUPPORTED_MARKERS:
        reasons.append(f"IKC scan {scope} reported unsupported/unknown {field}={val!r}")
        return
    if isinstance(val, dict):
        st = val.get("status")
        if isinstance(st, str) and st.strip().lower() in (_UNSUPPORTED_MARKERS | {"fail", "warn"}):
            reasons.append(f"IKC scan {scope} field {field} has non-pass status={st!r}")
        if val.get("value") is None:
            reasons.append(f"IKC scan {scope} field {field} has null value")


def _extract_scan_spills(
    scan_doc: dict,
    *,
    expected_candidate_sha256: str,
    expected_profile_id: str,
    expected_plan_sha256: str | None = None,
) -> tuple[bool, list[str], dict]:
    """Validate an authoritative IKC offline scan report via tools/ikc/offline.py helpers.

    Enforces:
    - status == 'pass' (no fail/warn/unsupported/missing)
    - exact 64-hex sha256 provenance bound to expected_candidate_sha256
    - exact profile_id provenance bound to expected_profile_id
    - optional plan_sha256 binding when expected_plan_sha256 or report plan_sha256 is present
    - zero spills across all _SPILL_FIELDS, per-kernel items, and diagnostics
    - zero unsupported/unknown spill or coverage fields
    """
    reasons = []
    if not isinstance(scan_doc, dict):
        return False, ["missing or non-dict IKC scan report"], {"scan_status": None, "spill_count": None}

    status = scan_doc.get("status")
    if status != "pass":
        reasons.append(f"IKC scan status must be 'pass', got {status!r}")

    # Provenance binding: profile_id
    rep_profile = scan_doc.get("profile_id")
    if not isinstance(rep_profile, str) or not rep_profile.strip():
        reasons.append("IKC scan report missing provenance profile_id")
    elif rep_profile.strip() != expected_profile_id:
        reasons.append(
            f"IKC scan report profile_id mismatch: expected {expected_profile_id!r}, got {rep_profile!r}"
        )

    # Provenance binding: exact candidate artifact SHA-256
    rep_sha = scan_doc.get("sha256")
    if not _is_valid_sha256(rep_sha):
        reasons.append(f"IKC scan report missing or invalid 64-hex sha256: {rep_sha!r}")
    elif rep_sha.lower() != expected_candidate_sha256.lower():
        reasons.append(
            f"IKC scan report sha256 mismatch: expected {expected_candidate_sha256.lower()}, got {rep_sha.lower()}"
        )
    if "candidate_sha256" in scan_doc:
        rep_csha = scan_doc.get("candidate_sha256")
        if not _is_valid_sha256(rep_csha) or rep_csha.lower() != expected_candidate_sha256.lower():
            reasons.append(
                f"IKC scan report candidate_sha256 mismatch: expected {expected_candidate_sha256.lower()}, got {rep_csha!r}"
            )

    # Provenance binding: optional plan_sha256
    rep_plan_sha = scan_doc.get("plan_sha256")
    if rep_plan_sha is not None:
        if not _is_valid_sha256(rep_plan_sha):
            reasons.append(f"IKC scan report invalid plan_sha256: {rep_plan_sha!r}")
        elif expected_plan_sha256 is not None and rep_plan_sha.lower() != expected_plan_sha256.lower():
            reasons.append(
                f"IKC scan report plan_sha256 mismatch: expected {expected_plan_sha256.lower()}, got {rep_plan_sha.lower()}"
            )

    # Coverage / unsupported-field enforcement
    if offline._spill_coverage_unknown(scan_doc):
        reasons.append("IKC scan spill coverage is unsupported/unknown")
    for cov_key in ("spill_coverage", "coverage"):
        _check_unsupported_field(scan_doc, cov_key, "report", reasons)
    for field in offline._SPILL_FIELDS:
        _check_unsupported_field(scan_doc, field, "report", reasons)

    total_spills = 0
    for field in offline._SPILL_FIELDS:
        if field in scan_doc and scan_doc.get(field) is not None:
            try:
                val = offline._metric_num(scan_doc.get(field))
            except ValueError as exc:
                reasons.append(str(exc))
                continue
            if val > 0:
                total_spills += int(val)
                reasons.append(f"IKC scan reported {field}={val}")

    try:
        items = offline._scan_items(scan_doc)
    except ValueError as exc:
        reasons.append(str(exc))
        items = []

    for _, label, item in items:
        item_status = item.get("status")
        if item_status is not None and item_status != "pass":
            reasons.append(f"IKC scan kernel {label!r} non-pass status={item_status!r}")
        for cov_key in ("spill_coverage", "coverage"):
            _check_unsupported_field(item, cov_key, f"kernel {label!r}", reasons)
        for field in offline._SPILL_FIELDS:
            _check_unsupported_field(item, field, f"kernel {label!r}", reasons)
            if field in item and item.get(field) is not None:
                try:
                    val = offline._metric_num(item.get(field))
                except ValueError as exc:
                    reasons.append(str(exc))
                    continue
                if val > 0:
                    total_spills += int(val)
                    reasons.append(f"IKC scan kernel {label!r} reported {field}={val}")
        for key, val in item.items():
            if key.endswith("_spill_count"):
                if val is None:
                    reasons.append(f"IKC scan kernel {label!r} reported null {key}")
                elif type(val) is int and val > 0:
                    total_spills += val
                    reasons.append(f"IKC scan kernel {label!r} reported {key}={val}")

    try:
        diag = offline._diagnostic_spills(scan_doc)
    except ValueError as exc:
        reasons.append(str(exc))
        diag = {"spill_hits": 0, "spill_bytes": 0}
    if diag["spill_hits"] > 0 or diag["spill_bytes"] > 0:
        total_spills += int(diag["spill_hits"])
        reasons.append(
            f"IKC scan diagnostics reported spill_hits={diag['spill_hits']} spill_bytes={diag['spill_bytes']}"
        )

    reported_spills = offline._count(scan_doc.get("spills"))
    if reported_spills is not None and reported_spills > 0:
        total_spills = max(total_spills, reported_spills)
        reasons.append(f"IKC scan reported spills={reported_spills}")

    summary = dict(
        scan_status=status,
        spill_count=total_spills,
        profile_id=rep_profile,
        sha256=rep_sha.lower() if _is_valid_sha256(rep_sha) else None,
        plan_sha256=rep_plan_sha.lower() if _is_valid_sha256(rep_plan_sha) else None,
    )
    return not reasons, reasons, summary


def check_scan_and_gate_policy(
    *,
    expected_candidate_sha256: str,
    scan_report=None,
    scan_artifact=None,
    profile_id: str = "intel-xe",
    expected_plan_sha256: str | None = None,
    scan_exit_code=None,
    parsed_fields=None,
    modified_files=None,
    allowlisted_files=None,
    allow_unchanged_diff: bool = False,
    env_overrides=None,
    extra_flags=None,
) -> tuple[bool, list[str], dict]:
    """Enforce authoritative 0-spill IKC scan provenance, allowlist diff, and anti-relaxation rules."""
    reasons = []
    parsed_fields = parsed_fields or {}
    scan_summary = dict(scan_status=None, spill_count=None, profile_id=None, sha256=None, plan_sha256=None)

    if not isinstance(profile_id, str) or not profile_id.strip():
        reasons.append(f"invalid expected profile_id: {profile_id!r}")
        expected_prof = ""
    else:
        expected_prof = profile_id.strip()

    if expected_plan_sha256 is not None and not _is_valid_sha256(expected_plan_sha256):
        reasons.append(f"invalid expected_plan_sha256: {expected_plan_sha256!r}")

    # 1. Authoritative IKC scan ONLY — callback self-claimed stdout pass/0-spill is NEVER sufficient.
    live_report = scan_report
    if scan_artifact is not None:
        code, row = offline.scan(
            Namespace(
                profile=expected_prof,
                artifact=Path(scan_artifact),
                exit_code=scan_exit_code,
                sarif=None,
            )
        )
        live_report = row
        if code != 0:
            reasons.append(f"ikc.offline.scan exited with code={code}")

    if live_report is None:
        reasons.append(
            "missing authoritative IKC scan_report or scan_artifact; "
            "callback self-reported SCAN_STATUS/SPILL_COUNT cannot satisfy 0-spill gate"
        )
    else:
        ok_scan, scan_reasons, scan_summary = _extract_scan_spills(
            live_report,
            expected_candidate_sha256=expected_candidate_sha256,
            expected_profile_id=expected_prof,
            expected_plan_sha256=expected_plan_sha256,
        )
        if not ok_scan:
            reasons.extend(scan_reasons)
        # If stdout also emitted scan fields or profile/plan hints, fail closed on any contradiction.
        if "SCAN_STATUS" in parsed_fields and parsed_fields["SCAN_STATUS"].strip() != "pass":
            reasons.append(f"stdout SCAN_STATUS must be 'pass', got {parsed_fields['SCAN_STATUS']!r}")
        if "SPILL_COUNT" in parsed_fields:
            try:
                sc = _parse_nonneg_int(parsed_fields["SPILL_COUNT"], "SPILL_COUNT")
                if sc != 0:
                    reasons.append(f"stdout SPILL_COUNT must be 0, got {sc}")
            except ValueError as exc:
                reasons.append(str(exc))
        if "PROFILE_ID" in parsed_fields and parsed_fields["PROFILE_ID"].strip() != expected_prof:
            reasons.append(
                f"stdout PROFILE_ID mismatch: expected {expected_prof!r}, got {parsed_fields['PROFILE_ID']!r}"
            )
        if expected_plan_sha256 is not None and "PLAN_SHA256" in parsed_fields:
            if parsed_fields["PLAN_SHA256"].strip().lower() != expected_plan_sha256.lower():
                reasons.append(
                    f"stdout PLAN_SHA256 mismatch: expected {expected_plan_sha256.lower()}, "
                    f"got {parsed_fields['PLAN_SHA256']!r}"
                )

    # 2. Strict allowlist enforcement with MANDATORY host modified_files diff evidence.
    if allowlisted_files is None or not isinstance(allowlisted_files, (list, tuple, set, frozenset)) or not allowlisted_files:
        reasons.append("missing or empty allowlisted_files policy (fail-closed)")
        allowed_norm = set()
    else:
        allowed_norm = set()
        for p in allowlisted_files:
            try:
                allowed_norm.add(_normalize_rel_path(p))
            except ValueError as exc:
                reasons.append(f"invalid allowlisted_files entry: {exc}")

    if modified_files is None:
        reasons.append("missing host modified_files diff evidence (fail-closed)")
    elif not isinstance(modified_files, (list, tuple, set, frozenset)):
        reasons.append(f"invalid modified_files diff evidence type: {type(modified_files).__name__}")
    elif not modified_files and not allow_unchanged_diff:
        reasons.append("empty modified_files diff evidence (fail-closed; set allow_unchanged_diff=True only for verified no-op)")
    else:
        for mf in modified_files:
            try:
                mf_norm = _normalize_rel_path(mf)
            except ValueError as exc:
                reasons.append(str(exc))
                continue
            if allowed_norm and mf_norm not in allowed_norm:
                reasons.append(f"modified file {mf_norm!r} outside allowlist {sorted(allowed_norm)}")

    # If callback stdout also printed MODIFIED_FILES, still reject any unallowlisted entry there.
    if "MODIFIED_FILES" in parsed_fields and allowed_norm:
        try:
            stdout_mods = _parse_string_list(parsed_fields["MODIFIED_FILES"], "MODIFIED_FILES")
            for mf in stdout_mods:
                mf_norm = _normalize_rel_path(mf)
                if mf_norm not in allowed_norm:
                    reasons.append(f"stdout MODIFIED_FILES entry {mf_norm!r} outside allowlist {sorted(allowed_norm)}")
        except ValueError as exc:
            reasons.append(str(exc))

    # 3. Anti-gate-relaxation check (env overrides & CLI flags)
    if env_overrides is not None:
        if not isinstance(env_overrides, dict):
            reasons.append("env_overrides must be a dict")
        else:
            for k, v in env_overrides.items():
                ku = str(k).strip().upper()
                vs = str(v).strip().lower()
                if ku in _FORBIDDEN_ENV_KEYS and vs not in ("", "0", "false", "off", "no"):
                    reasons.append(f"forbidden gate-relaxation env override {k}={v!r}")
                if ku in ("B70_MODE", "ARCANE_MODE", "QUALITY_MODE") and vs != "lossless":
                    reasons.append(f"quality mode relaxation forbidden: {k}={v!r}")

    if extra_flags is not None:
        flags = list(extra_flags)
        for idx, flag in enumerate(flags):
            fstr = str(flag).strip()
            if any(pat.match(fstr) for pat in _FORBIDDEN_FLAG_PATTERNS):
                reasons.append(f"forbidden gate-relaxation flag {fstr!r}")
            if fstr.lower() == "--mode" and idx + 1 < len(flags):
                nxt = str(flags[idx + 1]).strip().lower()
                if nxt != "lossless":
                    reasons.append(f"quality mode relaxation forbidden: --mode {nxt!r}")

    return not reasons, reasons, scan_summary


def _kill_and_reap(proc: subprocess.Popen) -> tuple[str, str, bool]:
    """Force-kill a timed-out child process (and process group on POSIX) and reap it."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
    else:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        out, err = proc.communicate(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        out, err = proc.communicate()
    reaped = proc.poll() is not None
    return out or "", err or "", reaped


def run_external_benchmark(
    command,
    *,
    timeout_s: float = 30.0,
    cwd=None,
    env=None,
) -> dict:
    """Execute an isolated external benchmark command with strict stdout/stderr separation.

    Never uses shell=True. Kills and reaps the child process on timeout.
    """
    timeout_val = _parse_positive_float(timeout_s, "timeout_s")
    if not isinstance(command, (list, tuple)) or not command or not all(isinstance(c, str) and c for c in command):
        raise ValueError("command must be a non-empty sequence of non-empty strings")

    popen_kwargs = dict(
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(cwd) if cwd is not None else None,
        env=env,
    )
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True

    t0 = time.monotonic()
    proc = subprocess.Popen(list(command), **popen_kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=timeout_val)
        elapsed_s = time.monotonic() - t0
        return dict(
            exitcode=proc.returncode,
            stdout=stdout or "",
            stderr=stderr or "",
            timed_out=False,
            elapsed_s=elapsed_s,
            pid=proc.pid,
            reaped=proc.poll() is not None,
        )
    except subprocess.TimeoutExpired:
        out, err, reaped = _kill_and_reap(proc)
        elapsed_s = time.monotonic() - t0
        return dict(
            exitcode=None,
            stdout=out,
            stderr=err,
            timed_out=True,
            elapsed_s=elapsed_s,
            pid=proc.pid,
            reaped=reaped,
        )


def _fail_result(verdict: str, reason: str, *, errors=None, stderr_diagnostics="", metrics=None,
                 identity=None, shape_summary=None, scan_summary=None) -> dict:
    err_list = list(errors) if errors else [reason]
    return dict(
        schema=ADAPTER_SCHEMA,
        ok=False,
        verdict=verdict,
        reason=reason,
        errors=err_list,
        metrics=metrics or {},
        identity=identity or {},
        shape_summary=shape_summary or {},
        scan_summary=scan_summary or {},
        stderr_diagnostics=stderr_diagnostics,
    )


def evaluate_trial(
    *,
    exitcode,
    stdout: str,
    stderr: str = "",
    timed_out: bool = False,
    expected_baseline_sha256: str,
    expected_candidate_sha256: str | None = None,
    expected_shapes,
    ratio_rtol: float = 1e-3,
    min_shape_ratio: float = 0.98,
    scan_report=None,
    scan_artifact=None,
    profile_id: str = "intel-xe",
    expected_plan_sha256: str | None = None,
    scan_exit_code=None,
    modified_files=None,
    allowlisted_files=None,
    allow_unchanged_diff: bool = False,
    env_overrides=None,
    extra_flags=None,
    shape_results=None,
    native_oracle_passed: bool | None = None,
    aa_samples=None,
    aa_threshold: float = 0.99,
    min_accept_speedup: float | None = None,
) -> dict:
    """Evaluate one X-Forge external-benchmark callback result fail-closed.

    Enforces all Stage 2A contract invariants:
    1. Independent 64-hex expected_baseline_sha256 and expected_candidate_sha256 are MANDATORY.
    2. Timeout and non-zero exitcode strictly override stdout text.
    3. Stdout-only parsing (stderr kept strictly separate for diagnostics).
    4. DONE required strictly as the last non-empty stdout line.
    5. Unique canonical recognized keys (rejects exact duplicates & alias collisions).
    6. Exact 'CORRECTNESS: pass' token (and optional native_oracle_passed=True).
    7. Finite positive baseline_ms/candidate_ms/speedup via common.number() and
       tight ratio consistency |speedup - baseline_ms/candidate_ms| / expected <= ratio_rtol.
    8. Valid 64-hex baseline_sha256 & candidate_sha256 matching host-pinned hashes,
       plus exact shape_coverage matching expected_shapes.
    9. Authoritative 0-spill IKC scan provenance bound to candidate_sha256 + profile_id
       (no unsupported coverage, no self-claimed stdout pass), MANDATORY host
       modified_files diff evidence within allowlisted_files, and anti-relaxation veto.
    10. MANDATORY actual per-shape SHAPE_RESULT measurements for every expected shape
        (bare SHAPE_COVERAGE name lists rejected) + rare-shape regression veto.
    11. Performance classification: REJECT_SLOWER / INCONCLUSIVE_NOISE / ACCEPT_CANDIDATE.
    """
    stderr_diag = stderr if isinstance(stderr, str) else ""

    # Validate caller's own independent expected hashes and shapes fail-closed.
    if not _is_valid_sha256(expected_baseline_sha256):
        return _fail_result(
            VERDICT_REJECT_ARTIFACT_MISMATCH,
            f"expected_baseline_sha256 is not a valid 64-hex SHA-256: {expected_baseline_sha256!r}",
            stderr_diagnostics=stderr_diag,
        )
    if not _is_valid_sha256(expected_candidate_sha256):
        return _fail_result(
            VERDICT_REJECT_ARTIFACT_MISMATCH,
            f"missing or invalid independently hashed expected_candidate_sha256: {expected_candidate_sha256!r}",
            stderr_diagnostics=stderr_diag,
        )
    try:
        expected_shape_list = _parse_string_list(list(expected_shapes), "expected_shapes")
    except (TypeError, ValueError) as exc:
        return _fail_result(
            VERDICT_REJECT_ARTIFACT_MISMATCH,
            f"invalid expected_shapes: {exc}",
            stderr_diagnostics=stderr_diag,
        )
    ratio_tol = _parse_positive_float(ratio_rtol, "ratio_rtol")
    shape_floor = _parse_positive_float(min_shape_ratio, "min_shape_ratio")

    # Step 1: Timeout & exit status strictly override stdout.
    if timed_out:
        return _fail_result(
            VERDICT_REJECT_TIMEOUT,
            "external benchmark exceeded wall-clock timeout",
            stderr_diagnostics=stderr_diag,
        )
    if type(exitcode) is not int or exitcode != 0:
        return _fail_result(
            VERDICT_REJECT_BAD_STATUS,
            f"non-zero or invalid exit status: {exitcode!r}",
            stderr_diagnostics=stderr_diag,
        )

    # Step 2 & 3: Stdout-only framing, DONE sentinel, and unique canonical keys.
    parsed = parse_xforge_stdout(stdout, stderr=stderr_diag)
    if not parsed["ok"]:
        return _fail_result(
            parsed["error_verdict"],
            parsed["error"],
            stderr_diagnostics=parsed["stderr_diagnostics"],
        )
    fields = parsed["fields"]

    # Step 4: Explicit CORRECTNESS: pass (exact canonical token) + native oracle authority.
    if "CORRECTNESS" not in fields or not fields["CORRECTNESS"]:
        return _fail_result(
            VERDICT_REJECT_PARTIAL_OUTPUT,
            "missing required CORRECTNESS field on stdout",
            stderr_diagnostics=stderr_diag,
        )
    correctness_val = fields["CORRECTNESS"]
    if correctness_val != "pass":
        return _fail_result(
            VERDICT_REJECT_ORACLE_FAIL,
            f"oracle correctness did not match exact canonical 'pass': got {correctness_val!r}",
            stderr_diagnostics=stderr_diag,
        )
    if native_oracle_passed is False:
        return _fail_result(
            VERDICT_REJECT_ORACLE_FAIL,
            "native exact oracle reported FAIL",
            stderr_diagnostics=stderr_diag,
        )

    # Step 5: Finite positive timings & ratio consistency.
    missing_timing = [k for k in ("BASELINE_MS", "CANDIDATE_MS", "SPEEDUP") if k not in fields or not fields[k]]
    if missing_timing:
        return _fail_result(
            VERDICT_REJECT_PARTIAL_OUTPUT,
            f"missing required timing fields on stdout: {', '.join(missing_timing)}",
            stderr_diagnostics=stderr_diag,
        )
    try:
        baseline_ms = _parse_positive_float(fields["BASELINE_MS"], "BASELINE_MS")
        candidate_ms = _parse_positive_float(fields["CANDIDATE_MS"], "CANDIDATE_MS")
        reported_speedup = _parse_positive_float(fields["SPEEDUP"], "SPEEDUP")
        computed_speedup = float(common.number(baseline_ms / candidate_ms, "computed_speedup", positive=True))
    except ValueError as exc:
        return _fail_result(
            VERDICT_REJECT_MALFORMED_TIMING,
            str(exc),
            stderr_diagnostics=stderr_diag,
        )

    rel_err = abs(reported_speedup - computed_speedup) / computed_speedup
    if not math.isfinite(rel_err) or rel_err > ratio_tol:
        return _fail_result(
            VERDICT_REJECT_MALFORMED_TIMING,
            (
                f"speedup ratio inconsistency: reported={reported_speedup:.9g} vs "
                f"baseline_ms/candidate_ms={computed_speedup:.9g} (rel_err={rel_err:.6g} > {ratio_tol:.6g})"
            ),
            stderr_diagnostics=stderr_diag,
            metrics=dict(
                baseline_ms=baseline_ms,
                candidate_ms=candidate_ms,
                reported_speedup=reported_speedup,
                computed_speedup=computed_speedup,
                ratio_rel_err=rel_err,
            ),
        )

    metrics = dict(
        baseline_ms=baseline_ms,
        candidate_ms=candidate_ms,
        reported_speedup=reported_speedup,
        computed_speedup=computed_speedup,
        ratio_rel_err=rel_err,
    )

    # Step 6: Captured baseline/candidate SHA-256 identity (both independently pinned!) + shape coverage.
    base_sha = fields.get("BASELINE_SHA256", "")
    cand_sha = fields.get("CANDIDATE_SHA256", "")
    if not _is_valid_sha256(base_sha):
        return _fail_result(
            VERDICT_REJECT_ARTIFACT_MISMATCH,
            f"missing or invalid 64-hex BASELINE_SHA256: {base_sha!r}",
            stderr_diagnostics=stderr_diag,
            metrics=metrics,
        )
    if base_sha.lower() != expected_baseline_sha256.lower():
        return _fail_result(
            VERDICT_REJECT_ARTIFACT_MISMATCH,
            f"baseline_sha256 mismatch: expected {expected_baseline_sha256.lower()}, got {base_sha.lower()}",
            stderr_diagnostics=stderr_diag,
            metrics=metrics,
        )
    if not _is_valid_sha256(cand_sha):
        return _fail_result(
            VERDICT_REJECT_ARTIFACT_MISMATCH,
            f"missing or invalid 64-hex CANDIDATE_SHA256: {cand_sha!r}",
            stderr_diagnostics=stderr_diag,
            metrics=metrics,
        )
    if cand_sha.lower() != expected_candidate_sha256.lower():
        return _fail_result(
            VERDICT_REJECT_ARTIFACT_MISMATCH,
            f"candidate_sha256 mismatch: expected {expected_candidate_sha256.lower()}, got {cand_sha.lower()}",
            stderr_diagnostics=stderr_diag,
            metrics=metrics,
        )

    if "SHAPE_COVERAGE" not in fields or not fields["SHAPE_COVERAGE"]:
        return _fail_result(
            VERDICT_REJECT_ARTIFACT_MISMATCH,
            "missing required SHAPE_COVERAGE field on stdout",
            stderr_diagnostics=stderr_diag,
            metrics=metrics,
        )
    try:
        covered_shapes = _parse_string_list(fields["SHAPE_COVERAGE"], "SHAPE_COVERAGE")
    except ValueError as exc:
        return _fail_result(
            VERDICT_REJECT_ARTIFACT_MISMATCH,
            f"invalid SHAPE_COVERAGE: {exc}",
            stderr_diagnostics=stderr_diag,
            metrics=metrics,
        )

    missing_shapes = sorted(set(expected_shape_list) - set(covered_shapes))
    extra_shapes = sorted(set(covered_shapes) - set(expected_shape_list))
    if missing_shapes or extra_shapes:
        parts = []
        if missing_shapes:
            parts.append(f"missing={missing_shapes}")
        if extra_shapes:
            parts.append(f"unexpected={extra_shapes}")
        return _fail_result(
            VERDICT_REJECT_ARTIFACT_MISMATCH,
            f"incomplete or mismatched shape_coverage ({', '.join(parts)})",
            stderr_diagnostics=stderr_diag,
            metrics=metrics,
        )

    identity = dict(
        baseline_sha256=base_sha.lower(),
        candidate_sha256=cand_sha.lower(),
        shape_coverage=covered_shapes,
    )
    for opt_id_key in ("PLAN_SHA256", "ORACLE_ID", "PROFILE_ID", "HOST_ID"):
        if opt_id_key in fields and fields[opt_id_key]:
            identity[opt_id_key.lower()] = fields[opt_id_key]

    # Step 7: Authoritative 0-spill IKC scan provenance + mandatory allowlist diff + anti-relaxation veto.
    gate_ok, gate_reasons, scan_summary = check_scan_and_gate_policy(
        expected_candidate_sha256=expected_candidate_sha256,
        scan_report=scan_report,
        scan_artifact=scan_artifact,
        profile_id=profile_id,
        expected_plan_sha256=expected_plan_sha256,
        scan_exit_code=scan_exit_code,
        parsed_fields=fields,
        modified_files=modified_files,
        allowlisted_files=allowlisted_files,
        allow_unchanged_diff=allow_unchanged_diff,
        env_overrides=env_overrides,
        extra_flags=extra_flags,
    )
    if not gate_ok:
        return _fail_result(
            VERDICT_REJECT_GATE_VIOLATION,
            "; ".join(gate_reasons),
            errors=gate_reasons,
            stderr_diagnostics=stderr_diag,
            metrics=metrics,
            identity=identity,
            scan_summary=scan_summary,
        )

    # Step 8: MANDATORY actual per-shape measurements + rare-shape regression veto.
    combined_shapes = list(parsed["shape_results"])
    if shape_results is not None:
        if not isinstance(shape_results, list):
            return _fail_result(
                VERDICT_REJECT_PARTIAL_OUTPUT,
                "shape_results must be a list of dicts",
                stderr_diagnostics=stderr_diag,
                metrics=metrics,
                identity=identity,
                scan_summary=scan_summary,
            )
        seen_ids = {r["shape"] for r in combined_shapes}
        for rec in shape_results:
            if not isinstance(rec, dict) or not isinstance(rec.get("shape"), str) or not rec["shape"].strip():
                return _fail_result(
                    VERDICT_REJECT_PARTIAL_OUTPUT,
                    f"invalid shape_results entry: {rec!r}",
                    stderr_diagnostics=stderr_diag,
                    metrics=metrics,
                    identity=identity,
                    scan_summary=scan_summary,
                )
            sid = rec["shape"].strip()
            if sid in seen_ids:
                return _fail_result(
                    VERDICT_REJECT_DUPLICATE_KEY,
                    f"duplicate shape record for {sid!r}",
                    stderr_diagnostics=stderr_diag,
                    metrics=metrics,
                    identity=identity,
                    scan_summary=scan_summary,
                )
            seen_ids.add(sid)
            combined_shapes.append(dict(rec, shape=sid))

    if not combined_shapes:
        return _fail_result(
            VERDICT_REJECT_PARTIAL_OUTPUT,
            "missing mandatory per-shape SHAPE_RESULT measurements; bare SHAPE_COVERAGE list cannot bypass rare-shape regression veto",
            stderr_diagnostics=stderr_diag,
            metrics=metrics,
            identity=identity,
            scan_summary=scan_summary,
        )

    shape_ids = [r["shape"] for r in combined_shapes]
    missing_per_shape = sorted(set(expected_shape_list) - set(shape_ids))
    extra_per_shape = sorted(set(shape_ids) - set(expected_shape_list))
    if missing_per_shape or extra_per_shape:
        return _fail_result(
            VERDICT_REJECT_ARTIFACT_MISMATCH,
            f"per-shape measurements mismatch expected_shapes (missing={missing_per_shape}, extra={extra_per_shape})",
            stderr_diagnostics=stderr_diag,
            metrics=metrics,
            identity=identity,
            scan_summary=scan_summary,
        )

    per_shape_evaluated = {}
    regressed_shapes = []
    for rec in combined_shapes:
        sid = rec["shape"]
        if "correctness" not in rec or rec.get("correctness") is None or str(rec.get("correctness")).strip() == "":
            return _fail_result(
                VERDICT_REJECT_PARTIAL_OUTPUT,
                f"per-shape measurement for {sid!r} missing required correctness field",
                stderr_diagnostics=stderr_diag,
                metrics=metrics,
                identity=identity,
                scan_summary=scan_summary,
            )
        s_corr = rec.get("correctness")
        if s_corr != "pass":
            return _fail_result(
                VERDICT_REJECT_ORACLE_FAIL,
                f"per-shape oracle correctness failed for shape {sid!r}: got {s_corr!r}",
                stderr_diagnostics=stderr_diag,
                metrics=metrics,
                identity=identity,
                scan_summary=scan_summary,
            )
        missing_s_fields = [k for k in ("baseline_ms", "candidate_ms", "speedup") if rec.get(k) is None or str(rec.get(k)).strip() == ""]
        if missing_s_fields:
            return _fail_result(
                VERDICT_REJECT_PARTIAL_OUTPUT,
                f"per-shape measurement for {sid!r} missing required timing fields: {', '.join(missing_s_fields)}",
                stderr_diagnostics=stderr_diag,
                metrics=metrics,
                identity=identity,
                scan_summary=scan_summary,
            )
        try:
            sb = _parse_positive_float(rec["baseline_ms"], f"shape[{sid}].baseline_ms")
            sc = _parse_positive_float(rec["candidate_ms"], f"shape[{sid}].candidate_ms")
            s_ratio = float(common.number(sb / sc, f"shape[{sid}].speedup", positive=True))
            s_rep = _parse_positive_float(rec["speedup"], f"shape[{sid}].speedup")
            if abs(s_rep - s_ratio) / s_ratio > ratio_tol:
                raise ValueError(
                    f"shape[{sid}] speedup mismatch: reported={s_rep:.9g} vs computed={s_ratio:.9g}"
                )
        except ValueError as exc:
            return _fail_result(
                VERDICT_REJECT_MALFORMED_TIMING,
                str(exc),
                stderr_diagnostics=stderr_diag,
                metrics=metrics,
                identity=identity,
                scan_summary=scan_summary,
            )
        regressed = s_ratio < shape_floor
        per_shape_evaluated[sid] = dict(
            baseline_ms=sb,
            candidate_ms=sc,
            reported_speedup=s_rep,
            speedup=s_ratio,
            min_shape_ratio=shape_floor,
            regressed=regressed,
        )
        if regressed:
            regressed_shapes.append(dict(shape=sid, speedup=s_ratio, threshold=shape_floor))

    shape_summary = dict(
        expected_count=len(expected_shape_list),
        per_shape=per_shape_evaluated,
        regressed_shapes=regressed_shapes,
    )
    if regressed_shapes:
        offenders = ", ".join(f"{r['shape']}={r['speedup']:.4f}<{r['threshold']:.4f}" for r in regressed_shapes)
        return _fail_result(
            VERDICT_REJECT_RARE_SHAPE_REGRESSION,
            f"rare-shape regression veto despite aggregate speedup {computed_speedup:.4f}x: {offenders}",
            stderr_diagnostics=stderr_diag,
            metrics=metrics,
            identity=identity,
            shape_summary=shape_summary,
            scan_summary=scan_summary,
        )

    # Step 9: Classify timing gain vs slower vs A/A noise floor.
    aa_cal = None
    if aa_samples is not None:
        try:
            aa_cal = timing._calibration(aa_samples, aa_threshold)
            n_aa = aa_cal["n_aa"]
            t_crit = timing.student_t_quantile(0.95, n_aa - 1)
            half_band_log = t_crit * aa_cal["sigma_aa_log"] / math.sqrt(n_aa)
            noise_lo = math.exp(-half_band_log)
            noise_hi = math.exp(half_band_log)
            aa_cal["noise_band_lo"] = noise_lo
            aa_cal["noise_band_hi"] = noise_hi
            aa_cal["mdd_one_sided_rel"] = math.expm1(half_band_log)
        except ValueError as exc:
            return _fail_result(
                VERDICT_REJECT_MALFORMED_TIMING,
                f"invalid A/A calibration samples: {exc}",
                stderr_diagnostics=stderr_diag,
                metrics=metrics,
                identity=identity,
                shape_summary=shape_summary,
                scan_summary=scan_summary,
            )
        metrics["aa_calibration"] = aa_cal
        if computed_speedup < noise_lo:
            return _fail_result(
                VERDICT_REJECT_SLOWER,
                f"candidate slower than baseline beyond A/A noise floor ({computed_speedup:.6f} < {noise_lo:.6f})",
                stderr_diagnostics=stderr_diag,
                metrics=metrics,
                identity=identity,
                shape_summary=shape_summary,
                scan_summary=scan_summary,
            )
        if computed_speedup <= noise_hi:
            return _fail_result(
                VERDICT_INCONCLUSIVE_NOISE,
                (
                    f"speedup {computed_speedup:.6f} lies within A/A noise band "
                    f"[{noise_lo:.6f}, {noise_hi:.6f}] (sigma_aa_log={aa_cal['sigma_aa_log']:.6g})"
                ),
                stderr_diagnostics=stderr_diag,
                metrics=metrics,
                identity=identity,
                shape_summary=shape_summary,
                scan_summary=scan_summary,
            )
    else:
        if computed_speedup < 1.0:
            return _fail_result(
                VERDICT_REJECT_SLOWER,
                f"candidate slower than baseline ({computed_speedup:.6f} < 1.0)",
                stderr_diagnostics=stderr_diag,
                metrics=metrics,
                identity=identity,
                shape_summary=shape_summary,
                scan_summary=scan_summary,
            )
        if computed_speedup == 1.0:
            return _fail_result(
                VERDICT_INCONCLUSIVE_NOISE,
                "candidate tied baseline (speedup=1.0); no measurable gain",
                stderr_diagnostics=stderr_diag,
                metrics=metrics,
                identity=identity,
                shape_summary=shape_summary,
                scan_summary=scan_summary,
            )

    if min_accept_speedup is not None:
        min_acc = _parse_positive_float(min_accept_speedup, "min_accept_speedup")
        if computed_speedup < min_acc:
            return _fail_result(
                VERDICT_INCONCLUSIVE_NOISE,
                f"speedup {computed_speedup:.6f} below minimum acceptance margin {min_acc:.6f}",
                stderr_diagnostics=stderr_diag,
                metrics=metrics,
                identity=identity,
                shape_summary=shape_summary,
                scan_summary=scan_summary,
            )

    return dict(
        schema=ADAPTER_SCHEMA,
        ok=True,
        verdict=VERDICT_ACCEPT_CANDIDATE,
        reason=(
            f"candidate accepted for paired #746 abba-ci promotion gate "
            f"(speedup={computed_speedup:.6f}x, 0 spills, exact oracle pass)"
        ),
        errors=[],
        metrics=metrics,
        identity=identity,
        shape_summary=shape_summary,
        scan_summary=scan_summary,
        stderr_diagnostics=stderr_diag,
    )


def _load_json_or_dict(obj_or_path, label: str):
    if isinstance(obj_or_path, dict):
        return obj_or_path, None
    if isinstance(obj_or_path, (str, Path)):
        path = Path(obj_or_path)
        return common.read_json(path), path
    raise ValueError(f"{label} must be a dict or path to JSON")


def _extract_receipt_candidate_sha(receipt_obj: dict) -> str:
    """Require cryptographically sealed candidate SHA-256 inside receipt['evidence']."""
    if not isinstance(receipt_obj, dict) or not isinstance(receipt_obj.get("evidence"), dict):
        raise ValueError("receipt missing evidence object")
    ev = receipt_obj["evidence"]
    cand_a = ev.get("candidate_sha256")
    cand_b = ev.get("candidate_artifact_sha256")
    if cand_a is None and cand_b is None:
        raise ValueError("receipt evidence missing mandatory candidate_sha256 / candidate_artifact_sha256")
    if cand_a is not None and not _is_valid_sha256(cand_a):
        raise ValueError(f"receipt evidence has invalid candidate_sha256: {cand_a!r}")
    if cand_b is not None and not _is_valid_sha256(cand_b):
        raise ValueError(f"receipt evidence has invalid candidate_artifact_sha256: {cand_b!r}")
    if cand_a is not None and cand_b is not None and cand_a.lower() != cand_b.lower():
        raise ValueError("receipt evidence has conflicting candidate_sha256 and candidate_artifact_sha256")
    sealed_sha = (cand_a or cand_b).lower()
    for top_key in ("candidate_sha256", "candidate_artifact_sha256"):
        if top_key in receipt_obj and receipt_obj[top_key] is not None:
            if not _is_valid_sha256(receipt_obj[top_key]) or receipt_obj[top_key].lower() != sealed_sha:
                raise ValueError(f"receipt top-level {top_key} conflicts with sealed evidence candidate_sha256")
    return sealed_sha


def _verify_receipt_shape_binding(
    plan_payload: dict,
    evidence: dict,
    abba_summary: dict,
    trial_shapes: set[str],
) -> dict[str, str]:
    """Enforce exact 1:1 timed ABBA bucket coverage for EVERY covered trial shape.

    NEVER allows bare evidence.shape_coverage name lists or many-to-one bucket
    collapses to satisfy timed ABBA coverage. Accepts ONLY:
    1. Direct 1:1 timed identity (plan.expected_buckets == trial_shapes), OR
    2. An explicit preregistered 1:1 bijection plan.shape_buckets mapping every
       trial shape to a distinct timed ABBA bucket in plan.expected_buckets.

    Cross-checks actual timed block/pair observations for every mapped bucket
    in both evidence and abba_summary['buckets'].
    """
    plan_buckets = set(plan_payload.get("expected_buckets") or [])
    if not plan_buckets:
        raise ValueError("plan missing expected_buckets")

    abba_buckets = abba_summary.get("buckets")
    if not isinstance(abba_buckets, dict) or set(abba_buckets.keys()) != plan_buckets:
        raise ValueError(
            f"abba_ci timed buckets mismatch plan expected_buckets "
            f"(plan={sorted(plan_buckets)}, abba={sorted(abba_buckets.keys()) if isinstance(abba_buckets, dict) else None})"
        )

    ev_block_labels = evidence.get("buckets")
    ev_native = evidence.get("native")
    ev_cand = evidence.get("candidate")
    if (
        not isinstance(ev_block_labels, list)
        or not isinstance(ev_native, list)
        or not isinstance(ev_cand, list)
        or len(ev_native) != 2 * len(ev_block_labels)
        or len(ev_cand) != 2 * len(ev_block_labels)
        or set(ev_block_labels) != plan_buckets
    ):
        raise ValueError("receipt evidence timed bucket observations do not match plan expected_buckets")

    # Reject any contradictory shape_coverage lists in evidence or plan.
    if "shape_coverage" in evidence:
        ev_shapes = set(_parse_string_list(evidence["shape_coverage"], "evidence.shape_coverage"))
        if ev_shapes != trial_shapes:
            missing = sorted(trial_shapes - ev_shapes)
            extra = sorted(ev_shapes - trial_shapes)
            raise ValueError(
                f"receipt evidence shape_coverage mismatch against trial shapes "
                f"(missing={missing}, extra={extra})"
            )
    if "shape_coverage" in plan_payload:
        plan_shapes = set(_parse_string_list(plan_payload["shape_coverage"], "plan.shape_coverage"))
        if plan_shapes != trial_shapes:
            missing = sorted(trial_shapes - plan_shapes)
            extra = sorted(plan_shapes - trial_shapes)
            raise ValueError(
                f"plan shape_coverage mismatch against trial shapes "
                f"(missing={missing}, extra={extra})"
            )

    if "shape_buckets" in plan_payload:
        plan_sb = plan_payload["shape_buckets"]
        if not isinstance(plan_sb, dict) or not plan_sb:
            raise ValueError("preregistered plan.shape_buckets must be a non-empty object")
        cleaned_sb = {}
        for k, v in plan_sb.items():
            if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
                raise ValueError(f"invalid entry in plan.shape_buckets: {k!r}: {v!r}")
            ks, vs = k.strip(), v.strip()
            if ks in cleaned_sb:
                raise ValueError(f"duplicate shape key {ks!r} in plan.shape_buckets")
            cleaned_sb[ks] = vs
        if set(cleaned_sb.keys()) != trial_shapes:
            missing = sorted(trial_shapes - set(cleaned_sb.keys()))
            extra = sorted(set(cleaned_sb.keys()) - trial_shapes)
            raise ValueError(
                f"preregistered plan.shape_buckets keys mismatch trial shapes "
                f"(missing={missing}, extra={extra})"
            )
        targets = list(cleaned_sb.values())
        if len(set(targets)) != len(targets):
            dups = sorted({t for t in targets if targets.count(t) > 1})
            raise ValueError(
                f"preregistered plan.shape_buckets must be a 1:1 bijection "
                f"(duplicate bucket targets collapse multiple shapes onto one timed bucket: {dups})"
            )
        if set(targets) != plan_buckets:
            missing_b = sorted(set(targets) - plan_buckets)
            extra_b = sorted(plan_buckets - set(targets))
            raise ValueError(
                f"preregistered plan.shape_buckets targets do not match timed plan expected_buckets "
                f"(untimed={missing_b}, unmapped={extra_b})"
            )
        if "shape_buckets" in evidence:
            ev_sb = evidence["shape_buckets"]
            if not isinstance(ev_sb, dict) or ev_sb != cleaned_sb:
                raise ValueError("evidence.shape_buckets differs from preregistered plan.shape_buckets")
        resolved_map = cleaned_sb
    else:
        if "shape_buckets" in evidence:
            raise ValueError(
                "evidence.shape_buckets must be preregistered in plan.shape_buckets "
                "(post-hoc shape-to-bucket mapping is forbidden)"
            )
        if plan_buckets != trial_shapes:
            missing = sorted(trial_shapes - plan_buckets)
            extra = sorted(plan_buckets - trial_shapes)
            raise ValueError(
                f"unmeasured trial shapes missing timed ABBA buckets: missing={missing}, extra={extra} "
                f"(evidence.shape_coverage names alone cannot satisfy timed ABBA coverage without "
                f"1:1 timed buckets or preregistered plan.shape_buckets)"
            )
        resolved_map = {s: s for s in sorted(trial_shapes)}

    # Verify every trial shape has actual timed ABBA/BAAB observations (>= 3 blocks, 2 pairs/block).
    for shape_id, bucket_name in sorted(resolved_map.items()):
        row = abba_buckets.get(bucket_name)
        ev_count = ev_block_labels.count(bucket_name)
        if (
            not isinstance(row, dict)
            or type(row.get("n")) is not int
            or row["n"] < 3
            or row.get("n_pairs") != 2 * row["n"]
            or ev_count != row["n"]
        ):
            raise ValueError(
                f"trial shape {shape_id!r} mapped to bucket {bucket_name!r} lacks complete timed ABBA observations "
                f"(evidence_blocks={ev_count}, abba_n={row.get('n') if isinstance(row, dict) else None})"
            )

    return resolved_map


def evaluate_promotion_gate(
    *,
    trial_result: dict,
    plan_doc,
    receipt,
    expected_plan_sha256: str | None = None,
    expected_identity: dict | None = None,
    min_promote_lcb: float | None = None,
) -> dict:
    """Gate candidate promotion on #746 plan/receipt identity + A/A-calibrated abba-ci.

    Directly invokes tools/ikc/offline._validate_plan_doc() and tools/ikc/offline.verify()
    (which runs tools/ikc/timing.cmd_abba_ci() / _bucket()) with zero reimplementation,
    and extends identity verification to exact sealed candidate_sha256, scan provenance,
    and covered trial shape identities.
    """
    if not isinstance(trial_result, dict) or trial_result.get("verdict") != VERDICT_ACCEPT_CANDIDATE or not trial_result.get("ok"):
        verdict = trial_result.get("verdict", VERDICT_REJECT_PARTIAL_OUTPUT) if isinstance(trial_result, dict) else VERDICT_REJECT_PARTIAL_OUTPUT
        reason = (
            f"promotion blocked: trial did not reach {VERDICT_ACCEPT_CANDIDATE} "
            f"(got {verdict}: {trial_result.get('reason') if isinstance(trial_result, dict) else 'invalid trial_result'})"
        )
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=verdict,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=None,
        )

    # 1. Validate #746 preregistered plan document via offline._validate_plan_doc
    try:
        plan_obj, _ = _load_json_or_dict(plan_doc, "plan_doc")
        plan_payload, verified_plan_sha = offline._validate_plan_doc(plan_obj)
    except (ValueError, OSError) as exc:
        reason = f"invalid #746 plan: {exc}"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_PLAN_MISMATCH,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=None,
        )

    if expected_plan_sha256 is not None and verified_plan_sha != expected_plan_sha256.lower():
        reason = f"plan_sha256 mismatch: expected {expected_plan_sha256.lower()}, got {verified_plan_sha}"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_PLAN_MISMATCH,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=None,
        )

    # 2. Verify identity & provenance bindings across trial_result, scan_summary, plan, and expected_identity
    trial_id = trial_result.get("identity") or {}
    trial_base_sha = str(trial_id.get("baseline_sha256", "")).lower()
    trial_cand_sha = str(trial_id.get("candidate_sha256", "")).lower()
    plan_base_sha = str(plan_payload.get("baseline_artifact_sha256", "")).lower()

    if not _is_valid_sha256(trial_base_sha) or trial_base_sha != plan_base_sha:
        reason = f"baseline_sha256 mismatch between trial ({trial_base_sha}) and #746 plan ({plan_base_sha})"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_PLAN_MISMATCH,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=None,
        )

    if not _is_valid_sha256(trial_cand_sha):
        reason = f"trial missing valid 64-hex candidate_sha256: {trial_cand_sha!r}"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_PLAN_MISMATCH,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=None,
        )

    # Verify trial scan provenance matches candidate_sha256 & plan profile_id/plan_sha256
    scan_sum = trial_result.get("scan_summary") or {}
    if (
        scan_sum.get("scan_status") != "pass"
        or scan_sum.get("spill_count") != 0
        or str(scan_sum.get("sha256", "")).lower() != trial_cand_sha
        or scan_sum.get("profile_id") != plan_payload.get("profile_id")
    ):
        reason = (
            f"trial scan provenance mismatch against candidate/plan "
            f"(scan={scan_sum!r}, candidate_sha256={trial_cand_sha}, plan_profile={plan_payload.get('profile_id')!r})"
        )
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_PLAN_MISMATCH,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=None,
        )
    if scan_sum.get("plan_sha256") and scan_sum["plan_sha256"].lower() != verified_plan_sha:
        reason = f"trial scan plan_sha256 ({scan_sum['plan_sha256']}) != pinned plan ({verified_plan_sha})"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_PLAN_MISMATCH,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=None,
        )

    # Verify trial actually measured every covered shape
    trial_shapes_list = trial_id.get("shape_coverage") or []
    measured_shapes = set(((trial_result.get("shape_summary") or {}).get("per_shape") or {}).keys())
    if not trial_shapes_list or set(trial_shapes_list) != measured_shapes:
        reason = "trial missing complete per-shape measurements for shape_coverage"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_PLAN_MISMATCH,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=None,
        )
    trial_shapes = set(trial_shapes_list)

    if "plan_sha256" in trial_id and trial_id["plan_sha256"].lower() != verified_plan_sha:
        reason = f"trial stdout plan_sha256 ({trial_id['plan_sha256']}) != pinned plan ({verified_plan_sha})"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_PLAN_MISMATCH,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=None,
        )

    for key in ("oracle_id", "profile_id", "host_id"):
        if key in trial_id and trial_id[key] != plan_payload.get(key):
            reason = f"trial {key} ({trial_id[key]!r}) != #746 plan {key} ({plan_payload.get(key)!r})"
            return dict(
                schema=ADAPTER_SCHEMA,
                ok=False,
                verdict=VERDICT_REJECT_PLAN_MISMATCH,
                reason=reason,
                errors=[reason],
                trial=trial_result,
                abba_ci=None,
            )

    if expected_identity is not None:
        if not isinstance(expected_identity, dict):
            reason = "expected_identity must be a dict"
            return dict(
                schema=ADAPTER_SCHEMA,
                ok=False,
                verdict=VERDICT_REJECT_PLAN_MISMATCH,
                reason=reason,
                errors=[reason],
                trial=trial_result,
                abba_ci=None,
            )
        id_map = {
            "baseline_sha256": "baseline_artifact_sha256",
            "baseline_artifact_sha256": "baseline_artifact_sha256",
            "oracle_id": "oracle_id",
            "profile_id": "profile_id",
            "host_id": "host_id",
            "driver_version": "driver_version",
            "compiler_version": "compiler_version",
        }
        for key, expected_val in expected_identity.items():
            if key == "plan_sha256":
                if str(expected_val).lower() != verified_plan_sha:
                    reason = f"expected plan_sha256 {expected_val!r} != {verified_plan_sha!r}"
                    return dict(
                        schema=ADAPTER_SCHEMA,
                        ok=False,
                        verdict=VERDICT_REJECT_PLAN_MISMATCH,
                        reason=reason,
                        errors=[reason],
                        trial=trial_result,
                        abba_ci=None,
                    )
                continue
            if key in ("candidate_sha256", "candidate_artifact_sha256"):
                if not _is_valid_sha256(expected_val) or str(expected_val).lower() != trial_cand_sha:
                    reason = f"expected {key}={expected_val!r} != trial candidate_sha256={trial_cand_sha!r}"
                    return dict(
                        schema=ADAPTER_SCHEMA,
                        ok=False,
                        verdict=VERDICT_REJECT_PLAN_MISMATCH,
                        reason=reason,
                        errors=[reason],
                        trial=trial_result,
                        abba_ci=None,
                    )
                continue
            plan_key = id_map.get(key)
            if plan_key is not None:
                actual_val = plan_payload.get(plan_key)
                if plan_key == "baseline_artifact_sha256":
                    mismatch = str(actual_val).lower() != str(expected_val).lower()
                else:
                    mismatch = actual_val != expected_val
                if mismatch:
                    reason = f"expected {key}={expected_val!r} != #746 plan {plan_key}={actual_val!r}"
                    return dict(
                        schema=ADAPTER_SCHEMA,
                        ok=False,
                        verdict=VERDICT_REJECT_PLAN_MISMATCH,
                        reason=reason,
                        errors=[reason],
                        trial=trial_result,
                        abba_ci=None,
                    )

    # 3. Verify receipt via unmodified tools/ikc/offline.verify() -> tools/ikc/timing.cmd_abba_ci()
    try:
        receipt_obj, receipt_path = _load_json_or_dict(receipt, "receipt")
    except (ValueError, OSError) as exc:
        reason = f"invalid #746 receipt: {exc}"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_PLAN_MISMATCH,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=None,
        )

    if receipt_path is not None:
        code, abba_summary = offline.verify(
            Namespace(receipt=receipt_path, plan_sha256=verified_plan_sha)
        )
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_receipt = Path(tmpdir) / "receipt.json"
            tmp_receipt.write_text(
                json.dumps(receipt_obj, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
            code, abba_summary = offline.verify(
                Namespace(receipt=tmp_receipt, plan_sha256=verified_plan_sha)
            )

    if "buckets" not in abba_summary:
        reason = f"#746 receipt verification failed: {abba_summary.get('error') or abba_summary}"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_PLAN_MISMATCH,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=abba_summary,
        )

    # 4. Verify sealed candidate_sha256 & 1:1 timed trial shape coverage inside the verified receipt.
    try:
        receipt_cand_sha = _extract_receipt_candidate_sha(receipt_obj)
        if receipt_cand_sha != trial_cand_sha:
            raise ValueError(
                f"receipt candidate_sha256 ({receipt_cand_sha}) != evaluated trial candidate_sha256 ({trial_cand_sha})"
            )
        verified_shape_buckets = _verify_receipt_shape_binding(
            plan_payload, receipt_obj["evidence"], abba_summary, trial_shapes
        )
    except ValueError as exc:
        reason = f"promotion receipt candidate/shape identity mismatch: {exc}"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_PLAN_MISMATCH,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=abba_summary,
            plan_sha256=verified_plan_sha,
        )

    # 5. Classify abba-ci bucket outcomes fail-closed.
    buckets = abba_summary["buckets"]
    bucket_verdicts = {name: row.get("verdict") for name, row in buckets.items()}

    if any(v == "FAIL_BELOW_THRESHOLD" for v in bucket_verdicts.values()):
        slower = [k for k, v in bucket_verdicts.items() if v == "FAIL_BELOW_THRESHOLD"]
        reason = f"abba-ci failed below threshold (slower) on buckets: {slower}"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_REJECT_SLOWER,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=abba_summary,
            plan_sha256=verified_plan_sha,
        )

    if any(v == "INCONCLUSIVE_UNDERPOWERED" for v in bucket_verdicts.values()):
        under = [k for k, v in bucket_verdicts.items() if v == "INCONCLUSIVE_UNDERPOWERED"]
        reason = f"abba-ci underpowered for 80% A/A power calibration on buckets: {under}"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_INCONCLUSIVE_UNDERPOWERED,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=abba_summary,
            plan_sha256=verified_plan_sha,
        )

    if any(v == "INCONCLUSIVE_DISAGREEMENT" for v in bucket_verdicts.values()):
        dis = [k for k, v in bucket_verdicts.items() if v == "INCONCLUSIVE_DISAGREEMENT"]
        reason = f"abba-ci Student-t and bootstrap LCB disagreed on buckets: {dis}"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_INCONCLUSIVE_DISAGREEMENT,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=abba_summary,
            plan_sha256=verified_plan_sha,
        )

    if any(v == "INCONCLUSIVE_NOISE" for v in bucket_verdicts.values()):
        noisy = [k for k, v in bucket_verdicts.items() if v == "INCONCLUSIVE_NOISE"]
        reason = f"abba-ci within A/A noise floor on buckets: {noisy}"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_INCONCLUSIVE_NOISE,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=abba_summary,
            plan_sha256=verified_plan_sha,
        )

    if code != 0 or not abba_summary.get("ok") or not all(v == "PASS" for v in bucket_verdicts.values()):
        reason = f"abba-ci did not pass all buckets: {bucket_verdicts}"
        return dict(
            schema=ADAPTER_SCHEMA,
            ok=False,
            verdict=VERDICT_INCONCLUSIVE_NOISE,
            reason=reason,
            errors=[reason],
            trial=trial_result,
            abba_ci=abba_summary,
            plan_sha256=verified_plan_sha,
        )

    # Defense-in-depth verification of Student-t LCB, bootstrap LCB, and 80%-power sample count.
    lcb_floor = _parse_positive_float(min_promote_lcb, "min_promote_lcb") if min_promote_lcb is not None else None
    for name, row in buckets.items():
        thresh = lcb_floor if lcb_floor is not None else row["threshold"]
        if row["n"] < row["aa_calibration"]["n_required_for_threshold_80pct_power"]:
            reason = f"bucket {name!r} n={row['n']} < n_required={row['aa_calibration']['n_required_for_threshold_80pct_power']}"
            return dict(
                schema=ADAPTER_SCHEMA,
                ok=False,
                verdict=VERDICT_INCONCLUSIVE_UNDERPOWERED,
                reason=reason,
                errors=[reason],
                trial=trial_result,
                abba_ci=abba_summary,
                plan_sha256=verified_plan_sha,
            )
        if row["student_t_lcb"] < thresh or row["bootstrap_lcb"] < thresh:
            verdict = VERDICT_REJECT_SLOWER if row["geom_mean_ratio"] < 1.0 else VERDICT_INCONCLUSIVE_NOISE
            reason = (
                f"bucket {name!r} LCB below promotion floor {thresh:.6g} "
                f"(student_t_lcb={row['student_t_lcb']:.6g}, bootstrap_lcb={row['bootstrap_lcb']:.6g})"
            )
            return dict(
                schema=ADAPTER_SCHEMA,
                ok=False,
                verdict=verdict,
                reason=reason,
                errors=[reason],
                trial=trial_result,
                abba_ci=abba_summary,
                plan_sha256=verified_plan_sha,
            )

    return dict(
        schema=ADAPTER_SCHEMA,
        ok=True,
        verdict=VERDICT_PROMOTE_ELIGIBLE,
        reason=(
            f"candidate eligible for promotion: trial accepted + #746 plan/receipt verified "
            f"(plan_sha256={verified_plan_sha[:12]}..., candidate_sha256={trial_cand_sha[:12]}..., "
            f"{len(buckets)} bucket(s) passed abba-ci)"
        ),
        errors=[],
        trial=trial_result,
        abba_ci=abba_summary,
        plan_sha256=verified_plan_sha,
        candidate_sha256=trial_cand_sha,
        shape_buckets=verified_shape_buckets,
    )


def run_and_evaluate_trial(
    command,
    *,
    timeout_s: float = 30.0,
    cwd=None,
    env=None,
    promotion: dict | None = None,
    **evaluate_kwargs,
) -> dict:
    """Run an isolated external benchmark command and evaluate trial (+ optional #746 promotion)."""
    proc_result = run_external_benchmark(command, timeout_s=timeout_s, cwd=cwd, env=env)
    trial_result = evaluate_trial(
        exitcode=proc_result["exitcode"],
        stdout=proc_result["stdout"],
        stderr=proc_result["stderr"],
        timed_out=proc_result["timed_out"],
        **evaluate_kwargs,
    )
    trial_result["process"] = dict(
        exitcode=proc_result["exitcode"],
        timed_out=proc_result["timed_out"],
        elapsed_s=proc_result["elapsed_s"],
        pid=proc_result["pid"],
        reaped=proc_result["reaped"],
    )
    if promotion is not None:
        return evaluate_promotion_gate(trial_result=trial_result, **promotion)
    return trial_result
