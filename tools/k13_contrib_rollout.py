#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""k13_contrib_rollout.py — Community contrib-kit Field-Receipt Validator & Template Generator (Backlog K13).

Validates community hardware contribution JSON templates and field receipts for:
  B580, B50, B60, B65, B65 Super, A770, and B390.

Enforces:
  - Intel KB 000103639 PCI ID collision check: B65 and B65 Super share PCI ID
    `8086:e222` (and identical device name). B65 Super submissions MUST include
    disambiguation evidence (`power_limit_w > 200`, non-placeholder `subsystem_id`,
    or concrete `firmware_version`/`vbios_version`) and `xe_core_count == 20`.
    Standard B65 reporting `power_limit_w > 200` must also disambiguate.
  - Zero-PII & zero-secret scanning (no username, hostname, home paths, emails,
    IPv4/IPv6, MAC addresses, .local/.internal FQDNs, env dumps, API tokens,
    PEM keys, or ninja-p2p room secrets).
  - Strict `is_silicon_verified` honesty flags (`native` vs `vram_cap_sim` vs
    `heuristic` vs `N/A`), `gpu_guard` watchdog fields, and `gpu_fault_delta == 0`.
  - SARIF v2.1.0 output compatible with audit_xe2_pack.py.

Pure Python 3.12 standard library; zero third-party or GPU dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
TOOL_NAME = "k13_contrib_rollout"
TOOL_VERSION = "1.0.0"
TEMPLATE_SCHEMA_VERSION = "arcane.contrib_kit.v1"

INTEL_KB_B65_SUPER = "000103639"

SKU_SPECS: dict[str, dict[str, Any]] = {
    "B580": {
        "canonical": "B580",
        "display_name": "Intel Arc B580 (12 GB)",
        "die": "bmg_g21",
        "expected_pci_ids": frozenset({"8086:e20b"}),
        "unverified_pci_ids": frozenset(),
        "expected_xe_cores": frozenset({20}),
        "nominal_vram_gb": frozenset({12}),
        "ref_tbp_w": 190,
        "shared_pci_id": False,
        "is_igpu": False,
    },
    "B50": {
        "canonical": "B50",
        "display_name": "Intel Arc Pro B50 (16 GB)",
        "die": "bmg_g21",
        "expected_pci_ids": frozenset({"8086:e212"}),
        "unverified_pci_ids": frozenset(),
        "expected_xe_cores": frozenset({16}),
        "nominal_vram_gb": frozenset({16}),
        "ref_tbp_w": 70,
        "shared_pci_id": False,
        "is_igpu": False,
    },
    "B60": {
        "canonical": "B60",
        "display_name": "Intel Arc Pro B60 (24 GB)",
        "die": "bmg_g21",
        "expected_pci_ids": frozenset({"8086:e211"}),
        "unverified_pci_ids": frozenset(),
        "expected_xe_cores": frozenset({20}),
        "nominal_vram_gb": frozenset({24}),
        "ref_tbp_w": 200,
        "shared_pci_id": False,
        "is_igpu": False,
    },
    "B65": {
        "canonical": "B65",
        "display_name": "Intel Arc Pro B65 (32 GB)",
        "die": "bmg_g31",
        "expected_pci_ids": frozenset({"8086:e222"}),
        "unverified_pci_ids": frozenset(),
        "expected_xe_cores": frozenset({20}),
        "nominal_vram_gb": frozenset({32}),
        "ref_tbp_w": 200,
        "shared_pci_id": True,
        "kb_ref": INTEL_KB_B65_SUPER,
        "is_igpu": False,
    },
    "B65 Super": {
        "canonical": "B65 Super",
        "display_name": "Intel Arc Pro B65 Super (32 GB)",
        "die": "bmg_g31",
        "expected_pci_ids": frozenset({"8086:e222"}),
        "unverified_pci_ids": frozenset({"8086:e220", "8086:e221"}),
        "expected_xe_cores": frozenset({20}),
        "nominal_vram_gb": frozenset({32}),
        "ref_tbp_w": 260,
        "shared_pci_id": True,
        "kb_ref": INTEL_KB_B65_SUPER,
        "is_igpu": False,
    },
    "A770": {
        "canonical": "A770",
        "display_name": "Intel Arc A770 (8/16 GB)",
        "die": "acm_g10",
        "expected_pci_ids": frozenset({"8086:56a0"}),
        "unverified_pci_ids": frozenset({"8086:5690"}),
        "expected_xe_cores": frozenset({32}),
        "nominal_vram_gb": frozenset({8, 16}),
        "ref_tbp_w": 225,
        "shared_pci_id": False,
        "is_igpu": False,
    },
    "B390": {
        "canonical": "B390",
        "display_name": "Intel Arc B390 (Laptop iGPU)",
        "die": "xe3_igpu",
        "expected_pci_ids": frozenset(),
        "unverified_pci_ids": frozenset(),
        "expected_xe_cores": None,
        "nominal_vram_gb": None,
        "ref_tbp_w": None,
        "shared_pci_id": False,
        "is_igpu": True,
    },
}

SKU_ALIASES: dict[str, str] = {
    "b580": "B580",
    "arc b580": "B580",
    "intel arc b580": "B580",
    "b50": "B50",
    "pro b50": "B50",
    "arc pro b50": "B50",
    "intel arc pro b50": "B50",
    "b60": "B60",
    "pro b60": "B60",
    "arc pro b60": "B60",
    "intel arc pro b60": "B60",
    "b65": "B65",
    "pro b65": "B65",
    "arc pro b65": "B65",
    "intel arc pro b65": "B65",
    "b65 super": "B65 Super",
    "b65_super": "B65 Super",
    "b65-super": "B65 Super",
    "pro b65 super": "B65 Super",
    "arc pro b65 super": "B65 Super",
    "intel arc pro b65 super": "B65 Super",
    "a770": "A770",
    "arc a770": "A770",
    "intel arc a770": "A770",
    "b390": "B390",
    "arc b390": "B390",
    "intel arc b390": "B390",
}

ALLOWED_STATUSES = frozenset({"template", "pending_silicon", "submitted", "verified", "N/A"})
ALLOWED_SILICON_KINDS = frozenset({"native", "vram_cap_sim", "na_unverified"})
ALLOWED_ESTIMATE_SOURCES = frozenset({"none", "heuristic", "measured"})
METRIC_KEYS = ("prefill_tok_s", "decode_tok_s", "prefill_4k_tok_s", "decode_tg_tok_s", "fps")

REDACTED_TOKENS = frozenset(
    {"", "<redacted>", "redacted", "anonymous", "anon", "<omit>", "omit", "n/a", "none", "null"}
)
PLACEHOLDER_HW_TOKENS = frozenset(
    {
        "",
        "0000:0000",
        "8086:0000",
        "ffff:ffff",
        "unknown",
        "n/a",
        "none",
        "tbd",
        "todo",
        "placeholder",
        "<fill>",
        "<ssid>",
        "<fw>",
        "<vbios>",
        "<redacted>",
        "redacted",
    }
)

SENSITIVE_PII_KEYS = frozenset(
    {
        "username",
        "user",
        "user_name",
        "owner",
        "author",
        "login",
        "whoami",
        "email",
        "e_mail",
        "hostname",
        "host",
        "host_name",
        "computer_name",
        "computername",
        "machine_name",
        "fqdn",
        "node_name",
        "home",
        "home_dir",
        "home_path",
        "userprofile",
        "ip",
        "ip_address",
        "local_ip",
        "public_ip",
        "ipv4",
        "ipv6",
        "mac",
        "mac_address",
        "bssid",
        "wifi_ssid",
        "serial",
        "serial_number",
        "device_uuid",
        "machine_id",
        "product_uuid",
        "room_secret",
        "room_password",
        "room_pwd",
        "room_key",
        "room_token",
        "room_id_secret",
        "password",
        "passwd",
        "pwd",
        "secret",
        "api_key",
        "auth_token",
        "access_token",
        "refresh_token",
        "bearer_token",
        "token",
        "private_key",
        "turn_credential",
        "dtls_privkey",
    }
)

VERSION_KEYS = frozenset(
    {
        "driver_version",
        "neo_version",
        "kernel_version",
        "engine_version",
        "firmware_version",
        "vbios_version",
        "schema_version",
        "os_version",
        "level_zero_version",
    }
)

HASH_KEYS = frozenset({"sha256", "receipt_sha256", "binary_sha256", "model_sha256", "commit_sha", "git_sha"})

PCI_ID_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{4}$")
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

LINUX_HOME_RE = re.compile(r"/home/([^/\s\"'<>]+)/?", re.IGNORECASE)
MAC_HOME_RE = re.compile(r"/Users/([^/\s\"'<>]+)/?", re.IGNORECASE)
WIN_HOME_RE = re.compile(r"[A-Za-z]:\\+Users\\+([^\\/\s\"'<>]+)", re.IGNORECASE)
WIN_HOME_FWD_RE = re.compile(r"[A-Za-z]:/Users/([^/\s\"'<>]+)", re.IGNORECASE)
ROOT_SSH_RE = re.compile(r"/root/\.ssh", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
IPV4_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")
IPV6_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9:])(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{0,4}(?![A-Za-z0-9:])|::1\b|fe80::[0-9a-fA-F:]*(?:/\d+)?", re.IGNORECASE)
MAC_RE = re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")
LOCAL_HOST_RE = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9\-]*\.(?:local|internal|home\.arpa|lan)\b", re.IGNORECASE)
ENV_LEAK_RE = re.compile(
    r"\b(?:USER|USERNAME|LOGNAME|HOME|USERPROFILE|COMPUTERNAME|HOSTNAME)=([^\s;,\"']+)"
)
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("GitHub fine-grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("API key (sk-)", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("JWT token", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b")),
    ("Bearer credential", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{12,}\b", re.IGNORECASE)),
    ("PEM private key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("Query/inline secret", re.compile(r"(?:[?&#;\s]|^)(?:room_secret|room_password|room_pwd|room_key|password|passwd|pwd|api_key|auth_token|secret)=[^\s&#\"']{4,}", re.IGNORECASE)),
    ("ninja-p2p room secret URL", re.compile(r"ninja-p2p[^\s]*[?#].*(?:room|pwd|key|secret|pass)=", re.IGNORECASE)),
)
CAP_SIM_RE = re.compile(r"(cap_sim|vram[-_]?cap|--vram-cap)", re.IGNORECASE)

RULES: dict[str, dict[str, str]] = {
    "CTR001": {
        "name": "SchemaOrRequiredFieldError",
        "shortDescription": "Malformed JSON, duplicate key, unknown SKU, missing field, or invalid gpu_guard/hash metadata.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/BACKLOG_2027.md",
        "defaultLevel": "error",
    },
    "CTR002": {
        "name": "PiiOrSecretLeakDetected",
        "shortDescription": "Username, hostname, home path, email, IP/MAC, env dump, API key, or room secret leak detected.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/BACKLOG_2027.md",
        "defaultLevel": "error",
    },
    "CTR003": {
        "name": "PciIdOrB65SuperDisambiguationError",
        "shortDescription": "PCI ID mismatch or missing >200 W / SSID / firmware disambiguation on shared 8086:e222 (Intel KB 000103639).",
        "helpUri": "https://www.intel.com/content/www/us/en/support/articles/000103639/graphics.html",
        "defaultLevel": "error",
    },
    "CTR004": {
        "name": "SiliconHonestyViolation",
        "shortDescription": "is_silicon_verified, estimate_source, silicon_kind, fault delta, or throughput fields violate honesty rules.",
        "helpUri": "https://github.com/steveseguin/b70-optimization-lab/blob/main/research/spec_b65_super_and_bline_parity_2027.md",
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


def _find_line(text: str, needle: str) -> int:
    if not text or not needle:
        return 1
    for idx, line in enumerate(text.splitlines(), start=1):
        if needle in line:
            return idx
    return 1


def normalize_sku(raw_sku: Any) -> str | None:
    if not isinstance(raw_sku, str):
        return None
    cleaned = " ".join(raw_sku.strip().split()).lower()
    return SKU_ALIASES.get(cleaned)


def _is_valid_ipv4(match: re.Match[str]) -> tuple[bool, bool]:
    octets = [int(match.group(i)) for i in range(1, 5)]
    if any(o > 255 for o in octets):
        return False, False
    is_private = (
        octets[0] == 10
        or octets[0] == 127
        or octets[0] == 0
        or (octets[0] == 169 and octets[1] == 254)
        or (octets[0] == 172 and 16 <= octets[1] <= 31)
        or (octets[0] == 192 and octets[1] == 168)
    )
    return True, is_private


def _scan_text_for_pii(
    text: str,
    key_name: str,
    file_path: Path,
    raw_text: str,
    *,
    is_version_field: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    line = _find_line(raw_text, text[:48]) if text else 1

    for regex, label in (
        (LINUX_HOME_RE, "Linux home path"),
        (MAC_HOME_RE, "macOS home path"),
        (WIN_HOME_RE, "Windows home path"),
        (WIN_HOME_FWD_RE, "Windows home path"),
    ):
        for m in regex.finditer(text):
            user_seg = m.group(1).strip().lower()
            if user_seg not in {"<redacted>", "redacted", "$user", "$home", "anonymous"}:
                findings.append(Finding("CTR002", f"PII leak ({label}) in '{key_name}': {m.group(0)!r}.", file_path, line))

    if ROOT_SSH_RE.search(text):
        findings.append(Finding("CTR002", f"PII/credential path leak (/root/.ssh) in '{key_name}'.", file_path, line))

    if EMAIL_RE.search(text):
        findings.append(Finding("CTR002", f"PII leak (email address) in '{key_name}'.", file_path, line))

    for m in IPV4_RE.finditer(text):
        is_ip, is_priv = _is_valid_ipv4(m)
        if is_ip and (not is_version_field or is_priv):
            findings.append(Finding("CTR002", f"PII leak (IPv4 address {m.group(0)}) in '{key_name}'.", file_path, line))

    for m in IPV6_CANDIDATE_RE.finditer(text):
        tok = m.group(0)
        # Exclude plain single-colon PCI IDs (handled by {2,7}) and ISO timestamps
        if "::" in tok or tok.count(":") >= 3:
            findings.append(Finding("CTR002", f"PII leak (IPv6 address) in '{key_name}'.", file_path, line))

    if MAC_RE.search(text):
        findings.append(Finding("CTR002", f"PII leak (MAC address) in '{key_name}'.", file_path, line))

    if LOCAL_HOST_RE.search(text):
        findings.append(Finding("CTR002", f"PII leak (local hostname/FQDN) in '{key_name}'.", file_path, line))

    for m in ENV_LEAK_RE.finditer(text):
        val = m.group(1).strip().lower()
        if val not in REDACTED_TOKENS:
            findings.append(Finding("CTR002", f"PII leak (environment variable dump) in '{key_name}'.", file_path, line))

    for label, pat in SECRET_PATTERNS:
        if pat.search(text):
            findings.append(Finding("CTR002", f"Secret leak ({label}) detected in '{key_name}'.", file_path, line))

    return findings


def _is_sensitive_key(k_low: str, val: Any) -> bool:
    if k_low in SENSITIVE_PII_KEYS:
        return True
    if isinstance(val, bool) and k_low.endswith(("_removed", "_scrubbed", "_redacted", "_checked")):
        return False
    return any(tok in k_low for tok in ("room_secret", "room_pwd", "room_password", "password", "passwd", "privkey", "private_key", "api_key", "auth_token", "access_token", "refresh_token", "bearer_token", "turn_credential"))


def scan_pii_recursive(obj: Any, file_path: Path, raw_text: str, path_prefix: str = "$") -> list[Finding]:
    findings: list[Finding] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_low = k.strip().lower()
            cur_path = f"{path_prefix}.{k}"
            findings.extend(_scan_text_for_pii(k, cur_path, file_path, raw_text))

            if _is_sensitive_key(k_low, v):
                if v is not None:
                    v_str = str(v).strip().lower() if isinstance(v, (str, int, float, bool)) else "<non-empty>"
                    if v_str not in REDACTED_TOKENS:
                        line = _find_line(raw_text, f'"{k}"')
                        findings.append(
                            Finding(
                                "CTR002",
                                f"Unredacted sensitive PII/secret key '{cur_path}' must be omitted or set to '<REDACTED>'/null.",
                                file_path,
                                line,
                            )
                        )
                continue

            if isinstance(v, str) and k_low in HASH_KEYS:
                # Hex hashes in dedicated hash fields are expected; still check for non-hex secrets/paths
                if not (SHA256_RE.fullmatch(v) or COMMIT_SHA_RE.fullmatch(v)):
                    findings.extend(_scan_text_for_pii(v, cur_path, file_path, raw_text))
                continue

            findings.extend(scan_pii_recursive(v, file_path, raw_text, cur_path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            findings.extend(scan_pii_recursive(item, file_path, raw_text, f"{path_prefix}[{idx}]"))
    elif isinstance(obj, str):
        key_leaf = path_prefix.rsplit(".", 1)[-1].split("[", 1)[0].lower()
        findings.extend(
            _scan_text_for_pii(
                obj,
                path_prefix,
                file_path,
                raw_text,
                is_version_field=(key_leaf in VERSION_KEYS),
            )
        )
    return findings


def _is_concrete_hw_str(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    low = val.strip().lower()
    if not low or low in PLACEHOLDER_HW_TOKENS:
        return False
    if low.startswith("<") and low.endswith(">"):
        return False
    return True


def _is_valid_ssid(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    low = val.strip().lower()
    if not PCI_ID_RE.fullmatch(low):
        return False
    if low in PLACEHOLDER_HW_TOKENS:
        return False
    return True


def _is_nonbool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_nonbool_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_contrib_file(path: Path) -> list[Finding]:
    findings: list[Finding] = []
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [Finding("CTR001", f"Unable to read {path.name}: {exc}", path, 1)]

    try:
        data = json.loads(
            raw_text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        line = exc.lineno if isinstance(exc, json.JSONDecodeError) else 1
        return [Finding("CTR001", f"Invalid JSON in {path.name}: {exc}", path, max(1, line))]

    if not isinstance(data, dict):
        return [Finding("CTR001", f"Top-level JSON in {path.name} must be an object.", path, 1)]

    # 1. Zero-PII & secret scan across entire payload
    findings.extend(scan_pii_recursive(data, path, raw_text))

    # 2. Schema & required fields
    schema_ver = data.get("schema_version")
    if schema_ver != TEMPLATE_SCHEMA_VERSION:
        findings.append(
            Finding(
                "CTR001",
                f"schema_version must be {TEMPLATE_SCHEMA_VERSION!r}, got {schema_ver!r}.",
                path,
                _find_line(raw_text, '"schema_version"'),
            )
        )

    sku = normalize_sku(data.get("sku"))
    if sku is None:
        findings.append(
            Finding(
                "CTR001",
                f"Unknown or missing 'sku' {data.get('sku')!r}; supported: {list(SKU_SPECS.keys())}.",
                path,
                _find_line(raw_text, '"sku"'),
            )
        )
        return findings

    spec = SKU_SPECS[sku]
    status = data.get("status")
    if not isinstance(status, str) or status not in ALLOWED_STATUSES:
        findings.append(
            Finding(
                "CTR001",
                f"Invalid or missing 'status' {status!r}; expected one of {sorted(ALLOWED_STATUSES)}.",
                path,
                _find_line(raw_text, '"status"'),
            )
        )
        return findings

    is_template = status == "template"

    silicon_kind = data.get("silicon_kind")
    if not isinstance(silicon_kind, str) or silicon_kind not in ALLOWED_SILICON_KINDS:
        findings.append(
            Finding(
                "CTR001",
                f"Invalid or missing 'silicon_kind' {silicon_kind!r}; expected one of {sorted(ALLOWED_SILICON_KINDS)}.",
                path,
                _find_line(raw_text, '"silicon_kind"'),
            )
        )

    is_verified = data.get("is_silicon_verified")
    if not isinstance(is_verified, bool):
        findings.append(
            Finding(
                "CTR001",
                f"'is_silicon_verified' must be a boolean (got {is_verified!r}).",
                path,
                _find_line(raw_text, '"is_silicon_verified"'),
            )
        )

    estimate_source = data.get("estimate_source")
    if not isinstance(estimate_source, str) or estimate_source not in ALLOWED_ESTIMATE_SOURCES:
        findings.append(
            Finding(
                "CTR001",
                f"Invalid or missing 'estimate_source' {estimate_source!r}; expected one of {sorted(ALLOWED_ESTIMATE_SOURCES)}.",
                path,
                _find_line(raw_text, '"estimate_source"'),
            )
        )

    # 3. gpu_guard check
    gpu_guard = data.get("gpu_guard")
    guard_timed_out: bool | None = None
    if not isinstance(gpu_guard, dict):
        findings.append(
            Finding("CTR001", "Missing required 'gpu_guard' object (timeout_s, timed_out).", path, _find_line(raw_text, '"gpu_guard"'))
        )
    else:
        timeout_s = gpu_guard.get("timeout_s")
        if not _is_nonbool_int(timeout_s) or not (5 <= timeout_s <= 600):
            findings.append(
                Finding("CTR001", f"gpu_guard.timeout_s must be an integer in [5, 600] (got {timeout_s!r}).", path, _find_line(raw_text, '"timeout_s"'))
            )
        timed_out_raw = gpu_guard.get("timed_out")
        if timed_out_raw is None and is_template:
            guard_timed_out = None
        elif not isinstance(timed_out_raw, bool):
            findings.append(
                Finding("CTR001", f"gpu_guard.timed_out must be a boolean (got {timed_out_raw!r}).", path, _find_line(raw_text, '"timed_out"'))
            )
        else:
            guard_timed_out = timed_out_raw

    # 4. PCI ID & hardware disambiguation (Intel KB 000103639 for B65 / B65 Super)
    hw = data.get("hardware")
    if not isinstance(hw, dict):
        findings.append(Finding("CTR001", "Missing required 'hardware' object.", path, 1))
        hw = {}

    pci_id_raw = hw.get("pci_id")
    pci_id = pci_id_raw.strip().lower() if isinstance(pci_id_raw, str) else None
    pci_line = _find_line(raw_text, '"pci_id"')

    if pci_id is None and is_template and spec["is_igpu"]:
        pass  # B390 iGPU PCI ID left blank in template until live capture
    elif pci_id is None or not PCI_ID_RE.fullmatch(pci_id):
        findings.append(
            Finding("CTR003", f"Missing or malformed hardware.pci_id {pci_id_raw!r}; expected '8086:xxxx'.", path, pci_line)
        )
    elif not pci_id.startswith("8086:"):
        findings.append(
            Finding("CTR003", f"Unexpected non-Intel vendor PCI ID {pci_id!r} for SKU {sku!r}.", path, pci_line)
        )
    elif spec["expected_pci_ids"]:
        if pci_id in spec["unverified_pci_ids"]:
            findings.append(
                Finding(
                    "CTR003",
                    f"PCI ID {pci_id!r} for {sku!r} is an unverified candidate; verify live via lspci -nnvv.",
                    path,
                    pci_line,
                    level="warning",
                )
            )
        elif pci_id not in spec["expected_pci_ids"]:
            findings.append(
                Finding(
                    "CTR003",
                    f"PCI ID {pci_id!r} does not match expected {sorted(spec['expected_pci_ids'])} for SKU {sku!r}.",
                    path,
                    pci_line,
                )
            )

    xe_cores = hw.get("xe_core_count")
    if xe_cores is not None:
        if not _is_nonbool_int(xe_cores) or xe_cores <= 0:
            findings.append(
                Finding("CTR001", f"hardware.xe_core_count must be a positive integer (got {xe_cores!r}).", path, _find_line(raw_text, '"xe_core_count"'))
            )
        elif spec["expected_xe_cores"] is not None and xe_cores not in spec["expected_xe_cores"]:
            extra = " (32 Xe cores is Arc Pro B70 8086:e223, NOT B65/B65 Super!)" if (sku in {"B65", "B65 Super"} and xe_cores == 32) else ""
            findings.append(
                Finding(
                    "CTR003",
                    f"hardware.xe_core_count={xe_cores} does not match expected {sorted(spec['expected_xe_cores'])} for {sku!r}{extra}.",
                    path,
                    _find_line(raw_text, '"xe_core_count"'),
                )
            )
    elif is_verified is True and spec["expected_xe_cores"] is not None:
        findings.append(
            Finding("CTR003", f"Verified {sku!r} receipt must include hardware.xe_core_count.", path, 1)
        )

    vram_gb = hw.get("nominal_vram_gb")
    if vram_gb is not None:
        if not _is_nonbool_int(vram_gb) or vram_gb <= 0:
            findings.append(
                Finding("CTR001", f"hardware.nominal_vram_gb must be a positive integer (got {vram_gb!r}).", path, 1)
            )
        elif spec["nominal_vram_gb"] is not None and vram_gb not in spec["nominal_vram_gb"]:
            findings.append(
                Finding(
                    "CTR003",
                    f"hardware.nominal_vram_gb={vram_gb} does not match expected {sorted(spec['nominal_vram_gb'])} for {sku!r}.",
                    path,
                    _find_line(raw_text, '"nominal_vram_gb"'),
                )
            )

    power_w_raw = hw.get("power_limit_w")
    power_w: float | None = None
    if power_w_raw is not None:
        if not _is_nonbool_num(power_w_raw) or float(power_w_raw) <= 0.0:
            findings.append(
                Finding("CTR001", f"hardware.power_limit_w must be a finite positive number (got {power_w_raw!r}).", path, _find_line(raw_text, '"power_limit_w"'))
            )
        else:
            power_w = float(power_w_raw)

    ssid_raw = hw.get("subsystem_id")
    fw_raw = hw.get("firmware_version") or hw.get("vbios_version")
    has_power_super = power_w is not None and power_w > 200.0
    has_ssid = _is_valid_ssid(ssid_raw)
    has_fw = _is_concrete_hw_str(fw_raw)
    if ssid_raw is not None and not _is_valid_ssid(ssid_raw):
        findings.append(
            Finding(
                "CTR003",
                f"hardware.subsystem_id {ssid_raw!r} is missing/placeholder or invalid; expected non-placeholder 'subvendor:subdevice' hex.",
                path,
                _find_line(raw_text, '"subsystem_id"'),
                level="warning" if is_template else "error",
            )
        )

    # Metrics check (needed before deciding template vs submission strictness)
    metrics = data.get("metrics")
    if metrics is None:
        metrics = {}
    elif not isinstance(metrics, dict):
        findings.append(Finding("CTR001", "'metrics' must be an object.", path, _find_line(raw_text, '"metrics"')))
        metrics = {}

    has_numeric_metric = False
    for mk, mv in metrics.items():
        if mv is None or mv == "N/A":
            continue
        if not _is_nonbool_num(mv) or float(mv) < 0.0:
            findings.append(
                Finding("CTR001", f"metrics.{mk} must be finite >= 0, null, or 'N/A' (got {mv!r}).", path, _find_line(raw_text, f'"{mk}"'))
            )
        else:
            has_numeric_metric = True

    # Strict Intel KB 000103639 check for shared 8086:e222 (B65 vs B65 Super)
    if pci_id == "8086:e222" or sku in {"B65", "B65 Super"}:
        if sku == "B65 Super":
            evidence_labels: list[str] = []
            if has_power_super:
                evidence_labels.append(f"power_limit_w={power_w:g}W (>200W)")
            if has_ssid:
                evidence_labels.append(f"subsystem_id={str(ssid_raw).lower()}")
            if has_fw:
                evidence_labels.append(f"firmware={fw_raw}")

            if not evidence_labels:
                lvl = "warning" if (is_template and not has_numeric_metric and is_verified is False) else "error"
                findings.append(
                    Finding(
                        "CTR003",
                        f"Intel KB {INTEL_KB_B65_SUPER}: PCI ID 8086:e222 is IDENTICAL on B65 and B65 Super. "
                        f"Disambiguation required: provide power_limit_w > 200 W, non-placeholder subsystem_id, or concrete firmware_version/vbios_version.",
                        path,
                        pci_line,
                        level=lvl,
                    )
                )
            else:
                if power_w is not None and power_w <= 200.0:
                    findings.append(
                        Finding(
                            "CTR003",
                            f"Intel KB {INTEL_KB_B65_SUPER}: B65 Super reports power_limit_w={power_w:g} W (<=200 W); "
                            f"expected >200 W partner design (double-check this is not a base B65!).",
                            path,
                            _find_line(raw_text, '"power_limit_w"'),
                            level="warning",
                        )
                    )
                if len(evidence_labels) == 1:
                    findings.append(
                        Finding(
                            "CTR003",
                            f"Intel KB {INTEL_KB_B65_SUPER}: 8086:e222 B65 Super disambiguated via single signal ({evidence_labels[0]}); "
                            f"recommend recording all three (>200 W power_limit_w, subsystem_id, firmware_version).",
                            path,
                            pci_line,
                            level="warning",
                        )
                    )
                else:
                    findings.append(
                        Finding(
                            "CTR003",
                            f"Intel KB {INTEL_KB_B65_SUPER}: shared 8086:e222 verified with {len(evidence_labels)} disambiguation signals ({', '.join(evidence_labels)}).",
                            path,
                            pci_line,
                            level="note",
                        )
                    )
        elif sku == "B65":
            if has_power_super and not (has_ssid or has_fw):
                findings.append(
                    Finding(
                        "CTR003",
                        f"Intel KB {INTEL_KB_B65_SUPER}: standard B65 reports power_limit_w={power_w:g} W (>200 W) without "
                        f"subsystem_id/firmware_version disambiguation (may be a B65 Super sharing 8086:e222!).",
                        path,
                        _find_line(raw_text, '"power_limit_w"'),
                    )
                )
            else:
                findings.append(
                    Finding(
                        "CTR003",
                        f"Intel KB {INTEL_KB_B65_SUPER}: 8086:e222 is shared between standard B65 and B65 Super; "
                        f"record power_limit_w, subsystem_id, and firmware_version.",
                        path,
                        pci_line,
                        level="warning" if has_power_super else "note",
                    )
                )

    # 5. Honesty checks on is_silicon_verified, silicon_kind, estimate_source & metrics
    if silicon_kind == "native" and (
        CAP_SIM_RE.search(str(hw.get("label", "")))
        or hw.get("is_simulated") is True
        or hw.get("vram_cap_mib") not in (None, "")
    ):
        findings.append(
            Finding(
                "CTR004",
                "Submission claims silicon_kind='native' but contains simulation / --vram-cap markers.",
                path,
                1,
            )
        )

    if is_verified is True:
        if silicon_kind != "native":
            findings.append(
                Finding(
                    "CTR004",
                    f"is_silicon_verified=true requires silicon_kind='native' (got {silicon_kind!r}).",
                    path,
                    _find_line(raw_text, '"silicon_kind"'),
                )
            )
        if estimate_source != "measured":
            findings.append(
                Finding(
                    "CTR004",
                    f"is_silicon_verified=true requires estimate_source='measured' (got {estimate_source!r}).",
                    path,
                    _find_line(raw_text, '"estimate_source"'),
                )
            )
        if status in {"template", "N/A", "pending_silicon"}:
            findings.append(
                Finding(
                    "CTR004",
                    f"is_silicon_verified=true contradicts status={status!r}.",
                    path,
                    _find_line(raw_text, '"status"'),
                )
            )
        commit_sha = data.get("commit_sha")
        if not isinstance(commit_sha, str) or not COMMIT_SHA_RE.fullmatch(commit_sha.lower()):
            findings.append(
                Finding("CTR004", "is_silicon_verified=true requires a valid hex 'commit_sha' (7-40 chars).", path, _find_line(raw_text, '"commit_sha"'))
            )
        driver_ver = data.get("driver_version")
        if not _is_concrete_hw_str(driver_ver):
            findings.append(
                Finding("CTR004", "is_silicon_verified=true requires a non-placeholder 'driver_version'.", path, _find_line(raw_text, '"driver_version"'))
            )
        receipt_sha = data.get("receipt_sha256")
        if not isinstance(receipt_sha, str) or not SHA256_RE.fullmatch(receipt_sha.lower()):
            findings.append(
                Finding("CTR004", "is_silicon_verified=true requires a valid 64-hex 'receipt_sha256'.", path, _find_line(raw_text, '"receipt_sha256"'))
            )
        fault_delta = data.get("gpu_fault_delta")
        if not _is_nonbool_int(fault_delta) or fault_delta != 0:
            findings.append(
                Finding("CTR004", f"is_silicon_verified=true requires gpu_fault_delta == 0 (got {fault_delta!r}).", path, _find_line(raw_text, '"gpu_fault_delta"'))
            )
        if guard_timed_out is not False:
            findings.append(
                Finding("CTR004", f"is_silicon_verified=true requires gpu_guard.timed_out == false (got {guard_timed_out!r}).", path, 1)
            )
        if not has_numeric_metric:
            findings.append(
                Finding("CTR004", "is_silicon_verified=true requires at least one numeric measured metric.", path, _find_line(raw_text, '"metrics"'))
            )
    elif is_verified is False:
        if estimate_source == "measured":
            findings.append(
                Finding(
                    "CTR004",
                    "Honesty violation: is_silicon_verified=false cannot claim estimate_source='measured'.",
                    path,
                    _find_line(raw_text, '"estimate_source"'),
                )
            )
        if status == "verified":
            findings.append(
                Finding("CTR004", "Honesty violation: is_silicon_verified=false contradicts status='verified'.", path, _find_line(raw_text, '"status"'))
            )
        if has_numeric_metric:
            findings.append(
                Finding(
                    "CTR004",
                    "Honesty violation: unverified entry (is_silicon_verified=false) must keep measured throughput metrics as 'N/A' or null.",
                    path,
                    _find_line(raw_text, '"metrics"'),
                )
            )

    if guard_timed_out is True and status == "verified":
        findings.append(
            Finding("CTR004", "Run aborted by gpu_guard timeout cannot have status='verified'.", path, _find_line(raw_text, '"timed_out"'))
        )

    return findings


def build_template(sku: str) -> dict[str, Any]:
    spec = SKU_SPECS[sku]
    pci_default = sorted(spec["expected_pci_ids"])[0] if spec["expected_pci_ids"] else None
    xe_default = sorted(spec["expected_xe_cores"])[0] if spec["expected_xe_cores"] else None
    vram_default = sorted(spec["nominal_vram_gb"])[-1] if spec["nominal_vram_gb"] else None

    hw: dict[str, Any] = {
        "pci_id": pci_default,
        "die": spec["die"],
        "xe_core_count": xe_default,
        "nominal_vram_gb": vram_default,
        "power_limit_w": None,
        "subsystem_id": None,
        "firmware_version": None,
        "partner_model": None,
    }
    if spec.get("shared_pci_id"):
        hw["pci_collision_kb"] = INTEL_KB_B65_SUPER
        hw["disambiguation_note"] = (
            "PCI ID 8086:e222 is shared between Arc Pro B65 and Arc Pro B65 Super per Intel KB 000103639. "
            "Record power_limit_w (>200 W on Super), subsystem_id, and firmware_version before submitting."
        )
    if spec.get("is_igpu"):
        hw["pci_id_verify_live"] = True

    return {
        "schema_version": TEMPLATE_SCHEMA_VERSION,
        "sku": spec["canonical"],
        "display_name": spec["display_name"],
        "status": "template",
        "silicon_kind": "na_unverified",
        "is_silicon_verified": False,
        "estimate_source": "none",
        "os": "<linux|windows11>",
        "driver_version": None,
        "commit_sha": None,
        "receipt_sha256": None,
        "gpu_fault_delta": None,
        "gpu_guard": {"timeout_s": 120, "timed_out": None},
        "hardware": hw,
        "mode_tags": {
            "precision_mode": "lossless",
            "kv_dtype": "fp16",
            "temp_mode": "T=0",
            "scope": "decode_e2e",
        },
        "metrics": {k: "N/A" for k in METRIC_KEYS},
        "privacy_checklist": {
            "username_removed": True,
            "hostname_removed": True,
            "home_paths_removed": True,
            "ip_and_mac_removed": True,
            "room_secrets_removed": True,
        },
    }


def generate_templates(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for sku in SKU_SPECS:
        slug = sku.lower().replace(" ", "_")
        target = out_dir / f"contrib_template_{slug}.json"
        target.write_text(json.dumps(build_template(sku), indent=2) + "\n", encoding="utf-8")
        written.append(target)
    return written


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


def _collect_json_files(targets: list[Path]) -> list[Path]:
    files: list[Path] = []
    for t in targets:
        if t.is_dir():
            for p in sorted(t.rglob("*.json")):
                if not p.name.lower().endswith(".sarif.json"):
                    files.append(p)
        else:
            files.append(t)
    return files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="K13 zero-PII contrib-kit validator & template generator (B580/B50/B60/B65/B65 Super/A770/B390)."
    )
    parser.add_argument(
        "targets",
        type=Path,
        nargs="*",
        help="JSON receipt/template files or directories to validate.",
    )
    parser.add_argument(
        "--generate-templates",
        type=Path,
        default=None,
        help="Write clean zero-PII JSON templates for all 7 SKUs into this directory.",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        default=False,
        help="Treat warning-level findings as failures (exit 1).",
    )
    parser.add_argument("--sarif", type=Path, default=None, help="Write SARIF v2.1.0 output to this path.")
    parser.add_argument("--report-json", type=Path, default=None, help="Write JSON summary report to this path.")
    parser.add_argument("--repo-root", type=Path, default=None, help="Optional root path for relative SARIF URIs.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.generate_templates is None and not args.targets:
        print("[ERROR] Provide one or more JSON files/directories to validate, or --generate-templates <dir>.", file=sys.stderr)
        return 2

    files: list[Path] = []
    if args.generate_templates is not None:
        generated = generate_templates(args.generate_templates)
        print(f"[OK] Generated {len(generated)} contrib-kit templates in {args.generate_templates}")
        files.extend(generated)

    if args.targets:
        files.extend(_collect_json_files(args.targets))

    if not files:
        print("[ERROR] No JSON files found to validate.", file=sys.stderr)
        return 2

    all_findings: list[Finding] = []
    for f in files:
        all_findings.extend(validate_contrib_file(f))

    if args.sarif is not None:
        args.sarif.parent.mkdir(parents=True, exist_ok=True)
        args.sarif.write_text(json.dumps(build_sarif(all_findings, args.repo_root), indent=2) + "\n", encoding="utf-8")

    errors = [f for f in all_findings if f.level == "error"]
    warnings = [f for f in all_findings if f.level == "warning"]
    failed = bool(errors or (args.strict_warnings and warnings))

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(
                {
                    "tool": TOOL_NAME,
                    "version": TOOL_VERSION,
                    "passed": not failed,
                    "files_checked": len(files),
                    "error_count": len(errors),
                    "warning_count": len(warnings),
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
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    for f in all_findings:
        tag = "FAIL" if f.level == "error" else f.level.upper()
        print(f"[{tag}] {f.rule_id} {f.file_path}:{f.line} - {f.message}", file=sys.stderr)

    if failed:
        return 1

    print(
        f"[OK] {TOOL_NAME} passed: files={len(files)} errors={len(errors)} warnings={len(warnings)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
