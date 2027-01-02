#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit Intel Xe2 kernel packs, .ze_info reports, and SPIR-V (.spv) binaries.

Pure-Python stdlib-only CLI and importable library.

Checks enforced (fail-closed by default):
  1. xe2/grf-limit        GRF count must be a positive integer <= 256.
  2. xe2/grf256-wg-limit  When GRF == 256 (or grf_mode == "large"), workgroup size must be <= 512.
  3. xe2/spill-mem        Register spill bytes must be 0 (spill_mem_used / spill_size / etc.).
  4. xe2/scratch-mem      Scratch memory bytes must be 0 (including per_thread_memory_buffers).
  5. xe2/private-mem      Private memory bytes must be 0 (including per_thread_memory_buffers).
  6. xe2/spv-float64      No OpCapability Float64 (op=17, cap=10) or OpTypeFloat 64 (op=22, w=64).
  7. xe2/spv-invalid      Valid SPIR-V magic (LE/BE), >= 5-word header, bounded instruction stream.
  8. xe2/parse-error      Inputs must exist and parse cleanly.

Exit codes:
  0  PASS (no error-level findings; warnings allowed only via explicit allowlists)
  2  FAIL (one or more error-level findings, or invalid CLI usage)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

TOOL_NAME = "audit_xe2_pack"
TOOL_VERSION = "1.0.0"
SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"

SPIRV_MAGIC = 0x07230203
OP_CAPABILITY = 17
CAPABILITY_FLOAT64 = 10
OP_TYPE_FLOAT = 22

RULES: dict[str, dict[str, Any]] = {
    "xe2/grf-limit": {
        "id": "xe2/grf-limit",
        "name": "Xe2GrfLimit",
        "shortDescription": {"text": "GRF register count must be a valid integer between 1 and 256"},
        "defaultConfiguration": {"level": "error"},
    },
    "xe2/grf256-wg-limit": {
        "id": "xe2/grf256-wg-limit",
        "name": "Xe2Grf256WorkgroupLimit",
        "shortDescription": {"text": "Kernels using 256 GRFs must keep workgroup size <= 512"},
        "defaultConfiguration": {"level": "error"},
    },
    "xe2/spill-mem": {
        "id": "xe2/spill-mem",
        "name": "Xe2SpillMemory",
        "shortDescription": {"text": "Register spill memory must be 0 bytes"},
        "defaultConfiguration": {"level": "error"},
    },
    "xe2/scratch-mem": {
        "id": "xe2/scratch-mem",
        "name": "Xe2ScratchMemory",
        "shortDescription": {"text": "Per-thread scratch memory must be 0 bytes"},
        "defaultConfiguration": {"level": "error"},
    },
    "xe2/private-mem": {
        "id": "xe2/private-mem",
        "name": "Xe2PrivateMemory",
        "shortDescription": {"text": "Per-thread private memory must be 0 bytes"},
        "defaultConfiguration": {"level": "error"},
    },
    "xe2/spv-float64": {
        "id": "xe2/spv-float64",
        "name": "Xe2SpirvFloat64",
        "shortDescription": {"text": "SPIR-V binary must not use OpCapability Float64 or OpTypeFloat 64"},
        "defaultConfiguration": {"level": "error"},
    },
    "xe2/spv-invalid": {
        "id": "xe2/spv-invalid",
        "name": "Xe2SpirvInvalid",
        "shortDescription": {"text": "SPIR-V binary must have a valid header and bounded instruction stream"},
        "defaultConfiguration": {"level": "error"},
    },
    "xe2/parse-error": {
        "id": "xe2/parse-error",
        "name": "Xe2ParseError",
        "shortDescription": {"text": "Input artifact must exist and parse cleanly"},
        "defaultConfiguration": {"level": "error"},
    },
}

GRF_KEYS = ("grf", "grf_count", "num_grf", "grf_num", "register_count")
GRF_MODE_KEYS = ("grf_mode",)
WG_KEYS = (
    "max_work_group_size",
    "simd_wg",
    "wg_size",
    "work_group_size",
    "wg",
    "reqd_work_group_size",
    "work_group_size_hint",
)
SPILL_KEYS = (
    "spill_mem_used",
    "spill_size",
    "spill_bytes",
    "spill_mem_size",
    "spill_bytes_used",
    "reg_spill_bytes",
    "spill",
)
SCRATCH_KEYS = (
    "scratch_size",
    "scratch_mem_size",
    "scratch_bytes",
    "scratch_mem_used",
    "scratch",
)
PRIVATE_KEYS = (
    "private_mem_size",
    "private_size",
    "private_bytes",
    "private_mem_used",
)

_SKIP_DIR_NAMES = frozenset({".git", "__pycache__", ".pytest_cache", "node_modules"})
_HEX_RE = re.compile(r"^0x[0-9a-fA-F]+$")
_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?\d+\.\d+(?:[eE][+-]?\d+)?$")
_SIMD_WG_RE = re.compile(r"(?i)(?:^|[^A-Za-z0-9])wg[_\-:=]?(\d+)(?:$|[^A-Za-z0-9])")
_DIMS_RE = re.compile(r"^\s*(\d+)\s*[xX*]\s*(\d+)(?:\s*[xX*]\s*(\d+))?\s*$")
_KV_LINE_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.\-]*)\s*[:=]\s*(.+?)\s*$")
_INLINE_LIST_RE = re.compile(r"^\[(.*)\]$")
_INLINE_DICT_RE = re.compile(r"^\{(.*)\}$")


def _normalize_uri(path: str | Path) -> str:
    raw = str(path)
    if raw == "-":
        return "stdin"
    try:
        p = Path(raw)
        if not p.is_absolute():
            return p.as_posix()
        try:
            rel = p.resolve().relative_to(Path.cwd().resolve())
            return rel.as_posix()
        except ValueError:
            return p.resolve().as_posix()
    except OSError:
        return raw.replace("\\", "/")


def _make_finding(
    rule_id: str,
    message: str,
    uri: str,
    *,
    level: str = "error",
    line: int | None = None,
    kernel: str | None = None,
    detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    finding: dict[str, Any] = {
        "rule_id": rule_id,
        "level": level,
        "message": message,
        "uri": uri,
    }
    if isinstance(line, int) and line > 0:
        finding["line"] = line
    if kernel:
        finding["kernel"] = kernel
    if detail:
        finding["detail"] = detail
    return finding


# ---------------------------------------------------------------------------
# Stdlib-only YAML subset parser (handles real Intel ocloc .ze_info reports)
# ---------------------------------------------------------------------------

def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            continue
        if not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth = max(0, depth - 1)
            elif ch == sep and depth == 0:
                parts.append("".join(buf).strip())
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _find_colon_sep(text: str) -> int:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(text) or text[idx + 1].isspace():
                return idx
    return -1


def _parse_yaml_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s or s in ("null", "Null", "NULL", "~"):
        return None
    if (s.startswith("'") and s.endswith("'") and len(s) >= 2):
        return s[1:-1].replace("''", "'")
    if (s.startswith('"') and s.endswith('"') and len(s) >= 2):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if _HEX_RE.match(s):
        return int(s, 16)
    if _INT_RE.match(s):
        return int(s, 10)
    if _FLOAT_RE.match(s):
        return float(s)
    m_list = _INLINE_LIST_RE.match(s)
    if m_list:
        inner = m_list.group(1).strip()
        return [] if not inner else [_parse_yaml_scalar(x) for x in _split_top_level(inner)]
    m_dict = _INLINE_DICT_RE.match(s)
    if m_dict:
        inner = m_dict.group(1).strip()
        out: dict[str, Any] = {}
        if not inner:
            return out
        for entry in _split_top_level(inner):
            cidx = _find_colon_sep(entry)
            if cidx < 0:
                raise ValueError(f"invalid inline mapping entry: {entry!r}")
            k = str(_parse_yaml_scalar(entry[:cidx]))
            v = _parse_yaml_scalar(entry[cidx + 1:])
            out[k] = v
        return out
    return s


def parse_yaml_subset(text: str) -> Any:
    """Parse a clean indentation-based YAML subset (sufficient for Intel .ze_info)."""
    tokens: list[tuple[int, str, int]] = []
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        cleaned = _strip_yaml_comment(raw_line)
        stripped = cleaned.strip()
        if not stripped or stripped in ("---", "..."):
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if "\t" in cleaned[:indent]:
            raise ValueError(f"line {lineno}: tab indentation is not supported in YAML")
        tokens.append((indent, stripped, lineno))

    if not tokens:
        return {}

    pos = 0

    def parse_block(expected_indent: int) -> Any:
        nonlocal pos
        if pos >= len(tokens):
            return None
        indent, text_item, _ = tokens[pos]
        if indent < expected_indent:
            return None
        if text_item == "-" or text_item.startswith("- "):
            return parse_seq(indent)
        return parse_map(indent)

    def parse_seq(seq_indent: int) -> list[Any]:
        nonlocal pos
        items: list[Any] = []
        while pos < len(tokens):
            indent, text_item, _ = tokens[pos]
            if indent < seq_indent:
                break
            if indent > seq_indent:
                raise ValueError(f"line {tokens[pos][2]}: unexpected sequence indentation")
            if text_item != "-" and not text_item.startswith("- "):
                break
            rest = text_item[1:].lstrip(" ")
            pos += 1
            if not rest:
                if pos < len(tokens) and tokens[pos][0] > seq_indent:
                    items.append(parse_block(tokens[pos][0]))
                else:
                    items.append(None)
                continue
            cidx = _find_colon_sep(rest)
            if cidx >= 0 and not rest.startswith(("{", "[", '"', "'")):
                item_indent = seq_indent + (len(text_item) - len(rest))
                key = str(_parse_yaml_scalar(rest[:cidx]))
                val_raw = rest[cidx + 1:].strip()
                mapping: dict[str, Any] = {}
                if val_raw:
                    mapping[key] = _parse_yaml_scalar(val_raw)
                elif pos < len(tokens) and tokens[pos][0] > seq_indent:
                    mapping[key] = parse_block(tokens[pos][0])
                else:
                    mapping[key] = None
                # Absorb continuation mapping keys aligned with the first key
                while pos < len(tokens):
                    n_indent, n_text, n_line = tokens[pos]
                    if n_indent < item_indent:
                        break
                    if n_indent > item_indent:
                        raise ValueError(f"line {n_line}: unexpected indentation inside sequence mapping")
                    if n_text == "-" or n_text.startswith("- "):
                        break
                    ncidx = _find_colon_sep(n_text)
                    if ncidx < 0:
                        raise ValueError(f"line {n_line}: expected mapping key in sequence item")
                    n_key = str(_parse_yaml_scalar(n_text[:ncidx]))
                    n_val_raw = n_text[ncidx + 1:].strip()
                    pos += 1
                    if n_val_raw:
                        mapping[n_key] = _parse_yaml_scalar(n_val_raw)
                    elif pos < len(tokens) and tokens[pos][0] > item_indent:
                        mapping[n_key] = parse_block(tokens[pos][0])
                    else:
                        mapping[n_key] = None
                items.append(mapping)
            else:
                items.append(_parse_yaml_scalar(rest))
        return items

    def parse_map(map_indent: int) -> dict[str, Any]:
        nonlocal pos
        mapping: dict[str, Any] = {}
        while pos < len(tokens):
            indent, text_item, lineno = tokens[pos]
            if indent < map_indent:
                break
            if indent > map_indent:
                raise ValueError(f"line {lineno}: unexpected mapping indentation")
            if text_item == "-" or text_item.startswith("- "):
                break
            cidx = _find_colon_sep(text_item)
            if cidx < 0:
                raise ValueError(f"line {lineno}: expected 'key: value' mapping entry, got {text_item!r}")
            key = str(_parse_yaml_scalar(text_item[:cidx]))
            val_raw = text_item[cidx + 1:].strip()
            pos += 1
            if val_raw:
                mapping[key] = _parse_yaml_scalar(val_raw)
            elif pos < len(tokens) and tokens[pos][0] > map_indent:
                nxt_indent, nxt_text, _ = tokens[pos]
                if nxt_text == "-" or nxt_text.startswith("- "):
                    mapping[key] = parse_seq(nxt_indent)
                else:
                    mapping[key] = parse_block(nxt_indent)
            else:
                mapping[key] = None
        return mapping

    result = parse_block(tokens[0][0])
    if pos < len(tokens):
        raise ValueError(f"line {tokens[pos][2]}: trailing unparsed YAML content")
    return result


# ---------------------------------------------------------------------------
# SPIR-V (.spv) binary scanner
# ---------------------------------------------------------------------------

def audit_spv_bytes(data: bytes, uri: str = "<memory>.spv") -> list[dict[str, Any]]:
    """Scan a SPIR-V binary for structural validity and Float64 usage."""
    findings: list[dict[str, Any]] = []
    if len(data) < 20:
        return [
            _make_finding(
                "xe2/spv-invalid",
                f"SPIR-V binary too short ({len(data)} bytes; minimum header is 20 bytes / 5 words)",
                uri,
                detail={"byte_length": len(data)},
            )
        ]
    if len(data) % 4 != 0:
        return [
            _make_finding(
                "xe2/spv-invalid",
                f"SPIR-V binary length ({len(data)} bytes) is not a multiple of 4",
                uri,
                detail={"byte_length": len(data)},
            )
        ]

    magic_le = struct.unpack_from("<I", data, 0)[0]
    magic_be = struct.unpack_from(">I", data, 0)[0]
    if magic_le == SPIRV_MAGIC:
        endian = "<"
    elif magic_be == SPIRV_MAGIC:
        endian = ">"
    else:
        return [
            _make_finding(
                "xe2/spv-invalid",
                f"invalid SPIR-V magic number (le=0x{magic_le:08x}, be=0x{magic_be:08x}; expected 0x{SPIRV_MAGIC:08x})",
                uri,
                detail={"magic_le": f"0x{magic_le:08x}", "magic_be": f"0x{magic_be:08x}"},
            )
        ]

    word_count_total = len(data) // 4
    if word_count_total < 5:
        return [
            _make_finding(
                "xe2/spv-invalid",
                f"SPIR-V header truncated ({word_count_total} words; minimum is 5)",
                uri,
            )
        ]
    words = struct.unpack(f"{endian}{word_count_total}I", data)

    idx = 5
    inst_index = 0
    while idx < word_count_total:
        head = words[idx]
        wlen = (head >> 16) & 0xFFFF
        opcode = head & 0xFFFF
        if wlen == 0:
            findings.append(
                _make_finding(
                    "xe2/spv-invalid",
                    f"SPIR-V instruction #{inst_index} at word {idx} has invalid word_count=0",
                    uri,
                    detail={"word_offset": idx, "instruction_index": inst_index, "opcode": opcode},
                )
            )
            break
        if idx + wlen > word_count_total:
            findings.append(
                _make_finding(
                    "xe2/spv-invalid",
                    f"SPIR-V instruction #{inst_index} (opcode={opcode}) at word {idx} truncated "
                    f"(claims {wlen} words, only {word_count_total - idx} remain)",
                    uri,
                    detail={"word_offset": idx, "instruction_index": inst_index, "opcode": opcode, "word_count": wlen},
                )
            )
            break

        if opcode == OP_CAPABILITY:
            if wlen < 2:
                findings.append(
                    _make_finding(
                        "xe2/spv-invalid",
                        f"OpCapability at word {idx} has truncated word_count={wlen} (expected >= 2)",
                        uri,
                        detail={"word_offset": idx, "instruction_index": inst_index},
                    )
                )
            elif words[idx + 1] == CAPABILITY_FLOAT64:
                findings.append(
                    _make_finding(
                        "xe2/spv-float64",
                        f"forbidden OpCapability Float64 (opcode=17, capability=10) at word {idx}",
                        uri,
                        detail={"word_offset": idx, "instruction_index": inst_index, "opcode": OP_CAPABILITY, "capability": CAPABILITY_FLOAT64},
                    )
                )
        elif opcode == OP_TYPE_FLOAT:
            if wlen < 3:
                findings.append(
                    _make_finding(
                        "xe2/spv-invalid",
                        f"OpTypeFloat at word {idx} has truncated word_count={wlen} (expected >= 3)",
                        uri,
                        detail={"word_offset": idx, "instruction_index": inst_index},
                    )
                )
            elif words[idx + 2] == 64:
                findings.append(
                    _make_finding(
                        "xe2/spv-float64",
                        f"forbidden OpTypeFloat 64-bit (opcode=22, result_id={words[idx + 1]}, width=64) at word {idx}",
                        uri,
                        detail={
                            "word_offset": idx,
                            "instruction_index": inst_index,
                            "opcode": OP_TYPE_FLOAT,
                            "result_id": words[idx + 1],
                            "width": 64,
                        },
                    )
                )

        idx += wlen
        inst_index += 1

    return findings


def audit_spv_file(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    uri = _normalize_uri(p)
    try:
        data = p.read_bytes()
    except OSError as exc:
        return [_make_finding("xe2/parse-error", f"failed to read SPIR-V file: {exc}", uri)]
    return audit_spv_bytes(data, uri=uri)


# ---------------------------------------------------------------------------
# Kernel record / .ze_info / JSON / text auditing
# ---------------------------------------------------------------------------

def _as_nonneg_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int):
        return val
    if isinstance(val, float) and val.is_integer():
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if _HEX_RE.match(s):
            return int(s, 16)
        if _INT_RE.match(s):
            return int(s, 10)
    return None


def _parse_wg_sizes(val: Any) -> list[int]:
    if isinstance(val, bool) or val is None:
        return []
    if isinstance(val, int):
        return [val]
    if isinstance(val, float) and val.is_integer():
        return [int(val)]
    if isinstance(val, (list, tuple)):
        ints = [_as_nonneg_int(x) for x in val]
        if ints and all(isinstance(x, int) for x in ints):
            return [math.prod(ints)]  # type: ignore[arg-type]
        return []
    if isinstance(val, str):
        s = val.strip()
        if _INT_RE.match(s):
            return [int(s, 10)]
        m_dims = _DIMS_RE.match(s)
        if m_dims:
            dims = [int(g) for g in m_dims.groups() if g is not None]
            return [math.prod(dims)]
        m_wg = _SIMD_WG_RE.search(s)
        if m_wg:
            return [int(m_wg.group(1), 10)]
    return []


def _collect_sections(record: dict[str, Any]) -> list[dict[str, Any]]:
    sections = [record]
    for sub_key in ("execution_env", "user_attributes", "metrics", "resources", "attributes"):
        sub = record.get(sub_key)
        if isinstance(sub, dict):
            sections.append(sub)
    return sections


def _allow_level(
    kernel_name: str,
    allow_set: frozenset[str],
) -> tuple[str, bool]:
    if "*" in allow_set or kernel_name in allow_set:
        return "warning", True
    return "error", False


def audit_kernel_record(
    record: dict[str, Any],
    uri: str = "<record>",
    *,
    default_name: str = "<unnamed>",
    allow_spill_kernels: Iterable[str] = (),
    allow_scratch_kernels: Iterable[str] = (),
    allow_private_kernels: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Audit a single kernel metadata mapping for GRF, WG, spill, scratch, and private memory."""
    findings: list[dict[str, Any]] = []
    name = str(record.get("name") or record.get("kernel") or default_name)
    allow_spill = frozenset(allow_spill_kernels)
    allow_scratch = frozenset(allow_scratch_kernels)
    allow_private = frozenset(allow_private_kernels)

    sections = _collect_sections(record)

    # 1. Collect GRF values
    grf_values: list[int] = []
    grf_invalid = False
    for sec in sections:
        for key in GRF_KEYS:
            if key in sec and sec[key] is not None:
                raw = sec[key]
                parsed = _as_nonneg_int(raw)
                if isinstance(raw, bool) or parsed is None or parsed <= 0:
                    grf_invalid = True
                    findings.append(
                        _make_finding(
                            "xe2/grf-limit",
                            f"kernel '{name}' has invalid {key}={raw!r} (expected integer 1..256)",
                            uri,
                            kernel=name,
                            detail={"key": key, "value": raw},
                        )
                    )
                elif parsed > 256:
                    findings.append(
                        _make_finding(
                            "xe2/grf-limit",
                            f"kernel '{name}' has excessive {key}={parsed} (max 256 on Xe2)",
                            uri,
                            kernel=name,
                            detail={"key": key, "value": parsed},
                        )
                    )
                else:
                    grf_values.append(parsed)

    if not grf_values and not grf_invalid:
        for sec in sections:
            for key in GRF_MODE_KEYS:
                val = sec.get(key)
                if isinstance(val, str) and val.strip().lower() == "large":
                    grf_values.append(256)

    max_grf = max(grf_values) if grf_values else None

    # 2. Collect workgroup sizes and enforce grf == 256 -> wg <= 512
    wg_values: list[tuple[str, int]] = []
    for sec in sections:
        for key in WG_KEYS:
            if key in sec and sec[key] is not None:
                parsed_list = _parse_wg_sizes(sec[key])
                for wg in parsed_list:
                    if wg <= 0:
                        findings.append(
                            _make_finding(
                                "xe2/grf256-wg-limit",
                                f"kernel '{name}' has invalid {key}={sec[key]!r} (must be > 0)",
                                uri,
                                kernel=name,
                                detail={"key": key, "value": sec[key]},
                            )
                        )
                    else:
                        wg_values.append((key, wg))

    if max_grf == 256:
        for key, wg in wg_values:
            if wg > 512:
                findings.append(
                    _make_finding(
                        "xe2/grf256-wg-limit",
                        f"kernel '{name}' uses grf=256 with {key}={wg} (> 512 limit)",
                        uri,
                        kernel=name,
                        detail={"grf": 256, "key": key, "wg_size": wg, "max_allowed": 512},
                    )
                )

    # 3. Spill / scratch / private memory checks
    def _check_mem(keys: tuple[str, ...], rule_id: str, label: str, allow_set: frozenset[str]) -> None:
        for sec in sections:
            for key in keys:
                if key not in sec or sec[key] is None:
                    continue
                raw = sec[key]
                parsed = _as_nonneg_int(raw)
                if parsed is None:
                    findings.append(
                        _make_finding(
                            rule_id,
                            f"kernel '{name}' has invalid {key}={raw!r} (expected integer >= 0)",
                            uri,
                            kernel=name,
                            detail={"key": key, "value": raw},
                        )
                    )
                elif parsed != 0:
                    level, allowlisted = _allow_level(name, allow_set)
                    suffix = " (allowlisted)" if allowlisted else ""
                    findings.append(
                        _make_finding(
                            rule_id,
                            f"kernel '{name}' has non-zero {label}: {key}={parsed}{suffix}",
                            uri,
                            level=level,
                            kernel=name,
                            detail={"key": key, "value": parsed, "allowlisted": allowlisted},
                        )
                    )

    _check_mem(SPILL_KEYS, "xe2/spill-mem", "spill memory", allow_spill)
    _check_mem(SCRATCH_KEYS, "xe2/scratch-mem", "scratch memory", allow_scratch)
    _check_mem(PRIVATE_KEYS, "xe2/private-mem", "private memory", allow_private)

    # Check Intel .ze_info per_thread_memory_buffers[] entries
    ptmb = record.get("per_thread_memory_buffers")
    if isinstance(ptmb, list):
        for buf in ptmb:
            if not isinstance(buf, dict):
                continue
            btype = str(buf.get("type") or "").strip().lower()
            size_raw = buf.get("size")
            if size_raw is None:
                continue
            size = _as_nonneg_int(size_raw)
            if size is None or size < 0:
                if btype in ("scratch", "private"):
                    findings.append(
                        _make_finding(
                            "xe2/scratch-mem" if btype == "scratch" else "xe2/private-mem",
                            f"kernel '{name}' has invalid per_thread_memory_buffers {btype} size={size_raw!r}",
                            uri,
                            kernel=name,
                            detail={"buffer_type": btype, "size": size_raw},
                        )
                    )
                continue
            if size == 0:
                continue
            if btype == "scratch":
                level, allowlisted = _allow_level(name, allow_scratch)
                suffix = " (allowlisted)" if allowlisted else ""
                findings.append(
                    _make_finding(
                        "xe2/scratch-mem",
                        f"kernel '{name}' has non-zero per_thread_memory_buffers scratch size={size}{suffix}",
                        uri,
                        level=level,
                        kernel=name,
                        detail={"buffer_type": "scratch", "size": size, "allowlisted": allowlisted},
                    )
                )
            elif btype == "private":
                level, allowlisted = _allow_level(name, allow_private)
                suffix = " (allowlisted)" if allowlisted else ""
                findings.append(
                    _make_finding(
                        "xe2/private-mem",
                        f"kernel '{name}' has non-zero per_thread_memory_buffers private size={size}{suffix}",
                        uri,
                        level=level,
                        kernel=name,
                        detail={"buffer_type": "private", "size": size, "allowlisted": allowlisted},
                    )
                )

    return findings


def _audit_parsed_doc(
    doc: Any,
    uri: str,
    *,
    base_dir: Path | None = None,
    allow_spill_kernels: Iterable[str] = (),
    allow_scratch_kernels: Iterable[str] = (),
    allow_private_kernels: Iterable[str] = (),
    _visited: set[Path] | None = None,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    if isinstance(doc, list):
        for idx, item in enumerate(doc):
            if isinstance(item, dict):
                findings.extend(
                    audit_kernel_record(
                        item,
                        uri=uri,
                        default_name=f"kernel[{idx}]",
                        allow_spill_kernels=allow_spill_kernels,
                        allow_scratch_kernels=allow_scratch_kernels,
                        allow_private_kernels=allow_private_kernels,
                    )
                )
        return findings

    if not isinstance(doc, dict):
        return [_make_finding("xe2/parse-error", f"expected mapping or list in {uri}, got {type(doc).__name__}", uri)]

    handled_container = False

    kernels = doc.get("kernels")
    if isinstance(kernels, list):
        handled_container = True
        for idx, item in enumerate(kernels):
            if isinstance(item, dict):
                findings.extend(
                    audit_kernel_record(
                        item,
                        uri=uri,
                        default_name=f"kernel[{idx}]",
                        allow_spill_kernels=allow_spill_kernels,
                        allow_scratch_kernels=allow_scratch_kernels,
                        allow_private_kernels=allow_private_kernels,
                    )
                )
    elif isinstance(kernels, dict):
        handled_container = True
        for kname, kdata in kernels.items():
            if isinstance(kdata, dict):
                findings.extend(
                    audit_kernel_record(
                        kdata,
                        uri=uri,
                        default_name=str(kname),
                        allow_spill_kernels=allow_spill_kernels,
                        allow_scratch_kernels=allow_scratch_kernels,
                        allow_private_kernels=allow_private_kernels,
                    )
                )

    # Pack manifest references to child files
    if base_dir is not None:
        visited = _visited if _visited is not None else set()
        for ref_key in ("artifacts", "files", "ze_info", "spv", "spv_files", "reports"):
            refs = doc.get(ref_key)
            if isinstance(refs, str):
                refs = [refs]
            if not isinstance(refs, list):
                continue
            handled_container = True
            for ref in refs:
                ref_path_str = ref.get("path") if isinstance(ref, dict) else (ref if isinstance(ref, str) else None)
                if not ref_path_str:
                    continue
                target = (base_dir / ref_path_str).resolve()
                findings.extend(
                    _audit_file_internal(
                        target,
                        allow_spill_kernels=allow_spill_kernels,
                        allow_scratch_kernels=allow_scratch_kernels,
                        allow_private_kernels=allow_private_kernels,
                        _visited=visited,
                    )
                )

    if not handled_container:
        findings.extend(
            audit_kernel_record(
                doc,
                uri=uri,
                default_name=Path(uri).stem or "<unnamed>",
                allow_spill_kernels=allow_spill_kernels,
                allow_scratch_kernels=allow_scratch_kernels,
                allow_private_kernels=allow_private_kernels,
            )
        )
    return findings


def _parse_text_report(text: str, default_name: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = _KV_LINE_RE.match(s)
        if not m:
            continue
        key, raw_val = m.group(1).strip().lower(), m.group(2).strip()
        if key in ("kernel", "name"):
            if current:
                records.append(current)
            current = {"name": _parse_yaml_scalar(raw_val)}
            continue
        current[key] = _parse_yaml_scalar(raw_val)
    if current:
        current.setdefault("name", default_name)
        records.append(current)
    return records


def _audit_file_internal(
    path: Path,
    *,
    allow_spill_kernels: Iterable[str] = (),
    allow_scratch_kernels: Iterable[str] = (),
    allow_private_kernels: Iterable[str] = (),
    _visited: set[Path] | None = None,
) -> list[dict[str, Any]]:
    uri = _normalize_uri(path)
    if not path.exists():
        return [_make_finding("xe2/parse-error", f"input path does not exist: {uri}", uri)]

    visited = _visited if _visited is not None else set()
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    if resolved in visited:
        return []
    visited.add(resolved)

    suffix = path.suffix.lower()
    if suffix == ".spv":
        return audit_spv_file(path)

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [_make_finding("xe2/parse-error", f"failed to read text input: {exc}", uri)]

    if suffix == ".json":
        try:
            doc = json.loads(text)
        except json.JSONDecodeError as exc:
            return [_make_finding("xe2/parse-error", f"invalid JSON: {exc}", uri, line=exc.lineno)]
        return _audit_parsed_doc(
            doc,
            uri=uri,
            base_dir=path.parent,
            allow_spill_kernels=allow_spill_kernels,
            allow_scratch_kernels=allow_scratch_kernels,
            allow_private_kernels=allow_private_kernels,
            _visited=visited,
        )

    if suffix in (".ze_info", ".zeinfo", ".yaml", ".yml"):
        try:
            doc = parse_yaml_subset(text)
        except ValueError as exc:
            return [_make_finding("xe2/parse-error", f"invalid YAML/.ze_info: {exc}", uri)]
        return _audit_parsed_doc(
            doc,
            uri=uri,
            base_dir=path.parent,
            allow_spill_kernels=allow_spill_kernels,
            allow_scratch_kernels=allow_scratch_kernels,
            allow_private_kernels=allow_private_kernels,
            _visited=visited,
        )

    records = _parse_text_report(text, default_name=path.stem or "<unnamed>")
    return _audit_parsed_doc(
        records,
        uri=uri,
        base_dir=None,
        allow_spill_kernels=allow_spill_kernels,
        allow_scratch_kernels=allow_scratch_kernels,
        allow_private_kernels=allow_private_kernels,
        _visited=visited,
    )


def _discover_inputs(paths: Iterable[str | Path]) -> list[Path]:
    discovered: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if any(part in _SKIP_DIR_NAMES for part in child.parts):
                    continue
                if child.is_file() and child.suffix.lower() in (".ze_info", ".zeinfo", ".spv", ".json", ".yaml", ".yml"):
                    discovered.append(child)
        else:
            discovered.append(p)
    return discovered


def audit_paths(
    paths: Iterable[str | Path],
    *,
    allow_spill_kernels: Iterable[str] = (),
    allow_scratch_kernels: Iterable[str] = (),
    allow_private_kernels: Iterable[str] = (),
) -> dict[str, Any]:
    """Audit one or more files or directories and return a structured report dict."""
    inputs = _discover_inputs(paths)
    findings: list[dict[str, Any]] = []
    visited: set[Path] = set()
    for p in inputs:
        findings.extend(
            _audit_file_internal(
                p,
                allow_spill_kernels=allow_spill_kernels,
                allow_scratch_kernels=allow_scratch_kernels,
                allow_private_kernels=allow_private_kernels,
                _visited=visited,
            )
        )
    errors = sum(1 for f in findings if f.get("level") == "error")
    warnings = sum(1 for f in findings if f.get("level") == "warning")
    return {
        "schema": "b70.xe2_audit.v1",
        "tool": TOOL_NAME,
        "version": TOOL_VERSION,
        "ok": errors == 0,
        "status": "pass" if errors == 0 else "fail",
        "files_scanned": len(inputs),
        "error_count": errors,
        "warning_count": warnings,
        "findings": findings,
    }


def build_sarif(report: dict[str, Any]) -> dict[str, Any]:
    """Convert an audit report dict into a SARIF v2.1.0 document."""
    results: list[dict[str, Any]] = []
    used_rules: list[str] = []
    seen_rules: set[str] = set()
    for f in report.get("findings") or []:
        rid = str(f.get("rule_id") or "xe2/parse-error")
        if rid not in seen_rules and rid in RULES:
            used_rules.append(rid)
            seen_rules.add(rid)
        phys: dict[str, Any] = {"artifactLocation": {"uri": str(f.get("uri") or "unknown")}}
        if isinstance(f.get("line"), int) and f["line"] > 0:
            phys["region"] = {"startLine": f["line"]}
        results.append(
            {
                "ruleId": rid,
                "level": "warning" if f.get("level") == "warning" else "error",
                "message": {"text": str(f.get("message") or rid)},
                "locations": [{"physicalLocation": phys}],
            }
        )

    rule_defs = [RULES[rid] for rid in (used_rules or list(RULES.keys()))]
    return {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": TOOL_VERSION,
                        "rules": rule_defs,
                    }
                },
                "results": results,
            }
        ],
    }


def _load_allowlist(path: Path) -> tuple[set[str], set[str], set[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("allowlist must be a JSON object")
    spill = set(str(x) for x in data.get("allow_spill") or [])
    scratch = set(str(x) for x in data.get("allow_scratch") or [])
    private = set(str(x) for x in data.get("allow_private") or [])
    kernels = data.get("kernels")
    if isinstance(kernels, dict):
        for kname, cfg in kernels.items():
            if not isinstance(cfg, dict):
                continue
            if cfg.get("allow_spill"):
                spill.add(str(kname))
            if cfg.get("allow_scratch"):
                scratch.add(str(kname))
            if cfg.get("allow_private"):
                private.add(str(kname))
    return spill, scratch, private


# ---------------------------------------------------------------------------
# Built-in self-test
# ---------------------------------------------------------------------------

def _build_spv(instructions: Iterable[tuple[int, list[int]]], endian: str = "<") -> bytes:
    words = [SPIRV_MAGIC, 0x00010300, 0, 16, 0]
    for opcode, operands in instructions:
        wlen = 1 + len(operands)
        words.append((wlen << 16) | (opcode & 0xFFFF))
        words.extend(operands)
    return struct.pack(f"{endian}{len(words)}I", *words)


def run_self_test() -> tuple[bool, str]:
    checks: list[tuple[str, bool]] = []

    # 1. Clean grf=256, wg=512, 0 spill/scratch/private
    clean = {"name": "ok_k", "grf": 256, "wg_size": 512, "spill_mem_used": 0, "scratch_size": 0, "private_mem_size": 0}
    checks.append(("clean_grf256_wg512", audit_kernel_record(clean) == []))

    # 2. Bad grf=256, wg=1024
    bad_wg = {"name": "bad_wg", "grf_count": 256, "max_work_group_size": 1024}
    checks.append(("bad_grf256_wg1024", any(f["rule_id"] == "xe2/grf256-wg-limit" for f in audit_kernel_record(bad_wg))))

    # 3. Bad grf > 256
    bad_grf = {"name": "bad_grf", "num_grf": 512, "wg_size": 64}
    checks.append(("bad_grf512", any(f["rule_id"] == "xe2/grf-limit" for f in audit_kernel_record(bad_grf))))

    # 4. Bad spill / scratch / private
    bad_mem = {"name": "bad_mem", "spill_mem_used": 64, "scratch_size": 1024, "private_mem_size": 32}
    mem_rules = {f["rule_id"] for f in audit_kernel_record(bad_mem)}
    checks.append(("bad_mem_all", {"xe2/spill-mem", "xe2/scratch-mem", "xe2/private-mem"}.issubset(mem_rules)))

    # 5. SPIR-V LE & BE clean (Float32 only)
    spv_clean_le = _build_spv([(OP_CAPABILITY, [1]), (OP_TYPE_FLOAT, [2, 32])], "<")
    spv_clean_be = _build_spv([(OP_CAPABILITY, [1]), (OP_TYPE_FLOAT, [2, 32])], ">")
    checks.append(("spv_clean_le", audit_spv_bytes(spv_clean_le, "clean_le.spv") == []))
    checks.append(("spv_clean_be", audit_spv_bytes(spv_clean_be, "clean_be.spv") == []))

    # 6. SPIR-V Float64 capability & OpTypeFloat 64
    spv_cap_f64 = _build_spv([(OP_CAPABILITY, [CAPABILITY_FLOAT64])], "<")
    spv_type_f64 = _build_spv([(OP_TYPE_FLOAT, [3, 64])], ">")
    checks.append(("spv_cap_f64", any(f["rule_id"] == "xe2/spv-float64" for f in audit_spv_bytes(spv_cap_f64))))
    checks.append(("spv_type_f64", any(f["rule_id"] == "xe2/spv-float64" for f in audit_spv_bytes(spv_type_f64))))

    # 7. Corrupt / truncated SPIR-V
    checks.append(("spv_short", any(f["rule_id"] == "xe2/spv-invalid" for f in audit_spv_bytes(b"\x03\x02\x23\x07"))))
    bad_trunc = _build_spv([], "<") + struct.pack("<I", (3 << 16) | OP_TYPE_FLOAT)
    checks.append(("spv_trunc", any(f["rule_id"] == "xe2/spv-invalid" for f in audit_spv_bytes(bad_trunc))))

    # 8. .ze_info file round-trip + SARIF v2.1.0 shape
    with tempfile.TemporaryDirectory() as tmp:
        z_ok = Path(tmp) / "ok.ze_info"
        z_ok.write_text(
            "---\nversion: '1.74'\nkernels:\n  - name: ok\n    execution_env:\n      grf_count: 128\n      simd_size: 32\n...\n",
            encoding="utf-8",
        )
        z_bad = Path(tmp) / "bad.ze_info"
        z_bad.write_text(
            "---\nversion: '1.74'\nkernels:\n  - name: bad\n    execution_env:\n      grf_count: 256\n      spill_size: 128\n    per_thread_memory_buffers:\n      - type: scratch\n        size: 4096\n...\n",
            encoding="utf-8",
        )
        ok_rep = audit_paths([z_ok])
        bad_rep = audit_paths([z_bad])
        sarif = build_sarif(bad_rep)
        checks.append(("ze_info_ok", ok_rep["ok"] is True))
        checks.append(("ze_info_bad", bad_rep["ok"] is False and bad_rep["error_count"] == 2))
        checks.append((
            "sarif_v210",
            sarif.get("$schema") == SARIF_SCHEMA
            and sarif.get("version") == "2.1.0"
            and len(sarif.get("runs", [])) == 1
            and sarif["runs"][0]["tool"]["driver"]["name"] == TOOL_NAME
            and len(sarif["runs"][0]["results"]) == 2,
        ))

    failed = [name for name, passed in checks if not passed]
    if failed:
        return False, f"SELF_TEST_FAIL: failed checks: {', '.join(failed)}"
    return True, f"SELF_TEST_PASS: {len(checks)}/{len(checks)} checks passed"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audit Intel Xe2 kernel packs, .ze_info reports, and SPIR-V binaries.")
    p.add_argument("paths", nargs="*", help="Files or directories to audit (.ze_info, .spv, .json, .yaml, .txt)")
    p.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    p.add_argument("--sarif", metavar="PATH", help="Write SARIF v2.1.0 output to PATH (or '-' for stdout)")
    p.add_argument("--allowlist", type=Path, help="Optional JSON allowlist for spill/scratch/private findings")
    p.add_argument("--allow-spill", action="append", default=[], metavar="KERNEL", help="Allow spill for KERNEL (downgrade to warning)")
    p.add_argument("--allow-scratch", action="append", default=[], metavar="KERNEL", help="Allow scratch for KERNEL (downgrade to warning)")
    p.add_argument("--allow-private", action="append", default=[], metavar="KERNEL", help="Allow private mem for KERNEL (downgrade to warning)")
    p.add_argument("--self-test", action="store_true", help="Run built-in synthetic checks and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.self_test:
        ok, msg = run_self_test()
        stream = sys.stdout if ok else sys.stderr
        print(msg, file=stream)
        return 0 if ok else 2

    if not args.paths:
        print("ERROR: provide at least one input path (or --self-test)", file=sys.stderr)
        return 2

    allow_spill = set(args.allow_spill)
    allow_scratch = set(args.allow_scratch)
    allow_private = set(args.allow_private)
    if args.allowlist is not None:
        try:
            a_sp, a_sc, a_pr = _load_allowlist(args.allowlist)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"ERROR: invalid allowlist {args.allowlist}: {exc}", file=sys.stderr)
            return 2
        allow_spill |= a_sp
        allow_scratch |= a_sc
        allow_private |= a_pr

    report = audit_paths(
        args.paths,
        allow_spill_kernels=allow_spill,
        allow_scratch_kernels=allow_scratch,
        allow_private_kernels=allow_private,
    )

    if args.sarif is not None:
        sarif_text = json.dumps(build_sarif(report), indent=2) + "\n"
        if args.sarif == "-":
            sys.stdout.write(sarif_text)
        else:
            out_path = Path(args.sarif)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(sarif_text, encoding="utf-8", newline="\n")

    if args.json and args.sarif != "-":
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    elif args.sarif != "-":
        status = "PASS" if report["ok"] else "FAIL"
        print(
            f"audit_xe2_pack: {status} "
            f"(files={report['files_scanned']}, errors={report['error_count']}, warnings={report['warning_count']})"
        )
        for f in report["findings"]:
            lvl = f["level"].upper()
            print(f"  [{lvl}] {f['rule_id']} {f['uri']}: {f['message']}")

    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
