# SPDX-License-Identifier: Apache-2.0
"""Offline Apple Metal compiler log and metadata scanner (pure stdlib).

Checks Metal compiler logs and JSON metadata offline for:
  - NUM001: fastMathEnabled=YES/true, mathMode=.fast, MTLMathModeFast
  - NUM004: CDNA3 fp8_e4m3fnuz dialect on Metal (OCP-only backend)
  - IKC006: non-zero threadgroup / register spills
  - IKC007: threadgroup memory > 32768 bytes (warning)
"""
import json
import re

DEFAULT_MAX_THREADGROUP_BYTES = 32768

_METAL_MARKER_RE = re.compile(
    r"\b(metal|metallib|threadgroup|MTLMathModeFast|fastMathEnabled|mathMode)\b",
    re.I,
)
_FASTMATH_RE = re.compile(
    r"\bfastMathEnabled\s*=\s*(?:YES|true)\b|\bmathMode\s*=\s*\.fast\b|\bMTLMathModeFast\b"
)
_FNUZ_RE = re.compile(r"\b(?:fp8_e4m3fnuz|e4m3fnuz|float8_e4m3fnuz)\b", re.I)
_TG_SPILL_NUM_RE = re.compile(
    r"(?:threadgroup(?:[\s_]+memory)?[\s_]+spill(?:ed|s)?(?:[\s_]+bytes)?\s*[:=]?\s*(\d+)|"
    r"(\d+)\s*(?:bytes?|B)\s+(?:of\s+)?threadgroup[\s_]+spill)",
    re.I,
)
_REG_SPILL_NUM_RE = re.compile(
    r"(?:(?:register[\s_]+spill(?:ed|s)?|spilled)\s*[:=]?\s*(\d+)\s*(?:bytes?|B)?|"
    r"(\d+)\s*(?:bytes?|B)\s+(?:of\s+)?(?:register[\s_]+)?spilled?)",
    re.I,
)
_TG_SPILL_TEXT_RE = re.compile(
    r"threadgroup\s+(?:memory\s+)?spilled\s+to\s+device|registers?\s+spilled",
    re.I,
)
_ZERO_SPILL_RE = re.compile(r"\b(?:no|0|zero)\b[^.\n]{0,20}\bspilled?\b", re.I)
_TG_SIZE_RE = re.compile(
    r"\bthreadgroup(?:_memory|_size|\s+memory|\s+size)\s*[:=]\s*(\d+)",
    re.I,
)
_COMMENT_RE = re.compile(r"^\s*(?:#|//|;)")


def _unsupported(error=None):
    row = dict(status="unsupported", spill_bytes=dict(value=None, status="unsupported"))
    if error:
        row["error"] = error
    return 5, row


def _scan_json(text, max_threadgroup_bytes):
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return _unsupported("top-level JSON must be an object")
    vendor = str(data.get("vendor") or data.get("device") or data.get("backend") or "").lower()
    if vendor not in ("metal", "msl", "apple", "apple_silicon") and not _METAL_MARKER_RE.search(text):
        return _unsupported("JSON does not identify an Apple Metal artifact")

    diagnostics = []
    spills = 0
    warnings = 0
    items = [data] + [k for k in (data.get("kernels") or []) if isinstance(k, dict)]
    for obj in items:
        opts = obj.get("compile_options") or obj.get("metal_flags") or obj.get("flags") or []
        opts_text = " ".join(opts) if isinstance(opts, list) else str(opts)
        if _FASTMATH_RE.search(opts_text):
            diagnostics.append(dict(kind="numerics", rule_id="NUM001", text="Metal fastMathEnabled / MTLMathModeFast forbidden"))
        for key in ("dtype", "weight_dtype", "weightDtypeTag", "kernel_dtype", "scale_dtype"):
            val = obj.get(key)
            if isinstance(val, str) and _FNUZ_RE.search(val) and not obj.get("allow_emulation"):
                diagnostics.append(dict(kind="numerics", rule_id="NUM004", text=f"Metal backend rejects CDNA3 dialect '{val}'"))
        for skey in ("threadgroup_spill_bytes", "threadgroup_spill", "register_spill_bytes", "spill_mem_size", "spill_bytes", "scratch_size"):
            val = obj.get(skey)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                spills += 1
                diagnostics.append(dict(kind="spill", rule_id="IKC006", bytes=val, text=f"{skey}={val}"))
        for bkey in ("threadgroup_bytes", "threadgroup_memory_bytes"):
            val = obj.get(bkey)
            if isinstance(val, int) and not isinstance(val, bool) and val > max_threadgroup_bytes:
                warnings += 1
                diagnostics.append(dict(kind="scratch", rule_id="IKC007", scratch_bytes=val, text=f"{bkey}={val} > {max_threadgroup_bytes}"))

    has_err = bool(spills or any(d["kind"] == "numerics" for d in diagnostics))
    status = "fail" if has_err else ("warn" if warnings else "pass")
    row = dict(status=status, spills=spills, scratch_warnings=warnings, diagnostics=diagnostics)
    if has_err:
        row["error"] = "Metal numerics or spill check failed"
    return int(has_err), row


def probe(blob, exit_code=None, max_threadgroup_bytes=DEFAULT_MAX_THREADGROUP_BYTES):
    """Scan an Apple Metal compiler log or metadata JSON offline."""
    if isinstance(exit_code, bool) or (exit_code is not None and type(exit_code) is not int):
        return _unsupported("exit_code must be an integer or None, not bool")
    if exit_code is not None and exit_code != 0:
        return 1, dict(
            status="fail",
            spill_bytes=dict(value=None, status="unsupported"),
            spills=0,
            scratch_warnings=0,
            error=f"non-zero compiler exit code {exit_code}",
        )
    if b"\0" in blob or blob[:4] in (b"\x03\x02\x23\x07", b"\x07\x23\x02\x03", b"\xca\xfe\xba\xbe", b"MTLB"):
        return _unsupported("binary artifact passed to apple-metal text scanner")
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError:
        return _unsupported("invalid UTF-8 in Apple Metal log")

    stripped = text.lstrip()
    if stripped.startswith("{"):
        res = _scan_json(text, max_threadgroup_bytes)
        if res is not None:
            return res

    if not _METAL_MARKER_RE.search(text):
        return _unsupported("input does not contain recognizable Apple Metal compiler markers")

    diagnostics = []
    spills = 0
    warnings = 0
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or _COMMENT_RE.match(line):
            continue
        if _FASTMATH_RE.search(line):
            diagnostics.append(dict(kind="numerics", rule_id="NUM001", line=lineno, text=line))
        if _FNUZ_RE.search(line):
            diagnostics.append(dict(kind="numerics", rule_id="NUM004", line=lineno, text=line))
        matched_num = False
        for m in _TG_SPILL_NUM_RE.finditer(line):
            matched_num = True
            val = int(m.group(1) or m.group(2))
            if val > 0:
                spills += 1
                diagnostics.append(dict(kind="spill", rule_id="IKC006", line=lineno, bytes=val, text=line))
        for m in _REG_SPILL_NUM_RE.finditer(line):
            val = int(m.group(1) or m.group(2))
            if val > 0 and "threadgroup" not in line.lower():
                spills += 1
                diagnostics.append(dict(kind="spill", rule_id="IKC006", line=lineno, bytes=val, text=line))
        if not matched_num and _TG_SPILL_TEXT_RE.search(line) and not _ZERO_SPILL_RE.search(line):
            spills += 1
            diagnostics.append(dict(kind="spill", rule_id="IKC006", line=lineno, bytes=1, text=line))
        for m in _TG_SIZE_RE.finditer(line):
            val = int(m.group(1))
            if val > max_threadgroup_bytes:
                warnings += 1
                diagnostics.append(dict(kind="scratch", rule_id="IKC007", line=lineno, scratch_bytes=val, text=line))

    has_err = bool(spills or any(d["kind"] == "numerics" for d in diagnostics))
    status = "fail" if has_err else ("warn" if warnings else "pass")
    row = dict(status=status, spills=spills, scratch_warnings=warnings, diagnostics=diagnostics)
    if has_err:
        row["error"] = "Metal numerics or spill check failed"
    return int(has_err), row


def probe_log(blob, exit_code=None):
    return probe(blob, exit_code=exit_code)
