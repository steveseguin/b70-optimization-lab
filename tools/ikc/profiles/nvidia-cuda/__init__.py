# SPDX-License-Identifier: Apache-2.0
"""Offline ptxas -v and cuobjdump log spill and stack scanner (pure stdlib)."""
import re

_COMPILING_RE = re.compile(r"Compiling (?:entry )?function ['\"]([^'\"]+)['\"]")
_PROPS_RE = re.compile(r"Function properties for\s+(.+?)\s*$")
_CUOBJ_FUNC_RE = re.compile(r"(?:^|\s)Function\s+([^:\s]+):")
_SPILL_STORES_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s+bytes\s+spill\s+stores\b", re.I)
_SPILL_LOADS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s+bytes\s+spill\s+loads\b", re.I)
_STACK_FRAME_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s+bytes\s+stack\s+frame\b", re.I)
_LMEM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s+bytes\s+lmem\b", re.I)
_REGISTERS_RE = re.compile(r"\bUsed\s+(\d+(?:\.\d+)?)\s+registers?\b", re.I)
_CUOBJ_REG_RE = re.compile(r"\bREG:(\d+(?:\.\d+)?)\b")
_CUOBJ_STACK_RE = re.compile(r"\bSTACK:(\d+(?:\.\d+)?)\b")
_CUOBJ_LOCAL_RE = re.compile(r"\bLOCAL:(\d+(?:\.\d+)?)\b")
_ERROR_RE = re.compile(r"\b(?:ptxas|nvcc)\s+(?:fatal\s*:|error\b)|\bfatal\s+error\s*:", re.I)
_PTXAS_INFO_RE = re.compile(r"^\s*ptxas\s+info\s*:", re.I)

_PTXAS_FIELDS = ("registers", "stack_frame_bytes", "spill_stores_bytes", "spill_loads_bytes")
_CUOBJ_FIELDS = ("registers", "cuobj_stack", "cuobj_local")


def _unsupported(error=None):
    row = dict(status="unsupported",
               spill_bytes=dict(value=None, status="unsupported"))
    if error:
        row["error"] = error
    return 5, row


def _new_kernel(name, header=False, ptxas_info=False):
    return dict(name=name, registers=None, stack_frame_bytes=None,
                spill_stores_bytes=None, spill_loads_bytes=None,
                cuobj_stack=None, cuobj_local=None, cuobj=False,
                ptxas_spill=False, header=header, ptxas_info=ptxas_info)


def _has_metric(k):
    return any(k[f] is not None for f in _PTXAS_FIELDS + _CUOBJ_FIELDS)


def _parse_log(text):
    kernels = []
    current = None
    saw_error = False
    saw_lmem = False
    invalid = False
    for line in text.splitlines():
        if _ERROR_RE.search(line):
            saw_error = True
        lmem = list(_LMEM_RE.finditer(line))
        if any("." in m.group(1) for m in lmem):
            invalid = True
        elif any(int(m.group(1)) > 0 for m in lmem):
            saw_lmem = True
        info_line = bool(_PTXAS_INFO_RE.match(line))
        m = _COMPILING_RE.search(line)
        if m:
            current = _new_kernel(m.group(1), header=True, ptxas_info=info_line)
            kernels.append(current)
            continue
        m = _PROPS_RE.search(line)
        if m:
            name = m.group(1)
            if current is not None and not _has_metric(current) and (not current["header"] or current["name"] == name):
                current["name"] = name
                current["header"] = True
                current["ptxas_info"] = current["ptxas_info"] or info_line
            else:
                current = _new_kernel(name, header=True, ptxas_info=info_line)
                kernels.append(current)
            continue
        m = _CUOBJ_FUNC_RE.search(line)
        if m:
            current = _new_kernel(m.group(1), header=True)
            kernels.append(current)
            continue

        metrics = [list(regex.finditer(line)) for regex in (
            _SPILL_STORES_RE, _SPILL_LOADS_RE, _STACK_FRAME_RE, _REGISTERS_RE,
            _CUOBJ_REG_RE, _CUOBJ_STACK_RE, _CUOBJ_LOCAL_RE)]
        if not lmem and not any(metrics):
            continue
        # Reject non-integer metric values (e.g. "8.0 bytes spill stores") and same-line duplicates.
        if any("." in hit.group(1) for found in metrics for hit in found):
            invalid = True
            continue
        if any(len(found) > 1 for found in (lmem, *metrics)):
            invalid = True
        stores, loads, stack, regs, cu_reg, cu_stack, cu_local = (
            found[0] if found else None for found in metrics)
        if current is None:
            if not info_line and not (cu_reg or cu_stack or cu_local):
                if any(hit and int(hit.group(1)) > 0 for hit in (stores, loads)):
                    invalid = True
                continue
            current = _new_kernel("<unnamed>", header=False, ptxas_info=info_line)
            kernels.append(current)

        ptx_side = bool(stores or loads or stack or regs)
        cu_side = bool(cu_reg or cu_stack or cu_local)
        if (ptx_side and current["cuobj"]) or (cu_side and current["ptxas_spill"]) or (ptx_side and cu_side):
            invalid = True
        if ptx_side:
            current["ptxas_spill"] = True
        current["ptxas_info"] = current["ptxas_info"] or info_line

        for field, match in (("spill_stores_bytes", stores), ("spill_loads_bytes", loads),
                             ("stack_frame_bytes", stack), ("registers", regs),
                             ("cuobj_stack", cu_stack), ("cuobj_local", cu_local)):
            if match:
                if current[field] is not None:
                    invalid = True
                else:
                    current[field] = int(match.group(1))
        if cu_reg:
            if current["registers"] is not None:
                invalid = True
            else:
                current["registers"] = int(cu_reg.group(1))
        if cu_side:
            current["cuobj"] = True

    if saw_error:
        return "compiler_error"
    if saw_lmem:
        return "lmem"
    if invalid or not kernels:
        return None
    rows = []
    for k in kernels:
        if k["cuobj"] or k["cuobj_stack"] is not None or k["cuobj_local"] is not None:
            if k["registers"] is None or k["cuobj_stack"] is None or k["cuobj_local"] is None:
                return None
            stack_bytes = k["cuobj_stack"] + k["cuobj_local"]
            fmt = "cuobjdump"
            # cuobjdump -res-usage reports REG/STACK/LOCAL without separate
            # spill-load/store counters (unlike ptxas -v). Even STACK=0/LOCAL=0
            # is resource evidence, not an observed spill-byte counter; keep
            # spill metrics null/unsupported rather than fabricating 0.
            stores, loads, spill_sum = None, None, None
        else:
            if (not k["header"] and not k["ptxas_info"]) or any(k[f] is None for f in _PTXAS_FIELDS):
                return None
            stores, loads, stack_bytes = k["spill_stores_bytes"], k["spill_loads_bytes"], k["stack_frame_bytes"]
            spill_sum = stores + loads
            fmt = "ptxas"
        status = "fail" if (spill_sum or 0) else ("warn" if stack_bytes else "pass")
        row = dict(name=k["name"], format=fmt, registers=k["registers"],
                   spill_stores_bytes=stores, spill_loads_bytes=loads,
                   stack_frame_bytes=stack_bytes, spill_bytes=spill_sum,
                   status=status)
        if fmt == "cuobjdump":
            row["cuobj_stack_bytes"] = k["cuobj_stack"]
            row["cuobj_local_bytes"] = k["cuobj_local"]
        rows.append(row)
    return rows


def probe(blob, exit_code=None):
    """Inspect a ptxas -v or cuobjdump resource log. Never runs external tools."""
    if isinstance(exit_code, bool):
        return _unsupported("exit_code must be an integer or None, not bool")
    if exit_code is not None and exit_code != 0:
        return 1, dict(status="fail", spill_bytes=dict(value=None, status="unsupported"),
                       spills=0, scratch_warnings=0,
                       error=f"non-zero compiler exit code {exit_code}")
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        return _unsupported("log is not a byte buffer")
    blob = bytes(blob)
    if not blob or b"\x00" in blob or blob[:4] in (b"\x7fELF", b"\x03\x02\x23\x07", b"\x07\x23\x02\x03"):
        return _unsupported("input is empty, binary, or an ELF/SPIR-V image rather than a build log")
    try:
        text = blob.decode("utf-8", errors="strict").lstrip("\ufeff")
    except UnicodeDecodeError:
        return _unsupported("log is not valid UTF-8 text")
    parsed = _parse_log(text)
    if parsed == "compiler_error":
        return 1, dict(status="fail", spill_bytes=dict(value=None, status="unsupported"),
                       spills=0, scratch_warnings=0,
                       error="compiler error reported in build log")
    if parsed == "lmem":
        return 1, dict(status="fail", spill_bytes=dict(value=None, status="unsupported"),
                       spills=0, scratch_warnings=0,
                       error="non-zero lmem local memory usage reported in build log")
    if parsed is None:
        return _unsupported("log lacks complete ptxas/cuobjdump kernel resource records")
    rows = parsed
    bad = [r for r in rows if r["status"] == "fail"]
    warns = [r for r in rows if r["status"] == "warn"]
    code = 1 if bad else 0
    status = "fail" if bad else ("warn" if warns else "pass")
    if any(r["spill_bytes"] is None for r in rows):
        spill_bytes = dict(value=None, status="fail" if bad else "unsupported")
    else:
        spill_bytes = dict(value=sum(r["spill_bytes"] for r in rows),
                           status="fail" if bad else "pass")
    result = dict(status=status,
                  spill_bytes=spill_bytes,
                  stack_frame_bytes=sum(r["stack_frame_bytes"] for r in rows),
                  spills=len(bad), scratch_warnings=len(warns),
                  spill_kernels=bad, scratch_warning_kernels=warns,
                  kernels=rows, kernel_count=len(rows), violating_kernels=len(bad))
    if bad:
        result["error"] = "register spill usage detected"
    return code, result
