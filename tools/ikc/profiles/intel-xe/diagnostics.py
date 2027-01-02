# SPDX-License-Identifier: Apache-2.0
"""Compiler build log evidence (ocloc and icpx)."""
import re

_SPILL = (r"\b(?:spill\s+memory\s+used|spill(?:_mem(?:ory)?)?_size|spill_fill(?:_bytes)?|"
          r"spill_bytes|spill(?:s)?|spilled(?:\s+around)?)\b\s*[:=]?\s*")
OCLOC_SPILL_RES = [
    re.compile(_SPILL + r"(0x[0-9a-f]+|\d+)\b(?!\.\d)", re.I),
    re.compile(r"\b(\d+)\s+(?:bytes?\s+)?spills?\b", re.I),
]
_SCRATCH = (r"\b(?:(?:per_thread_)?scratch(?:_mem(?:ory)?)?_size|scratch_bytes|"
            r"scratch\s+(?:memory|space)\s+used|private(?:_mem(?:ory)?)?_size|"
            r"private_bytes)\b\s*[:=]?\s*")
OCLOC_SCRATCH_RES = [
    re.compile(_SCRATCH + r"(0x[0-9a-f]+|\d+)\b(?!\.\d)", re.I),
]
_KERNEL_NAME_RE = re.compile(
    r"\bkernel\s+(?:['\"`]?)([A-Za-z_][A-Za-z0-9_.<>-]*(?:::[A-Za-z0-9_.<>-]+)*)(?:['\"`]?)(?=\s*(?:[:(,]|\bspill|\bsimd|\bgrf|\bscratch|\bprivate|$))",
    re.I,
)
_SIMD_RE = re.compile(r"\bsimd(?:_size)?\s*[:=]?\s*(8|16|32)\b", re.I)
_GRF_RE = re.compile(
    r"\b(?:grf(?:_count)?\s*[:=]?\s*(\d+)|(\d+)\s*grfs?|allocated\s+(\d+)\s*regs?)\b",
    re.I,
)
_OCLLOC_BAD_RE = re.compile(
    r"\b(?:fatal(?:\s+error)?|error)\b\s*:|\bfatal\s+error\b|"
    r"\b[1-9]\d*\s+(?:bytes?\s+)?spills?\b|"
    + _SPILL + r"(?:-\d|true\b|false\b|0*[1-9]\d*\b|0x0*[1-9a-f][0-9a-f]*\b|"
               r"(?!0+\.0+\b)\d+\.\d+)|"
    r"^\s*(?:(?:note|warning):\s*)?spill\s+fill\s+buffer\b|"
    r"\b(?:spilled|spilling)\b(?!\s+(?:around\s+)?0(?![.\w]))", re.I)
_SUCCESS = re.compile(
    r"(?im)^\s*(?:(?:ocloc|icpx)[: ]+)?(?:build (?:succeeded|successful|ok)|"
    r"compilation successful|completed cleanly|(?:(?:ocloc|icpx)[_ ]?)?exit(?: code)?[:= ]+0)\b"
)
_FAILURE = re.compile(
    r"(?im)\b(?:build failed|compilation failed|"
    r"(?:ocloc|icpx|llvm-foreach)[^\n]*\bfailed\b|"
    r"(?:(?:ocloc|icpx)[_ ]?)?exit(?: code)?[:= ]+-?[1-9]\d*)\b"
)


def _parse_int(token):
    return int(token, 16 if token.lower().startswith("0x") else 10)


def parse_ocloc_log(text, source):
    hits = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for pat in OCLOC_SPILL_RES:
            for match in pat.finditer(line):
                size = _parse_int(match[1])
                hits.append(dict(source=source, line=lineno, bytes=size, kind="spill", text=line.strip()))
    return hits


def parse_compiler_log(text, source):
    """Extract spill diagnostics, scratch-memory warnings, and per-kernel GRF/SIMD lines from ocloc/icpx logs."""
    diagnostics = []
    kernels = {}
    kernel_order = []
    current_kernel = None

    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        km = _KERNEL_NAME_RE.search(stripped)
        if km:
            current_kernel = km.group(1)
        sm = _SIMD_RE.search(stripped)
        gm = _GRF_RE.search(stripped)
        simd_val = int(sm.group(1)) if sm else None
        grf_val = int(gm.group(1) or gm.group(2) or gm.group(3)) if gm else None

        line_spills = []
        for pat in OCLOC_SPILL_RES:
            for match in pat.finditer(stripped):
                size = _parse_int(match[1])
                line_spills.append(size)
                entry = dict(source=source, line=lineno, bytes=size, kind="spill", text=stripped)
                if km:
                    entry["kernel"] = km.group(1)
                if simd_val is not None:
                    entry["simd_size"] = simd_val
                if grf_val is not None:
                    entry["grf_count"] = grf_val
                diagnostics.append(entry)

        line_scratches = []
        for pat in OCLOC_SCRATCH_RES:
            for match in pat.finditer(stripped):
                size = _parse_int(match[1])
                line_scratches.append(size)
                if size > 0:
                    entry = dict(
                        source=source,
                        line=lineno,
                        bytes=0,
                        scratch_bytes=size,
                        kind="scratch",
                        text=stripped,
                    )
                    if km:
                        entry["kernel"] = km.group(1)
                    if simd_val is not None:
                        entry["simd_size"] = simd_val
                    if grf_val is not None:
                        entry["grf_count"] = grf_val
                    diagnostics.append(entry)

        kname = km.group(1) if km else (current_kernel if (line_spills or line_scratches or simd_val or grf_val) else None)
        if kname and (km or line_spills or line_scratches or simd_val is not None or grf_val is not None):
            if kname not in kernels:
                kernels[kname] = dict(
                    name=kname,
                    spill_bytes=0,
                    scratch_bytes=0,
                    line=lineno,
                )
                kernel_order.append(kname)
            rec = kernels[kname]
            if simd_val is not None:
                rec["simd_size"] = simd_val
            if grf_val is not None:
                rec["grf_count"] = grf_val
            if line_spills:
                rec["spill_bytes"] = max(rec["spill_bytes"], max(line_spills))
            if line_scratches:
                rec["scratch_bytes"] = max(rec["scratch_bytes"], max(line_scratches))

    return diagnostics, [kernels[name] for name in kernel_order]


def check_log(text, exit_code):
    if exit_code is not None and (type(exit_code) is not int or exit_code != 0):
        return "unsuccessful compiler exit"
    if _FAILURE.search(text) or any(_OCLLOC_BAD_RE.search(line) for line in text.splitlines()):
        return "compiler diagnostic"
    if exit_code is None and not _SUCCESS.search(text):
        return "need a successful build sentinel or --exit-code 0"
    return None
