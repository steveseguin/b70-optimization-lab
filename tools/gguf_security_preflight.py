#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Pure-Python stdlib-only GGUF security & Jinja chat-template AST preflight.

Usage:
    python -B tools/gguf_security_preflight.py <file.gguf> [--json] [--strict]

Exit codes:
    0  Clean (no blocking security findings)
    2  Security finding detected (or unreadable/malformed GGUF, or --strict with warnings)
"""
from __future__ import annotations

import argparse
import dataclasses
import io
import json
import os
import re
import struct
import sys
import unicodedata
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = frozenset({2, 3})
UINT64_MAX = (1 << 64) - 1

# GGUF metadata value type IDs (spec)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCT: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}
_UINT_TYPES = frozenset({GGUF_TYPE_UINT8, GGUF_TYPE_UINT16, GGUF_TYPE_UINT32, GGUF_TYPE_UINT64})
_INT_TYPES = _UINT_TYPES | frozenset({GGUF_TYPE_INT8, GGUF_TYPE_INT16, GGUF_TYPE_INT32, GGUF_TYPE_INT64})

# Canonical GGUF tensor types matching arcane/include/loaders/ggml_types.hpp.
# Runtime-only IDs (>= 1008) are intentionally excluded.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    42: ("Q2_0", 64, 18),
    43: ("MXFP8", 32, 33),
    142: ("PQ2_0", 128, 34),
    143: ("PTQ1_0", 128, 28),
}

# Reserved token IDs for Qwen3.5 / Qwen4 / MiniCPM-o chat framing
THINK_OPEN_TOKEN_ID = 248068
THINK_CLOSE_TOKEN_ID = 248069
CANONICAL_THINK_OPEN = "<think>"
CANONICAL_THINK_CLOSE = "</think>"

KNOWN_SPECIAL_TOKENS = frozenset({
    "<think>",
    "</think>",
    "<|im_start|>",
    "<|im_end|>",
    "<|tool_call|>",
    "</tool_call>",
    "<|tool_response|>",
    "</tool_response>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|begin_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<start_of_turn>",
    "<end_of_turn>",
    "<bos>",
    "<eos>",
    "<s>",
    "</s>",
})

# Unicode bidi override / Trojan Source characters
BIDI_ERROR_CHARS = frozenset(
    "\u202a\u202b\u202c\u202d\u202e"  # LRE, RLE, PDF, LRO, RLO
    "\u2066\u2067\u2068\u2069"        # LRI, RLI, FSI, PDI
    "\u061c"                          # ALM
)
BIDI_WARN_CHARS = frozenset("\u200e\u200f")  # LRM, RLM

_DANGEROUS_CTRL_RE = re.compile(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WINDOWS_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")
_UNC_PATH_RE = re.compile(r"^\\\\[^\\]+\\")
_URL_SCHEME_RE = re.compile(r"^(?:file|http|https|ftp|smb)://", re.IGNORECASE)
_PATH_KEY_RE = re.compile(
    r"(?:^|\.)(?:split\.(?:file|path|filename|no|prefix)|path|file|filename|filepath|shard|source_path|uri)$",
    re.IGNORECASE,
)

# Polyglot signatures checked on EOF overlays and large inter-tensor gaps
_POLYGLOT_MAGIC: tuple[tuple[bytes, str, str], ...] = (
    (b"PK\x03\x04", "EOF_OVERLAY_ZIP", "ZIP/PK archive header in trailing overlay"),
    (b"PK\x05\x06", "EOF_OVERLAY_ZIP", "ZIP end-of-central-directory in trailing overlay"),
    (b"PK\x01\x02", "EOF_OVERLAY_ZIP", "ZIP central directory header in trailing overlay"),
    (b"\x7fELF", "EOF_OVERLAY_ELF", "ELF binary header in trailing overlay"),
    (b"\xfe\xed\xfa\xce", "EOF_OVERLAY_MACHO", "Mach-O 32-bit header in trailing overlay"),
    (b"\xfe\xed\xfa\xcf", "EOF_OVERLAY_MACHO", "Mach-O 64-bit header in trailing overlay"),
    (b"\xcf\xfa\xed\xfe", "EOF_OVERLAY_MACHO", "Mach-O 64-bit LE header in trailing overlay"),
    (b"\xce\xfa\xed\xfe", "EOF_OVERLAY_MACHO", "Mach-O 32-bit LE header in trailing overlay"),
    (b"#!", "EOF_OVERLAY_SCRIPT", "Shebang script payload in trailing overlay"),
)
_SCRIPT_MARKERS_RE = re.compile(
    rb"(?:#!/|import\s+(?:os|sys|subprocess|socket|base64|pickle)|"
    rb"\b(?:eval|exec|__import__)\s*\(|powershell(?:\.exe)?\s|"
    rb"cmd\.exe\s+/c|bash\s+-c|<script[\s>]|curl\s+https?://|wget\s+https?://)",
    re.IGNORECASE,
)

# Jinja security policy tables
_DUNDER_RE = re.compile(r"^__[A-Za-z0-9_]+__$")
_FORBIDDEN_DUNDERS = frozenset({
    "__class__", "__mro__", "__subclasses__", "__globals__", "__builtins__",
    "__import__", "__init__", "__new__", "__call__", "__reduce__", "__reduce_ex__",
    "__getattribute__", "__getattr__", "__setattr__", "__delattr__", "__dict__",
    "__code__", "__closure__", "__func__", "__self__", "__bases__", "__base__",
    "__loader__", "__spec__", "__module__", "__init_subclass__", "__set_name__",
    "__prepare__", "__wrapped__", "__traceback__", "__frame__",
})
_FORBIDDEN_GLOBALS = frozenset({
    "cycler", "joiner", "lipsum", "config", "request", "session", "g",
    "url_for", "get_flashed_messages", "self",
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "http",
    "pathlib", "io", "open", "eval", "exec", "compile", "execfile",
    "__import__", "getattr", "setattr", "delattr", "hasattr", "globals",
    "locals", "vars", "dir", "type", "object", "memoryview", "breakpoint",
    "input", "importlib", "runpy", "builtins", "popen", "system",
})
_CODEC_MODULES = frozenset({
    "codecs", "base64", "pickle", "cpickle", "marshal", "ctypes", "cffi",
    "struct", "zlib", "bz2", "lzma", "binascii",
})
_ATTR_SELECTING_FILTERS = frozenset({
    "map", "selectattr", "rejectattr", "groupby", "sort", "unique", "min", "max",
})
_FILTER_ARG_FILTERS = frozenset({"map", "select", "reject", "apply"})
_FORBIDDEN_INTERNALS = frozenset({
    "mro",
    "gi_frame", "gi_code", "gi_yieldfrom",
    "cr_frame", "cr_code", "cr_origin",
    "ag_frame", "ag_code",
    "f_globals", "f_builtins", "f_locals", "f_code", "f_back",
    "tb_frame", "tb_next",
    "func_globals", "func_code", "func_closure", "func_defaults",
    "im_func", "im_self", "im_class",
})
_MATCHING_CLOSE: dict[str, str] = {"(": ")", "[": "]", "{": "}"}
_CLOSE_TO_OPEN: dict[str, str] = {v: k for k, v in _MATCHING_CLOSE.items()}
_RAW_END_RE = re.compile(r"\{%([-+]?)\s*endraw\s*(-?)%\}")
_ALLOWED_SCHEMA_RECURSIVE_MACROS = frozenset({
    "format_parameters",
    "format_argument",
})
_UNSAFE_BLOCK_KEYWORDS = frozenset({"include", "import", "from", "extends"})
_FORMAT_TRAVERSAL_RE = re.compile(r"\{[^{}]*(?:\.|\[|__)[^{}]*\}")
_SYSTEM_INJECTION_RE = re.compile(
    r"(?:<\|im_start\|>\s*system|<\|system\|>|<\|im_end\|>|<think>|</think>|<\|tool_call\|>|<\|endoftext\|>)",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class Limits:
    max_tensor_count: int = 1_000_000
    max_kv_count: int = 1_000_000
    max_string_bytes: int = 64 * 1024 * 1024
    max_key_bytes: int = 4096
    max_tensor_name_bytes: int = 4096
    max_array_count: int = 10_000_000
    max_array_depth: int = 8
    max_dims: int = 4
    max_tensor_elements: int = 1 << 50
    max_alignment: int = 1 << 20
    max_template_bytes: int = 256 * 1024
    max_template_tokens: int = 50_000
    max_range_iters: int = 10_000
    max_repeat_chars: int = 16_384
    max_loop_depth: int = 8
    max_token_str_bytes: int = 2048
    max_overlay_probe_bytes: int = 65_536
    max_stored_vocab_tokens: int = 500_000


@dataclasses.dataclass(frozen=True)
class Finding:
    severity: str  # "ERROR" or "WARN"
    code: str
    message: str
    detail: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }
        if self.detail:
            out["detail"] = self.detail
        return out


@dataclasses.dataclass
class PreflightReport:
    path: str
    ok: bool
    strict: bool
    version: int | None
    kv_count: int | None
    tensor_count: int | None
    alignment: int
    data_offset: int | None
    expected_data_end: int | None
    file_size: int
    findings: list[Finding]

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "ERROR")

    @property
    def warn_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "WARN")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "b70.gguf_security_preflight.v1",
            "path": self.path,
            "ok": self.ok,
            "strict": self.strict,
            "version": self.version,
            "kv_count": self.kv_count,
            "tensor_count": self.tensor_count,
            "alignment": self.alignment,
            "data_offset": self.data_offset,
            "expected_data_end": self.expected_data_end,
            "file_size": self.file_size,
            "error_count": self.error_count,
            "warn_count": self.warn_count,
            "findings": [f.to_dict() for f in self.findings],
        }


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _contains_path_traversal(text: str) -> bool:
    if text == ".." or text.startswith("../") or text.startswith("..\\"):
        return True
    if "/../" in text or "\\..\\" in text or text.endswith("/..") or text.endswith("\\.."):
        return True
    return False


def _scan_text_hygiene(
    text: str,
    context: str,
    findings: list[Finding],
    *,
    is_template: bool = False,
    is_path_key: bool = False,
) -> None:
    if "\x00" in text:
        findings.append(Finding(
            "ERROR",
            "NULL_BYTE_IN_TEMPLATE" if is_template else "NULL_BYTE_IN_METADATA",
            f"NUL byte detected in {context}",
            {"context": context},
        ))
    found_bidi_err = sorted({f"U+{ord(ch):04X}" for ch in text if ch in BIDI_ERROR_CHARS})
    if found_bidi_err:
        findings.append(Finding(
            "ERROR",
            "UNICODE_BIDI_OVERRIDE",
            f"Unicode bidi override (Trojan Source) characters in {context}: {', '.join(found_bidi_err)}",
            {"context": context, "codepoints": found_bidi_err},
        ))
    found_bidi_warn = sorted({f"U+{ord(ch):04X}" for ch in text if ch in BIDI_WARN_CHARS})
    if found_bidi_warn and (is_template or is_path_key):
        findings.append(Finding(
            "WARN",
            "UNICODE_BIDI_MARK",
            f"Unicode directional mark in {context}: {', '.join(found_bidi_warn)}",
            {"context": context, "codepoints": found_bidi_warn},
        ))
    if _DANGEROUS_CTRL_RE.search(text):
        findings.append(Finding(
            "ERROR",
            "CONTROL_CHAR_IN_METADATA",
            f"Unexpected control character in {context}",
            {"context": context},
        ))
    if _contains_path_traversal(text):
        findings.append(Finding(
            "ERROR",
            "PATH_TRAVERSAL",
            f"Path traversal sequence detected in {context}",
            {"context": context, "preview": text[:120]},
        ))
    elif is_path_key and (
        text.startswith("/")
        or _WINDOWS_ABS_RE.match(text)
        or _UNC_PATH_RE.match(text)
        or _URL_SCHEME_RE.match(text)
    ):
        findings.append(Finding(
            "ERROR",
            "PATH_TRAVERSAL",
            f"Absolute or URI path not allowed in {context}",
            {"context": context, "preview": text[:120]},
        ))


# ---------------------------------------------------------------------------
# Pure-Python Jinja template tokenizer, expression AST parser & analyzer
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class _Segment:
    kind: str  # "text", "expr", "block", "comment"
    value: str
    offset: int


@dataclasses.dataclass(frozen=True)
class _JTok:
    kind: str  # "NAME", "STR", "NUM", "OP", "PUNC", "EOF"
    value: Any
    pos: int


def _norm_nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _split_jinja_segments(template: str, findings: list[Finding], key: str) -> list[_Segment]:
    segments: list[_Segment] = []
    n = len(template)
    i = 0
    buf_start = 0

    while i < n:
        ch = template[i]
        if ch == "{" and i + 1 < n and template[i + 1] in ("{", "%", "#"):
            if i > buf_start:
                segments.append(_Segment("text", template[buf_start:i], buf_start))
            opener = template[i + 1]
            if opener == "#":
                # Jinja2 comments are flat, non-nesting, and never parse quotes/braces/backslashes.
                inner_start = i + 2
                if inner_start < n and template[inner_start] == "-":
                    inner_start += 1
                close_pos = template.find("#}", inner_start)
                if close_pos < 0:
                    findings.append(Finding(
                        "ERROR",
                        "JINJA_UNCLOSED_TAG",
                        f"Unclosed Jinja '#' tag in {key} at offset {i}",
                        {"key": key, "offset": i},
                    ))
                    segments.append(_Segment("comment", template[inner_start:], i))
                    return segments
                # Guard close_pos > inner_start so {#-#} consumes '-' as opening trim, not closing.
                trim_right = close_pos > inner_start and template[close_pos - 1] == "-"
                end = close_pos - 1 if trim_right else close_pos
                segments.append(_Segment("comment", template[inner_start:end], i))
                i = close_pos + 2
                buf_start = i
                continue

            kind, closer = ("expr", "}}") if opener == "{" else ("block", "%}")
            inner_start = i + 2
            if inner_start < n and template[inner_start] in ("-", "+"):
                inner_start += 1
            j = inner_start
            quote: str | None = None
            stack: list[str] = []
            closed = False
            content_end = n
            end_pos = n
            while j < n:
                cj = template[j]
                if quote is not None:
                    if cj == "\\":
                        j += 2
                        continue
                    if len(quote) == 3 and template.startswith(quote, j):
                        quote = None
                        j += 3
                        continue
                    if len(quote) == 1 and cj == quote:
                        quote = None
                        j += 1
                        continue
                    j += 1
                    continue
                if cj in ("'", '"'):
                    if template.startswith(cj * 3, j):
                        quote = cj * 3
                        j += 3
                    else:
                        quote = cj
                        j += 1
                    continue
                if not stack:
                    if cj == "-" and template.startswith(closer, j + 1):
                        content_end = j
                        end_pos = j + 3
                        closed = True
                        break
                    if template.startswith(closer, j):
                        content_end = j
                        end_pos = j + 2
                        closed = True
                        break
                if cj in _MATCHING_CLOSE:
                    stack.append(cj)
                    j += 1
                    continue
                if cj in _CLOSE_TO_OPEN:
                    expected_open = _CLOSE_TO_OPEN[cj]
                    if not stack:
                        findings.append(Finding(
                            "ERROR",
                            "JINJA_ERR_PARSE",
                            f"Unexpected closing {cj!r} inside {kind} tag in {key} at offset {j}",
                            {"key": key, "offset": j},
                        ))
                    elif stack[-1] != expected_open:
                        open_ch = stack.pop()
                        findings.append(Finding(
                            "ERROR",
                            "JINJA_ERR_PARSE",
                            f"Mismatched delimiter {cj!r} for open {open_ch!r} inside {kind} tag in {key} at offset {j}",
                            {"key": key, "offset": j},
                        ))
                    else:
                        stack.pop()
                    j += 1
                    continue
                j += 1
            if not closed:
                detail = ""
                if quote is not None:
                    detail = f" (unclosed {quote} string)"
                elif stack:
                    detail = f" (unclosed {stack[-1]!r})"
                findings.append(Finding(
                    "ERROR",
                    "JINJA_UNCLOSED_TAG",
                    f"Unclosed Jinja '{opener}' tag in {key} at offset {i}{detail}",
                    {"key": key, "offset": i},
                ))
                segments.append(_Segment(kind, template[inner_start:], i))
                return segments
            content = template[inner_start:content_end]
            segments.append(_Segment(kind, content, i))
            i = end_pos
            buf_start = i

            if kind == "block" and content.strip() == "raw":
                raw_match = _RAW_END_RE.search(template, i)
                if raw_match is None:
                    findings.append(Finding(
                        "ERROR",
                        "JINJA_UNCLOSED_TAG",
                        f"Unclosed Jinja raw block (missing {{% endraw %}}) in {key} at offset {i}",
                        {"key": key, "offset": i},
                    ))
                    if i < n:
                        segments.append(_Segment("raw", template[i:], i))
                    return segments
                if raw_match.start() > i:
                    segments.append(_Segment("raw", template[i:raw_match.start()], i))
                i = raw_match.end()
                buf_start = i
            continue
        i += 1
    if buf_start < n:
        segments.append(_Segment("text", template[buf_start:], buf_start))
    return segments


def _decode_jinja_string(raw: str) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    simple = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f", "a": "\a", "v": "\v", "\\": "\\", "'": "'", '"': '"'}
    while i < n:
        ch = raw[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            out.append("\\")
            break
        nxt = raw[i + 1]
        if nxt in simple:
            out.append(simple[nxt])
            i += 2
        elif nxt == "x" and i + 4 <= n:
            hex_part = raw[i + 2:i + 4]
            try:
                out.append(chr(int(hex_part, 16)))
                i += 4
            except ValueError:
                out.append("\\x")
                i += 2
        elif nxt == "u" and i + 6 <= n:
            hex_part = raw[i + 2:i + 6]
            try:
                out.append(chr(int(hex_part, 16)))
                i += 6
            except ValueError:
                out.append("\\u")
                i += 2
        elif nxt == "U" and i + 10 <= n:
            hex_part = raw[i + 2:i + 10]
            try:
                cp = int(hex_part, 16)
                out.append(chr(cp) if 0 <= cp <= 0x10FFFF else "\ufffd")
                i += 10
            except ValueError:
                out.append("\\U")
                i += 2
        elif nxt in "01234567":
            j = i + 1
            while j < n and j < i + 4 and raw[j] in "01234567":
                j += 1
            out.append(chr(int(raw[i + 1:j], 8) & 0xFF))
            i = j
        elif nxt == "\n":
            i += 2
        else:
            out.append(nxt)
            i += 2
    return "".join(out)


def _lex_jinja_expr(src: str, max_tokens: int) -> tuple[list[_JTok], bool]:
    toks: list[_JTok] = []
    n = len(src)
    i = 0
    truncated = False
    multi_ops = ("==", "!=", "<=", ">=", "//", "**", "and", "or", "not", "in", "is")
    delims = set("()[]{},.:=|~+-*/%<>")
    while i < n:
        if len(toks) >= max_tokens:
            truncated = True
            break
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch * 3 if src.startswith(ch * 3, i) else ch
            j = i + len(quote)
            raw_chars: list[str] = []
            while j < n:
                c = src[j]
                if c == "\\" and j + 1 < n:
                    raw_chars.append(src[j:j + 2])
                    j += 2
                    continue
                if src.startswith(quote, j):
                    j += len(quote)
                    break
                raw_chars.append(c)
                j += 1
            toks.append(_JTok("STR", _decode_jinja_string("".join(raw_chars)), i))
            i = j
            continue
        if ch.isdigit():
            j = i
            if ch == "0" and i + 1 < n and src[i + 1] in "xXbBoO":
                j = i + 2
                while j < n and (src[j].isalnum() or src[j] == "_"):
                    j += 1
                num_str = src[i:j].replace("_", "")
                try:
                    val: int | float = int(num_str, 0)
                except ValueError:
                    val = 0
            else:
                has_dot = False
                has_exp = False
                while j < n:
                    c = src[j]
                    if c.isdigit() or c == "_":
                        j += 1
                    elif c == "." and not has_dot and not has_exp and (j + 1 >= n or src[j + 1] != "."):
                        has_dot = True
                        j += 1
                    elif c in "eE" and not has_exp:
                        has_exp = True
                        j += 1
                        if j < n and src[j] in "+-":
                            j += 1
                    else:
                        break
                num_str = src[i:j].replace("_", "")
                try:
                    val = float(num_str) if (has_dot or has_exp) else int(num_str)
                except ValueError:
                    val = 0
            toks.append(_JTok("NUM", val, i))
            i = j
            continue
        norm_ch = _norm_nfkc(ch)
        if ch == "_" or ch.isalpha() or (len(norm_ch) == 1 and (norm_ch == "_" or norm_ch.isalpha())):
            j = i + 1
            while j < n:
                nc = src[j]
                norm_nc = _norm_nfkc(nc)
                if nc == "_" or nc.isalnum() or (norm_nc and all(p == "_" or p.isalnum() for p in norm_nc)):
                    j += 1
                else:
                    break
            word = _norm_nfkc(src[i:j])
            if word in ("and", "or", "not", "in", "is"):
                toks.append(_JTok("OP", word, i))
            else:
                toks.append(_JTok("NAME", word, i))
            i = j
            continue
        two = src[i:i + 2]
        if two in multi_ops:
            toks.append(_JTok("OP", two, i))
            i += 2
            continue
        if ch in delims:
            kind = "OP" if ch in "~+-*/%<>|." else "PUNC"
            if ch in ".|":
                kind = "PUNC"
            toks.append(_JTok(kind, ch, i))
            i += 1
            continue
        i += 1
    toks.append(_JTok("EOF", None, n))
    return toks, truncated


class _Node:
    pass


@dataclasses.dataclass
class _Const(_Node):
    value: Any


@dataclasses.dataclass
class _Name(_Node):
    name: str


@dataclasses.dataclass
class _Attr(_Node):
    obj: _Node
    attr: str


@dataclasses.dataclass
class _Subscript(_Node):
    obj: _Node
    key: _Node


@dataclasses.dataclass
class _Call(_Node):
    func: _Node
    args: list[_Node]
    kwargs: dict[str, _Node]


@dataclasses.dataclass
class _Filter(_Node):
    expr: _Node
    name: str
    args: list[_Node]
    kwargs: dict[str, _Node]


@dataclasses.dataclass
class _BinOp(_Node):
    op: str
    left: _Node
    right: _Node


@dataclasses.dataclass
class _UnaryOp(_Node):
    op: str
    operand: _Node


@dataclasses.dataclass
class _Seq(_Node):
    items: list[_Node]


@dataclasses.dataclass
class _Dict(_Node):
    items: list[tuple[_Node, _Node]]


@dataclasses.dataclass
class _Cond(_Node):
    body: _Node
    test: _Node
    orelse: _Node | None


class _JinjaExprParser:
    def __init__(self, tokens: list[_JTok], max_depth: int = 64) -> None:
        self.tokens = tokens
        self.pos = 0
        self.depth = 0
        self.max_depth = max_depth
        self.hit_limit = False

    def peek(self, off: int = 0) -> _JTok:
        idx = self.pos + off
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def eat(self) -> _JTok:
        tok = self.peek()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def match(self, kind: str, value: Any = None) -> bool:
        tok = self.peek()
        if tok.kind == kind and (value is None or tok.value == value):
            self.eat()
            return True
        return False

    def parse(self) -> _Node:
        node = self._parse_cond()
        return node

    def _enter(self) -> bool:
        self.depth += 1
        if self.depth > self.max_depth:
            self.hit_limit = True
            return False
        return True

    def _leave(self) -> None:
        self.depth -= 1

    def _parse_cond(self) -> _Node:
        node = self._parse_or()
        if self.peek().kind == "NAME" and self.peek().value == "if":
            self.eat()
            test = self._parse_or()
            orelse: _Node | None = None
            if self.peek().kind == "NAME" and self.peek().value == "else":
                self.eat()
                orelse = self._parse_cond()
            return _Cond(node, test, orelse)
        return node

    def _parse_or(self) -> _Node:
        node = self._parse_and()
        while self.match("OP", "or"):
            node = _BinOp("or", node, self._parse_and())
        return node

    def _parse_and(self) -> _Node:
        node = self._parse_not()
        while self.match("OP", "and"):
            node = _BinOp("and", node, self._parse_not())
        return node

    def _parse_not(self) -> _Node:
        if self.match("OP", "not"):
            if not self._enter():
                return _Const(None)
            try:
                return _UnaryOp("not", self._parse_not())
            finally:
                self._leave()
        return self._parse_cmp()

    def _parse_cmp(self) -> _Node:
        node = self._parse_concat()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value in ("==", "!=", "<", "<=", ">", ">=", "in", "is"):
                op = self.eat().value
                if op == "is" and self.match("OP", "not"):
                    op = "is not"
                node = _BinOp(op, node, self._parse_concat())
            elif tok.kind == "OP" and tok.value == "not" and self.peek(1).kind == "OP" and self.peek(1).value == "in":
                self.eat()
                self.eat()
                node = _BinOp("not in", node, self._parse_concat())
            else:
                break
        return node

    def _parse_concat(self) -> _Node:
        node = self._parse_add()
        while self.match("OP", "~"):
            node = _BinOp("~", node, self._parse_add())
        return node

    def _parse_add(self) -> _Node:
        node = self._parse_mul()
        while self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            op = self.eat().value
            node = _BinOp(op, node, self._parse_mul())
        return node

    def _parse_mul(self) -> _Node:
        node = self._parse_unary()
        while self.peek().kind == "OP" and self.peek().value in ("*", "/", "//", "%"):
            op = self.eat().value
            node = _BinOp(op, node, self._parse_unary())
        return node

    def _parse_unary(self) -> _Node:
        if self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            op = self.eat().value
            if not self._enter():
                return _Const(None)
            try:
                return _UnaryOp(op, self._parse_unary())
            finally:
                self._leave()
        return self._parse_pow()

    def _parse_pow(self) -> _Node:
        node = self._parse_postfix()
        if self.match("OP", "**"):
            if not self._enter():
                return _Const(None)
            try:
                node = _BinOp("**", node, self._parse_unary())
            finally:
                self._leave()
        return node

    def _parse_args(self) -> tuple[list[_Node], dict[str, _Node]]:
        args: list[_Node] = []
        kwargs: dict[str, _Node] = {}
        while self.peek().kind != "EOF" and not (self.peek().kind == "PUNC" and self.peek().value == ")"):
            if self.peek().kind == "NAME" and self.peek(1).kind == "PUNC" and self.peek(1).value == "=":
                k = self.eat().value
                self.eat()
                kwargs[k] = self._parse_cond()
            else:
                args.append(self._parse_cond())
            if not self.match("PUNC", ","):
                break
        self.match("PUNC", ")")
        return args, kwargs

    def _parse_postfix(self) -> _Node:
        node = self._parse_primary()
        while True:
            tok = self.peek()
            if tok.kind == "PUNC" and tok.value == ".":
                self.eat()
                nxt = self.peek()
                if nxt.kind == "NAME":
                    node = _Attr(node, self.eat().value)
                elif nxt.kind == "NUM":
                    node = _Subscript(node, _Const(self.eat().value))
                else:
                    break
            elif tok.kind == "PUNC" and tok.value == "[":
                self.eat()
                if self.match("PUNC", ":"):
                    if not (self.peek().kind == "PUNC" and self.peek().value == "]"):
                        idx = self._parse_cond()
                    else:
                        idx = _Const(None)
                else:
                    idx = self._parse_cond()
                # skip optional slice tail
                while self.peek().kind != "EOF" and not (self.peek().kind == "PUNC" and self.peek().value == "]"):
                    self.eat()
                self.match("PUNC", "]")
                node = _Subscript(node, idx)
            elif tok.kind == "PUNC" and tok.value == "(":
                self.eat()
                args, kwargs = self._parse_args()
                node = _Call(node, args, kwargs)
            elif tok.kind == "PUNC" and tok.value == "|":
                self.eat()
                fname = self.eat().value if self.peek().kind == "NAME" else ""
                args = []
                kwargs = {}
                if self.match("PUNC", "("):
                    args, kwargs = self._parse_args()
                node = _Filter(node, fname, args, kwargs)
            else:
                break
        return node

    def _parse_primary(self) -> _Node:
        if not self._enter():
            return _Const(None)
        try:
            tok = self.peek()
            if tok.kind == "STR" or tok.kind == "NUM":
                self.eat()
                return _Const(tok.value)
            if tok.kind == "NAME":
                self.eat()
                if tok.value in ("true", "True"):
                    return _Const(True)
                if tok.value in ("false", "False"):
                    return _Const(False)
                if tok.value in ("none", "None"):
                    return _Const(None)
                return _Name(tok.value)
            if tok.kind == "PUNC" and tok.value == "(":
                self.eat()
                items: list[_Node] = []
                while self.peek().kind != "EOF" and not (self.peek().kind == "PUNC" and self.peek().value == ")"):
                    items.append(self._parse_cond())
                    if not self.match("PUNC", ","):
                        break
                self.match("PUNC", ")")
                if len(items) == 1:
                    return items[0]
                return _Seq(items)
            if tok.kind == "PUNC" and tok.value == "[":
                self.eat()
                items = []
                while self.peek().kind != "EOF" and not (self.peek().kind == "PUNC" and self.peek().value == "]"):
                    items.append(self._parse_cond())
                    if not self.match("PUNC", ","):
                        break
                self.match("PUNC", "]")
                return _Seq(items)
            if tok.kind == "PUNC" and tok.value == "{":
                self.eat()
                pairs: list[tuple[_Node, _Node]] = []
                while self.peek().kind != "EOF" and not (self.peek().kind == "PUNC" and self.peek().value == "}"):
                    k = self._parse_cond()
                    if self.match("PUNC", ":"):
                        v = self._parse_cond()
                    else:
                        v = _Const(None)
                    pairs.append((k, v))
                    if not self.match("PUNC", ","):
                        break
                self.match("PUNC", "}")
                return _Dict(pairs)
            self.eat()
            return _Const(None)
        finally:
            self._leave()


_UNDEF = object()
_HUGE_INT = 10**18


def _fold_const(node: _Node, env: dict[str, Any]) -> Any:
    if isinstance(node, _Const):
        return node.value
    if isinstance(node, _Name):
        return env.get(node.name, _UNDEF)
    if isinstance(node, _Seq):
        vals = [_fold_const(x, env) for x in node.items]
        if any(v is _UNDEF for v in vals):
            return _UNDEF
        return tuple(vals)
    if isinstance(node, _UnaryOp):
        v = _fold_const(node.operand, env)
        if v is _UNDEF:
            return _UNDEF
        if node.op == "-" and isinstance(v, (int, float)):
            return -v
        if node.op == "+" and isinstance(v, (int, float)):
            return +v
        if node.op == "not":
            return not bool(v)
        return _UNDEF
    if isinstance(node, _BinOp):
        lv = _fold_const(node.left, env)
        rv = _fold_const(node.right, env)
        if lv is _UNDEF or rv is _UNDEF:
            return _UNDEF
        op = node.op
        if op == "~":
            s = f"{lv}{rv}"
            return s if len(s) <= 4096 else _UNDEF
        if op == "+":
            if isinstance(lv, str) and isinstance(rv, str):
                return (lv + rv) if len(lv) + len(rv) <= 4096 else _UNDEF
            if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
                return lv + rv
        if op == "-" and isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
            return lv - rv
        if op == "*":
            if isinstance(lv, str) and isinstance(rv, int):
                return lv * rv if 0 <= len(lv) * max(rv, 0) <= 4096 else _UNDEF
            if isinstance(rv, str) and isinstance(lv, int):
                return rv * lv if 0 <= len(rv) * max(lv, 0) <= 4096 else _UNDEF
            if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
                return lv * rv
        if op == "**" and isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
            if isinstance(lv, int) and isinstance(rv, int):
                if rv < 0:
                    return _UNDEF
                if rv == 0:
                    return 1
                if abs(lv) <= 1:
                    return lv ** rv
                if rv > 60 or (abs(lv) > 10 and rv > 18):
                    return _HUGE_INT
                val = lv ** rv
                return val if abs(val) < _HUGE_INT else _HUGE_INT
            return _UNDEF
        return _UNDEF
    if isinstance(node, _Filter):
        base = _fold_const(node.expr, env)
        if base is _UNDEF:
            return _UNDEF
        if node.name == "reverse" and isinstance(base, str):
            return base[::-1]
        if node.name == "lower" and isinstance(base, str):
            return base.lower()
        if node.name == "upper" and isinstance(base, str):
            return base.upper()
        if node.name == "join" and isinstance(base, (tuple, list)):
            sep = _fold_const(node.args[0], env) if node.args else ""
            if isinstance(sep, str) and all(isinstance(x, str) for x in base):
                joined = sep.join(base)
                return joined if len(joined) <= 4096 else _UNDEF
        if node.name == "replace" and isinstance(base, str) and len(node.args) >= 2:
            old = _fold_const(node.args[0], env)
            new = _fold_const(node.args[1], env)
            if isinstance(old, str) and isinstance(new, str):
                replaced = base.replace(old, new)
                return replaced if len(replaced) <= 4096 else _UNDEF
        return _UNDEF
    if isinstance(node, _Call) and isinstance(node.func, _Attr):
        base = _fold_const(node.func.obj, env)
        if isinstance(base, str):
            if node.func.attr == "join" and len(node.args) == 1:
                seq = _fold_const(node.args[0], env)
                if isinstance(seq, (tuple, list)) and all(isinstance(x, str) for x in seq):
                    return base.join(seq)
            if node.func.attr == "replace" and len(node.args) >= 2:
                old = _fold_const(node.args[0], env)
                new = _fold_const(node.args[1], env)
                if isinstance(old, str) and isinstance(new, str):
                    return base.replace(old, new)
            if node.func.attr == "lower" and not node.args:
                return base.lower()
            if node.func.attr == "upper" and not node.args:
                return base.upper()
    if isinstance(node, _Call) and isinstance(node.func, _Name) and node.func.name == "chr" and len(node.args) == 1:
        cp = _fold_const(node.args[0], env)
        if isinstance(cp, int) and 0 <= cp <= 0x10FFFF:
            return chr(cp)
    return _UNDEF


def _is_dangerous_dunder_name(name: str) -> bool:
    norm = _norm_nfkc(name)
    return (
        norm in _FORBIDDEN_DUNDERS
        or norm.startswith("_TemplateReference__")
        or bool(_DUNDER_RE.match(norm))
    )


def _is_dangerous_attr_name(name: str, *, allow_mro: bool = False) -> bool:
    norm = _norm_nfkc(name)
    if _is_dangerous_dunder_name(norm):
        return True
    if norm in _FORBIDDEN_INTERNALS and not (allow_mro and norm == "mro"):
        return True
    return False


def _is_dangerous_name_value(val: Any) -> bool:
    return isinstance(val, str) and _is_dangerous_dunder_name(val)


def _is_dangerous_attr_value(val: Any) -> bool:
    return isinstance(val, str) and _is_dangerous_attr_name(val)


def _detect_macro_recursion(call_graph: dict[str, set[str]]) -> list[str]:
    cycles: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(m: str) -> None:
        visiting.add(m)
        for tgt in call_graph.get(m, ()):
            if tgt in visiting:
                cycles.append(f"{m}->{tgt}")
            elif tgt in call_graph and tgt not in visited:
                dfs(tgt)
        visiting.remove(m)
        visited.add(m)

    for macro_name in call_graph:
        if macro_name not in visited:
            dfs(macro_name)
    return cycles


def analyze_jinja_template(
    template: str,
    *,
    key: str = "tokenizer.chat_template",
    limits: Limits | None = None,
) -> list[Finding]:
    """Statically analyze a Jinja chat template using a real tokenizer & AST walker."""
    lim = limits or Limits()
    findings: list[Finding] = []
    _scan_text_hygiene(template, key, findings, is_template=True)

    encoded_len = len(template.encode("utf-8", errors="replace"))
    if encoded_len > lim.max_template_bytes:
        findings.append(Finding(
            "ERROR",
            "JINJA_TEMPLATE_TOO_LARGE",
            f"{key} exceeds max template size ({encoded_len} > {lim.max_template_bytes} bytes)",
            {"key": key, "bytes": encoded_len},
        ))
        return findings

    segments = _split_jinja_segments(template, findings, key)
    env: dict[str, Any] = {}
    macro_stack: list[str] = []
    macro_calls: dict[str, set[str]] = {}
    macro_unguarded_self_calls: set[str] = set()
    # Stack of (bound_loop_vars, is_data_iterable) for the current macro scope.
    macro_loop_stack: list[tuple[set[str], bool]] = []
    loop_depth = 0
    total_tokens = 0
    seen_codes: set[tuple[str, str]] = set()

    def _root_name(expr_node: _Node) -> str | None:
        cur: _Node = expr_node
        while True:
            if isinstance(cur, _Name):
                return cur.name
            if isinstance(cur, (_Subscript, _Attr)):
                cur = cur.obj
            else:
                return None

    def _is_data_iterable(iter_node: _Node) -> bool:
        if isinstance(iter_node, (_Seq, _Dict, _Const)):
            return False
        if isinstance(iter_node, _Call) and isinstance(iter_node.func, _Name) and iter_node.func.name == "range":
            return False
        return True

    def add(severity: str, code: str, msg: str, **detail: Any) -> None:
        sig = (code, msg)
        if sig in seen_codes:
            return
        seen_codes.add(sig)
        d = {"key": key}
        d.update(detail)
        findings.append(Finding(severity, code, msg, d))

    def walk(
        node: _Node,
        *,
        in_set_target: str | None = None,
        in_default_context: bool = False,
        is_call_callee: bool = False,
    ) -> None:
        if isinstance(node, _Const):
            if isinstance(node.value, str):
                if _is_dangerous_name_value(node.value):
                    # Flag explicit dunder string literals used in expressions (e.g. concatenated/escaped payloads)
                    add("ERROR", "JINJA_DUNDER_ACCESS", f"Forbidden dunder literal '{node.value}' in {key}", value=node.value)
                if in_default_context and _SYSTEM_INJECTION_RE.search(node.value):
                    add(
                        "ERROR",
                        "TEMPLATE_PROMPT_INJECTION",
                        f"Special control token injected inside default/fallback string in {key}",
                        preview=node.value[:120],
                    )
            return

        if isinstance(node, _Name):
            norm_name = _norm_nfkc(node.name)
            if macro_stack:
                cur_macro = macro_stack[-1]
                macro_calls[cur_macro].add(norm_name)
                if norm_name == cur_macro and not is_call_callee:
                    macro_unguarded_self_calls.add(cur_macro)
            if norm_name in _FORBIDDEN_GLOBALS:
                add("ERROR", "JINJA_FORBIDDEN_GLOBAL", f"Forbidden global '{norm_name}' referenced in {key}", name=norm_name)
            elif norm_name.lower() in _CODEC_MODULES:
                add("ERROR", "JINJA_DANGEROUS_CODEC", f"Forbidden encoder/codec module '{norm_name}' referenced in {key}", name=norm_name)
            elif _is_dangerous_attr_name(norm_name, allow_mro=True):
                add("ERROR", "JINJA_DUNDER_ACCESS", f"Forbidden dunder identifier '{norm_name}' in {key}", name=norm_name)
            return

        if isinstance(node, _Attr):
            norm_attr = _norm_nfkc(node.attr)
            if _is_dangerous_attr_name(norm_attr):
                add("ERROR", "JINJA_DUNDER_ACCESS", f"Forbidden dunder attribute '.{norm_attr}' in {key}", attr=norm_attr)
            if isinstance(node.obj, _Name) and _norm_nfkc(node.obj.name) == "namespace" and norm_attr.startswith("_"):
                add("ERROR", "JINJA_FORBIDDEN_GLOBAL", f"Forbidden attribute access on namespace: '.{norm_attr}' in {key}", attr=norm_attr)
            if norm_attr in ("format", "format_map"):
                base_val = _fold_const(node.obj, env)
                if isinstance(base_val, str) and _FORMAT_TRAVERSAL_RE.search(base_val):
                    add("ERROR", "JINJA_FORMAT_ABUSE", f"Format-string attribute traversal via '.{norm_attr}()' in {key}", attr=norm_attr)
                elif base_val is _UNDEF:
                    add("WARN", "JINJA_FORMAT_ABUSE", f"Dynamic '.{norm_attr}()' call in {key}", attr=norm_attr)
            walk(node.obj, in_default_context=in_default_context)
            return

        if isinstance(node, _Subscript):
            key_val = _fold_const(node.key, env)
            norm_key = _norm_nfkc(key_val) if isinstance(key_val, str) else key_val
            if _is_dangerous_attr_value(norm_key):
                add("ERROR", "JINJA_DUNDER_ACCESS", f"Forbidden dunder subscript ['{norm_key}'] in {key}", attr=norm_key)
            elif isinstance(norm_key, str) and norm_key in _FORBIDDEN_GLOBALS and (
                (isinstance(node.obj, _Attr) and (
                    _is_dangerous_attr_name(node.obj.attr) or _norm_nfkc(node.obj.attr) in ("globals", "builtins", "__dict__")
                ))
                or (isinstance(node.obj, _Name) and _norm_nfkc(node.obj.name) in _FORBIDDEN_GLOBALS)
            ):
                add("ERROR", "JINJA_FORBIDDEN_GLOBAL", f"Forbidden global key subscript ['{norm_key}'] in {key}", name=norm_key)
            walk(node.obj, in_default_context=in_default_context)
            walk(node.key, in_default_context=in_default_context)
            return

        if isinstance(node, _Filter):
            fname = _norm_nfkc(node.name)
            if fname == "attr":
                attr_arg = _fold_const(node.args[0], env) if node.args else _UNDEF
                norm_arg = _norm_nfkc(attr_arg) if isinstance(attr_arg, str) else attr_arg
                if _is_dangerous_attr_value(norm_arg):
                    add("ERROR", "JINJA_ATTR_FILTER", f"Forbidden '|attr({norm_arg!r})' dunder access in {key}", attr=norm_arg)
                elif norm_arg is _UNDEF:
                    add("ERROR", "JINJA_ATTR_FILTER", f"Dynamic '|attr(...)' filter call in {key}")
                elif isinstance(norm_arg, str) and norm_arg.startswith("_"):
                    add("ERROR", "JINJA_ATTR_FILTER", f"Private attribute '|attr({norm_arg!r})' in {key}", attr=norm_arg)
                else:
                    add("WARN", "JINJA_ATTR_FILTER", f"Use of '|attr({norm_arg!r})' filter in {key}", attr=norm_arg)
            elif fname in _ATTR_SELECTING_FILTERS or fname in _FILTER_ARG_FILTERS:
                if fname in _FILTER_ARG_FILTERS and node.args:
                    first_arg = _fold_const(node.args[0], env)
                    norm_first = _norm_nfkc(first_arg) if isinstance(first_arg, str) else None
                    if norm_first == "attr":
                        target_arg = _fold_const(node.args[1], env) if len(node.args) >= 2 else _UNDEF
                        norm_target = _norm_nfkc(target_arg) if isinstance(target_arg, str) else target_arg
                        if _is_dangerous_attr_value(norm_target):
                            add("ERROR", "JINJA_DUNDER_ACCESS", f"Forbidden '|{fname}('attr', {norm_target!r})' in {key}", filter=fname, attr=norm_target)
                        elif norm_target is _UNDEF:
                            add("ERROR", "JINJA_ATTR_FILTER", f"Dynamic '|{fname}('attr', ...)' in {key}", filter=fname)
                        elif isinstance(norm_target, str) and norm_target.startswith("_"):
                            add("ERROR", "JINJA_DUNDER_ACCESS", f"Private '|{fname}('attr', {norm_target!r})' in {key}", filter=fname, attr=norm_target)
                        else:
                            add("WARN", "JINJA_ATTR_FILTER", f"Use of '|{fname}('attr', {norm_target!r})' in {key}", filter=fname, attr=norm_target)
                    elif norm_first is not None and (norm_first in ("eval", "exec", "format") or norm_first.lower() in _CODEC_MODULES):
                        add("ERROR", "JINJA_DANGEROUS_CODEC", f"Forbidden dynamic filter '{norm_first}' passed to '|{fname}' in {key}", filter=fname, name=norm_first)
                attr_node = node.kwargs.get("attribute")
                if attr_node is not None:
                    attr_val = _fold_const(attr_node, env)
                    norm_val = _norm_nfkc(attr_val) if isinstance(attr_val, str) else attr_val
                    if _is_dangerous_attr_value(norm_val):
                        add("ERROR", "JINJA_DUNDER_ACCESS", f"Forbidden '|{fname}(attribute={norm_val!r})' in {key}", filter=fname, attr=norm_val)
                    elif norm_val is _UNDEF:
                        add("ERROR", "JINJA_ATTR_FILTER", f"Dynamic '|{fname}(attribute=...)' in {key}", filter=fname)
                    elif isinstance(norm_val, str) and norm_val.startswith("_"):
                        add("ERROR", "JINJA_DUNDER_ACCESS", f"Private '|{fname}(attribute={norm_val!r})' in {key}", filter=fname, attr=norm_val)
            elif fname == "format":
                fmt_val = _fold_const(node.expr, env)
                if isinstance(fmt_val, str) and _FORMAT_TRAVERSAL_RE.search(fmt_val):
                    add("ERROR", "JINJA_FORMAT_ABUSE", f"Format-string attribute traversal via '|format' in {key}")
            if fname in ("eval", "exec") or fname.lower() in _CODEC_MODULES:
                add("ERROR", "JINJA_DANGEROUS_CODEC", f"Forbidden filter '|{fname}' in {key}", filter=fname)
            child_default = in_default_context or fname in ("default", "d")
            walk(node.expr, in_default_context=in_default_context)
            for a in node.args:
                walk(a, in_default_context=child_default)
            for v in node.kwargs.values():
                walk(v, in_default_context=child_default)
            return

        if isinstance(node, _Call):
            if isinstance(node.func, _Name):
                fn = node.func.name
                if macro_stack:
                    cur_macro = macro_stack[-1]
                    macro_calls[cur_macro].add(fn)
                    if fn == cur_macro:
                        data_loop_vars: set[str] = set()
                        for lvars, is_data in macro_loop_stack:
                            if is_data:
                                data_loop_vars.update(lvars)
                        first_root = _root_name(node.args[0]) if node.args else None
                        guarded = (
                            cur_macro in _ALLOWED_SCHEMA_RECURSIVE_MACROS
                            and bool(data_loop_vars)
                            and first_root is not None
                            and first_root in data_loop_vars
                        )
                        if not guarded:
                            macro_unguarded_self_calls.add(cur_macro)
                if fn == "range":
                    vals = [_fold_const(a, env) for a in node.args]
                    if vals and all(isinstance(v, int) for v in vals):
                        if len(vals) == 1:
                            start, stop, step = 0, vals[0], 1
                        elif len(vals) == 2:
                            start, stop, step = vals[0], vals[1], 1
                        else:
                            start, stop, step = vals[0], vals[1], vals[2] if vals[2] != 0 else 1
                        span = max(0, (stop - start + (step - 1 if step > 0 else step + 1)) // step) if step != 0 else _HUGE_INT
                        if span > lim.max_range_iters:
                            add(
                                "ERROR",
                                "JINJA_DOS_LOOP",
                                f"range() iteration bomb ({span} > {lim.max_range_iters}) in {key}",
                                iterations=min(span, _HUGE_INT),
                            )
                elif fn in ("eval", "exec", "compile", "open", "__import__"):
                    add("ERROR", "JINJA_FORBIDDEN_GLOBAL", f"Forbidden call '{fn}()' in {key}", name=fn)
                elif fn.lower() in _CODEC_MODULES:
                    add("ERROR", "JINJA_DANGEROUS_CODEC", f"Forbidden encoder/codec call '{fn}()' in {key}", name=fn)
                elif fn == "format" or fn == "format_map":
                    add("ERROR", "JINJA_FORMAT_ABUSE", f"Forbidden call '{fn}()' in {key}", name=fn)
            if isinstance(node.func, _Attr) and node.func.attr in ("format", "format_map"):
                base_val = _fold_const(node.func.obj, env)
                if isinstance(base_val, str) and _FORMAT_TRAVERSAL_RE.search(base_val):
                    add("ERROR", "JINJA_FORMAT_ABUSE", f"Format-string attribute traversal in {key}")
            if isinstance(node.func, _Attr) and node.func.attr == "decode":
                for a in node.args:
                    enc = _fold_const(a, env)
                    if isinstance(enc, str) and enc.lower() in ("base64", "rot_13", "rot13", "hex", "zlib", "raw_unicode_escape", "unicode_escape"):
                        add("ERROR", "JINJA_DANGEROUS_CODEC", f"Suspicious codec decode('{enc}') in {key}", codec=enc)
            walk(node.func, in_default_context=in_default_context, is_call_callee=True)
            for a in node.args:
                walk(a, in_default_context=in_default_context)
            for v in node.kwargs.values():
                walk(v, in_default_context=in_default_context)
            return

        if isinstance(node, _BinOp):
            if node.op == "*":
                lv = _fold_const(node.left, env)
                rv = _fold_const(node.right, env)
                if isinstance(lv, (str, tuple, list)) and isinstance(rv, int) and len(lv) * max(rv, 0) > lim.max_repeat_chars:
                    add("ERROR", "JINJA_DOS_ALLOC", f"Sequence repetition DoS ({len(lv) * rv} chars) in {key}")
                elif isinstance(rv, (str, tuple, list)) and isinstance(lv, int) and len(rv) * max(lv, 0) > lim.max_repeat_chars:
                    add("ERROR", "JINJA_DOS_ALLOC", f"Sequence repetition DoS ({len(rv) * lv} chars) in {key}")
            elif node.op == "~":
                folded = _fold_const(node, env)
                norm_folded = _norm_nfkc(folded) if isinstance(folded, str) else folded
                if _is_dangerous_name_value(norm_folded):
                    add("ERROR", "JINJA_DUNDER_ACCESS", f"Obfuscated dunder via string concat '{norm_folded}' in {key}", value=norm_folded)
                elif isinstance(norm_folded, str) and (norm_folded in _FORBIDDEN_GLOBALS or norm_folded.lower() in _CODEC_MODULES):
                    add("ERROR", "JINJA_FORBIDDEN_GLOBAL", f"Obfuscated forbidden symbol via concat '{norm_folded}' in {key}", name=norm_folded)
            elif node.op == "+":
                folded = _fold_const(node, env)
                norm_folded = _norm_nfkc(folded) if isinstance(folded, str) else folded
                if _is_dangerous_name_value(norm_folded):
                    add("ERROR", "JINJA_DUNDER_ACCESS", f"Obfuscated dunder via string concat '{norm_folded}' in {key}", value=norm_folded)
            walk(node.left, in_default_context=in_default_context)
            walk(node.right, in_default_context=in_default_context)
            return

        if isinstance(node, _UnaryOp):
            walk(node.operand, in_default_context=in_default_context)
            return

        if isinstance(node, _Seq):
            for x in node.items:
                walk(x, in_default_context=in_default_context)
            return

        if isinstance(node, _Dict):
            for k, v in node.items:
                walk(k, in_default_context=in_default_context)
                walk(v, in_default_context=in_default_context)
            return

        if isinstance(node, _Cond):
            walk(node.body, in_default_context=in_default_context)
            walk(node.test, in_default_context=in_default_context)
            if node.orelse is not None:
                walk(node.orelse, in_default_context=in_default_context)
            return

    def parse_and_walk(expr_src: str, *, in_default_context: bool = False) -> _Node | None:
        nonlocal total_tokens
        toks, trunc = _lex_jinja_expr(expr_src, max(1, lim.max_template_tokens - total_tokens))
        total_tokens += len(toks)
        if trunc or total_tokens > lim.max_template_tokens:
            add("ERROR", "JINJA_DOS_COMPLEXITY", f"{key} exceeds max Jinja token budget ({lim.max_template_tokens})")
            return None
        parser = _JinjaExprParser(toks)
        ast_node = parser.parse()
        if parser.hit_limit:
            add("ERROR", "JINJA_DOS_COMPLEXITY", f"{key} exceeds max expression nesting depth")
        walk(ast_node, in_default_context=in_default_context)
        return ast_node

    for seg in segments:
        if seg.kind == "expr":
            parse_and_walk(seg.value)
        elif seg.kind == "block":
            stripped = seg.value.strip()
            if not stripped:
                continue
            parts = stripped.split(None, 1)
            kw = _norm_nfkc(parts[0])
            rest = parts[1] if len(parts) > 1 else ""

            if kw in _UNSAFE_BLOCK_KEYWORDS:
                add("ERROR", "JINJA_UNSAFE_BLOCK", f"Unsafe Jinja directive '{{% {kw} ... %}}' in {key}", directive=kw)
                continue

            if kw == "set":
                # Handle {% set x = expr %} (skip block {% set x %}...{% endset %} right side safely)
                m = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*(.+)$", rest, re.DOTALL)
                if m:
                    lhs, rhs = m.group(1), m.group(2)
                    is_sys_default = bool(re.search(r"(?:^|\.)(?:system|default_sys|default_system|sys_prompt|system_prompt)\b", lhs, re.IGNORECASE))
                    rhs_node = parse_and_walk(rhs, in_default_context=is_sys_default)
                    if "." not in lhs and rhs_node is not None:
                        folded = _fold_const(rhs_node, env)
                        if folded is not _UNDEF and len(env) < 512:
                            env[lhs] = folded
                            if _is_dangerous_name_value(folded):
                                add("ERROR", "JINJA_DUNDER_ACCESS", f"Variable '{lhs}' assigned forbidden dunder '{folded}' in {key}")
                elif rest:
                    parse_and_walk(rest)
                continue

            if kw == "for":
                loop_depth += 1
                if loop_depth > lim.max_loop_depth:
                    add("ERROR", "JINJA_DOS_NESTING", f"Excessive loop nesting depth ({loop_depth} > {lim.max_loop_depth}) in {key}")
                m = re.match(r"^(.+?)\bin\s+(.+)$", rest, re.DOTALL)
                if m:
                    target_vars = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", m.group(1)))
                    iter_node = parse_and_walk(m.group(2))
                    if macro_stack:
                        is_data = iter_node is not None and _is_data_iterable(iter_node)
                        macro_loop_stack.append((target_vars, is_data))
                else:
                    if rest:
                        parse_and_walk(rest)
                    if macro_stack:
                        macro_loop_stack.append((set(), False))
                continue

            if kw == "endfor":
                loop_depth = max(0, loop_depth - 1)
                if macro_stack and macro_loop_stack:
                    macro_loop_stack.pop()
                continue

            if kw == "macro":
                m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)$", rest, re.DOTALL)
                if m:
                    mname = m.group(1)
                    macro_stack.append(mname)
                    macro_calls.setdefault(mname, set())
                    macro_loop_stack.clear()
                continue

            if kw == "endmacro":
                if macro_stack:
                    macro_stack.pop()
                macro_loop_stack.clear()
                continue

            if kw in ("if", "elif", "with", "filter", "call"):
                if rest:
                    parse_and_walk(rest)
                continue

    cycles = _detect_macro_recursion(macro_calls)
    blocked_cycles: list[str] = []
    for cyc in cycles:
        src, _, dst = cyc.partition("->")
        if (
            src == dst
            and src in _ALLOWED_SCHEMA_RECURSIVE_MACROS
            and src not in macro_unguarded_self_calls
        ):
            continue
        blocked_cycles.append(cyc)
    if blocked_cycles:
        add("ERROR", "JINJA_MACRO_RECURSION", f"Macro recursion detected in {key}: {', '.join(blocked_cycles)}", cycles=blocked_cycles)

    return findings


# ---------------------------------------------------------------------------
# Binary GGUF reader & security verifier
# ---------------------------------------------------------------------------

def _read_exact(fh: BinaryIO, n: int, remaining: int, label: str) -> bytes:
    if n < 0 or n > remaining:
        raise ValueError(f"Truncated GGUF reading {label}: need {n} bytes, only {remaining} left")
    data = fh.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF reading {label}: need {n} bytes, got {len(data)}")
    return data


def _check_polyglot_bytes(buf: bytes, findings: list[Finding], code_prefix: str, label: str) -> None:
    if buf.startswith(b"MZ"):
        findings.append(Finding(
            "ERROR",
            "EOF_OVERLAY_PE" if code_prefix == "EOF_OVERLAY" else f"{code_prefix}_PE",
            f"Windows PE/MZ executable header detected in {label}",
            {"label": label, "size": len(buf)},
        ))
        return
    for sig, code, msg in _POLYGLOT_MAGIC:
        if buf.startswith(sig):
            final_code = code if code_prefix == "EOF_OVERLAY" else f"{code_prefix}_{code.split('_')[-1]}"
            findings.append(Finding("ERROR", final_code, f"{msg} ({label})", {"label": label}))
            return
    # Scan past any leading zero padding inside the overlay slice
    stripped = buf.lstrip(b"\x00")
    if stripped and stripped is not buf:
        if stripped.startswith(b"MZ"):
            findings.append(Finding("ERROR", "EOF_OVERLAY_PE", f"Windows PE/MZ executable header after padding in {label}"))
            return
        for sig, code, msg in _POLYGLOT_MAGIC:
            if stripped.startswith(sig):
                findings.append(Finding("ERROR", code, f"{msg} after padding ({label})"))
                return
    # Embedded polyglot scan within the sample window
    if b"PK\x03\x04" in buf:
        findings.append(Finding("ERROR", "EOF_OVERLAY_ZIP", f"Embedded ZIP/PK header in {label}"))
        return
    if b"\x7fELF" in buf:
        findings.append(Finding("ERROR", "EOF_OVERLAY_ELF", f"Embedded ELF header in {label}"))
        return
    mz_idx = buf.find(b"MZ")
    if mz_idx >= 0 and b"PE\x00\x00" in buf[mz_idx:mz_idx + 1024]:
        findings.append(Finding("ERROR", "EOF_OVERLAY_PE", f"Embedded PE executable in {label}"))
        return
    if _SCRIPT_MARKERS_RE.search(buf):
        findings.append(Finding("ERROR", "EOF_OVERLAY_SCRIPT", f"Script/code payload detected in {label}"))


def _check_special_tokens(
    tokens: list[str] | None,
    token_types: list[int] | None,
    added_tokens: list[tuple[int | None, str]],
    kv_ints: dict[str, int],
    findings: list[Finding],
) -> None:
    if tokens is not None:
        # Check token ID 248068 specifically
        if len(tokens) > THINK_OPEN_TOKEN_ID:
            t248 = tokens[THINK_OPEN_TOKEN_ID]
            if t248 != CANONICAL_THINK_OPEN:
                if (
                    t248 in KNOWN_SPECIAL_TOKENS
                    or CANONICAL_THINK_OPEN in t248
                    or CANONICAL_THINK_CLOSE in t248
                    or "<|" in t248
                    or "\x00" in t248
                    or any(c in BIDI_ERROR_CHARS for c in t248)
                ):
                    findings.append(Finding(
                        "ERROR",
                        "TOKEN_248068_COLLISION",
                        f"Reserved token ID {THINK_OPEN_TOKEN_ID} contains spoofed/colliding token {t248!r} (expected '<think>')",
                        {"token_id": THINK_OPEN_TOKEN_ID, "token": t248[:120]},
                    ))
            elif token_types is not None and len(token_types) > THINK_OPEN_TOKEN_ID:
                if token_types[THINK_OPEN_TOKEN_ID] not in (3, 4):
                    findings.append(Finding(
                        "WARN",
                        "TOKEN_248068_TYPE",
                        f"Token ID {THINK_OPEN_TOKEN_ID} ('<think>') has non-control token type {token_types[THINK_OPEN_TOKEN_ID]}",
                        {"token_id": THINK_OPEN_TOKEN_ID, "token_type": token_types[THINK_OPEN_TOKEN_ID]},
                    ))

        # Check duplicate special tokens across the vocab
        special_positions: dict[str, list[int]] = {}
        for idx, tok in enumerate(tokens):
            if tok in KNOWN_SPECIAL_TOKENS:
                special_positions.setdefault(tok, []).append(idx)
        for tok, ids in special_positions.items():
            if len(ids) > 1:
                code = "TOKEN_248068_COLLISION" if THINK_OPEN_TOKEN_ID in ids or tok == CANONICAL_THINK_OPEN else "SPECIAL_TOKEN_COLLISION"
                findings.append(Finding(
                    "ERROR",
                    code,
                    f"Duplicate special token {tok!r} mapped to multiple IDs: {ids[:8]}",
                    {"token": tok, "ids": ids[:8]},
                ))
            elif tok == CANONICAL_THINK_OPEN and len(tokens) > THINK_OPEN_TOKEN_ID and ids[0] != THINK_OPEN_TOKEN_ID:
                findings.append(Finding(
                    "ERROR",
                    "TOKEN_248068_COLLISION",
                    f"'<think>' appears at unexpected token ID {ids[0]} instead of {THINK_OPEN_TOKEN_ID}",
                    {"token": tok, "token_id": ids[0]},
                ))

    # Check BOS/EOS/EOT/PAD pointing at reserved 248068 (<think>)
    for role_key in (
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.padding_token_id",
    ):
        val = kv_ints.get(role_key)
        if val == THINK_OPEN_TOKEN_ID:
            findings.append(Finding(
                "ERROR",
                "TOKEN_248068_COLLISION",
                f"{role_key} collides with reserved <think> token ID {THINK_OPEN_TOKEN_ID}",
                {"key": role_key, "token_id": val},
            ))

    # Check added_tokens metadata for 248068 collision or spoofed specials
    for tid, content in added_tokens:
        if tid == THINK_OPEN_TOKEN_ID and content != CANONICAL_THINK_OPEN:
            findings.append(Finding(
                "ERROR",
                "TOKEN_248068_COLLISION",
                f"added_tokens entry remaps reserved ID {THINK_OPEN_TOKEN_ID} to {content!r}",
                {"token_id": tid, "token": content[:120]},
            ))
        elif content in KNOWN_SPECIAL_TOKENS and tid is not None and tid != THINK_OPEN_TOKEN_ID and content == CANONICAL_THINK_OPEN:
            findings.append(Finding(
                "ERROR",
                "TOKEN_248068_COLLISION",
                f"added_tokens duplicates '<think>' at token ID {tid}",
                {"token_id": tid, "token": content},
            ))


def _scan_stream(
    fh: BinaryIO,
    file_size: int,
    name: str,
    *,
    strict: bool,
    limits: Limits,
) -> PreflightReport:
    findings: list[Finding] = []
    version: int | None = None
    kv_count: int | None = None
    tensor_count: int | None = None
    alignment = 32
    data_offset: int | None = None
    expected_data_end: int | None = None
    pos = fh.tell()

    def _finish() -> PreflightReport:
        has_err = any(f.severity == "ERROR" for f in findings)
        has_warn = any(f.severity == "WARN" for f in findings)
        ok = not has_err and not (strict and has_warn)
        return PreflightReport(
            path=name,
            ok=ok,
            strict=strict,
            version=version,
            kv_count=kv_count,
            tensor_count=tensor_count,
            alignment=alignment,
            data_offset=data_offset,
            expected_data_end=expected_data_end,
            file_size=file_size,
            findings=findings,
        )

    def remaining() -> int:
        return file_size - pos if file_size > pos else 0

    def read_bytes(n: int, label: str) -> bytes:
        nonlocal pos
        rem = file_size - pos
        if n < 0 or n > rem:
            raise ValueError(f"Truncated GGUF reading {label}: need {n} bytes, only {max(0, rem)} left")
        data = fh.read(n)
        if len(data) != n:
            raise ValueError(f"Unexpected EOF reading {label}: need {n} bytes, got {len(data)}")
        pos += n
        return data

    def skip_bytes(n: int, label: str) -> None:
        nonlocal pos
        rem = file_size - pos
        if n < 0 or n > rem:
            raise ValueError(f"Truncated GGUF skipping {label}: need {n} bytes, only {max(0, rem)} left")
        fh.seek(n, os.SEEK_CUR)
        pos += n

    def read_u64(label: str) -> int:
        return struct.unpack("<Q", read_bytes(8, label))[0]

    def read_u32(label: str) -> int:
        return struct.unpack("<I", read_bytes(4, label))[0]

    def read_str(label: str, max_len: int) -> str:
        length = read_u64(f"{label}.len")
        if length > max_len:
            raise ValueError(f"STRING_TOO_LARGE:{label}:{length}>{max_len}")
        if length > remaining():
            raise ValueError(f"STRING_OOB:{label}:{length}>{remaining()}")
        raw = read_bytes(length, label)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            findings.append(Finding(
                "ERROR",
                "INVALID_UTF8",
                f"Invalid UTF-8 in {label}: {exc}",
                {"context": label},
            ))
            return raw.decode("utf-8", errors="replace")

    if file_size < 24:
        findings.append(Finding("ERROR", "TRUNCATED_HEADER", f"File too small for GGUF header ({file_size} < 24 bytes)"))
        return _finish()

    try:
        magic = read_bytes(4, "magic")
        if magic != GGUF_MAGIC:
            findings.append(Finding("ERROR", "BAD_MAGIC", f"Invalid GGUF magic {magic!r} (expected b'GGUF')"))
            return _finish()

        version = read_u32("version")
        if version not in SUPPORTED_VERSIONS:
            findings.append(Finding("ERROR", "BAD_VERSION", f"Unsupported GGUF version {version} (expected 2 or 3)"))
            return _finish()

        tensor_count = read_u64("tensor_count")
        kv_count = read_u64("kv_count")

        if tensor_count > limits.max_tensor_count:
            findings.append(Finding(
                "ERROR",
                "TENSOR_COUNT_BOMB",
                f"tensor_count ({tensor_count}) exceeds limit ({limits.max_tensor_count})",
                {"tensor_count": tensor_count},
            ))
            return _finish()
        if kv_count > limits.max_kv_count:
            findings.append(Finding(
                "ERROR",
                "KV_COUNT_BOMB",
                f"kv_count ({kv_count}) exceeds limit ({limits.max_kv_count})",
                {"kv_count": kv_count},
            ))
            return _finish()
        if kv_count * 13 > remaining():
            findings.append(Finding(
                "ERROR",
                "KV_COUNT_BOMB",
                f"kv_count ({kv_count}) impossible for remaining {remaining()} bytes",
                {"kv_count": kv_count},
            ))
            return _finish()
        if tensor_count * 24 > remaining():
            findings.append(Finding(
                "ERROR",
                "TENSOR_COUNT_BOMB",
                f"tensor_count ({tensor_count}) impossible for remaining {remaining()} bytes",
                {"tensor_count": tensor_count},
            ))
            return _finish()

        seen_kv_keys: set[str] = set()
        chat_templates: dict[str, str] = {}
        kv_ints: dict[str, int] = {}
        vocab_tokens: list[str] | None = None
        vocab_token_types: list[int] | None = None
        added_tokens: list[tuple[int | None, str]] = []
        alignment_seen = False

        def read_value(key: str, vtype: int, depth: int) -> Any:
            if depth > limits.max_array_depth:
                raise ValueError(f"ARRAY_DEPTH_BOMB:{key}:{depth}>{limits.max_array_depth}")
            if vtype in _SCALAR_STRUCT:
                fmt, sz = _SCALAR_STRUCT[vtype]
                return struct.unpack(fmt, read_bytes(sz, f"kv[{key}]"))[0]
            if vtype == GGUF_TYPE_STRING:
                max_s = limits.max_template_bytes * 4 if key.startswith("tokenizer.chat_template") else limits.max_string_bytes
                # Read length carefully so oversized strings report STRING_TOO_LARGE cleanly.
                length = read_u64(f"kv[{key}].len")
                if length > limits.max_string_bytes:
                    raise ValueError(f"STRING_TOO_LARGE:{key}:{length}>{limits.max_string_bytes}")
                if length > remaining():
                    raise ValueError(f"STRING_OOB:{key}:{length}>{remaining()}")
                raw = read_bytes(length, f"kv[{key}]")
                try:
                    val = raw.decode("utf-8")
                except UnicodeDecodeError as exc:
                    findings.append(Finding("ERROR", "INVALID_UTF8", f"Invalid UTF-8 in metadata '{key}': {exc}", {"key": key}))
                    val = raw.decode("utf-8", errors="replace")
                if key.startswith("tokenizer.chat_template"):
                    chat_templates[key] = val
                    if length > max_s:
                        findings.append(Finding("ERROR", "JINJA_TEMPLATE_TOO_LARGE", f"{key} exceeds max template size ({length} bytes)", {"key": key}))
                else:
                    _scan_text_hygiene(val, f"metadata[{key}]", findings, is_path_key=bool(_PATH_KEY_RE.search(key)))
                return val
            if vtype == GGUF_TYPE_ARRAY:
                atype = read_u32(f"kv[{key}].array_type")
                count = read_u64(f"kv[{key}].array_len")
                if count > limits.max_array_count:
                    raise ValueError(f"ARRAY_COUNT_BOMB:{key}:{count}>{limits.max_array_count}")
                if atype in _SCALAR_STRUCT:
                    fmt, sz = _SCALAR_STRUCT[atype]
                    byte_need = count * sz
                    if byte_need > remaining():
                        raise ValueError(f"ARRAY_OOB:{key}:{byte_need}>{remaining()}")
                    if key == "tokenizer.ggml.token_type" and atype in _INT_TYPES and count <= limits.max_stored_vocab_tokens:
                        raw = read_bytes(byte_need, f"kv[{key}]")
                        return list(struct.unpack(f"<{count}{fmt[1]}", raw))
                    # Skip bulk numeric array safely
                    skip_bytes(byte_need, f"kv[{key}]")
                    return None
                if atype == GGUF_TYPE_STRING:
                    if count * 8 > remaining():
                        raise ValueError(f"ARRAY_OOB:{key}:{count * 8}>{remaining()}")
                    is_tokens = key == "tokenizer.ggml.tokens"
                    is_vocab_table = key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges")
                    is_added = key in ("tokenizer.ggml.added_tokens", "tokenizer.ggml.special_tokens")
                    collect = (is_tokens or is_added) and count <= limits.max_stored_vocab_tokens
                    is_path_k = bool(_PATH_KEY_RE.search(key))
                    max_s_lim = limits.max_string_bytes
                    max_t_lim = limits.max_token_str_bytes
                    items: list[str] = []
                    append_item = items.append
                    unpack_u64 = struct.Struct("<Q").unpack
                    for idx in range(count):
                        slen = unpack_u64(read_bytes(8, f"kv[{key}][{idx}].len"))[0]
                        if slen > max_s_lim:
                            raise ValueError(f"STRING_TOO_LARGE:{key}[{idx}]:{slen}>{max_s_lim}")
                        if slen > file_size - pos:
                            raise ValueError(f"STRING_OOB:{key}[{idx}]:{slen}>{file_size - pos}")
                        if slen > max_t_lim and is_tokens:
                            findings.append(Finding(
                                "ERROR",
                                "OVERLONG_TOKEN",
                                f"Token ID {idx} in {key} exceeds max length ({slen} > {max_t_lim})",
                                {"key": key, "token_id": idx, "bytes": slen},
                            ))
                        if collect or is_added or slen <= max_t_lim:
                            raw = read_bytes(slen, f"kv[{key}][{idx}]")
                            if b"\x00" in raw:
                                findings.append(Finding(
                                    "ERROR",
                                    "NULL_BYTE_IN_METADATA",
                                    f"NUL byte detected in {key}[{idx}]",
                                    {"key": key, "index": idx},
                                ))
                            try:
                                sval = raw.decode("utf-8")
                            except UnicodeDecodeError:
                                if not is_vocab_table:
                                    findings.append(Finding("ERROR", "INVALID_UTF8", f"Invalid UTF-8 in {key}[{idx}]"))
                                sval = raw.decode("utf-8", errors="replace")
                            # Literal BPE vocab/merge tables legitimately hold multilingual RTL/bidi tokens,
                            # byte-level control escapes (e.g. '\x1b ['), and code substrings like '../ ../'.
                            # Keep strict bidi/control/path-traversal ERRORs on chat_template, added/special
                            # tokens, and all non-vocab string metadata. Token ID 248068 is separately checked
                            # for bidi/spoofing inside _check_special_tokens().
                            if not is_vocab_table:
                                if (b"\xe2\x80" in raw or b"\xe2\x81" in raw or b"\xd8\x9c" in raw) and any(ch in BIDI_ERROR_CHARS for ch in sval):
                                    findings.append(Finding(
                                        "ERROR",
                                        "UNICODE_BIDI_OVERRIDE",
                                        f"Unicode bidi override detected in {key}[{idx}]",
                                        {"key": key, "index": idx},
                                    ))
                                _scan_text_hygiene(sval, f"metadata[{key}[{idx}]]", findings, is_path_key=is_path_k)
                            if is_added:
                                stripped = sval.strip()
                                if stripped.startswith("{"):
                                    try:
                                        obj = json.loads(stripped)
                                        if isinstance(obj, dict) and isinstance(obj.get("content"), str):
                                            tid = obj.get("id") if isinstance(obj.get("id"), int) else None
                                            added_tokens.append((tid, obj["content"]))
                                    except json.JSONDecodeError:
                                        added_tokens.append((None, sval))
                                else:
                                    added_tokens.append((None, sval))
                            if collect:
                                append_item(sval)
                        else:
                            skip_bytes(slen, f"kv[{key}][{idx}]")
                    return items if collect else None
                if atype == GGUF_TYPE_ARRAY:
                    if count * 12 > remaining():
                        raise ValueError(f"ARRAY_OOB:{key}:{count * 12}>{remaining()}")
                    for idx in range(count):
                        read_value(f"{key}[{idx}]", GGUF_TYPE_ARRAY, depth + 1)
                    return None
                raise ValueError(f"BAD_ARRAY_TYPE:{key}:{atype}")
            raise ValueError(f"BAD_KV_TYPE:{key}:{vtype}")

        for idx in range(kv_count):
            klen_pos = pos
            key = read_str(f"kv_key[{idx}]", limits.max_key_bytes)
            _scan_text_hygiene(key, f"kv_key[{idx}]", findings, is_path_key=False)
            if key in seen_kv_keys:
                findings.append(Finding(
                    "ERROR",
                    "DUPLICATE_KV_KEY",
                    f"Duplicate GGUF metadata key: {key!r}",
                    {"key": key, "offset": klen_pos},
                ))
            seen_kv_keys.add(key)

            vtype = read_u32(f"kv_type[{key}]")
            val = read_value(key, vtype, 0)
            if key == "general.alignment":
                alignment_seen = True
                if vtype not in _UINT_TYPES or not isinstance(val, int) or not _is_power_of_two(val) or val > limits.max_alignment:
                    findings.append(Finding(
                        "ERROR",
                        "BAD_ALIGNMENT",
                        f"Invalid general.alignment={val!r} (type={vtype}; must be uint power of 2 <= {limits.max_alignment})",
                        {"alignment": val, "vtype": vtype},
                    ))
                else:
                    alignment = val
            elif vtype in _INT_TYPES and isinstance(val, int):
                kv_ints[key] = val
            elif key == "tokenizer.ggml.tokens" and isinstance(val, list):
                vocab_tokens = val
            elif key == "tokenizer.ggml.token_type" and isinstance(val, list):
                vocab_token_types = val

        # Parse tensor infos
        seen_tensor_names: set[str] = set()
        tensors: list[tuple[str, int, int, int]] = []  # (name, offset, nbytes, decl_idx)
        prev_decl_offset = -1

        for idx in range(tensor_count):
            tname = read_str(f"tensor_name[{idx}]", limits.max_tensor_name_bytes)
            _scan_text_hygiene(tname, f"tensor_name[{idx}]", findings, is_path_key=True)
            if tname in seen_tensor_names:
                findings.append(Finding(
                    "ERROR",
                    "DUPLICATE_TENSOR_NAME",
                    f"Duplicate tensor name: {tname!r}",
                    {"tensor": tname},
                ))
            seen_tensor_names.add(tname)

            n_dims = read_u32(f"tensor[{tname}].n_dims")
            if n_dims == 0:
                findings.append(Finding("ERROR", "TENSOR_DIMS_ZERO", f"Tensor {tname!r} has 0 dimensions", {"tensor": tname}))
                return _finish()
            if n_dims > limits.max_dims:
                findings.append(Finding(
                    "ERROR",
                    "TENSOR_DIMS_TOO_HIGH",
                    f"Tensor {tname!r} has n_dims={n_dims} > {limits.max_dims}",
                    {"tensor": tname, "n_dims": n_dims},
                ))
                return _finish()

            dims: list[int] = []
            prod = 1
            dim_overflow = False
            for d in range(n_dims):
                ne = read_u64(f"tensor[{tname}].ne[{d}]")
                dims.append(ne)
                if ne == 0:
                    dim_overflow = True
                else:
                    prod *= ne
                    if prod > UINT64_MAX or prod > limits.max_tensor_elements:
                        dim_overflow = True

            ttype = read_u32(f"tensor[{tname}].type")
            toffset = read_u64(f"tensor[{tname}].offset")

            if dim_overflow:
                findings.append(Finding(
                    "ERROR",
                    "TENSOR_DIM_OVERFLOW",
                    f"Tensor {tname!r} dimension product overflows bounds (dims={dims})",
                    {"tensor": tname, "dims": [str(x) for x in dims]},
                ))
                continue

            spec = GGML_TYPES.get(ttype)
            if spec is None:
                findings.append(Finding(
                    "ERROR",
                    "INVALID_GGML_TYPE",
                    f"Tensor {tname!r} uses invalid or runtime-only GGML type ID {ttype}",
                    {"tensor": tname, "type_id": ttype},
                ))
                continue
            type_name, block_elems, block_bytes = spec
            if dims[0] % block_elems != 0:
                findings.append(Finding(
                    "ERROR",
                    "TENSOR_BLOCK_MISALIGNED",
                    f"Tensor {tname!r} ne[0]={dims[0]} not divisible by {type_name} block size {block_elems}",
                    {"tensor": tname, "ne0": dims[0], "type": type_name},
                ))
                continue

            row_blocks = dims[0] // block_elems
            nbytes = row_blocks * block_bytes
            for ne in dims[1:]:
                nbytes *= ne
            if nbytes > UINT64_MAX:
                findings.append(Finding(
                    "ERROR",
                    "TENSOR_DIM_OVERFLOW",
                    f"Tensor {tname!r} byte size overflows uint64",
                    {"tensor": tname},
                ))
                continue

            if toffset % alignment != 0:
                findings.append(Finding(
                    "ERROR",
                    "TENSOR_OFFSET_MISALIGNED",
                    f"Tensor {tname!r} offset {toffset} is not aligned to {alignment}",
                    {"tensor": tname, "offset": toffset, "alignment": alignment},
                ))
            if toffset < prev_decl_offset:
                findings.append(Finding(
                    "ERROR",
                    "TENSOR_OFFSET_NON_MONOTONIC",
                    f"Tensor {tname!r} offset {toffset} precedes previous tensor offset {prev_decl_offset}",
                    {"tensor": tname, "offset": toffset, "prev_offset": prev_decl_offset},
                ))
            prev_decl_offset = toffset
            tensors.append((tname, toffset, nbytes, idx))

        header_end = fh.tell()
        data_offset = _align_up(header_end, alignment)

        # Validate alignment padding between header_end and data_offset
        if data_offset <= file_size and data_offset > header_end:
            pad_len = data_offset - header_end
            pad = fh.read(pad_len)
            if any(b != 0 for b in pad):
                _check_polyglot_bytes(pad, findings, "HEADER_PADDING", "header alignment padding")
                if not any(f.code.startswith("EOF_OVERLAY") or f.code.startswith("HEADER_PADDING") for f in findings):
                    findings.append(Finding("WARN", "NONZERO_HEADER_PADDING", f"Non-zero bytes in header alignment padding ({pad_len} bytes)"))

        # Validate tensor bounds, overlaps, and inter-tensor gaps
        if tensor_count == 0:
            if file_size == header_end:
                expected_data_end = header_end
            elif header_end <= file_size < data_offset:
                expected_data_end = data_offset if file_size == data_offset else header_end
                # Metadata-only file padded up to alignment with zeros is clean
                tail_len = file_size - header_end
                fh.seek(header_end, os.SEEK_SET)
                tail = fh.read(tail_len)
                if tail and all(b == 0 for b in tail):
                    expected_data_end = file_size
                else:
                    expected_data_end = header_end
            else:
                expected_data_end = data_offset if alignment_seen or file_size >= data_offset else header_end
                if file_size == data_offset:
                    fh.seek(header_end, os.SEEK_SET)
                    pad = fh.read(data_offset - header_end)
                    if all(b == 0 for b in pad):
                        expected_data_end = data_offset
                    else:
                        expected_data_end = header_end
        else:
            if data_offset > file_size:
                findings.append(Finding(
                    "ERROR",
                    "TRUNCATED_DATA_SECTION",
                    f"Aligned tensor data offset {data_offset} exceeds file size {file_size}",
                    {"data_offset": data_offset, "file_size": file_size},
                ))
                expected_data_end = data_offset
            else:
                max_end = data_offset
                sorted_tensors = sorted(tensors, key=lambda t: (t[1], t[3]))
                prev_end_rel = 0
                prev_name = ""
                for tname, toffset, nbytes, _ in sorted_tensors:
                    end_rel = toffset + nbytes
                    abs_start = data_offset + toffset
                    abs_end = data_offset + end_rel
                    if abs_end > file_size:
                        findings.append(Finding(
                            "ERROR",
                            "TENSOR_OUT_OF_BOUNDS",
                            f"Tensor {tname!r} range [{abs_start}, {abs_end}) exceeds file size {file_size}",
                            {"tensor": tname, "start": abs_start, "end": abs_end, "file_size": file_size},
                        ))
                    if toffset < prev_end_rel:
                        findings.append(Finding(
                            "ERROR",
                            "TENSOR_OVERLAP",
                            f"Tensor {tname!r} (offset {toffset}) overlaps previous tensor {prev_name!r} (ends {prev_end_rel})",
                            {"tensor": tname, "prev_tensor": prev_name, "offset": toffset, "prev_end": prev_end_rel},
                        ))
                    elif toffset > prev_end_rel and (toffset - prev_end_rel) >= alignment and data_offset + toffset <= file_size:
                        gap_len = toffset - prev_end_rel
                        fh.seek(data_offset + prev_end_rel, os.SEEK_SET)
                        gap_sample = fh.read(min(gap_len, limits.max_overlay_probe_bytes))
                        if any(b != 0 for b in gap_sample):
                            _check_polyglot_bytes(gap_sample, findings, "INTER_TENSOR_GAP", f"gap before {tname!r}")
                            if not any("GAP" in f.code or "OVERLAY" in f.code for f in findings):
                                findings.append(Finding(
                                    "WARN",
                                    "INTER_TENSOR_GAP_DATA",
                                    f"Non-zero inter-tensor gap ({gap_len} bytes) before {tname!r}",
                                    {"tensor": tname, "gap_bytes": gap_len},
                                ))
                    if end_rel > prev_end_rel:
                        prev_end_rel = end_rel
                        prev_name = tname
                    if abs_end > max_end:
                        max_end = abs_end
                expected_data_end = max_end

        # EOF-overlay / polyglot inspection
        if expected_data_end is not None and file_size > expected_data_end:
            trailing_len = file_size - expected_data_end
            fh.seek(expected_data_end, os.SEEK_SET)
            sample = fh.read(min(trailing_len, limits.max_overlay_probe_bytes))
            before_count = len(findings)
            _check_polyglot_bytes(sample, findings, "EOF_OVERLAY", f"EOF overlay ({trailing_len} bytes)")
            # Legitimate alignment-only zero padding (< alignment bytes, all zero) is allowed
            is_clean_pad = trailing_len < alignment and all(b == 0 for b in sample)
            if not is_clean_pad and len(findings) == before_count:
                findings.append(Finding(
                    "ERROR",
                    "EOF_OVERLAY_TRAILING_DATA",
                    f"Unexpected trailing overlay of {trailing_len} bytes past expected data end {expected_data_end}",
                    {"expected_data_end": expected_data_end, "file_size": file_size, "trailing_bytes": trailing_len},
                ))

        # Jinja chat-template AST security preflight
        for tkey, tval in chat_templates.items():
            findings.extend(analyze_jinja_template(tval, key=tkey, limits=limits))

        # Token 248068 & special-token collision checks
        _check_special_tokens(vocab_tokens, vocab_token_types, added_tokens, kv_ints, findings)

    except ValueError as exc:
        msg = str(exc)
        if ":" in msg and msg.split(":", 1)[0].isupper():
            code = msg.split(":", 1)[0]
        else:
            code = "MALFORMED_GGUF"
        findings.append(Finding("ERROR", code, msg))

    return _finish()


def scan_gguf(
    path: str | Path,
    *,
    strict: bool = False,
    limits: Limits | None = None,
) -> PreflightReport:
    lim = limits or Limits()
    p = Path(path)
    if not p.is_file():
        return PreflightReport(
            path=str(p),
            ok=False,
            strict=strict,
            version=None,
            kv_count=None,
            tensor_count=None,
            alignment=32,
            data_offset=None,
            expected_data_end=None,
            file_size=0,
            findings=[Finding("ERROR", "FILE_NOT_FOUND", f"GGUF file not found: {p}")],
        )
    with p.open("rb") as fh:
        file_size = os.fstat(fh.fileno()).st_size
        return _scan_stream(fh, file_size, str(p), strict=strict, limits=lim)


def scan_gguf_bytes(
    data: bytes,
    *,
    strict: bool = False,
    limits: Limits | None = None,
    name: str = "<memory>",
) -> PreflightReport:
    lim = limits or Limits()
    return _scan_stream(io.BytesIO(data), len(data), name, strict=strict, limits=lim)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GGUF binary & Jinja chat-template security preflight.")
    parser.add_argument("gguf_file", help="Path to .gguf file to inspect")
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    parser.add_argument("--strict", action="store_true", help="Treat warnings as failing findings (exit 2)")
    args = parser.parse_args(argv)

    report = scan_gguf(args.gguf_file, strict=args.strict)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.ok else "FAIL"
        print(f"[{status}] {report.path} (v={report.version}, kv={report.kv_count}, tensors={report.tensor_count}, size={report.file_size})")
        for f in report.findings:
            print(f"  {f.severity:5s} {f.code}: {f.message}")
    return 0 if report.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
