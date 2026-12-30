#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static direct vs transitive kernel-header consumer scanner for IKC Phase 2D.

Reusable module and CLI. Zero GPU or compiler execution.

Reachability, lexer and path rules:
- A family can only appear in ``direct_symbol_families`` for header ``H`` when ``H``
  is in that family's include closure (``transitive_include_families``), and each
  symbol match is computed per source file against headers in that file's own
  include closure.
- Qualified references (``ns::sym`` / ``alias::sym``) resolve through namespace
  aliases and nested namespaces declared in the header (e.g. ``namespace b70::df2_attn``)
  and enclosing-namespace lookup; short symbols such as ``launch`` and ``plan_for``
  count when namespace-qualified.
- C++14 digit separators (``10'000``, ``0x1'0000``) and raw string literals
  (``R"delim(...)delim"``) are lexed before comment/string stripping and before
  scanning ``#include`` lines, so apostrophes in numbers or directives inside raw
  strings never mask source text.
- Output paths are plain repository-relative UTF-8 strings (``header`` and
  ``g0_manifests``) written under ``results/``.

License note: tools/ikc/lint_core.py unconditionally enforces Apache-2.0 on every
tools/ikc/**/*.py source file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

DEFAULT_KERNEL_DIR = "arcane/include/kernels"
DEFAULT_MODEL_DIR = "arcane/src/models"
DEFAULT_TOOLS_DIR = "arcane/tools"
DEFAULT_INCLUDE_DIRS = (
    "arcane/include", "arcane/include/runtime", "arcane/include/loaders",
    "arcane/include/kernels", "arcane/src", "arcane",
)
DEFAULT_ROSTER = "spec/ikc/roster_12_families_v0.json"
DEFAULT_LAYOUTS = "arcane/include/kernels/registry/layouts_v0.json"
DEFAULT_OUTPUT = "results/ikc-direct-consumers-phase2-v0.json"

MIN_SYMBOL_LEN = 5
IGNORED_SYMBOLS = frozenset({
    "detail", "details", "size", "sizes", "data", "value", "values", "index", "indices",
    "count", "counts", "mode", "modes", "name", "names", "type", "types", "input", "inputs",
    "output", "outputs", "offset", "offsets", "stride", "strides", "shape", "shapes",
    "width", "height", "scale", "scales", "init", "run", "exec", "make", "get", "set",
    "apply", "pack", "unpack", "load", "store", "copy", "fill", "clear", "reset",
    "update", "compute", "kernel", "kernels", "params", "param", "args", "opts",
    "config", "info", "desc", "impl", "base", "item", "group", "groups", "block",
    "blocks", "tile", "tiles", "row", "rows", "col", "cols", "head", "heads", "dim",
    "dims", "num", "len", "ptr", "buf", "size_t", "uint32_t", "uint64_t", "int32_t",
    "int64_t", "uint16_t", "int16_t", "uint8_t", "float", "double", "return", "static",
    "inline", "struct", "class", "using", "namespace", "constexpr", "template",
    "typename", "const", "void", "bool", "true", "false", "this", "operator",
    "sycl", "std", "detail_", "unused", "reserve", "begin", "end", "front", "back",
    "push_back", "empty", "string", "vector", "array", "optional", "variant",
    "release", "ensure", "acquire", "flush", "submit", "sync", "wait", "prof_emit",
    "launch", "plan_for", "submit_span", "columns", "part_ms", "part_o", "kv_slm",
    "slm_q", "block_bytes", "xmx_tile_bytes", "tile_dw", "cursor", "state", "probs",
    "layout", "plan", "options", "slice", "span", "aligned16", "mp_slot", "rec_slot",
    "tile0", "device", "select_cfg", "combk", "spank", "panel",
    "checked_mul", "packed_bytes", "overlap_or_wrap", "shape_valid",
})
_IGNORED_FOLDED = frozenset(s.lower() for s in IGNORED_SYMBOLS)

FAMILY_EXTRA_PREFIXES = {
    "inkling2": ("ink2_", "xe2_inkling_"),
    "gemma4": ("xe2_gemma4_",),
}

_KEYWORDS = frozenset({
    "if", "for", "while", "switch", "catch", "return", "sizeof", "alignof",
    "decltype", "static_assert", "noexcept", "requires", "assert", "static_cast",
    "reinterpret_cast", "const_cast", "dynamic_cast", "namespace", "using",
    "struct", "class", "enum", "template", "typename", "typename", "operator",
    "new", "delete", "co_await", "co_yield", "co_return",
})

_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[">]', re.M)
_MEMBER_SELECT_RE = re.compile(r"(?:\.|->)\s*[A-Za-z_]\w*")
_IDENT_RE = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
_NAMESPACE_TOKEN_RE = re.compile(
    r"\bnamespace\s+([A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)\s*(\{|=([^;]*);)|(\{)|(\})"
)
_NS_ALIAS_RE = re.compile(
    r"\bnamespace\s+([A-Za-z_]\w*)\s*=\s*((?:::)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)\s*;"
)
_QUALIFIED_REF_RE = re.compile(
    r"(?<![\w:.])((?:::)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)\s*::\s*([A-Za-z_]\w*)"
)
_USING_NS_RE = re.compile(
    r"\busing\s+namespace\s+((?:::)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)\s*;"
)
_USING_SYM_RE = re.compile(
    r"\busing\s+((?:::)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)\s*::\s*([A-Za-z_]\w*)\s*;"
)
_CLASS_RE = re.compile(r"\b(?:struct|class)\s+([A-Za-z_]\w+)")
_ENUM_RE = re.compile(r"\benum(?:\s+class|\s+struct)?\s+([A-Za-z_]\w+)")
_TYPEDEF_RE = re.compile(r"\btypedef\s+[^;{}]+?\b([A-Za-z_]\w*)\s*;")
_USING_RE = re.compile(r"\busing\s+([A-Za-z_]\w*)\s*=")
_FUNC_NAME_CALL_RE = re.compile(r"([A-Za-z_]\w*)\s*\(")
_FUNC_SUFFIX_RE = re.compile(
    r"\s*(?:(?:const|noexcept|override|final|constexpr)\b(?:\s*\([^()]*\))?)*\s*"
    r"(?:->\s*[^;{]+)?(?:\{|;)"
)
_FUNC_TAIL_CHARS = 200
_RAW_PREFIX_RE = re.compile(r'(?:u8|u|U|L)?R"([^\s()\\]{0,16})\(')
_NUM_LITERAL_RE = re.compile(
    r"(?:"
    r"0[xX](?:[0-9a-fA-F](?:'?[0-9a-fA-F])*(?:\.(?:[0-9a-fA-F](?:'?[0-9a-fA-F])*)?)?|\.[0-9a-fA-F](?:'?[0-9a-fA-F])*)(?:[pP][+-]?[0-9](?:'?[0-9])*)?"
    r"|0[bB][01](?:'?[01])*"
    r"|(?:[0-9](?:'?[0-9])*(?:\.(?:[0-9](?:'?[0-9])*)?)?|\.[0-9](?:'?[0-9])*)(?:[eE][+-]?[0-9](?:'?[0-9])*)?"
    r")[A-Za-z0-9_]*"
)


def _is_digit_separator(text: str, i: int) -> bool:
    """True for a C++14/17 numeric digit separator apostrophe using forward numeric lexing."""
    n = len(text)
    if i <= 0 or i + 1 >= n or text[i] != "'":
        return False
    num_chars = "0123456789abcdefABCDEFxXbBpPeE+-.'"
    lo = i - 1
    while lo >= 0 and text[lo] in num_chars:
        lo -= 1
    lo += 1
    for s in range(lo, i):
        ch = text[s]
        if not (ch.isdigit() or (ch == "." and s + 1 < n and text[s + 1].isdigit())):
            continue
        if s > 0 and (text[s - 1].isalnum() or text[s - 1] == "_"):
            continue
        m = _NUM_LITERAL_RE.match(text, s)
        if m and m.end() > i:
            return True
    return False


def _c_string_or_comment_strip(text: str, blank_strings: bool, blank_raw_strings: bool | None = None) -> str:
    """Single-pass C/C++ comment/string/raw-string stripper with digit-separator handling.

    Lengths and line breaks are preserved (blanked spans become spaces except newlines).
    When ``blank_raw_strings`` is True while ``blank_strings`` is False, ordinary
    ``"..."`` strings (such as ``#include "foo.hpp"``) remain intact while raw strings
    are blanked so fake ``#include`` lines inside raw strings cannot match.
    """
    if blank_raw_strings is None:
        blank_raw_strings = blank_strings
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if (c.isdigit() or (c == "." and i + 1 < n and text[i + 1].isdigit())) and (
            i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
        ):
            m_num = _NUM_LITERAL_RE.match(text, i)
            if m_num:
                out.append(m_num.group(0).replace("'", " "))
                i = m_num.end()
                continue
        if _is_digit_separator(text, i):
            out.append(" ")
            i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i + 2)
            j = n if j == -1 else j
            out.append(" " * (j - i))
            i = j
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            out.append("".join(ch if ch == "\n" else " " for ch in text[i:j]))
            i = j
            continue
        # Raw string literal R"delim(...)delim" (also LR"...", u8R"...").
        if c in "uULR":
            if c == "R" and i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_"):
                m = None
            else:
                m = _RAW_PREFIX_RE.match(text, i)
            if m:
                delim = ")" + m.group(1) + '"'
                j = text.find(delim, m.end())
                j = n if j == -1 else j + len(delim)
                seg = text[i:j]
                blank = blank_strings or blank_raw_strings
                out.append("".join(ch if ch == "\n" else " " for ch in seg) if blank else seg)
                i = j
                continue
        if c == '"' or c == "'":
            quote = c
            j = i + 1
            buf = [quote] if not blank_strings else [" "]
            while j < n:
                ch = text[j]
                if ch == "\\" and j + 1 < n:
                    buf.append("\\" if not blank_strings else " ")
                    buf.append(text[j + 1] if not blank_strings else (" " if text[j + 1] != "\n" else "\n"))
                    j += 2
                    continue
                buf.append(ch if not blank_strings else (" " if ch != "\n" else "\n"))
                j += 1
                if ch == quote:
                    break
            out.append("".join(buf))
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def strip_comments(text: str) -> str:
    return _c_string_or_comment_strip(text, blank_strings=False, blank_raw_strings=False)


def strip_comments_and_strings(text: str) -> str:
    return _c_string_or_comment_strip(text, blank_strings=True, blank_raw_strings=True)


def _strip_preprocessor(text: str) -> str:
    lines = []
    skip_cont = False
    for line in text.splitlines(True):
        stripped = line.lstrip()
        if skip_cont:
            skip_cont = line.rstrip("\r\n").endswith("\\")
            lines.append("".join(ch if ch == "\n" else " " for ch in line))
        elif stripped.startswith("#"):
            skip_cont = line.rstrip("\r\n").endswith("\\")
            lines.append("".join(ch if ch == "\n" else " " for ch in line))
        else:
            skip_cont = False
            lines.append(line)
    return "".join(lines)


def parse_includes(text: str) -> list[str]:
    """Scan #include directives after blanking comments, raw strings and char literals.

    Ordinary ``"..."`` strings are preserved so ``#include "header.hpp"`` survives.
    """
    cleaned = _c_string_or_comment_strip(text, blank_strings=False, blank_raw_strings=True)
    return _INCLUDE_RE.findall(cleaned)


def _norm_ns(name: str) -> str:
    return "::".join(part for part in re.split(r"\s*::\s*", name.strip()) if part and part != "::")


def _keep_symbol(name: str) -> bool:
    return len(name) >= MIN_SYMBOL_LEN and name not in IGNORED_SYMBOLS and name.lower() not in _IGNORED_FOLDED


def _namespace_contexts(code: str):
    """Return (ns_intervals, aliases) for stripped C++ code.

    ``ns_intervals`` is a list of ``(start, end, full_namespace)`` brace intervals.
    Handles both nested ``namespace a { namespace b {`` and C++17 ``namespace a::b {``.
    """
    intervals = []
    stack = []  # (is_ns: bool, contributed_parts: list[str], full_ns: str|None, pos: int)
    current_ns: list[str] = []
    aliases: dict[str, tuple[str, str]] = {}
    for m in _NAMESPACE_TOKEN_RE.finditer(code):
        ns_name, brace_or_eq, alias_target, open_brace, close_brace = m.groups()
        if ns_name is not None:
            parts = [p for p in (_norm_ns(p) for p in ns_name.split("::")) if p]
            if brace_or_eq == "{":
                current_ns.extend(parts)
                full = "::".join(current_ns)
                stack.append((True, parts, full, m.start()))
            else:
                target = _norm_ns(alias_target or "")
                if target:
                    prefix = "::".join(current_ns)
                    resolved = _norm_ns(prefix + "::" + target) if prefix else target
                    aliases[m.group(1)] = (target, resolved)
        elif open_brace is not None:
            stack.append((False, [], None, m.start()))
        elif close_brace is not None and stack:
            is_ns, parts, full, start_pos = stack.pop()
            if is_ns:
                intervals.append((start_pos, m.end(), full or ""))
                if parts:
                    del current_ns[-len(parts):]
    intervals.sort(key=lambda item: item[0])
    return intervals, aliases


def _declared_function_hits(code: str) -> list[tuple[str, int]]:
    """Return (name, name_pos) for function declarations/definitions, excluding calls."""
    close_paren: dict[int, int] = {}
    pstack: list[int] = []
    for i, ch in enumerate(code):
        if ch == "(":
            pstack.append(i)
        elif ch == ")" and pstack:
            open_p = pstack.pop()
            close_paren[open_p] = i
    hits = []
    for m in _FUNC_NAME_CALL_RE.finditer(code):
        name = m.group(1)
        if name in _KEYWORDS:
            continue
        open_p = m.end() - 1
        close_p = close_paren.get(open_p)
        if close_p is None:
            continue
        tail = code[close_p + 1: close_p + 1 + _FUNC_TAIL_CHARS]
        if not _FUNC_SUFFIX_RE.match(tail):
            continue
        pre = code[:m.start(1)].rstrip()
        while pre.endswith("*") or pre.endswith("&"):
            pre = pre[:-1].rstrip()
        if not pre or not (pre[-1].isalnum() or pre[-1] in "_>"):
            continue
        words = re.findall(r"[A-Za-z_]\w*$", pre)
        if words and words[0] in _KEYWORDS:
            continue
        hits.append((name, m.start(1)))
    return hits


def _ns_at(intervals: list, pos: int) -> str:
    best = ""
    best_span = None
    for start, end, ns in intervals:
        if start <= pos <= end:
            span = end - start
            if best_span is None or span <= best_span:
                best_span = span
                best = ns
    return best


def _namespace_scope_mask(code: str) -> bytearray:
    """1-byte mask per character: 1 at global/namespace scope, 0 inside any non-namespace { ... }.

    Function bodies, lambda bodies, compound statements and class/struct/enum bodies are
    non-namespace blocks; named and anonymous ``namespace {`` blocks and ``extern ... {``
    linkage blocks count as namespace scope. Brace positions come from stripped code
    (comments, strings, char literals and preprocessor directives already blanked).
    """
    ns_named_brace_pos = {
        m.end() - 1 for m in _NAMESPACE_TOKEN_RE.finditer(code) if m.group(2) == "{"
    }
    stack: list[tuple[int, bool]] = []
    non_ns_intervals: list[tuple[int, int]] = []
    for i, ch in enumerate(code):
        if ch == "{":
            before = code[max(0, i - 24):i]
            is_ns_brace = (
                i in ns_named_brace_pos
                or re.search(r"\bnamespace\s*$", before) is not None
                or re.search(r"\bextern\s*$", before) is not None
            )
            stack.append((i, is_ns_brace))
        elif ch == "}" and stack:
            start, is_ns_brace = stack.pop()
            if not is_ns_brace:
                non_ns_intervals.append((start, i))
    mask = bytearray(b"\x01") * len(code)
    for start, end in non_ns_intervals:
        mask[start:end + 1] = b"\x00" * (end - start + 1)
    return mask


def _extract_declared_by_ns(header_text: str) -> dict[str, set[str]]:
    """Extract ONLY top-level / namespace-scope declarations by namespace.

    Includes namespace-scope functions, structs/classes, enums, typedefs and using
    aliases. Function-body local variables, local structs and other block-scope
    declarations are never exported symbols.
    """
    code = _strip_preprocessor(strip_comments_and_strings(header_text))
    ns_mask = _namespace_scope_mask(code)
    intervals, _ = _namespace_contexts(code)
    by_ns: dict[str, set[str]] = {}

    def add(name: str, pos: int) -> None:
        if name and name not in _KEYWORDS and name != "operator":
            by_ns.setdefault(_ns_at(intervals, pos), set()).add(name)

    for rx in (_CLASS_RE, _ENUM_RE, _USING_RE):
        for m in rx.finditer(code):
            if ns_mask[m.start()]:
                add(m.group(1), m.start(1))
    for m in _TYPEDEF_RE.finditer(code):
        if ns_mask[m.start()]:
            add(m.group(1), m.start(1))
    for name, pos in _declared_function_hits(code):
        if ns_mask[pos]:
            add(name, pos)
    return by_ns


def extract_exported_symbols(header_text: str) -> set[str]:
    by_ns = _extract_declared_by_ns(header_text)
    all_names = set().union(*by_ns.values()) if by_ns else set()
    return {s for s in all_names if _keep_symbol(s) and s not in _KEYWORDS}


def _extract_file_aliases(code: str) -> dict[str, list[str]]:
    _, raw_aliases = _namespace_contexts(code)
    out: dict[str, list[str]] = {}
    for m in _NS_ALIAS_RE.finditer(code):
        alias = m.group(1)
        target = _norm_ns(m.group(2))
        candidates = [target]
        if raw_aliases.get(alias):
            candidates.extend(raw_aliases[alias])
        out[alias] = list(dict.fromkeys(c for c in candidates if c))
    for alias, targets in raw_aliases.items():
        lst = out.setdefault(alias, [])
        for t in targets:
            if t and t not in lst:
                lst.append(t)
    return out


def _resolve_qualifier(qual: str, aliases: dict[str, list[str]]) -> list[str]:
    """Resolve a namespace qualifier (possibly alias-prefixed) to candidate full namespaces."""
    q = _norm_ns(qual)
    results = {q}
    parts = q.split("::") if q else []
    if parts and parts[0] in aliases:
        for target in aliases[parts[0]]:
            rest = "::".join(parts[1:])
            results.add(_norm_ns(target + ("::" + rest if rest else "")))
    return sorted(results)


def _ns_qual_matches(qual: str, ns_full: str) -> bool:
    if not qual or not ns_full:
        return False
    return qual == ns_full or ns_full.endswith("::" + qual)


def _file_qualified_refs(code: str, extra_aliases: dict[str, tuple[str, str]] | None = None) -> list[tuple[list[str], str]]:
    """Precompute qualified references in stripped C++ code as (qualifier_candidates, sym)."""
    code = _strip_preprocessor(code)
    aliases = _extract_file_aliases(code)
    for alias, targets in (extra_aliases or {}).items():
        lst = aliases.setdefault(alias, [])
        for t in targets:
            if t not in lst:
                lst.append(t)
    refs = []
    for m in _QUALIFIED_REF_RE.finditer(code):
        qual_raw, sym = m.group(1), m.group(2)
        if sym in _KEYWORDS:
            continue
        # Leading keywords before a global-scope qualifier, e.g. return ::b70::ns::sym
        # (regex can capture 'return::b70::ns'), must not pollute the namespace qualifier.
        parts = [p for p in re.split(r"\s*::\s*", qual_raw.strip()) if p]
        while parts and parts[0] in _KEYWORDS:
            parts.pop(0)
        if not parts:
            continue
        # Emit every split along a::b::Enum::VAL so intermediate qualified types (e.g. QTileArm) match.
        chain = parts + [sym]
        for k in range(1, len(chain)):
            target = chain[k]
            if target in _KEYWORDS:
                continue
            qual_clean = "::".join(chain[:k])
            refs.append((_resolve_qualifier(qual_clean, aliases), target))
    return refs


def _brace_intervals(code: str) -> list[tuple[int, int]]:
    """Return all matched ``(open_brace_pos, close_brace_pos)`` intervals."""
    stack: list[int] = []
    out: list[tuple[int, int]] = []
    for i, ch in enumerate(code):
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            out.append((stack.pop(), i))
    return out


def _enclosing_end(brace_ivs: list[tuple[int, int]], pos: int, code_len: int) -> int:
    best = code_len
    for open_p, close_p in brace_ivs:
        if open_p < pos < close_p and close_p < best:
            best = close_p
    return best


def _ns_prefixes_at(intervals: list, pos: int) -> list[str]:
    ns = _ns_at(intervals, pos)
    if not ns:
        return []
    parts = ns.split("::")
    return ["::".join(parts[:k]) for k in range(1, len(parts) + 1)]


def _file_scope_index(
    code: str,
) -> tuple[dict[str, list[tuple[int, int]]], list[tuple[int, int, list[str], str]]]:
    """Return (ns_spans, using_sym_spans) with alias resolution and brace-block scoping.

    ``using namespace X;`` and ``using Q::sym;`` only remain visible from the end of
    the directive to the closing brace of their enclosing block (or EOF at file scope),
    preventing a directive inside one function from leaking into a sibling function.
    """
    code = _strip_preprocessor(code)
    code_len = len(code)
    brace_ivs = _brace_intervals(code)
    ns_intervals, _ = _namespace_contexts(code)
    aliases = _extract_file_aliases(code)

    ns_spans: dict[str, list[tuple[int, int]]] = {}
    for s, e, ns in ns_intervals:
        if not ns:
            continue
        parts = ns.split("::")
        for k in range(1, len(parts) + 1):
            ns_spans.setdefault("::".join(parts[:k]), []).append((s, e))

    for m in _USING_NS_RE.finditer(code):
        target = _norm_ns(m.group(1))
        if not target:
            continue
        span = (m.end(), _enclosing_end(brace_ivs, m.start(), code_len))
        resolved = set(_resolve_qualifier(target, aliases))
        for prefix in _ns_prefixes_at(ns_intervals, m.start()):
            resolved.update(_resolve_qualifier(prefix + "::" + target, aliases))
            for base in list(resolved):
                if base and not base.startswith(prefix + "::"):
                    resolved.add(prefix + "::" + base)
        for rns in resolved:
            if rns:
                ns_spans.setdefault(rns, []).append(span)

    using_sym_spans: list[tuple[int, int, list[str], str]] = []
    for m in _USING_SYM_RE.finditer(code):
        qual = _norm_ns(m.group(1))
        sym = m.group(2)
        if not qual or sym in _KEYWORDS:
            continue
        span = (m.end(), _enclosing_end(brace_ivs, m.start(), code_len))
        quals = set(_resolve_qualifier(qual, aliases))
        for prefix in _ns_prefixes_at(ns_intervals, m.start()):
            quals.update(_resolve_qualifier(prefix + "::" + qual, aliases))
        using_sym_spans.append((span[0], span[1], sorted(q for q in quals if q), sym))

    return ns_spans, using_sym_spans


def _file_open_namespaces_and_usings(code: str) -> tuple[set[str], set[tuple[str, str]]]:
    """Compatibility helper returning file-level open namespaces and using-symbols."""
    ns_spans, using_sym_spans = _file_scope_index(code)
    open_ns = {""} | set(ns_spans.keys())
    using_syms = {(q, sym) for _s, _e, quals, sym in using_sym_spans for q in quals}
    return open_ns, using_syms


def _match_file_to_header(
    tokens: set[str],
    qrefs: list[tuple[list[str], str]],
    by_ns: dict[str, set[str]],
    open_ns: set[str] | None = None,
    using_syms: set[tuple[str, str]] | None = None,
    ident_positions: dict[str, list[int]] | None = None,
    ns_spans: dict[str, list[tuple[int, int]]] | None = None,
    using_sym_spans: list[tuple[int, int, list[str], str]] | None = None,
) -> set[str]:
    matched = set()
    if ident_positions is not None and ns_spans is not None:
        for ns_full, ns_symbols in by_ns.items():
            if ns_full == "":
                for name in ns_symbols:
                    if _keep_symbol(name) and name not in _KEYWORDS and name in ident_positions:
                        matched.add(name)
            else:
                spans = ns_spans.get(ns_full)
                if spans:
                    for name in ns_symbols:
                        if not (_keep_symbol(name) and name not in _KEYWORDS):
                            continue
                        positions = ident_positions.get(name)
                        if positions and any(s <= pos <= e for pos in positions for s, e in spans):
                            matched.add(name)
                if using_sym_spans:
                    for s, e, quals, sym in using_sym_spans:
                        if sym not in ns_symbols or sym in matched:
                            continue
                        if not any(_ns_qual_matches(q, ns_full) for q in quals):
                            continue
                        positions = ident_positions.get(sym)
                        if positions and any(s <= pos <= e for pos in positions):
                            matched.add(sym)
    else:
        for ns_full, ns_symbols in by_ns.items():
            if open_ns is None or ns_full in open_ns:
                for name in ns_symbols:
                    if _keep_symbol(name) and name not in _KEYWORDS and name in tokens:
                        matched.add(name)
            elif using_syms:
                for uq, usym in using_syms:
                    if usym in ns_symbols and _ns_qual_matches(uq, ns_full) and usym in tokens:
                        matched.add(usym)
    # Namespace index for fast lookup of which namespaces could match each symbol.
    for quals, sym in qrefs:
        for ns_full, ns_symbols in by_ns.items():
            if sym not in ns_symbols:
                continue
            if any(_ns_qual_matches(q, ns_full) for q in quals):
                matched.add(sym)
                break
    return matched


def family_source_files(
    root: Path,
    family_id: str,
    model_dir: str = DEFAULT_MODEL_DIR,
    tools_dir: str = DEFAULT_TOOLS_DIR,
) -> list[Path]:
    """Own model files for one roster family (never shared engine drivers)."""
    prefixes = (family_id + "_", family_id + ".") + tuple(FAMILY_EXTRA_PREFIXES.get(family_id, ()))
    files = set()
    mdir = root / model_dir
    if mdir.is_dir():
        for p in mdir.iterdir():
            if p.is_file() and p.suffix in (".hpp", ".h", ".cpp", ".cc") and any(p.name.startswith(pre) for pre in prefixes):
                files.add(p.resolve())
    tdir = root / tools_dir
    if tdir.is_dir():
        for p in tdir.iterdir():
            if not p.is_file() or p.suffix not in (".hpp", ".cpp"):
                continue
            if p.name == f"arcane_{family_id}.cpp" or p.name.startswith(family_id + "_"):
                files.add(p.resolve())
    return sorted(files)


def _resolve_include(include: str, from_file: Path, root: Path, include_dirs: tuple[str, ...]) -> Path | None:
    candidates = [from_file.parent / include] + [root / d / include for d in include_dirs] + [root / include]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _blank_member_select(code: str) -> str:
    """Replace ``.member`` / ``->member`` with equal-length whitespace to preserve offsets."""
    return _MEMBER_SELECT_RE.sub(
        lambda m: "".join("\n" if ch == "\n" else " " for ch in m.group(0)),
        code,
    )


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def discover_manifests(root: Path, kernel_dir: str = DEFAULT_KERNEL_DIR, layouts_rel: str = DEFAULT_LAYOUTS) -> list[tuple[Path, dict, set[str]]]:
    """Return (manifest_path, manifest_dict, covered_repo_rel_header_paths)."""
    found = []
    layout_headers = {}
    layouts_path = root / layouts_rel
    if layouts_path.is_file():
        lay = json.loads(layouts_path.read_text(encoding="utf-8"))
        for entry in lay.get("layouts", []):
            if isinstance(entry, dict) and entry.get("layout_id") and entry.get("header"):
                layout_headers[entry["layout_id"]] = entry["header"]
    kdir = root / kernel_dir
    if not kdir.is_dir():
        return found
    for mp in sorted(kdir.rglob("*_g0_manifest.json")):
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        covered = set()
        if isinstance(data.get("header"), str):
            covered.add(data["header"])
        if isinstance(data.get("headers"), list):
            covered.update(h for h in data["headers"] if isinstance(h, str))
        lid = data.get("layout_id")
        if lid in layout_headers:
            covered.add(layout_headers[lid])
        norm = set()
        for c in covered:
            rel_c = Path(c).as_posix()
            if not rel_c.startswith(kernel_dir.rstrip("/") + "/"):
                cand = (Path(kernel_dir) / c).as_posix()
                if (root / cand).is_file():
                    rel_c = Path(cand).as_posix()
            norm.add(rel_c)
        found.append((mp.resolve(), data, norm))
    return found


def scan_repository(
    root: Path,
    roster_rel: str = DEFAULT_ROSTER,
    kernel_dir: str = DEFAULT_KERNEL_DIR,
    model_dir: str = DEFAULT_MODEL_DIR,
    tools_dir: str = DEFAULT_TOOLS_DIR,
    include_dirs: tuple[str, ...] = DEFAULT_INCLUDE_DIRS,
    layouts_rel: str = DEFAULT_LAYOUTS,
) -> dict:
    root = Path(root).resolve()
    roster = json.loads((root / roster_rel).read_text(encoding="utf-8"))
    family_ids = [f["id"] for f in roster["families"]]
    kdir_for_inc = root / kernel_dir
    if kdir_for_inc.is_dir():
        sub_inc = tuple(
            p.relative_to(root).as_posix()
            for p in sorted(kdir_for_inc.iterdir()) if p.is_dir()
        )
        include_dirs = tuple(dict.fromkeys(tuple(include_dirs) + sub_inc))

    fam_files: dict[str, list[Path]] = {}
    for fid in family_ids:
        fam_files[fid] = family_source_files(root, fid, model_dir=model_dir, tools_dir=tools_dir)

    # Include graph over local headers/sources so transitive closure traverses wrappers.
    inc_cache: dict[Path, list[Path]] = {}

    def includes_of(path: Path) -> list[Path]:
        if path in inc_cache:
            return inc_cache[path]
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            inc_cache[path] = []
            return []
        resolved = []
        for inc in parse_includes(text):
            r = _resolve_include(inc, path, root, include_dirs)
            if r is not None:
                resolved.append(r)
        inc_cache[path] = resolved
        return resolved

    closure_cache: dict[Path, set[Path]] = {}

    def transitive_closure(start: Path) -> set[Path]:
        """All headers reachable from ``start`` via #include (includes direct headers)."""
        if start in closure_cache:
            return closure_cache[start]
        seen: set[Path] = set()
        stack = list(includes_of(start))
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(includes_of(cur))
        closure_cache[start] = seen
        return seen

    file_code_cache: dict[Path, str] = {}

    def source_code(path: Path) -> str:
        if path not in file_code_cache:
            try:
                raw = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                raw = ""
            file_code_cache[path] = strip_comments_and_strings(raw)
        return file_code_cache[path]

    headers = sorted((root / kernel_dir).rglob("*.hpp"))
    manifests = discover_manifests(root, kernel_dir=kernel_dir, layouts_rel=layouts_rel)
    kernel_root_resolved = (root / kernel_dir).resolve()

    # Per-header cached declarations.
    hdr_by_ns: dict[Path, dict[str, set[str]]] = {}
    hdr_text: dict[Path, str] = {}
    hdr_unqual: dict[Path, set[str]] = {}
    for hp in headers:
        rp = hp.resolve()
        try:
            txt = hp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            txt = ""
        hdr_text[rp] = txt
        by_ns = _extract_declared_by_ns(txt)
        hdr_by_ns[rp] = by_ns
        hdr_unqual[rp] = {
            name for names in by_ns.values() for name in names
            if _keep_symbol(name) and name not in _KEYWORDS
        }

    # Precompute per-source-file include closures, direct includes, and referenced tokens.
    all_source_files = sorted({p for files in fam_files.values() for p in files})
    file_direct: dict[Path, set[Path]] = {}
    file_trans: dict[Path, set[Path]] = {}
    file_tokens: dict[Path, set[str]] = {}
    file_ident_pos: dict[Path, dict[str, list[int]]] = {}
    for fp in all_source_files:
        file_direct[fp] = set(includes_of(fp))
        file_trans[fp] = transitive_closure(fp)
        code = _blank_member_select(_strip_preprocessor(source_code(fp)))
        pos_map: dict[str, list[int]] = {}
        for m_id in _IDENT_RE.finditer(code):
            pos_map.setdefault(m_id.group(0), []).append(m_id.start())
        file_ident_pos[fp] = pos_map
        file_tokens[fp] = set(pos_map.keys())

    fam_direct: dict[str, set[Path]] = {}
    fam_trans: dict[str, set[Path]] = {}
    fam_file_counts: dict[str, int] = {}
    file_qrefs: dict[Path, list[tuple[list[str], str]]] = {}
    file_ns_spans: dict[Path, dict[str, list[tuple[int, int]]]] = {}
    file_using_sym_spans: dict[Path, list[tuple[int, int, list[str], str]]] = {}
    for fp in all_source_files:
        code_for_q = _blank_member_select(source_code(fp))
        file_qrefs[fp] = _file_qualified_refs(code_for_q)
        file_ns_spans[fp], file_using_sym_spans[fp] = _file_scope_index(source_code(fp))

    for fid in family_ids:
        files = fam_files[fid]
        fam_file_counts[fid] = len(files)
        d: set[Path] = set()
        t: set[Path] = set()
        for f in files:
            d.update(file_direct[f])
            t.update(file_trans[f])
        fam_direct[fid] = d
        fam_trans[fid] = t

    rows = []
    non_reg_total = non_reg_g3 = non_reg_g0 = 0
    for hp in headers:
        rp = hp.resolve()
        rel = rp.relative_to(root).as_posix()
        is_reg = rp.parent == kernel_root_resolved / "registry" or (kernel_root_resolved / "registry") in rp.parents
        by_ns = hdr_by_ns[rp]
        direct_inc = [fid for fid in family_ids if rp in fam_direct[fid]]
        trans_inc = [fid for fid in family_ids if rp in fam_trans[fid]]

        sym_fams = []
        sym_counts = {}
        for fid in family_ids:
            # Hard reachability gate (P1-6): unreachable headers never get symbol credit.
            if rp not in fam_trans[fid]:
                continue
            matched: set[str] = set()
            for f in fam_files[fid]:
                if rp not in file_trans[f]:
                    continue
                matched.update(_match_file_to_header(
                    file_tokens[f], file_qrefs[f], by_ns,
                    ident_positions=file_ident_pos[f],
                    ns_spans=file_ns_spans[f],
                    using_sym_spans=file_using_sym_spans[f],
                ))
            if matched:
                sym_fams.append(fid)
                sym_counts[fid] = len(matched)

        g3_eligible = len(sym_fams) >= 2
        covering = [mp for mp, _data, covered in manifests if rel in covered]
        covering_rel = [mp.relative_to(root).as_posix() for mp in covering]

        row = {
            "header_id": _sha256_text(rel)[:16],
            "header": rel,
            "header_path_sha256": _sha256_text(rel),
            "is_registry_layout_header": is_reg,
            "direct_include_families": direct_inc,
            "direct_include_count": len(direct_inc),
            "transitive_include_families": trans_inc,
            "transitive_count": len(trans_inc),
            "direct_symbol_families": sym_fams,
            "direct_symbol_count": len(sym_fams),
            "matched_symbol_count_by_family": sym_counts,
            "g3_eligible": g3_eligible,
            "has_g0_manifest": bool(covering),
            "g0_manifests": covering_rel,
        }
        rows.append(row)
        if not is_reg:
            non_reg_total += 1
            non_reg_g3 += int(g3_eligible)
            non_reg_g0 += int(bool(covering))

    doc = {
        "schema": "ikc-direct-consumers-phase2-v0",
        "wave": "Wave-73D1",
        "part": "73D1-B",
        "scope": {
            "families_source": roster_rel if not roster_rel.startswith("arcane/") else "roster_json",
            "family_count": len(family_ids),
            "families": family_ids,
            "kernel_header_root": kernel_dir,
            "kernel_headers_scanned": len(rows),
            "registry_headers_included": True,
            "registry_header_count": len(rows) - non_reg_total,
            "registry_note": "All .hpp files under the kernel include root are scanned, including registry/ layout headers. Per-row is_registry_layout_header flags and summary.non_registry_* fields separate them.",
            "path_encoding": "Paths are plain repository-relative UTF-8 POSIX strings in 'header' and 'g0_manifests' (no hex encoding).",
            "family_root_rule": "Own model files match '<family>_' or '<family>.' prefixes in the model source dir plus documented model-local extra prefixes, plus family-specific tool entry files (arcane_<family>.cpp or <family>_*.cpp). Shared multi-family engine drivers and shared model factory files are never attributed to all families, so shared-driver call sites do not inflate direct_symbol_families.",
            "family_root_file_counts": fam_file_counts,
            "symbol_rule": "Symbols declared at top-level / namespace scope in the header only (functions, structs/classes, enums, typedefs/usings; function-body local variables and block-scope declarations are never extracted; namespace names are not counted as symbol uses). Unqualified tokens are matched per source file only when that file's include closure reaches the header and length >= 5 minus generic blocklist applies. Namespace-qualified references (ns::sym / ::ns::sym after return or other keywords / alias::sym, resolved via namespace aliases and nested namespaces) match declared symbols of the target header namespace including short names like launch and plan_for. Comments, string literals, raw strings, char literals (with C++14 numeric digit separators like 0xAB'CD lexed inside numeric tokens) and member-access selectors are excluded.",
            "reachability_rule": "A family is in direct_symbol_families for header H only when H is in that family's transitive_include_families, and per-file symbol matches require H in that file's own include closure.",
            "g3_rule": "g3_eligible == (len(direct_symbol_families) >= 2). It is static direct-symbol reuse only: it does NOT certify G0-G2 receipts, env purity or mutable-state purity.",
            "has_g0_manifest_rule": "True when any discovered *_g0_manifest.json names this header in header/headers or references a layout_id whose registry header equals this header; g0_manifests lists their repository-relative paths.",
        },
        "summary": {
            "total_headers": len(rows),
            "non_registry_headers": non_reg_total,
            "g3_eligible_headers": sum(r["g3_eligible"] for r in rows),
            "non_registry_g3_eligible_headers": non_reg_g3,
            "headers_with_g0_manifest": sum(r["has_g0_manifest"] for r in rows),
            "non_registry_headers_with_g0_manifest": non_reg_g0,
            "g3_eligible_and_g0_headers": sum(r["g3_eligible"] and r["has_g0_manifest"] for r in rows),
            "g3_eligible_without_g0_headers": sum(r["g3_eligible"] and not r["has_g0_manifest"] for r in rows),
        },
        "headers": rows,
    }
    return doc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    doc = scan_repository(args.root)
    out = args.out or (args.root / DEFAULT_OUTPUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"ok": True, "out": str(out), "summary": doc["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
