#!/usr/bin/env python3
"""Wave-39 CPU contract & mutation gate for Qwen4-35B-A3B (Track B).

Wave stamp: models: opus=W39 kimi=W39 astra=W39 carbon=W39

Pure host Python stdlib (`unittest`); zero GPU, zero SYCL compile, no engine build.
Covers all three Wave-39 tracks:
  - A1: UD-Q4_K_XL Q6_K down INT8 prefill (`B70_QWEN4_KQ_Q6_INT8_PREFILL`, `kq_pf_ok` dn==14, `launch_kq_pf_down`
        `KqDown<14, ...>` on both `byte_slots` paths, `qwen4_graph.hpp` `kq_i8` Lossless/VerifyScope gate).
  - A2: XeBit4 wide-verify grouped MoE (`B70_QWEN4_WIDE_VERIFY_XB_MOE`, strict wide/vmode/Lossless/tp/queue/XeBit4/
        fused_moe_gu/M=16..64 gate, `reuse_rot` and `shexp` `X_rot` safety).
  - A3: XeBit4 wide-verify `HeadQ8P` (`B70_QWEN4_WIDE_VERIFY_HEAD_Q8P` in `qwen4_wide_verify_p3.hpp`, per-tile offset
        pointers with `lsc_load_2d` height 15 for N=248,320, preconditions, `qwen4_graph.hpp` wiring before
        `try_wide_verify_dense`).
  - No `B70_XE_LPG` leakage (`#ifndef B70_XE_LPG` guards matching existing headers).
  - Offline truth-table & mutation self-tests proving the checkers catch flipped defaults, dropped Lossless/tp==1
    guards, broken byte_slots dispatch, broken `reuse_rot`/`shexp` guards, and broken `HeadQ8P` wiring.

Track A source markers are strict under `--require-track-a` (or `W39_REQUIRE_TRACK_A=1`), as run by CI.
A bare run without `--require-track-a` runs all offline simulation/mutation tests strictly and prints
`TRACK_A_PENDING_NOTE` for Track A source markers not yet on disk.
"""
from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "arcane" / "src" / "models"
KQ_HEADER = MODELS / "qwen4_kq_prefill_fast.hpp"
P3_HEADER = MODELS / "qwen4_wide_verify_p3.hpp"
XB_HEADER = MODELS / "qwen4_wide_verify_xb.hpp"
XB_MOE_HEADER = MODELS / "qwen4_xebit4_moe_fast.hpp"
GRAPH_HEADER = MODELS / "qwen4_graph.hpp"

A1_FLAG = "B70_QWEN4_KQ_Q6_INT8_PREFILL"
A2_FLAG = "B70_QWEN4_WIDE_VERIFY_XB_MOE"
A3_FLAG = "B70_QWEN4_WIDE_VERIFY_HEAD_Q8P"
GGML_Q6_K = 14
GGML_Q5_K = 13


# ---------------------------------------------------------------------------
# C++ lexical / structural helpers (comment-stripped text keeps raw offsets).
# ---------------------------------------------------------------------------

def strip_cpp_comments(text: str) -> str:
    """Strip C++ comments, preserving byte offsets and newlines for preprocessor/offset mapping."""
    pattern = r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|/\*.*?\*/|//[^\n]*'
    def repl(m: re.Match[str]) -> str:
        if m.group(1) is not None:
            return m.group(1)
        return re.sub(r"[^\n]", " ", m.group(0))
    return re.sub(pattern, repl, text, flags=re.S)


def norm_code(text: str) -> str:
    return re.sub(r"\s+", " ", strip_cpp_comments(text)).strip()


def compact_code(text: str) -> str:
    return re.sub(r"\s+", "", strip_cpp_comments(text))


def _paren_end(code: str, p: int) -> int:
    depth = 0
    for i in range(p, len(code)):
        if code[i] == "(":
            depth += 1
        elif code[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    raise AssertionError(f"unbalanced parens at offset {p}")


def _brace_end(code: str, start: int) -> int:
    depth = 0
    for i in range(start, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise AssertionError(f"unbalanced braces at offset {start}")


def _brace_span(code: str, at: int, start: int) -> str:
    return code[at:_brace_end(code, start)]


def _try_func_span(code: str, sig_regex: str) -> tuple[int, int, str] | None:
    m = re.search(sig_regex + r"[^{;]*\{", code)
    if not m:
        return None
    start = code.rfind("{", 0, m.end())
    end = _brace_end(code, start)
    return m.start(), end, code[m.start():end]


def _try_func_block(text: str, sig_regex: str) -> str | None:
    sp = _try_func_span(strip_cpp_comments(text), sig_regex)
    return sp[2] if sp else None


def extract_func_block(text: str, sig_regex: str) -> str:
    blk = _try_func_block(text, sig_regex)
    if blk is None:
        raise AssertionError(f"function signature not found: {sig_regex!r}")
    return blk


def _all_if_conds_and_spans(code: str) -> list[tuple[int, int, int, str]]:
    """Return (cond_start, stmt_end, body_start_or_-1, cond_text) for every braced/unbraced `if (...)`."""
    out: list[tuple[int, int, int, str]] = []
    for m in re.finditer(r"\bif\s*\(", code):
        po = code.find("(", m.start())
        try:
            pe = _paren_end(code, po)
        except AssertionError:
            continue
        j = pe
        while j < len(code) and code[j].isspace():
            j += 1
        if j < len(code) and code[j] == "{":
            try:
                se = _brace_end(code, j)
            except AssertionError:
                continue
            out.append((po + 1, se, j, code[po + 1:pe - 1]))
        else:
            semi = code.find(";", j)
            if semi < 0:
                continue
            out.append((po + 1, semi + 1, -1, code[po + 1:pe - 1]))
    return out


def enclosing_if_conditions_from(all_ifs: list[tuple[int, int, int, str]], pos: int) -> list[str]:
    hits: list[tuple[int, str]] = []
    for cs, se, _bs, cond in all_ifs:
        if cs <= pos <= se:
            hits.append((cs, cond))
    hits.sort(key=lambda x: x[0])
    return [c for _cs, c in hits]


def enclosing_if_conditions(code: str, pos: int) -> list[str]:
    """Innermost-last list of `if` condition strings whose header or controlled statement encloses `pos`."""
    return enclosing_if_conditions_from(_all_if_conds_and_spans(code), pos)


def innermost_block_around(code: str, pos: int) -> tuple[int, int, str]:
    """Return (open_brace, close_brace+1, text) of the innermost `{ ... }` enclosing `pos`."""
    opens: list[int] = []
    i = 0
    while i < pos:
        c = code[i]
        if c == "{":
            opens.append(i)
        elif c == "}" and opens:
            opens.pop()
        i += 1
    if not opens:
        return 0, len(code), code
    o = opens[-1]
    e = _brace_end(code, o)
    return o, e, code[o:e]


def _all_func_spans(code: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"\)[^{;]*\{", code):
        hstart = code.rfind("}", 0, m.start())
        hstart2 = code.rfind(";", 0, m.start())
        cut = max(hstart, hstart2)
        header = code[cut + 1:m.start()]
        if re.search(r"\b(if|for|while|switch|catch)\b", header):
            continue
        o = code.find("{", m.start())
        try:
            e = _brace_end(code, o)
        except AssertionError:
            continue
        spans.append((m.start(), e))
    return spans


def innermost_func_span_from(spans: list[tuple[int, int]], code: str, pos: int) -> tuple[int, int, str]:
    best: tuple[int, int] | None = None
    for s, e in spans:
        if s < pos < e and (best is None or s >= best[0]):
            best = (s, e)
    if best is not None:
        return best[0], best[1], code[best[0]:best[1]]
    return innermost_block_around(code, pos)


def innermost_func_span(code: str, pos: int) -> tuple[int, int, str]:
    """Innermost enclosing function body span (fallback: innermost brace block)."""
    return innermost_func_span_from(_all_func_spans(code), code, pos)


# ---------------------------------------------------------------------------
# Preprocessor `B70_XE_LPG` guard tracking.
# ---------------------------------------------------------------------------

def lpg_excluded_at(text: str, pos: int) -> bool:
    """True iff `text` at `pos` is inside the branch excluded when `B70_XE_LPG` is defined (`#ifndef B70_XE_LPG`)."""
    stack: list[bool | None] = []
    for raw in text[:pos].splitlines():
        ln = raw.strip()
        if not ln.startswith("#"):
            continue
        m = re.match(r"#\s*(\w+)\s*(.*)", ln)
        if not m:
            continue
        d, arg = m.group(1), m.group(2)
        is_lpg = bool(re.search(r"\bB70_XE_LPG\b", arg))
        if d in ("if", "ifdef", "ifndef"):
            val: bool | None = None
            if is_lpg:
                val = (d == "ifdef")  # active first branch when LPG defined
                if d == "if" and "!" in arg.split("B70_XE_LPG")[0]:
                    val = not val
                if d == "ifndef":
                    val = False
            stack.append(val)
        elif d == "elif":
            if stack:
                stack[-1] = None
        elif d == "else":
            if stack:
                prev = stack[-1]
                stack[-1] = (not prev) if prev is not None else None
        elif d == "endif":
            if stack:
                stack.pop()
    for v in reversed(stack):
        if v is not None:
            return not v
    return False  # unguarded code is compiled on LPG (not excluded)


def preproc_balanced(text: str) -> bool:
    depth = 0
    for raw in text.splitlines():
        s = raw.strip()
        if re.match(r"#\s*(if|ifdef|ifndef)\b", s):
            depth += 1
        elif re.match(r"#\s*endif\b", s):
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


# ---------------------------------------------------------------------------
# Env flag default-true checks (b70::env_flag("...", true) or exact-"0" negation).
# ---------------------------------------------------------------------------

def _env_stmt_default_true(stmt_c: str, env: str) -> bool:
    e = re.escape(env)
    if re.search(rf'env_flag\("{e}",true\)', stmt_c):
        return True
    return False


def _exact0_body_ok(fn_c: str, env: str) -> bool:
    e = re.escape(env)
    if f'getenv("{env}")' not in fn_c:
        return False
    pats = [
        r"return!\(([A-Za-z_]\w*)&&\1\[0\]=='0'&&\1\[1\]=='\\0'\)",
        r'returnstrcmp\([A-Za-z_]\w*,"0"\)!=0',
        rf'return!\(![A-Za-z_]\w*\|\|strcmp\([A-Za-z_]\w*,"0"\)==0\)',
        r'return[A-Za-z_]\w*&&std::string_view\([A-Za-z_]\w*\)!="0"',
    ]
    return any(re.search(p, fn_c) for p in pats) or bool(
        re.search(rf'getenv\("{e}"\)[^;]{{0,160}}', fn_c) and "true" in fn_c and '"0"' in fn_c and "!=" in fn_c
    )


def env_flag_default_true_ok(text: str, env: str) -> bool:
    code = strip_cpp_comments(text)
    needle = f'"{env}"'
    pos = 0
    while True:
        idx = code.find(needle, pos)
        if idx < 0:
            break
        # Enclosing statement
        s0 = max(code.rfind(";", 0, idx), code.rfind("{", 0, idx), code.rfind("}", 0, idx)) + 1
        s1 = code.find(";", idx)
        stmt_c = re.sub(r"\s+", "", code[s0:(s1 + 1 if s1 >= 0 else idx + 200)])
        if _env_stmt_default_true(stmt_c, env):
            return True
        # Inline single-statement env check inside a larger expression (e.g. `return ::b70::env_flag("ENV", true) && ...`)
        win_c = re.sub(r"\s+", "", code[max(0, idx - 120):idx + 120])
        if _env_stmt_default_true(win_c, env):
            return True
        # getenv exact-"0" pattern in enclosing function
        _o, _e, fn = innermost_func_span(code, idx)
        if _exact0_body_ok(re.sub(r"\s+", "", fn), env):
            return True
        pos = idx + len(needle)
    return False


# ---------------------------------------------------------------------------
# Boolean expression conversion + truth-table helpers.
# ---------------------------------------------------------------------------

_PY_RESERVED = {"and", "or", "not", "True", "False"}


def _sub_innermost_calls(expr: str, name_regex: str, repl: str) -> str:
    """Replace calls `ns::name(args...)` (balanced parens, any nesting) where `name_regex` matches the simple name."""
    bare = name_regex
    pat = re.compile(rf"(?:::)?(?:[A-Za-z_]\w*::)*({bare})\s*\(")
    out = expr
    for _ in range(64):
        changed = False
        pos = 0
        pieces: list[str] = []
        while True:
            m = pat.search(out, pos)
            if not m:
                pieces.append(out[pos:])
                break
            po = out.find("(", m.start())
            try:
                pe = _paren_end(out, po)
            except AssertionError:
                pieces.append(out[pos:])
                pos = len(out)
                break
            pieces.append(out[pos:m.start()])
            pieces.append(repl)
            pos = pe
            changed = True
        new = "".join(pieces)
        out = new
        if not changed:
            break
    return out


def _cpp_ops_to_py(s: str) -> str:
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"\btrue\b", "True", s)
    s = re.sub(r"\bfalse\b", "False", s)
    return s


def _substitute_extras(py: str, known: set[str]) -> tuple[str, dict[str, bool]]:
    """Replace remaining C++ calls and member/namespace expressions with clean Python bool variables bound True."""
    extra_env: dict[str, bool] = {}
    call_pat = re.compile(r"(?:::)?(?:[A-Za-z_]\w*::)*[A-Za-z_]\w*\s*\(")
    out: list[str] = []
    pos = 0
    idx = 0
    while True:
        m = call_pat.search(py, pos)
        if not m:
            out.append(py[pos:])
            break
        # Check identifier immediately before '(' is not a known python keyword/call
        po = py.find("(", m.start())
        ident_m = re.search(r"([A-Za-z_]\w*)\s*$", py[:po])
        name = ident_m.group(1) if ident_m else ""
        if name in ("and", "or", "not"):
            out.append(py[pos:po + 1])
            pos = po + 1
            continue
        pe = _paren_end(py, po)
        v = f"EX_CALL_{idx}"
        idx += 1
        extra_env[v] = True
        out.append(py[pos:m.start()])
        out.append(v)
        pos = pe
    py2 = "".join(out)
    chain_pat = re.compile(r"\b[A-Za-z_]\w*(?:(?:::|\.)[A-Za-z_]\w*)*\b")
    res: list[str] = []
    last = 0
    for m in chain_pat.finditer(py2):
        tok = m.group(0)
        last_part = re.split(r"::|\.", tok)[-1]
        if tok in known or tok in _PY_RESERVED or last_part in known:
            continue
        v = "EX_" + re.sub(r"[^A-Za-z0-9_]", "_", tok).strip("_")
        if v not in extra_env:
            extra_env[v] = True
        res.append(py2[last:m.start()])
        res.append(v)
        last = m.end()
    res.append(py2[last:])
    return "".join(res), extra_env


def _lsc_load_2d_surface_heights(code: str) -> list[str]:
    """Return compact 3rd runtime argument (surface height) of each `lsc_load_2d<T...>(surf, w, h, ...)` call."""
    out: list[str] = []
    for m in re.finditer(r"\blsc_load_2d\b", code):
        # find matching '<...>' if template instantiation
        i = m.end()
        while i < len(code) and code[i].isspace():
            i += 1
        if i < len(code) and code[i] == "<":
            d = 0
            while i < len(code):
                if code[i] == "<": d += 1
                elif code[i] == ">":
                    d -= 1
                    if d == 0:
                        i += 1
                        break
                i += 1
        while i < len(code) and code[i].isspace():
            i += 1
        if i >= len(code) or code[i] != "(":
            continue
        try:
            pe = _paren_end(code, i)
        except AssertionError:
            continue
        arg_str = code[i + 1:pe - 1]
        args, buf, d = [], [], 0
        for ch in arg_str:
            if ch in "(<[": d += 1
            elif ch in ")]>": d -= 1
            if ch == "," and d == 0:
                args.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        args.append("".join(buf))
        if len(args) >= 3:
            out.append(re.sub(r"\s+", "", args[2]))
    return out


def local_bool_defs(scope_code: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in re.finditer(r"\b(?:static\s+)?(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", scope_code):
        out[m.group(1)] = m.group(2).strip()
    return out


def expand_local_bools(cond: str, scope_code: str, depth: int = 4) -> str:
    defs = local_bool_defs(scope_code)
    cur = cond
    for _ in range(depth):
        changed = False
        for name, expr in defs.items():
            if re.search(rf"\b{re.escape(name)}\b", cur):
                new = re.sub(rf"\b{re.escape(name)}\b", f"({expr})", cur)
                if new != cur:
                    cur = new
                    changed = True
        if not changed:
            break
    return cur


def inline_bool_helpers(cond: str, sources: list[str]) -> str:
    """Inline small pure boolean helper calls (e.g. `wide_verify_xb_moe(q, M, wide)` or `head_q8p_enabled()`)."""
    helpers: dict[str, tuple[list[str], str]] = {}
    for src in sources:
        code = strip_cpp_comments(src)
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:const\s*)?(?:noexcept\s*)?\{", code):
            name = m.group(1)
            if name in ("if", "for", "while", "switch", "catch") or name.startswith("launch_"):
                continue
            o = code.find("{", m.end() - 1)
            try:
                e = _brace_end(code, o)
            except AssertionError:
                continue
            body = code[o:e]
            if len(body) > 2500 or "parallel_for" in body or "prof_emit" in body:
                continue
            rm = re.search(r"\breturn\s+([^;]+);", body)
            if not rm:
                continue
            ret = rm.group(1).strip()
            if not any(k in ret for k in ("env_flag", "&&", "||", "enabled", "quality_mode", "dn ==", "M >=")):
                continue
            params = []
            for p in m.group(2).split(","):
                p = p.strip()
                if not p or p == "void":
                    continue
                toks = re.findall(r"[A-Za-z_]\w*", p)
                if toks:
                    params.append(toks[-1])
            helpers.setdefault(name, (params, ret))
    out = cond
    pat = re.compile(r"(?:::)?(?:[A-Za-z_]\w*::)*\b([A-Za-z_]\w*)\s*\(")
    for _ in range(4):
        changed = False
        for m in list(pat.finditer(out)):
            name = m.group(1)
            if name not in helpers:
                continue
            if m.start() > 0 and out[m.start() - 1] in ".>":
                continue
            p = out.find("(", m.start())
            try:
                pe = _paren_end(out, p)
            except AssertionError:
                continue
            arg_str = out[p + 1:pe - 1]
            # split top-level commas
            args, buf, d = [], [], 0
            for ch in arg_str:
                if ch in "(<[":
                    d += 1
                elif ch in ")>]":
                    d -= 1
                if ch == "," and d == 0:
                    args.append("".join(buf).strip())
                    buf = []
                else:
                    buf.append(ch)
            if "".join(buf).strip():
                args.append("".join(buf).strip())
            params, ret = helpers[name]
            sub = ret
            for f, a in zip(params, args):
                sub = re.sub(rf"\b{re.escape(f)}\b", f"({a})", sub)
            out = out[:m.start()] + f"({sub})" + out[pe:]
            changed = True
            break
        if not changed:
            break
    return out


def compile_bool_cond(expr_c: str, known_vars: set[str], extra_names: dict[str, str] | None = None
                      ) -> tuple[object, dict[str, str]]:
    """Convert a compact C++ boolean expression (known atoms already substituted) into a Python callable."""
    py = _cpp_ops_to_py(expr_c)
    idents = set(re.findall(r"\b[A-Za-z_]\w*\b", py))
    unknown = idents - known_vars - _PY_RESERVED
    mapping = dict(extra_names or {})
    env_names = set(known_vars)
    for u in unknown:
        # map leftover identifiers to dedicated EXTRA variables (bound True in baseline tests)
        v = mapping.get(u, f"EX_{u}")
        mapping[u] = v
        py = re.sub(rf"\b{re.escape(u)}\b", v, py)
        env_names.add(v)
    # strip stray C++ syntax leftovers check: only allow chars/identifiers valid in Python expressions
    code_obj = compile(py, "<cond>", "eval")
    return code_obj, mapping, env_names  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# A1 checkers.
# ---------------------------------------------------------------------------

def _flag_atom_decl_ok(fn_code: str, file_code: str, ident: str, env: str) -> bool:
    """Verify identifier `ident` used as flag boolean in an expression traces to default-true `env`."""
    # Local bool variable declaration inside fn_code
    for m in re.finditer(rf"\b(?:const\s+)?bool\s+{re.escape(ident)}\s*=\s*([^;]+);", fn_code):
        stmt_c = compact_code(m.group(1))
        if f'env_flag("{env}",true)' in stmt_c and "false" not in stmt_c.split(f'"{env}"')[-1][:8]:
            return True
        if _exact0_body_ok(compact_code(m.group(1)) + "return" + compact_code(m.group(1)), env):
            return True
        # local `const char* s = getenv("ENV"); const bool x = !(...)` multi-stmt case handled via fn_c below
    # Local non-bool `const char*` or static var then bool: check enclosing fn block
    fn_c = compact_code(fn_code)
    if _exact0_body_ok(fn_c, env) and re.search(rf"\b{re.escape(ident)}\b", fn_code):
        # only if ident isn't derived from inverted check like `s && s[0]=='0'` positively without negation
        if not re.search(rf"\b{re.escape(ident)}\s*=\s*\w+\s*&&\s*\w+\[0\]\s*==\s*'0'", fn_code):
            return True
    # Helper function `ident()` in file_code
    for m in re.finditer(rf"\b{re.escape(ident)}\s*\(\s*\)\s*(?:const\s*)?(?:noexcept\s*)?\{{", file_code):
        o = file_code.find("{", m.start())
        try:
            e = _brace_end(file_code, o)
        except AssertionError:
            continue
        blk = file_code[m.start():e]
        if env_flag_default_true_ok(blk, env):
            return True
    return False


def check_kq_pf_ok_logic(text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(text)
    sp = _try_func_span(code, r"\bkq_pf_ok\s*\([^)]*\)")
    if not sp:
        return ["A1: kq_pf_ok not found in qwen4_kq_prefill_fast.hpp"]
    fn = sp[2]
    fn_c = re.sub(r"\s+", "", fn)
    if "KqBufs::fits(top_k)" not in fn_c:
        fails.append("A1: kq_pf_ok does not require KqBufs::fits(top_k)")
    rm = re.search(r"\breturn\s+([^;]+);", fn)
    if not rm:
        fails.append("A1: kq_pf_ok has no simple return expression")
        return fails
    expr_c = re.sub(r"\s+", "", rm.group(1))
    if "KqBufs::fits(top_k)" not in expr_c:
        fails.append("A1: kq_pf_ok return expression omits KqBufs::fits(top_k)")
    expr = re.sub(r'(?:[A-Za-z_]\w*::)*env_flag\("' + A1_FLAG + r'",\s*true\)', "FLAG", expr_c)
    expr = expr.replace("KqBufs::fits(top_k)", "TOPOK")
    expr = re.sub(r"(?:[A-Za-z_]\w*::)+", "", expr)  # drop namespace qualifiers
    expr = _cpp_ops_to_py(expr)
    py_names = set(re.findall(r"\b[A-Za-z_]\w*\b", expr)) - _PY_RESERVED
    unknown = py_names - {"gu", "dn", "top_k", "TOPOK", "FLAG"}
    flag_idents: set[str] = set()
    for u in list(unknown):
        # u might be `ident` from `ident()` after namespace stripping (still has `()` in expr -> identifier u)
        if not _flag_atom_decl_ok(fn, code, u, A1_FLAG):
            fails.append(f"A1: kq_pf_ok unknown/unverified flag atom `{u}` for {A1_FLAG}")
        else:
            flag_idents.add(u)
        expr = re.sub(rf"\b{re.escape(u)}\b(?:\s*\(\s*\))?", "FLAG", expr)
    try:
        obj = compile(expr, "<kq_pf_ok>", "eval")
    except SyntaxError as ex:
        fails.append(f"A1: kq_pf_ok return expression not evaluable: {ex}")
        return fails

    def ref(gu: int, dn: int, top_ok: bool, flag_on: bool) -> bool:
        return (gu in (12, 13)) and top_ok and (dn == GGML_Q5_K or (dn == GGML_Q6_K and flag_on))

    for gu in (11, 12, 13, 14):
        for dn in (12, 13, 14, 15):
            for top_ok in (False, True):
                for flag_on in (False, True):
                    got = bool(eval(obj, {"__builtins__": {}},
                                   {"gu": gu, "dn": dn, "top_k": 8, "TOPOK": top_ok, "FLAG": flag_on}))
                    want = ref(gu, dn, top_ok, flag_on)
                    if got != want:
                        fails.append(
                            f"A1: kq_pf_ok(gu={gu}, dn={dn}, fits={top_ok}, flag={flag_on}) = {got}, want {want}"
                        )
                        break
    return fails


def check_launch_kq_pf_down(text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(text)
    sp = _try_func_span(code, r"\blaunch_kq_pf_down\s*\([^)]*\)")
    if not sp:
        return ["A1: launch_kq_pf_down not found"]
    fn = sp[2]
    m = re.search(r"\bif\s*\(\s*byte_slots\s*\)", fn)
    if not m:
        return ["A1: launch_kq_pf_down missing `if (byte_slots)`"]
    b1 = code.find("{", sp[0] + m.end())
    b1_rel = b1 - sp[0]
    if b1_rel < 0 or b1_rel >= len(fn):
        return ["A1: byte_slots block braces not found"]
    e1 = _brace_end(fn, b1_rel)
    true_body = fn[b1_rel:e1]
    after = e1
    while after < len(fn) and fn[after].isspace():
        after += 1
    if not fn.startswith("else", after):
        return ["A1: launch_kq_pf_down byte_slots `else` branch missing"]
    b2 = fn.find("{", after + 4)
    if b2 < 0:
        return ["A1: byte_slots else block braces missing"]
    e2 = _brace_end(fn, b2)
    false_body = fn[b2:e2]

    for label, body, ksuffix in (("byte_slots=true", true_body, "true"), ("byte_slots=false", false_body, "false")):
        bc = compact_code(body)
        body_ifs = _all_if_conds_and_spans(body)
        pat14 = rf"KqDown<14,{ksuffix}>"
        pat14_raw = rf"KqDown\s*<\s*14\s*,\s*{ksuffix}\s*>"
        pos14 = [mm.start() for mm in re.finditer(pat14, bc)]
        if not pos14:
            fails.append(f"A1: launch_kq_pf_down {label} missing KqDown<14, {ksuffix}>")
        else:
            guarded = False
            for mm in re.finditer(pat14_raw, body):
                # compact vs raw offsets differ; compute position in body raw code
                raw_pos = mm.start()
                conds = [compact_code(c) for c in enclosing_if_conditions_from(body_ifs, raw_pos)]
                if any(re.search(r"\btype==14\b", c) for c in conds):
                    guarded = True
                # `if (type == 13) ... else <here>` under kq_pf_check restriction to {13, 14}
                for cs2, se2, _bs2, c2 in body_ifs:
                    if "type==13" in compact_code(c2) and se2 <= raw_pos:
                        after_i = se2
                        while after_i < len(body) and body[after_i].isspace():
                            after_i += 1
                        if body.startswith("else", after_i):
                            j = after_i + 4
                            while j < len(body) and body[j].isspace():
                                j += 1
                            if j < len(body) and body[j] == "{":
                                try:
                                    ee = _brace_end(body, j)
                                    if j <= raw_pos <= ee:
                                        guarded = True
                                except AssertionError:
                                    pass
                            else:
                                semi2 = body.find(";", j)
                                if semi2 >= 0 and j <= raw_pos <= semi2 + 1:
                                    guarded = True
                # switch (type) case 14: fallback
                cpos = len(re.sub(r"\s+", "", body[:raw_pos]))
                last_case = bc.rfind("case", 0, cpos)
                if last_case >= 0 and bc[last_case:cpos].startswith("case14:"):
                    between = bc[last_case + 6:cpos]
                    if "break;" not in between and ";" not in between:
                        guarded = True
            if not guarded:
                fails.append(f"A1: KqDown<14, {ksuffix}> in {label} is not gated on `type == 14`")
        if f"KqDown<13,{ksuffix}>" not in bc:
            fails.append(f"A1: launch_kq_pf_down {label} dropped existing KqDown<13, {ksuffix}> path")
    return fails


def check_a1_graph_kq_i8(graph_text: str) -> list[str]:
    code = strip_cpp_comments(graph_text)
    m = re.search(r"\b(?:const\s+)?bool\s+kq_i8\s*=\s*([^;]+);", code)
    if not m:
        return ["A1: kq_i8 declaration not found in qwen4_graph.hpp"]
    rhs = m.group(1).strip()
    # inline local `approx` definition if referenced
    am = None
    for cand in re.finditer(r"\b(?:const\s+)?bool\s+approx\s*=\s*([^;]+);", code[:m.start()]):
        am = cand
    if am and re.search(r"\bapprox\b", rhs):
        rhs = re.sub(r"\bapprox\b", f"({am.group(1).strip()})", rhs)
    cc = re.sub(r"\s+", "", rhs)
    cc = re.sub(r"(?:::)?(?:[A-Za-z_]\w*::)*verify_mode_on\(\)", "verify_mode_on()", cc)
    cc = _sub_innermost_calls(cc, r"kq_pf_ok", "PF_OK")
    cc = cc.replace("quality_mode!=QualityMode::Lossless", "NOT_LL")
    cc = cc.replace("!verify_mode_on()", "NOT_VMODE").replace("!(verify_mode_on())", "NOT_VMODE")
    py = _cpp_ops_to_py(cc).strip()
    allowed = {"NOT_LL", "NOT_VMODE", "PF_OK", "VMODE", "and", "or", "not", "True", "False"}
    ids = set(re.findall(r"\b[A-Za-z_]\w*\b", py))
    unknown = ids - allowed
    for u in unknown:
        py = re.sub(rf"\b{re.escape(u)}\b", f"EX_{u}", py)
    try:
        obj = compile(py, "<kq_i8>", "eval")
    except SyntaxError as ex:
        return [f"A1: kq_i8 expression not evaluable: {ex} ({py})"]

    def run(nl: bool, nvm: bool, pf: bool, extra: bool = True) -> bool:
        env = {"NOT_LL": nl, "NOT_VMODE": nvm, "PF_OK": pf, "VMODE": (not nvm)}
        for u in unknown:
            env[f"EX_{u}"] = extra
        return bool(eval(obj, {"__builtins__": {}}, env))

    fails: list[str] = []
    if not run(True, True, True):
        fails.append("A1: kq_i8 false when Lossless!=quality & !verify_mode_on & kq_pf_ok all hold")
    if run(False, True, True):
        fails.append("A1: kq_i8 True in Lossless mode (missing quality_mode != QualityMode::Lossless gate)")
    if run(True, False, True):
        fails.append("A1: kq_i8 True under verify_mode_on() (missing !verify_mode_on() gate)")
    if run(True, True, False):
        fails.append("A1: kq_i8 ignores kq_pf_ok gate")
    # Must remain wired to both gate_up and down launches
    c_all = compact_code(graph_text)
    if "kq_i8" not in c_all or not re.search(r"if\s*\(\s*kq_i8\s*\)", code):
        # also allow ternary `kq_i8 ? launch_kq_pf_gate_up...`
        if "kq_i8?xw::launch_kq_pf_gate_up" not in c_all and "kq_i8?launch_kq_pf_gate_up" not in c_all:
            fails.append("A1: kq_i8 is not used to select gate_up/down INT8 path")
    return fails


# ---------------------------------------------------------------------------
# A2 checkers.
# ---------------------------------------------------------------------------

def _all_flag_fn_names(sources: list[str], env: str) -> set[str]:
    names: set[str] = set()
    for src in sources:
        code = strip_cpp_comments(src)
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\([^)]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{", code):
            if m.group(1) in ("if", "for", "while", "switch"):
                continue
            o = code.find("{", m.end() - 1)
            try:
                e = _brace_end(code, o)
            except AssertionError:
                continue
            if env in code[o:e]:
                names.add(m.group(1))
        for m in re.finditer(r"\bauto\s+([A-Za-z_]\w*)\s*=\s*\[", code):
            o = code.find("{", m.end())
            if o < 0:
                continue
            try:
                e = _brace_end(code, o)
            except AssertionError:
                continue
            if env in code[o:e]:
                names.add(m.group(1))
    return names


def a2_gate_truth_ok(cond_c: str, flag_fn_names: set[str] | None = None) -> tuple[bool, str]:
    """Truth-table verify that a compact candidate condition positively requires every A2 guard."""
    c = cond_c
    c = re.sub(r"(?:::)?(?:[A-Za-z_]\w*::)*env_flag\(\"" + A2_FLAG + r"\",\s*true\)", "FLAG", c)
    for fnm in (flag_fn_names or set()):
        c = _sub_innermost_calls(c, re.escape(fnm), "FLAG")
    c = _sub_innermost_calls(c, r"wide_verify_xb", "__WVX_PLACEHOLDER__")
    wvx_exp = "(wide&&NOT_LL&&VMODE&&(tp==1)&&INORDER)"
    c = c.replace("__WVX_PLACEHOLDER__", wvx_exp)
    for v in ("q", "M"):
        c = re.sub(rf"\(\s*{v}\s*\)", v, c)
    c = c.replace("quality_mode==QualityMode::Lossless", "(!NOT_LL)")
    c = c.replace("quality_mode!=QualityMode::Lossless", "NOT_LL")
    c = c.replace("q.is_in_order()", "INORDER")
    c = c.replace("cfg.is_xebit4_hf", "XBHF")
    c = c.replace("lw.fused_moe_gu", "FUSED_GU")
    c = c.replace("lw.w_gate_exps.type", "T_GU")
    c = c.replace("lw.w_down_exps.type", "T_DN")
    c = c.replace("GGML_XEBIT4", "T_XB_CONST")
    c = re.sub(r"(?:::)?(?:[A-Za-z_]\w*::)*verify_mode_on\(\)", "VMODE", c)
    c = re.sub(r"\bvmode\b", "VMODE", c)
    py = _cpp_ops_to_py(c).strip()
    known = {"FLAG", "NOT_LL", "INORDER", "XBHF", "FUSED_GU", "VMODE", "wide", "tp", "M",
             "T_GU", "T_DN", "T_XB_CONST"}
    py, extra_keys_map = _substitute_extras(py, known)
    extra_keys = sorted(extra_keys_map.keys())
    try:
        obj = compile(py, "<a2_gate>", "eval")
    except SyntaxError as ex:
        return False, f"condition compile failed: {ex} ({py})"
    if "FLAG" not in py:
        return False, "candidate condition does not depend on XB_MOE flag"

    def run(extras: dict[str, bool], flag: bool = True, wide: bool = True, vmode: bool = True,
            not_ll: bool = True, tp: int = 1, inorder: bool = True, xbhf: bool = True,
            fgu: bool = True, m: int = 32) -> bool:
        env = {
            "FLAG": flag, "wide": wide, "VMODE": vmode, "NOT_LL": not_ll, "tp": tp,
            "INORDER": inorder, "XBHF": xbhf, "FUSED_GU": fgu, "M": m,
            "T_GU": 999, "T_DN": 999, "T_XB_CONST": 999,
        }
        env.update(extras)
        return bool(eval(obj, {"__builtins__": {}}, env))

    all_false = {k: False for k in extra_keys}
    all_true = {k: True for k in extra_keys}
    base_extras = None
    candidates_ex = [all_false, all_true]
    if 2 < len(extra_keys) <= 8:
        import itertools
        for bits in itertools.islice(itertools.product((False, True), repeat=len(extra_keys)), 256):
            candidates_ex.append(dict(zip(extra_keys, bits)))
    for ex in candidates_ex:
        if run(ex):
            base_extras = ex
            break
    if base_extras is None:
        return False, f"no baseline assignment makes gate True ({py})"

    # Contexts for rejection tests: mask-resistant across extra guard booleans.
    rej_contexts: list[dict[str, bool]] = []
    for ctx in (base_extras, all_false, all_true):
        if not any(ctx == c0 for c0 in rej_contexts):
            rej_contexts.append(ctx)

    flips = [
        ("flag=0 disables", "flag", False),
        ("wide=False rejected", "wide", False),
        ("vmode=False rejected", "vmode", False),
        ("Lossless rejected (quality_mode != Lossless required)", "not_ll", False),
        ("in-order queue required", "inorder", False),
        ("cfg.is_xebit4_hf required", "xbhf", False),
        ("lw.fused_moe_gu required", "fgu", False),
    ]
    for label, field, val in flips:
        for ctx in rej_contexts:
            if run(ctx, **{field: val}):
                return False, f"{label}: accepted under extra context ({py})"
    for bad_tp in (2, 4):
        for ctx in rej_contexts:
            if run(ctx, tp=bad_tp):
                return False, f"tp={bad_tp} rejected check failed (tp == 1 required) ({py})"
    for m_val in (8, 15, 16, 17, 32, 63, 64, 65, 80):
        want_m = (16 <= m_val <= 64)
        if run(base_extras, m=m_val) != want_m:
            return False, f"M={m_val} gate gave {not want_m}, want {want_m} ({py})"
    return True, ""


def _call_args_raw(code: str, call_start: int) -> list[tuple[str, str]]:
    """Return list of (raw_arg, compact_arg) for call whose '(' is at/after call_start."""
    p = code.find("(", call_start)
    pe = _paren_end(code, p)
    raw = code[p + 1:pe - 1]
    parts, buf, d = [], [], 0
    for ch in raw:
        if ch in "([<": d += 1
        elif ch in ")]>": d -= 1
        if ch == "," and d == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [(a, re.sub(r"\s+", "", strip_cpp_comments(a))) for a in parts if a.strip()]


def _param_arg_index(sources: list[str], callee_name: str, param_name: str) -> int | None:
    pat = re.compile(r"\b" + re.escape(callee_name) + r"\s*\(([^)]*)\)\s*(?:const\s*)?(?:noexcept\s*)?\{")
    for src in sources:
        code = strip_cpp_comments(src)
        for m in pat.finditer(code):
            params = m.group(1).split(",")
            for i, p in enumerate(params):
                p_nodflt = p.split("=")[0]
                toks = re.findall(r"[A-Za-z_]\w*", p_nodflt)
                if toks and toks[-1] == param_name:
                    return i
    return None


def _named_arg_compact(blk_code: str, call_start: int, param_name: str, sources: list[str]) -> str | None:
    args = _call_args_raw(blk_code, call_start)
    if not args:
        return None
    idx = _param_arg_index(sources, "try_grouped_mt1", param_name) if param_name in ("reuse_rot", "rot_f32_ready") else None
    if param_name == "reuse_rot" and idx is None:
        idx = _param_arg_index(sources, "launch_xebit4_shexp_gate_up_swiglu", param_name)
    if idx is None and param_name == "reuse_rot":
        # launch_xebit4_shexp_gate_up_swiglu last arg is reuse_rot
        if blk_code[call_start:call_start + 40].find("shexp_gate_up_swiglu") >= 0:
            return args[-1][1]
        idx = len(args) - 1 if len(args) <= 14 else None
    if idx is not None and idx < len(args):
        return args[idx][1]
    return None


def _try_grouped_leaves_fwht_xrot(sources: list[str]) -> bool:
    """Verify try_grouped_mt1's `!reuse_rot` branch leaves FWHT(d_cur) in `acquire_rot_f32` (no stale X_rot)."""
    for src in sources:
        code = strip_cpp_comments(src)
        for m in re.finditer(r"\btry_grouped_mt1\s*\([^)]*\)\s*\{", code):
            o = code.find("{", m.start())
            e = _brace_end(code, o)
            fn = code[o:e]
            im = re.search(r"\bif\s*\(\s*reuse_rot\s*\)", fn)
            if not im:
                continue
            b1 = fn.find("{", im.end())
            e1 = _brace_end(fn, b1)
            after = e1
            while after < len(fn) and fn[after].isspace():
                after += 1
            if fn.startswith("else", after):
                eb = fn.find("{", after + 4)
                ee = _brace_end(fn, eb)
                eb_c = compact_code(fn[eb:ee])
                if "acquire_rot_f32" in eb_c and "launch_xebit4_fwht_f32" in eb_c and "!rot_f32_ready" in eb_c:
                    return True
    return False


def a2_rotation_and_shexp_ok(graph_code: str, rot_pos: int, sources: list[str]) -> tuple[bool, str]:
    """Verify `reuse_rot=false` (or VerifyScope-safe rotation) and `shexp` never reads a clobbered X_rot."""
    # Find innermost block around rot_pos that actually contains the grouped MoE launch.
    blk = ""
    lbo = 0
    probe = rot_pos
    for _ in range(8):
        lbo, lbe, cand = innermost_block_around(graph_code, probe)
        if "try_grouped_mt1" in cand or re.search(r"launch_[A-Za-z0-9_]*grouped[A-Za-z0-9_]*\s*\(", cand):
            blk = cand
            break
        # widen to enclosing function/lambda span
        f0, f1, _ = innermost_func_span(graph_code, probe)
        if f0 <= lbo and f1 > lbe and f1 - f0 > (lbe - lbo):
            probe = f1 - 2  # position near end of wider span
            # directly compute wider enclosing brace around lbo-1
            lbo2, lbe2, cand2 = innermost_block_around(graph_code, lbo - 1 if lbo > 0 else probe)
            if lbe2 - lbo2 <= lbe - lbo:
                break
            lbo, lbe, blk = lbo2, lbe2, cand2
            if "try_grouped_mt1" in blk:
                break
        else:
            break
    if not blk:
        return False, "A2: could not locate XB MoE grouped launch block for rotation audit"
    blk_c = compact_code(blk)

    rot_safe = False
    explicit_bad_reuse = False
    bad_rot_f32_ready = False
    if re.search(r"\bbool\s+reuse_rot\s*=\s*false\s*;", blk):
        rot_safe = True
    if "launch_xebit4_fwht_f32" in blk_c and "reuse_rot=*/false" in blk.replace(" ", ""):
        rot_safe = True

    found_grouped_call = False
    for cm in re.finditer(r"\b(try_grouped_mt1|launch_[A-Za-z0-9_]*(?:xb|xebit4|moe)grouped[A-Za-z0-9_]*)\s*\(", blk):
        found_grouped_call = True
        callee = cm.group(1)
        rr_idx = _param_arg_index(sources, callee, "reuse_rot")
        args = _call_args_raw(blk, cm.start())
        rr_arg = None
        if rr_idx is not None and rr_idx < len(args):
            rr_arg = args[rr_idx][1]
        if rr_arg is None:
            # Fallback: single-trailing-reuse_rot signature (no rot_f32_ready param in callee)
            if _param_arg_index(sources, callee, "rot_f32_ready") is None and args:
                rr_arg = args[-1][1]
        if rr_arg is not None:
            if rr_arg == "false" or ("!vmode" in rr_arg and "true" not in rr_arg) or rr_arg.startswith("false&&"):
                rot_safe = True
            elif rr_arg == "true" or ("cur_pack==CurPack::xebit_rotated" in rr_arg and "!vmode" not in rr_arg):
                explicit_bad_reuse = True
            else:
                # Wave-40: guarded FP16 rotation reuse (`CurPack::wide_rot_f16` + `wide_rot_consumer` + shexp guard).
                rr_var = rr_arg.strip()
                m_rr = re.search(rf"\bconst\s+bool\s+{re.escape(rr_var)}\s*=\s*([^;]+);", blk)
                if m_rr:
                    rhs = re.sub(r"\s+", "", m_rr.group(1))
                    if (
                        "wide_rot_consumer(" in rhs
                        and ("shexp_gu_done||!lw.has_shexp" in rhs)
                        and ("cur_pack==CurPack::xebit_rotated" not in rhs)
                        and (
                            "cur_pack==CurPack::wide_rot_f16" in rhs
                            or (
                                "hc_rot_f16" in rhs
                                and re.search(
                                    r"\bbool\s+hc_rot_f16\s*=\s*cur_pack\s*==\s*CurPack::wide_rot_f16\s*;",
                                    graph_code,
                                )
                            )
                        )
                    ):
                        rot_safe = True
        r32_idx = _param_arg_index(sources, callee, "rot_f32_ready")
        if r32_idx is not None and r32_idx < len(args):
            r32_arg = args[r32_idx][1]
            if r32_arg == "true":
                bad_rot_f32_ready = True

    if not found_grouped_call and "reuse_rot" not in blk_c:
        # Self-contained block with no X_rot reuse argument at all
        rot_safe = True

    # shexp audit in enclosing MoE function scope.
    func_spans = _all_func_spans(graph_code)
    enclosing_scopes = [(s, e, graph_code[s:e]) for s, e in func_spans if s <= rot_pos < e]
    enclosing_scopes.sort(key=lambda x: (x[1] - x[0]), reverse=True)
    moe_scope = graph_code
    for s, e, t in enclosing_scopes:
        if "shexp_gu_done" in t or "launch_xebit4_shexp_gate_up_swiglu" in t or "xb_shexp" in t:
            moe_scope = t
            break
    else:
        for _s, _e, t in enclosing_scopes:
            moe_scope = t

    shexp_safe = False
    reasons: list[str] = []

    shexp_swiglu = list(re.finditer(r"\blaunch_xebit4_shexp_gate_up_swiglu\s*\(", moe_scope))
    def swiglu_reuse_arg(pos: int) -> str:
        a = _call_args_raw(moe_scope, pos)
        return a[-1][1] if a else "false"
    lambda_spans = []
    for lm0 in re.finditer(r"\bauto\s+\w+\s*=\s*\[[^\]]*\][^{]*\{", moe_scope):
        lo0 = moe_scope.find("{", lm0.end() - 1)
        lambda_spans.append((lm0.start(), _brace_end(moe_scope, lo0)))
    for sm in shexp_swiglu:
        if any(a <= sm.start() < b for a, b in lambda_spans):
            continue  # lambda body: execution order checked in Case B
        rr = swiglu_reuse_arg(sm.start())
        # before XB call site in source and marks shexp_gu_done (ungrouped branch shexp before `else if` XB chain)
        after_to_xb = compact_code(moe_scope[sm.end():sm.end() + 400])
        if "shexp_gu_done=true" in after_to_xb[:250]:
            xb_dispatch_pos = moe_scope.find("B70_QWEN4_WIDE_VERIFY_XB_MOE")
            if xb_dispatch_pos < 0:
                m_xb_lam = re.search(r"auto\s+\w*xb_moe\w*\s*=\s*\[", moe_scope, flags=re.I)
                xb_dispatch_pos = m_xb_lam.start() if m_xb_lam else -1
            if 0 <= xb_dispatch_pos and sm.start() < xb_dispatch_pos and rr in ("true", "false"):
                shexp_safe = True

    # Case B: dedicated shexp lambda (e.g. xb_shexp_gu_from_rot) invoked directly in the XB `else if` branch body.
    lambda_pat = re.compile(r"\bauto\s+([A-Za-z_]\w*)\s*=\s*\[[^\]]*\][^{]*\{")
    for lm in lambda_pat.finditer(moe_scope):
        lo = moe_scope.find("{", lm.end() - 1)
        le = _brace_end(moe_scope, lo)
        lname = lm.group(1)
        lbody = moe_scope[lo:le]
        if "shexp" not in lname and "w_gate_shexp" not in lbody and "shexp" not in lbody:
            continue
        # find calls `<lname>()` in `if`/`else if` bodies
        for cm in re.finditer(r"\b" + re.escape(lname) + r"\s*\(\s*\)\s*;", moe_scope):
            encl = enclosing_if_conditions_from(_all_if_conds_and_spans(moe_scope), cm.start())
            in_xb_branch = any("try_wide_verify_xb_moe" in c or "xb_moe" in c.lower() for c in encl)
            # Also verify condition of this branch actually IS the XB gate call (its condition contains a function/lambda
            # whose body calls try_grouped_mt1 or the XB flag)
            if not in_xb_branch:
                for cond_txt in encl:
                    cm_ids = re.findall(r"\b([A-Za-z_]\w*)\s*\(", cond_txt)
                    for cid in cm_ids:
                        # look for lambda or method definition of cid
                        mm = re.search(r"\bauto\s+" + re.escape(cid) + r"\s*=\s*\[[^\]]*\][^{]*\{", moe_scope)
                        if mm:
                            mo = moe_scope.find("{", mm.end() - 1)
                            mb = moe_scope[mo:_brace_end(moe_scope, mo)]
                            if "try_grouped_mt1" in mb or "reuse_rot" in mb and "fwht" in mb.lower():
                                in_xb_branch = True
            if not in_xb_branch:
                continue
            # Shexp lambda invoked on the XB branch. Check how it reads rotation:
            sw_calls = list(re.finditer(r"\blaunch_xebit4_shexp_gate_up_swiglu\s*\(", lbody))
            sw_ok = True
            for sm in sw_calls:
                rr = _shexp_call_last_arg_from_text(lbody, sm.start())
                if rr == "false":
                    continue  # re-rotates itself
                if rr == "true":
                    # reuses X_rot: safe only if our grouped pass leaves FWHT(d_cur) in X_rot (acquire_rot_f32)
                    # and did not force-skip the FWHT with rot_f32_ready=true.
                    fresh_xrot = _try_grouped_leaves_fwht_xrot(sources) and not bad_rot_f32_ready
                    if not fresh_xrot:
                        sw_ok = False
                    continue
                sw_ok = False
            # Also allow FP32-rotation wvx path (acquire_rot_f32) or m8 path (reads d_cur directly)
            if sw_ok:
                shexp_safe = True

    # Case C: direct shexp calls after XB in the same straight-line scope with safe reuse or fwht between.
    if not shexp_safe and shexp_swiglu and "try_wide_verify_xb_moe" not in moe_scope:
        # locate xb position inside moe_scope via matching block header
        hdr_frag = blk[:min(60, len(blk))]
        xb_rel = moe_scope.find(hdr_frag)
        if xb_rel < 0:
            xb_rel = 0
        after_calls = [sm for sm in shexp_swiglu if sm.start() >= xb_rel]
        if after_calls:
            all_ok = True
            for sm in after_calls:
                rr = swiglu_reuse_arg(sm.start())
                between_c = compact_code(moe_scope[xb_rel:sm.start()])
                fwht_between = "launch_xebit4_fwht_f32" in between_c or "launch_xebit4_fwht_f16" in between_c
                if not (rr == "false" or fwht_between):
                    all_ok = False
            if all_ok:
                shexp_safe = True

    rot_ok = (rot_safe or not explicit_bad_reuse and not found_grouped_call) and not explicit_bad_reuse
    ok = rot_ok and shexp_safe
    if not ok:
        reasons.append(f"rot_ok={rot_ok} (rot_safe={rot_safe}, bad_reuse={explicit_bad_reuse}) shexp_safe={shexp_safe}")
        return False, "A2: rotation/shexp X_rot safety failed: " + ", ".join(reasons)
    return True, ""


def _shexp_call_last_arg_from_text(txt: str, call_start: int) -> str:
    a = _call_args_raw(txt, call_start)
    return a[-1][1] if a else "false"


def check_a2_sources(graph_text: str, header_texts: dict[str, str]) -> list[str]:
    fails: list[str] = []
    all_sources = [graph_text] + list(header_texts.values())
    flag_found = any(A2_FLAG in h for h in all_sources)
    if not flag_found:
        return [f"A2: env flag {A2_FLAG} not found in qwen4_graph.hpp or wide-verify/XeBit4 MoE headers"]
    if not any(env_flag_default_true_ok(h, A2_FLAG) for h in all_sources if A2_FLAG in h):
        fails.append(f"A2: {A2_FLAG} must default to true with \"0\" disabling (env_flag(..., true) or exact-'0')")

    g_code = strip_cpp_comments(graph_text)
    all_ifs = _all_if_conds_and_spans(g_code)
    func_spans = _all_func_spans(g_code)
    candidates: list[tuple[str, int, str]] = []  # (expanded_cond_c, anchor_pos, scope_desc)

    flag_bool_vars = set(re.findall(r"\bbool\s+([A-Za-z_]\w*)\s*=\s*[^;]*" + A2_FLAG, g_code))
    flag_fn_names = _all_flag_fn_names(all_sources, A2_FLAG)
    flag_lambda_names: set[str] = set()
    for lm in re.finditer(r"\bauto\s+([A-Za-z_]\w*)\s*=\s*\[[^\]]*\][^{]*\{", g_code):
        lo = g_code.find("{", lm.end() - 1)
        lb = g_code[lo:_brace_end(g_code, lo)]
        if A2_FLAG in lb or any(re.search(rf"\b{re.escape(f)}\s*\(", lb) for f in flag_fn_names):
            flag_lambda_names.add(lm.group(1))

    def mentions_a2(text_s: str) -> bool:
        if A2_FLAG in text_s or re.search(r"(?i)xb_?moe", text_s):
            return True
        for v in flag_bool_vars:
            if re.search(rf"\b{re.escape(v)}\b", text_s):
                return True
        for fnm in flag_fn_names:
            if re.search(rf"\b{re.escape(fnm)}\s*\(", text_s):
                return True
        for lnm in flag_lambda_names:
            if re.search(rf"\b{re.escape(lnm)}\s*\(", text_s):
                return True
        return False

    for cs, se, _bs, cond_raw in all_ifs:
        encl_raw = enclosing_if_conditions_from(all_ifs, cs)
        # Include conditions that call an XB lambda (expand lambda inner early-return below too)
        is_direct = mentions_a2(cond_raw)
        is_outer_mentions = any(mentions_a2(ec) for ec in encl_raw)
        if not (is_direct or is_outer_mentions):
            continue
        _fo, _fe, fn_scope = innermost_func_span_from(func_spans, g_code, cs)
        cond_exp = expand_local_bools(cond_raw, fn_scope)
        cond_exp = inline_bool_helpers(cond_exp, all_sources)
        cond_exp = expand_local_bools(cond_exp, fn_scope)
        cond_c = compact_code(cond_exp)
        encl_exp = [compact_code(inline_bool_helpers(expand_local_bools(c, fn_scope), all_sources)) for c in encl_raw]
        combined = "&&".join(f"({c})" for c in encl_exp if c)
        candidates.append((cond_c, cs, "single if"))
        # Early-return negated gate form `if (!wide || ...) return false;`
        candidates.append(("!(" + cond_c + ")", cs, "early-return negated if"))
        if combined and combined != cond_c:
            candidates.append((combined, cs, "conjunction of enclosing ifs"))
            candidates.append(("!(" + combined + ")", cs, "negated conjunction of enclosing ifs"))

    # (2) Boolean function/lambda bodies mentioning the flag or flag_fn_names: collect their internal `if` guards & returns.
    for lm in re.finditer(r"\bauto\s+([A-Za-z_]\w*)\s*=\s*\[[^\]]*\][^{]*\{", g_code):
        lo = g_code.find("{", lm.end() - 1)
        le = _brace_end(g_code, lo)
        body = g_code[lm.start():le]
        if lm.group(1) in flag_lambda_names or mentions_a2(body):
            # early-return guard `if (...) return false;` inside lambda: take negation of those if conds
            for cs, se, bs, cond_raw in _all_if_conds_and_spans(g_code):
                if lo < cs < le:
                    stmt_c = compact_code(g_code[bs if bs >= 0 else cs:se])
                    if "returnfalse" in stmt_c:
                        candidates.append(("!(" + compact_code(cond_raw) + ")", cs, f"lambda {lm.group(1)} early-return guard"))

    # (3) Boolean helper function bodies returning flag expression
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\([^)]*\)\s*(?:const\s*)?\{", g_code):
        o = g_code.find("{", m.end() - 1)
        try:
            e = _brace_end(g_code, o)
        except AssertionError:
            continue
        body = g_code[m.start():e]
        if A2_FLAG in body or m.group(1) in flag_lambda_names:
            for rm in re.finditer(r"\breturn\s+([^;]+);", body):
                candidates.append((compact_code(rm.group(1)), m.start(), f"helper {m.group(1)} return"))

    gate_ok = False
    gate_fail_reasons: list[str] = []
    matched_pos = 0
    seen_c: set[str] = set()
    for cond_c, cpos, desc in candidates:
        if cond_c in seen_c:
            continue
        seen_c.add(cond_c)
        ok, why = a2_gate_truth_ok(cond_c, flag_fn_names)
        if ok:
            gate_ok = True
            matched_pos = cpos
            break
        gate_fail_reasons.append(f"{desc}: {why}")

    if not gate_ok:
        detail = "; ".join(gate_fail_reasons[:4]) or f"no candidate {A2_FLAG} gate condition found"
        fails.append(f"A2: strict gate condition not satisfied ({detail})")
        return fails

    # Find grouped launch position inside the lambda/block enclosing matched_pos (or nearby).
    g_code_len = len(g_code)
    lo_search = max(0, matched_pos - 4000)
    hi_search = min(g_code_len, matched_pos + 4000)
    rot_pos = matched_pos
    gm = None
    # prefer try_grouped_mt1 within the enclosing lambda body of matched_pos
    lbo, lbe, _blk = innermost_block_around(g_code, matched_pos)
    seg = g_code[lbo:lbe]
    m_g = re.search(r"\btry_grouped_mt1\s*\(", seg)
    if m_g:
        rot_pos = lbo + m_g.start()
    else:
        m_near = re.search(r"\btry_grouped_mt1\s*\(", g_code[lo_search:hi_search])
        if m_near:
            rot_pos = lo_search + m_near.start()

    r_ok, r_msg = a2_rotation_and_shexp_ok(g_code, rot_pos, all_sources)
    if not r_ok:
        fails.append(r_msg)
    return fails


# ---------------------------------------------------------------------------
# A3 checkers.
# ---------------------------------------------------------------------------

def check_a3_p3_header(text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(text)
    if not env_flag_default_true_ok(text, A3_FLAG):
        fails.append(f"A3: {A3_FLAG} must exist in qwen4_wide_verify_p3.hpp with default true (\"0\" disables)")

    # enabled() must still return false under B70_XE_LPG (no ESIMD leakage on LPG).
    en_sp = _try_func_span(code, r"\benabled\s*\([^)]*\)")
    if en_sp:
        en_raw_lines = [ln.strip() for ln in text[en_sp[0]:en_sp[1]].splitlines() if ln.strip().startswith("#")]
        if not any("#ifndef B70_XE_LPG" in ln.replace("  ", " ") for ln in en_raw_lines) or "return false;" not in en_sp[2]:
            fails.append("A3: qwen4_wvp::enabled() lost its #ifndef B70_XE_LPG guard / `return false` LPG fallback")

    # HeadQ8P struct & launch_head_q8p inside #ifndef B70_XE_LPG
    sm = re.search(r"\b(?:struct|class)\s+HeadQ8P\b", code)
    if not sm:
        fails.append("A3: `struct HeadQ8P` not found in qwen4_wide_verify_p3.hpp")
        struct_body = ""
    else:
        o = code.find("{", sm.end())
        e = _brace_end(code, o) if o >= 0 else o
        struct_body = code[o:e] if o >= 0 and e > o else ""
        if not lpg_excluded_at(text, sm.start()):
            fails.append("A3: HeadQ8P is not guarded by `#ifndef B70_XE_LPG` (LPG leakage)")

    # Find real launch_head_q8p implementation (one containing parallel_for or kernel launch).
    real_fn = ""
    real_pos = -1
    for m in re.finditer(r"\blaunch_head_q8p\s*\([^)]*\)[^{;]*\{", code):
        o = code.find("{", m.start())
        e = _brace_end(code, o)
        body = code[m.start():e]
        if "parallel_for" in body or "HeadQ8P" in body:
            real_fn = body
            real_pos = m.start()
            break
    if real_pos < 0:
        fails.append("A3: real `launch_head_q8p` implementation not found")
        return fails
    if not lpg_excluded_at(text, real_pos):
        fails.append("A3: `launch_head_q8p` implementation is not inside `#ifndef B70_XE_LPG` (LPG leakage)")
    # Any non-LPG `#else` stub for launch_head_q8p must return false (no ESIMD call).
    for m in re.finditer(r"\blaunch_head_q8p\s*\([^)]*\)[^{;]*\{", code):
        o = code.find("{", m.start())
        e = _brace_end(code, o)
        body = code[m.start():e]
        if body != real_fn and "parallel_for" in body and not lpg_excluded_at(text, m.start()):
            fails.append("A3: unguarded second launch_head_q8p body outside #ifndef B70_XE_LPG")

    ok_sp = _try_func_span(code, r"\bok\s*\([^)]*\)")
    ok_c = compact_code(ok_sp[2]) if ok_sp else ""
    fn_c = compact_code(real_fn)
    pre_launch_c = fn_c.split("parallel_for")[0]
    calls_ok = re.search(r"\bok\(", fn_c) is not None

    # M range check
    m_bounds_direct = "M>=kMinRows" in fn_c and "M<=kMaxRows" in fn_c
    m_bounds_via_ok = (
        calls_ok and "M>=kMinRows" in ok_c and "M<=kMaxRows" in ok_c
        and bool(re.search(r"\bok\([^;)]*\bM\b[^;)]*\)", real_fn))
    )
    if not (m_bounds_direct or m_bounds_via_ok):
        fails.append("A3: launch_head_q8p missing `M >= kMinRows && M <= kMaxRows` precondition")

    # n % 16 == 0 (or pre-launch rejection of `n % 16 != 0`)
    if not ("n%16==0" in fn_c or "n%16!=0" in pre_launch_c):
        fails.append("A3: launch_head_q8p missing `n % 16 == 0` precondition check")

    # K == 2048 (explicit check or fixed constexpr K = 2048 / hardcoded 2048 width without k param)
    sig_part = real_fn[:real_fn.find("{")].lower()
    has_k_param = bool(re.search(r"\bint\s+(?:k|kk)\b", sig_part))
    if has_k_param:
        if not ("K==2048" in fn_c or "k==2048" in fn_c or "k==2048u" in fn_c or "K==2048u" in fn_c
                or "K!=2048" in pre_launch_c or "k!=2048" in pre_launch_c):
            fails.append("A3: launch_head_q8p missing `K == 2048` precondition")
    else:
        if not ("2048" in fn_c or re.search(r"\bK\s*=\s*2048\b", struct_body) or "K=2048" in compact_code(struct_body)):
            fails.append("A3: launch_head_q8p K is not fixed/checked at 2048")

    # alignment check
    align_direct = (
        "a64(" in pre_launch_c or "aligned_hc(" in pre_launch_c
        or bool(re.search(r"reinterpret_cast<uintptr_t>\([^)]*\)[^;]{0,40}&(?:15|63)", pre_launch_c))
    )
    align_via_ok = calls_ok and ("a64(" in ok_c or "aligned_hc(" in ok_c)
    if not (align_direct or align_via_ok):
        fails.append("A3: launch_head_q8p missing pointer alignment check")

    # Bounded LSC 2D surface height `15` (3rd runtime arg `lsc_load_2d(surf, width, height, ...)`)
    # so surfaces use per-tile offset pointers with fixed height independent of large N = 248,320.
    # Also tolerate height as 3rd template parameter for non-surface forms.
    head_scope = struct_body if struct_body else real_fn
    surf_heights = _lsc_load_2d_surface_heights(head_scope) or _lsc_load_2d_surface_heights(real_fn)
    tmpl_h15 = re.search(r"lsc_load_2d<[^,<>]{1,60},[^,<>]{1,30},15\s*[,>]", compact_code(head_scope))
    if not ("15" in surf_heights or tmpl_h15):
        fails.append("A3: HeadQ8P bounded lsc_load_2d surface height is not 15 for large N")

    # Per-tile offset pointers: pointer base + offset arithmetic or per-tile n0/m0 offset in load coords or launch call.
    ptr_off = bool(re.search(r"\b(?:w|y|x|wt|wp|yp|xp|W|Y)\w*\s*\+", norm_code(struct_body) or norm_code(real_fn)))
    launch_ptr_off = bool(re.search(r"\b(?:w|y|lm_w\.ptr)\w*\s*\+\s*[^;]{0,80}HeadQ8P|HeadQ8P[^;]{0,120}\b(?:w|y|p)\s*\+",
                                    norm_code(real_fn)))
    tile_idx_off = bool(re.search(r"\b(?:n0|m0|n_off|col0|tile_n|row0)\b", struct_body)) and "lsc_load_2d" in struct_body
    if not (ptr_off or launch_ptr_off or tile_idx_off):
        fails.append("A3: HeadQ8P / launch_head_q8p missing per-tile offset pointers / tile offsets")
    return fails


def a3_head_cond_truth_ok(cond_c: str) -> tuple[bool, str]:
    c = cond_c
    c = _sub_innermost_calls(c, r"launch_head_q8p", "LAUNCH")
    c = c.replace("wide_verify_p3(q,B_out,wide)", "WVP")
    # fallback if args spacing or slightly different q arg: match wide_verify_p3(...B_out...wide...)
    c = _sub_innermost_calls(c, r"wide_verify_p3", "WVP")
    c = c.replace("quality_mode", "quality_mode")
    c = c.replace("lm_w.type==GGML_Q8_0_P", "TYPE_Q8P")
    c = c.replace("lm_w.dense_dpas_repacked", "REPACK")
    c = c.replace("cfg.n_embd", "N_EMBD")
    c = c.replace("lm_w.N", "LM_N")
    c = c.replace("lm_w.K", "LM_K")
    c = re.sub(r"\bv_cnt\b", "V_CNT", c)
    py = _cpp_ops_to_py(c).strip()
    known = {"LAUNCH", "WVP", "TYPE_Q8P", "REPACK", "MTP", "N_EMBD", "LM_N", "LM_K", "V_CNT",
             "and", "or", "not", "True", "False"}
    py = re.sub(r"\buse_mtp_res\b", "MTP", py)
    py, extra_env = _substitute_extras(py, known)
    try:
        obj = compile(py, "<a3_head_cond>", "eval")
    except SyntaxError as ex:
        return False, f"compile failed: {ex} ({py})"

    base = dict(MTP=False, N_EMBD=2048, WVP=True, TYPE_Q8P=True, REPACK=False,
                LM_N=248320, V_CNT=248320, LM_K=2048, LAUNCH=True)
    base.update(extra_env)

    def run(**kw) -> bool:
        env = dict(base)
        env.update(kw)
        return bool(eval(obj, {"__builtins__": {}}, env))

    tests = [
        ("baseline", run(), True),
        ("use_mtp_res=True rejected", run(MTP=True), False),
        ("cfg.n_embd != 2048 rejected", run(N_EMBD=1024), False),
        ("wide_verify_p3 false rejected", run(WVP=False), False),
        ("lm_w.type != GGML_Q8_0_P rejected", run(TYPE_Q8P=False), False),
        ("lm_w.dense_dpas_repacked true rejected", run(REPACK=True), False),
        ("lm_w.N != v_cnt rejected", run(LM_N=123456), False),
        ("lm_w.K != 2048 rejected", run(LM_K=1024), False),
    ]
    for name, got, want in tests:
        if got != want:
            return False, f"{name}: got {got}, want {want} (expr={py})"
    return True, ""


def check_a3_graph(graph_text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(graph_text)
    calls = [m for m in re.finditer(r"\bqwen4_wvp\s*::\s*launch_head_q8p\s*\(", code)]
    if not calls:
        return ["A3: `qwen4_wvp::launch_head_q8p` call not found in qwen4_graph.hpp"]

    wired_ok = False
    reasons: list[str] = []
    all_ifs = _all_if_conds_and_spans(code)
    func_spans = _all_func_spans(code)
    for cm in calls:
        pos = cm.start()
        _fo, _fe, fn = innermost_func_span_from(func_spans, code, pos)
        if "try_wide_verify_dense(q,lm_w" not in compact_code(fn) and "try_wide_verify_dense" not in fn:
            continue
        fn_c = compact_code(fn)
        p_q8p = fn_c.find("qwen4_wvp::launch_head_q8p")
        if p_q8p < 0:
            p_q8p = fn_c.find("launch_head_q8p")
        p_dense = fn_c.find("try_wide_verify_dense(q,lm_w")
        if p_dense < 0:
            p_dense = fn_c.find("try_wide_verify_dense")
        if not (0 <= p_q8p < p_dense and (p_dense - p_q8p) < 2500):
            reasons.append(f"launch_head_q8p pos={p_q8p} not before try_wide_verify_dense pos={p_dense} in lm_head chain")
            continue
        encl = enclosing_if_conditions_from(all_ifs, pos)
        fn_scope = fn
        cond_options: list[str] = []
        if encl:
            cond_options.append(encl[-1])
            cond_options.append(" && ".join(f"({c})" for c in encl))
        for raw_c in cond_options:
            exp = expand_local_bools(raw_c, fn_scope)
            cc = compact_code(exp)
            ok, why = a3_head_cond_truth_ok(cc)
            if ok:
                wired_ok = True
                break
            reasons.append(why)
        if wired_ok:
            break
    if not wired_ok:
        fails.append(f"A3: graph wiring under required HeadQ8P condition BEFORE try_wide_verify_dense failed ({'; '.join(reasons[:3])})")
    return fails


# ---------------------------------------------------------------------------
# Pure-Python reference models (contract semantics).
# ---------------------------------------------------------------------------

def env_flag_ref(env_val: str | None, default: bool = True) -> bool:
    """Mirror `b70::env_flag`: unset or empty -> default; otherwise atoi(v) != 0."""
    if env_val is None or env_val == "":
        return default
    m = re.match(r"\s*([+-]?\d+)", env_val)
    if not m:
        return False  # atoi("abc") == 0
    return int(m.group(1)) != 0


def exact0_flag_ref(env_val: str | None) -> bool:
    """Mirror `!(s && s[0] == '0' && s[1] == '\\0')`."""
    return not (env_val is not None and env_val == "0")


def kq_pf_ok_ref(gu: int, dn: int, top_k: int, flag_val: str | None, top_k_max: int = 16) -> bool:
    flag_on = exact0_flag_ref(flag_val)
    return (gu in (12, 13)) and (dn == 13 or (dn == 14 and flag_on)) and (1 <= top_k <= top_k_max)


def a2_gate_ref(*, flag_val: str | None = None, wide: bool = True, vmode: bool = True,
                quality_lossless: bool = False, tp: int = 1, in_order: bool = True,
                is_xebit4_hf: bool = True, fused_moe_gu: bool = True, M: int = 32) -> bool:
    return (
        env_flag_ref(flag_val, True)
        and wide and vmode and not quality_lossless and tp == 1 and in_order
        and is_xebit4_hf and fused_moe_gu and 16 <= M <= 64
    )


def a3_head_q8p_ref(*, flag_val: str | None = None, use_mtp_res: bool = False, n_embd: int = 2048,
                    wvp: bool = True, lm_type_q8p: bool = True, dense_dpas_repacked: bool = False,
                    lm_N: int = 248320, v_cnt: int = 248320, lm_K: int = 2048,
                    n_ptrs_aligned: bool = True, M: int = 32, kMinRows: int = 9, kMaxRows: int = 64) -> bool:
    return (
        env_flag_ref(flag_val, True) and (not use_mtp_res) and n_embd == 2048 and wvp
        and lm_type_q8p and not dense_dpas_repacked and lm_N == v_cnt and lm_K == 2048
        and lm_N % 16 == 0 and n_ptrs_aligned and kMinRows <= M <= kMaxRows
    )


# ---------------------------------------------------------------------------
# Synthetic reference fixtures for mutation self-tests (no GPU, no C++ build).
# ---------------------------------------------------------------------------

FIXTURE_KQ_H = r"""
#pragma once
namespace b70::qwen4_wide::xmx_wide {
inline bool kq_q6_int8_pf_enabled() {
    return ::b70::env_flag("B70_QWEN4_KQ_Q6_INT8_PREFILL", true);
}
inline bool kq_pf_ok(uint32_t gu, uint32_t dn, int top_k) {
    return (gu == 12 || gu == 13) && (dn == 13 || (dn == 14 && kq_q6_int8_pf_enabled())) && KqBufs::fits(top_k);
}
template<class Plan>
inline void launch_kq_pf_down(sycl::queue& q, uint32_t type, const uint8_t* d, float* act, hf* slots,
                              const float* wts, float* out, const Plan& p, int rows, int top_k, bool byte_slots) {
    kq_pf_check(p, 12, type, rows, top_k);
    const KqBufs b(act, rows, top_k);
    const sycl::nd_range<1> tiles(size_t(p.max_tiles) * 64, 64), sums(size_t(rows) * 16, 16);
    const size_t stride = (type == 14) ? (size_t(2048) * 210 / 2) : (size_t(2048) * 2 * 176);
    if (byte_slots) {
        if (type == 14) prof_emit(q.parallel_for(tiles, KqDown<14, true>(d, stride, slots, b, p)));
        else prof_emit(q.parallel_for(tiles, KqDown<13, true>(d, stride, slots, b, p)));
        prof_emit(q.parallel_for(sums, KqReduce{}));
    } else {
        if (type == 14) prof_emit(q.parallel_for(tiles, KqDown<14, false>(d, stride, slots, b, p)));
        else prof_emit(q.parallel_for(tiles, KqDown<13, false>(d, stride, slots, b, p)));
        prof_emit(q.parallel_for(sums, XbPfReduce{}));
    }
}
}
#ifndef B70_XE_LPG
#endif
"""

FIXTURE_KQ_H_GETENV = FIXTURE_KQ_H.replace(
    '''inline bool kq_q6_int8_pf_enabled() {
    return ::b70::env_flag("B70_QWEN4_KQ_Q6_INT8_PREFILL", true);
}''',
    '''inline bool kq_q6_int8_pf_enabled() {
    const char* s = std::getenv("B70_QWEN4_KQ_Q6_INT8_PREFILL");
    return !(s && s[0] == '0' && s[1] == '\\0');
}''',
)

FIXTURE_KQ_H_LOCAL = FIXTURE_KQ_H.replace(
    "return (gu == 12 || gu == 13) && (dn == 13 || (dn == 14 && kq_q6_int8_pf_enabled())) && KqBufs::fits(top_k);",
    "const bool q6_on = ::b70::env_flag(\"B70_QWEN4_KQ_Q6_INT8_PREFILL\", true);\n"
    "    return (gu == 12 || gu == 13) && (dn == 13 || (dn == 14 && q6_on)) && KqBufs::fits(top_k);",
)

# Track A style: `if (type == 13) ... else ... KqDown<14>` (type already restricted to {13, 14} by kq_pf_check).
FIXTURE_KQ_H_IF13 = FIXTURE_KQ_H.replace(
    "if (type == 14) prof_emit(q.parallel_for(tiles, KqDown<14, true>(d, stride, slots, b, p)));\n"
    "        else prof_emit(q.parallel_for(tiles, KqDown<13, true>(d, stride, slots, b, p)));",
    "if (type == 13) prof_emit(q.parallel_for(tiles, KqDown<13, true>(d, stride, slots, b, p)));\n"
    "        else prof_emit(q.parallel_for(tiles, KqDown<14, true>(d, stride, slots, b, p)));",
).replace(
    "if (type == 14) prof_emit(q.parallel_for(tiles, KqDown<14, false>(d, stride, slots, b, p)));\n"
    "        else prof_emit(q.parallel_for(tiles, KqDown<13, false>(d, stride, slots, b, p)));",
    "if (type == 13) prof_emit(q.parallel_for(tiles, KqDown<13, false>(d, stride, slots, b, p)));\n"
    "        else prof_emit(q.parallel_for(tiles, KqDown<14, false>(d, stride, slots, b, p)));",
)

FIXTURE_A1_GRAPH = r"""
const bool approx = quality_mode != QualityMode::Lossless && !::b70::verify_mode_on();
const bool kq_i8 = kq_int8_prefill_on && approx && xw::kq_pf_ok(lw.w_gate_exps.type, lw.w_down_exps.type, eff_top_k);
if (kq_i8) xw::launch_kq_pf_gate_up(q, lw.w_gate_exps.type, up);
else launch_pf_moe_gate_up(q);
if (kq_i8) xw::launch_kq_pf_down(q, lw.w_down_exps.type, d);
else launch_pf_moe_down(q);
"""

FIXTURE_A2_GRAPH = r"""
void moe_ffn(const sycl::queue& q, int M, bool wide, int tp, int e_lo, int e_hi) {
    const bool vmode = ::b70::verify_mode_on();
    bool shexp_gu_done = false;
    bool xb_moe_done = false;
    auto try_shexp_dpas_gu = [&](const void*) {};
#ifndef B70_XE_LPG
    if (wide && vmode && quality_mode != QualityMode::Lossless && tp == 1 && q.is_in_order() &&
        cfg.is_xebit4_hf && lw.fused_moe_gu && M >= 16 && M <= 64 &&
        ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_XB_MOE", true)) {
        ScopedProfSink _(pr, l_gu, exp_active_est * gu_exp_bytes);
        if (qwen4_wide::try_grouped_mt1(q, lw.w_gate_exps.ptr, lw.w_down_exps.ptr, rk.d_cur,
                rk.d_exp_ids, rk.d_exp_wts, p_out, M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi,
                cfg.expert_count, /*reuse_rot=*/false)) {
            xb_moe_done = true;
        }
    }
#endif
    if (!xb_moe_done) {
        launch_xebit4_moe_gate_up_act_fwht_esimd(q, lw.w_gate_exps.ptr, rk.d_cur, rk.d_exp_ids,
            rk.d_moe_act, M, eff_top_k, l_ff, cfg.n_embd, e_lo, e_hi, false);
        launch_xebit4_moe_down_reduce_esimd(q, lw.w_down_exps.ptr, rk.d_moe_act, rk.d_exp_ids,
            rk.d_exp_wts, p_out, M, eff_top_k, cfg.n_embd, l_ff, false, e_lo, e_hi, false);
    }
    if (!shexp_gu_done && lw.has_shexp && lw.fused_shexp_gu) {
        launch_xebit4_shexp_gate_up_swiglu(q, lw.w_gate_shexp.ptr, rk.d_cur, rk.d_act,
            512, cfg.n_embd, M, /*reuse_rot=*/false);
        shexp_gu_done = true;
    }
}
"""

FIXTURE_A3_P3_H = r"""
#pragma once
namespace b70::qwen4_wvp {
inline constexpr int kMinRows = 9, kMaxRows = 64;
template <class... P>
inline bool ok(const sycl::queue& q, int M, const P*... p) {
    return M >= kMinRows && M <= kMaxRows && q.is_in_order() && (a64(p) && ...);
}
inline bool enabled() {
#ifndef B70_XE_LPG
    static const bool on = ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_P3", true) && ::b70::env_flag("B70_ESIMD_DECODE", true);
    return on;
#else
    return false;
#endif
}
inline bool head_q8p_enabled() {
#ifndef B70_XE_LPG
    static const bool on = ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_HEAD_Q8P", true);
    return on;
#else
    return false;
#endif
}
#ifndef B70_XE_LPG
template <int MT>
struct HeadQ8P : Grf128 {
    static constexpr int K = 2048;
    const uint8_t* w;
    const hf* x;
    float* y;
    int n, M;
    void operator()(sycl::nd_item<2> it) const {
        const size_t tile = it.get_global_id(0);
        const auto* wt = reinterpret_cast<const uint32_t*>(w + tile * (16 * K));
        const auto* dt = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(n) * K + tile * K);
        auto ds = esx::lsc_load_2d<uint32_t, 2, 16, 1, true, false>(dt, K / 16 - 1, 15, K / 16 - 1, 0, 0);
        auto qv = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(wt, K - 1, 15, K - 1, 0, 0);
        (void)ds; (void)qv;
    }
};
inline bool launch_head_q8p(sycl::queue& q, const uint8_t* w, const float* x, hf* scratch, float* y, int n, int M) {
    if (!head_q8p_enabled() || !ok(q, M, w, x, scratch) || !y || n % 16 != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 15u) != 0u) return false;
    run_heads<HeadQ8P>(q, w, scratch, y, n, M);
    return true;
}
#else
inline bool launch_head_q8p(sycl::queue&, const uint8_t*, const float*, hf*, float*, int, int) { return false; }
#endif  // !B70_XE_LPG
}
"""

FIXTURE_A3_P3_H_KPARAM = FIXTURE_A3_P3_H.replace(
    "float* y, int n, int M) {\n    if (!head_q8p_enabled() || !ok(q, M, w, x, scratch) || !y || n % 16 != 0 ||",
    "float* y, int n, int K, int M) {\n    if (!head_q8p_enabled() || !ok(q, M, w, x, scratch) || !y || n % 16 != 0 || K != 2048 ||",
)

FIXTURE_A3_GRAPH = r"""
void run_lm_head_argmax_rank_overlap(int r, bool use_mtp_res, int B_out, bool wide) {
    auto& rk = ranks[r];
    const int v_cnt = rk.v_count;
    if (!use_mtp_res && lm_w.type == GGML_XEBIT4) {
        launch_xebit4();
    } else if (!use_mtp_res && B_out >= 24 && B_out <= 32 && lm_w.type == GGML_Q8_0_P) {
        launch_dense();
    } else if (!use_mtp_res && cfg.n_embd == 2048 && wide_verify_p3(q, B_out, wide) && lm_w.type == GGML_Q8_0_P &&
               !lm_w.dense_dpas_repacked && lm_w.N == v_cnt && lm_w.K == 2048 &&
               qwen4_wvp::launch_head_q8p(q, lm_w.ptr, rk.d_cur, rk.d_logits, v_cnt, 2048, B_out)) {
    } else if (!use_mtp_res && try_wide_verify_dense(q, lm_w, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, B_out, wide)) {
    } else {
        launch_gemm(q, lm_w, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, B_out);
    }
}
"""


def run_a1_checks(kq_text: str, graph_text: str) -> list[str]:
    out: list[str] = []
    if not env_flag_default_true_ok(kq_text, A1_FLAG):
        out.append(f"A1: {A1_FLAG} missing in qwen4_kq_prefill_fast.hpp or default is not true / \"0\"-disable")
    out.extend(check_kq_pf_ok_logic(kq_text))
    out.extend(check_launch_kq_pf_down(kq_text))
    out.extend(check_a1_graph_kq_i8(graph_text))
    return out


def run_a3_checks(p3_text: str, graph_text: str) -> list[str]:
    return check_a3_p3_header(p3_text) + check_a3_graph(graph_text)


# ---------------------------------------------------------------------------
# Unit tests.
# ---------------------------------------------------------------------------

class Qwen4W39CpuTests(unittest.TestCase):
    def test_pure_python_reference_contract_simulation(self) -> None:
        # Default-true flag semantics for env_flag and exact-"0" parser.
        for val, want_atoi, want_exact0 in [
            (None, True, True), ("", True, True), ("0", False, False), ("1", True, True),
            ("00", False, True), ("0 ", False, True), ("2", True, True), ("-1", True, True),
            ("off", False, True), ("false", False, True),
        ]:
            self.assertIs(env_flag_ref(val, True), want_atoi, f"env_flag({val!r}, true)")
            self.assertIs(exact0_flag_ref(val), want_exact0, f"exact0({val!r})")

        # A1: dn=14 only when flag enabled, gu restricted to 12/13, KqBufs::fits always required.
        for flag_val in (None, "1", "0"):
            for gu in (11, 12, 13, 14):
                for dn in (12, 13, 14, 15):
                    for top_k in (0, 8, 16, 32):
                        got = kq_pf_ok_ref(gu, dn, top_k, flag_val)
                        want = (gu in (12, 13)) and (dn == 13 or (dn == 14 and flag_val != "0")) and (1 <= top_k <= 16)
                        self.assertIs(got, want, f"kq_pf_ok({gu},{dn},{top_k},env={flag_val!r})")

        # A2 strict gate.
        self.assertTrue(a2_gate_ref())
        self.assertFalse(a2_gate_ref(flag_val="0"))
        for kw in ({"wide": False}, {"vmode": False}, {"quality_lossless": True}, {"tp": 2}, {"tp": 4},
                  {"in_order": False}, {"is_xebit4_hf": False}, {"fused_moe_gu": False},
                  {"M": 15}, {"M": 65}, {"M": 1}):
            self.assertFalse(a2_gate_ref(**kw), f"A2 gate must reject {kw}")
        for m in (16, 24, 32, 48, 64):
            self.assertTrue(a2_gate_ref(M=m), f"A2 gate must accept M={m}")

        # A3 HeadQ8P gate & preconditions.
        self.assertTrue(a3_head_q8p_ref())
        for kw in ({"flag_val": "0"}, {"use_mtp_res": True}, {"n_embd": 1024}, {"wvp": False},
                  {"lm_type_q8p": False}, {"dense_dpas_repacked": True}, {"lm_N": 1024}, {"lm_K": 1024},
                  {"lm_N": 248321, "v_cnt": 248321},  # n % 16 != 0 (248321 % 16 = 1)
                  {"n_ptrs_aligned": False}, {"M": 8}, {"M": 65}):
            self.assertFalse(a3_head_q8p_ref(**kw), f"A3 HeadQ8P must reject {kw}")
        self.assertEqual(248320 % 16, 0)
        self.assertTrue(a3_head_q8p_ref(M=9))
        self.assertTrue(a3_head_q8p_ref(M=64))

    def test_mutation_self_tests_clean_fixtures(self) -> None:
        # Clean fixtures must pass for all supported C++ coding styles.
        for label, kq in (("env_flag", FIXTURE_KQ_H), ("getenv_exact0", FIXTURE_KQ_H_GETENV),
                          ("local_bool", FIXTURE_KQ_H_LOCAL), ("if13_else14", FIXTURE_KQ_H_IF13)):
            errs = run_a1_checks(kq, FIXTURE_A1_GRAPH)
            self.assertEqual(errs, [], f"clean A1 fixture ({label}) failed: {errs}")

        errs_a2 = check_a2_sources(FIXTURE_A2_GRAPH, {})
        self.assertEqual(errs_a2, [], f"clean A2 fixture failed: {errs_a2}")

        errs_a3 = run_a3_checks(FIXTURE_A3_P3_H, FIXTURE_A3_GRAPH)
        self.assertEqual(errs_a3, [], f"clean A3 fixture failed: {errs_a3}")
        self.assertEqual(run_a3_checks(FIXTURE_A3_P3_H_KPARAM, FIXTURE_A3_GRAPH), [],
                         "clean A3 K-parameter fixture failed")

        # shexp-before-XB variant of A2 (with reuse_rot=true on earlier shexp reading fresh X_rot)
        a2_shexp_before = r"""
void moe_ffn(const sycl::queue& q, int M, bool wide, int tp) {
    const bool vmode = ::b70::verify_mode_on();
    bool shexp_gu_done = false;
    if (!shexp_gu_done && lw.has_shexp && lw.fused_shexp_gu) {
        launch_xebit4_shexp_gate_up_swiglu(q, lw.w_gate_shexp.ptr, rk.d_cur, rk.d_act, 512, cfg.n_embd, M, /*reuse_rot=*/true);
        shexp_gu_done = true;
    }
    if (wide && vmode && quality_mode != QualityMode::Lossless && tp == 1 && q.is_in_order() &&
        cfg.is_xebit4_hf && lw.fused_moe_gu && M >= 16 && M <= 64 &&
        ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_XB_MOE", true)) {
        qwen4_wide::try_grouped_mt1(q, w1, w2, x, ids, wts, out, M, k, ff, emb, lo, hi, 256, false);
    }
}
"""
        self.assertEqual(check_a2_sources(a2_shexp_before, {}), [],
                         "A2 shexp-before-XB fixture must pass")

        # Header-flag variant of A2 (flag env var only in header helper enabled_xb_moe())
        a2_hdr_helper = r"""
bool wide_verify_xb_moe(const sycl::queue& q, int M, bool wide) const {
    return qwen4_wvx::enabled_xb_moe() && wide && vmode && quality_mode != QualityMode::Lossless &&
           tp == 1 && q.is_in_order() && M >= 16 && M <= 64;
}
void moe_ffn(const sycl::queue& q, int M, bool wide) {
    const bool vmode = ::b70::verify_mode_on();
    bool shexp_gu_done = false;
    if (cfg.is_xebit4_hf && lw.fused_moe_gu && wide_verify_xb_moe(q, M, wide)) {
        qwen4_wide::try_grouped_mt1(q, w1, w2, x, ids, wts, out, M, k, ff, emb, lo, hi, 256, /*reuse_rot=*/false);
    }
    if (!shexp_gu_done && lw.has_shexp) {
        launch_xebit4_shexp_gate_up_swiglu(q, sw, x, act, 512, 2048, M, false);
        shexp_gu_done = true;
    }
}
"""
        hdr_helper_text = (
            "namespace b70::qwen4_wvx { inline bool enabled_xb_moe() { return ::b70::env_flag(\"" + A2_FLAG + "\", true); } }\n"
        )
        # Also include a dummy reference so helper text has `vmode` in scope for inline_bool_helpers:
        # inline_bool_helpers maps formal params q, M, wide via positional args.
        errs_h = check_a2_sources(a2_hdr_helper, {"hdr": hdr_helper_text})
        self.assertEqual(errs_h, [], f"A2 header-helper fixture failed: {errs_h}")

        # Track A exact architecture fixture: lambda + early-return guard + param-index reuse_rot +
        # xb_shexp_gu_from_rot consuming FWHT(d_cur) left in acquire_rot_f32 by try_grouped_mt1.
        a2_ta_graph, a2_ta_hdr = self._a2_tracka_fixture()
        errs_ta = check_a2_sources(a2_ta_graph, {"moe_fast": a2_ta_hdr})
        self.assertEqual(errs_ta, [], f"clean Track A A2 fixture failed: {errs_ta}")

    @staticmethod
    def _a2_tracka_fixture() -> tuple[str, str]:
        graph = r"""
void moe_ffn(const sycl::queue& q, int M, bool wide, bool wide_mtp, int tp) {
    const bool vmode = ::b70::verify_mode_on();
    bool shexp_gu_done = false;
    auto xb_shexp_gu_from_rot = [&] {
        if (shexp_gu_done || !lw.has_shexp || !lw.fused_shexp_gu) return;
        launch_xebit4_shexp_gate_up_swiglu(q, lw.w_gate_shexp.ptr, rk.d_cur, rk.d_act, 512, 2048, M, /*reuse_rot=*/true);
        shexp_gu_done = true;
    };
    auto try_wide_verify_xb_moe = [&]() -> bool {
#ifndef B70_XE_LPG
        if (!wide || wide_mtp || !vmode || quality_mode == QualityMode::Lossless || tp != 1 || !q.is_in_order() ||
            !cfg.is_xebit4_hf || !lw.fused_moe_gu || lw.w_gate_exps.type != GGML_XEBIT4 || lw.w_down_exps.type != GGML_XEBIT4 ||
            M < 16 || M > 64 || !qwen4_wide::wide_verify_moe_enabled()) return false;
        return qwen4_wide::try_grouped_mt1(q, w1, w2, rk.d_cur, ids, wts, out, M, k, l_ff, emb, e_lo, e_hi, 256,
            /*reuse_rot=*/false, /*wide_verify=*/true, /*rot_f32_ready=*/cur_pack == CurPack::xebit_rotated);
#else
        return false;
#endif
    };
    if (batch.grouped()) {
        run_wide_xe();
    } else if (try_wide_verify_xb_moe()) {
        xb_shexp_gu_from_rot();
    } else {
        launch_xebit4_moe_gate_up_act_esimd(q);
        launch_xebit4_moe_down_reduce_esimd(q);
    }
}
"""
        hdr = r"""
namespace b70::qwen4_wide {
inline bool wide_verify_moe_enabled() {
    static const bool on = env_flag("B70_QWEN4_WIDE_VERIFY_XB_MOE", true);
    return on;
}
inline bool try_grouped_mt1(sycl::queue& q, const uint8_t* gate_up, const uint8_t* down, const float* x,
                            const int32_t* ids, const float* weights, float* out,
                            int rows, int top_k, int ff, int emb, int lo, int hi, int experts,
                            bool reuse_rot, bool wide_verify = false, bool rot_f32_ready = false) {
    if (reuse_rot) {
        const auto* rot = xebit4_scratch_pool().acquire_rot_f16(q, size_t(rows) * emb);
        gather(rot);
    } else {
        auto* rot = xebit4_scratch_pool().acquire_rot_f32(q, size_t(rows) * emb);
        if (!rot_f32_ready) launch_xebit4_fwht_f32(q, x, rot, rows, emb, gu_meta);
        split_gather(rot);
    }
    return true;
}
}
"""
        return graph, hdr

    def test_mutation_self_tests_catch_faults(self) -> None:
        def must_fail(name: str, errs: list[str]) -> None:
            self.assertTrue(errs, f"MUTATION NOT CAUGHT: {name}")

        def mutate(text: str, old: str, new: str) -> str:
            self.assertIn(old, text, f"mutation anchor missing: {old!r}")
            out = text.replace(old, new, 1)
            self.assertNotEqual(out, text)
            return out

        # A1 mutations.
        must_fail("A1 flipped env default false", run_a1_checks(
            mutate(FIXTURE_KQ_H, '"B70_QWEN4_KQ_Q6_INT8_PREFILL", true', '"B70_QWEN4_KQ_Q6_INT8_PREFILL", false'),
            FIXTURE_A1_GRAPH))
        must_fail("A1 flipped env to opt-in =1", run_a1_checks(
            mutate(FIXTURE_KQ_H_GETENV, "return !(s && s[0] == '0' && s[1] == '\\0');",
                   "return s && s[0] == '1' && s[1] == '\\0';"), FIXTURE_A1_GRAPH))
        must_fail("A1 dn==14 unconditional (flag ignored in kq_pf_ok)", run_a1_checks(
            mutate(FIXTURE_KQ_H, "(dn == 13 || (dn == 14 && kq_q6_int8_pf_enabled()))", "(dn == 13 || dn == 14)"),
            FIXTURE_A1_GRAPH))
        must_fail("A1 dn==13 gated on flag too", run_a1_checks(
            mutate(FIXTURE_KQ_H, "(dn == 13 || (dn == 14 && kq_q6_int8_pf_enabled()))",
                   "((dn == 13 || dn == 14) && kq_q6_int8_pf_enabled())"), FIXTURE_A1_GRAPH))
        must_fail("A1 dropped KqBufs::fits", run_a1_checks(
            mutate(FIXTURE_KQ_H, " && KqBufs::fits(top_k)", ""), FIXTURE_A1_GRAPH))
        must_fail("A1 dropped KqDown<14> on byte_slots=true", run_a1_checks(
            mutate(FIXTURE_KQ_H, "KqDown<14, true>", "KqDown<13, true>"), FIXTURE_A1_GRAPH))
        must_fail("A1 dropped KqDown<14> on byte_slots=false", run_a1_checks(
            mutate(FIXTURE_KQ_H, "KqDown<14, false>", "KqDown<13, false>"), FIXTURE_A1_GRAPH))
        must_fail("A1 dropped type==14 guard on KqDown<14, true>", run_a1_checks(
            mutate(FIXTURE_KQ_H, "if (type == 14) prof_emit(q.parallel_for(tiles, KqDown<14, true>",
                   "if (true) prof_emit(q.parallel_for(tiles, KqDown<14, true>"), FIXTURE_A1_GRAPH))
        must_fail("A1 else-branch type!=13 widened to type!=12 on KqDown<14>", run_a1_checks(
            mutate(FIXTURE_KQ_H_IF13, "if (type == 13) prof_emit(q.parallel_for(tiles, KqDown<13, true>",
                   "if (type == 12) prof_emit(q.parallel_for(tiles, KqDown<12, true>"), FIXTURE_A1_GRAPH))
        must_fail("A1 if13/else14 drops KqDown<14, true>", run_a1_checks(
            mutate(FIXTURE_KQ_H_IF13, "else prof_emit(q.parallel_for(tiles, KqDown<14, true>",
                   "else prof_emit(q.parallel_for(tiles, KqDown<13, true>"), FIXTURE_A1_GRAPH))
        must_fail("A1 dropped Lossless guard in kq_i8", run_a1_checks(
            FIXTURE_KQ_H, mutate(FIXTURE_A1_GRAPH, "quality_mode != QualityMode::Lossless && ", "")))
        must_fail("A1 dropped verify_mode_on guard in kq_i8", run_a1_checks(
            FIXTURE_KQ_H, mutate(FIXTURE_A1_GRAPH, "quality_mode != QualityMode::Lossless && !::b70::verify_mode_on()",
                                 "quality_mode != QualityMode::Lossless")))

        # A2 mutations.
        must_fail("A2 flipped env default false", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, '"B70_QWEN4_WIDE_VERIFY_XB_MOE", true', '"B70_QWEN4_WIDE_VERIFY_XB_MOE", false'), {}))
        must_fail("A2 dropped Lossless guard", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, "quality_mode != QualityMode::Lossless && ", ""), {}))
        must_fail("A2 dropped tp == 1 guard", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, "tp == 1 && ", ""), {}))
        must_fail("A2 widened tp guard to tp == 2", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, "tp == 1", "tp == 2"), {}))
        must_fail("A2 dropped vmode guard", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, "wide && vmode &&", "wide &&"), {}))
        must_fail("A2 dropped wide guard", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, "wide && vmode", "vmode"), {}))
        must_fail("A2 dropped is_xebit4_hf guard", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, "cfg.is_xebit4_hf && ", ""), {}))
        must_fail("A2 dropped fused_moe_gu guard", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, "lw.fused_moe_gu && ", ""), {}))
        must_fail("A2 lowered M min below 16", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, "M >= 16", "M >= 9"), {}))
        must_fail("A2 raised M max above 64", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, "M <= 64", "M <= 128"), {}))
        must_fail("A2 clobbering reuse_rot=true on XB MoE", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, "/*reuse_rot=*/false)) {", "/*reuse_rot=*/true)) {"), {}))
        must_fail("A2 shexp after XB reads clobbered X_rot (reuse_rot=true)", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, "512, cfg.n_embd, M, /*reuse_rot=*/false);",
                   "512, cfg.n_embd, M, /*reuse_rot=*/true);"), {}))
        must_fail("A2 LPG flag absent everywhere", check_a2_sources(
            mutate(FIXTURE_A2_GRAPH, '"B70_QWEN4_WIDE_VERIFY_XB_MOE"', '"B70_OTHER"'), {}))

        # Mutations on Track A's exact A2 architecture.
        a2_g, a2_h = self._a2_tracka_fixture()
        self.assertEqual(check_a2_sources(a2_g, {"moe_fast": a2_h}), [])
        must_fail("A2 TrackA early-return dropped Lossless reject", check_a2_sources(
            mutate(a2_g, "quality_mode == QualityMode::Lossless || ", ""), {"moe_fast": a2_h}))
        must_fail("A2 TrackA early-return dropped tp != 1 reject", check_a2_sources(
            mutate(a2_g, "tp != 1 || ", ""), {"moe_fast": a2_h}))
        must_fail("A2 TrackA early-return dropped M < 16 reject", check_a2_sources(
            mutate(a2_g, "M < 16 || ", ""), {"moe_fast": a2_h}))
        must_fail("A2 TrackA reuse_rot flipped false -> true in graph call", check_a2_sources(
            mutate(a2_g, "/*reuse_rot=*/false", "/*reuse_rot=*/true"), {"moe_fast": a2_h}))
        must_fail("A2 TrackA rot_f32_ready forced true skipping FWHT for shexp X_rot", check_a2_sources(
            mutate(a2_g, "/*rot_f32_ready=*/cur_pack == CurPack::xebit_rotated", "/*rot_f32_ready=*/true"),
            {"moe_fast": a2_h}))
        must_fail("A2 TrackA header try_grouped_mt1 stops writing FWHT into X_rot", check_a2_sources(
            a2_g, {"moe_fast": mutate(a2_h, "if (!rot_f32_ready) launch_xebit4_fwht_f32(q, x, rot, rows, emb, gu_meta);",
                                      "if (!rot_f32_ready) { /* no rotation written */ }")}))

        # A3 mutations.
        must_fail("A3 flipped env default false", run_a3_checks(
            mutate(FIXTURE_A3_P3_H, '"B70_QWEN4_WIDE_VERIFY_HEAD_Q8P", true', '"B70_QWEN4_WIDE_VERIFY_HEAD_Q8P", false'),
            FIXTURE_A3_GRAPH))
        a3_h15_unbounded = FIXTURE_A3_P3_H.replace("K / 16 - 1, 15,", "K / 16 - 1, n - 1,").replace("K - 1, 15,", "K - 1, n - 1,")
        self.assertNotEqual(a3_h15_unbounded, FIXTURE_A3_P3_H)
        must_fail("A3 lsc_load_2d surface height 15 -> n-1 (unbounded for N=248320)", run_a3_checks(
            a3_h15_unbounded, FIXTURE_A3_GRAPH))
        must_fail("A3 dropped n % 16 check", run_a3_checks(
            mutate(FIXTURE_A3_P3_H, "n % 16 != 0 ||", ""), FIXTURE_A3_GRAPH))
        must_fail("A3 dropped K=2048 constant on HeadQ8P", run_a3_checks(
            mutate(FIXTURE_A3_P3_H, "static constexpr int K = 2048;", "static constexpr int K = 4096;"), FIXTURE_A3_GRAPH))
        must_fail("A3 dropped M bounds check", run_a3_checks(
            mutate(FIXTURE_A3_P3_H, "if (!head_q8p_enabled() || !ok(q, M, w, x, scratch) ||",
                   "if (!head_q8p_enabled() || !w ||"), FIXTURE_A3_GRAPH))
        must_fail("A3 K-param wrong K check", run_a3_checks(
            mutate(FIXTURE_A3_P3_H_KPARAM, "K != 2048 ||", "K != 4096 ||"), FIXTURE_A3_GRAPH))
        must_fail("A3 HeadQ8P outside #ifndef B70_XE_LPG (LPG leak)", run_a3_checks(
            mutate(FIXTURE_A3_P3_H, "#ifndef B70_XE_LPG\ntemplate <int MT>\nstruct HeadQ8P",
                   "#if 1\ntemplate <int MT>\nstruct HeadQ8P"), FIXTURE_A3_GRAPH))
        must_fail("A3 graph dropped !use_mtp_res", run_a3_checks(
            FIXTURE_A3_P3_H, mutate(FIXTURE_A3_GRAPH, "} else if (!use_mtp_res && cfg.n_embd == 2048 && wide_verify_p3",
                                   "} else if (cfg.n_embd == 2048 && wide_verify_p3")))
        must_fail("A3 graph dropped GGML_Q8_0_P type check", run_a3_checks(
            FIXTURE_A3_P3_H, mutate(FIXTURE_A3_GRAPH, "lm_w.type == GGML_Q8_0_P &&\n               !lm_w.dense_dpas_repacked",
                                   "!lm_w.dense_dpas_repacked")))
        must_fail("A3 graph placed AFTER try_wide_verify_dense", run_a3_checks(
            FIXTURE_A3_P3_H, mutate(FIXTURE_A3_GRAPH,
                                    "} else if (!use_mtp_res && cfg.n_embd == 2048 && wide_verify_p3(q, B_out, wide) && lm_w.type == GGML_Q8_0_P &&\n"
                                    "               !lm_w.dense_dpas_repacked && lm_w.N == v_cnt && lm_w.K == 2048 &&\n"
                                    "               qwen4_wvp::launch_head_q8p(q, lm_w.ptr, rk.d_cur, rk.d_logits, v_cnt, 2048, B_out)) {\n"
                                    "    } else if (!use_mtp_res && try_wide_verify_dense(q, lm_w, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, B_out, wide)) {\n",
                                    "} else if (!use_mtp_res && try_wide_verify_dense(q, lm_w, rk.d_cur, rk.d_logits, v_cnt, cfg.n_embd, B_out, wide)) {\n"
                                    "    } else if (!use_mtp_res && cfg.n_embd == 2048 && wide_verify_p3(q, B_out, wide) && lm_w.type == GGML_Q8_0_P &&\n"
                                    "               !lm_w.dense_dpas_repacked && lm_w.N == v_cnt && lm_w.K == 2048 &&\n"
                                    "               qwen4_wvp::launch_head_q8p(q, lm_w.ptr, rk.d_cur, rk.d_logits, v_cnt, 2048, B_out)) {\n")))

        print(f"W39 MUTATION SELF-TESTS PASS (clean styles accepted, all targeted mutations caught)", flush=True)

    def test_track_a_markers(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W39_REQUIRE_TRACK_A") == "1"
        kq_text = KQ_HEADER.read_text(encoding="utf-8")
        p3_text = P3_HEADER.read_text(encoding="utf-8")
        graph_text = GRAPH_HEADER.read_text(encoding="utf-8")

        # Always-strict LPG hygiene: preprocessor directive balance and existing #ifndef B70_XE_LPG preserved.
        for name, t in (("qwen4_kq_prefill_fast.hpp", kq_text), ("qwen4_wide_verify_p3.hpp", p3_text),
                        ("qwen4_graph.hpp", graph_text)):
            self.assertTrue(preproc_balanced(t), f"{name}: unbalanced #if/#endif preprocessor directives")
            self.assertIn("#ifndef B70_XE_LPG", t, f"{name}: missing #ifndef B70_XE_LPG guards")

        a2_headers: dict[str, str] = {}
        for p in (XB_HEADER, XB_MOE_HEADER, P3_HEADER):
            if p.is_file():
                a2_headers[p.name] = p.read_text(encoding="utf-8")

        sections = [
            ("A1 Q6_K down INT8 prefill (kq header + graph kq_i8)", run_a1_checks(kq_text, graph_text)),
            ("A2 XeBit4 wide-verify grouped MoE gate/rotation/LPG", check_a2_sources(graph_text, a2_headers)),
            ("A3 XeBit4 wide-verify HeadQ8P header & graph wiring", run_a3_checks(p3_text, graph_text)),
        ]
        # A2 LPG leak check on graph XB_MOE flag position if present (not required to sit inside #ifndef since it may use XMX).
        for label, errs in sections:
            for e in errs:
                print(f"[W39 track-a-marker] {'STRICT' if strict else 'PENDING'} {label}: {e}", flush=True)
            if not errs:
                print(f"[W39 track-a-marker] OK {label}", flush=True)

        all_errs = [e for _label, errs in sections for e in errs]
        if strict:
            self.assertEqual(all_errs, [], f"W39 Track-A source markers missing ({len(all_errs)}): {all_errs[:8]}")
        elif all_errs:
            for e in all_errs:
                print(f"TRACK_A_PENDING_NOTE: {e}", flush=True)
            print("TRACK_A_PENDING_SUMMARY: Track A source markers not yet fully on disk; "
                  "run with --require-track-a once Track A lands.", flush=True)
        else:
            print("W39 Track-A source markers ALL PRESENT and passing on current on-disk headers.", flush=True)


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W39_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Qwen4W39CpuTests)
    )
    if result.wasSuccessful():
        print("W39_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
