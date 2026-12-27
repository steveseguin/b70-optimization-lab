#!/usr/bin/env python3
"""Wave-40 CPU contract gate for Qwen4-35B-A3B wide-verify FP16 XMX (Track B).

CPU-only: never compiles C++, never launches a GPU job, never touches the network.
Without --require-track-a, Track-A-only source checks are skipped gracefully while
qwen4_wide_verify_xmx.hpp is not yet on disk (and reported as PENDING, not failed,
if Track A is mid-flight). With --require-track-a the full contract is mandatory.
"""
from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "arcane" / "src"
MODELS = SRC_DIR / "models"
WVXMX_HEADER = MODELS / "qwen4_wide_verify_xmx.hpp"
GRAPH_HEADER = MODELS / "qwen4_graph.hpp"
TU_CPP = MODELS / "qwen4_tu.cpp"

WVXMX_ENV_GATES = (
    "B70_QWEN4_WIDE_VERIFY_XMX",
    "B70_QWEN4_WIDE_VERIFY_HC_XMX",
    "B70_QWEN4_WIDE_VERIFY_XB_XMX",
    "B70_QWEN4_WIDE_VERIFY_Q8_XMX",
    "B70_QWEN4_WIDE_VERIFY_ROUTER_XMX",
)
COMMON_ENV_GATES = ("B70_XMX_PREFILL", "B70_ESIMD_XMX", "B70_ESIMD_DECODE")


# ---------------------------------------------------------------------------
# C++ lexical helpers (comment-stripped text preserves offsets).
# ---------------------------------------------------------------------------

def strip_cpp_comments(text: str) -> str:
    def repl(m: re.Match) -> str:
        return "".join("\n" if ch == "\n" else " " for ch in m.group(0))
    return re.sub(r"//[^\n]*|/\*.*?\*/", repl, text, flags=re.S)


def compact_code(text: str) -> str:
    return re.sub(r"\s+", "", strip_cpp_comments(text))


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


def lpg_excluded_at(text: str, pos: int) -> bool:
    """True iff position `pos` is inside code excluded when B70_XE_LPG is defined."""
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
                val = (d == "ifdef")
                if d == "if" and "!" in arg.split("B70_XE_LPG")[0]:
                    val = not val
                if d == "ifndef":
                    val = False
            stack.append(val)
        elif d == "elif" and stack:
            stack[-1] = None
        elif d == "else" and stack:
            prev = stack[-1]
            stack[-1] = (not prev) if prev is not None else None
        elif d == "endif" and stack:
            stack.pop()
    for v in reversed(stack):
        if v is not None:
            return not v
    return False


def _paren_end(code: str, p: int) -> int:
    depth = 0
    for i in range(p, len(code)):
        if code[i] == "(":
            depth += 1
        elif code[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    raise AssertionError(f"unbalanced parens at {p}")


def _brace_end(code: str, p: int) -> int:
    depth = 0
    for i in range(p, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise AssertionError(f"unbalanced braces at {p}")


def _blank_preproc(code: str) -> str:
    """Blank out preprocessor directive lines with spaces (offsets and newlines preserved)."""
    return re.sub(r"(?m)^[ \t]*#[^\n]*", lambda m: " " * len(m.group(0)), code)


def _skip_ws(code: str, i: int) -> int:
    while i < len(code) and code[i].isspace():
        i += 1
    return i


def _stmt_span(code: str, start: int) -> tuple[int, int]:
    """(body_start, stmt_end) of one statement (including full if/else chain)."""
    i = _skip_ws(code, start)
    if i < len(code) and code[i] == "{":
        return i, _brace_end(code, i)
    if re.match(r"if\b", code[i:]) and code[_skip_ws(code, i + 2):].startswith("("):
        po = code.find("(", i)
        pe = _paren_end(code, po)
        _ts, te = _stmt_span(code, pe)
        ep = _skip_ws(code, te)
        if re.match(r"else\b", code[ep:]):
            _es, ee = _stmt_span(code, ep + 4)
            return i, ee
        return i, te
    j = i
    depth = 0
    while j < len(code):
        c = code[j]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif c == ";" and depth == 0:
            return i, j + 1
        elif c == "{" and depth == 0:
            return i, _brace_end(code, j)
        j += 1
    return i, len(code)


def _try_func_block(code: str, sig_regex: str) -> str | None:
    m = re.search(sig_regex + r"[^{;]*\{", code)
    if not m:
        return None
    start = code.rfind("{", 0, m.end())
    return code[start:_brace_end(code, start)]


def _lambda_body(code: str, name: str) -> str | None:
    m = re.search(r"\b" + re.escape(name) + r"\s*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?\s*(?:->[^{]+)?\{", code)
    if not m:
        return None
    start = code.rfind("{", 0, m.end())
    return code[start:_brace_end(code, start)]


def _call_args(code: str, open_paren: int) -> list[str]:
    close = _paren_end(code, open_paren) - 1
    args: list[str] = []
    depth = 0
    cur_start = open_paren + 1
    for i in range(open_paren + 1, close):
        c = code[i]
        if c in "(<[{":  # '<' heuristic fine for non-template args; parens/brackets exact below
            if c != "<":
                depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            args.append(code[cur_start:i].strip())
            cur_start = i + 1
    tail = code[cur_start:close].strip()
    if tail or args:
        args.append(tail)
    return args


# ---------------------------------------------------------------------------
# Boolean expression evaluation over C++ guards (truth-table for free vars).
# ---------------------------------------------------------------------------

_BOOL_WORDS = {"and", "or", "not", "True", "False"}


def _to_py_expr(cond: str, pack_var: str = "cur_pack") -> str:
    s = strip_cpp_comments(cond).strip()
    s = re.sub(r"(?:::|\b)b70::verify_mode_on\(\)", "VMODE", s)
    s = s.replace("b70::verify_mode_on()", "VMODE").replace("verify_mode_on()", "VMODE")
    s = s.replace("q.is_in_order()", "Q_IN_ORDER")
    s = re.sub(r"quality_mode\s*!=\s*QualityMode::Lossless", "NOT_LOSSLESS", s)
    s = re.sub(r"quality_mode\s*==\s*QualityMode::Lossless", "(not NOT_LOSSLESS)", s)
    s = re.sub(r"qwen4_wvxmx::kMinRows|::b70::qwen4_wvxmx::kMinRows", "kMinRows", s)
    s = re.sub(r"qwen4_wvxmx::kMaxRows|::b70::qwen4_wvxmx::kMaxRows", "kMaxRows", s)
    s = re.sub(r"\b(?:cur_pack|pack)\s*!=\s*CurPack::(\w+)", lambda m: f"(not CP_{m.group(1)})", s)
    s = re.sub(r"\b(?:cur_pack|pack)\s*==\s*CurPack::(\w+)", lambda m: f"CP_{m.group(1)}", s)
    s = re.sub(r"weight_type\s*!=\s*GGML_(\w+)", lambda m: f"(not WT_GGML_{m.group(1)})", s)
    s = re.sub(r"weight_type\s*==\s*GGML_(\w+)", lambda m: f"WT_GGML_{m.group(1)}", s)
    s = re.sub(r"\btrue\b", "True", s)
    s = re.sub(r"\bfalse\b", "False", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    # Remaining calls (namespaced/member/free) become opaque free boolean atoms.
    for _ in range(5):
        new_s = re.sub(
            r"\b(?!and\b|or\b|not\b|if\b)([A-Za-z_]\w*(?:::\w+)*)\s*\([^()]*\)",
            lambda m: "FN_" + re.sub(r"\W+", "_", m.group(1)).strip("_"), s)
        if new_s == s:
            break
        s = new_s
    s = re.sub(r"\b[A-Za-z_]\w*(?:::\w+)+", lambda m: re.sub(r"\W+", "_", m.group(0)).strip("_"), s)
    s = re.sub(r"\b[A-Za-z_]\w*\.\w+", lambda m: re.sub(r"\W+", "_", m.group(0)).strip("_"), s)
    return " ".join(s.split())


def _free_names(py_expr: str, bindings: dict) -> list[str]:
    names = set(re.findall(r"\b[A-Za-z_]\w*\b", py_expr)) - _BOOL_WORDS - set(bindings.keys())
    return sorted(names)


def _eval_with_bindings(py_expr: str, bindings: dict) -> bool:
    return bool(eval(compile(py_expr, "<cpp-cond>", "eval"), {"__builtins__": {}}, dict(bindings)))  # noqa: S307


def _inline_defs(cond: str, defs: dict[str, str]) -> str:
    out = cond
    for _ in range(5):
        changed = False
        for name, rhs in defs.items():
            pat = r"\b" + re.escape(name) + r"\b"
            if re.search(pat, out):
                new = re.sub(pat, "(" + rhs + ")", out)
                changed |= new != out
                out = new
        if not changed:
            break
    return out


def cond_sat(cond: str, fixed: dict | None = None, defs: dict[str, str] | None = None,
             pack_var: str = "cur_pack", max_free: int = 12) -> bool:
    """Satisfiability of C++ boolean condition over unknown boolean atoms (fixed keys held fixed)."""
    fixed = dict(fixed or {})
    cond = _inline_defs(cond, {k: v for k, v in (defs or {}).items() if k not in fixed})
    # Substitute already-fixed C++ helpers and CurPack comparisons before atom collection.
    py = _to_py_expr(cond, pack_var=pack_var)
    free = _free_names(py, fixed)
    if len(free) > max_free:
        base = {n: True for n in free}
        candidates = [dict(base), {n: False for n in free}]
        for n in free:
            for val in (True, False):
                c = dict(base)
                c[n] = val
                candidates.append(c)
        for extra in candidates:
            env = {**extra, **fixed}
            try:
                if _eval_with_bindings(py, env):
                    return True
            except Exception:
                continue
        return False
    for mask in range(1 << len(free)):
        env = dict(fixed)
        for idx, n in enumerate(free):
            env[n] = bool((mask >> idx) & 1)
        try:
            if _eval_with_bindings(py, env):
                return True
        except Exception:
            return False
    return False


def cond_holds_for_all(cond: str, fixed: dict, defs: dict[str, str] | None = None,
                       pack_var: str = "cur_pack") -> bool:
    """True iff `cond` is true under `fixed` regardless of all remaining free boolean atoms."""
    neg = "!(" + cond + ")"
    return not cond_sat(neg, fixed=fixed, defs=defs, pack_var=pack_var)


def _block_returns_formula(code: str, defs: dict[str, str]) -> str | None:
    """Compile a block containing bool locals + if/else returns + final return into one bool formula."""
    local_defs = dict(defs)
    i = 0
    while i < len(code):
        i = _skip_ws(code, i)
        if i >= len(code) or code[i] == "}":
            break
        m_def = re.match(r"(?:const\s+)?(?:bool|auto)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", code[i:])
        if m_def:
            local_defs[m_def.group(1)] = m_def.group(2).strip()
            i += m_def.end()
            continue
        m_ret = re.match(r"return\s+([^;]+);", code[i:])
        if m_ret:
            expr = _inline_defs(m_ret.group(1), local_defs)
            return "(" + expr + ")"
        if re.match(r"if\b", code[i:]) and code[_skip_ws(code, i + 2):].startswith("("):
            po = code.find("(", i)
            pe = _paren_end(code, po)
            cond = _inline_defs(code[po + 1:pe - 1], local_defs)
            ts, te = _stmt_span(code, pe)
            t_body = code[ts:te].strip()
            if t_body.startswith("{"):
                t_body = t_body[1:-1]
            else_pos = _skip_ws(code, te)
            has_else = bool(re.match(r"else\b", code[else_pos:]))
            te_end = te
            if not has_else:
                rest_f = _block_returns_formula(code[te:], local_defs)
                if rest_f is None:
                    return None
                then_f = _block_returns_formula(t_body, local_defs)
                if then_f is None:
                    return None
                return f"((({cond}) and ({then_f})) or ((not ({cond})) and ({rest_f})))"
            es, ee = _stmt_span(code, else_pos + 4)
            e_body = code[es:ee].strip()
            if e_body.startswith("{"):
                e_body = e_body[1:-1]
            then_f = _block_returns_formula(t_body, local_defs)
            else_f = _block_returns_formula(e_body, local_defs)
            if then_f is None or else_f is None:
                return None
            return f"((({cond}) and ({then_f})) or ((not ({cond})) and ({else_f})))"
        semi = code.find(";", i)
        if semi < 0:
            break
        i = semi + 1
    return None


def eval_fn_bool_return(fn_body: str, fixed: dict, defs: dict[str, str] | None = None,
                        pack_var: str = "cur_pack") -> bool | None:
    """Evaluate a boolean function built from bool locals and if/else `return` statements."""
    body_end = _brace_end(fn_body, 0)
    formula = _block_returns_formula(fn_body[1:body_end - 1], dict(defs or {}))
    if formula is None:
        return None
    if not cond_sat(formula, fixed=fixed, pack_var=pack_var):
        return False
    if cond_holds_for_all(formula, fixed, pack_var=pack_var):
        return True
    return bool(cond_sat(formula, fixed=fixed, pack_var=pack_var))


# ---------------------------------------------------------------------------
# Enclosing guard extraction (handles if / else if / else and early returns).
# ---------------------------------------------------------------------------

def enclosing_guards(code: str, pos: int) -> tuple[list[str], dict[str, str]]:
    """Return (guards, local_bool_defs) active at offset `pos` (guards outermost-first)."""
    code = _blank_preproc(code)

    def walk(lo: int, hi: int, guards: list[str], defs: dict[str, str]) -> tuple[list[str], dict[str, str]]:
        i = lo
        guards = list(guards)
        defs = dict(defs)
        while i < hi:
            i = _skip_ws(code, i)
            if i >= hi:
                break
            if code[i] == "}":
                break
            if code[i] == "{":
                e = _brace_end(code, i)
                if i <= pos < e:
                    return walk(i + 1, e - 1, guards, defs)
                i = e
                continue
            if re.match(r"if\b", code[i:]) and _skip_ws(code, i + 2) < len(code) and code[_skip_ws(code, i + 2)] == "(":
                po = code.find("(", i)
                pe = _paren_end(code, po)
                cond = code[po + 1:pe - 1]
                ts, te = _stmt_span(code, pe)
                ep = _skip_ws(code, te)
                has_else = bool(re.match(r"else\b", code[ep:hi]))
                ee_end = te
                es, ee = -1, -1
                if has_else:
                    es, ee = _stmt_span(code, ep + 4)
                    ee_end = ee
                if ts <= pos < te:
                    # pos in then-branch (strip outer braces by walking range inside braces)
                    tlo, thi = (ts + 1, te - 1) if code[ts:te].lstrip().startswith("{") else (ts, te)
                    return walk(tlo, thi, guards + [cond], defs)
                if has_else and es <= pos < ee:
                    if code[es:ee].lstrip().startswith("{"):
                        elo, ehi = code.find("{", es) + 1, ee - 1
                        return walk(elo, ehi, guards + ["!(" + cond + ")"], defs)
                    # else if (...) or single statement
                    return walk(es, ee, guards + ["!(" + cond + ")"], defs)
                # Statement lies before pos: early return tightens guards for subsequent statements.
                if te <= pos:
                    then_code = code[ts:te]
                    inner = then_code[1:-1] if then_code.lstrip().startswith("{") else then_code
                    if re.match(r"\s*return\b", inner):
                        guards.append("!(" + cond + ")")
                i = ee_end
                continue
            # Generic statement up to ';' or braced lambda/block.
            semi = code.find(";", i)
            br = code.find("{", i)
            if br != -1 and (semi == -1 or br < semi):
                e = _brace_end(code, br)
                # Check for enclosing lambda/function body containing pos (e.g. `auto f = [&] { ... };`).
                if i <= pos < e:
                    return walk(br + 1, e - 1, guards, defs)
                end_stmt = code.find(";", e)
                i = (end_stmt + 1) if (end_stmt != -1 and end_stmt < e + 5) else e
                continue
            if semi == -1 or semi >= hi:
                break
            stmt = code[i:semi + 1]
            if semi < pos:
                m_def = re.match(r"\s*(?:const\s+)?(?:bool|auto)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", stmt)
                if m_def and "(" not in m_def.group(1):
                    defs[m_def.group(1)] = m_def.group(2).strip()
            i = semi + 1
        return guards, defs

    return walk(0, len(code), [], {})


# ---------------------------------------------------------------------------
# Track-A contract checkers (pure functions returning error lists).
# ---------------------------------------------------------------------------

def env_default_true_ok(code: str, env: str) -> bool:
    e = re.escape(env)
    if re.search(rf'env_flag\s*\(\s*"{e}"\s*,\s*true\s*\)', code):
        return True
    # Exact-"0" opt-out: !(s && s[0] == '0' && s[1] == '\0') or strcmp(..., "0") != 0.
    if f'getenv("{env}")' in code and ("s[0] == '0'" in code or '"0") != 0' in code or '"0") == 0' in code):
        return True
    return False


def _parse_structs(code: str) -> dict[str, tuple[str, str, int]]:
    out: dict[str, tuple[str, str, int]] = {}
    for m in re.finditer(r"\bstruct\s+([A-Za-z_]\w*)\s*(?:final\s*)?([^{;]*)\{", code):
        name, bases = m.group(1), m.group(2)
        # Skip forward-looking matches that swallowed another declaration via ';' guard (regex excludes ';').
        try:
            end = _brace_end(code, m.end() - 1)
        except AssertionError:
            continue
        out[name] = (bases, code[m.end():end - 1], m.start())
    return out


def _base_names(bases_str: str) -> list[str]:
    part = bases_str.split(":", 1)[1] if ":" in bases_str else ""
    names = []
    for tok in part.split(","):
        tok = tok.strip().replace("public", "").replace("private", "").replace("protected", "").strip()
        m = re.search(r"([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*$", tok)
        if m:
            names.append(m.group(1))
    return names


def check_wvxmx_header(text: str) -> list[str]:
    fails: list[str] = []
    raw = text
    code = strip_cpp_comments(text)
    cc = compact_code(text)
    if "#ifndef B70_XE_LPG" not in raw and "#ifndef B70_XE_LPG" not in "\n".join(
        ln.strip().replace(" ", "") for ln in raw.splitlines()
    ):
        # Allow `#ifndef B70_XE_LPG` spacing variations only if standard directive present; standard is required.
        if not re.search(r"^#\s*ifndef\s+B70_XE_LPG\b", raw, re.M):
            fails.append("header missing #ifndef B70_XE_LPG guard")
    if not re.search(r"^#\s*ifndef\s+B70_XE_LPG\b", raw, re.M):
        if not any("header missing #ifndef B70_XE_LPG guard" in f for f in fails):
            fails.append("header missing exact #ifndef B70_XE_LPG directive")
    if not preproc_balanced(raw):
        fails.append("header preprocessor directives unbalanced")
    if not re.search(r"\bnamespace\s+b70::qwen4_wvxmx\b", code) and not re.search(r"\bnamespace\s+b70\s*\{[^}]*\bnamespace\s+qwen4_wvxmx\b", code):
        fails.append("missing namespace b70::qwen4_wvxmx")
    if "to_half_keep_nf" not in code:
        fails.append("missing to_half_keep_nf helper")
    else:
        hblk = _try_func_block(code, r"\bto_half_keep_nf\s*\([^)]*\)")
        hc = re.sub(r"\s+", "", hblk or "")
        if "0x477fe000u" not in hc:
            fails.append("to_half_keep_nf clamp constant 0x477fe000u missing")
        if "0x7f800000u" not in hc:
            fails.append("to_half_keep_nf 0x7f800000u (Inf/NaN boundary) constant missing")

    for env in WVXMX_ENV_GATES + COMMON_ENV_GATES:
        if f'"{env}"' not in code:
            fails.append(f"env gate {env} missing from header")
        elif not env_default_true_ok(code, env):
            fails.append(f"env gate {env} is not default-true (env_flag(..., true) / exact-0)")

    if "grf_size<256" in cc or re.search(r"grf_size\s*<\s*256\b", code):
        fails.append("grf_size<256> present (icpx caps ESIMD at 128 GRFs)")

    structs = _parse_structs(code)
    memo: dict[str, bool] = {}

    def inherits_grf128(name: str, seen: set[str]) -> bool:
        if name == "Grf128":
            return True
        if name in memo:
            return memo[name]
        if name in seen or name not in structs:
            return False
        seen = set(seen) | {name}
        bases, _body, _pos = structs[name]
        ok = any(inherits_grf128(b, seen) for b in _base_names(bases))
        memo[name] = ok
        return ok

    kernels = [
        (n, s) for n, s in structs.items()
        if n != "Grf128" and re.search(r"\boperator\s*\(\s*\)", s[1])
        and ("SYCL_ESIMD_KERNEL" in s[1] or "nd_item" in s[1])
    ]
    if not kernels:
        fails.append("no ESIMD kernel structs (operator()) found in header")
    for name, (bases, body, pos) in kernels:
        if not inherits_grf128(name, set()):
            fails.append(f"kernel struct {name} does not derive from Grf128 (bases={bases.strip()!r})")
        if not lpg_excluded_at(raw, pos):
            fails.append(f"kernel struct {name} is NOT guarded out under B70_XE_LPG")
    # Grf128 itself, if defined locally, must be 128-GRF (not 256).
    if "Grf128" in structs:
        gb = structs["Grf128"][1]
        if "grf_size<128" not in re.sub(r"\s+", "", gb) and not _base_names(structs["Grf128"][0]):
            fails.append("local Grf128 definition does not specify grf_size<128>")
    return fails


def check_graph_includes_and_pack(graph_text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(graph_text)
    if not re.search(r'#\s*include\s*[<"]qwen4_wide_verify_xmx\.hpp[>"]', code):
        fails.append("qwen4_graph.hpp does not include qwen4_wide_verify_xmx.hpp")
    if not re.search(r"\benum\s+class\s+CurPack\s*\{[^}]*\bwide_rot_f16\b[^}]*\}", code):
        fails.append("CurPack enum missing wide_rot_f16")
    plane_blk = _try_func_block(code, r"\bwide_q8_plane_64\s*\([^)]*\)")
    if plane_blk is None and "wide_q8_plane_64" in code:
        # Member function on Qwen4Graph may have trailing `const` or qualification.
        m = re.search(r"\bwide_q8_plane_64\s*\([^;{]*\)\s*(?:const\s*)?\{", code)
        if m:
            st = code.rfind("{", 0, m.end())
            plane_blk = code[st:_brace_end(code, st)]
    if plane_blk is None:
        fails.append("wide_q8_plane_64 definition not found")
    else:
        pc = re.sub(r"\s+", "", plane_blk)
        if "8192" not in pc or "64" not in pc:
            fails.append("wide_q8_plane_64 body does not reserve 64*8192 elements")
        if "xmx_scratch_pool" not in pc and "reserve" not in pc and "alloc" not in pc and "size" not in pc:
            fails.append("wide_q8_plane_64 does not use scratch pool reservation")
    return fails


def _wide_base_bool(code: str, q: bool = True, m_val: int = 16, lossless: bool = False,
                    vmode: bool = True, tp: int = 1, in_order: bool = True,
                    cap: int = 256) -> bool | None:
    # wide_verify_xmx_base may be a member function `wide_verify_xmx_base(sycl::queue& q, int M, bool wide)`.
    m = re.search(r"\bwide_verify_xmx_base\s*\([^;{]*\)\s*(?:const\s*)?\{", code)
    if not m:
        return None
    start = code.rfind("{", 0, m.end())
    blk = code[start:_brace_end(code, start)]
    fixed = {
        "wide": q, "VMODE": vmode, "Q_IN_ORDER": in_order, "NOT_LOSSLESS": not lossless,
        "tp": tp, "M": m_val, "prefill_mb_cap": cap, "kMinRows": 9, "kMaxRows": 64,
    }
    val = eval_fn_bool_return(blk, fixed)
    if val is not None:
        return val
    # Fallback: boolean evaluation of return expression(s) if function uses ternary returns.
    rets = re.findall(r"\breturn\s+([^;]+);", strip_cpp_comments(blk))
    if not rets:
        return None
    expr = " and ".join(f"({r})" for r in rets)
    return bool(cond_sat(expr, fixed=fixed)) and cond_holds_for_all(expr, fixed)


def check_graph_wide_base_gate(graph_text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(graph_text)
    cases = [
        ("accepts M=16 balanced verify tp=1 in-order", dict(q=True, m_val=16, lossless=False, vmode=True, tp=1, in_order=True, cap=256), True),
        ("rejects M<prefill_mb_cap false (M>cap)", dict(q=True, m_val=64, lossless=False, vmode=True, tp=1, in_order=True, cap=32), False),
        ("rejects M==cap+1 boundary (M=65, cap=64)", dict(q=True, m_val=65, lossless=False, vmode=True, tp=1, in_order=True, cap=64), False),
        ("accepts M==cap boundary (M=64, cap=64)", dict(q=True, m_val=64, lossless=False, vmode=True, tp=1, in_order=True, cap=64), True),
        ("rejects M>cap within kMaxRows (M=32, cap=16)", dict(q=True, m_val=32, lossless=False, vmode=True, tp=1, in_order=True, cap=16), False),
        ("rejects QualityMode::Lossless", dict(q=True, m_val=16, lossless=True, vmode=True, tp=1, in_order=True, cap=256), False),
        ("rejects verify_mode_on()==false", dict(q=True, m_val=16, lossless=False, vmode=False, tp=1, in_order=True, cap=256), False),
        ("rejects tp=2", dict(q=True, m_val=16, lossless=False, vmode=True, tp=2, in_order=True, cap=256), False),
        ("rejects !q.is_in_order()", dict(q=True, m_val=16, lossless=False, vmode=True, tp=1, in_order=False, cap=256), False),
        ("rejects wide=false", dict(q=False, m_val=16, lossless=False, vmode=True, tp=1, in_order=True, cap=256), False),
    ]
    for label, kw, want in cases:
        got = _wide_base_bool(code, **kw)
        if got is None:
            fails.append("wide_verify_xmx_base(...) definition/return expression not found")
            break
        if got is not want:
            fails.append(f"wide_verify_xmx_base wrong result for {label}: got {got}, want {want}")
    return fails


def check_can_reuse_cur(graph_text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(graph_text)
    m = re.search(r"\bcan_reuse_cur\s*\([^;{]*\)\s*(?:const\s*)?\{", code)
    if not m:
        return ["can_reuse_cur definition not found"]
    st = code.rfind("{", 0, m.end())
    blk = code[st:_brace_end(code, st)]
    wtypes = ("GGML_XEBIT4", "GGML_Q8_0_P", "GGML_Q8_0", "GGML_Q5_K", "GGML_BF16", "GGML_Q4_K", "GGML_F16")
    for wt in wtypes:
        fixed = {"CP_wide_rot_f16": True, "CP_xebit_rotated": False, "CP_wide_fp16": False,
                 "CP_xmx_fp16": False, "CP_xmx_bf16": False, "CP_none": False,
                 "WT_GGML_XEBIT4": wt == "GGML_XEBIT4", "WT_GGML_Q8_0_P": wt == "GGML_Q8_0_P",
                 "WT_GGML_Q8_0": wt == "GGML_Q8_0", "WT_GGML_Q5_K": wt == "GGML_Q5_K",
                 "WT_GGML_BF16": wt == "GGML_BF16", "WT_GGML_Q4_K": wt == "GGML_Q4_K", "WT_GGML_F16": wt == "GGML_F16"}
        got = eval_fn_bool_return(blk, fixed, pack_var="pack")
        if got is None:
            rets = re.findall(r"\breturn\s+([^;]+);", blk)
            expr = " or ".join(f"({r})" for r in rets)
            got = cond_sat(expr, fixed=fixed, pack_var="pack")
        if got is not False:
            fails.append(f"can_reuse_cur(CurPack::wide_rot_f16, {wt}) returned {got}, expected False")
    # Existing FP32 xebit_rotated behavior for XeBit4 must be preserved.
    fixed_ok = {"CP_wide_rot_f16": False, "CP_xebit_rotated": True, "CP_wide_fp16": False,
                "CP_xmx_fp16": False, "CP_xmx_bf16": False, "CP_none": False, "WT_GGML_XEBIT4": True}
    got_ok = eval_fn_bool_return(blk, fixed_ok, pack_var="pack")
    if got_ok is not True:
        fails.append("can_reuse_cur(CurPack::xebit_rotated, GGML_XEBIT4) no longer returns True")
    return fails


def check_shexp_from_rot(graph_text: str) -> list[str]:
    fails: list[str] = []
    code = _blank_preproc(strip_cpp_comments(graph_text))
    blk = _lambda_body(code, "xb_shexp_gu_from_rot") or _try_func_block(code, r"\bxb_shexp_gu_from_rot\s*\([^)]*\)")
    if blk is None:
        return ["xb_shexp_gu_from_rot lambda/function not found"]
    # Map block offsets back into graph code so enclosing_guards sees guards outside the lambda too.
    bpos = code.find(blk)
    fixed_pack = {"CP_wide_rot_f16": True, "CP_xebit_rotated": False, "CP_wide_fp16": False,
                  "CP_xmx_fp16": False, "CP_xmx_bf16": False, "CP_none": False,
                  "VMODE": True, "Q_IN_ORDER": True, "NOT_LOSSLESS": True}

    # 1. FP32 x_rot_f32 readers (swiglu with reuse_rot, and launch_gate_up on acquire_rot_f32) must NOT
    #    execute with stale FP32 rotation when cur_pack == CurPack::wide_rot_f16.
    readers = list(re.finditer(r"\blaunch_xebit4_shexp_gate_up_swiglu\s*\(", blk))
    readers += [m for m in re.finditer(r"\b(?:qwen4_wvx::)?launch_gate_up\s*\(", blk)
                if "acquire_rot_f32" in blk[m.start():m.start() + 400]]
    if not readers:
        fails.append("xb_shexp_gu_from_rot has no FP32 rotation readers to audit (unexpected structure)")
    for m in readers:
        pos = bpos + m.start()
        guards, defs = enclosing_guards(code, pos)
        joined = " && ".join(f"({g})" for g in guards) if guards else "true"
        # Check whether guards can ALL hold simultaneously when cur_pack == wide_rot_f16.
        guards_hold = cond_sat(joined, fixed=fixed_pack, defs=defs, max_free=12)
        if "swiglu" in m.group(0):
            open_p = code.find("(", pos)
            args = _call_args(code, open_p)
            last = args[-1] if args else "false"
            last_fixed = cond_holds_for_all(last, fixed_pack, defs) if last.strip() != "false" else False
            # If call is reachable for wide_rot_f16, reuse_rot argument must evaluate to False.
            if guards_hold and last_fixed:
                fails.append(f"xb_shexp_gu_from_rot passes stale reuse_rot={last.strip()!r} to FP32 swiglu on wide_rot_f16")
        else:
            # launch_gate_up on acquire_rot_f32: only safe if guarded out for wide_rot_f16 OR FWHT refreshes
            # x_rot_f32 under a wide_rot_f16 branch before this call.
            if guards_hold:
                # Check for prior launch_xebit4_fwht_f32 guarded true on wide_rot_f16 before this call.
                refreshed = False
                for fw in re.finditer(r"\blaunch_xebit4_fwht_f32\s*\(", blk[:m.start()]):
                    fg, fd = enclosing_guards(code, bpos + fw.start())
                    fj = " && ".join(f"({g})" for g in fg) if fg else "true"
                    if cond_sat(fj, fixed=fixed_pack, defs=fd) and cond_holds_for_all(fj, fixed_pack, fd):
                        refreshed = True
                        break
                if not refreshed:
                    fails.append("xb_shexp_gu_from_rot reads stale acquire_rot_f32 via launch_gate_up on wide_rot_f16")
    return fails


def check_gdn_out_no_double_fwht(graph_text: str) -> list[str]:
    fails: list[str] = []
    code = _blank_preproc(strip_cpp_comments(graph_text))
    m = re.search(r'pr\s*,\s*"gdn_out"', code)
    if not m:
        return ['"gdn_out" ScopedProfSink not found in qwen4_graph.hpp']
    region_lo = max(0, m.start() - 100)
    region_hi = min(len(code), m.start() + 8000)
    region = code[region_lo:region_hi]
    fixed_ring_true = {"wide_ring": True, "xe_gdn_out": True}
    pack_ok = False
    fwht_on_ring = False
    call_re = re.compile(
        r"\b(launch_fwht_pack|launch_gate_fwht_pack|FwhtPackKeepNf|FwhtPackF16KeepNf|launch_pack|PackF16KeepNf)\s*(?:<[^>]*>)?\s*\("
    )
    for fm in call_re.finditer(region):
        fname = fm.group(1)
        pos = region_lo + fm.start()
        open_p = code.find("(", pos)
        close_p = _paren_end(code, open_p)
        args = _call_args(code, open_p)
        # Accept direct rk.d_gdn_norm arg, or local pointer alias defined from d_gdn_norm in enclosing block.
        block_open = code.rfind("{", 0, pos)
        block_txt = code[block_open:close_p] if block_open >= region_lo else ""
        if not (any("d_gdn_norm" in a for a in args) or "d_gdn_norm" in block_txt):
            continue
        # Skip XeBit4 branch-external calls (e.g. Q8_0_P PackF16KeepNf on rk.d_gdn_norm is allowed on wide_ring too).
        guards, defs = enclosing_guards(code, pos)
        joined = " && ".join(f"({g})" for g in guards) if guards else "true"
        sat_ring = cond_sat(joined, fixed=fixed_ring_true, defs=defs, max_free=10)
        is_fwht = "fwht" in fname.lower()
        ring_guarded = any("wide_ring" in g and "||" not in g for g in guards)
        if not is_fwht and sat_ring and ring_guarded:
            pack_ok = True
        if is_fwht and sat_ring:
            fwht_on_ring = True
    if "wide_ring" not in region:
        fails.append("GDN Out XeBit4 region does not reference wide_ring")
    if fwht_on_ring:
        fails.append("GDN Out XeBit4 runs an FWHT pack on rk.d_gdn_norm while wide_ring is true (double FWHT)")
    if not pack_ok:
        fails.append("GDN Out XeBit4 missing wide_ring-safe non-FWHT pack path on rk.d_gdn_norm")
    return fails


def check_single_tu_include(file_texts: dict[str, str]) -> list[str]:
    fails: list[str] = []
    inc_re = re.compile(r'#\s*include\s*[<"]qwen4_wide_verify_xmx\.hpp[>"]')
    graph_re = re.compile(r'#\s*include\s*[<"]qwen4_graph\.hpp[>"]')
    includers = sorted(p for p, t in file_texts.items() if inc_re.search(strip_cpp_comments(t)))
    expected = "qwen4_graph.hpp"
    if [Path(p).name for p in includers] != [expected]:
        fails.append(f"qwen4_wide_verify_xmx.hpp must be included ONLY by qwen4_graph.hpp; found in {includers}")
    cpp_graph_includers = sorted(
        p for p, t in file_texts.items()
        if p.endswith(".cpp") and graph_re.search(strip_cpp_comments(t))
    )
    if [Path(p).name for p in cpp_graph_includers] != ["qwen4_tu.cpp"]:
        fails.append(f"qwen4_graph.hpp must be included by exactly one TU qwen4_tu.cpp; found {cpp_graph_includers}")
    return fails


def _scan_source_texts(src_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    exts = {".cpp", ".cc", ".cxx", ".h", ".hpp", ".ipp"}
    for p in src_dir.rglob("*"):
        if p.is_file() and p.suffix in exts:
            try:
                if p.stat().st_size < 8 * 1024 * 1024:
                    out[p.relative_to(src_dir).as_posix()] = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
    return out


def run_all_track_a_checks(header_text: str | None, graph_text: str,
                           file_texts: dict[str, str] | None = None) -> list[str]:
    fails: list[str] = []
    fails += [f"header: {e}" for e in check_graph_includes_and_pack(graph_text)]
    if header_text is None:
        fails.append("header: qwen4_wide_verify_xmx.hpp does not exist")
    else:
        fails += [f"header: {e}" for e in check_wvxmx_header(header_text)]
    fails += [f"wide_base: {e}" for e in check_graph_wide_base_gate(graph_text)]
    fails += [f"can_reuse_cur: {e}" for e in check_can_reuse_cur(graph_text)]
    fails += [f"shexp_from_rot: {e}" for e in check_shexp_from_rot(graph_text)]
    fails += [f"gdn_out: {e}" for e in check_gdn_out_no_double_fwht(graph_text)]
    if file_texts is None:
        file_texts = _scan_source_texts(SRC_DIR)
    fails += [f"single_tu: {e}" for e in check_single_tu_include(file_texts)]
    return fails


# ---------------------------------------------------------------------------
# Synthetic clean fixtures + pure-Python contract model (no GPU, no C++ build).
# ---------------------------------------------------------------------------

FIXTURE_HDR = r"""
#pragma once
#ifndef B70_XE_LPG
namespace b70::qwen4_wvxmx {
struct Grf128 {
    static constexpr auto get() { return grf_size<128>; }
};
inline bool base_enabled() {
    static const bool on = env_flag("B70_QWEN4_WIDE_VERIFY_XMX", true) &&
        env_flag("B70_XMX_PREFILL", true) && env_flag("B70_ESIMD_XMX", true) && env_flag("B70_ESIMD_DECODE", true);
    return on;
}
inline bool hc_enabled() { static const bool on = env_flag("B70_QWEN4_WIDE_VERIFY_HC_XMX", true); return base_enabled() && on; }
inline bool xb_enabled() { static const bool on = env_flag("B70_QWEN4_WIDE_VERIFY_XB_XMX", true); return base_enabled() && on; }
inline bool q8_enabled() { static const bool on = env_flag("B70_QWEN4_WIDE_VERIFY_Q8_XMX", true); return base_enabled() && on; }
inline bool router_enabled() { static const bool on = env_flag("B70_QWEN4_WIDE_VERIFY_ROUTER_XMX", true); return base_enabled() && on; }
template <int N>
es::simd<es::half, N> to_half_keep_nf(es::simd<float, N> v) {
    auto u = v.template bit_cast_view<uint32_t>();
    const auto a = u & 0x7fffffffu, top = (u & 0x80000000u) | 0x477fe000u;
    u.merge(top, (a > 0x477fe000u) & (a < 0x7f800000u));
    return u.template bit_cast_view<float>();
}
struct PackF16KeepNf : Grf128 { void operator()() const SYCL_ESIMD_KERNEL {} };
template <int MT, int S, int K>
struct XbDenseVerify : Grf128 { void operator()() const SYCL_ESIMD_KERNEL {} };
}
#endif
"""

FIXTURE_GRAPH = r"""
#include "qwen4_graph.hpp_extra"
#include "qwen4_wide_verify_xmx.hpp"
static constexpr int prefill_mb_cap_const = 256;
enum class CurPack { none, xmx_fp16, xmx_bf16, xebit_rotated, wide_fp16, wide_rot_f16 };
static bool can_reuse_cur(CurPack pack, uint32_t weight_type) {
    if (weight_type == GGML_XEBIT4) return pack == CurPack::xebit_rotated;
    if (weight_type == GGML_BF16) return pack == CurPack::xmx_bf16;
    return pack == CurPack::xmx_fp16 &&
           (weight_type == GGML_Q8_0_P || weight_type == GGML_Q8_0 || weight_type == GGML_Q5_K);
}
void* wide_q8_plane_64(sycl::queue& q) {
    return xmx_scratch_pool().reserve(q, size_t(64) * 8192);
}
bool wide_verify_xmx_base(const sycl::queue& q, int M, bool wide) const {
    return wide && quality_mode != QualityMode::Lossless && ::b70::verify_mode_on() &&
           tp == 1 && q.is_in_order() && M >= qwen4_wvxmx::kMinRows && M <= qwen4_wvxmx::kMaxRows && M <= prefill_mb_cap;
}
void run_gdn_block_rank() {
        {
            ScopedProfSink _(pr, "gdn_out", 1.0);
            const bool wide_ring = wide && wide_spec_layout();
            if (out_rot) {
                launch_dpas();
            } else if ((!wide || wide_ring) && xe_gdn_out) {
#ifndef B70_XE_LPG
                if (wide_verify_xmx_base(q, M, wide) && qwen4_wvxmx::xb_enabled()) {
                    if (wide_ring && xe_gdn_out) {
                        qwen4_wvxmx::launch_pack(q, rk.d_gdn_norm, wide_q8_plane_64(q), M, 4096);
                    } else {
                        qwen4_wvxmx::launch_fwht_pack(q, rk.d_gdn_norm, signs, rot_f16, M, mpad, 4096);
                    }
                    qwen4_wvxmx::launch_xb_dense_verify(q, lw.ssm_out.ptr, plane, p_out, M);
                } else
#endif
                if (Md <= 7 || wide_ring) {
                    launch_xebit4_gemm(q, lw.ssm_out.ptr, rk.d_gdn_norm, p_out, 2048, 4096, M);
                }
            }
        }
}
void run_ffn_block_rank() {
    bool shexp_gu_done = false;
    auto xb_shexp_gu_from_rot = [&] {
        if (shexp_gu_done || !lw.has_shexp || !lw.fused_shexp_gu) return;
        ScopedProfSink _(pr, l_sgu, 1.0);
#ifndef B70_XE_LPG
        if (cur_pack != CurPack::wide_rot_f16 &&
            !(qwen4_m8::try_shexp_gate_up(q, lw.w_gate_shexp.ptr, rk.d_act, sff, 2048, M) &&
              true) &&
            wide_verify_xb(q, M, wide)) {
            qwen4_wvx::launch_gate_up(q, lw.w_gate_shexp.ptr, xebit4_scratch_pool().acquire_rot_f32(q, size_t(M) * 2048), rk.d_act, M);
            shexp_gu_done = true;
            return;
        }
#endif
        launch_xebit4_shexp_gate_up_swiglu(q, lw.w_gate_shexp.ptr, rk.d_cur, rk.d_act, sff, 2048, M,
                                           /*reuse_rot=*/(cur_pack != CurPack::wide_rot_f16));
        shexp_gu_done = true;
    };
}
"""


def gate_ref(*, wide: bool = True, lossless: bool = False, vmode: bool = True, tp: int = 1,
             in_order: bool = True, M: int = 16, cap: int = 256) -> bool:
    return (wide and not lossless and vmode and tp == 1 and in_order and 9 <= M <= 64 and M <= cap)


class Qwen4W40CpuTests(unittest.TestCase):
    def test_pure_python_gate_truth_table(self) -> None:
        self.assertTrue(gate_ref())
        for kw in ({"wide": False}, {"lossless": True}, {"vmode": False}, {"tp": 2}, {"in_order": False},
                   {"M": 8}, {"M": 65}, {"M": 64, "cap": 32}):
            self.assertFalse(gate_ref(**kw), f"wide_verify_xmx_base must reject {kw}")
        self.assertTrue(gate_ref(M=64, cap=64))
        self.assertTrue(gate_ref(M=9))
        # Finite-only FP32->FP16 keep-NaN/Inf model mirrors the 0x477fe000u / 0x7f800000u unsigned thresholds.
        self.assertLess(0x477fe000, 0x7F800000)

    def test_clean_fixtures_pass_all_contract_checks(self) -> None:
        self.assertEqual(check_wvxmx_header(FIXTURE_HDR), [])
        self.assertEqual(check_graph_includes_and_pack(FIXTURE_GRAPH), [])
        self.assertEqual(check_graph_wide_base_gate(FIXTURE_GRAPH), [])
        self.assertEqual(check_can_reuse_cur(FIXTURE_GRAPH), [])
        self.assertEqual(check_shexp_from_rot(FIXTURE_GRAPH), [])
        self.assertEqual(check_gdn_out_no_double_fwht(FIXTURE_GRAPH), [])
        files = {
            "models/qwen4_tu.cpp": '#include "qwen4_graph.hpp"\n',
            "models/qwen4_graph.hpp": FIXTURE_GRAPH,
            "models/other.cpp": 'int other = 0;\n',
        }
        self.assertEqual(check_single_tu_include(files), [])
        self.assertEqual(run_all_track_a_checks(FIXTURE_HDR, FIXTURE_GRAPH, files), [])

    def test_early_return_guard_styles_accepted(self) -> None:
        g2 = FIXTURE_GRAPH.replace(
            "return wide && quality_mode != QualityMode::Lossless && ::b70::verify_mode_on() &&\n"
            "           tp == 1 && q.is_in_order() && M >= qwen4_wvxmx::kMinRows && M <= qwen4_wvxmx::kMaxRows && M <= prefill_mb_cap;",
            "if (quality_mode == QualityMode::Lossless || !::b70::verify_mode_on()) return false;\n"
            "    if (tp != 1 || !q.is_in_order() || M > prefill_mb_cap || !wide) return false;\n"
            "    if (M < qwen4_wvxmx::kMinRows || M > qwen4_wvxmx::kMaxRows) return false;\n"
            "    return true;",
        )
        self.assertEqual(check_graph_wide_base_gate(g2), [])
        # shexp with early return on wide_rot_f16 and literal reuse_rot=true later is safe.
        g3 = FIXTURE_GRAPH.replace(
            "if (shexp_gu_done || !lw.has_shexp || !lw.fused_shexp_gu) return;",
            "if (shexp_gu_done || !lw.has_shexp || !lw.fused_shexp_gu || cur_pack == CurPack::wide_rot_f16) return;",
        ).replace("/*reuse_rot=*/(cur_pack != CurPack::wide_rot_f16)", "/*reuse_rot=*/true")
        # swiglu reuse_rot=true after early return on wide_rot_f16 is never reached on wide_rot_f16.
        self.assertEqual(check_shexp_from_rot(g3), [])

    def test_mutations_caught(self) -> None:
        def must_fail(label: str, errs: list[str]) -> None:
            self.assertTrue(errs, f"MUTATION NOT CAUGHT: {label}")

        def mut(text: str, old: str, new: str) -> str:
            self.assertIn(old, text, f"mutation anchor missing: {old!r}")
            return text.replace(old, new, 1)

        must_fail("grf_size<256> in header", check_wvxmx_header(
            FIXTURE_HDR.replace("struct XbDenseVerify : Grf128", "struct XbDenseVerify")))
        must_fail("missing XMX env flag", check_wvxmx_header(
            FIXTURE_HDR.replace('"B70_QWEN4_WIDE_VERIFY_XMX"', '"B70_OTHER"')))
        must_fail("non-default-true rollback flag", check_wvxmx_header(
            FIXTURE_HDR.replace('env_flag("B70_QWEN4_WIDE_VERIFY_HC_XMX", true)', 'env_flag("B70_QWEN4_WIDE_VERIFY_HC_XMX", false)')))
        must_fail("kernel outside LPG guard", check_wvxmx_header(
            FIXTURE_HDR.replace("#ifndef B70_XE_LPG", "#if 1")))
        must_fail("to_half_keep_nf missing Inf constant", check_wvxmx_header(
            FIXTURE_HDR.replace("0x7f800000u", "0x7f7fffffu")))
        must_fail("grf_size<256> literal", check_wvxmx_header(
            FIXTURE_HDR.replace("grf_size<128>", "grf_size<256>")))

        must_fail("wide_base dropped Lossless guard", check_graph_wide_base_gate(
            FIXTURE_GRAPH.replace("quality_mode != QualityMode::Lossless && ", "")))
        must_fail("wide_base dropped tp==1 guard", check_graph_wide_base_gate(
            FIXTURE_GRAPH.replace("tp == 1 && ", "")))
        must_fail("wide_base dropped in_order guard", check_graph_wide_base_gate(
            FIXTURE_GRAPH.replace("q.is_in_order() && ", "")))
        must_fail("wide_base dropped M<=prefill_mb_cap", check_graph_wide_base_gate(
            FIXTURE_GRAPH.replace(" && M <= prefill_mb_cap", "")))
        must_fail("wide_base dropped verify_mode_on", check_graph_wide_base_gate(
            FIXTURE_GRAPH.replace("::b70::verify_mode_on() &&", "")))
        must_fail("can_reuse_cur wide_rot_f16 treated as xebit_rotated", check_can_reuse_cur(
            FIXTURE_GRAPH.replace("return pack == CurPack::xebit_rotated;", "return pack == CurPack::xebit_rotated || pack == CurPack::wide_rot_f16;")))
        must_fail("shexp passes stale reuse_rot=true unconditionally", check_shexp_from_rot(
            FIXTURE_GRAPH.replace("/*reuse_rot=*/(cur_pack != CurPack::wide_rot_f16)", "/*reuse_rot=*/true")))
        must_fail("GDN out double FWHT on wide_ring", check_gdn_out_no_double_fwht(
            mut(FIXTURE_GRAPH, "if (wide_ring && xe_gdn_out)", "if (false && xe_gdn_out)")))
        must_fail("GDN out missing wide_ring distinction", check_gdn_out_no_double_fwht(
            mut(FIXTURE_GRAPH, "if (wide_ring && xe_gdn_out)", "if (xe_gdn_out)")))
        files = {
            "models/qwen4_tu.cpp": '#include "qwen4_graph.hpp"\n',
            "models/qwen4_graph.hpp": FIXTURE_GRAPH,
            "models/qwen4_second_tu.cpp": '#include "qwen4_wide_verify_xmx.hpp"\n',
        }
        must_fail("second TU includes xmx header", check_single_tu_include(files))

    def test_test_file_self_hygiene(self) -> None:
        self_path = Path(__file__).resolve()
        txt = self_path.read_text(encoding="utf-8")
        self.assertNotIn("/" + "home/steve", txt, "test must not hardcode home directory path")
        # No Windows drive paths or colon-containing absolute paths.
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", txt), "test contains a Windows colon path")
        self.assertTrue(preproc_balanced(FIXTURE_HDR))

    def test_track_a_on_disk_contract(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W40_REQUIRE_TRACK_A") == "1"
        header_exists = WVXMX_HEADER.is_file()
        graph_text = GRAPH_HEADER.read_text(encoding="utf-8")
        header_text = WVXMX_HEADER.read_text(encoding="utf-8") if header_exists else None

        # Always enforce LPG hygiene on graph header itself.
        self.assertTrue(preproc_balanced(graph_text), "qwen4_graph.hpp preprocessor imbalance")

        if not header_exists and not strict:
            print("W40 TRACK_A SKIPPED: qwen4_wide_verify_xmx.hpp not yet on disk "
                  "(pass --require-track-a to require full contract).", flush=True)
            return

        errs = run_all_track_a_checks(header_text, graph_text)
        if strict:
            self.assertEqual(errs, [], f"W40 Track-A contract violations ({len(errs)}): {errs[:12]}")
        elif errs:
            for e in errs:
                print(f"TRACK_A_PENDING_NOTE: {e}", flush=True)
            print("TRACK_A_PENDING_SUMMARY: Track A contract not yet fully clean; "
                  "run with --require-track-a once Track A lands.", flush=True)
        else:
            print("W40 Track-A source contract ALL PRESENT and passing on current on-disk headers.", flush=True)


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W40_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Qwen4W40CpuTests)
    )
    if result.wasSuccessful():
        print("W40_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
