#!/usr/bin/env python3
"""Wave-42 CPU contract gate for Qwen4-35B-A3B Candidate B (B1 + B2 + B3, Track B).

B1: batched multi-row-per-slot ESIMD split-K QSA (qwen4_wide_qsa_fast.hpp + qwen4_graph.hpp).
B2: wide DFlash-2 LM head for m > 8 (qwen4_dflash2.hpp + qwen4_graph.hpp, single-TU isolation).
B3: wide PLE key/value BF16 XMX outside VerifyScope (qwen4_graph.hpp).

Standalone CPU-only unittest script (no GPU, no SYCL compile, no build.sh).
Without --require-track-a: runs clean-fixture, pure-Python reference, mutation and self-hygiene tests,
and prints TRACK_A_PENDING_NOTE (exit 0) if Track A's on-disk edits have not landed yet.
With --require-track-a (or W42_REQUIRE_TRACK_A=1): enforces every Wave-42 source contract on disk.
"""
from __future__ import annotations

import functools
import math
import os
import posixpath
import random
import re
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "arcane" / "src"
MODELS = SRC_DIR / "models"
GRAPH_HEADER = MODELS / "qwen4_graph.hpp"
QSA_FAST_HEADER = MODELS / "qwen4_wide_qsa_fast.hpp"
DF2_HEADER = MODELS / "qwen4_dflash2.hpp"
ENGINE_CPP = ROOT / "arcane" / "tools" / "b70_engine.cpp"

LOSSLESS_SENTINEL = -987654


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
    for ln in text.splitlines():
        s = ln.strip()
        if re.match(r"^#\s*(if|ifdef|ifndef)\b", s):
            depth += 1
        elif re.match(r"^#\s*endif\b", s):
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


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
    return re.sub(r"(?m)^[ \t]*#[^\n]*", lambda m: " " * len(m.group(0)), code)


def _skip_ws(code: str, i: int) -> int:
    while i < len(code) and code[i].isspace():
        i += 1
    return i


def _stmt_span(code: str, start: int) -> tuple[int, int]:
    i = _skip_ws(code, start)
    if i >= len(code):
        return i, i
    if code[i] == "{":
        return i, _brace_end(code, i)
    while i < len(code):
        c = code[i]
        if c == "(":
            i = _paren_end(code, i)
            continue
        if c == "{":
            i = _brace_end(code, i)
            continue
        if c == ";":
            return start, i + 1
        i += 1
    return start, len(code)


def _try_func_span(code: str, name: str) -> tuple[int, int] | None:
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", code):
        open_p = code.find("(", m.start())
        try:
            close_p = _paren_end(code, open_p)
        except AssertionError:
            continue
        j = _skip_ws(code, close_p)
        for _ in range(4):
            mm = re.match(r"(?:const\b|noexcept\b|override\b|final\b|constexpr\b|inline\b|noexcept\s*\([^)]*\))\s*", code[j:])
            if mm:
                j += mm.end()
            else:
                break
        if j < len(code) and code[j] == "{":
            return j, _brace_end(code, j)
    return None


def _try_func_body(code: str, name: str) -> str | None:
    span = _try_func_span(code, name)
    return code[span[0]:span[1]] if span is not None else None


def _split_call_args(code: str, open_paren: int) -> list[str]:
    close = _paren_end(code, open_paren) - 1
    args: list[str] = []
    depth = 0
    cur_start = open_paren + 1
    for i in range(open_paren + 1, close):
        c = code[i]
        if c in "([{":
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
                if po < pos < pe:
                    # Inside the `if (A && B && call())` condition itself: the complete operands
                    # preceding the last top-level `&&` before pos are already guaranteed true.
                    prefix = code[po + 1:pos]
                    depth = 0
                    last_and = -1
                    k = 0
                    while k < len(prefix):
                        ch = prefix[k]
                        if ch in "([{":
                            depth += 1
                        elif ch in ")]}":
                            depth -= 1
                        elif depth == 0 and prefix[k:k + 2] == "&&":
                            last_and = k
                            k += 2
                            continue
                        k += 1
                    pre_g = prefix[:last_and].strip() if last_and >= 0 else ""
                    return (guards + ([pre_g] if pre_g else [])), defs
                decl_m = re.match(r"\s*(?:const\s+)?[A-Za-z_][\w:<>,\s*&]*[\s*&]+([A-Za-z_]\w*)\s*=\s*([^=].*)$", cond.strip(), re.S) if ("=" in cond and "==" not in cond and "&&" not in cond and "!=" not in cond) else None
                def _cond_guard_list(c: str) -> list[str]:
                    return ["(" + decl_m.group(1) + ")"] if decl_m else [c]
                if decl_m:
                    defs = dict(defs)
                    defs[decl_m.group(1)] = decl_m.group(2).strip()
                if ts <= pos < te:
                    tlo, thi = (ts + 1, te - 1) if code[ts:te].lstrip().startswith("{") else (ts, te)
                    return walk(tlo, thi, guards + _cond_guard_list(cond), defs)
                if has_else and es <= pos < ee:
                    if code[es:ee].lstrip().startswith("{"):
                        elo, ehi = code.find("{", es) + 1, ee - 1
                        return walk(elo, ehi, guards + ["!(" + cond + ")"], defs)
                    return walk(es, ee, guards + ["!(" + cond + ")"], defs)
                if te <= pos:
                    then_code = code[ts:te]
                    inner = then_code[1:-1] if then_code.lstrip().startswith("{") else then_code
                    if re.match(r"\s*return\b", inner):
                        guards.append("!(" + cond + ")")
                i = ee_end
                continue
            semi = code.find(";", i)
            br = code.find("{", i)
            if br != -1 and (semi == -1 or br < semi):
                e = _brace_end(code, br)
                if i <= pos < e:
                    return walk(br + 1, e - 1, guards, defs)
                end_stmt = code.find(";", e)
                i = (end_stmt + 1) if (end_stmt != -1 and end_stmt < e + 5) else e
                continue
            if semi == -1 or semi >= hi:
                break
            stmt = code[i:semi + 1]
            if semi < pos:
                m_def = re.match(r"\s*(?:static\s+)?(?:const\s+)?(?:bool|auto)\s+([A-Za-z_]\w*)\s*=\s*([^;{}]+);", stmt)
                if m_def:
                    defs[m_def.group(1)] = m_def.group(2).strip()
            i = semi + 1
        return guards, defs

    return walk(0, len(code), [], {})


def enclosing_brace_bodies(code: str, pos: int) -> list[tuple[int, int]]:
    """All (lo, hi) interior brace spans lexically enclosing pos, smallest first."""
    stack: list[int] = []
    pairs: list[tuple[int, int]] = []
    for i, ch in enumerate(code):
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            lo = stack.pop()
            if lo <= pos < i:
                pairs.append((lo + 1, i))
    pairs.sort(key=lambda ab: ab[1] - ab[0])
    return pairs


# ---------------------------------------------------------------------------
# C++ scalar / ternary expression evaluation for guards.
# ---------------------------------------------------------------------------

class _Any:
    """Permissive placeholder: truthy for `&&`/`||`, +infinity for numeric `<`/`<=`/`>`/`>=` bounds."""
    def __bool__(self) -> bool:
        return True
    def __eq__(self, other: object) -> bool:
        return True
    def __ne__(self, other: object) -> bool:
        return True
    def __lt__(self, other: object) -> bool:
        return isinstance(other, _Any)
    def __le__(self, other: object) -> bool:
        return isinstance(other, _Any)
    def __gt__(self, other: object) -> bool:
        return True
    def __ge__(self, other: object) -> bool:
        return True
    def __getattr__(self, name: str):
        return self
    def __call__(self, *a, **k):
        return self


class _Obj:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class _QObj:
    def __init__(self, in_order: bool):
        self._in_order = in_order
    def is_in_order(self) -> bool:
        return self._in_order


def _inline_defs(cond: str, defs: dict[str, str]) -> str:
    out = cond
    for _ in range(10):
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


def _top_qmark_pos(s: str) -> int:
    depth = 0
    for i, c in enumerate(s):
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "?" and depth == 0:
            return i
    return -1


def _matching_colon(s: str, q_pos: int) -> int:
    depth = 0
    tq = 0
    for i in range(q_pos + 1, len(s)):
        c = s[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif depth == 0:
            if c == "?":
                tq += 1
            elif c == ":":
                if tq == 0:
                    return i
                tq -= 1
    raise AssertionError(f"no matching ':' for '?' at {q_pos}")


def _ternary_to_py(expr: str) -> str:
    s = expr.strip()
    while s.startswith("(") and _paren_end(s, 0) == len(s):
        s = s[1:-1].strip()
    if "?" in s and _top_qmark_pos(s) != -1:
        q_pos = _top_qmark_pos(s)
        colon_pos = _matching_colon(s, q_pos)
        cond = _ternary_to_py(s[:q_pos])
        tpart = _ternary_to_py(s[q_pos + 1:colon_pos])
        fpart = _ternary_to_py(s[colon_pos + 1:])
        return f"({tpart} if ({cond}) else ({fpart}))"
    out = s.replace("&&", " and ").replace("||", " or ")
    out = re.sub(r"!(?!=)", " not ", out)
    out = re.sub(r"\btrue\b", "True", out)
    out = re.sub(r"\bfalse\b", "False", out)
    out = re.sub(r"\bnullptr\b", "None", out)
    return out


@functools.lru_cache(maxsize=32)
def _pure_bool_helper_table(code: str) -> tuple:
    helpers: list[tuple[str, tuple[str, ...], str, re.Pattern]] = []
    pat = re.compile(r"\bbool\s+([A-Za-z_]\w*)\s*\(([^()]*)\)\s*(?:const\s*)?(?:noexcept\s*)?\{\s*return\s+([^;{}]+);\s*\}")
    pat_ext = re.compile(r"\bbool\s+([A-Za-z_]\w*)\s*\(([^()]*)\)\s*(?:const\s*)?(?:noexcept\s*)?\{\s*(?:static\s+)?(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*=\s*([^;{}]+);\s*return\s+([A-Za-z_]\w*)\s*;\s*\}")
    for m in pat_ext.finditer(code):
        raw_params = m.group(2).strip()
        pnames: list[str] = []
        ok = True
        if raw_params:
            for p in raw_params.split(","):
                p_clean = p.split("=")[0].strip()
                ids = re.findall(r"\b([A-Za-z_]\w*)\s*$", p_clean)
                if not ids or p_clean.endswith(("*", "&")):
                    ok = False
                    break
                pnames.append(ids[-1])
        body_expr = re.sub(r"\b" + re.escape(m.group(3)) + r"\b", "(" + m.group(4) + ")", m.group(5))
        if ok and m.group(4) != m.group(5) or (ok and m.group(3) == m.group(5)):
            cpat = re.compile(r"(?<![\w.:])((?:[A-Za-z_]\w*::)*)" + re.escape(m.group(1)) + r"\s*\(")
            helpers.append((m.group(1), tuple(pnames), body_expr, cpat))
    for m in pat.finditer(code):
        raw_params = m.group(2).strip()
        pnames: list[str] = []
        ok = True
        if raw_params:
            for p in raw_params.split(","):
                p_clean = p.split("=")[0].strip()
                ids = re.findall(r"\b([A-Za-z_]\w*)\s*$", p_clean)
                if not ids or p_clean.endswith(("*", "&")):
                    ok = False
                    break
                pnames.append(ids[-1])
        if ok:
            cpat = re.compile(r"(?<![\w.:])((?:[A-Za-z_]\w*::)*)" + re.escape(m.group(1)) + r"\s*\(")
            helpers.append((m.group(1), tuple(pnames), m.group(3).strip(), cpat))
    return tuple(helpers)


def _inline_pure_bool_helpers(expr: str, code: str, max_rounds: int = 4) -> str:
    """Macro-inline pure single-return `bool name(params) { return expr; }` helpers into a guard expression."""
    helpers = _pure_bool_helper_table(code)
    out = expr
    for _ in range(max_rounds):
        replaced_any = False
        for name, pnames, body, cpat in helpers:
            matches = list(cpat.finditer(out))
            for mm in reversed(matches):
                open_p = out.find("(", mm.start())
                try:
                    close_p = _paren_end(out, open_p)
                    args = _split_call_args(out, open_p)
                except AssertionError:
                    continue
                if len(args) != len(pnames):
                    continue
                if pnames:
                    sub = re.sub(r"\b(" + "|".join(re.escape(p) for p in pnames) + r")\b",
                                 lambda im: "(" + args[pnames.index(im.group(1))] + ")", body)
                else:
                    sub = body
                out = out[:mm.start()] + "(" + sub + ")" + out[close_p:]
                replaced_any = True
        if not replaced_any:
            break
    return out


def eval_guard_bool(cond: str, defs: dict[str, str], bindings: dict,
                    env_map: dict[str, bool] | None = None,
                    fn_overrides: dict[str, bool] | None = None,
                    helper_code: str = "") -> bool:
    """Evaluate a C++ boolean guard condition with explicit bindings and permissive unrelated terms."""
    c = _inline_defs(cond, defs)
    if helper_code:
        c = _inline_pure_bool_helpers(c, helper_code)
        c = _inline_defs(c, defs)
    c = re.sub(r"\b(?:static_cast|reinterpret_cast)\s*<[^>]+>\s*", "", c)
    for _ in range(3):
        c = re.sub(r"\b([A-Za-z_]\w*)\s*<[^<>()]{1,80}>\s*\(", r"\1(", c)  # free fn template args fn<T>(...)
    c = re.sub(r"\b(\d+(?:\.\d+)?)[uUlLfF]{1,3}\b", r"\1", c)  # C++ literal suffixes (63u, 1.0f)
    # Neutralize ambient scope mode flags in either polarity (both polarities are permissive here).
    c = re.sub(r"!\s*(?:::)?(?:[A-Za-z_]\w*::)*(?:verify_mode_on|drafter_mode_on)\s*\(\s*\)", "(true)", c)
    c = re.sub(r"(?<![\w:])::?(?:[A-Za-z_]\w*::)*(?:verify_mode_on|drafter_mode_on)\s*\(\s*\)", "(true)", c)
    # Zero-argument free function calls (optionally namespace-qualified, NOT method calls like q.is_in_order()).
    c = re.sub(r'(?<![\w:.])((?:::)?(?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*\(\s*\)',
               lambda m: f'__call0("{m.group(1).split("::")[-1]}")', c)
    # Remaining scope-qualified constants (QualityMode::Lossless, ::b70::GGML_XEBIT4, ...).
    c = re.sub(r'(?<![\w:"])((?:::)?(?:[A-Za-z_]\w*::)+[A-Za-z_]\w*)',
               lambda m: f'__const("{m.group(1)}")', c)
    py = " ".join(_ternary_to_py(c).split())
    env_map = dict(env_map or {})
    fn_overrides = dict(fn_overrides or {})

    def env_flag(name: str, dflt: bool = False):
        return env_map.get(name, dflt)

    const_defaults = {"Lossless": LOSSLESS_SENTINEL, "kHeadDim": 256, "kMaxSplits": 16, "kMinRows": 9, "kMaxRows": 64,
                      "kMax": 64, "kSplitLimit": 16, "MAX_WIDE_SLOTS": 64}

    def __const(qual: str):
        short = qual.split("::")[-1]
        if short in bindings:
            return bindings[short]
        if short in base_env:
            return base_env[short]
        if short in const_defaults:
            return const_defaults[short]
        return _Any()

    def __call0(name: str):
        if name in fn_overrides:
            return fn_overrides[name]
        if ("__fn_" + name) in bindings:
            return bindings["__fn_" + name]
        return True

    base_env = dict(bindings)
    base_env.setdefault("q", _QObj(True))
    base_env.setdefault("cfg", _Obj(head_dim=256, n_embd=2048, n_heads=32, n_head_kv=4))
    base_env.setdefault("w", _Obj(type=1001, N=81920, K=2048, ptr=4096))
    base_env.setdefault("lm", _Obj(dense_dpas_repacked=False, v_cnt=81920, prefix_n=81920, tail_n=0))
    base_env.setdefault("MAX_WIDE_SLOTS", 64)
    base_env.setdefault("prefill_mb_cap", 64)
    base_env.setdefault("tp", 1)
    base_env.setdefault("ple_emb_dim", 2048)
    base_env.setdefault("hc_dim", 8192)
    base_env.setdefault("x", 4096)
    base_env.setdefault("logits", 8192)
    base_env.setdefault("head_plane", 4096)
    base_env.update({
        "GGML_XEBIT4": 1001, "GGML_Q6_K": 1002, "GGML_Q8_0_P": 1003, "GGML_BF16": 1004, "GGML_F16": 1005,
        "env_flag": env_flag, "__const": __const, "__call0": __call0,
        "max": max, "min": min, "abs": abs, "size_t": int, "int": int, "uint32_t": int,
    })
    # Collect bare identifiers outside string literals that are not yet bound.
    py_no_str = re.sub(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'', '""', py)
    for name in set(re.findall(r"\b[A-Za-z_]\w*\b", py_no_str)):
        if name not in base_env and name not in ("and", "or", "not", "True", "False", "None"):
            if re.search(r"\b" + re.escape(name) + r"\s*\(", py_no_str):
                base_env[name] = lambda *a, **k: 4  # unknown fn call -> small truthy int (fits bounds, truthy in &&)
            elif re.search(r"\b" + re.escape(name) + r"\s*\.[A-Za-z_]", py_no_str):
                base_env[name] = _Any()  # unknown struct/object -> permissive attribute holder
            else:
                base_env[name] = 4
    return bool(eval(compile(py, "<cpp-guard>", "eval"), {"__builtins__": {}}, base_env))  # noqa: S307


def eval_int_expr(expr: str, bindings: dict) -> int:
    c = re.sub(r"\b(?:static_cast|reinterpret_cast)\s*<\s*\w+\s*>\s*", "", expr)
    py = " ".join(_ternary_to_py(c).split())
    return int(eval(compile(py, "<cpp-expr>", "eval"), {"__builtins__": {}}, dict(bindings)))  # noqa: S307


def env_default_true_ok(code: str, env: str) -> bool:
    e = re.escape(env)
    if re.search(rf'env_flag\s*\(\s*"{e}"\s*,\s*true\s*\)', code):
        return True
    if re.search(rf'env_\w*\s*\(\s*"{e}"\s*,\s*true\s*\)', code):
        return True
    if f'getenv("{env}")' in code and ("s[0] == '0'" in code or '"0") != 0' in code or '"0") == 0' in code):
        return True
    return False


def helper_fns_reading_env(all_code: str, env: str) -> set[str]:
    """Zero-arg helper function names whose definition reads `env` (for env rollback sensitivity)."""
    code = _blank_preproc(strip_cpp_comments(all_code))
    names: set[str] = set()
    for m in re.finditer(re.escape(env), code):
        for b in reversed(enclosing_brace_bodies(code, m.start())):
            head = code[max(0, b[0] - 320):b[0] - 1]
            fm = re.search(r"([A-Za-z_]\w*)\s*\([^(){};]*\)\s*(?:const\s*)?(?:noexcept\s*)?$", head)
            if fm and fm.group(1) not in ("if", "for", "while", "switch", "catch"):
                names.add(fm.group(1))
                break
    return names


def _guard_honors_env(guard_conj: str, defs: dict[str, str], env: str, bindings: dict,
                      all_code: str) -> bool:
    inlined = _inline_defs(guard_conj, defs)
    if all_code:
        inlined = _inline_pure_bool_helpers(inlined, all_code)
    helpers = helper_fns_reading_env(all_code, env)
    direct = env in inlined
    via_helper = any(re.search(r"\b" + re.escape(h) + r"\s*\(", inlined) for h in helpers)
    if not (direct or via_helper):
        return False
    base = eval_guard_bool(guard_conj, defs, bindings, env_map={env: True},
                           fn_overrides={h: True for h in helpers}, helper_code=all_code)
    off = eval_guard_bool(guard_conj, defs, bindings, env_map={env: False},
                          fn_overrides={h: False for h in helpers}, helper_code=all_code)
    return bool(base and not off)


# ---------------------------------------------------------------------------
# B1: batched multi-row-per-slot ESIMD split-K QSA contract.
# ---------------------------------------------------------------------------

def check_b1_qsa_header(qsa_fast_text: str | None) -> list[str]:
    fails: list[str] = []
    if not qsa_fast_text:
        return ["qwen4_wide_qsa_fast.hpp missing"]
    if not preproc_balanced(qsa_fast_text):
        fails.append("qwen4_wide_qsa_fast.hpp preprocessor imbalance")
    code = strip_cpp_comments(qsa_fast_text)
    comp = compact_code(qsa_fast_text)
    if "grf_size<128>" not in comp:
        fails.append("qwen4_wide_qsa_fast.hpp missing grf_size<128>")
    if "grf_size<256>" in comp:
        fails.append("qwen4_wide_qsa_fast.hpp uses forbidden grf_size<256>")
    if not re.search(r"template\s*<[^>]*\bbool\s+Q8_KV\b", code):
        fails.append("qwen4_wide_qsa_fast.hpp missing Q8_KV boolean template parameter")

    # Causal mask of the form t > pos0 + r (or pos0 + r < t / t >= pos0 + r + 1) mapping to -inf.
    mask_re = re.compile(
        r"(?:[A-Za-z_]\w*\s*>\s*pos\w*\s*\+\s*r\w*"
        r"|[A-Za-z_]\w*\s*>=\s*pos\w*\s*\+\s*r\w*\s*\+\s*1"
        r"|pos\w*\s*\+\s*r\w*\s*<\s*[A-Za-z_]\w*)"
    )
    mask_ok = False
    for m in mask_re.finditer(comp):
        win = comp[max(0, m.start() - 40):m.end() + 160]
        if "-inf" in win or "infinity" in win or "kFloor" in win or "-INFINITY" in win or "quiet_NaN" in win or "numeric_limits<float>::infinity" in win:
            mask_ok = True
            break
    # Also accept row-local causal window form: len = pos + 1, end = min(len, ...), keys >= end masked to -inf
    # (for row at position pos this is mathematically t > pos -> -inf).
    if not mask_ok:
        range_causal = bool(re.search(r"len=pos\w*\+1(?![0-9])", comp)) and "min(len," in comp
        if range_causal:
            for m in re.finditer(r">=end", comp):
                win = comp[max(0, m.start() - 20):m.end() + 140]
                if "infinity" in win or "-inf" in win:
                    mask_ok = True
                    break
    if not mask_ok:
        fails.append("qwen4_wide_qsa_fast.hpp lacks strict causal mask (t > pos0 + r -> -inf or bounded pos + 1 window)")
    if not re.search(r"\bsmax\s*==\s*0(\.0f?)?\b|\bsmax\s*>\s*0(\.0f?)?\b", comp):
        fails.append("qwen4_wide_qsa_fast.hpp Q8_0 scale handling missing explicit smax==0 / smax>0 guard")
    return fails



def check_b1_graph(graph_text: str, qsa_fast_text: str | None = None) -> list[str]:
    fails: list[str] = []
    if not graph_text:
        return ["qwen4_graph.hpp missing"]
    if not preproc_balanced(graph_text):
        fails.append("qwen4_graph.hpp preprocessor imbalance")
    code = _blank_preproc(strip_cpp_comments(graph_text))
    qsa_code = strip_cpp_comments(qsa_fast_text or "")
    all_code = code + "\n" + qsa_code

    # Locate the slot_qsa QSA-attention region (contains for_slot_spans / launch_qsa_decode_attn / d_wide_qsa_part).
    slot_regions: list[tuple[int, int]] = []
    for m in re.finditer(r"\bif\s*\(\s*slot_qsa\s*\)\s*\{", code):
        b_open = code.find("{", m.start())
        try:
            b_end = _brace_end(code, b_open)
        except AssertionError:
            continue
        blk = code[b_open:b_end]
        if "for_slot_spans" in blk or "launch_qsa_decode_attn" in blk or "d_wide_qsa_part" in blk:
            slot_regions.append((m.start(), b_end))
    if not slot_regions:
        return fails + ["slot_qsa attention branch not found in qwen4_graph.hpp"]

    base_bind = {
        "quality_mode": 1, "wide_qsa_splitk": True, "wide": True, "slot_qsa": True, "q8_kv": True,
        "M": 8, "m": 8, "rows": 8, "wide_slots": 8, "prefill_mb_cap": 64, "h_loc": 16, "kv_loc": 2,
        "head_cap": 32, "cfg": _Obj(head_dim=256), "q": _QObj(True), "is_in_order": True,
        "slots": 1, "positions": 1, "scratch": 1, "scratch_cap": 10**9, "a": _Obj(splits=4, slot_ctx=12288, kv_heads=2),
        "any_multi_row": True, "max_span_rows": 8, "max_pos": 100, "slot_ctx": 12288,
    }
    ll_bind = dict(base_bind, quality_mode=LOSSLESS_SENTINEL)
    oo_bind = dict(base_bind, q=_QObj(False), is_in_order=False)

    def launcher_env_ok(fn_name: str, guard_conj: str, defs: dict[str, str]) -> bool:
        if _guard_honors_env(guard_conj, defs, "B70_QWEN4_WIDE_QSA_SLOT_ESIMD", base_bind, all_code):
            return True
        # Or the called fast-header launcher itself gates on the env flag at its launch/return-true point.
        span = _try_func_span(qsa_code, fn_name) if qsa_code else None
        if not span:
            return False
        body_txt = qsa_code[span[0]:span[1]]
        for mm in re.finditer(r"\breturn\s+true\s*;", body_txt):
            rp = span[0] + mm.start()
            qg, qd = enclosing_guards(qsa_code, rp)
            qgc = " && ".join("(" + x + ")" for x in qg) if qg else "true"
            if _guard_honors_env(qgc, qd, "B70_QWEN4_WIDE_QSA_SLOT_ESIMD", base_bind, all_code):
                return True
        return False

    found_ok = False
    best_reasons: list[str] = ["no qualifying batched guard found"]
    for r_lo, r_hi in slot_regions:
        slot_blk = code[r_lo:r_hi]
        # Batched QSA launcher calls from qwen4_wide::fast (or slot-specific try_launch*) inside slot_qsa.
        candidates: list[tuple[int, str]] = []
        for m in re.finditer(r"\b((?:qwen4_wide::fast::|fast::)[A-Za-z_]\w*|try_launch_slot\w*|launch_slot\w*)\s*(?:<[^;{}]*>)?\s*\(", slot_blk):
            fn_full = m.group(1)
            fn_short = fn_full.split("::")[-1]
            if fn_short == "try_launch" and "d_wide_qsa_part" not in slot_blk:
                continue
            candidates.append((r_lo + m.start(), fn_short))

        for pos, fn_short in candidates:
            guards, defs = enclosing_guards(code, pos)
            guard_conj = " && ".join("(" + g + ")" for g in guards) if guards else "true"
            reasons: list[str] = []
            try:
                if not eval_guard_bool(guard_conj, defs, base_bind, env_map={"B70_QWEN4_WIDE_QSA_SLOT_ESIMD": True}, helper_code=all_code):
                    reasons.append("guard not active in normal non-Lossless in-order case")
                if eval_guard_bool(guard_conj, defs, ll_bind, env_map={"B70_QWEN4_WIDE_QSA_SLOT_ESIMD": True}, helper_code=all_code):
                    reasons.append("Lossless guard missing (quality_mode != QualityMode::Lossless)")
                if eval_guard_bool(guard_conj, defs, oo_bind, env_map={"B70_QWEN4_WIDE_QSA_SLOT_ESIMD": True}, helper_code=all_code):
                    reasons.append("in-order queue guard missing (q.is_in_order())")
            except Exception as e:
                reasons.append(f"guard evaluation failed: {e!r}")
            if not launcher_env_ok(fn_short, guard_conj, defs):
                reasons.append("B70_QWEN4_WIDE_QSA_SLOT_ESIMD rollback (default true) does not gate slot QSA path")

            # Q8_0 + FP16 template instantiations on the batched path (in slot region or launcher dispatch).
            scomp = re.sub(r"\s+", "", slot_blk)
            combined_q8_fp16 = (bool(re.search(r"<\s*true\s*>", slot_blk)) and bool(re.search(r"<\s*false\s*>", slot_blk))) or (
                ("q8_kv" in slot_blk) and ("<true>" in scomp and "<false>" in scomp))
            if not combined_q8_fp16:
                reasons.append("batched QSA path does not instantiate both Q8_0 (<true>) and FP16 (<false>) templates")

            # d_wide_qsa_part bounds check (in slot region) or launcher partial-scratch capacity check (scratch_floats vs scratch_cap).
            slot_has_bound = bool(re.search(
                r"\b[A-Za-z_]\w*(?:cap|size|bytes|floats|count|need)\b\s*(?:<=|>=|<|>)\s*[A-Za-z_]\w*",
                re.sub(r"\s+", "", slot_blk))) and ("d_wide_qsa_part" in slot_blk or "partial_floats" in slot_blk)
            lspan = _try_func_span(qsa_code, fn_short) if qsa_code else None
            launcher_has_bound = False
            if lspan:
                lb_comp = re.sub(r"\s+", "", qsa_code[lspan[0]:lspan[1]])
                launcher_has_bound = bool(re.search(
                    r"(?:scratch_floats|partial_floats)\([^;]{0,100}\)\s*(?:<=|>=|<|>)\s*\w*(?:cap|size|bytes|floats)\w*", lb_comp))
            if not (slot_has_bound or launcher_has_bound):
                reasons.append("d_wide_qsa_part / partial scratch buffer sizing bounds check missing on batched QSA path")

            if not reasons:
                found_ok = True
                break
            if best_reasons == ["no qualifying batched guard found"] or len(reasons) < len(best_reasons):
                best_reasons = reasons
        if found_ok:
            break
    if not found_ok:
        fails += [f"B1 slot QSA batched path invalid: {r}" for r in best_reasons]
    if not env_default_true_ok(graph_text + "\n" + (qsa_fast_text or ""), "B70_QWEN4_WIDE_QSA_SLOT_ESIMD"):
        fails.append("B70_QWEN4_WIDE_QSA_SLOT_ESIMD not default-true in graph/QSA fast headers")
    return fails


# ---------------------------------------------------------------------------
# B2: wide df2_lm_head (m > 8) + include order + strict single-TU isolation.
# ---------------------------------------------------------------------------

def _include_directives(text: str, rel_path: str = "") -> list[tuple[int, str, str]]:
    """(line_number, raw_include_target, normalized_include_target) for #include lines."""
    out = []
    base_dir = posixpath.dirname(posixpath.normpath(rel_path.replace("\\", "/"))) if rel_path else ""
    for ln_no, ln in enumerate(text.splitlines(), start=1):
        s = ln.strip()
        m = re.match(r'^#\s*include\s*[<"]([^>"]+)[>"]', s)
        if m:
            raw = m.group(1).replace("\\", "/")
            norm = posixpath.normpath(posixpath.join(base_dir, raw)) if base_dir else posixpath.normpath(raw)
            out.append((ln_no, raw, norm))
    return out


def _include_matches(norm_target: str, basename: str) -> bool:
    return norm_target == basename or norm_target.endswith("/" + basename) or posixpath.basename(norm_target) == basename


def check_b2_include_order(graph_text: str) -> list[str]:
    fails: list[str] = []
    incs = _include_directives(graph_text, "arcane/src/models/qwen4_graph.hpp")
    dflash2_lines = [ln for ln, _raw, norm in incs if _include_matches(norm, "qwen4_dflash2.hpp")]
    xmx_lines = [ln for ln, _raw, norm in incs if _include_matches(norm, "qwen4_wide_verify_xmx.hpp")]
    if not dflash2_lines:
        fails.append("qwen4_graph.hpp does not include qwen4_dflash2.hpp")
    if not xmx_lines:
        fails.append("qwen4_graph.hpp does not include qwen4_wide_verify_xmx.hpp")
    if dflash2_lines and xmx_lines and min(dflash2_lines) < max(xmx_lines):
        fails.append(f"qwen4_dflash2.hpp (line {min(dflash2_lines)}) must be included after qwen4_wide_verify_xmx.hpp (line {max(xmx_lines)})")
    return fails


def check_b2_single_tu(file_texts: dict[str, str]) -> list[str]:
    fails: list[str] = []
    norm_files: dict[str, str] = {}
    for rel, txt in file_texts.items():
        nrel = posixpath.normpath(rel.replace("\\", "/"))
        nrel = re.sub(r"^(?:\.\./)*", "", nrel)
        norm_files[nrel] = txt

    graph_key = next((k for k in sorted(norm_files) if k.endswith("models/qwen4_graph.hpp") or k == "qwen4_graph.hpp"), None)
    if graph_key is None:
        fails.append("models/qwen4_graph.hpp not found in source file map")
    else:
        gincs = _include_directives(norm_files[graph_key], graph_key)
        for req in ("qwen4_dflash2.hpp", "qwen4_wide_verify_xmx.hpp"):
            if not any(_include_matches(norm, req) for _ln, _r, norm in gincs):
                fails.append(f"{graph_key} missing #include of {req}")

    eng_keys = [k for k in sorted(norm_files) if posixpath.basename(k) == "b70_engine.cpp"]
    if not eng_keys:
        fails.append("b70_engine.cpp not found in source file map")
    for ek in eng_keys:
        eincs = _include_directives(norm_files[ek], ek)
        for bad in ("qwen4_dflash2.hpp", "qwen4_wide_verify_xmx.hpp"):
            if any(_include_matches(norm, bad) for _ln, _r, norm in eincs):
                fails.append(f"{ek} must not include {bad} (only qwen4_dflash2_host.hpp allowed; single-TU rule)")
        if not any(_include_matches(norm, "qwen4_dflash2_host.hpp") for _ln, _r, norm in eincs):
            fails.append(f"{ek} must include qwen4_dflash2_host.hpp")

    # No other production translation unit may directly include either device header.
    for rel, txt in sorted(norm_files.items()):
        if any(k in rel for k in ("/tests/", "tests/", "test_")):
            continue
        if graph_key is not None and rel == graph_key:
            continue
        if not rel.endswith((".cpp", ".cc", ".cxx")):
            continue
        if posixpath.basename(rel) == "b70_engine.cpp":
            continue  # already reported above with exact error
        incs = _include_directives(txt, rel)
        for bad in ("qwen4_dflash2.hpp", "qwen4_wide_verify_xmx.hpp"):
            if any(_include_matches(norm, bad) for _ln, _r, norm in incs):
                fails.append(f"unauthorized TU {rel} includes {bad} (strictly 1 TU: qwen4_tu.o)")
    return fails


def check_b2_lm_head(df2_text: str, graph_text: str, df2_wide_text: str = "") -> list[str]:
    fails: list[str] = []
    if not df2_text:
        return ["qwen4_dflash2.hpp missing"]
    if not preproc_balanced(df2_text):
        fails.append("qwen4_dflash2.hpp preprocessor imbalance")
    code = _blank_preproc(strip_cpp_comments(df2_text))
    all_code = code + "\n" + strip_cpp_comments(graph_text) + "\n" + strip_cpp_comments(df2_wide_text or "")

    if not env_default_true_ok(df2_text + "\n" + graph_text + "\n" + (df2_wide_text or ""), "B70_QWEN4_DF2_WIDE_LMHEAD"):
        fails.append("B70_QWEN4_DF2_WIDE_LMHEAD missing or not default-true rollback flag")

    wl_assigns = [r for r in re.findall(r"\b(?:const\s+)?bool\s+wide_lm\s*=\s*([^;{}]+);", code)
                  if r.count("(") == r.count(")")]
    xb_base = {
        "wide_lm": True, "wide_dpas": True, "m": 16, "M": 16, "E": 2048, "use_sl": False, "tp": 1,
        "w": _Obj(type=1001, N=81920, K=2048, ptr=4096),
        "lm": _Obj(dense_dpas_repacked=False, v_cnt=81920),
        "dense_dpas_repacked": False, "q": _QObj(True),
    }
    q6_base = {
        "wide_lm": True, "wide_dpas": True, "m": 16, "M": 16, "E": 2048, "use_sl": False, "tp": 1,
        "w": _Obj(type=1002, N=81920, K=2048, ptr=4096),
        "lm": _Obj(dense_dpas_repacked=True, v_cnt=81920),
        "dense_dpas_repacked": True, "q": _QObj(True),
    }

    def guard_ok_at(pos: int, base: dict, is_xb: bool) -> list[str]:
        guards, defs = enclosing_guards(code, pos)
        gc = " && ".join("(" + g + ")" for g in guards) if guards else "true"
        defs2 = dict(defs)
        if "wide_lm" in gc and "wide_lm" not in defs2 and wl_assigns:
            defs2["wide_lm"] = wl_assigns[0]
        rs: list[str] = []
        def ev(b, env_on=True):
            return eval_guard_bool(gc, defs2, b, env_map={"B70_QWEN4_DF2_WIDE_LMHEAD": env_on}, helper_code=all_code)
        try:
            if not ev(base):
                rs.append("branch not active at wide_lm=true, m=16, default env")
            b_w_off = dict(base, wide_lm=False, wide_dpas=False)
            if ev(b_w_off):
                rs.append("wide_lm guard missing on wide lm_head branch")
            b_m8 = dict(base, m=8, M=8)
            if ev(b_m8):
                rs.append("m > 8 guard missing on wide lm_head branch")
            if is_xb:
                b_type = dict(base, w=_Obj(type=1002, N=81920, K=2048, ptr=1))
            else:
                b_type = dict(base, w=_Obj(type=1003, N=81920, K=2048, ptr=1))
            if ev(b_type):
                rs.append("GGML weight type guard wrong on wide lm_head branch")
            if not is_xb:
                b_unrep = dict(base, lm=_Obj(dense_dpas_repacked=False, v_cnt=81920), dense_dpas_repacked=False)
                if ev(b_unrep):
                    rs.append("repacked (dense_dpas_repacked) guard missing on GGML_Q6_K launch_head branch")
        except Exception as e:
            rs.append(f"guard eval error {e!r}")
        if not _guard_honors_env(gc, defs2, "B70_QWEN4_DF2_WIDE_LMHEAD", base, all_code):
            rs.append("B70_QWEN4_DF2_WIDE_LMHEAD rollback flag does not gate wide lm_head branch")
        return rs

    xb_positions = [m.start() for m in re.finditer(r"\blaunch_xb_dense_verify\s*(?:<[^>]+>)?\s*\(", code)]
    xb_ok = any(not guard_ok_at(p, xb_base, True) for p in xb_positions)
    if not xb_ok:
        fails.append("wide_lm && m > 8 && GGML_XEBIT4 -> launch_xb_dense_verify branch missing or guard incomplete")

    lh_positions = [m.start() for m in re.finditer(r"(?<![A-Za-z0-9_])launch_head\s*\(", code)]
    lh_ok = any(not guard_ok_at(p, q6_base, False) for p in lh_positions)
    if not lh_ok:
        fails.append("wide_lm && m > 8 && repacked GGML_Q6_K -> launch_head branch missing or guard incomplete")

    # Lossless stays wide_dpas=false -> wide_lm=false.
    if not re.search(r"\bbool\s+wide_dpas\s*=\s*false\b", code):
        fails.append("wide_dpas parameter must default to false in qwen4_dflash2.hpp")
    wl_dep_ok = False
    for rhs in wl_assigns:
        if "wide_dpas" not in rhs:
            continue
        try:
            off_val = eval_guard_bool(rhs, {}, {"wide_dpas": False}, helper_code=all_code)
            on_val = eval_guard_bool(rhs, {}, {"wide_dpas": True}, helper_code=all_code)
            if (not off_val) and on_val:
                wl_dep_ok = True
        except Exception:
            pass
    if not wl_dep_ok:
        fails.append("wide_lm is not forced false when wide_dpas=false (Lossless contract)")

    # Caller in qwen4_graph.hpp passes quality_mode != QualityMode::Lossless (or guards call on it).
    gcode = _blank_preproc(strip_cpp_comments(graph_text))
    call_ok = False
    for m in re.finditer(r"\bforward_topk_batch_rank\s*\(", gcode):
        op = gcode.find("(", m.start())
        try:
            args = _split_call_args(gcode, op)
            j = _skip_ws(gcode, _paren_end(gcode, op))
            if j < len(gcode) and gcode[j] == "{":
                continue  # definition, not a call
        except AssertionError:
            continue
        last_arg = args[-1] if args else ""
        guards, defs = enclosing_guards(gcode, m.start())
        gc = " && ".join("(" + g + ")" for g in guards) if guards else "true"
        try:
            last_ll = eval_guard_bool(last_arg, defs, {"quality_mode": LOSSLESS_SENTINEL})
            last_nl = eval_guard_bool(last_arg, defs, {"quality_mode": 1})
            g_ll = eval_guard_bool(gc, defs, {"quality_mode": LOSSLESS_SENTINEL})
            g_nl = eval_guard_bool(gc, defs, {"quality_mode": 1})
            if (not last_ll and last_nl) or (not g_ll and g_nl):
                call_ok = True
                break
        except Exception:
            pass
    if not call_ok:
        fails.append("forward_topk_batch_rank wide_dpas argument is not quality_mode != QualityMode::Lossless in qwen4_graph.hpp")
    return fails


# ---------------------------------------------------------------------------
# B3: wide ple_key_val BF16 XMX outside VerifyScope (qwen4_graph.hpp).
# ---------------------------------------------------------------------------

def _mask_cpp_strings(code: str) -> str:
    out = list(code)
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == "'" and i and code[i - 1].isalnum() and i + 1 < n and code[i + 1].isalnum():
            i += 1  # a digit separator, as in 5'000'000
            continue
        if ch in ('"', "'"):
            q = ch
            j = i + 1
            while j < n and code[j] != q:
                if code[j] == "\\":
                    out[j] = " "
                    out[j + 1] = " " if j + 1 < n else " "
                    j += 2
                    continue
                if code[j] != "\n":
                    out[j] = " "
                j += 1
            out[i] = " "
            if j < n:
                out[j] = " "
            i = j + 1
        else:
            i += 1
    return "".join(out)


def _direct_scope_text(seg: str) -> str:
    """`seg` (inside one brace level) with nested `{...}` blocks blanked out."""
    chars = list(seg)
    i = 0
    while i < len(seg):
        if seg[i] == "{":
            try:
                e = _brace_end(seg, i)
            except AssertionError:
                e = len(seg)
            for j in range(i, min(e, len(seg))):
                chars[j] = " "
            i = e
        else:
            i += 1
    return "".join(chars)


def _lexically_inside_verify_scope(code: str, pos: int) -> bool:
    c = _mask_cpp_strings(code)
    depth = 0
    scopes_checked = 0
    for i in range(pos - 1, -1, -1):
        if c[i] == "}":
            depth += 1
        elif c[i] == "{":
            if depth > 0:
                depth -= 1
            else:
                # i is an opening brace of a block directly enclosing pos.
                seg = _direct_scope_text(c[i + 1:pos])
                for m in re.finditer(r"\bVerifyScope\s+([A-Za-z_]\w*)\s*(?:\(([^)]*)\))?\s*[;{]", seg):
                    arg = (m.group(2) or "true").strip()
                    if arg not in ("false", "0"):
                        return True
                scopes_checked += 1
                if scopes_checked >= 12:
                    break
    return False


def _bf16_xmx_for_weight(body: str, weight_name: str) -> bool:
    # Direct call: launch_gemm_xmx_dpas<GGML_BF16...>(q, lw.ple_key..., ...) inside one launch statement.
    for m in re.finditer(re.escape(weight_name) + r"\b", body):
        if body[m.end():m.end() + 5] == ".type":
            continue  # type-guard reference, not a projection call
        prev_ch = body[:m.start()].rstrip()[-1:] if body[:m.start()].rstrip() else ""
        if prev_ch not in ("(", ",", ":", "{"):
            continue  # member-of-something-else / not an argument position
        stmt_lo = max(body.rfind(";", 0, m.start()), body.rfind("{", 0, m.start())) + 1
        ends = [x for x in (body.find(";", m.end()), body.find("{", m.end())) if x != -1]
        stmt_hi = min(ends) if ends else len(body)
        stmt = body[stmt_lo:stmt_hi]
        if "launch_gemm_xmx_dpas" in stmt and "GGML_BF16" in stmt:
            return True
    # Helper/lambda style: a local lambda body has launch_gemm_xmx_dpas + GGML_BF16 and is invoked with weight_name.
    for m in re.finditer(r"(?:auto|const\s+auto)\s+([A-Za-z_]\w*)\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*(?:->\s*\w+\s*)?\{", body):
        fn_name = m.group(1)
        lb = body.find("{", m.end() - 1)
        try:
            le = _brace_end(body, lb)
        except AssertionError:
            continue
        lbody = body[lb:le]
        if "launch_gemm_xmx_dpas" in lbody and "GGML_BF16" in lbody:
            if re.search(r"\b" + re.escape(fn_name) + r"\s*\([^;]*\b" + re.escape(weight_name) + r"\b", body):
                return True
    return False


def check_b3_ple_xmx(graph_text: str) -> list[str]:
    fails: list[str] = []
    if not graph_text:
        return ["qwen4_graph.hpp missing"]
    code = _blank_preproc(strip_cpp_comments(graph_text))
    if not preproc_balanced(graph_text):
        fails.append("qwen4_graph.hpp preprocessor imbalance")
    if not env_default_true_ok(graph_text, "B70_QWEN4_WIDE_PLE_XMX"):
        fails.append("B70_QWEN4_WIDE_PLE_XMX missing or not default-true rollback flag")

    base = {
        "wide": True, "quality_mode": 1, "M": 64, "m": 64, "M_ver": 64, "q": _QObj(True),
        "ple_xmx_on": True, "cfg": _Obj(n_embd=2048),
    }

    def guard_passes(gc: str, defs: dict[str, str]) -> bool:
        def ev(b, env_on=True):
            return eval_guard_bool(gc, defs, b, env_map={"B70_QWEN4_WIDE_PLE_XMX": env_on}, helper_code=code)
        try:
            if not ev(base):
                return False
            if ev(dict(base, wide=False)):
                return False
            if ev(dict(base, quality_mode=LOSSLESS_SENTINEL)):
                return False
            if ev(dict(base, M=8, m=8)):
                return False
            if not ev(dict(base, M=9, m=9)):
                return False
        except Exception:
            return False
        return _guard_honors_env(gc, defs, "B70_QWEN4_WIDE_PLE_XMX", base, code)

    found_pair = False
    checked = 0
    for m in re.finditer(r"\blw\.ple_key\b", code):
        p = m.start()
        if code[m.end():m.end() + 5] == ".type":
            continue
        prev_ch = code[:p].rstrip()[-1:] if code[:p].rstrip() else ""
        if prev_ch not in ("(", ",", ":"):
            continue
        # Only projection call sites for wide PLE (exclude weight upload/init lines).
        tail = code[p:p + 220]
        if "d_ple_key" not in tail or "launch" not in tail:
            continue
        checked += 1
        guards, defs = enclosing_guards(code, p)
        gc = " && ".join("(" + g + ")" for g in guards) if guards else "true"
        if not guard_passes(gc, defs):
            continue
        # Immediate enclosing brace body (the guarded fast branch itself, never a wider function that
        # merely contains unrelated fallback XMX calls elsewhere).
        bodies = enclosing_brace_bodies(_mask_cpp_strings(code), p)
        for blo, bhi in bodies[:1]:
            blk = code[blo:bhi]
            if "lw.ple_value" not in blk:
                continue
            if not _bf16_xmx_for_weight(blk, "lw.ple_key") or not _bf16_xmx_for_weight(blk, "lw.ple_value"):
                continue
            pos_k = p
            pos_v = blo + blk.find("lw.ple_value")
            if _lexically_inside_verify_scope(code, pos_k) or _lexically_inside_verify_scope(code, pos_v):
                continue
            found_pair = True
            break
        if found_pair:
            break

    if not found_pair:
        fails.append("B3 wide && quality_mode != QualityMode::Lossless && M >= 9 BF16 XMX (lexically outside VerifyScope; runtime-gated by wide_verify_xmx_base) "
                     f"for both lw.ple_key and lw.ple_value not verified (checked {checked} sites)")
    return fails


# ---------------------------------------------------------------------------
# Aggregate Track-A source contract + filesystem scan.
# ---------------------------------------------------------------------------

def _scan_source_texts() -> dict[str, str]:
    out: dict[str, str] = {}
    seen_real: set[Path] = set()
    roots = [SRC_DIR, ROOT / "arcane" / "include", ROOT / "arcane" / "tools"]
    for base in roots:
        if not base.is_dir():
            continue
        for ext in ("*.cpp", "*.hpp", "*.cc", "*.h", "*.cxx"):
            for p in sorted(base.rglob(ext)):
                if "build" in p.parts:
                    continue
                try:
                    rp = p.resolve()
                except OSError:
                    continue
                if rp in seen_real:
                    continue
                seen_real.add(rp)
                try:
                    rel = p.relative_to(ROOT).as_posix()
                except ValueError:
                    rel = str(p)
                try:
                    out[rel] = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    pass
    return out


def run_all_track_a_checks(graph_text: str, qsa_fast_text: str | None, df2_text: str | None,
                           file_texts: dict[str, str] | None = None) -> list[str]:
    if file_texts is None:
        file_texts = _scan_source_texts()
    df2_wide_text = next((txt for rel, txt in file_texts.items()
                          if posixpath.normpath(rel.replace("\\", "/")).endswith("models/qwen4_df2_wide.hpp")), "")
    fails: list[str] = []
    fails += [f"B1_graph: {e}" for e in check_b1_graph(graph_text, qsa_fast_text)]
    fails += [f"B1_qsa_fast: {e}" for e in check_b1_qsa_header(qsa_fast_text)]
    fails += [f"B2_order: {e}" for e in check_b2_include_order(graph_text)]
    fails += [f"B2_lmhead: {e}" for e in check_b2_lm_head(df2_text or "", graph_text, df2_wide_text)]
    fails += [f"B3_ple: {e}" for e in check_b3_ple_xmx(graph_text)]
    fails += [f"single_tu: {e}" for e in check_b2_single_tu(file_texts)]
    return fails


# ---------------------------------------------------------------------------
# Pure-Python causal split-K QSA reference model (no GPU, no C++ build).
# ---------------------------------------------------------------------------

def q8_dequant(codes: list[list[int]], scales: list[list[float]], d: int) -> list[list[float]]:
    bs = 32
    return [[codes[t][j] * scales[t][j // bs] for j in range(d)] for t in range(len(codes))]


def naive_causal_attention(q: list[list[list[float]]], k: list[list[float]], v: list[list[float]],
                           pos0: int, scale: float) -> list[list[list[float]]]:
    """Exact causal softmax reference; row r attends keys t <= pos0 + r (and t < len(k))."""
    R = len(q)
    H = len(q[0])
    D = len(q[0][0])
    T = len(k)
    out: list[list[list[float]]] = []
    for r in range(R):
        lim = min(T, pos0 + r + 1)
        row_out: list[list[float]] = []
        for h in range(H):
            scores = [scale * sum(q[r][h][d] * k[t][d] for d in range(D)) for t in range(lim)]
            mx = max(scores) if scores else 0.0
            exps = [math.exp(s - mx) for s in scores]
            denom = sum(exps)
            vec = [sum(exps[t] * v[t][d] for t in range(lim)) / denom for d in range(D)] if denom > 0 else [0.0] * D
            row_out.append(vec)
        out.append(row_out)
    return out


def splitk_partials_sim(q: list[list[list[float]]], k_val: list[list[float]], v_val: list[list[float]],
                        pos0: int, span_len: int, n_splits: int, step: int, scale: float,
                        v_scales: list[list[float]] | None = None, chunk_size: int = 32) -> list:
    """Per-(row, head, split) partials (acc, m, l) honoring t > pos0 + r -> -inf, empty splits and smax==0 Q8_0 chunks.

    When v_scales is supplied (Q8_0 simulation), V magnitudes for each chunk of `chunk_size` keys are normalized
    by the chunk scale maximum smax; when smax == 0 the V contribution of that chunk is exactly zero and no
    rescaling by 1/smax occurs (avoiding 0/0 NaN while keeping acc unscaled).
    """
    R = len(q)
    H = len(q[0])
    D = len(q[0][0])
    k_floor = -1e38
    splits_range: list[tuple[int, int]] = []
    for s in range(n_splits):
        b = s * step
        e = min(span_len, b + step)
        splits_range.append((b, e))

    all_partials: list = []
    for r in range(R):
        row_p: list = []
        for h in range(H):
            head_p: list = []
            for (b, e) in splits_range:
                if b >= e:
                    head_p.append(([0.0] * D, k_floor, 0.0))
                    continue
                m_i = k_floor
                l_i = 0.0
                acc = [0.0] * D
                unit = 1.0
                for c0 in range(b, e, chunk_size):
                    c1 = min(e, c0 + chunk_size)
                    smax = max((abs(v_scales[t][0]) for t in range(c0, c1)), default=0.0) if v_scales is not None else 1.0
                    if v_scales is not None and smax == 0.0:
                        # Q8_0 zero-scale block(s): every dequantized V value governed by block 0 in this chunk is zero,
                        # so the kernel skips scale normalization (never divides by smax).
                        for t in range(c0, c1):
                            if v_scales[t][0] == 0.0:
                                for d in range(min(D, chunk_size)):
                                    assert v_val[t][d] == 0.0
                    # Online softmax with causal mask t > pos0 + r -> -inf (masked keys never enter max/sum/acc).
                    chunk_keys = [t for t in range(c0, c1) if t <= pos0 + r]
                    if not chunk_keys:
                        continue
                    for t in chunk_keys:
                        s_t = scale * sum(q[r][h][d] * k_val[t][d] for d in range(D))
                        new_m = max(m_i, s_t)
                        factor_old = 0.0 if m_i == k_floor else math.exp(m_i - new_m)
                        factor_new = math.exp(s_t - new_m)
                        acc = [acc[d] * factor_old for d in range(D)]
                        for d in range(D):
                            acc[d] += factor_new * v_val[t][d]
                        l_i = l_i * factor_old + factor_new
                        m_i = new_m
                if l_i == 0.0:
                    head_p.append(([0.0] * D, k_floor, 0.0))
                else:
                    head_p.append((acc, m_i, l_i))
            row_p.append(head_p)
        all_partials.append(row_p)
    return all_partials


def splitk_merge_sim(partials: list) -> list[list[list[float]]]:
    R = len(partials)
    H = len(partials[0])
    D = len(partials[0][0][0][0])
    out: list[list[list[float]]] = []
    for r in range(R):
        row_out: list[list[float]] = []
        for h in range(H):
            ps = [partials[r][h][s] for s in range(len(partials[r][h]))]
            if any(math.isnan(m) or math.isnan(l) or any(math.isnan(x) for x in acc) for (acc, m, l) in ps):
                row_out.append([float("nan")] * D)
                continue
            live = [(acc, m, l) for (acc, m, l) in ps if l > 0.0 and m > -1e37]
            if not live:
                row_out.append([0.0] * D)
                continue
            m_max = max(m for _acc, m, _l in live)
            weights = [math.exp(m - m_max) for _acc, m, _l in live]
            denom = sum(w * l for w, (_acc, _m, l) in zip(weights, live, strict=True))
            vec = [sum(w * acc[d] for w, (acc, _m, _l) in zip(weights, live, strict=True)) / denom for d in range(D)] if denom > 0 else [0.0] * D
            row_out.append(vec)
        out.append(row_out)
    return out


def max_abs_diff(a: list, b: list) -> float:
    worst = 0.0
    for ra, rb in zip(a, b, strict=True):
        for ha, hb in zip(ra, rb, strict=True):
            for x, y in zip(ha, hb, strict=True):
                if math.isnan(x) != math.isnan(y):
                    return float("inf")
                if math.isnan(x) and math.isnan(y):
                    continue
                worst = max(worst, abs(x - y))
    return worst


# ---------------------------------------------------------------------------
# Synthetic clean fixtures (self-contained Track-A contract model).
# ---------------------------------------------------------------------------

FIXTURE_QSA_FAST = r"""
#pragma once
#include <limits>
#include <sycl/sycl.hpp>
namespace b70::qwen4_wide::fast {

template <bool Q8_KV, int G = 4>
struct SlotQsaSplitKernel {
    static constexpr int kHD = 256;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const {
        int pos0 = a.pos[0];
        for (int r = 0; r < a.rows_per_slot; ++r) {
            for (int t = begin; t < end; ++t) {
                if (t > pos0 + r) {
                    score[t] = -std::numeric_limits<float>::infinity();
                }
            }
        }
        const float smax = max_abs_scale();
        if (smax > 0.0f) { rescale(smax); }
    }
    struct A { const int* pos; int rows_per_slot; } a;
    int begin = 0, end = 0;
    float score[256]{};
};

template <bool Q8_KV>
inline bool try_launch_slot(sycl::queue& q, int rows_per_slot, int splits, const Args& a) {
    q.parallel_for(sycl::nd_range<1>(rows_per_slot * splits, 1), SlotQsaSplitKernel<Q8_KV, 4>{});
    return true;
}
}
"""

FIXTURE_GRAPH = r"""
#include "qwen4_wide_verify_xmx.hpp"
#include "qwen4_dflash2.hpp"
#include "qwen4_wide_qsa.hpp"

namespace b70 {
class Qwen4Graph {
    bool wide_qsa_splitk = true;
    QualityMode quality_mode = QualityMode::Balanced;
    sycl::queue q;

    void qsa_attention(int M, int wide_slots, int head_cap, bool q8_kv) {
        const bool slot_qsa = wide && wide_spec_layout();
        if (slot_qsa) {
            const bool wide_qsa_slot_esimd = env_flag("B70_QWEN4_WIDE_QSA_SLOT_ESIMD", true);
            if (wide_qsa_splitk && quality_mode != QualityMode::Lossless && q.is_in_order() && wide_qsa_slot_esimd && wide_qsa_splitk_guard()) {
                const size_t part_floats = qwen4_wide::partial_floats(wide_slots, head_cap);
                const size_t part_cap = d_wide_qsa_part_floats;
                if (d_wide_qsa_part && part_floats <= part_cap && splits >= 1 && splits <= 16) {
                    qwen4_wide::fast::Args sa{rk.d_q, rk.d_slots, rk.d_pos, slot_ctx, kv_loc, splits, attn_scale, rk.d_wide_qsa_part};
                    if (q8_kv) {
                        qwen4_wide::fast::try_launch_slot<true>(q, M, splits, sa);
                    } else {
                        qwen4_wide::fast::try_launch_slot<false>(q, M, splits, sa);
                    }
                    return;
                }
            }
            for_slot_spans([&](int first, int rows, int pos, size_t base) {
                launch_qsa_decode_attn(q, first, rows, pos, base);
            });
        }
    }

    void run_trunk_layers_rank_impl(int r, int M, bool wide) {
        const bool wide_ple_xmx = env_flag("B70_QWEN4_WIDE_PLE_XMX", true);
        for (int l = 0; l < n_trunk; ++l) {
            const auto& lw = rk.layers[l];
            if (lw.is_ple) {
                bool ple_done = false;
                if (wide && quality_mode != QualityMode::Lossless && M >= 9 && M <= 64 && wide_ple_xmx &&
                    lw.ple_key.type == GGML_BF16 && lw.ple_value.type == GGML_BF16 && wide_slots >= 1) {
                    launch_gemm_xmx_dpas<GGML_BF16, 2, 4>(q, lw.ple_key.ptr, rk.d_ple_emb, rk.d_ple_key, hc_dim, ple_emb_dim, M);
                    launch_gemm_xmx_dpas<GGML_BF16, 2, 4>(q, lw.ple_value.ptr, rk.d_ple_emb, rk.d_ple_val, cfg.n_embd, ple_emb_dim, M);
                    ple_done = true;
                }
                if (!ple_done) {
                    launch_gemm(q, lw.ple_key, rk.d_ple_emb, rk.d_ple_key, hc_dim, ple_emb_dim, M, nullptr, false, false, wide);
                    launch_gemm(q, lw.ple_value, rk.d_ple_emb, rk.d_ple_val, cfg.n_embd, ple_emb_dim, M, nullptr, false, false, wide);
                }
                launch_ple_gate_norm(q, rk.d_ple_key, rk.d_ple_val, M);
            }
        }
    }

    void run_df2_verify(int r, int n_act) {
        {
            ::b70::DrafterScope ds;
            df2->forward_topk_batch_rank(r, q, descs.data(), n_act, ranks[r].tok_embd, lms.data(), pr,
                                         quality_mode != QualityMode::Lossless);
        }
    }
};
}
"""

FIXTURE_DF2 = r"""
#pragma once
namespace qdf2 {
class Qwen4DFlash2 {
    void project_lm_head(sycl::queue& q, const LmSlice& lm, bool use_sl, const Df2ShortlistLayout& lay,
                         const float* x, float* logits, int m, const int* counts = nullptr, int n_items = 0,
                         bool wide_lm = false) const {
        const auto& w = *lm.w;
        const int E = w.K;
        const bool df2_wide_lmhead = env_flag("B70_QWEN4_DF2_WIDE_LMHEAD", true);
        if (wide_lm && m > 8 && m <= 64 && df2_wide_lmhead && b.logits_cap >= m * lm.v_cnt) {
            if (w.type == ::b70::GGML_XEBIT4 && E == 2048) {
                qwen4_wvxmx::launch_fwht_pack(q, x, b.fwht_signs, b.cur_pack, m, 64, E);
                qwen4_wvxmx::launch_xb_dense_verify<2048>(q, {XbW::of(w.ptr, lm.v_cnt, E), {}, {}},
                                                         {logits, nullptr, nullptr}, b.cur_pack, m);
                return;
            }
            if (lm.dense_dpas_repacked && w.type == ::b70::GGML_Q6_K && E == 2048) {
                if (qwen4_wvp::launch_head(q, w.ptr, x, wide_q8_plane(q), logits, lm.v_cnt, m)) return;
            }
        }
        project_rows_fallback(q, lm, use_sl, lay, x, logits, m, counts, n_items, wide_lm);
    }

    void forward_topk_batch_rank(int r, sycl::queue& q, const BatchSlotDesc* items, int n_act,
                                 const ::b70::DevWeight& tok_embd, const LmSlice* lms,
                                 ::b70::ProfAccum* pr = nullptr, bool wide_dpas = false) {
        const bool wide_lm = wide_dpas && ::b70::qdf2_wide::lmhead_enabled() && wide_esimd_enabled() && !::b70::verify_mode_on();
        run_lm_heads(q, lms, n_act, wide_lm, pr);
    }
};
}
"""

FIXTURE_ENGINE_CPP = r"""
#include "../src/engine.hpp"
#include "../src/models/qwen4_dflash2_host.hpp"
#include "../src/models/qwen4_wide_cache_api.hpp"
int main() { return 0; }
"""

FIXTURE_HDR_DUMMY = "#ifndef A\n#define A\n#endif\n"


# ---------------------------------------------------------------------------
# Unittests.
# ---------------------------------------------------------------------------

class Qwen4W42CpuTests(unittest.TestCase):
    def test_pure_python_causal_splitk_reference(self) -> None:
        rng = random.Random(20261226)
        D, H = 64, 4
        scale = 1.0 / math.sqrt(D)

        def make_q(T, R):
            q = [[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(H)] for _ in range(R)]
            k = [[[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)]][0]
            v = [[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(T)]
            return q, k, v

        # Case 1: partial tail (span_len=103, step=32 -> last non-empty split has 7 keys, 4th split empty)
        # plus all-masked splits for early rows (pos0=40 so later splits lie past pos0 + r for small r).
        T, pos0, R, n_splits, step = 103, 40, 8, 5, 32
        q, k, v = make_q(T, R)
        ref = naive_causal_attention(q, k, v, pos0, scale)
        parts = splitk_partials_sim(q, k, v, pos0, T, n_splits, step, scale)
        got = splitk_merge_sim(parts)
        self.assertLess(max_abs_diff(got, ref), 1e-9)

        # Case 2: small partial tail (23 keys into 4 splits of 16 -> 2 empty splits) and mixed row positions.
        q2, k2, v2 = make_q(23, 4)
        ref2 = naive_causal_attention(q2, k2, v2, 18, scale)
        got2 = splitk_merge_sim(splitk_partials_sim(q2, k2, v2, 18, 23, 4, 16, scale))
        self.assertLess(max_abs_diff(got2, ref2), 1e-9)

        # Case 3: Q8_0 dequantization with an all-zero scale block row (smax==0 for a whole chunk) and zero row.
        Tq, pos0q, Rq = 96, 80, 6
        q3, _k, _v = make_q(Tq, Rq)
        codes_k = [[rng.randint(-60, 60) for _ in range(D)] for _ in range(Tq)]
        codes_v = [[rng.randint(-60, 60) for _ in range(D)] for _ in range(Tq)]
        k_sc = [[0.01 * (1.0 + (t % 5)) for _ in range(D // 32)] for t in range(Tq)]
        v_sc = [[0.02 * (1.0 + (t % 3)) for _ in range(D // 32)] for t in range(Tq)]
        # Zero V scales for all keys t in [32, 64) (one full 32-key chunk -> chunk smax == 0) and at key 5.
        for t in list(range(32, 64)) + [5]:
            v_sc[t] = [0.0 for _ in range(D // 32)]
        k_val = q8_dequant(codes_k, k_sc, D)
        v_val = q8_dequant(codes_v, v_sc, D)
        ref3 = naive_causal_attention(q3, k_val, v_val, pos0q, scale)
        parts3 = splitk_partials_sim(q3, k_val, v_val, pos0q, Tq, 4, 32, scale, v_scales=v_sc)
        got3 = splitk_merge_sim(parts3)
        for row in got3:
            for vec in row:
                for x in vec:
                    self.assertTrue(math.isfinite(x), "smax==0 Q8_0 handling produced non-finite output")
        self.assertLess(max_abs_diff(got3, ref3), 1e-6)

        # Negative self-test of the reference harness: an unmasked split-K model MUST diverge from causal ref.
        bad_parts = splitk_partials_sim(q, k, v, pos0, T, n_splits, step, scale)
        # Deliberately corrupt a non-trivial partial vector and confirm reference detects it.
        bad_parts[0][0][0][0][0] += 5.0
        self.assertGreater(max_abs_diff(splitk_merge_sim(bad_parts), ref), 1e-3)

    def test_clean_fixtures_pass_all_contract_checks(self) -> None:
        for fx in (FIXTURE_GRAPH, FIXTURE_QSA_FAST, FIXTURE_DF2, FIXTURE_ENGINE_CPP):
            self.assertTrue(preproc_balanced(fx))
        files = {
            "arcane/src/models/qwen4_tu.cpp": '#include "qwen4_graph.hpp"\n',
            "arcane/src/models/qwen4_graph.hpp": FIXTURE_GRAPH,
            "arcane/src/models/qwen4_wide_qsa_fast.hpp": FIXTURE_QSA_FAST,
            "arcane/src/models/qwen4_dflash2.hpp": FIXTURE_DF2,
            "arcane/tools/b70_engine.cpp": FIXTURE_ENGINE_CPP,
        }
        self.assertEqual(check_b1_qsa_header(FIXTURE_QSA_FAST), [])
        self.assertEqual(check_b1_graph(FIXTURE_GRAPH), [])
        self.assertEqual(check_b2_include_order(FIXTURE_GRAPH), [])
        self.assertEqual(check_b2_lm_head(FIXTURE_DF2, FIXTURE_GRAPH), [])
        self.assertEqual(check_b3_ple_xmx(FIXTURE_GRAPH), [])
        self.assertEqual(check_b2_single_tu(files), [])
        self.assertEqual(run_all_track_a_checks(FIXTURE_GRAPH, FIXTURE_QSA_FAST, FIXTURE_DF2, files), [])

    def test_alternate_guard_styles_accepted(self) -> None:
        # Helper function encapsulating env rollback flag; direct local bool without Q8 ternary formatting changes.
        qsa_alt = FIXTURE_QSA_FAST.replace(
            "template <bool Q8_KV>\ninline bool try_launch_slot(",
            "inline bool slot_esimd_on() { return env_flag(\"B70_QWEN4_WIDE_QSA_SLOT_ESIMD\", true); }\n"
            "template <bool Q8_KV>\ninline bool try_launch_slot(",
        )
        self.assertEqual(check_b1_qsa_header(qsa_alt), [])
        graph_alt = FIXTURE_GRAPH.replace(
            'env_flag("B70_QWEN4_WIDE_QSA_SLOT_ESIMD", true)',
            'slot_esimd_on()',
        ).replace("wide_qsa_splitk_guard()", "true")
        self.assertEqual(check_b1_graph(graph_alt, qsa_alt), [])

        # B3 via a local lambda taking the weight as parameter.
        g_lam = FIXTURE_GRAPH.replace(
            "launch_gemm_xmx_dpas<GGML_BF16, 2, 4>(q, lw.ple_key.ptr, rk.d_ple_emb, rk.d_ple_key, hc_dim, ple_emb_dim, M);\n"
            "                    launch_gemm_xmx_dpas<GGML_BF16, 2, 4>(q, lw.ple_value.ptr, rk.d_ple_emb, rk.d_ple_val, cfg.n_embd, ple_emb_dim, M);",
            "auto ple_bf16 = [&](const DenseWeight& w, float* dst) { launch_gemm_xmx_dpas<GGML_BF16, 2, 4>(q, w.ptr, rk.d_ple_emb, dst, hc_dim, ple_emb_dim, M); };\n"
            "                    ple_bf16(lw.ple_key, rk.d_ple_key);\n"
            "                    ple_bf16(lw.ple_value, rk.d_ple_val);",
        )
        self.assertEqual(check_b3_ple_xmx(g_lam), [])

        # Include paths with ./ and ../ prefixes normalize properly for single-TU check.
        self.assertEqual(check_b2_single_tu({
            "./arcane/src/models/qwen4_graph.hpp": FIXTURE_GRAPH,
            "arcane\\tools\\b70_engine.cpp": '#include "../src/models/qwen4_dflash2_host.hpp"\n',
            "arcane/src/models/qwen4_tu.cpp": '#include "./qwen4_graph.hpp"\n',
        }), [])

    def test_mutations_caught(self) -> None:
        def must_fail(label: str, errs: list[str]) -> None:
            self.assertTrue(errs, f"MUTATION NOT CAUGHT: {label}")

        def mut(text: str, old: str, new: str) -> str:
            self.assertIn(old, text, f"mutation anchor missing: {old!r}")
            return text.replace(old, new, 1)

        base_files = {
            "arcane/src/models/qwen4_tu.cpp": '#include "qwen4_graph.hpp"\n',
            "arcane/src/models/qwen4_graph.hpp": FIXTURE_GRAPH,
            "arcane/src/models/qwen4_dflash2.hpp": FIXTURE_DF2,
            "arcane/tools/b70_engine.cpp": FIXTURE_ENGINE_CPP,
        }

        # --- B1 mutations ---
        must_fail("B1 env default false (graph)", check_b1_graph(mut(
            FIXTURE_GRAPH, 'env_flag("B70_QWEN4_WIDE_QSA_SLOT_ESIMD", true)', 'env_flag("B70_QWEN4_WIDE_QSA_SLOT_ESIMD", false)')))
        must_fail("B1 env rollback unused in guard", check_b1_graph(FIXTURE_GRAPH.replace(" && wide_qsa_slot_esimd &&", " &&")))
        must_fail("B1 drop Lossless guard", check_b1_graph(FIXTURE_GRAPH.replace("quality_mode != QualityMode::Lossless && q.is_in_order()", "q.is_in_order()")))
        must_fail("B1 drop q.is_in_order() guard", check_b1_graph(FIXTURE_GRAPH.replace("quality_mode != QualityMode::Lossless && q.is_in_order()", "quality_mode != QualityMode::Lossless")))
        must_fail("B1 remove d_wide_qsa_part bounds check", check_b1_graph(FIXTURE_GRAPH.replace(
            "if (d_wide_qsa_part && part_floats <= part_cap && splits >= 1 && splits <= 16) {", "if (d_wide_qsa_part) {")))
        must_fail("B1 drop FP16 template branch", check_b1_graph(FIXTURE_GRAPH.replace(
            "qwen4_wide::fast::try_launch_slot<false>(q, M, splits, sa);", "qwen4_wide::fast::try_launch_slot<true>(q, M, splits, sa);")))
        must_fail("B1 grf_size<256> in fast header", check_b1_qsa_header(FIXTURE_QSA_FAST.replace("grf_size<128>", "grf_size<256>")))
        must_fail("B1 grf_size<128> removed", check_b1_qsa_header(FIXTURE_QSA_FAST.replace("grf_size<128>", "grf_size<64>")))
        must_fail("B1 Q8_KV template removed", check_b1_qsa_header(FIXTURE_QSA_FAST.replace("bool Q8_KV", "bool KV_KIND").replace("Q8_KV>", "KV_KIND>")))
        must_fail("B1 causal mask removed", check_b1_qsa_header(FIXTURE_QSA_FAST.replace("if (t > pos0 + r)", "if (false)").replace("t > pos0 + r", "t >= 0")))
        must_fail("B1 smax handling removed", check_b1_qsa_header(FIXTURE_QSA_FAST.replace("smax", "maxv")))

        # --- B2 mutations ---
        g_reorder = FIXTURE_GRAPH.replace(
            '#include "qwen4_wide_verify_xmx.hpp"\n#include "qwen4_dflash2.hpp"',
            '#include "qwen4_dflash2.hpp"\n#include "qwen4_wide_verify_xmx.hpp"',
        )
        must_fail("B2 dflash2 moved above verify_xmx", check_b2_include_order(g_reorder))
        must_fail("B2 dflash2 moved above verify_xmx (aggregate)", run_all_track_a_checks(
            g_reorder, FIXTURE_QSA_FAST, FIXTURE_DF2, {**base_files, "arcane/src/models/qwen4_graph.hpp": g_reorder}))
        must_fail("B2 df2 wide lmhead env default false", check_b2_lm_head(
            mut(FIXTURE_DF2, 'env_flag("B70_QWEN4_DF2_WIDE_LMHEAD", true)', 'env_flag("B70_QWEN4_DF2_WIDE_LMHEAD", false)'), FIXTURE_GRAPH))
        must_fail("B2 drop wide_lm condition", check_b2_lm_head(FIXTURE_DF2.replace("if (wide_lm && m > 8", "if (m > 8"), FIXTURE_GRAPH))
        must_fail("B2 drop m > 8 condition", check_b2_lm_head(FIXTURE_DF2.replace("wide_lm && m > 8", "wide_lm && m >= 1"), FIXTURE_GRAPH))
        must_fail("B2 XEBIT4 branch not gated on XEBIT4 type", check_b2_lm_head(FIXTURE_DF2.replace("if (w.type == ::b70::GGML_XEBIT4 && E == 2048) {", "if (E == 2048) {"), FIXTURE_GRAPH))
        must_fail("B2 Q6_K branch not gated on dense_dpas_repacked", check_b2_lm_head(FIXTURE_DF2.replace("if (lm.dense_dpas_repacked && w.type == ::b70::GGML_Q6_K", "if (w.type == ::b70::GGML_Q6_K"), FIXTURE_GRAPH))
        must_fail("B2 launch_head removed", check_b2_lm_head(FIXTURE_DF2.replace("qwen4_wvp::launch_head(", "launch_fallback_head("), FIXTURE_GRAPH))
        must_fail("B2 launch_xb_dense_verify removed", check_b2_lm_head(FIXTURE_DF2.replace("qwen4_wvxmx::launch_xb_dense_verify<2048>(", "launch_old_lm("), FIXTURE_GRAPH))
        must_fail("B2 Lossless wide_dpas default true", check_b2_lm_head(FIXTURE_DF2.replace("bool wide_dpas = false", "bool wide_dpas = true"), FIXTURE_GRAPH))
        must_fail("B2 wide_lm ignores wide_dpas", check_b2_lm_head(FIXTURE_DF2.replace("wide_lm = wide_dpas &&", "wide_lm = true &&"), FIXTURE_GRAPH))
        must_fail("B2 caller passes true instead of Lossless check", check_b2_lm_head(
            FIXTURE_DF2,
            FIXTURE_GRAPH.replace("quality_mode != QualityMode::Lossless);", "true);")))

        # Unauthorized TU includes (with normalized relative/prefixed paths).
        must_fail("b70_engine.cpp includes qwen4_dflash2.hpp", check_b2_single_tu({
            **base_files, "arcane/tools/b70_engine.cpp": FIXTURE_ENGINE_CPP + '#include "qwen4_dflash2.hpp"\n',
        }))
        must_fail("b70_engine.cpp includes ../src/models/qwen4_wide_verify_xmx.hpp", check_b2_single_tu({
            **base_files, "arcane/tools/b70_engine.cpp": FIXTURE_ENGINE_CPP + '#include "../src/models/qwen4_wide_verify_xmx.hpp"\n',
        }))
        must_fail("second TU includes qwen4_dflash2.hpp via models/ prefix", check_b2_single_tu({
            **base_files, "arcane/src/models/qwen4_extra_tu.cpp": '#include "models/qwen4_dflash2.hpp"\n',
        }))
        must_fail("second TU includes ./qwen4_wide_verify_xmx.hpp", check_b2_single_tu({
            **base_files, "arcane/src/models/qwen4_extra_tu.cpp": '#include "./qwen4_wide_verify_xmx.hpp"\n',
        }))
        must_fail("b70_engine.cpp drops qwen4_dflash2_host.hpp", check_b2_single_tu({
            **base_files, "arcane/tools/b70_engine.cpp": FIXTURE_ENGINE_CPP.replace("qwen4_dflash2_host.hpp", "other_host.hpp"),
        }))
        must_fail("graph drops qwen4_wide_verify_xmx.hpp include", check_b2_single_tu({
            **base_files, "arcane/src/models/qwen4_graph.hpp": FIXTURE_GRAPH.replace('#include "qwen4_wide_verify_xmx.hpp"\n', ""),
        }))

        # --- B3 mutations ---
        must_fail("B3 env default false", check_b3_ple_xmx(FIXTURE_GRAPH.replace(
            'env_flag("B70_QWEN4_WIDE_PLE_XMX", true)', 'env_flag("B70_QWEN4_WIDE_PLE_XMX", false)')))
        must_fail("B3 env rollback removed from guard", check_b3_ple_xmx(FIXTURE_GRAPH.replace(" && wide_ple_xmx &&", " &&")))
        must_fail("B3 drop Lossless guard", check_b3_ple_xmx(FIXTURE_GRAPH.replace(
            "wide && quality_mode != QualityMode::Lossless && M >= 9", "wide && M >= 9")))
        must_fail("B3 drop wide guard", check_b3_ple_xmx(FIXTURE_GRAPH.replace(
            "if (wide && quality_mode != QualityMode::Lossless && M >= 9", "if (quality_mode != QualityMode::Lossless && M >= 9")))
        must_fail("B3 lower M >= 9 to M >= 1", check_b3_ple_xmx(FIXTURE_GRAPH.replace("&& M >= 9", "&& M >= 1")))
        must_fail("B3 ple_value falls back to clamped launch_gemm in fast branch", check_b3_ple_xmx(FIXTURE_GRAPH.replace(
            "launch_gemm_xmx_dpas<GGML_BF16, 2, 4>(q, lw.ple_value.ptr, rk.d_ple_emb, rk.d_ple_val, cfg.n_embd, ple_emb_dim, M);",
            "launch_gemm(q, lw.ple_value, rk.d_ple_emb, rk.d_ple_val, cfg.n_embd, ple_emb_dim, M, nullptr, false, false, wide);")))
        must_fail("B3 ple_key loses BF16 XMX template arg", check_b3_ple_xmx(FIXTURE_GRAPH.replace(
            "launch_gemm_xmx_dpas<GGML_BF16, 2, 4>(q, lw.ple_key.ptr", "launch_gemm_xmx_dpas<GGML_F16, 2, 4>(q, lw.ple_key.ptr")))

    def test_test_file_self_hygiene(self) -> None:
        self_path = Path(__file__).resolve()
        txt = self_path.read_text(encoding="utf-8")
        self.assertNotIn("/" + "home/steve", txt, "test must not hardcode home directory path")
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", txt), "test contains a Windows colon path")
        self.assertIsNone(re.search(r"(?:^|[\s`(=])/[^\s,|)`\"]*:[^\s,|)`\"]*", txt, flags=re.M),
                          "test contains a colon-containing absolute path")
        self.assertTrue(preproc_balanced(FIXTURE_HDR_DUMMY))
        self.assertTrue(preproc_balanced(txt))

    def test_track_a_on_disk_contract(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W42_REQUIRE_TRACK_A") == "1"
        graph_text = GRAPH_HEADER.read_text(encoding="utf-8") if GRAPH_HEADER.is_file() else ""
        qsa_fast_text = QSA_FAST_HEADER.read_text(encoding="utf-8") if QSA_FAST_HEADER.is_file() else None
        df2_text = DF2_HEADER.read_text(encoding="utf-8") if DF2_HEADER.is_file() else None
        file_texts = _scan_source_texts()

        errs = run_all_track_a_checks(graph_text, qsa_fast_text, df2_text, file_texts)
        if strict:
            self.assertEqual(errs, [], f"W42 Track-A contract violations ({len(errs)}): {errs[:12]}")
        elif errs:
            for e in errs[:24]:
                print(f"TRACK_A_PENDING_NOTE: {e}", flush=True)
            print("TRACK_A_PENDING_SUMMARY: Wave-42 Track A contract not yet fully clean on disk; "
                  "run with --require-track-a once Track A lands.", flush=True)
        else:
            print("W42 Track-A source contract ALL PRESENT and passing on current on-disk headers.", flush=True)


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W42_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Qwen4W42CpuTests)
    )
    if result.wasSuccessful():
        print("W42_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
