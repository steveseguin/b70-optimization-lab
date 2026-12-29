#!/usr/bin/env python3
"""Offline Wave-26K Qwen4 XeBit4 flat-prefill selector & boundary guard tests.

Pure Python, stdlib only: reads the live headers, extracts the actual selector
and guard expressions/constants, and evaluates them through a small C++ AST
parser. Covers the real thresholds in qwen4_xb_prefill_fast.hpp and
qwen4_graph.hpp (min_rows 192 vs 256, launch_gemm 256/257 split, shexp fused
M >= 1024 gate, prefill_mb_cap ceiling, shape_ok 2D surface limits, ragged-tail
stores, LPG guards, env/static latches, Lossless/verify_mode_on exclusion and
incumbent fallback chains, plus the adjacent Wave-26L route guard sharing
xb_rows).

Runs no compiler, no GPU binary, and never edits any C++ file. Does not replace
native B70 A/B or bit-parity measurements.
"""

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = REPO_ROOT / "arcane/src/models/qwen4_graph.hpp"
XB_PATH = REPO_ROOT / "arcane/src/models/qwen4_xb_prefill_fast.hpp"
HC_PATH = REPO_ROOT / "arcane/src/models/qwen4_hc_prefill_fast.hpp"
XEBIT4_PATH = REPO_ROOT / "arcane/include/kernels/quant/xe2_xebit4.hpp"
INT8_MODE_PATH = REPO_ROOT / "arcane/include/runtime/xebit4_int8_mode.hpp"
MOE_XB_PATH = REPO_ROOT / "arcane/src/models/qwen4_xebit4_prefill_fast.hpp"
PLATFORM_PATH = REPO_ROOT / "arcane/include/runtime/platform.hpp"
DISPATCH_PATH = REPO_ROOT / "arcane/include/runtime/dispatch_m.hpp"

ALIGNED_PTR = 0x100000
OTHER_PTR = 0x200000


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", "", s)


def strip_comments_keep_lines(text: str) -> str:
    out = []
    i, n = 0, len(text)
    while i < n:
        if text.startswith("//", i):
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
        elif text.startswith("/*", i):
            while i < n and not text.startswith("*/", i):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append("  ")
                i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def blank_preprocessor_lines(text: str) -> str:
    return "\n".join(" " * len(line) if line.lstrip().startswith("#") else line for line in text.split("\n"))


def matching_delim(text: str, start: int, open_ch: str, close_ch: str) -> int:
    assert text[start] == open_ch, (start, text[start:start + 40])
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise AssertionError(f"Unbalanced {open_ch}{close_ch} at {start}")


def extract_block_after(text: str, needle: str, occurrence: int = 1) -> str:
    pos = -1
    for _ in range(occurrence):
        pos = text.find(needle, pos + 1)
        if pos < 0:
            raise AssertionError(f"Missing block needle {needle!r}")
    b = text.index("{", pos + len(needle))
    return text[b + 1:matching_delim(text, b, "{", "}")]


def extract_after(text: str, needle: str, open_ch: str, close_ch: str) -> str:
    pos = text.find(needle)
    if pos < 0:
        raise AssertionError(f"Missing needle {needle!r}")
    p = text.index(open_ch, pos + len(needle) - 1 if open_ch in needle else pos + len(needle))
    return text[p + 1:matching_delim(text, p, open_ch, close_ch)]


def paren_arg_after(text: str, needle: str) -> str:
    pos = text.find(needle)
    if pos < 0:
        raise AssertionError(f"Missing paren needle {needle!r}")
    p = text.index("(", pos + len(needle))
    return text[p + 1:matching_delim(text, p, "(", ")")]


def extract_stmt_rhs(text: str, prefix: str) -> str:
    pos = text.find(prefix)
    if pos < 0:
        raise AssertionError(f"Missing statement prefix {prefix!r}")
    start = pos + len(prefix)
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch == ";" and depth == 0:
            return text[start:i].strip()
    raise AssertionError(prefix)


def split_top_level(text: str, sep: str = ",") -> list[str]:
    parts, depth, last = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "({[<":
            if ch != "<" or (i > 0 and (text[i - 1].isalnum() or text[i - 1] == ":" or text[i - 1] == ">")):
                depth += 1
        elif ch in ")}]>":
            if ch == ">":
                if i + 1 < len(text) and text[i + 1] == ">":
                    continue
                if depth > 0:  # ignore comparison '>' such as C::SLM > ACT
                    depth -= 1
            else:
                depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[last:i].strip())
            last = i + 1
    tail = text[last:].strip()
    if tail:
        parts.append(tail)
    return parts


def conditional_spans(text: str):
    """Return one span per preprocessor branch (so #else / #elif bodies never inherit the #if branch guard)."""
    stack, spans = [], []
    for m in re.finditer(r"(?m)^[ \t]*#[ \t]*([A-Za-z_]+)([^\n]*)", text):
        kind, args = m.group(1), m.group(2).strip()
        if kind in ("if", "ifdef", "ifndef"):
            stack.append([(m.start(), m.end(), kind, args)])
        elif kind in ("else", "elif"):
            assert stack, f"Unmatched #{kind} at {m.start()}"
            top = stack[-1]
            os_, oe, ok, oa = top[-1]
            spans.append((os_, oe, m.start(), m.end(), ok, oa))
            if kind == "else":
                v = lpg_non_lpg_value(ok, oa)
                if v is True:
                    bkind, bargs = "ifdef", "B70_XE_LPG"
                elif v is False:
                    bkind, bargs = "ifndef", "B70_XE_LPG"
                else:
                    bkind, bargs = "else", ""
                top.append((m.start(), m.end(), bkind, bargs))
            else:
                top.append((m.start(), m.end(), "if", args))
        elif kind == "endif":
            assert stack, f"Unmatched #endif at {m.start()}"
            frame = stack.pop()
            os_, oe, ok, oa = frame[-1]
            spans.append((os_, oe, m.start(), m.end(), ok, oa))
    assert not stack, f"Unclosed preprocessor conditionals: {stack}"
    return spans


def lpg_non_lpg_value(kind: str, args: str) -> bool | None:
    if kind == "ifndef":
        return True if args.split()[:1] == ["B70_XE_LPG"] else None
    if kind == "ifdef":
        return False if args.split()[:1] == ["B70_XE_LPG"] else None
    n = norm_ws(args)
    if n in ("!defined(B70_XE_LPG)", "!definedB70_XE_LPG", "!B70_XE_LPG"):
        return True
    if n in ("defined(B70_XE_LPG)", "definedB70_XE_LPG", "B70_XE_LPG"):
        return False
    return None


def in_lpg_non_lpg_guard(spans, pos: int) -> bool:
    """True iff pos is inside a non-LPG LPG-conditional branch and no enclosing branch forces LPG mode."""
    enclosing = [s for s in spans if s[0] < pos < s[2]]
    if any(lpg_non_lpg_value(s[4], s[5]) is False for s in enclosing):
        return False
    return any(lpg_non_lpg_value(s[4], s[5]) is True for s in enclosing)


# ---------------------------------------------------------------------------
# Minimal C++ expression parser (boolean, arithmetic, shifts, ternary, calls,
# member access, ::-qualified identifiers) evaluated on Python values.
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(
    r"\s*(?:(::[A-Za-z_][A-Za-z0-9_:]*|[A-Za-z_][A-Za-z0-9_:]*)"
    r"|(0[xX][0-9a-fA-F]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?[uUlLfF]*)"
    r"|(\"[^\"]*\")"
    r"|('(?:\\.|[^'\\])')"
    r"|(&&|\|\||==|!=|<=|>=|<<|>>|[(){}.,;?:+\-*/%!<>&]))"
)


def tokenize_cpp_expr(expr: str) -> list[str]:
    tokens, pos = [], 0
    while pos < len(expr):
        m = TOKEN_RE.match(expr, pos)
        if not m:
            raise AssertionError(f"Cannot tokenize {expr[pos:]!r} (full: {expr!r})")
        tokens.append(next(g for g in m.groups() if g is not None))
        pos = m.end()
    return tokens


class CppExprParser:
    def __init__(self, expr: str):
        self.tokens = tokenize_cpp_expr(expr)
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def next(self):
        t = self.peek()
        self.i += 1
        return t

    def expect(self, tok: str):
        got = self.next()
        if got != tok:
            raise AssertionError(f"Expected {tok!r}, got {got!r}")

    def parse(self):
        node = self.parse_ternary()
        if self.peek() is not None:
            raise AssertionError(f"Trailing tokens {self.tokens[self.i:]}")
        return node

    def parse_ternary(self):
        c = self.parse_or()
        if self.peek() == "?":
            self.next()
            a = self.parse_ternary()
            self.expect(":")
            b = self.parse_ternary()
            return ("ternary", c, a, b)
        return c

    def parse_or(self):
        n = self.parse_and()
        while self.peek() == "||":
            self.next()
            n = ("or", n, self.parse_and())
        return n

    def parse_and(self):
        n = self.parse_cmp()
        while self.peek() == "&&":
            self.next()
            n = ("and", n, self.parse_cmp())
        return n

    def parse_cmp(self):
        n = self.parse_shift()
        while self.peek() in ("==", "!=", "<=", ">=", "<", ">"):
            op = self.next()
            n = ("cmp", op, n, self.parse_shift())
        return n

    def parse_shift(self):
        n = self.parse_add()
        while self.peek() in ("<<", ">>"):
            op = self.next()
            n = ("bin", op, n, self.parse_add())
        return n

    def parse_add(self):
        n = self.parse_mul()
        while self.peek() in ("+", "-"):
            op = self.next()
            n = ("bin", op, n, self.parse_mul())
        return n

    def parse_mul(self):
        n = self.parse_unary()
        while self.peek() in ("*", "/", "%"):
            op = self.next()
            n = ("bin", op, n, self.parse_unary())
        return n

    def parse_unary(self):
        if self.peek() in ("!", "-", "+", "*"):
            op = self.next()
            return ("unary", op, self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self):
        n = self.parse_primary()
        while True:
            if self.peek() == ".":
                self.next()
                n = ("member", n, self.next())
            elif self.peek() == "(":
                self.next()
                args = []
                if self.peek() != ")":
                    while True:
                        args.append(self.parse_ternary())
                        if self.peek() == ",":
                            self.next()
                            continue
                        break
                self.expect(")")
                n = ("call", n, tuple(args))
            else:
                return n

    def parse_primary(self):
        t = self.next()
        if t == "(":
            n = self.parse_ternary()
            self.expect(")")
            return n
        if t == "static_cast":
            self.expect("<")
            ty = []
            while self.peek() != ">":
                assert self.peek() is not None, "Unterminated static_cast type"
                ty.append(self.next())
            self.expect(">")
            self.expect("(")
            inner = self.parse_ternary()
            self.expect(")")
            return ("cast", "".join(ty), inner)
        if t and t.startswith('"'):
            return ("str", t[1:-1])
        if t and t.startswith("'"):
            body = t[1:-1]
            if body.startswith("\\"):
                return ("num", ord(bytes(body, "utf-8").decode("unicode_escape")))
            return ("num", ord(body))
        if t and (t[0].isdigit()):
            s = re.sub(r"[uUlLfF]+$", "", t)
            return ("num", float(s) if ("." in s or "e" in s or "E" in s) else int(s, 0))
        if t and (t[0].isalpha() or t[0] == "_" or t.startswith("::")):
            return ("id", t)
        raise AssertionError(f"Unexpected token {t!r}")


def c_div(a, b):
    if isinstance(a, int) and isinstance(b, int):
        q = abs(a) // abs(b)
        return -q if (a < 0) != (b < 0) else q
    return a / b


def eval_ast(node, env: dict):
    kind = node[0]
    if kind in ("num", "str"):
        return node[1]
    if kind == "id":
        name = node[1]
        if name == "true":
            return True
        if name == "false":
            return False
        if name == "nullptr":
            return None
        if name in env:
            return env[name]
        stripped = name.lstrip(":")
        if stripped in env:
            return env[stripped]
        raise AssertionError(f"Unknown identifier {name!r} in AST eval")
    if kind == "member":
        obj = eval_ast(node[1], env)
        return obj[node[2]] if isinstance(obj, dict) else getattr(obj, node[2])
    if kind == "call":
        fn = eval_ast(node[1], env)
        return fn(*[eval_ast(a, env) for a in node[2]])
    if kind == "cast":
        v = eval_ast(node[2], env)
        if node[1] in ("int", "size_t", "uint32_t", "int64_t"):
            return int(v)
        return float(v) if node[1] == "float" else v
    if kind == "unary":
        v = eval_ast(node[2], env)
        if node[1] == "!":
            return not v
        if node[1] == "-":
            return -v
        if node[1] == "+":
            return +v
        return v.deref()  # unary '*': first char code of a const char*
    if kind == "and":
        return bool(eval_ast(node[1], env)) and bool(eval_ast(node[2], env))
    if kind == "or":
        return bool(eval_ast(node[1], env)) or bool(eval_ast(node[2], env))
    if kind == "ternary":
        return eval_ast(node[2], env) if eval_ast(node[1], env) else eval_ast(node[3], env)
    if kind == "bin":
        a, b = eval_ast(node[2], env), eval_ast(node[3], env)
        op = node[1]
        if op == "/":
            return c_div(a, b)
        return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b,
                "%": lambda: a % b, "<<": lambda: a << b, ">>": lambda: a >> b}[op]()
    if kind == "cmp":
        a, b = eval_ast(node[2], env), eval_ast(node[3], env)
        return {"==": lambda: a == b, "!=": lambda: a != b, "<": lambda: a < b,
                ">": lambda: a > b, "<=": lambda: a <= b, ">=": lambda: a >= b}[node[1]]()
    raise AssertionError(f"Bad AST {node}")


def parse_ast(expr: str):
    return CppExprParser(expr).parse()


class CString:
    """C `const char*` value: None models nullptr; otherwise points to a NUL-terminated C string."""

    def __init__(self, s: str | None):
        self.s = s

    def __bool__(self) -> bool:
        return self.s is not None

    def __eq__(self, other):
        if other is None:
            return self.s is None
        if isinstance(other, CString):
            return self.s == other.s
        return NotImplemented

    def deref(self) -> int:
        assert self.s is not None, "null pointer dereference (*s on nullptr)"
        return ord(self.s[0]) if self.s else 0


def c_strcmp(a: CString, b) -> int:
    if isinstance(b, CString):
        b = b.s
    assert isinstance(a, CString) and a.s is not None and b is not None, "strcmp on null pointer (missing null guard)"
    return (a.s > b) - (a.s < b)


def eval_c_stmts(body: str, env: dict):
    """Evaluate a live C++ lambda/body of `type s = expr;`, `if (c) return r;` and `return r;` statements in order."""
    stmts, depth, last = [], 0, 0
    for i, ch in enumerate(body):
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth -= 1
        elif ch == ";" and depth == 0:
            stmts.append(body[last:i].strip())
            last = i + 1
    local = dict(env)
    for stmt in stmts:
        if not stmt:
            continue
        if stmt.startswith("if"):
            cond = parse_ast(extract_after(stmt, "if", "(", ")"))
            ret = stmt[stmt.index("return") + len("return"):].strip()
            if eval_ast(cond, local):
                return eval_ast(parse_ast(ret), local)
        elif stmt.startswith("return"):
            return eval_ast(parse_ast(stmt[len("return"):].strip()), local)
        else:
            lhs, rhs = stmt.split("=", 1)
            var = lhs.strip().split()[-1]
            local[var] = eval_ast(parse_ast(rhs.strip()), local)
    raise AssertionError(f"No executed return statement in body {body!r}")


def const_decl_block(decl_exprs: list[str]) -> str:
    return " ".join(f"static constexpr auto {d};" for d in decl_exprs)


class ItStub:
    def __init__(self, group0=0, group1=0):
        self._groups = (group0, group1)

    def get_group(self, dim: int) -> int:
        return self._groups[dim]


class QueueStub:
    def __init__(self, in_order: bool):
        self._in_order = in_order

    def is_in_order(self) -> bool:
        return self._in_order


def c_atoi(text: str) -> int:
    m = re.match(r"\s*([+-]?\d+)", text)
    return int(m.group(1)) if m else 0


def c_env_flag(env_vars: dict[str, str], name: str, default: bool) -> bool:
    v = env_vars.get(name)
    if v is None or v == "":
        return default
    return c_atoi(v) != 0


def aligned_hc_sim(p) -> bool:
    return bool(p) and (p & 63) == 0


def parse_const_decls(block: str, env: dict) -> dict:
    """Evaluate live `static/inline constexpr <int-type> a = expr, b = ...;` declarations into env."""
    out = dict(env)
    for m in re.finditer(r"\bconstexpr\s+(?:u?int(?:32|64)_t|int|auto)\s+([^;]+);", block):
        for item in split_top_level(m.group(1)):
            if "=" not in item:
                continue
            name, rhs = item.split("=", 1)
            name = name.strip()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                out[name] = eval_ast(parse_ast(rhs.strip()), out)
    return out


class LiveSources:
    """Live expressions, ASTs and constants from the Qwen4 XeBit4 selector sources."""

    def __init__(self):
        self.graph = strip_comments_keep_lines(GRAPH_PATH.read_text())
        self.graph_nopp = blank_preprocessor_lines(self.graph)
        self.xb = strip_comments_keep_lines(XB_PATH.read_text())
        self.hc = strip_comments_keep_lines(HC_PATH.read_text())
        self.xeb = strip_comments_keep_lines(XEBIT4_PATH.read_text())
        self.int8_mode = strip_comments_keep_lines(INT8_MODE_PATH.read_text())
        self.moe = strip_comments_keep_lines(MOE_XB_PATH.read_text())
        self.platform = strip_comments_keep_lines(PLATFORM_PATH.read_text())
        self.dispatch = strip_comments_keep_lines(DISPATCH_PATH.read_text())

        # Header constants and tile/selector functions.
        self.k_sff = eval_ast(parse_ast(re.search(r"inline constexpr int kSff = ([^;]+);", self.xb).group(1)), {})
        core_body = extract_block_after(self.xb, "struct Core")
        self.core_const_exprs = re.findall(r"static constexpr (?:int|uint32_t)\s+([^;]+);", core_body)
        self.core_static_assert = re.search(r"static_assert\(([^;]+)\);", core_body).group(1)
        self.core_static_assert_ast = parse_ast(self.core_static_assert)
        self.tile_ast = parse_ast(extract_stmt_rhs(extract_block_after(self.xb, "static int tile("), "return"))
        self.column_ast = parse_ast(extract_stmt_rhs(extract_block_after(self.xb, "static int column("), "return"))
        run_body = extract_block_after(core_body, "SYCL_ESIMD_FUNCTION void run(")
        self.core_live_ast = parse_ast(extract_stmt_rhs(run_body, "const bool live ="))

        gemm_body = extract_block_after(self.xb, "struct Gemm")
        self.gemm_cols_expr = re.search(r"COLS\s*=\s*([^,;]+)", gemm_body).group(1)
        self.gemm_cols_ast = parse_ast(self.gemm_cols_expr)
        self.gemm_early_return_ast = parse_ast(re.search(r"if \((m0 >= core\.M)\) return;", gemm_body).group(1))
        # Extract m/n index formulas of both store loops in Gemm::operator().
        op_body = extract_block_after(gemm_body, "void operator()")
        self.f32_m_ast = parse_ast(re.search(r"const int m = ([^,;]+), n = ([^;]+);", op_body).group(1))
        self.f32_n_ast = parse_ast(re.search(r"const int m = ([^,;]+), n = ([^;]+);", op_body).group(2))
        f16_pairs = re.findall(r"const int m = ([^,;]+), n = ([^;]+);", op_body)
        self.f16_m_ast = parse_ast(f16_pairs[-1][0])
        self.f16_n_ast = parse_ast(f16_pairs[-1][1])

        lg = extract_block_after(self.xb, "inline sycl::event launch_gemm(")
        self.lg_cond_ast = parse_ast(extract_after(lg, "if", "(", ")"))
        self.lg_cfgs = [tuple(int(x.strip()) for x in m.group(1).split(","))
                        for m in re.finditer(r"launch_gemm_tiled<([^>]+)>", lg)]
        lgf = extract_block_after(self.xb, "inline sycl::event launch_gemm_f16out(")
        self.lgf_cond_ast = parse_ast(extract_after(lgf, "if", "(", ")"))
        self.lgf_cfgs = [tuple(int(x.strip()) for x in m.group(1).split(","))
                         for m in re.finditer(r"launch_gemm_tiled<([^>]+)>", lgf)]
        lgt = extract_block_after(self.xb, "inline sycl::event launch_gemm_tiled(")
        self.gn_ast = parse_ast(paren_arg_after(lgt, "gn = static_cast<size_t>"))
        self.gm_ast = parse_ast(paren_arg_after(lgt, "gm = static_cast<size_t>"))
        nd = re.search(r"nd_range<2>\(\{([^}]+)\},\s*\{([^}]+)\}\)", lgt)
        self.lgt_grid_asts = [parse_ast(x) for x in split_top_level(nd.group(1))]
        self.lgt_block_asts = [parse_ast(x) for x in split_top_level(nd.group(2))]

        mr = extract_block_after(self.xb, "inline int min_rows(int N)")
        self.min_rows_ast = parse_ast(extract_stmt_rhs(mr, "return"))
        so = extract_block_after(self.xb, "inline bool shape_ok(")
        self.shape_ok_ast = parse_ast(extract_stmt_rhs(so, "return"))

        # ShexpGateUp and its launcher.
        sgu_struct = extract_block_after(self.xb, "struct ShexpGateUp")
        self.sgu_wn = int(re.search(r"static constexpr int WN = (\d+);", sgu_struct).group(1))
        self.sgu_const_exprs = re.findall(r"static constexpr (?:int|uint32_t)\s+([^;]+);", sgu_struct)
        self.sgu_static_assert_ast = parse_ast(re.search(r"static_assert\(([^;]+)\);", sgu_struct).group(1))
        sgu_op = extract_block_after(sgu_struct, "void operator()")
        self.sgu_t_ast = parse_ast(re.search(r"\bt = ([^;]+);", sgu_op).group(1))
        n0_m = re.search(r"const int n0 = ([^,]+), g0 = ([^,]+), m0 = ([^;]+);", sgu_op)
        self.sgu_n0_ast = parse_ast(n0_m.group(1))
        self.sgu_g0_ast = parse_ast(n0_m.group(2))
        self.sgu_store_off_ast = parse_ast(re.search(r"es::slm_block_store<float, 16>\(([^;]+), v\.template", sgu_op).group(1))
        self.sgu_load_off_asts = [parse_ast(x) for x in re.findall(r"es::slm_block_load<float, 64>\(([^,]+),", sgu_op)]
        assert len(self.sgu_load_off_asts) == 2, self.sgu_load_off_asts
        rloop_m = re.search(r"for \(int r = (t[^;]*); r < ([^;]+);", sgu_op)
        self.sgu_r_begin_ast = parse_ast(rloop_m.group(1))
        self.sgu_r_end_ast = parse_ast(rloop_m.group(2))
        self.sgu_m_global_ast = parse_ast(re.search(r"const int m = ([^;,]+);\s*if \(m >= core\.M\)", sgu_op).group(1))
        self.sgu_tail_return_ast = parse_ast(re.search(r"if \((m >= core\.M)\) return;", sgu_op).group(1))
        self.sgu_act_elem_off_ast = parse_ast(re.search(r"es::block_store<hf, 128>\(act \+ ([^,]+),", sgu_op).group(1))
        sgu_launch = extract_block_after(self.xb, "inline sycl::event launch_shexp_gate_up(")
        self.sgu_cfg = tuple(int(x.strip()) for x in re.search(r"ShexpGateUp<([^>]+)>", sgu_launch).group(1).split(","))
        self.sgu_gm_ast = parse_ast(paren_arg_after(sgu_launch, "gm = static_cast<size_t>"))
        snd = re.search(r"nd_range<2>\(\{([^}]+)\},\s*\{([^}]+)\}\)", sgu_launch)
        self.sgu_grid_asts = [parse_ast(x) for x in split_top_level(snd.group(1))]
        self.sgu_block_asts = [parse_ast(x) for x in split_top_level(snd.group(2))]

        # Quant producer constants and scale/inv math.
        self.src_ch = {}
        for src in ("FromPlane", "FromGate", "FromNorm"):
            b = extract_block_after(self.xb, f"struct {src}")
            self.src_ch[src] = int(re.search(r"static constexpr int CH = (\d+);", b).group(1))
        qbody = extract_block_after(self.xb, "struct Quant")
        self.quant_n_ast = parse_ast(re.search(r"n = (K / CH);", qbody).group(1))
        self.quant_slm_init_bytes = int(re.search(r"es::slm_init<(\d+)>\(\);", qbody).group(1))
        stm = re.search(r"es::slm_block_store<float, (\d+)>\(([^,]+),", qbody)
        self.quant_store_floats = int(stm.group(1))
        self.quant_store_off_ast = parse_ast(stm.group(2))
        ldm = re.search(r"es::slm_block_load<float, (\d+)>\(([^,]+),", qbody)
        self.quant_load_floats = int(ldm.group(1))
        self.quant_load_off_ast = parse_ast(ldm.group(2))
        lq = extract_block_after(self.xb, "inline sycl::event launch_quant_from(")
        self.quant_wg_ast = parse_ast(paren_arg_after(lq, "wg = static_cast<size_t>"))
        self.inv_ast = parse_ast(extract_stmt_rhs(qbody, "const float inv ="))
        self.scale_rhs = re.search(r"scale\[m\]\s*=\s*([^;]+);", qbody).group(1)
        self.scale_ast = parse_ast(self.scale_rhs)
        to_i8 = extract_block_after(self.xb, "inline es::simd<int8_t, 128> to_int8(")
        self.clamp_lo = float(re.search(r"es::max\(r, ([^)]+)\)", to_i8).group(1).rstrip("f"))
        self.clamp_hi = float(re.search(r"es::min\(es::max\(r, [^)]+\), ([^)]+)\)", to_i8).group(1).rstrip("f"))

        # store_tile / store_tile2 live guard expressions in qwen4_hc.
        st = extract_block_after(self.hc, "void store_tile(")
        self.st_fast_ast = parse_ast(extract_after(st, "if", "(", ")"))
        self.st_tail_ast = parse_ast(re.search(r"if \((m \+ r < M)\)", st).group(1))
        st2 = extract_block_after(self.hc, "void store_tile2(")
        self.st2_fast_ast = parse_ast(extract_after(st2, "if", "(", ")"))
        self.st2_tail_ast = parse_ast(re.search(r"if \((m \+ r < M)\)", st2).group(1))

        # Graph caps, xb_prefill_ok and rotation helpers.
        self.caps = {m.group(1): int(m.group(2)) for m in
                     re.finditer(r"static constexpr int (MAX_PREFILL_CHUNK(?:_MB_TP_CAP|_MB_TP|_TP|_1X)?)\s*=\s*(\d+)", self.graph)}
        self.prefill_mb_cap_default_ast = parse_ast(extract_stmt_rhs(
            re.search(r"int prefill_mb_cap = [^;]+;", self.graph).group(0), "int prefill_mb_cap ="))
        xb_ok_body = extract_block_after(self.graph, "bool xb_prefill_ok(")
        self.xb_ok_body = xb_ok_body
        self.on_expr = extract_stmt_rhs(xb_ok_body, "static const bool on =")
        self.on_ast = parse_ast(self.on_expr)
        self.xb_ok_ast = parse_ast(extract_stmt_rhs(xb_ok_body, "return"))
        self.fuse_qsa_fwht_def_ast = parse_ast(extract_stmt_rhs(self.graph, "const bool fuse_qsa_gate_fwht ="))

        rot_body = extract_block_after(self.graph, "static bool xb_rotation_ok(")
        self.rot_kg_ast = parse_ast(extract_stmt_rhs(rot_body, "const int64_t kg ="))
        self.rot_ok_ast = parse_ast(extract_stmt_rhs(rot_body, "return"))

        same_body = extract_block_after(self.graph, "static bool xb_rotation_same(")
        self.same_ka_ast = parse_ast(extract_stmt_rhs(same_body, "const int64_t ka ="))
        self.same_kb_ast = parse_ast(extract_stmt_rhs(same_body, "const int64_t kb ="))
        self.same_ast = parse_ast(extract_stmt_rhs(same_body, "return"))

        aligned_body = extract_block_after(self.graph, "static bool aligned_hc(")
        assert norm_ws(aligned_body) == "returnp&&(reinterpret_cast<uintptr_t>(p)&63u)==0;", aligned_body

        # Call-site selector conditions (before '? xb_rows(...) : XbRows{}').
        self.qsa_qkv_cond_ast = self._cond_before("else if (const XbRows a = !kv_only &&", "? xb_rows(q, cfg.n_embd, M)")
        self.qsa_out_cond_ast = self._cond_before("if (const XbRows a = fuse_qsa_gate_fwht", "? xb_rows(q, q_dim_loc, M)")
        self.gdn_qkvz_cond_ast = self._cond_before(
            "else if (const XbRows a = xb_prefill_ok(q, rk.tree_active, lw.wqkv_z", "? xb_rows(q, cfg.n_embd, M)")
        gdn_pos = self.graph.index("if (gdn_xe_fuse_prf && hv_local * S == v_dim_loc")
        self.gdn_out_guard_ast = parse_ast(extract_after(self.graph[gdn_pos:], "if", "(", ")"))
        self.shexp_fused_cond_ast = self._cond_before(
            "else if (const XbRows a = pf_shexp_down && M >= 1024", "? xb_rows(q, 2048, M)")
        self.shexp_plain_cond_ast = self._cond_before(
            "else if (const XbRows a = xb_prefill_ok(q, rk.tree_active, lw.w_gate_shexp, rk.d_gate, 2 * sff",
            "? xb_rows(q, cfg.n_embd, M)")

        # MoE xb_rows route selector + xb_pf_ok guards (Wave-26L sibling using xb_rows).
        self.moe_route_alloc_ast = self._cond_before("const XbRows xr =", "? xb_rows(q, 2048, M)")
        self.k_xb_pf_min_routes = int(re.search(r"inline constexpr int kXbPfMinRoutes = (\d+)", self.moe).group(1))
        self.k_xb_pf_rows = int(re.search(r"inline constexpr int kXbPfRows = (\d+)", self.moe).group(1))
        pf_body = extract_block_after(self.moe, "inline bool xb_pf_ok(")
        self.pf_routes_ast = parse_ast(extract_stmt_rhs(pf_body, "const int64_t routes ="))
        self.pf_early_if_ast = parse_ast(extract_after(pf_body, "if", "(", ")"))
        pf_down = extract_block_after(self.moe, "inline void launch_xb_pf_down(")
        self.pf_down_if_ast = parse_ast(extract_after(pf_down, "if", "(", ")"))

        # Pool padding in xe2_xebit4.hpp and INT8 prefill mode policy in runtime/xebit4_int8_mode.hpp.
        mpad_body = extract_block_after(self.xeb, "inline int xebit4_xmx_mpad(int M)")
        self.mpad_ast = parse_ast(extract_stmt_rhs(mpad_body, "return"))
        for_mode = extract_block_after(self.int8_mode, "inline bool xebit4_int8_prefill_for_mode(")
        self.for_mode_if_ast = parse_ast(extract_after(for_mode, "if", "(", ")"))
        self.for_mode_then_ast = parse_ast(extract_stmt_rhs(for_mode, "return"))
        self.for_mode_else_rhs = for_mode[for_mode.rindex("return") + len("return"):for_mode.rindex(";")].strip()
        self.for_mode_else_ast = parse_ast(self.for_mode_else_rhs)
        self.for_mode_is_if_chain = "if" in for_mode and for_mode.count("return") == 2
        env_exp = extract_block_after(self.int8_mode, "inline bool xebit4_int8_prefill_env_explicit(")
        env_def = extract_block_after(self.int8_mode, "inline bool xebit4_int8_prefill_env_default()")
        assert "static const bool v" in env_exp and "static const bool v" in env_def
        assert "if (!s || !*s) return false;" in env_def
        assert 'std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0 || std::strcmp(s, "TRUE") == 0' in env_def
        self.env_explicit_lambda = extract_block_after(env_exp, "[]() noexcept")
        self.env_default_lambda = extract_block_after(env_def, "[]() noexcept")

        # Graph env_flag and verify_mode_on underlying definitions.
        ef_body = extract_block_after(self.platform, "inline bool env_flag(")
        assert norm_ws(ef_body) == 'constchar*v=std::getenv(name);if(!v||!*v)returndefault_val;returnstd::atoi(v)!=0;', ef_body
        assert "thread_local bool flag = false;" in self.dispatch and \
            "inline bool verify_mode_on() noexcept { return detail::verify_mode_flag(); }" in self.dispatch

    def _cond_before(self, anchor: str, end_marker: str) -> object:
        pos = self.graph.find(anchor)
        if pos < 0:
            raise AssertionError(f"Missing selector anchor {anchor!r}")
        end = self.graph.index(end_marker, pos)
        slice_ = self.graph[pos:end]
        if "const XbRows " in slice_:
            # C++17 if-init / else-if-init: initializer's RHS up to the top-level '?'.
            decl_pos = slice_.index("const XbRows ")
            cond_start = pos + slice_.index("=", decl_pos) + 1
        elif anchor.startswith("if ("):
            cond_start = pos + len("if (")
        else:
            cond_start = pos + slice_.index("=") + 1
        expr = self.graph[cond_start:end].strip()
        return parse_ast(expr)

    # -- Bound live evaluators ------------------------------------------------

    def min_rows(self, n: int) -> int:
        return int(eval_ast(self.min_rows_ast, {"N": n}))

    def shape_ok(self, n: int, k: int, m: int) -> bool:
        return bool(eval_ast(self.shape_ok_ast, {"N": n, "K": k, "M": m, "min_rows": self.min_rows}))

    def core_consts(self, wm: int, wn: int, kc: int, split: bool = False) -> dict:
        env = {"WM": wm, "WN": wn, "KC": kc, "SPLIT": split, "kSff": self.k_sff}
        return parse_const_decls(const_decl_block(self.core_const_exprs), env)

    def int8_env_explicit(self, env_vars: dict[str, str]) -> bool:
        env = {"std::getenv": lambda n: CString(env_vars.get(n)), "nullptr": None}
        return bool(eval_c_stmts(self.env_explicit_lambda, env))

    def int8_env_default(self, env_vars: dict[str, str]) -> bool:
        env = {"std::getenv": lambda n: CString(env_vars.get(n)), "std::strcmp": c_strcmp, "nullptr": None}
        return bool(eval_c_stmts(self.env_default_lambda, env))

    def mpad(self, m: int) -> int:
        return int(eval_ast(self.mpad_ast, {"M": m}))

    def rot_ok(self, meta: dict, k: int) -> bool:
        env = {"m": meta, "k": k, "int64_t": int}
        env["kg"] = eval_ast(self.rot_kg_ast, env)
        return bool(eval_ast(self.rot_ok_ast, env))

    def rot_same(self, ma: dict, mb: dict) -> bool:
        env = {"ma": ma, "mb": mb, "int64_t": int}
        env["ka"] = eval_ast(self.same_ka_ast, env)
        env["kb"] = eval_ast(self.same_kb_ast, env)
        return bool(eval_ast(self.same_ast, env))

    def eval_on(self, env_vars: dict[str, str] | None = None) -> bool:
        env_vars = env_vars or {}
        return bool(eval_ast(self.on_ast, {"env_flag": lambda n, d: c_env_flag(env_vars, n, d)}))

    def xb_prefill_ok(self, *, M=256, n=1024, k=2048, quality_mode="Balanced", tp=1,
                      wide=False, tree=False, verify=False, in_order=True,
                      prefill_mb_cap=1024, w_type="GGML_XEBIT4", wN=None, wK=None,
                      wptr=ALIGNED_PTR, yptr=OTHER_PTR, int8_enabled=True,
                      meta=None, env_vars=None, on_override=None) -> bool:
        w = {"type": w_type, "N": n if wN is None else wN, "K": k if wK is None else wK, "ptr": wptr}
        meta = meta or {"had_block": 128, "had_k_off": 0, "had_k_global": k}
        on = self.eval_on(env_vars) if on_override is None else on_override
        env = {
            "on": on,
            "::b70::xebit4_int8_prefill_enabled": lambda: int8_enabled,
            "b70::xebit4_int8_prefill_enabled": lambda: int8_enabled,
            "xebit4_int8_prefill_enabled": lambda: int8_enabled,
            "quality_mode": quality_mode,
            "QualityMode::Lossless": "Lossless",
            "tp": tp, "wide": wide, "tree": tree,
            "::b70::verify_mode_on": lambda: verify,
            "b70::verify_mode_on": lambda: verify,
            "verify_mode_on": lambda: verify,
            "q": QueueStub(in_order), "M": M, "prefill_mb_cap": prefill_mb_cap,
            "w": w, "n": n, "k": k, "y": yptr,
            "GGML_XEBIT4": "GGML_XEBIT4",
            "qwen4_xb::shape_ok": self.shape_ok,
            "aligned_hc": aligned_hc_sim,
            "xb_rotation_ok": lambda wp, kk: self.rot_ok(meta, kk),
        }
        return bool(eval_ast(self.xb_ok_ast, env))


S = LiveSources()


def eval_xb_fn(S, base_kwargs, q, tree_arg, w, y, n, k, m, wide_arg):
    meta_by_ptr = base_kwargs.get("meta_by_ptr")
    meta = (meta_by_ptr or {}).get(w["ptr"], base_kwargs.get("meta") or {"had_block": 128, "had_k_off": 0, "had_k_global": k})
    on_override = base_kwargs.get("on_override")
    return S.xb_prefill_ok(
        M=m, n=n, k=k, quality_mode=base_kwargs.get("quality_mode", "Balanced"),
        tp=base_kwargs.get("tp", 1), wide=wide_arg, tree=tree_arg,
        verify=base_kwargs.get("verify", False), in_order=base_kwargs.get("in_order", True),
        prefill_mb_cap=base_kwargs.get("prefill_mb_cap", 1024),
        w_type=w["type"], wN=w["N"], wK=w["K"], wptr=w["ptr"], yptr=y,
        int8_enabled=base_kwargs.get("int8_enabled", True), meta=meta,
        env_vars=base_kwargs.get("env_vars"), on_override=on_override)


def call_site_env(base_kwargs=None, **overrides):
    """Environment for the extracted call-site ternary ASTs, with live xb_prefill_ok AST bound inside."""
    base_kwargs = dict(base_kwargs or {})
    M = overrides.get("M", base_kwargs.get("M", 1024))
    cfg_n = overrides.get("n_embd", 2048)
    q_dim = overrides.get("q_dim_loc", 2048)
    v_dim = overrides.get("v_dim_loc", 2048)
    sff = overrides.get("sff", 512)
    kv_dim = overrides.get("kv_dim_loc", 256)
    p = ALIGNED_PTR
    meta_for = lambda n, k: {"had_seed": 42, "had_block": 128, "had_k_off": 0, "had_k_global": max(k, 2048)}
    lw = overrides.get("lw") or {
        "wq": {"type": "GGML_XEBIT4", "N": 2 * q_dim, "K": cfg_n, "ptr": p + 0x10000},
        "wk": {"type": "GGML_XEBIT4", "N": kv_dim, "K": cfg_n, "ptr": p + 0x20000},
        "wv": {"type": "GGML_XEBIT4", "N": kv_dim, "K": cfg_n, "ptr": p + 0x30000},
        "wo": {"type": "GGML_XEBIT4", "N": cfg_n, "K": q_dim, "ptr": p + 0x40000},
        "wqkv_z": {"type": "GGML_XEBIT4", "N": overrides.get("qkvz_stride", 6144), "K": cfg_n, "ptr": p + 0x50000},
        "w_gate_shexp": {"type": "GGML_XEBIT4", "N": 1024, "K": cfg_n, "ptr": p + 0x60000},
        "w_down_shexp": {"type": "GGML_XEBIT4", "N": cfg_n, "K": sff, "ptr": p + 0x70000},
        "ssm_out": {"type": "GGML_XEBIT4", "N": cfg_n, "K": v_dim, "ptr": p + 0x80000},
        "fused_shexp_gu": True,
    }
    rk = {"tree_active": overrides.get("tree", base_kwargs.get("tree", False)),
          "d_qfull": p + 0x1000000, "d_k": p + 0x1010000,
          "d_partial": p + 0x1030000, "d_act": p + 0x1040000, "d_qgate": p + 0x1050000,
          "d_attn": p + 0x1060000, "d_qkvz": p + 0x1070000, "d_gdn_out": p + 0x1080000,
          "d_v": p + 0x1020000, "d_gate": p + 0x1090000}
    all_w = [lw[k] for k in ("wq", "wk", "wv", "wo", "wqkv_z", "w_gate_shexp", "w_down_shexp", "ssm_out")]
    metas = {w["ptr"]: dict(overrides.get("metas", {}).get(w["ptr"], meta_for(w["N"], w["K"]))) for w in all_w}

    kb = dict(base_kwargs)
    kb["prefill_mb_cap"] = overrides.get("prefill_mb_cap", kb.get("prefill_mb_cap", 1024))
    kb["quality_mode"] = overrides.get("quality_mode", kb.get("quality_mode", "Balanced"))
    kb["tp"] = overrides.get("tp", kb.get("tp", 1))
    kb["verify"] = overrides.get("verify", kb.get("verify", False))
    kb["in_order"] = overrides.get("in_order", kb.get("in_order", True))
    kb["int8_enabled"] = overrides.get("int8_enabled", kb.get("int8_enabled", True))
    kb["env_vars"] = overrides.get("env_vars", kb.get("env_vars"))

    def xb_ok_call(q, tree_arg, w, y, n, k, m, wide_arg):
        sub_kb = dict(kb)
        sub_kb["meta"] = metas.get(w["ptr"], meta_for(n, k))
        return eval_xb_fn(S, sub_kb, q, tree_arg, w, y, n, k, m, wide_arg)

    cfg_env = {"n_embd": cfg_n, "had_block": overrides.get("cfg_had_block", 128)}
    fuse_qsa_default = bool(eval_ast(S.fuse_qsa_fwht_def_ast, {
        "lw": lw, "cfg": cfg_env, "q_dim_loc": q_dim, "GGML_XEBIT4": "GGML_XEBIT4"}))
    env = {
        "q": QueueStub(overrides.get("in_order", True)),
        "M": M, "wide": overrides.get("wide", False), "wide_mtp": overrides.get("wide_mtp", False),
        "kv_only": overrides.get("kv_only", False), "lw": lw, "rk": rk, "cfg": cfg_env,
        "q_dim_loc": q_dim, "kv_dim_loc": kv_dim, "qkvz_stride": overrides.get("qkvz_stride", 6144),
        "z_stride": overrides.get("z_stride", 2048), "z_f16": overrides.get("z_f16", None),
        "z_ptr": p + 0x1100000, "z_off": overrides.get("z_off", 0),
        "sff": sff, "s": sff, "v_dim_loc": v_dim, "hv_local": overrides.get("hv_local", v_dim // 128),
        "S": overrides.get("S", 128), "gdn_xe_fuse_prf": overrides.get("gdn_xe_fuse_prf", True),
        "fuse_qsa_gate_fwht": overrides.get("fuse_qsa_gate_fwht", fuse_qsa_default),
        "pf_shexp_down": overrides.get("pf_shexp_down", True),
        "cur_pack": overrides.get("cur_pack", "rotated"),
        "can_reuse_cur": overrides.get("can_reuse_cur", lambda cp, t: True),
        "partial_override": overrides.get("partial_override", None),
        "quality_mode": kb["quality_mode"], "QualityMode::Lossless": "Lossless",
        "GGML_XEBIT4": "GGML_XEBIT4", "nullptr": None,
        "xb_prefill_ok": xb_ok_call,
        "xb_rotation_ok": lambda ptr, k: S.rot_ok(metas.get(ptr, meta_for(0, k)), k),
        "xb_rotation_same": lambda a, b, k: S.rot_same(
            metas.get(a, meta_for(0, k)), metas.get(b, meta_for(0, k))),
        "aligned_hc": aligned_hc_sim,
        "qwen4_xb::kSff": S.k_sff,
    }
    return env


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSelectorConstantsAndThresholds(unittest.TestCase):
    def test_extracted_constants_and_parser_shifts(self):
        self.assertEqual(S.k_sff, 512)
        self.assertEqual(S.caps["MAX_PREFILL_CHUNK"], 256)
        self.assertEqual(S.caps["MAX_PREFILL_CHUNK_MB_TP"], 512)
        self.assertEqual(S.caps["MAX_PREFILL_CHUNK_MB_TP_CAP"], 1024)
        self.assertEqual(S.caps["MAX_PREFILL_CHUNK_1X"], 2048)
        self.assertEqual(eval_ast(S.prefill_mb_cap_default_ast, dict(S.caps)), 256)
        self.assertEqual(S.lg_cfgs, [(8, 1, 128), (16, 1, 256)])
        self.assertEqual(S.lgf_cfgs, [(8, 1, 128), (16, 1, 256)])
        self.assertEqual(S.sgu_cfg, (4, 64))
        self.assertEqual((eval_ast(parse_ast("1 << 22"), {}), eval_ast(parse_ast("1 << 24"), {})), (4194304, 16777216))

    def test_n_ge_4096_boundary_m_191_192_193(self):
        # Live min_rows(N): N >= 4096 ? 192 : 256. 192 only applies to N >= 4096.
        for n in (4096, 4128, 8192):
            self.assertEqual(S.min_rows(n), 192)
            for k in (2048, 4096):
                self.assertFalse(S.shape_ok(n, k, 191))
                self.assertTrue(S.shape_ok(n, k, 192))
                self.assertTrue(S.shape_ok(n, k, 193))
            # Through the full graph gate (prefill_mb_cap raised above M).
            self.assertFalse(S.xb_prefill_ok(n=n, k=2048, M=191, prefill_mb_cap=1024, meta={"had_block": 128, "had_k_off": 0, "had_k_global": 2048}))
            self.assertTrue(S.xb_prefill_ok(n=n, k=2048, M=192, prefill_mb_cap=1024, meta={"had_block": 128, "had_k_off": 0, "had_k_global": 2048}))

    def test_n_lt_4096_boundary_m_255_256_257(self):
        # For 512 <= N < 4096 the live min_rows is 256 (not 192).
        for n in (512, 544, 1024, 2048, 4064):
            self.assertEqual(S.min_rows(n), 256)
            for k in (2048, 4096):
                self.assertFalse(S.shape_ok(n, k, 255))
                self.assertTrue(S.shape_ok(n, k, 256))
                self.assertTrue(S.shape_ok(n, k, 257))
        self.assertEqual(S.min_rows(4096), 192)
        self.assertEqual(S.min_rows(4095), 256)  # min_rows itself only checks N >= 4096

    def test_shape_ok_n_k_and_surface_limits(self):
        self.assertFalse(S.shape_ok(480, 2048, 1024))
        self.assertFalse(S.shape_ok(511, 2048, 1024))
        self.assertTrue(S.shape_ok(512, 2048, 256))
        for bad_n in (513, 520, 543, 4095, 4097):
            self.assertFalse(S.shape_ok(bad_n, 2048, 1024), bad_n)
        for k in (512, 1024, 2047, 2049, 3072, 4095, 4097, 8192):
            self.assertFalse(S.shape_ok(1024, k, 512), k)
        for k in (2048, 4096):
            self.assertTrue(S.shape_ok(1024, k, 512))
        # 2D surface limits from live (1 << 22) and (1 << 24) constants.
        self.assertTrue(S.shape_ok((1 << 22) - 32, 2048, 256))
        self.assertFalse(S.shape_ok(1 << 22, 2048, 256))
        self.assertTrue(S.shape_ok(1024, 2048, (1 << 24) - 1))
        self.assertFalse(S.shape_ok(1024, 2048, 1 << 24))

    def test_empty_and_zero_row_handling_in_dense_xb(self):
        # M <= 0 (empty/zero prefill rows) is rejected by shape_ok and xb_prefill_ok before any launch.
        for m in (-64, -1, 0, 1, 31, 32, 64, 128, 191):
            for n in (512, 1024, 4096):
                self.assertFalse(S.shape_ok(n, 2048, m), (n, m))
                self.assertFalse(S.xb_prefill_ok(n=n, k=2048, M=m), (n, m))

    def test_prefill_mb_cap_ceiling_combines_with_min_rows(self):
        # Default prefill_mb_cap = MAX_PREFILL_CHUNK = 256: for N=1024 only M=256 can pass xb_prefill_ok.
        cap_def = eval_ast(S.prefill_mb_cap_default_ast, dict(S.caps))
        self.assertEqual(cap_def, 256)
        for m, expected in ((191, False), (192, False), (255, False), (256, True), (257, False)):
            self.assertEqual(S.xb_prefill_ok(n=1024, k=2048, M=m, prefill_mb_cap=cap_def), expected)
        # With cap=1024: N=4096 admits 192..1024, rejects 1025 at the cap; N=1024 admits 256..1024.
        for m, exp4096, exp1024 in ((191, False, False), (192, True, False), (256, True, True),
                                    (1023, True, True), (1024, True, True), (1025, False, False)):
            self.assertEqual(S.xb_prefill_ok(n=4096, k=4096, M=m, prefill_mb_cap=1024), exp4096, m)
            self.assertEqual(S.xb_prefill_ok(n=1024, k=2048, M=m, prefill_mb_cap=1024), exp1024, m)
        self.assertTrue(S.xb_prefill_ok(n=4096, k=4096, M=1025, prefill_mb_cap=2048))


class TestKernelTileSelectorAndTails(unittest.TestCase):
    def test_launch_gemm_selector_255_256_257_and_n_branch(self):
        # Live: if (N >= 4096 && M <= 256) -> <8,1,128> else <16,1,256>.
        for n in (4096, 8192):
            for m, expected in ((192, (8, 1, 128)), (255, (8, 1, 128)), (256, (8, 1, 128)), (257, (16, 1, 256))):
                chosen = S.lg_cfgs[0] if eval_ast(S.lg_cond_ast, {"N": n, "M": m}) else S.lg_cfgs[1]
                self.assertEqual(chosen, expected, (n, m))
        # N < 4096 never takes the <8,1,128> config in launch_gemm, even at M <= 256.
        for n in (1024, 2048):
            for m in (192, 256, 257):
                chosen = S.lg_cfgs[0] if eval_ast(S.lg_cond_ast, {"N": n, "M": m}) else S.lg_cfgs[1]
                self.assertEqual(chosen, (16, 1, 256), (n, m))

    def test_launch_gemm_f16out_selector_and_tile_static_asserts(self):
        for m, expected in ((192, (8, 1, 128)), (255, (8, 1, 128)), (256, (8, 1, 128)),
                            (257, (16, 1, 256)), (1024, (16, 1, 256))):
            chosen = S.lgf_cfgs[0] if eval_ast(S.lgf_cond_ast, {"M": m}) else S.lgf_cfgs[1]
            self.assertEqual(chosen, expected)
        # Every template config used by launch_gemm / launch_gemm_f16out satisfies Core's live static_assert.
        for wm, wn, kc in set(S.lg_cfgs + S.lgf_cfgs):
            consts = S.core_consts(wm, wn, kc)
            self.assertTrue(eval_ast(S.core_static_assert_ast, consts), (wm, wn, kc, consts))
            for n in (4096, 8192):
                gn = eval_ast(S.gn_ast, {"N": n, "G::COLS": eval_ast(S.gemm_cols_ast, {"WN": wn})})
                gm = eval_ast(S.gm_ast, {"M": 512, "G::C::ROWS": consts["ROWS"]})
                lgt_env = {"gn": gn, "gm": gm, "WM": wm, "WN": wn}
                grid = [eval_ast(a, lgt_env) for a in S.lgt_grid_asts]
                block = [eval_ast(a, lgt_env) for a in S.lgt_block_asts]
                self.assertEqual(block, [wn, wm])
                self.assertEqual(grid, [gn * wn, gm * wm])
                self.assertEqual((grid[0] // block[0], grid[1] // block[1]), (gn, gm))


    def test_ragged_tail_stores_exact_coverage_and_no_oob_rows(self):
        # Applies store_tile/store_tile2's live guard expressions to every candidate row of each 8-row subtile.
        cases = [
            (192, 4096, 8, 1, False), (193, 4096, 8, 1, False), (255, 4096, 8, 1, False),
            (256, 4096, 8, 1, False), (257, 4096, 16, 1, False), (511, 1024, 16, 1, False),
            (512, 2048, 16, 1, False), (513, 4096, 16, 1, False), (1023, 4096, 16, 1, False),
            (1024, 4096, 16, 1, False), (1025, 4096, 16, 1, False),
            (193, 4096, 8, 1, True), (257, 4096, 16, 1, True), (1025, 2048, 16, 1, True),
        ]
        for m_total, n_total, wm, wn, f16 in cases:
            with self.subTest(M=m_total, N=n_total, wm=wm, f16=f16):
                # Re-run coverage check honoring store_tile / store_tile2's live row guards exactly.
                self._check_tiles_with_store_guards(m_total, n_total, wm, wn, f16)

    def _check_tiles_with_store_guards(self, M: int, N: int, wm: int, wn: int, f16: bool):
        consts = S.core_consts(wm, wn, 128)
        cols = eval_ast(S.gemm_cols_ast, {"WN": wn})
        gn = eval_ast(S.gn_ast, {"N": N, "G::COLS": cols})
        gm = eval_ast(S.gm_ast, {"M": M, "G::C::ROWS": consts["ROWS"]})
        lgt_env = {"gn": gn, "gm": gm, "WM": wm, "WN": wn}
        grid = [eval_ast(a, lgt_env) for a in S.lgt_grid_asts]
        block = [eval_ast(a, lgt_env) for a in S.lgt_block_asts]
        self.assertEqual(block, [wn, wm])
        self.assertEqual(grid, [gn * wn, gm * wm])
        self.assertEqual((grid[0] % block[0], grid[1] % block[1]), (0, 0))
        self.assertEqual((grid[0] // block[0], grid[1] // block[1]), (gn, gm))
        tail_fast_ast = S.st2_fast_ast if f16 else S.st_fast_ast
        tail_row_ast = S.st2_tail_ast if f16 else S.st_tail_ast
        row_intervals = {}
        for g1 in range(gm):
            for g0 in range(gn):
                n0 = g0 * cols
                for lm in range(wm):
                    for ln in range(wn):
                        m0 = g1 * consts["ROWS"] + lm * 32
                        if eval_ast(S.gemm_early_return_ast, {"m0": m0, "core": {"M": M}}):
                            continue
                        spans = []
                        if f16:
                            for i in range(consts["MT"]):
                                senv = {"m0": m0, "i": i, "n0": n0, "ln": ln}
                                spans.append((eval_ast(S.f16_m_ast, senv), eval_ast(S.f16_n_ast, senv), 32))
                        else:
                            for i in range(consts["MT"] * consts["NT"]):
                                senv = {"m0": m0, "i": i, "n0": n0, "ln": ln, "C::MT": consts["MT"]}
                                spans.append((eval_ast(S.f32_m_ast, senv), eval_ast(S.f32_n_ast, senv), 16))
                        for m, n, width in spans:
                            fast = eval_ast(tail_fast_ast, {"m": m, "M": M})
                            self.assertEqual(fast, m + 8 <= M)
                            for r in range(8):
                                if not eval_ast(tail_row_ast, {"m": m, "r": r, "M": M}):
                                    continue
                                mm = m + r
                                self.assertTrue(0 <= mm < M, f"OOB row {mm} >= {M}")
                                self.assertTrue(0 <= n and n + width <= N, f"OOB cols {n}..{n+width} for N={N}")
                                row_intervals.setdefault(mm, []).append((n, n + width))
        # Every row 0..M-1 is covered exactly once across [0, N) by disjoint merged intervals, and no row >= M exists.
        self.assertEqual(set(row_intervals.keys()), set(range(M)))
        for mm, ivs in row_intervals.items():
            ivs.sort()
            merged = []
            for lo, hi in ivs:
                if merged and lo < merged[-1][1]:
                    self.fail(f"Overlapping column stores at row {mm}: {merged} vs {(lo, hi)}")
                if merged and lo == merged[-1][1]:
                    merged[-1] = (merged[-1][0], hi)
                else:
                    merged.append((lo, hi))
            self.assertEqual(merged, [(0, N)], f"Coverage gap for row {mm} M={M} N={N}")

    def test_core_live_and_surface_height_and_barrier_placement(self):
        # Rows >= M read as zero via surface height mh = M - 1; dead m0 threads still hit barriers.
        self.assertIn("const bool live = m0 < M;", self._core_run_src())
        self.assertIn("mh = static_cast<unsigned>(M) - 1u", self._core_run_src())
        for M in (192, 193, 256, 257, 1023, 1025):
            for m0 in (0, 32, 160, 192, 224, 512, 544):
                self.assertEqual(bool(eval_ast(S.core_live_ast, {"m0": m0, "M": M})), m0 < M)
        src = self._core_run_src()
        live_pos = src.index("if (live)")
        self.assertLess(src.index("stage(t, n0, 0, 0u)"), live_pos)
        self.assertLess(src.index("esx::split_barrier<esx::split_barrier_action::signal>()"), live_pos)
        # The trailing split_barrier wait is outside and AFTER the if(live) compute block, so all threads reach it.
        live_brace = src.index("{", live_pos)
        live_close = matching_delim(src, live_brace, "{", "}")
        wait_pos = src.index("esx::split_barrier<esx::split_barrier_action::wait>()", live_close)
        self.assertGreater(wait_pos, live_close)

    @staticmethod
    def _core_run_src() -> str:
        core_body = extract_block_after(S.xb, "struct Core")
        return extract_block_after(core_body, "SYCL_ESIMD_FUNCTION void run(")

    def test_core_tile_and_column_split_formulas(self):
        # Non-split: tile(ln, c) = ln * NT + c, column(n0, t) = n0 + t * 16.
        for ln in (0, 1, 3, 7):
            for c in (0, 1):
                for split in (False, True):
                    for wn in (1, 8):
                        tenv = {"ln": ln, "c": c, "NT": 2, "WN": wn, "SPLIT": split, "kSff": S.k_sff}
                        t = eval_ast(S.tile_ast, tenv)
                        cenv = {"n0": 256, "tile": t, "WN": wn, "SPLIT": split, "kSff": S.k_sff}
                        col = eval_ast(S.column_ast, cenv)
                        expected_t = (c * wn + ln) if split else (ln * 2 + c)
                        self.assertEqual(t, expected_t)
                        extra = (S.k_sff - wn * 16) if (split and t >= wn) else 0
                        self.assertEqual(col, 256 + t * 16 + extra)


class TestShexpGateUpAndQuantMath(unittest.TestCase):
    def test_shexp_fused_gate_up_selector_1023_1024_1025(self):
        # Live graph line 9476 ternary requires M >= 1024 AND xb_prefill_ok(..., N=2*kSff=1024, K=2048)
        # AND M <= prefill_mb_cap. So at prefill_mb_cap=1024, M=1025 is False because of the cap.
        for cap in (1024, 2048):
            base = dict(prefill_mb_cap=cap)
            for m, exp in ((1023, False), (1024, True), (1025, cap >= 1025)):
                env = call_site_env(base, M=m)
                self.assertEqual(bool(eval_ast(S.shexp_fused_cond_ast, env)), exp, (cap, m))

    def test_shexp_fused_gate_up_extra_conjuncts(self):
        ok = call_site_env({"prefill_mb_cap": 2048}, M=1024)
        self.assertTrue(eval_ast(S.shexp_fused_cond_ast, ok))
        e_no_fused_gu = call_site_env(M=1024, prefill_mb_cap=2048)
        e_no_fused_gu["lw"]["fused_shexp_gu"] = False
        self.assertFalse(eval_ast(S.shexp_fused_cond_ast, e_no_fused_gu))
        self.assertFalse(eval_ast(S.shexp_fused_cond_ast, call_site_env(M=1024, prefill_mb_cap=2048, pf_shexp_down=False)))
        self.assertFalse(eval_ast(S.shexp_fused_cond_ast, call_site_env(M=1024, can_reuse_cur=lambda cp, t: False)))
        # wide or wide_mtp is OR'ed into xb_prefill_ok's wide arg -> excluded by !wide there.
        self.assertFalse(eval_ast(S.shexp_fused_cond_ast, call_site_env({"prefill_mb_cap": 2048}, M=1024, wide=True)))
        self.assertFalse(eval_ast(S.shexp_fused_cond_ast, call_site_env({"prefill_mb_cap": 2048}, M=1024, wide_mtp=True)))
        # Down weight type must be GGML_XEBIT4 and its 512-wide rotation valid.
        for bad in ("GGML_Q8_0_P", "GGML_BF16"):
            e = call_site_env(M=1024)
            e["lw"]["w_down_shexp"] = dict(e["lw"]["w_down_shexp"], type=bad)
            self.assertFalse(eval_ast(S.shexp_fused_cond_ast, e))
        # Gate weight N mismatch (w_gate_shexp.N != 2*kSff) fails xb_prefill_ok.
        e = call_site_env(M=1024)
        e["lw"]["w_gate_shexp"] = dict(e["lw"]["w_gate_shexp"], N=512)
        self.assertFalse(eval_ast(S.shexp_fused_cond_ast, e))

    def test_shexp_plain_gate_up_selector_has_no_1024_floor(self):
        # Honest documentation: line 9509's ordinary gate/up xb branch has NO M >= 1024 guard;
        # its floor comes from min_rows(2*sff) inside shape_ok, plus M <= prefill_mb_cap.
        # For sff=2048 -> 2*sff=4096 -> min_rows=192: M=191 fails, 192/193 pass when cap >= M.
        for m, exp in ((191, False), (192, True), (193, True)):
            e = call_site_env({"prefill_mb_cap": 2048}, M=m, sff=2048)
            e["lw"]["w_gate_shexp"] = dict(e["lw"]["w_gate_shexp"], N=4096, K=2048)
            self.assertEqual(bool(eval_ast(S.shexp_plain_cond_ast, e)), exp, m)
        # For sff=512 -> 2*sff=1024 -> min_rows=256.
        for m, exp in ((255, False), (256, True)):
            e = call_site_env({"prefill_mb_cap": 1024}, M=m, sff=512)
            self.assertEqual(bool(eval_ast(S.shexp_plain_cond_ast, e)), exp, m)

    def test_shexp_gate_up_grid_slm_and_row_tail_math(self):
        wm, kc = S.sgu_cfg
        core_c = S.core_consts(wm, S.sgu_wn, kc, split=True)  # ShexpGateUp uses Core<WM, WN, KC, true>
        sgu_env = {"C::ROWS": core_c["ROWS"], "C::SLM": core_c["SLM"], "C::WG": core_c["WG"], "kSff": S.k_sff}
        consts = parse_const_decls(const_decl_block(S.sgu_const_exprs), sgu_env)
        wn = consts["WN"]
        self.assertEqual((wm, wn, kc), (4, 8, 64))
        self.assertEqual((core_c["ROWS"], core_c["WG"]), (128, 32))
        self.assertEqual(consts["ACT"], core_c["ROWS"] * 128 * 4)
        # Live header: SLM = C::SLM > ACT ? C::SLM : ACT (i.e. max(C::SLM, ACT)).
        self.assertEqual(consts["SLM"], max(core_c["SLM"], consts["ACT"]))
        slm_budget = consts["SLM"]
        self.assertLessEqual(slm_budget, 128 * 1024)
        self.assertLessEqual(consts["ACT"], 128 * 1024)
        self.assertTrue(eval_ast(S.sgu_static_assert_ast, dict(sgu_env, SLM=slm_budget)))

        writer_row_order = sorted({(lm, i, r_loc) for lm in range(wm) for i in range(core_c["MT"]) for r_loc in range(8)})
        self.assertEqual(len(writer_row_order), core_c["ROWS"])

        for M in (1024, 1025, 1087, 1088, 1089, 1151, 1153):
            gm = eval_ast(S.sgu_gm_ast, {"M": M, "G::C::ROWS": core_c["ROWS"]})
            genv = {"kSff": S.k_sff, "G::WN": wn, "gm": gm}
            grid = [eval_ast(a, genv) for a in S.sgu_grid_asts]
            block = [eval_ast(a, genv) for a in S.sgu_block_asts]
            # Live nd_range global sizes {kSff/128*WN, gm*4} and block {WN, 4} -> work-group counts (4, gm).
            self.assertEqual(grid, [S.k_sff // 128 * wn, gm * 4])
            self.assertEqual(block, [wn, 4])
            self.assertEqual(grid[0] % block[0], 0)
            self.assertEqual(grid[1] % block[1], 0)
            wg_x, wg_y = grid[0] // block[0], grid[1] // block[1]
            self.assertEqual((wg_x, wg_y), (S.k_sff // 128, gm))

            # Live SLM byte round-trip using extracted slm_block_store / slm_block_load byte-offset ASTs:
            # each reader row r must reassemble exactly writer row r's 128 contiguous columns v[0..127].
            slm_mem = {}
            for lm in range(wm):
                for i in range(core_c["MT"]):
                    for r_loc in range(8):
                        for ln in range(wn):
                            byte_off = eval_ast(S.sgu_store_off_ast, {"lm": lm, "i": i, "r": r_loc, "ln": ln})
                            for f in range(16):
                                addr = byte_off + 4 * f
                                self.assertTrue(0 <= addr and addr + 4 <= slm_budget, f"SLM store OOB {addr}")
                                slm_mem[addr] = ((lm, i, r_loc), ln * 16 + f)
            reader_t_seen = set()
            for lm in range(wm):
                for ln in range(wn):
                    t = eval_ast(S.sgu_t_ast, {"lm": lm, "ln": ln, "WN": wn})
                    reader_t_seen.add(t)
                    r_lo = eval_ast(S.sgu_r_begin_ast, {"t": t})
                    r_hi = eval_ast(S.sgu_r_end_ast, {"t": t})
                    self.assertEqual((r_lo, r_hi), (t * 4, t * 4 + 4))
                    for r in range(r_lo, r_hi):
                        self.assertTrue(0 <= r < core_c["ROWS"])
                        loaded = []
                        for load_ast in S.sgu_load_off_asts:
                            lo_addr = eval_ast(load_ast, {"r": r})
                            for j in range(64):
                                addr = lo_addr + 4 * j
                                self.assertTrue(0 <= addr and addr + 4 <= slm_budget, f"SLM load OOB {addr}")
                                loaded.append(slm_mem.get(addr))
                        self.assertTrue(all(x is not None for x in loaded), f"Unwritten SLM read at t={t} r={r}")
                        self.assertEqual([rk_ for rk_, _ in loaded], [writer_row_order[r]] * 128)
                        self.assertEqual([col for _, col in loaded], list(range(128)))
            self.assertEqual(reader_t_seen, set(range(core_c["WG"])))

            # Global act [M, kSff] row/col uniqueness via live n0, g0, m, tail guard and act store offset ASTs.
            written = set()
            for group_y in range(wg_y):
                for g_x in range(wg_x):
                    it = ItStub(group0=g_x, group1=group_y)
                    n0 = eval_ast(S.sgu_n0_ast, {"it": it})
                    g0 = eval_ast(S.sgu_g0_ast, {"it": it, "C::ROWS": core_c["ROWS"]})
                    for t in range(core_c["WG"]):
                        r_lo = eval_ast(S.sgu_r_begin_ast, {"t": t})
                        r_hi = eval_ast(S.sgu_r_end_ast, {"t": t})
                        for r in range(r_lo, r_hi):
                            m = eval_ast(S.sgu_m_global_ast, {"g0": g0, "r": r})
                            if eval_ast(S.sgu_tail_return_ast, {"m": m, "core": {"M": M}}):
                                continue
                            base_elem = eval_ast(S.sgu_act_elem_off_ast, {"m": m, "kSff": S.k_sff, "n0": n0})
                            for j in range(128):
                                idx = base_elem + j
                                self.assertTrue(0 <= idx < M * S.k_sff)
                                self.assertNotIn(idx, written)
                                written.add(idx)
            self.assertEqual(written, set(range(M * S.k_sff)))


class TestQuantAndPaddingMath(unittest.TestCase):
    def test_quant_workgroup_reduction_fits_slm(self):
        self.assertEqual(S.src_ch, {"FromPlane": 2048, "FromGate": 512, "FromNorm": 512})
        for src_name, ch in S.src_ch.items():
            for K in (2048, 4096):
                self.assertEqual(K % ch, 0)
                wg = eval_ast(S.quant_wg_ast, {"K": K, "Src::CH": ch})
                n = eval_ast(S.quant_n_ast, {"K": K, "CH": ch})
                self.assertEqual(wg, n)
                self.assertEqual(wg * ch, K)
                if n > 1:
                    # Live es::slm_init<bytes>() budget, slm_block_store<float, N>(off, ...) and slm_block_load<float, M>(off, ...).
                    slm_bytes = {}
                    for t in range(wg):
                        off = eval_ast(S.quant_store_off_ast, {"t": t})
                        for j in range(S.quant_store_floats):
                            addr = off + 4 * j
                            self.assertTrue(0 <= addr and addr + 4 <= S.quant_slm_init_bytes, (K, ch, addr))
                            slm_bytes[addr] = t
                    base_addr = eval_ast(S.quant_load_off_ast, {})
                    loaded = []
                    for j in range(S.quant_load_floats):
                        addr = base_addr + 4 * j
                        self.assertTrue(0 <= addr and addr + 4 <= S.quant_slm_init_bytes, (K, ch, addr))
                        loaded.append(slm_bytes.get(addr))
                    self.assertLessEqual(n, S.quant_load_floats)
                    self.assertTrue(all(v is not None for v in loaded[:n]))
                    for i in range(n):
                        self.assertEqual(loaded[i], i)

    def test_quant_zero_top_and_clamp_math_from_live_exprs(self):
        # Live: inv = top > 0.0f ? 127.0f / top : 0.0f, scale[m] = top / 127.0f, clamp [-127.0, 127.0].
        self.assertEqual(S.clamp_lo, -127.0)
        self.assertEqual(S.clamp_hi, 127.0)
        for top in (0.0, 0.5, 1.0, 127.0, 65504.0):
            inv = eval_ast(S.inv_ast, {"top": top})
            scale = eval_ast(S.scale_ast, {"top": top})
            if top == 0.0:
                self.assertEqual(inv, 0.0)
                self.assertEqual(scale, 0.0)
            else:
                self.assertAlmostEqual(inv * scale, 1.0, places=12)
                # Round-to-nearest-even on a rotated sample scaled by inv stays in [-127, 127].
                for h in (-top, -0.5 * top, 0.0, 0.5 * top, top):
                    q = min(max(round(h * inv), -127), 127)
                    self.assertTrue(-127 <= q <= 127)
        # Half-to-even rounding sanity on exact .5 products.
        for val, exp in ((0.5, 0), (1.5, 2), (2.5, 2), (-0.5, 0), (-1.5, -2)):
            self.assertEqual(round(val), exp)

    def test_xebit4_xmx_mpad_covers_live_scale_loads(self):
        # Live mpad: (M >= 64) ? ((M + 63) / 64) * 64 : ((M + 31) / 32) * 32.
        for m in (0, 1, 31, 32, 33, 63, 64, 65):
            expected = ((m + 31) // 32) * 32 if m < 64 else ((m + 63) // 64) * 64
            self.assertEqual(S.mpad(m), expected)
        # For every shape_ok-eligible M, all scale rows [m, m+7] read by scaled() on live threads fit pool rows.
        for wm, wn, kc in S.lg_cfgs:
            rows = 32 * wm
            for M in (192, 193, 255, 256, 257, 511, 513, 1023, 1025):
                pool_rows = S.mpad(M)
                self.assertEqual(pool_rows % 32, 0)
                self.assertGreaterEqual(pool_rows, M)
                max_scale_row = -1
                for m0 in range(0, ((M + rows - 1) // rows) * rows, 32):
                    if not eval_ast(S.core_live_ast, {"m0": m0, "M": M}):
                        continue
                    for mt_i in range(4):  # MT=4 row tiles; scaled() block_load<float,8>(scale + m) covers m..m+7
                        m = m0 + mt_i * 8
                        for r in range(8):
                            self.assertLess(m + r, pool_rows)
                        max_scale_row = max(max_scale_row, m)
                self.assertLess(max_scale_row, pool_rows)
        # xb_rows allocates `rows * k` int8 and `rows` scales and validates 64B alignment of both.
        xb_rows_src = extract_block_after(S.graph, "static XbRows xb_rows(")
        self.assertIn("pool.acquire_rot_q8(q, rows * k)", xb_rows_src)
        self.assertIn("pool.acquire_rot_q8_scale(q, rows)", xb_rows_src)
        self.assertIn("aligned_hc(a.x) && aligned_hc(a.scale)", xb_rows_src)
        self.assertIn("q8_rot_gen.store(0, std::memory_order_release)", xb_rows_src)


class TestDispatchGuardsAndFallbacks(unittest.TestCase):
    def test_env_flags_static_latch_semantics(self):
        self.assertEqual(S.on_expr.count('env_flag("'), 3)
        self.assertTrue(S.eval_on({}))
        for name in ("B70_QWEN4_XB_PREFILL_FAST", "B70_XMX_PREFILL", "B70_XEBIT4_ESIMD_XMX"):
            for off_val in ("0", "00", "abc", "false", "+0"):
                self.assertFalse(S.eval_on({name: off_val}), (name, off_val))
                self.assertFalse(S.xb_prefill_ok(env_vars={name: off_val}), (name, off_val))
            for on_val in ("1", "2", "-1", "1abc"):
                self.assertTrue(S.eval_on({name: on_val}), (name, on_val))
            self.assertTrue(S.eval_on({name: ""}), name)  # empty string -> default_val (true)
        # `static const bool on` in qwen4_graph.hpp (extract_stmt_rhs above requires the literal `static` prefix,
        # and this regex rejects non-static rewrites): once initialized at function scope, `on` never re-reads env.
        self.assertIsNotNone(re.search(r"\bstatic\s+const\s+bool\s+on\s*=", S.xb_ok_body))
        self.assertEqual(S.xb_ok_body.count("const bool on ="), 1)

    def test_int8_prefill_mode_policy_and_global_switch(self):
        # Live xebit4_int8_prefill_for_mode: Lossless (or explicit B70_XEBIT4_INT8_PREFILL) uses env default;
        # otherwise true. Explicit and default booleans come from evaluating the live lambda bodies of
        # xebit4_int8_prefill_env_explicit() and xebit4_int8_prefill_env_default() (incl. `if (!s || !*s) return false;`).
        self.assertTrue(S.for_mode_is_if_chain)
        self.assertEqual(S.for_mode_else_rhs, "true")
        for env_val, exp_explicit, exp_default in (
                (None, False, False), ("", False, False), ("0", True, False), ("false", True, False),
                ("1", True, True), ("true", True, True), ("TRUE", True, True), ("True", True, False)):
            env_map = {} if env_val is None else {"B70_XEBIT4_INT8_PREFILL": env_val}
            explicit = S.int8_env_explicit(env_map)
            default_on = S.int8_env_default(env_map)
            self.assertEqual(explicit, exp_explicit, ("explicit", env_val))
            self.assertEqual(default_on, exp_default, ("default", env_val))
            for mode in ("Lossless", "Balanced", "Speed"):
                fenv = {
                    "m": mode, "QualityMode::Lossless": "Lossless",
                    "xebit4_int8_prefill_env_explicit": lambda ev=env_map: S.int8_env_explicit(ev),
                    "xebit4_int8_prefill_env_default": lambda ev=env_map: S.int8_env_default(ev),
                }
                # Evaluate the live two-branch function: if (cond) return then_expr; return else_expr;
                if eval_ast(S.for_mode_if_ast, fenv):
                    for_mode = bool(eval_ast(S.for_mode_then_ast, fenv))
                else:
                    for_mode = bool(eval_ast(S.for_mode_else_ast, fenv))
                if mode == "Lossless" or explicit:
                    self.assertEqual(for_mode, default_on, (env_val, mode))
                else:
                    self.assertTrue(for_mode, (env_val, mode))
                # Combine process-wide switch value with xb_prefill_ok guard: Lossless is excluded by BOTH guards.
                self.assertEqual(S.xb_prefill_ok(quality_mode=mode, int8_enabled=for_mode),
                                 (mode != "Lossless" and for_mode), (env_val, mode, for_mode))

    def test_quality_mode_lossless_and_verify_mode_exclusion(self):
        for qm in ("Balanced", "Speed"):
            self.assertTrue(S.xb_prefill_ok(quality_mode=qm, verify=False))
            self.assertFalse(S.xb_prefill_ok(quality_mode=qm, verify=True))
            self.assertFalse(S.xb_prefill_ok(quality_mode=qm, verify=True, on_override=True))
        for int8_on in (True, False):
            self.assertFalse(S.xb_prefill_ok(quality_mode="Lossless", int8_enabled=int8_on))
        # Fallback chain: verify_mode_on=True selects incumbent in the real QSA QKV / QSA out / GDN qkvz / Shexp selectors.
        for qm in ("Balanced", "Speed"):
            e = call_site_env(quality_mode=qm, verify=True, M=1024)
            self.assertFalse(eval_ast(S.gdn_qkvz_cond_ast, e))
            self.assertFalse(eval_ast(S.shexp_plain_cond_ast, e))
            e_qkv = call_site_env(quality_mode=qm, verify=True, M=1024, kv_dim_loc=1024)
            self.assertFalse(eval_ast(S.qsa_qkv_cond_ast, e_qkv))
            # Non-vacuous pair: identical QSA QKV environment without verify passes its live selector.
            e_qkv_ok = call_site_env(quality_mode=qm, verify=False, M=1024, kv_dim_loc=1024)
            self.assertTrue(eval_ast(S.qsa_qkv_cond_ast, e_qkv_ok))
            # QSA out and fused Shexp selectors under verify=True (non-vacuous with verify=False pairs).
            self.assertFalse(eval_ast(S.qsa_out_cond_ast, e))
            self.assertTrue(eval_ast(S.qsa_out_cond_ast, call_site_env(quality_mode=qm, verify=False, M=1024)))
            e_sgu_v = call_site_env(quality_mode=qm, verify=True, M=1024, prefill_mb_cap=2048)
            self.assertFalse(eval_ast(S.shexp_fused_cond_ast, e_sgu_v))
            self.assertTrue(eval_ast(S.shexp_fused_cond_ast,
                                     call_site_env(quality_mode=qm, verify=False, M=1024, prefill_mb_cap=2048)))

    def test_single_clause_guard_matrix(self):
        self.assertTrue(S.xb_prefill_ok())
        cases = [
            {"tp": 0}, {"tp": 2}, {"tp": 4}, {"wide": True}, {"tree": True}, {"in_order": False},
            {"w_type": "GGML_BF16"}, {"w_type": "GGML_Q8_0_P"}, {"w_type": "GGML_Q5_K"}, {"w_type": "GGML_Q4_K"},
            {"wN": 992}, {"wN": 1056}, {"wK": 4096}, {"wptr": None}, {"wptr": 0}, {"wptr": ALIGNED_PTR + 4},
            {"yptr": None}, {"yptr": OTHER_PTR + 32}, {"int8_enabled": False}, {"on_override": False},
            {"meta": {"had_block": 64, "had_k_off": 0, "had_k_global": 2048}},
        ]
        for kw in cases:
            self.assertFalse(S.xb_prefill_ok(**kw), kw)

    def test_xb_rotation_ok_and_pair_same_boundaries(self):
        base = {"had_block": 128, "had_k_off": 0, "had_k_global": 4096}
        self.assertTrue(S.rot_ok(base, 2048))
        self.assertFalse(S.rot_ok(dict(base, had_block=256), 2048))
        self.assertFalse(S.rot_ok(dict(base, had_k_off=-128), 2048))
        self.assertTrue(S.rot_ok(dict(base, had_k_off=128), 2048))
        self.assertFalse(S.rot_ok(dict(base, had_k_off=192), 2048))  # 128-element (sign-index) multiple required
        # kg falls back to k when had_k_global <= 0.
        self.assertTrue(S.rot_ok({"had_block": 128, "had_k_off": 0, "had_k_global": 0}, 2048))
        self.assertTrue(S.rot_ok({"had_block": 128, "had_k_off": 0, "had_k_global": -64}, 4096))
        # kg % 64 == 0 required.
        self.assertFalse(S.rot_ok(dict(base, had_k_global=4100), 2048))
        # Exact had_k_off + k <= kg boundary: kg=4224 (multiple of 64), off=2176 (multiple of 128), k=2048.
        exact = {"had_block": 128, "had_k_off": 2176, "had_k_global": 4224}
        self.assertEqual(2176 + 2048, 4224)
        self.assertTrue(S.rot_ok(exact, 2048))
        self.assertFalse(S.rot_ok(dict(exact, had_k_off=2304), 2048))  # 4352 > 4224

        ma = {"had_seed": 7, "had_block": 128, "had_k_off": 128, "had_k_global": 4096}
        mb = dict(ma)
        self.assertTrue(S.rot_same(ma, mb))
        for key, val in (("had_seed", 8), ("had_block", 64), ("had_k_off", 256), ("had_k_global", 2048)):
            self.assertFalse(S.rot_same(ma, dict(mb, **{key: val})), key)

    def test_qsa_qkv_all_three_and_pair_rotation_selector(self):
        # With default kv_dim_loc=256, wk/wv have N=256 (<512) so shape_ok rejects them; selector is False.
        self.assertFalse(eval_ast(S.qsa_qkv_cond_ast, call_site_env(M=256)))
        env = call_site_env(M=256, kv_dim_loc=1024, prefill_mb_cap=1024)
        self.assertTrue(eval_ast(S.qsa_qkv_cond_ast, env), "expected QSA qkv selector True for q_dim=2048 kv_dim=1024")
        # kv_only=True bypasses XB QKV entirely.
        self.assertFalse(eval_ast(S.qsa_qkv_cond_ast, call_site_env(M=256, kv_dim_loc=1024, kv_only=True)))
        # M=191 fails wq's N>=4096 min_rows=192 even with kv_dim fixed.
        self.assertFalse(eval_ast(S.qsa_qkv_cond_ast, call_site_env(M=191, kv_dim_loc=1024)))
        # Rotation mismatch between wq/wk/wv disables the shared-rows XB path via the live xb_rotation_same AST.
        e = call_site_env(M=256, kv_dim_loc=1024)
        self.assertTrue(eval_ast(S.qsa_qkv_cond_ast, e))
        wv = e["lw"]["wv"]
        bad_meta = {"had_seed": 99, "had_block": 128, "had_k_off": 0, "had_k_global": 2048}
        e2 = call_site_env(M=256, kv_dim_loc=1024, metas={wv["ptr"]: bad_meta})
        self.assertFalse(eval_ast(S.qsa_qkv_cond_ast, e2))
        # Non-multiple-of-128 or misaligned k_off on one weight also breaks its own xb_rotation_ok.
        bad_rot = {"had_seed": 42, "had_block": 128, "had_k_off": 64, "had_k_global": 2048}
        e3 = call_site_env(M=256, kv_dim_loc=1024, metas={e["lw"]["wk"]["ptr"]: bad_rot})
        self.assertFalse(eval_ast(S.qsa_qkv_cond_ast, e3))

    def test_qsa_out_selector_ast(self):
        # Live qwen4_graph.hpp:8337-8340 if-init ternary condition extracted into S.qsa_out_cond_ast.
        base = dict(prefill_mb_cap=1024)
        self.assertTrue(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=256)))
        self.assertTrue(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=1024)))
        self.assertFalse(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=255)))  # N=cfg.n_embd=2048 -> min_rows 256
        # min_rows=192 when N=cfg.n_embd=4096: M=191 fails, 192/193 pass.
        for m, exp in ((191, False), (192, True), (193, True)):
            self.assertEqual(bool(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=m, n_embd=4096))), exp, m)
        # prefill_mb_cap ceiling: M=1025 fails at cap=1024, passes at cap=2048.
        self.assertFalse(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=1025)))
        self.assertTrue(eval_ast(S.qsa_out_cond_ast, call_site_env({"prefill_mb_cap": 2048}, M=1025)))

        # Live conjuncts: fuse_qsa_gate_fwht flag (and its underlying type/had_block/mod-128 definition).
        self.assertFalse(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=256, fuse_qsa_gate_fwht=False)))
        self.assertFalse(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=256, cfg_had_block=64)))
        self.assertFalse(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=256, q_dim_loc=2048 + 64)))
        # Pointer alignment on rk.d_attn, rk.d_qgate, and selected output pointer (partial_override ?: rk.d_partial).
        for key in ("d_attn", "d_qgate"):
            e_bad = call_site_env(base, M=256)
            e_bad["rk"][key] += 4
            self.assertFalse(eval_ast(S.qsa_out_cond_ast, e_bad), key)
        self.assertFalse(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=256, partial_override=OTHER_PTR + 4)))
        self.assertTrue(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=256, partial_override=OTHER_PTR)))
        # xb_prefill_ok inner gates: tree, wide, weight type and prefill switch.
        self.assertFalse(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=256, tree=True)))
        self.assertFalse(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=256, wide=True)))
        self.assertFalse(eval_ast(S.qsa_out_cond_ast, call_site_env(base, M=256, int8_enabled=False)))
        e_bf16 = call_site_env(base, M=256)
        e_bf16["lw"]["wo"]["type"] = "GGML_BF16"
        self.assertFalse(eval_ast(S.qsa_out_cond_ast, e_bf16))

    def test_fallback_chain_structure_in_live_graph(self):
        gn = S.graph_nopp
        # 1. QSA QKV: wide fast ops branch -> XB branch -> unbraced fallback else { launch_cur_projection x3 }.
        pos_qkv = gn.find("else if (const XbRows a = !kv_only &&")
        seg = gn[pos_qkv:pos_qkv + 2200]
        self.assertIn("? xb_rows(q, cfg.n_embd, M) : XbRows{}; a.x)", seg)
        after_qkv = seg[seg.index("? xb_rows(q, cfg.n_embd, M) : XbRows{}; a.x)"):]
        self.assertIn("} else {", after_qkv)
        self.assertGreaterEqual(after_qkv.count("launch_cur_projection("), 3)
        self.assertLess(after_qkv.index("} else {"), after_qkv.index("launch_cur_projection("))
        # XB body launches quant + 3 projections inside ScopedProfSink.
        xb_body_qkv = after_qkv[:after_qkv.index("} else {")]
        for frag in ("xb_quantize_cur(", "xb_project(q, lw.wq", "xb_project(q, lw.wk", "xb_project(q, lw.wv"):
            self.assertIn(frag, xb_body_qkv)

        # 2. QSA out: XB -> Q8P fused out -> fuse_qsa_gate_fwht FP32/DPAS incumbent -> wide gguf -> try_q8p/try_q5k -> launch_output_projection.
        pos_out = gn.find("if (const XbRows a = fuse_qsa_gate_fwht")
        end_out = gn.index("::b70::gdn_fused::StateWork load_gdn_work(", pos_out)  # stop at next method definition anchor
        seg_out = gn[pos_out:end_out]
        order_anchors = [
            "qwen4_xb::launch_gate_quant(",
            "q8p_fused_out_ok(",
            "qwen4_xb::launch_gate_quant_q8p(",
            "if (fuse_qsa_gate_fwht)",
            "launch_xebit4_mul_sigmoid_gate_fwht(",
            "xebit4_dpas_m8::launch(",
            "launch_xebit4_gemm(",
            "launch_output_projection(q, lw.wo,",
        ]
        idxs = [seg_out.index(a) for a in order_anchors]
        self.assertEqual(idxs, sorted(idxs), idxs)
        self.assertIn("try_q8p_prefill(", seg_out)
        self.assertIn("try_q5k_prefill(", seg_out)

        # 3. GDN qkvz: XB branch uses f16out when f16_ok else xb_project; fallback is launch_cur_projection.
        pos_gdn = gn.find("else if (const XbRows a = xb_prefill_ok(q, rk.tree_active, lw.wqkv_z")
        seg_gdn = gn[pos_gdn:pos_gdn + 1200]
        for frag in ("launch_gemm_f16out(", "qkvz_f16 = qkvz_h", "xb_project(", "} else", "launch_cur_projection("):
            self.assertIn(frag, seg_gdn)
        self.assertLess(seg_gdn.index("} else"), seg_gdn.index("launch_cur_projection("))

        # 4. GDN ssm_out: rows prepared only when xb_prefill_ok and xb_rows succeed; consumer checks gdn_out_rows.x,
        # else q8p rows, else out_rot / xe_gdn_out / generic try_q8p_prefill -> launch_output_projection.
        # Wide dispatch grew past the old character window. Bound the search
        # by the GDN function so a projection in a later function cannot match.
        # Skip the braced default argument before matching the function body.
        signature = gn.index("void run_gdn_block_rank(")
        args_end = matching_delim(gn, gn.index("(", signature), "(", ")")
        gdn = extract_block_after(gn[args_end:], ")")
        m_cons = re.search(r"if \(gdn_out_rows\.x\) \{\s*xb_project\(q, lw\.ssm_out", gdn)
        self.assertIsNotNone(m_cons)
        consumer = gdn[m_cons.start():]
        self.assertIn("else if (gdn_out_q8p.x)", consumer)
        fallback = consumer[consumer.index("else if (gdn_out_q8p.x)"):]
        self.assertRegex(fallback, r"else\s*\{\s*if\s*\(!try_q8p_prefill\(q, rk\.tree_active, lw\.ssm_out,[^;]+\)\)\s*"
                                  r"launch_output_projection\(q, lw\.ssm_out, rk\.d_gdn_norm, p_out,")

        # 5. Shexp plain gate/up: Q8P prefill plane -> XB -> launch_gemm_normed_xmx.
        pos_sgu = gn.find("else if (const XbRows a = xb_prefill_ok(q, rk.tree_active, lw.w_gate_shexp, rk.d_gate, 2 * sff")
        seg_sgu = gn[pos_sgu:pos_sgu + 900]
        self.assertIn("} else", seg_sgu)
        self.assertIn("launch_gemm_normed_xmx(", seg_sgu)
        self.assertLess(seg_sgu.index("} else"), seg_sgu.index("launch_gemm_normed_xmx("))

    def test_simulated_fallback_dispatch_side_effects(self):
        # Non-vacuous simulation: record which kernels a dispatcher launches for guard pass/fail cases.
        def simulate_qsa_qkv(*, M=256, prefill_mb_cap=1024, quality_mode="Balanced", kv_only=False,
                             in_order=True, verify=False, fail_xb_rows=False):
            env = call_site_env(dict(prefill_mb_cap=prefill_mb_cap, quality_mode=quality_mode,
                                     in_order=in_order, verify=verify),
                                M=M, kv_dim_loc=1024, kv_only=kv_only)
            launched = []
            if eval_ast(S.qsa_qkv_cond_ast, env):
                # xb_rows pool allocation: simulate misalignment failure via knob.
                if not fail_xb_rows:
                    launched += ["xb_quantize_cur", "xb_project_wq", "xb_project_wk", "xb_project_wv"]
                    return launched
            launched += ["launch_cur_projection_wq", "launch_cur_projection_wk", "launch_cur_projection_wv"]
            return launched

        good = simulate_qsa_qkv()
        self.assertEqual(good, ["xb_quantize_cur", "xb_project_wq", "xb_project_wk", "xb_project_wv"])
        for kw in (dict(quality_mode="Lossless"), dict(verify=True), dict(kv_only=True),
                   dict(in_order=False), dict(prefill_mb_cap=255), dict(fail_xb_rows=True)):
            bad = simulate_qsa_qkv(**kw)
            self.assertTrue(all("launch_cur_projection" in x for x in bad), (kw, bad))
            self.assertFalse(any("xb_" in x for x in bad))
        # Below min_rows M=191 -> wq's N=4096 min_rows=192 guard fails -> incumbent.
        self.assertTrue(all("launch_cur_projection" in x for x in simulate_qsa_qkv(M=191)))

    def test_gdn_out_rows_and_gdn_step_f16_selectors(self):
        # Live line 8995 guard: gdn_xe_fuse_prf && hv_local*S == v_dim_loc && z_stride % 16 == 0 && alignment
        # && xb_prefill_ok(ssm_out). Evaluate the extracted live condition AST.
        base = dict(prefill_mb_cap=1024)
        self.assertTrue(eval_ast(S.gdn_out_guard_ast, call_site_env(base, M=256)))
        self.assertFalse(eval_ast(S.gdn_out_guard_ast, call_site_env(base, M=255)))  # ssm_out N=2048 -> min_rows 256
        self.assertFalse(eval_ast(S.gdn_out_guard_ast, call_site_env(base, M=256, gdn_xe_fuse_prf=False)))
        self.assertFalse(eval_ast(S.gdn_out_guard_ast, call_site_env(base, M=256, hv_local=15)))  # 15*128 != 2048
        # z_stride % 16 == 0 gate and pointer-alignment gate evaluated through the live AST.
        self.assertTrue(eval_ast(S.gdn_out_guard_ast, call_site_env(base, M=256, z_stride=4096)))
        self.assertFalse(eval_ast(S.gdn_out_guard_ast, call_site_env(base, M=256, z_stride=4096 - 8)))
        e_unaligned = call_site_env(base, M=256)
        e_unaligned["z_ptr"] += 4  # z_f16 is None -> checks aligned_hc(z_ptr + z_off)
        self.assertFalse(eval_ast(S.gdn_out_guard_ast, e_unaligned))

        # gdn_step_f16_ok's out projection disjunction: xb_prefill_ok(...) || q8p_fused_out_ok(...).
        step_src = extract_block_after(S.graph, "bool gdn_step_f16_ok(")
        self.assertIn("xb_prefill_ok(q, rk.tree_active, lw.ssm_out", step_src)
        self.assertIn("q8p_fused_out_ok(", step_src)
        self.assertIn("quality_mode != QualityMode::Lossless && !::b70::verify_mode_on() && !wide", step_src)

    def test_gemm_cols_and_live_core_const_helper(self):
        for wn in (1, 8):
            cols = eval_ast(S.gemm_cols_ast, {"WN": wn})
            self.assertEqual(cols, 32 * wn)
            for n in (1024, 2048, 4096, 8192):
                self.assertEqual(n % cols, 0)
        c4 = S.core_consts(4, 1, 256)
        self.assertEqual((c4["MT"], c4["NT"], c4["WG"], c4["ROWS"], c4["CT"], c4["NB"]), (4, 2, 4, 128, 2, 3))


class TestMoeRouteGuardsSharingXbRows(unittest.TestCase):
    def test_graph_moe_route_threshold_boundaries(self):
        # Live graph line 9967: int64_t(M) * eff_top_k >= xw::kXbPfMinRoutes (3072).
        self.assertEqual(S.k_xb_pf_min_routes, 3072)
        for top_k in (8, 6, 4):
            # Find exact M where M*top_k crosses 3072.
            m_edge = 3072 // top_k
            for m in (m_edge - 1, m_edge, m_edge + 1, 0):
                cond = bool(eval_ast(S.moe_route_alloc_ast, {
                    "M": m, "int64_t": int, "xw::kXbPfMinRoutes": S.k_xb_pf_min_routes, "eff_top_k": top_k}))
                self.assertEqual(cond, m * top_k >= 3072, (m, top_k))
        # Top-8: M=383 gives 3064 routes (<3072 -> no xb_rows, XbRows{} null), M=384 gives 3072 -> allocates.
        for m, exp in ((0, False), (383, False), (384, True), (512, True)):
            self.assertEqual(bool(eval_ast(S.moe_route_alloc_ast, {
                "M": m, "int64_t": int, "xw::kXbPfMinRoutes": S.k_xb_pf_min_routes, "eff_top_k": 8})), exp)
        # Top-6: M=511 gives 3066 (<3072), M=512 gives 3072 (== threshold).
        for m, exp in ((511, False), (512, True)):
            self.assertEqual(bool(eval_ast(S.moe_route_alloc_ast, {
                "M": m, "int64_t": int, "xw::kXbPfMinRoutes": S.k_xb_pf_min_routes, "eff_top_k": 6})), exp)

    def test_xb_pf_ok_zero_rows_routes_and_overflow_bounds(self):
        self.assertEqual(S.k_xb_pf_rows, 32)
        common_ptrs = {k: ALIGNED_PTR for k in ("gate_up", "down", "x", "act", "slots", "out", "xq", "xs", "ids", "weights")}

        def early_reject(rows, top_k, in_order=True):
            a = dict(common_ptrs, rows=rows, top_k=top_k)
            env = {"q": QueueStub(in_order), "a": a, "int64_t": int,
                   "routes": int(eval_ast(S.pf_routes_ast, {"int64_t": int, "a": a})),
                   "kXbPfMinRoutes": S.k_xb_pf_min_routes, "INT32_MAX": (1 << 31) - 1}
            return bool(eval_ast(S.pf_early_if_ast, env))

        self.assertFalse(early_reject(384, 8))
        self.assertTrue(early_reject(383, 8))   # 3064 routes < 3072
        self.assertTrue(early_reject(511, 6))   # 3066 routes < 3072
        self.assertFalse(early_reject(512, 6))
        # Empty / negative rows or routes.
        for rows, top_k in ((0, 8), (-1, 8), (384, 0), (384, -1), (1024, -8)):
            self.assertTrue(early_reject(rows, top_k), (rows, top_k))
        for top_k in (9, 16):
            self.assertTrue(early_reject(512, top_k), top_k)  # top_k > 8 rejected
        self.assertTrue(early_reject(384, 8, in_order=False))
        # Overflow guard: routes * 2048 > INT32_MAX (max safe routes = 1,048,575).
        max_safe = ((1 << 31) - 1) // 2048
        self.assertEqual(max_safe, 1048575)
        # With top_k=8 routes is already 8*rows, so rows near 1M overflow; exact top_k=1 boundary tested below.
        self.assertTrue(early_reject(max_safe, 8))
        # Exact boundary with top_k=1 and rows around 1,048,575 (routes = rows).
        self.assertFalse(early_reject(1048575, 1))  # routes*2048 = 2,147,481,600 <= INT32_MAX -> early if False
        self.assertTrue(early_reject(1048576, 1))   # routes*2048 = 2,147,483,648 > INT32_MAX -> true (reject)
        # Graph-level M*top_k uses int64_t before multiply so huge M doesn't overflow int32.
        self.assertTrue(bool(eval_ast(S.moe_route_alloc_ast, {
            "M": 1 << 30, "int64_t": int, "xw::kXbPfMinRoutes": S.k_xb_pf_min_routes, "eff_top_k": 8})))
        # xb_pf_ok also enforces 64B alignment on the 8 wide pointers and 4B on ids/weights.
        src = extract_block_after(S.moe, "inline bool xb_pf_ok(")
        self.assertIn("& 63u", src)
        self.assertIn("& 3u", src)
        # launch_xb_pf_down rejects empty plans (max_tiles <= 0) and total_pairs mismatch.
        bad_plans = [
            {"m_tile": 32, "max_tiles": 0, "total_pairs": 3072},
            {"m_tile": 32, "max_tiles": -1, "total_pairs": 3072},
            {"m_tile": 32, "max_tiles": 96, "total_pairs": 0},
            {"m_tile": 16, "max_tiles": 96, "total_pairs": 3072},
        ]
        for plan in bad_plans:
            self.assertTrue(bool(eval_ast(S.pf_down_if_ast, {
                "plan": plan, "kXbPfRows": S.k_xb_pf_rows, "int64_t": int, "a": {"rows": 384, "top_k": 8}})))
        self.assertFalse(bool(eval_ast(S.pf_down_if_ast, {
            "plan": {"m_tile": 32, "max_tiles": 96, "total_pairs": 3072},
            "kXbPfRows": S.k_xb_pf_rows, "int64_t": int, "a": {"rows": 384, "top_k": 8}})))

    def test_graph_moe_prefill_gate_and_incumbent_fallback(self):
        gn = S.graph_nopp
        pos = gn.index("bool xb_pf_done = false;")
        seg = gn[pos:pos + 6000]
        for frag in ("quality_mode != QualityMode::Lossless", "!wide && !wide_mtp && !vmode && tp == 1",
                     "M <= prefill_mb_cap", "if (!xb_pf_done)", "launch_moe_ffn("):
            self.assertIn(frag, seg)
        # xb_pf_ok gates the fused launches; launch_xb_pf_gate_up itself throws on bad args.
        self.assertIn("if (xw::xb_pf_ok(q, args))", seg)
        self.assertLess(seg.index("if (xw::xb_pf_ok(q, args))"), seg.index("if (!xb_pf_done)"))
        self.assertLess(seg.index("if (!xb_pf_done)"), seg.index("launch_moe_ffn("))


class TestLpgCompileGuardsAndQualityExclusion(unittest.TestCase):
    def test_header_lpg_namespace_and_end_guard(self):
        raw = XB_PATH.read_text()
        spans = conditional_spans(strip_comments_keep_lines(raw))
        lpg_spans = [s for s in spans if s[4] == "ifndef" and s[5].split()[:1] == ["B70_XE_LPG"]]
        self.assertEqual(len(lpg_spans), 1)
        ns_pos = raw.index("namespace b70::qwen4_xb {")
        close_ns = raw.index("} // namespace b70::qwen4_xb")
        os_, oe, cs, ce, _, _ = lpg_spans[0]
        self.assertLess(os_, ns_pos)
        self.assertLess(close_ns, cs)
        self.assertLess(ce, len(raw))
        # Nothing after the LPG #endif except whitespace/comments.
        self.assertEqual(raw[ce:].strip(), "")

    def test_lpg_conditional_spans_exclude_else_and_elif_branches(self):
        # Synthetic: an XB call inside `#else` (or `#ifdef B70_XE_LPG` body) must FAIL in_lpg_ifndef,
        # whereas `#ifdef B70_XE_LPG ... #else` body and nested `#ifndef` inside unrelated `#else` pass.
        syn = (
            "#ifndef B70_XE_LPG\n"
            "int a = 1; // in_body\n"
            "#else\n"
            "int b = 2; // in_else\n"
            "#endif\n"
            "#ifdef B70_XE_LPG\n"
            "int c = 3; // in_ifdef_lpg\n"
            "#else\n"
            "int d = 4; // in_else_of_ifdef_lpg\n"
            "#endif\n"
            "#ifndef B70_XE_LPG\n"
            "#if SOME_OTHER\n"
            "int e = 5;\n"
            "#else\n"
            "int f = 6; // nested_else_still_lpg_guarded\n"
            "#endif\n"
            "#endif\n"
            "#ifdef B70_XE_LPG\n"
            "#ifndef B70_XE_LPG\n"
            "int g = 7; // contradictory_nested_not_non_lpg\n"
            "#endif\n"
            "#endif\n"
        )
        sspans = conditional_spans(syn)
        for marker, expected in (
                ("in_body", True), ("in_else", False),
                ("in_ifdef_lpg", False), ("in_else_of_ifdef_lpg", True),
                ("nested_else_still_lpg_guarded", True), ("contradictory_nested_not_non_lpg", False)):
            pos = syn.index(marker)
            self.assertEqual(in_lpg_non_lpg_guard(sspans, pos), expected, marker)

    def test_graph_lpg_include_and_all_call_sites_guarded(self):
        g = S.graph
        spans = conditional_spans(g)

        def in_lpg_ifndef(pos):
            return in_lpg_non_lpg_guard(spans, pos)

        inc = g.index('#include "qwen4_xb_prefill_fast.hpp"')
        self.assertTrue(in_lpg_ifndef(inc))
        # Non-LPG evaluation of enclosing #ifndef spans marks include as active only when B70_XE_LPG undefined.
        self.assertEqual(lpg_non_lpg_value("ifndef", "B70_XE_LPG"), True)
        self.assertEqual(lpg_non_lpg_value("ifdef", "B70_XE_LPG"), False)

        calls = [m.start() for m in re.finditer(r"\bxb_prefill_ok\s*\(", g)]
        self.assertGreaterEqual(len(calls), 9)  # 1 definition + >= 8 live call sites
        for pos in calls:
            self.assertTrue(in_lpg_ifndef(pos), f"Unguarded xb_prefill_ok at line {g.count(chr(10), 0, pos) + 1}")
        for pat in (r"\bqwen4_xb::", r"\bxb_rows\s*\("):
            for m in re.finditer(pat, g):
                self.assertTrue(in_lpg_ifndef(m.start()), f"Unguarded {pat} at line {g.count(chr(10), 0, m.start()) + 1}")

    def test_lpg_simulation_xb_prefill_not_defined(self):
        # Preprocessor simulation of the header with B70_XE_LPG defined removes the whole namespace.
        text = XB_PATH.read_text()
        spans = conditional_spans(text)
        lpg = [s for s in spans if s[4] == "ifndef" and s[5].split()[:1] == ["B70_XE_LPG"]][0]
        out = text[:lpg[0]] + text[lpg[2]:lpg[3]] + text[lpg[3]:]
        # Remove the directive line itself to inspect surviving tokens.
        lines = [ln for ln in out.splitlines() if not ln.strip().startswith(("#ifndef", "#endif"))]
        surviving = "\n".join(lines)
        self.assertNotIn("namespace b70::qwen4_xb {", surviving)
        self.assertNotIn("inline bool shape_ok(", surviving)
        # In non-LPG mode the body survives intact.
        lines_non_lpg = [ln for ln in text.splitlines() if not ln.strip().startswith(("#ifndef", "#endif"))]
        self.assertIn("inline bool shape_ok(", "\n".join(lines_non_lpg))

    def test_profiling_and_no_double_emit_in_xb_paths(self):
        # Every xb_project / xb_quantize_cur helper wraps its launch in prof_emit, and xb call sites
        # do not double-emit (project/quantize already emit internally, whereas launch_gate_quant is raw).
        self.assertIn("prof_emit(qwen4_xb::launch_quant(", extract_block_after(S.graph, "void xb_quantize_cur("))
        self.assertIn("prof_emit(qwen4_xb::launch_gemm(", extract_block_after(S.graph, "void xb_project("))
        self.assertIn("prof_emit(qwen4_xb::launch_gemm_f16out(", S.graph_nopp)
        self.assertIn("prof_emit(qwen4_xb::launch_shexp_gate_up(", S.graph_nopp)
        self.assertIn("prof_emit(qwen4_xb::launch_gate_quant(", S.graph_nopp)
        self.assertNotIn("prof_emit(xb_project(", S.graph_nopp)
        self.assertNotIn("prof_emit(xb_quantize_cur(", S.graph_nopp)


if __name__ == "__main__":
    unittest.main()
