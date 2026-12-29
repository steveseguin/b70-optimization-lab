#!/usr/bin/env python3
"""Offline Wave-26I Qwen4 prefill fusion dispatch-guard qualification (issue #606).

Pure Python, stdlib only: reads the live headers, extracts the actual guard
expressions, parses/evaluates them against boundary inputs, and checks the
source structure around env flags, fallback chains, shared-expert coupling,
Xe-LPG compilation guards, and profiling sinks.

Runs no compiler, no GPU commands, and never modifies any C++ file. This does
NOT replace the native Card-0 A/B and continuation gate listed in #606.
"""

import itertools
import math
import re
import struct
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = REPO_ROOT / "arcane/src/models/qwen4_graph.hpp"
FUSION_PATH = REPO_ROOT / "arcane/src/models/qwen4_prefill_fusion_fast.hpp"
HC_PATH = REPO_ROOT / "arcane/src/models/qwen4_hc_prefill_fast.hpp"
Q8P_PATH = REPO_ROOT / "arcane/src/models/qwen4_q8p_prefill_fast.hpp"
OPS_PATH = REPO_ROOT / "arcane/include/kernels/norm_hc/xe2_ops.hpp"
XEBIT4_PATH = REPO_ROOT / "arcane/include/kernels/quant/xe2_xebit4.hpp"
Q80P_DPAS_PATH = REPO_ROOT / "arcane/include/kernels/moe/xe2_q80p_shexp_dpas_m8.hpp"
DEVICE_PATH = REPO_ROOT / "arcane/include/runtime/device.hpp"
PROF_SINK_PATH = REPO_ROOT / "arcane/include/runtime/prof_sink.hpp"
PLATFORM_PATH = REPO_ROOT / "arcane/include/runtime/platform.hpp"


def strip_comments_keep_lines(text: str) -> str:
    """Blank // and /* */ comments while preserving character offsets and newlines."""
    out = []
    i = 0
    n = len(text)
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


def matching_delim(text: str, start: int, open_ch: str, close_ch: str) -> int:
    assert text[start] == open_ch, (start, text[start:start + 40])
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise AssertionError(f"Unbalanced {open_ch}{close_ch} starting at {start}")


def extract_after(text: str, needle: str, open_ch: str, close_ch: str, occurrence: int = 1) -> str:
    pos = -1
    for _ in range(occurrence):
        pos = text.find(needle, pos + 1)
        if pos < 0:
            raise AssertionError(f"Missing needle: {needle!r}")
    inside = needle.find(open_ch)
    p = (pos + inside) if inside >= 0 else text.find(open_ch, pos + len(needle))
    if p < 0:
        raise AssertionError(f"Missing {open_ch!r} for needle {needle!r}")
    q = matching_delim(text, p, open_ch, close_ch)
    return text[p + 1:q]


def extract_block_after(text: str, needle: str, occurrence: int = 1) -> str:
    pos = -1
    for _ in range(occurrence):
        pos = text.find(needle, pos + 1)
        if pos < 0:
            raise AssertionError(f"Missing block needle: {needle!r}")
    b = text.find("{", pos + len(needle))
    q = matching_delim(text, b, "{", "}")
    return text[b + 1:q]


def enclosing_blocks(text: str, pos: int) -> list[str]:
    """Return enclosing {...} blocks from innermost to outermost."""
    stack = []
    for i in range(pos):
        if text[i] == "{":
            stack.append(i)
        elif text[i] == "}":
            if stack:
                stack.pop()
    out = []
    for b in reversed(stack):
        q = matching_delim(text, b, "{", "}")
        if b < pos < q:
            out.append(text[b + 1:q])
    return out


def enclosing_block(text: str, pos: int) -> str:
    blocks = enclosing_blocks(text, pos)
    assert blocks
    return blocks[0]


_BRACE_RE = re.compile(r"[{}]")


def enclosing_block_span(text: str, pos: int) -> tuple[int, int]:
    """Interior (start, end) offsets of the innermost {...} block containing pos."""
    stack = []
    for m in _BRACE_RE.finditer(text, 0, pos):
        if m.group() == "{":
            stack.append(m.start())
        elif stack:
            stack.pop()
    assert stack, f"No enclosing brace block for offset {pos}"
    b = stack[-1]
    q = matching_delim(text, b, "{", "}")
    assert b < pos < q
    return b + 1, q


def has_scoped_sink_in_scope(text: str, span: tuple[int, int], pos: int, label: str) -> bool:
    """True iff a ScopedProfSink for label is declared in scope span before pos."""
    bs, be = span
    assert bs < pos < be
    for m in re.finditer(r"\bScopedProfSink\b", text[bs:pos]):
        sp = bs + m.start()
        if enclosing_block_span(text, sp) != (bs, be):
            continue  # inside a nested block that does not enclose pos
        stmt_end = text.find(";", sp)
        if label in text[sp:stmt_end]:
            return True
    return False


def extract_if_chain(text: str, start: int) -> tuple[list[dict], int]:
    """Extract branches and real end of an if / else-if / else chain starting at start ('if').

    Each branch dict has cond (None for final else), body, text, start, end. Brace and
    paren matching via matching_delim handles nested blocks and {} inside conditions.
    """
    assert text.startswith("if", start), text[start:start + 40]
    b_start = start
    cursor = start + 2
    branches = []
    while True:
        p_open = text.index("(", cursor)
        p_close = matching_delim(text, p_open, "(", ")")
        cond = text[p_open + 1:p_close]
        b_open = text.index("{", p_close + 1)
        b_close = matching_delim(text, b_open, "{", "}")
        end = b_close + 1
        branches.append({
            "cond": cond, "body": text[b_open + 1:b_close],
            "text": text[b_start:end], "start": b_start, "end": end,
        })
        m_else = re.compile(r"\s*else\b").match(text, end)
        if not m_else:
            return branches, end
        after_else = m_else.end()
        m_if = re.compile(r"\s*if\b").match(text, after_else)
        if m_if:
            b_start = m_else.start()
            cursor = m_if.end()
            continue
        m_brace = re.compile(r"\s*\{").match(text, after_else)
        assert m_brace, text[after_else:after_else + 40]
        b_open = m_brace.end() - 1
        b_close = matching_delim(text, b_open, "{", "}")
        end = b_close + 1
        branches.append({
            "cond": None, "body": text[b_open + 1:b_close],
            "text": text[b_start:end], "start": b_start, "end": end,
        })
        return branches, end


def conditional_spans(text: str) -> list[tuple[int, int, int, int, str, str]]:
    """Balanced preprocessor conditional spans: (open_s, open_e, close_s, close_e, kind, args)."""
    stack = []
    spans = []
    for m in re.finditer(r"(?m)^[ \t]*#[ \t]*([A-Za-z_]+)([^\n]*)", text):
        kind, args = m.group(1), m.group(2).strip()
        if kind in ("if", "ifdef", "ifndef"):
            stack.append((m.start(), m.end(), kind, args))
        elif kind == "endif":
            assert stack, f"Unmatched #endif at {m.start()}"
            o_s, o_e, o_kind, o_args = stack.pop()
            spans.append((o_s, o_e, m.start(), m.end(), o_kind, o_args))
    assert not stack, f"Unclosed preprocessor conditionals: {stack}"
    return spans


def lpg_branch_state(kind: str, args: str) -> bool | None:
    """Tri-state value of a preprocessor branch condition in a non-LPG (B70_XE_LPG undefined) build.

    True: definitely taken on non-LPG; False: never taken on non-LPG; None: unknown macro.
    """
    if kind == "ifndef":
        return True if args.split()[:1] == ["B70_XE_LPG"] else None
    if kind == "ifdef":
        return False if args.split()[:1] == ["B70_XE_LPG"] else None
    norm = norm_ws(args)
    while norm.startswith("(") and norm.endswith(")"):
        close = matching_delim(norm, 0, "(", ")")
        if close != len(norm) - 1:
            break
        norm = norm[1:-1]
    if norm in ("!defined(B70_XE_LPG)", "!definedB70_XE_LPG", "!B70_XE_LPG"):
        return True
    if norm in ("defined(B70_XE_LPG)", "definedB70_XE_LPG", "B70_XE_LPG"):
        return False
    return None


def split_top_level(text: str, sep: str = ",") -> list[str]:
    parts, depth, last = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[last:i].strip())
            last = i + 1
    tail = text[last:].strip()
    if tail:
        parts.append(tail)
    return parts


# ---------------------------------------------------------------------------
# Minimal C++ boolean/arithmetic expression parser -> AST -> Python evaluator.
# Used so the tests evaluate the *live* guard expressions from qwen4_graph.hpp
# rather than a hand-copied reimplementation that could drift silently.
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(
    r'\s*(?:(::[A-Za-z_][A-Za-z0-9_:]*|[A-Za-z_][A-Za-z0-9_:]*)'
    r'|(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[uUlLfF]*)'
    r'|("[^"]*")'
    r'|(&&|\|\||==|!=|<=|>=|\.\*|[(){}.,;?:+\-*/%!<>]))'
)


def tokenize_cpp_expr(expr: str) -> list[str]:
    tokens, pos = [], 0
    while pos < len(expr):
        m = TOKEN_RE.match(expr, pos)
        if not m:
            raise AssertionError(f"Cannot tokenize C++ expr at {expr[pos:]!r} (full: {expr!r})")
        tokens.append(m.group(1) or m.group(2) or m.group(3) or m.group(4))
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
            raise AssertionError(f"Expected {tok!r}, got {got!r} in {self.tokens}")

    def parse(self):
        node = self.parse_ternary()
        if self.peek() is not None:
            raise AssertionError(f"Trailing tokens {self.tokens[self.i:]} in {self.tokens}")
        return node

    def parse_ternary(self):
        cond = self.parse_or()
        if self.peek() == "?":
            self.next()
            a = self.parse_ternary()
            self.expect(":")
            b = self.parse_ternary()
            return ("ternary", cond, a, b)
        return cond

    def parse_or(self):
        node = self.parse_and()
        while self.peek() == "||":
            self.next()
            node = ("or", node, self.parse_and())
        return node

    def parse_and(self):
        node = self.parse_cmp()
        while self.peek() == "&&":
            self.next()
            node = ("and", node, self.parse_cmp())
        return node

    def parse_cmp(self):
        node = self.parse_add()
        while self.peek() in ("==", "!=", "<=", ">=", "<", ">"):
            op = self.next()
            node = ("cmp", op, node, self.parse_add())
        return node

    def parse_add(self):
        node = self.parse_mul()
        while self.peek() in ("+", "-"):
            op = self.next()
            node = ("bin", op, node, self.parse_mul())
        return node

    def parse_mul(self):
        node = self.parse_unary()
        while self.peek() in ("*", "/", "%"):
            op = self.next()
            node = ("bin", op, node, self.parse_unary())
        return node

    def parse_unary(self):
        if self.peek() in ("!", "-", "+"):
            op = self.next()
            return ("unary", op, self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self):
        node = self.parse_primary()
        while True:
            if self.peek() == ".":
                self.next()
                member = self.next()
                node = ("member", node, member)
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
                node = ("call", node, tuple(args))
            else:
                break
        return node

    def parse_primary(self):
        t = self.next()
        if t == "(":
            node = self.parse_ternary()
            self.expect(")")
            return node
        if t and t.startswith('"'):
            return ("str", t[1:-1])
        if t and re.match(r"^\d", t):
            return ("num", int(float(re.sub(r"[uUlLfF]+$", "", t))))
        if t and (t[0].isalpha() or t[0] == "_" or t.startswith("::")):
            return ("id", t)
        raise AssertionError(f"Unexpected token {t!r}")


def eval_ast(node, env: dict):
    kind = node[0]
    if kind == "num" or kind == "str":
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
        raise AssertionError(f"Unknown identifier {name!r} in guard evaluation")
    if kind == "member":
        obj = eval_ast(node[1], env)
        return obj[node[2]] if isinstance(obj, dict) else getattr(obj, node[2])
    if kind == "call":
        fn = eval_ast(node[1], env)
        args = [eval_ast(a, env) for a in node[2]]
        return fn(*args)
    if kind == "unary":
        v = eval_ast(node[2], env)
        return (not v) if node[1] == "!" else (-v if node[1] == "-" else v)
    if kind == "and":
        a = eval_ast(node[1], env)
        return bool(eval_ast(node[2], env)) if a else a
    if kind == "or":
        a = eval_ast(node[1], env)
        return a if a else bool(eval_ast(node[2], env))
    if kind == "ternary":
        return eval_ast(node[2], env) if eval_ast(node[1], env) else eval_ast(node[3], env)
    if kind == "bin":
        a, b = eval_ast(node[2], env), eval_ast(node[3], env)
        return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b,
                "%": lambda: a % b, "/": lambda: a // b}[node[1]]()
    if kind == "cmp":
        a, b = eval_ast(node[2], env), eval_ast(node[3], env)
        return {"==": lambda: a == b, "!=": lambda: a != b, "<": lambda: a < b,
                ">": lambda: a > b, "<=": lambda: a <= b, ">=": lambda: a >= b}[node[1]]()
    raise AssertionError(f"Bad AST node {node}")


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


def parse_const_ints(source: str, type_name: str) -> dict[str, int]:
    matches = list(re.finditer(rf"\bconstexpr\s+{re.escape(type_name)}\s+([^;]+);", source))
    if not matches:
        raise AssertionError(f"Missing constexpr {type_name}")
    out = {}
    for m in matches:
        for item in split_top_level(m.group(1)):
            if "=" not in item:
                continue
            name, val = item.split("=", 1)
            val = val.strip()
            if re.fullmatch(r"0[xX][0-9a-fA-F]+|\d+", val):
                out[name.strip()] = int(val, 0)
    return out


class LiveGuards:
    """Extracted live guard expressions and constants from the two Qwen4 headers."""

    def __init__(self):
        self.raw_graph = GRAPH_PATH.read_text()
        self.raw_fusion = FUSION_PATH.read_text()
        self.graph = strip_comments_keep_lines(self.raw_graph)
        self.fusion = strip_comments_keep_lines(self.raw_fusion)

        pf_consts = parse_const_ints(self.raw_fusion, "int")
        self.k = pf_consts

        pf_struct_fields = re.search(r"struct\s+PrefillFuse\s*\{\s*bool\s+([^;}]+);?\s*\}", self.graph).group(1)
        self.pf_fields = tuple(x.strip().rstrip(";").strip() for x in pf_struct_fields.split(","))

        pf_body = extract_block_after(self.graph, "static const PrefillFuse& prefill_fuse()")
        self.env_on_expr = re.search(r"const bool on = ([^;]+);", pf_body).group(1)
        self.env_dpas_expr = re.search(r"const bool dpas = ([^;]+);", pf_body).group(1)
        brace_init = extract_after(pf_body, "return PrefillFuse{", "{", "}") \
            if "return PrefillFuse{" in pf_body else extract_after(pf_body, "return PrefillFuse", "{", "}")
        self.pf_init_exprs = split_top_level(brace_init)
        assert len(self.pf_init_exprs) == len(self.pf_fields) == 4

        ok_body = extract_block_after(self.graph, "bool prefill_fuse_ok(")
        non_lpg_part = ok_body.split("#ifndef B70_XE_LPG", 1)[1].split("#else", 1)[0]
        lpg_part = ok_body.split("#else", 1)[1].split("#endif", 1)[0]
        self.ok_expr = re.search(r"return\s+(.+?);", non_lpg_part, re.S).group(1)
        self.ok_lpg_expr = re.search(r"return\s+(.+?);", lpg_part, re.S).group(1)
        self.ok_ast = CppExprParser(self.ok_expr).parse()

        self.pf_router_expr = self._statement_rhs("const bool pf_router =")
        self.pf_shexp_down_expr = self._statement_rhs("const bool pf_shexp_down =")
        self.pf_router_ast = CppExprParser(self.pf_router_expr).parse()
        self.pf_shexp_down_ast = CppExprParser(self.pf_shexp_down_expr).parse()

        self.ba_cond = extract_after(self.graph, "if (prefill_fuse().ba", "(", ")")
        self.conv_cond = extract_after(self.graph, "else if (prefill_fuse().conv1d", "(", ")")
        self.ba_ast = CppExprParser(self.ba_cond).parse()
        self.conv_ast = CppExprParser(self.conv_cond).parse()

        self.gate_expr = self._statement_rhs("const float* gate =")

    def _statement_rhs(self, prefix: str) -> str:
        pos = self.graph.find(prefix)
        assert pos >= 0, prefix
        start = pos + len(prefix)
        depth = 0
        for i in range(start, len(self.graph)):
            ch = self.graph[i]
            if ch in "({[":
                depth += 1
            elif ch in ")}]":
                depth -= 1
            elif ch == ";" and depth == 0:
                return self.graph[start:i].strip()
        raise AssertionError(prefix)

    def eval_prefill_fuse(self, env_vars: dict[str, str]) -> dict[str, bool]:
        base = {"env_flag": lambda name, default: c_env_flag(env_vars, name, default)}
        on = eval_ast(CppExprParser(self.env_on_expr).parse(), base)
        base["on"] = on
        dpas = eval_ast(CppExprParser(self.env_dpas_expr).parse(), base)
        base["dpas"] = dpas
        return {field: bool(eval_ast(CppExprParser(expr).parse(), base))
                for field, expr in zip(self.pf_fields, self.pf_init_exprs)}

    def base_env(self, M: int = 512, *, quality_mode="Balanced", tp: int = 1,
                 wide: bool = False, wide_mtp: bool = False, tree: bool = False,
                 in_order: bool = True, verify: bool = False,
                 prefill_mb_cap: int = 4096, eff_top_k: int = 8,
                 in_stride: int = 8192, conv_dim_loc: int = 8192,
                 env_vars: dict[str, str] | None = None) -> dict:
        p = 0x100000  # 64-byte aligned base pointer value
        env_vars = env_vars or {}
        pf_flags = self.eval_prefill_fuse(env_vars)

        def prefill_fuse_ok(q, tree_arg, m_arg, wide_arg):
            sub = dict(env)
            sub.update({"q": q, "tree": tree_arg, "M": m_arg, "wide": wide_arg})
            return bool(eval_ast(self.ok_ast, sub))

        rk = {
            "tree_active": tree,
            "d_cur": p,
            "d_qkvz": p,
            "d_router_logits": p,
            "d_exp_ids": p,
            "d_exp_wts": p,
            "d_act": p,
            "d_shexp_out": p,
        }
        w = lambda n, k, t, rep=True: {"type": t, "N": n, "K": k, "ptr": p, "dense_dpas_repacked": not rep}
        lw = {
            "has_shexp": True,
            "fused_ba": True,
            "fused_shexp_gu": True,
            "ssm_dt_bias": p,
            "ssm_a": p,
            "ssm_conv1d": p,
            "w_ba": w(64, 2048, "GGML_Q8_0_P"),
            "w_router": w(256, 2048, "GGML_BF16"),
            "w_gate_inp_shexp": p,
            "w_gate_shexp": w(1024, 2048, "GGML_BF16"),
            "w_down_shexp": w(2048, 512, "GGML_XEBIT4"),
        }
        cfg = {
            "n_embd": 2048,
            "expert_count": 256,
            "expert_used_count": 8,
        }
        env = {
            "quality_mode": quality_mode,
            "QualityMode::Lossless": "Lossless",
            "tp": tp,
            "wide": wide,
            "wide_mtp": wide_mtp,
            "M": M,
            "Md": M,
            "tree": tree,
            "prefill_mb_cap": prefill_mb_cap,
            "eff_top_k": eff_top_k,
            "q": QueueStub(in_order),
            "prefill_fuse": lambda: pf_flags,
            "prefill_fuse_ok": prefill_fuse_ok,
            "b70::verify_mode_on": lambda: verify,
            "::b70::verify_mode_on": lambda: verify,
            "verify_mode_on": lambda: verify,
            "qwen4_pf::kMinRows": self.k["kMinRows"],
            "qwen4_pf::kRouterMinRows": self.k["kRouterMinRows"],
            "qwen4_pf::kE": self.k["kE"],
            "qwen4_pf::kExperts": self.k["kExperts"],
            "qwen4_pf::kHeads": self.k["kHeads"],
            "qwen4_pf::kSff": self.k["kSff"],
            "aligned_hc": lambda ptr: ptr is not None and ptr != 0 and (ptr & 63) == 0,
            "GGML_Q8_0_P": "GGML_Q8_0_P",
            "GGML_BF16": "GGML_BF16",
            "GGML_XEBIT4": "GGML_XEBIT4",
            "GGML_Q5_K": "GGML_Q5_K",
            "nullptr": None,
            "true": True,
            "false": False,
            "lw": lw,
            "rk": rk,
            "cfg": cfg,
            "S": 128,
            "conv_ring": False,
            "in_stride": in_stride,
            "conv_dim_loc": conv_dim_loc,
            "hk_local": 16,
            "hv_local": 32,
            "cur_plane": None,
            "p_out": p,
            "q_buf": p,
            "k_buf": p,
            "v_buf": p,
        }
        env["pf_router"] = bool(eval_ast(self.pf_router_ast, env))
        return env

    def eval_ok(self, **kw) -> bool:
        env = self.base_env(**kw)
        return bool(eval_ast(self.ok_ast, env))

    def eval_pf_router(self, *, flags=None, env_vars=None, **kw) -> bool:
        env = self.base_env(env_vars=env_vars, **kw)
        if flags is not None:
            env["prefill_fuse"] = lambda: flags
        env["pf_router"] = bool(eval_ast(self.pf_router_ast, env))
        return env["pf_router"]

    def eval_pf_shexp_down(self, *, flags=None, env_vars=None, **kw) -> bool:
        env = self.base_env(env_vars=env_vars, **kw)
        if flags is not None:
            env["prefill_fuse"] = lambda: flags
        env["pf_router"] = bool(eval_ast(self.pf_router_ast, env))
        return bool(eval_ast(self.pf_shexp_down_ast, env))

    def eval_ba(self, *, flags=None, env_vars=None, **kw) -> bool:
        env = self.base_env(env_vars=env_vars, **kw)
        if flags is not None:
            env["prefill_fuse"] = lambda: flags
        return bool(eval_ast(self.ba_ast, env))

    def eval_conv(self, *, flags=None, env_vars=None, **kw) -> bool:
        env = self.base_env(env_vars=env_vars, **kw)
        if flags is not None:
            env["prefill_fuse"] = lambda: flags
        return bool(eval_ast(self.conv_ast, env))


GUARDS = LiveGuards()


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", "", s)


class TestEnvFlagsAndGlobalDefaults(unittest.TestCase):
    def test_env_flag_implementation_matches_simulation(self):
        plat = strip_comments_keep_lines(PLATFORM_PATH.read_text())
        body = extract_block_after(plat, "inline bool env_flag(const char* name, bool default_val = false)")
        self.assertIn("if (!v || !*v) return default_val;", body)
        self.assertIn("return std::atoi(v) != 0;", body)
        for raw, expected in [(None, True), ("", True), ("0", False), ("1", True), ("2", True),
                              ("-1", True), ("false", False), ("true", False)]:
            env = {} if raw is None else {"X": raw}
            self.assertEqual(c_env_flag(env, "X", True), expected, msg=f"raw={raw!r}")

    def test_struct_field_order_matches_initializer_positions(self):
        self.assertEqual(GUARDS.pf_fields, ("conv1d", "router", "ba", "shexp"))
        self.assertEqual(len(GUARDS.pf_init_exprs), 4)
        for field, expr in zip(GUARDS.pf_fields, GUARDS.pf_init_exprs):
            flag = {"conv1d": "B70_QWEN4_PF_CONV1D", "router": "B70_QWEN4_PF_ROUTER",
                    "ba": "B70_QWEN4_PF_BA", "shexp": "B70_QWEN4_PF_SHEXP"}[field]
            self.assertIn(f'"{flag}"', expr)

    def test_all_default_on_and_per_fusion_defaults(self):
        self.assertEqual(GUARDS.eval_prefill_fuse({}),
                         {"conv1d": True, "router": True, "ba": True, "shexp": True})
        # Per-fusion flags unset inherit global default; explicit per-fusion flags override it.
        for global_val in (None, "0", "1"):
            for name in ("B70_QWEN4_PF_CONV1D", "B70_QWEN4_PF_ROUTER", "B70_QWEN4_PF_BA", "B70_QWEN4_PF_SHEXP"):
                for per_val in (None, "0", "1"):
                    env = {}
                    if global_val is not None:
                        env["B70_QWEN4_PREFILL_FUSE_FAST"] = global_val
                    if per_val is not None:
                        env[name] = per_val
                    got = GUARDS.eval_prefill_fuse(env)
                    global_on = (global_val != "0")
                    expected = {k: global_on for k in GUARDS.pf_fields}
                    field = {"B70_QWEN4_PF_CONV1D": "conv1d", "B70_QWEN4_PF_ROUTER": "router",
                             "B70_QWEN4_PF_BA": "ba", "B70_QWEN4_PF_SHEXP": "shexp"}[name]
                    expected[field] = global_on if per_val is None else per_val == "1"
                    self.assertEqual(got, expected, msg=f"env={env}")

    def test_global_zero_is_default_not_absolute_and(self):
        # Document and pin exact source semantics: global=0 leaves unset per-fusion flags off,
        # but an explicit per-fusion =1 opts that fusion back in (conv1d/ba directly; router+dpas for router).
        env = {"B70_QWEN4_PREFILL_FUSE_FAST": "0", "B70_QWEN4_PF_CONV1D": "1"}
        got = GUARDS.eval_prefill_fuse(env)
        self.assertTrue(got["conv1d"])
        self.assertFalse(got["router"] or got["ba"] or got["shexp"])
        # Even with global=0 and all _PF_*=1, DPAS flags still gate router/ba/shexp, and
        # pf_shexp_down additionally requires pf_router (tested below).

    def test_dpas_env_gates_router_ba_shexp_but_not_conv1d(self):
        for xmx_prefill, esimd_xmx in itertools.product(("0", "1"), repeat=2):
            env = {"B70_XMX_PREFILL": xmx_prefill, "B70_ESIMD_XMX": esimd_xmx,
                   "B70_QWEN4_PF_ROUTER": "1", "B70_QWEN4_PF_BA": "1",
                   "B70_QWEN4_PF_SHEXP": "1", "B70_QWEN4_PF_CONV1D": "1"}
            got = GUARDS.eval_prefill_fuse(env)
            dpas = xmx_prefill == "1" and esimd_xmx == "1"
            self.assertEqual(got["conv1d"], True)
            self.assertEqual(got["router"], dpas)
            self.assertEqual(got["ba"], dpas)
            self.assertEqual(got["shexp"], dpas)

    def test_prefill_fuse_cached_static_once_per_process(self):
        body = extract_block_after(GUARDS.graph, "static const PrefillFuse& prefill_fuse()")
        self.assertIn("static const PrefillFuse f = []", body)
        self.assertIn("return f;", body)
        # Live env mutation after first call cannot change the returned struct in C++;
        # A/B arms therefore must be separate processes with env set before startup.


class TestGlobalDispatchBoundaryGuards(unittest.TestCase):
    def test_prefill_fuse_ok_required_clauses(self):
        norm = norm_ws(GUARDS.ok_expr)
        for clause in (
            "quality_mode!=QualityMode::Lossless",
            "tp==1",
            "!wide",
            "!tree",
            "q.is_in_order()",
            "!::b70::verify_mode_on()",
            "M>=qwen4_pf::kMinRows",
            "M<=prefill_mb_cap",
        ):
            self.assertIn(clause, norm, msg=f"Missing guard clause {clause} in {GUARDS.ok_expr}")
        self.assertEqual(GUARDS.ok_lpg_expr.strip(), "false")

    def test_xe_lpg_returns_false_and_all_sites_non_lpg(self):
        lpg_val = eval_ast(CppExprParser(GUARDS.ok_lpg_expr).parse(), GUARDS.base_env())
        self.assertFalse(lpg_val)

        for name, clean_text in (("graph", GUARDS.graph), ("fusion", GUARDS.fusion)):
            # Comment-stripped, line-preserving text; handles #ifndef/#ifdef/#if defined(...)/
            # #if !defined(...) and #elif with exact non-LPG branch tracking.
            stack = []  # (parent_non_lpg, later_branch_still_possible_on_non_lpg)
            cur_non_lpg = True
            lines = clean_text.splitlines()
            for lineno, line in enumerate(lines, 1):
                s = line.strip()
                m_dir = re.match(r"#\s*(ifndef|ifdef|elif|if|else|endif)\b\s*(.*)$", s)
                if m_dir:
                    kind, args = m_dir.group(1), m_dir.group(2)
                    if kind in ("if", "ifdef", "ifndef"):
                        st = lpg_branch_state(kind, args)
                        if st is True:
                            stack.append((cur_non_lpg, False))
                        elif st is False:
                            stack.append((cur_non_lpg, True))
                            cur_non_lpg = False
                        else:
                            stack.append((cur_non_lpg, True))
                    elif kind == "elif":
                        self.assertTrue(stack, f"Unmatched #elif in {name}:{lineno}")
                        par, later = stack[-1]
                        if not later:
                            cur_non_lpg = False
                        else:
                            st = lpg_branch_state("if", args)
                            if st is False:
                                cur_non_lpg = False
                            elif st is True:
                                cur_non_lpg = par
                                later = False
                            else:
                                cur_non_lpg = par
                        stack[-1] = (par, later)
                    elif kind == "else":
                        self.assertTrue(stack, f"Unmatched #else in {name}:{lineno}")
                        par, later = stack[-1]
                        cur_non_lpg = par and later
                        stack[-1] = (par, False)
                    elif kind == "endif":
                        self.assertTrue(stack, f"Unmatched #endif in {name}:{lineno}")
                        par, _ = stack.pop()
                        cur_non_lpg = par
                if "qwen4_pf::" in line:
                    self.assertTrue(cur_non_lpg, f"{name}: qwen4_pf:: on LPG-compilable line {lineno}: {line}")
            self.assertFalse(stack, f"{name}: unbalanced preprocessor stack {stack}")

        # The qwen4_pf namespace in the kernel header is inside a balanced #ifndef B70_XE_LPG ... #endif.
        fusion = GUARDS.fusion
        ns_pos = fusion.index("namespace b70::qwen4_pf")
        ns_open = fusion.index("{", ns_pos)
        ns_close = matching_delim(fusion, ns_open, "{", "}")
        wrappers = [
            sp for sp in conditional_spans(fusion)
            if sp[4] == "ifndef" and sp[5].split()[:1] == ["B70_XE_LPG"]
            and sp[1] <= ns_pos and ns_close < sp[2]
        ]
        self.assertTrue(wrappers, "namespace b70::qwen4_pf is not enclosed by #ifndef B70_XE_LPG ... #endif")
        # Innermost enclosing #ifndef B70_XE_LPG ends after the namespace's closing brace.
        innermost = max(wrappers, key=lambda sp: sp[1])
        self.assertLess(innermost[1], ns_pos)
        self.assertLess(ns_close, innermost[2])

    def test_exhaustive_global_exclusion_matrix(self):
        # Every non-Lossless quality mode allowed; Lossless excluded for all M and all flags on.
        base_m = 512
        self.assertTrue(GUARDS.eval_ok(M=base_m, quality_mode="Balanced"))
        self.assertTrue(GUARDS.eval_ok(M=base_m, quality_mode="Speed"))
        for quality_mode, tp, wide, tree, in_order, verify in itertools.product(
            ("Balanced", "Speed", "Lossless"), (1, 2, 4), (False, True), (False, True),
            (False, True), (False, True)
        ):
            expected = (quality_mode != "Lossless" and tp == 1 and not wide and not tree
                        and in_order and not verify)
            got = GUARDS.eval_ok(M=base_m, quality_mode=quality_mode, tp=tp, wide=wide,
                                 tree=tree, in_order=in_order, verify=verify)
            self.assertEqual(got, expected, msg=(quality_mode, tp, wide, tree, in_order, verify))
            # Same exclusions must hold across all four fusion-specific guards.
            self.assertEqual(GUARDS.eval_ba(M=base_m, quality_mode=quality_mode, tp=tp, wide=wide,
                                            tree=tree, in_order=in_order, verify=verify), expected)
            self.assertEqual(GUARDS.eval_conv(M=base_m, quality_mode=quality_mode, tp=tp, wide=wide,
                                              tree=tree, in_order=in_order, verify=verify), expected)
            self.assertEqual(GUARDS.eval_pf_router(M=base_m, quality_mode=quality_mode, tp=tp,
                                                   wide=wide, tree=tree, in_order=in_order,
                                                   verify=verify), expected)
            self.assertEqual(GUARDS.eval_pf_shexp_down(M=base_m, quality_mode=quality_mode, tp=tp,
                                                       wide=wide, tree=tree, in_order=in_order,
                                                       verify=verify), expected)

    def test_router_and_shexp_down_also_exclude_wide_mtp(self):
        # pf_router passes `wide || wide_mtp` into prefill_fuse_ok.
        self.assertIn("wide||wide_mtp", norm_ws(GUARDS.pf_router_expr))
        self.assertTrue(GUARDS.eval_pf_router(wide=False, wide_mtp=False))
        self.assertFalse(GUARDS.eval_pf_router(wide=False, wide_mtp=True))
        self.assertFalse(GUARDS.eval_pf_shexp_down(wide=False, wide_mtp=True))
        self.assertFalse(GUARDS.eval_pf_router(wide=True, wide_mtp=False))

    def test_m_row_and_cap_boundaries_all_fusions(self):
        cap = 4096
        rows = [0, 1, 32, 63, 64, 65, 71, 72, 73, 255, 256, 257, 383, 384, 385,
                511, 512, 513, 1023, 1024, 1025, cap - 1, cap, cap + 1]
        for m in rows:
            with self.subTest(M=m):
                in_window = GUARDS.k["kMinRows"] <= m <= cap
                self.assertEqual(GUARDS.eval_ba(M=m, prefill_mb_cap=cap), in_window)
                self.assertEqual(GUARDS.eval_conv(M=m, prefill_mb_cap=cap), in_window)
                router_ok = in_window and m >= GUARDS.k["kRouterMinRows"]
                self.assertEqual(GUARDS.eval_pf_router(M=m, prefill_mb_cap=cap), router_ok)
                self.assertEqual(GUARDS.eval_pf_shexp_down(M=m, prefill_mb_cap=cap), router_ok)

    def test_constants_and_alignment_agree(self):
        self.assertEqual(GUARDS.k["kMinRows"], 64)
        self.assertEqual(GUARDS.k["kE"], 2048)
        self.assertEqual(GUARDS.k["kExperts"], 256)
        self.assertEqual(GUARDS.k["kHeads"], 32)
        self.assertEqual(GUARDS.k["kSff"], 512)
        self.assertIn("es::alignment<64>", GUARDS.raw_fusion)
        aligned_body = extract_block_after(GUARDS.graph, "static bool aligned_hc(const void* p)")
        self.assertIn("p &&", aligned_body)
        self.assertIn("& 63u", aligned_body)
        self.assertIn("== 0", aligned_body)

    def test_env_flags_compose_with_guard_and_dpas(self):
        for on, conv_f, rtr_f, ba_f, sh_f in itertools.product(("0", "1"), repeat=5):
            env = {"B70_QWEN4_PREFILL_FUSE_FAST": on, "B70_QWEN4_PF_CONV1D": conv_f,
                   "B70_QWEN4_PF_ROUTER": rtr_f, "B70_QWEN4_PF_BA": ba_f, "B70_QWEN4_PF_SHEXP": sh_f}
            pf = GUARDS.eval_prefill_fuse(env)
            self.assertEqual(GUARDS.eval_ba(env_vars=env), pf["ba"])
            self.assertEqual(GUARDS.eval_conv(env_vars=env), pf["conv1d"])
            self.assertEqual(GUARDS.eval_pf_router(env_vars=env), pf["router"])
            self.assertEqual(GUARDS.eval_pf_shexp_down(env_vars=env), pf["router"] and pf["shexp"])


class TestBetaGAndConvShapeAlignmentGuards(unittest.TestCase):
    def test_beta_g_shape_type_alignment_matrix(self):
        base = dict(M=512)
        self.assertTrue(GUARDS.eval_ba(**base))
        mutations = [
            ("lw.fused_ba", False),
            ("hv_local", 16),
            ("cfg.n_embd", 1024),
            ("lw.w_ba.N", 128),
            ("lw.w_ba.K", 1024),
            ("lw.w_ba.dense_dpas_repacked", True),
            ("lw.w_ba.ptr", 0x100004),
            ("rk.d_cur", 0x100004),
            ("lw.ssm_dt_bias", 0),
            ("lw.ssm_a", 0),
        ]
        for path, bad_val in mutations:
            env = GUARDS.base_env(**base)
            if "." in path:
                target, key = path.rsplit(".", 1)
                obj = eval_path(env, target)
            else:
                obj, key = env, path
            old = obj[key]
            obj[key] = bad_val
            self.assertFalse(eval_ast(GUARDS.ba_ast, env), msg=f"{path}={bad_val} did not disable BA")
            obj[key] = old

        for wt in ("GGML_Q8_0_P", "GGML_BF16"):
            env = GUARDS.base_env()
            env["lw"]["w_ba"]["type"] = wt
            self.assertTrue(eval_ast(GUARDS.ba_ast, env), msg=wt)
        for wt in ("GGML_Q8_0", "GGML_XEBIT4", "GGML_Q5_K"):
            env = GUARDS.base_env()
            env["lw"]["w_ba"]["type"] = wt
            self.assertFalse(eval_ast(GUARDS.ba_ast, env), msg=wt)

    def test_beta_g_cur_plane_modes_and_launcher_tiles(self):
        env = GUARDS.base_env()
        env["cur_plane"] = 0x200000
        self.assertTrue(eval_ast(GUARDS.ba_ast, env))
        # BetaG launcher dispatches PLANE template from a.plane and Q8 from a.q8.
        self.assertIn("a.plane ? launch_beta_g_tiled<true, 2, 16>", GUARDS.fusion)
        self.assertIn("a.plane ? launch_beta_g_tiled<true, 1, 16>", GUARDS.fusion)
        self.assertIn("return a.q8 ? go(std::true_type{}) : go(std::false_type{});", GUARDS.fusion)
        self.assertIn("if (a.M > 256)", GUARDS.fusion)

    def test_conv_shape_stride_ring_and_alignment_matrix(self):
        self.assertTrue(GUARDS.eval_conv())
        self.assertTrue(GUARDS.eval_conv(M=64, in_stride=8192, conv_dim_loc=8192))
        for m in (63, 65, 71, 72, 73, 127, 129):
            self.assertEqual(GUARDS.eval_conv(M=m), m >= 64, msg=m)

        mutations = [
            ("S", 64),
            ("conv_ring", True),
            ("in_stride", 8191),          # not multiple of 16
            ("in_stride", 16),            # < conv_dim_loc
            ("conv_dim_loc", 8064),       # != (2*hk_local + hv_local)*S
            ("hk_local", 8),              # changes expected conv_dim_loc
            ("hv_local", 16),             # changes expected conv_dim_loc
            ("rk.d_qkvz", 0x100002),
            ("lw.ssm_conv1d", 0x100002),
            ("q_buf", 0x100002),
            ("k_buf", 0x100002),
            ("v_buf", 0x100002),
        ]
        for key, bad_val in mutations:
            env = GUARDS.base_env(M=128, in_stride=8192, conv_dim_loc=8192)
            env.update({"q_buf": 0x100000, "k_buf": 0x100000, "v_buf": 0x100000})
            if key in env:
                env[key] = bad_val
            else:
                target, attr = key.rsplit(".", 1)
                eval_path(env, target)[attr] = bad_val
            self.assertFalse(eval_ast(GUARDS.conv_ast, env), msg=f"{key}={bad_val} did not disable conv fusion")

    def test_beta_g_softplus_extremes_and_cur_planes(self):
        # #606: both supported weight types, both FP32 cur and FP16 plane producer modes, and
        # extreme finite preactivation / softplus values yielding finite results near reference.
        fn = norm_ws(GUARDS.fusion)
        for m in (64, 256, 257, 512):
            for wt in ("GGML_Q8_0_P", "GGML_BF16"):
                for plane_ptr in (None, 0x200000):
                    env = GUARDS.base_env(M=m)
                    env["lw"]["w_ba"]["type"] = wt
                    env["cur_plane"] = plane_ptr
                    self.assertTrue(eval_ast(GUARDS.ba_ast, env), msg=(m, wt, plane_ptr))

        # PLANE=true reads FP16 plane; PLANE=false reads FP32 cur and converts via to_half.
        for s in (
            "if constexpr (PLANE) a[i] = load_f16(plane, M, m0 + i / 2 * 8, k + i % 2 * 16);",
            "else a[i] = qwen4_hc::to_half<128>(load_f32(cur, M, m0 + i / 2 * 8, k + i % 2 * 16));",
            "return esx::lsc_load_2d<float, 16, 8, 1, false, false>(x, p, static_cast<unsigned>(M) - 1u, p, k, m);",
            "return esx::lsc_load_2d<hf, 16, 8, 1, false, false>(x, p, static_cast<unsigned>(M) - 1u, p, k, m);",
            "1.0f / (1.0f + es::exp(es::simd<float, 32>(-b)))",
            "es::exp(es::simd<float, 32>(-es::abs<float>(al)))",
            "const es::simd<float, 32> z = e / (2.0f + e), z2 = z * z;",
            "2.0f * z * (1.0f + z2 * (1.f / 3",
            "1.f / 11 + z2 * (1.f / 13))",
            "pos.merge(al, al > 0.0f);",
            "(pos + l) * es::block_load<float, 32>(ssm_a)",
        ):
            self.assertIn(norm_ws(s), fn, msg=s)

        # Bind qwen4_hc::to_half saturation clamp (kHalfMaxBits = 0x477fe000 = 65504.0f).
        hc_n = norm_ws(strip_comments_keep_lines(HC_PATH.read_text()))
        self.assertIn("kHalfMaxBits=0x477fe000u", hc_n)
        self.assertIn(norm_ws("(a > kHalfMaxBits) & (a <= 0x7f800000u)"), hc_n)

        def to_half_replica(v: float) -> float:
            if abs(v) > 65504.0 and math.isfinite(v):
                v = math.copysign(65504.0, v)
            return struct.unpack("e", struct.pack("e", v))[0]

        for v in (0.0, -0.0, 5.96e-8, -5.96e-8, 1e-4, -1e-4, 60000.0, -60000.0,
                  65504.0, -65504.0, 65505.0, -65505.0, 1e6, -1e6, 3.0e38, -3.0e38):
            h = to_half_replica(v)
            self.assertTrue(math.isfinite(h), msg=v)
            self.assertLessEqual(abs(h), 65504.0, msg=v)

        # Softplus series replica from the kernel (exp argument is always -|al| <= 0, never overflows).
        def kernel_softplus(a: float) -> float:
            e = math.exp(-abs(a))
            z = e / (2.0 + e)
            z2 = z * z
            l = 2.0 * z * (1.0 + z2 * (1.0 / 3 + z2 * (1.0 / 5 + z2 * (1.0 / 7 + z2 * (
                1.0 / 9 + z2 * (1.0 / 11 + z2 * (1.0 / 13)))))))
            pos = a if a > 0.0 else 0.0
            return pos + l

        for a in (-3.0e38, -65504.0, -1000.0, -100.0, -20.0, -10.0, -1.0, -0.5, -1e-3, -1e-7,
                  0.0, 1e-7, 1e-3, 0.5, 1.0, 10.0, 20.0, 100.0, 1000.0, 65504.0, 3.0e38):
            for dt in (-1.0, 0.0, 1.0):
                for ssm_a in (0.25, 1.0, 2.0):
                    al = a + dt
                    g = kernel_softplus(al) * ssm_a
                    ref = (max(al, 0.0) + math.log1p(math.exp(-abs(al)))) * ssm_a
                    self.assertTrue(math.isfinite(g), msg=(a, dt, ssm_a))
                    self.assertAlmostEqual(g, ref, delta=1e-6 * max(1.0, abs(ref)))

        for b in (-80.0, -20.0, -1.0, 0.0, 1.0, 20.0, 80.0):
            beta = 1.0 / (1.0 + math.exp(-b))
            # Saturates to 1.0 in float64 for large positive b; finite and in [0, 1] always.
            self.assertTrue(math.isfinite(beta) and 0.0 <= beta <= 1.0)
            if abs(b) <= 20.0:
                self.assertTrue(0.0 < beta < 1.0)


def eval_path(env: dict, dotted: str):
    cur = env
    for part in dotted.split("."):
        cur = cur[part]
    return cur


class TestRouterAndSharedExpertCoupling(unittest.TestCase):
    def test_router_shape_type_topk_and_alignment(self):
        self.assertTrue(GUARDS.eval_pf_router(M=384))
        self.assertFalse(GUARDS.eval_pf_router(M=383))
        bad_cases = [
            ("cfg.expert_count", 128),
            ("eff_top_k", 4),
            ("eff_top_k", 5),
            ("eff_top_k", 7),
            ("eff_top_k", 9),
            ("cfg.expert_used_count", 4),   # eff_top_k > expert_used_count
            ("lw.w_router.type", "GGML_Q8_0_P"),
            ("lw.w_router.dense_dpas_repacked", True),
            ("lw.w_router.N", 512),
            ("lw.w_router.K", 1024),
            ("lw.w_router.ptr", 0x100010),
            ("rk.d_cur", 0x100010),
            ("rk.d_router_logits", 0x100010),
        ]
        for key, val in bad_cases:
            env = GUARDS.base_env(M=384)
            parts = key.split(".")
            target = env
            for p in parts[:-1]:
                target = target[p]
            target[parts[-1]] = val
            self.assertFalse(eval_ast(GUARDS.pf_router_ast, env), msg=f"{key}={val}")

        for top_k in (6, 8):
            self.assertTrue(GUARDS.eval_pf_router(M=384, eff_top_k=top_k))

    def test_shexp_flag_combinations_four_way_matrix(self):
        on = True
        flags_all = {"conv1d": on, "router": on, "ba": on, "shexp": on}
        # 1. router on / down on (all compatible): pf_router and pf_shexp_down true, gate = w_gate_inp_shexp.
        flags = dict(flags_all, router=True, shexp=True)
        r = GUARDS.eval_pf_router(flags=flags)
        d = GUARDS.eval_pf_shexp_down(flags=flags)
        self.assertTrue(r and d)
        gate = self._eval_gate(r, d)
        self.assertIsNotNone(gate)

        # 2. router on / down off: router still fuses, gate is nullptr, down unfused.
        flags = dict(flags_all, router=True, shexp=False)
        r = GUARDS.eval_pf_router(flags=flags)
        d = GUARDS.eval_pf_shexp_down(flags=flags)
        self.assertTrue(r and not d)
        self.assertIsNone(self._eval_gate(r, d))

        # 3. router off / down flag on: pf_shexp_down structurally requires pf_router -> fallback both.
        flags = dict(flags_all, router=False, shexp=True)
        r = GUARDS.eval_pf_router(flags=flags)
        d = GUARDS.eval_pf_shexp_down(flags=flags)
        self.assertFalse(r or d)
        self.assertIsNone(self._eval_gate(r, d))

        # 4. both off.
        flags = dict(flags_all, router=False, shexp=False)
        self.assertFalse(GUARDS.eval_pf_router(flags=flags))
        self.assertFalse(GUARDS.eval_pf_shexp_down(flags=flags))

    def _eval_gate(self, pf_router: bool, pf_shexp_down: bool):
        env = GUARDS.base_env()
        env["pf_router"] = pf_router
        env["pf_shexp_down"] = pf_shexp_down
        return eval_ast(CppExprParser(GUARDS.gate_expr).parse(), env)

    def test_has_shexp_and_shape_alignment_coupling(self):
        env = GUARDS.base_env()
        env["lw"]["has_shexp"] = False
        self.assertTrue(eval_ast(GUARDS.pf_router_ast, env))
        self.assertFalse(eval_ast(GUARDS.pf_shexp_down_ast, env))

        mutations = [
            ("w_gate_inp_shexp", 0),                # null -> aligned_hc false
            ("w_gate_inp_shexp", 0x100020),         # unaligned
            ("w_down_shexp.dense_dpas_repacked", True),
            ("w_down_shexp.N", 1024),
            ("w_down_shexp.K", 256),
            ("w_gate_shexp.N", 512),                # fused_shexp_gu true needs 1024
            ("w_down_shexp.ptr", 0x100020),
            ("d_act", 0x100020),
            ("p_out", 0x100020),
        ]
        for key, val in mutations:
            env = GUARDS.base_env()
            env["p_out"] = 0x100000
            if "." in key:
                obj_name, attr = key.split(".", 1)
                env["lw"][obj_name][attr] = val
            elif key in env["rk"]:
                env["rk"][key] = val
            elif key == "p_out":
                env["p_out"] = val
            else:
                env["lw"][key] = val
            self.assertFalse(eval_ast(GUARDS.pf_shexp_down_ast, env), msg=f"{key}={val}")

        # Non-fused gate_up needs w_gate_shexp.N == kSff; fused needs 2*kSff.
        env = GUARDS.base_env()
        env["lw"]["fused_shexp_gu"] = False
        env["lw"]["w_gate_shexp"]["N"] = 512
        self.assertTrue(eval_ast(GUARDS.pf_shexp_down_ast, env))
        env["lw"]["w_gate_shexp"]["N"] = 1024
        self.assertFalse(eval_ast(GUARDS.pf_shexp_down_ast, env))

    def test_pf_shexp_down_guard_uses_p_out_and_cfg_consistency(self):
        norm = norm_ws(GUARDS.pf_shexp_down_expr)
        self.assertTrue(norm.startswith("pf_router&&prefill_fuse().shexp&&lw.has_shexp"))
        # pf_router already enforces cfg.n_embd == kE, so w_down_shexp.N == cfg.n_embd == 2048.
        self.assertIn("lw.w_down_shexp.N==cfg.n_embd", norm)
        self.assertIn("lw.w_down_shexp.K==qwen4_pf::kSff", norm)

    def test_down_consumer_dispatch_order_and_rotated_row_safety(self):
        graph = GUARDS.graph
        pos_pf_block = graph.index("if (!shexp_down_fused && pf_shexp_down)")
        block = extract_block_after(graph, "if (!shexp_down_fused && pf_shexp_down)")
        inner_m = re.search(r"\bif\s*\(\s*shexp_act_rotated\s*\)", block)
        self.assertIsNotNone(inner_m)
        branches, chain_end = extract_if_chain(block, inner_m.start())
        self.assertEqual(len(branches), 4, "Expected 4 pf_shexp_down consumer branches")
        self.assertLess(chain_end, len(block))
        self.assertEqual(norm_ws(block[chain_end:]).count("shexp_down_fused=true;"), 0)

        expected_conds = [
            "shexp_act_rotated",
            "const Q8pRows a =",
            "lw.w_down_shexp.type == GGML_Q8_0_P",
            "lw.w_down_shexp.type == GGML_XEBIT4",
        ]
        for br, exp in zip(branches, expected_conds):
            self.assertIn(exp, br["cond"])
            self.assertEqual(norm_ws(br["body"]).count("shexp_down_fused=true;"), 1)
        self.assertEqual(norm_ws(block).count("shexp_down_fused=true;"), 4)

        # Rotated branch and plain XeBit4 branch instantiate Down<true>; Q8_0_P FP16 uses Down<false>.
        rot_body = branches[0]["body"]
        self.assertIn("qwen4_pf::launch_down<true>", rot_body)
        self.assertIn("reinterpret_cast<const sycl::half*>(rk.d_act)", rot_body)

        q8p_int8_cond = branches[1]["cond"]
        q8p_int8_body = branches[1]["body"]
        self.assertIn("q8p_int8_ok(", norm_ws(q8p_int8_cond))
        self.assertIn("q8p_prefill_ok(", norm_ws(q8p_int8_cond))
        self.assertIn("qwen4_q8p::launch_int8_add", q8p_int8_body)

        q8p_fp16_body = branches[2]["body"]
        self.assertIn("qwen4_q8p::launch_pack", q8p_fp16_body)
        self.assertIn("qwen4_pf::launch_down<false>", q8p_fp16_body)
        q8p_aligned = extract_block_after(q8p_fp16_body, "if (aligned_hc(p))")
        self.assertIn("qwen4_q8p::launch_pack", q8p_aligned)
        self.assertIn("qwen4_pf::launch_down<false>", q8p_aligned)

        xb_body = branches[3]["body"]
        self.assertIn("launch_xebit4_fwht_f16", xb_body)
        self.assertIn("qwen4_pf::launch_down<true>", xb_body)
        xb_aligned = extract_block_after(xb_body, "if (aligned_hc(x))")
        self.assertIn("launch_xebit4_fwht_f16", xb_aligned)
        self.assertIn("qwen4_pf::launch_down<true>", xb_aligned)
        self.assertIn("shexp_down_fused = true;", xb_aligned)

        # Every consumer branch passes the sigmoid produced by fused router (rk.d_router_logits).
        for seg in (rot_body, q8p_int8_body, q8p_fp16_body, xb_body):
            self.assertIn("rk.d_router_logits", seg)
            self.assertIn("p_out", seg)

        # Explicit wrong-consumer throw precedes pf_shexp_down block and all unfused consumers.
        pos_throw = graph.index('throw std::logic_error("Qwen4: rotated shared-expert rows reached another down path")')
        pos_unfused = graph.index("if (!shexp_down_fused) {", pos_pf_block)
        self.assertLess(pos_throw, pos_pf_block)
        self.assertLess(pos_pf_block, pos_unfused)
        throw_ifs = list(re.finditer(r"\bif\s*\(", graph[:pos_throw]))
        self.assertTrue(throw_ifs)
        t_open = graph.index("(", throw_ifs[-1].start())
        t_close = matching_delim(graph, t_open, "(", ")")
        self.assertLess(t_close, pos_throw)
        self.assertEqual(norm_ws(graph[t_open + 1:t_close]), "shexp_act_rotated&&shexp_down_fused")

        # Producer of rotated rows requires pf_shexp_down, XeBit4 down weight, and M >= 1024.
        prod_pos = graph.index("shexp_act_rotated = shexp_gu_done = true;")
        prod_ifs = list(re.finditer(r"else\s+if\s*\(", graph[:prod_pos]))
        self.assertTrue(prod_ifs)
        p_open = graph.index("(", prod_ifs[-1].start())
        p_close = matching_delim(graph, p_open, "(", ")")
        prod_cond = norm_ws(graph[p_open + 1:p_close])
        self.assertLess(p_close, prod_pos)
        self.assertIn("pf_shexp_down&&M>=1024", prod_cond)
        self.assertIn("lw.w_down_shexp.type==GGML_XEBIT4", prod_cond)

        # Earlier shexp_down_fused=true branches are all M <= 32 (wide) or M <= 8 (m8/dpas/decode),
        # whereas pf_shexp_down implies M >= 384. Verify those bounds from live source:
        wide_shexp_def = GUARDS._statement_rhs("const bool wide_shexp =")
        self.assertIn("M<=32", norm_ws(wide_shexp_def))
        wide_q8_def = GUARDS._statement_rhs("const bool wide_q8_shexp =")
        self.assertIn("use_wide_gguf_ops(q,M,wide,wide_mtp)", norm_ws(wide_q8_def))
        gguf_fn = extract_block_after(graph, "bool use_wide_gguf_ops(")
        g_open = gguf_fn.index("(", re.search(r"\bif\s*\(", gguf_fn).start())
        g_close = matching_delim(gguf_fn, g_open, "(", ")")
        gguf_cond = norm_ws(gguf_fn[g_open + 1:g_close])
        self.assertIn("M>32", gguf_cond)
        self.assertIn("M<16", gguf_cond)
        self.assertIn("returnfalse;", norm_ws(gguf_fn[g_close + 1:]))
        self.assertEqual(graph.count("else if (wide_q8_shexp)"), 2)
        wide_q8_down = extract_block_after(graph, "else if (wide_q8_shexp)", occurrence=2)
        self.assertIn("launch_q8_shexp_down", wide_q8_down)
        self.assertIn("shexp_down_fused = true;", wide_q8_down)
        # - q8p_shexp_dpas can_launch requires m <= 8; shexp_dpas eligible requires m <= 8.
        q80p_src = strip_comments_keep_lines(Q80P_DPAS_PATH.read_text())
        self.assertIn("a.m>=5&&a.m<=8", norm_ws(q80p_src))
        self.assertIn("m>=5&&m<=8", norm_ws(extract_block_after(graph, "inline bool qwen4_shexp_dpas_eligible")))
        m8_down_pos = graph.index("else if ((!wide || vmode) && lw.w_down_shexp.type == GGML_XEBIT4")
        m8_open = graph.index("(", m8_down_pos)
        m8_close = matching_delim(graph, m8_open, "(", ")")
        self.assertIn("Md<=8", norm_ws(graph[m8_open + 1:m8_close]))
        m8_bopen = graph.index("{", m8_close)
        m8_bclose = matching_delim(graph, m8_bopen, "{", "}")
        self.assertIn("shexp_down_fused", graph[m8_bopen + 1:m8_bclose])

    def test_sigmoid_buffer_lifetime_and_size_between_router_and_down(self):
        graph = GUARDS.graph
        router_launch = graph.index("prof_emit(qwen4_pf::launch_router(")
        down_consume = graph.index("if (!shexp_down_fused && pf_shexp_down)")
        fb_m = re.search(r"\bif\s*\(\s*router_done\s*\)\s*\{", graph[router_launch:down_consume])
        self.assertIsNotNone(fb_m)
        fallback_router_start = router_launch + fb_m.start()
        branches, chain_end = extract_if_chain(graph, fallback_router_start)
        self.assertGreaterEqual(len(branches), 2)
        self.assertEqual(norm_ws(branches[0]["cond"]), "router_done")
        # Empty guarded body proves every fallback write is in an else branch skipped when router_done.
        self.assertEqual(branches[0]["body"].strip(), "")
        self.assertLessEqual(chain_end, down_consume)

        # Real end of the if/else chain is chain_end: zero d_router_logits references between chain_end
        # and the pf_shexp_down consumer, and every intervening reference is inside the fallback chain.
        self.assertEqual(graph[chain_end:down_consume].count("d_router_logits"), 0)
        # Wave 40 also uses the buffer for wide verification, but only in
        # the else-if arm that cannot run after the fused sigmoid producer.
        start = graph.index("if (pf_router) {")
        routers, routers_end = extract_if_chain(graph, start)
        self.assertEqual(len(routers), 2)
        fused, wide = routers
        self.assertEqual(norm_ws(fused["cond"]), "pf_router")
        self.assertIn("wv_ffn&&qwen4_wvxmx::router_enabled()", norm_ws(wide["cond"]))
        self.assertIn("qwen4_wvxmx::launch_router(", wide["body"])
        self.assertIn("rk.d_router_logits", wide["body"])
        self.assertTrue(norm_ws(wide["body"]).endswith("router_done=true;"))
        self.assertLessEqual(routers_end, fallback_router_start)
        self.assertNotIn("d_router_logits", graph[routers_end:fallback_router_start])
        self.assertNotIn("router_done", graph[routers_end:fallback_router_start])

        # On the fused path, permit exactly the argument that produces the
        # sigmoid. No subsequent write or router_done reset may precede fallback.
        rtr_arg_open = graph.index("(", router_launch + len("prof_emit("))
        rtr_arg_close = matching_delim(graph, rtr_arg_open, "(", ")")
        self.assertLess(start, router_launch)
        self.assertLess(rtr_arg_close, fused["end"])
        self.assertEqual(fused["body"].count("d_router_logits"), 1)
        self.assertIn("rk.d_router_logits", graph[rtr_arg_open:rtr_arg_close])
        self.assertEqual(norm_ws(graph[rtr_arg_close + 1:fused["end"]]), ");router_done=true;}")
        # Fallback chain itself contains the fallback writes; nothing after chain_end touches the buffer.
        self.assertGreater(graph[fallback_router_start:chain_end].count("d_router_logits"), 0)

        # Buffer allocation is prefill_mb_cap * cfg.expert_count floats, so a 32-float vector load at
        # m0 < M (M <= prefill_mb_cap) never reads past allocation.
        alloc_m = re.search(r"d_router_logits\s*=\s*devs\[r\]\.alloc_dev<float>\(([^;]+)\)", graph)
        self.assertIsNotNone(alloc_m)
        self.assertLess(alloc_m.start(), router_launch)
        alloc = alloc_m.group(1)
        self.assertIn("prefill_mb_cap", alloc)
        self.assertIn("cfg.expert_count", alloc)

    def test_expert_weight_scale_block_does_not_clobber_sig(self):
        graph = GUARDS.graph
        scale_pos = graph.index("if (cfg.expert_weights_scale != 1.0f)")
        scale_block = extract_block_after(graph[scale_pos:], "if (cfg.expert_weights_scale != 1.0f)")
        self.assertNotIn("d_router_logits", scale_block)
        # It runs before the shared expert block and touches p_out only.
        self.assertIn("float* p = p_out;", scale_block)
        self.assertLess(scale_pos, graph.index("if (!shexp_down_fused && pf_shexp_down)"))

    def test_router_down_integrated_tile_switch_reachability(self):
        # launch_router switches tile layout at M > 512 (MT=2/ROWS=16 below, MT=4/ROWS=32 above).
        router_fn = extract_block_after(GUARDS.fusion, "inline sycl::event launch_router(")
        self.assertIn("if (a.M > 512)", router_fn)
        self.assertIn("launch_router_tiled<4, 4, 64>", router_fn)
        self.assertIn("launch_router_tiled<2, 4, 128>", router_fn)
        self.assertEqual(GUARDS.k["kRouterMinRows"], 384)
        # Top-k guard admits only 6 and 8, matching launch_router_tiled's `top_k == 6 ? 6 : 8`.
        self.assertIn("eff_top_k == 6 || eff_top_k == 8", GUARDS.pf_router_expr)
        self.assertIn("a.top_k == 6 ? go(std::integral_constant<int, 6>{}) : go(std::integral_constant<int, 8>{})",
                      GUARDS.fusion)

        # launch_down has M > 256 switch, but integrated pf_shexp_down => pf_router => M >= 384.
        down_fn = extract_block_after(GUARDS.fusion, "inline sycl::event launch_down(sycl::queue&")
        self.assertIn("return M > 256 ?", down_fn)
        for m in range(384, 5000):
            env = GUARDS.base_env(M=m, prefill_mb_cap=8192)
            pf_down = eval_ast(GUARDS.pf_shexp_down_ast, env)
            self.assertEqual(pf_down, True)
            self.assertGreater(m, 256)

    def test_tp_allreduce_and_shared_residual_semantics(self):
        # p_out is partial sum destination; TP>1 cannot enter any fused prefill site.
        moe_start = GUARDS.graph.index("float* p_out = partial_override ? partial_override : rk.d_partial;")
        self.assertGreater(moe_start, 0)
        for tp in (2, 4, 6):
            self.assertFalse(GUARDS.eval_pf_router(tp=tp))
            self.assertFalse(GUARDS.eval_pf_shexp_down(tp=tp))

        # Fused down computes y = X.W^T, multiplies per-row sig, then adds existing out (p_out).
        self.assertIn("y += esx::lsc_load_2d<float, 16, 8, 1, false, false>(out, op, mh, op, n, m);", GUARDS.fusion)
        # Fallback accumulates dm += g * sm in launch_add_sigmoid_gated_shexp and never overwrites p_out.
        ops = strip_comments_keep_lines(OPS_PATH.read_text())
        add_body = extract_block_after(ops, "inline void launch_add_sigmoid_gated_shexp(")
        self.assertIn("dm[i]+=g*sm[i];", norm_ws(add_body))
        self.assertIn("dv.x()+g*sv.x()", norm_ws(add_body))
        # Fallback passes exact same x (d_cur), gate weight and p_out destination.
        fallback_pos = GUARDS.graph.index("if (!shexp_down_fused) {", GUARDS.graph.index("if (!shexp_down_fused && pf_shexp_down)"))
        fallback_block = extract_block_after(GUARDS.graph[fallback_pos:], "if (!shexp_down_fused)")
        self.assertIn("try_q8p_prefill(", fallback_block)
        self.assertIn("try_q5k_prefill(", fallback_block)
        self.assertIn("launch_gemm_normed_xmx(", fallback_block)
        self.assertIn("launch_gemm(", fallback_block)
        self.assertIn("launch_add_sigmoid_gated_shexp(q,rk.d_cur,lw.w_gate_inp_shexp,rk.d_shexp_out,p_out,M,cfg.n_embd)",
                      norm_ws(fallback_block))

    def test_router_helper_arg_struct_field_order(self):
        # Positional aggregate initializers at call sites must match struct member order.
        def struct_field_names(struct_name: str) -> list[str]:
            m = re.search(rf"\bstruct {struct_name}\s*\{{", GUARDS.fusion)
            self.assertIsNotNone(m, struct_name)
            b_open = GUARDS.fusion.index("{", m.start())
            b_close = matching_delim(GUARDS.fusion, b_open, "{", "}")
            fields_body = GUARDS.fusion[b_open + 1:b_close]
            out = []
            for decl in fields_body.split(";"):
                decl = decl.strip()
                if not decl:
                    continue
                for piece in split_top_level(decl, ","):
                    lhs = piece.split("=")[0].strip()
                    out.append(re.search(r"([A-Za-z_]\w*)\s*$", lhs).group(1))
            return out

        names = struct_field_names("RouterArgs")
        self.assertEqual(names, ["w", "cur", "w_gate", "ids", "wts", "sig", "M", "top_k"], names)

        router_site = GUARDS.graph[GUARDS.graph.index("prof_emit(qwen4_pf::launch_router("):]
        args = extract_after(router_site, "launch_router(q, {", "{", "}")
        arg_list = split_top_level(args)
        self.assertEqual(len(arg_list), len(names))
        self.assertEqual(arg_list, ["lw.w_router.ptr", "rk.d_cur", "gate", "rk.d_exp_ids", "rk.d_exp_wts",
                                    "rk.d_router_logits", "M", "eff_top_k"])

        beta_fields = struct_field_names("BetaGArgs")
        self.assertEqual(beta_fields, ["w", "q8", "cur", "plane", "dt", "ssm_a", "beta", "g", "M"], beta_fields)
        beta_site = GUARDS.graph[GUARDS.graph.index("prof_emit(qwen4_pf::launch_beta_g("):]
        bargs = split_top_level(extract_after(beta_site, "launch_beta_g(q, {", "{", "}"))
        self.assertEqual(len(bargs), len(beta_fields))
        beta_arg_for_field = {
            "w": "lw.w_ba.ptr",
            "q8": "lw.w_ba.type == GGML_Q8_0_P",
            "cur": "rk.d_cur",
            "plane": "cur_plane",
            "dt": "lw.ssm_dt_bias",
            "ssm_a": "lw.ssm_a",
            "beta": "beta_buf",
            "g": "g_buf",
            "M": "M",
        }
        self.assertEqual(bargs, [beta_arg_for_field[f] for f in beta_fields])

    def test_down_consumer_row_sigmoid_and_residual_ragged_tail(self):
        # #606: shared residual row m multiplies sig[m] (not a neighbor row's sigmoid) and ragged
        # tail rows m >= M never store into out. Bound to the live Down epilogue and store_tile.
        fn = norm_ws(GUARDS.fusion)
        for s in (
            "static constexpr int N = kE, K = kSff, MT = 4, ROWS = MT * 8 * WM",
            "const bool live = m0 < M;",
            "if (!live) return;",
            "const int m0 = static_cast<int>(it.get_group(1)) * ROWS + t * MT * 8;",
            "const es::simd<float, 32> s = es::block_load<float, 32>(sig + m0);",
            "const int m = m0 + i % MT * 8, n = n0 + i / MT * 16;",
            "y.template select<16, 1>(r * 16) *= float(s[i % MT * 8 + r]);",
            "y += esx::lsc_load_2d<float, 16, 8, 1, false, false>(out, op, mh, op, n, m);",
            "qwen4_hc::store_tile<float>(out, N, M, m, n, y);",
            "return M > 256 ? launch_down_tiled<XB, 2, 8, 128>(q, W, X, sig, out, M) : launch_down_tiled<XB, 1, 8, 256>(q, W, X, sig, out, M);",
        ):
            self.assertIn(norm_ws(s), fn, msg=s)

        hc = strip_comments_keep_lines(HC_PATH.read_text())
        st_n = norm_ws(extract_block_after(hc, "SYCL_ESIMD_FUNCTION inline void store_tile("))
        for s in ("if (m + 8 <= M)", "if (m + r < M)",
                  "es::block_store<T, 16>(y + static_cast<size_t>(m + r) * width + c"):
            self.assertIn(norm_ws(s), st_n, msg=s)

        N = GUARDS.k["kE"]
        MT = 4
        for NT, WM in ((2, 8), (1, 8)):  # launch_down instantiations for M > 256 and M <= 256
            COLS = NT * 16
            ROWS = MT * 8 * WM
            gn = N // COLS
            # Column tiles cover 0..N-1 exactly once (residual n = n0 + i / MT * 16 matches y lanes).
            col_hits = [0] * N
            for g_n in range(gn):
                n0 = g_n * COLS
                for nt_idx in range(NT):
                    for c in range(16):
                        col_hits[n0 + nt_idx * 16 + c] += 1
            self.assertEqual(col_hits, [1] * N)

            for M in (384, 385, 511, 512, 513, 1023, 1024, 1025):
                self.assertGreaterEqual(4096 * GUARDS.k["kExperts"], M + 32)  # sig load headroom in alloc
                sig = [0.25 + 3.0 * m for m in range(M)]  # distinct per row -> cross-row aliasing fails
                row_hits = [0] * M
                out_of_bounds = 0
                sig_alloc = sig + ["pad"] * 32  # d_router_logits allocation is prefill_mb_cap * kExperts floats
                for g_m in range((M + ROWS - 1) // ROWS):
                    for t in range(WM):
                        m0 = g_m * ROWS + t * MT * 8
                        if m0 >= M:
                            continue  # if (!live) return before loading s
                        self.assertLessEqual(m0 + 32, len(sig_alloc))
                        s_vec = sig_alloc[m0:m0 + 32]  # block_load<float, 32>(sig + m0)
                        for i in range(MT * NT):
                            for r in range(8):
                                s_lane = (i % MT) * 8 + r
                                self.assertLess(s_lane, 32)
                                row = m0 + (i % MT) * 8 + r
                                sig_val = s_vec[s_lane]
                                if row < M:  # store_tile bounds guard (m + r < M)
                                    row_hits[row] += 1
                                    self.assertEqual(sig_val, sig[row], msg=(NT, M, row))
                                else:
                                    out_of_bounds += 1
                # Each live thread covers 32 rows from 32-aligned m0: overhang iff M % 32 != 0.
                self.assertEqual(out_of_bounds == 0, M % 32 == 0, msg=(NT, M))
                self.assertEqual(row_hits, [NT] * M, msg=(NT, M))

    def test_shared_sigmoid_gate_wiring_and_fp32_reference(self):
        # #606: shared sigmoid producer runs only when pf_shexp_down consumes sig, and matches
        # the unfused FP32 reference sigmoid(cur . w_gate) gating; router off -> down off fallback.
        gn = norm_ws(GUARDS.graph)
        self.assertEqual(norm_ws(GUARDS.gate_expr), norm_ws("pf_shexp_down ? lw.w_gate_inp_shexp : nullptr"))
        self.assertIn(norm_ws("aligned_hc(lw.w_gate_inp_shexp)"), norm_ws(GUARDS.pf_shexp_down_expr))
        gate_ast = CppExprParser(GUARDS.gate_expr).parse()
        for pf_down, expected_gate in ((True, "gate_ptr"), (False, None)):
            env = GUARDS.base_env()
            env["pf_shexp_down"] = pf_down
            env["lw"]["w_gate_inp_shexp"] = "gate_ptr"
            self.assertEqual(eval_ast(gate_ast, env), expected_gate)

        for rtr_f, sh_f in itertools.product((False, True), repeat=2):
            flags = {"conv1d": True, "router": rtr_f, "ba": True, "shexp": sh_f}
            r = GUARDS.eval_pf_router(flags=flags)
            d = GUARDS.eval_pf_shexp_down(flags=flags)
            self.assertEqual(r, rtr_f)
            self.assertEqual(d, rtr_f and sh_f)  # router off => down never on (no unproduced sig)
            if d:
                self.assertTrue(r)

        fn = norm_ws(GUARDS.fusion)
        self.assertIn(norm_ws("dot += x * es::simd<float, 128>(g.template replicate<8>());"), fn)
        self.assertIn(norm_ws("es::slm_scatter<float, 8>(es::simd<uint32_t, 8>(SIG + static_cast<uint32_t>(cn % MT * 8 * PER_ROW + lid / MT) * 4u, PER_ROW * 4u), h1);"), fn)
        self.assertIn(norm_ws("1.0f / (1.0f + es::exp(es::simd<float, 1>(-d)))"), fn)
        self.assertIn(norm_ws("const float d = es::reduce<float>(es::slm_block_load<float, PER_ROW>(SIG +"), fn)
        ops = strip_comments_keep_lines(OPS_PATH.read_text())
        add_body = extract_block_after(ops, "inline void launch_add_sigmoid_gated_shexp(")
        an = norm_ws(add_body)
        for s in ("if (w_gate)", "g = 1.0f / (1.0f + sycl::exp(-tot));", "dm[i] += g * sm[i];"):
            self.assertIn(norm_ws(s), an, msg=s)

        # Model Router::stage FP32 dot + 16->8->4->2->1 binary-tree fold + SIG scatter vs sequential FP32 ref.
        k = GUARDS.k["kE"]
        w_gate = [0.5] * k  # |d| <= 0.5 * 0.075 * k = 76.8 < 80 -> float32 exp(-d) never overflows
        for row_scale in (1.0, 1.5, -1.5):
            cur = [math.sin(m * 1.7 + j * 0.13) * 0.05 * row_scale for m in range(5) for j in range(k)]
            for m in range(5):
                # Emulate Router::stage accumulation across 16-col chunks then pairwise tree fold 16->8->4->2->1.
                lanes = [0.0] * 16
                for j0 in range(0, k, 16):
                    for lane in range(16):
                        lanes[lane] += cur[m * k + j0 + lane] * w_gate[j0 + lane]
                h8 = [lanes[i] + lanes[i + 8] for i in range(8)]
                h4 = [h8[i] + h8[i + 4] for i in range(4)]
                h2 = [h4[i] + h4[i + 2] for i in range(2)]
                d_tree = h2[0] + h2[1]
                d_seq = sum(cur[m * k + j] * w_gate[j] for j in range(k))
                self.assertLessEqual(abs(d_tree), 80.0)
                g_prod = 1.0 / (1.0 + math.exp(-d_tree))
                g_ref = 1.0 / (1.0 + math.exp(-d_seq))
                self.assertTrue(math.isfinite(g_prod) and 0.0 < g_prod < 1.0)
                self.assertAlmostEqual(g_prod, g_ref, places=12)
                for col in (0, 17, 511, k - 1):
                    residual = math.sin(col * 0.05 + m)
                    down_row = math.cos(col * 0.13 - m)
                    self.assertAlmostEqual(residual + g_prod * down_row,
                                           residual + g_ref * down_row, places=12)
        for d in (-80.0, -20.0, -1.0, 0.0, 1.0, 20.0, 80.0):
            g = 1.0 / (1.0 + math.exp(-d))
            self.assertTrue(math.isfinite(g) and 0.0 <= g <= 1.0)
            if abs(d) <= 20.0:
                self.assertTrue(0.0 < g < 1.0)


class TestProfilingAndFallbackPreservation(unittest.TestCase):
    def test_all_fusion_launches_prof_emitted_and_inside_scoped_sink(self):
        graph = GUARDS.graph
        sites = [
            ("launch_beta_g", "gdn_beta_alpha"),
            ("launch_conv", "gdn_conv1d"),
            ("launch_router", "l_rtr"),
            ("launch_down", "l_sdn"),
        ]
        for fn_name, label in sites:
            needle = f"qwen4_pf::{fn_name}"
            pos = 0
            count = 0
            while True:
                idx = graph.find(needle, pos)
                if idx < 0:
                    break
                count += 1
                pos = idx + len(needle)
                # Outer statement must be prof_emit(...).
                stmt_start = graph.rfind(";", 0, idx) + 1
                stmt_start = max(stmt_start, graph.rfind("{", 0, idx) + 1)
                stmt_start = max(stmt_start, graph.rfind("}", 0, idx) + 1)
                prefix = graph[stmt_start:idx]
                self.assertTrue(norm_ws(prefix).endswith("prof_emit("),
                                msg=f"{fn_name} not wrapped in prof_emit: {prefix!r}")
                # Sink must be in the launch's immediate enclosing { ... } block (same open scope);
                # for a launch directly inside an if/else branch body (launch_conv), allow the block
                # that immediately encloses that branch chain where the chain's ScopedProfSink lives.
                imm_span = enclosing_block_span(graph, idx)
                if not has_scoped_sink_in_scope(graph, imm_span, idx, label):
                    chain_span = enclosing_block_span(graph, imm_span[0] - 1)
                    self.assertTrue(
                        has_scoped_sink_in_scope(graph, chain_span, idx, label),
                        msg=f"{fn_name} lacks immediate-scope ScopedProfSink with label {label}")
            self.assertGreater(count, 0, f"No call site found for {fn_name}")

        conv_call_block = enclosing_block(graph, graph.index("qwen4_pf::launch_conv("))

        # launch_down has 3 call sites (<true> rotated, <false> Q8_0_P FP16, <true> XeBit4) -> 3 prof_emits.
        self.assertEqual(norm_ws(graph).count("prof_emit(qwen4_pf::launch_down<"), 3)
        # Inside launch_conv, the inner Conv event is passed to emit callback (which prof_emits at call site)
        # and ConvState event is returned and prof_emitted by the outer prof_emit.
        self.assertIn("[](sycl::evente){prof_emit(std::move(e));}", norm_ws(conv_call_block))

        # Supporting kernels inside pf_shexp_down consumers also have profiling:
        # launch_pack and launch_int8_add wrapped in prof_emit; launch_xebit4_fwht_f16 internally prof_emits.
        pf_block = extract_block_after(graph, "if (!shexp_down_fused && pf_shexp_down)")
        pf_norm = norm_ws(pf_block)
        pack_count = pf_norm.count("qwen4_q8p::launch_pack(")
        self.assertGreaterEqual(pack_count, 1)
        self.assertEqual(pf_norm.count("prof_emit(qwen4_q8p::launch_pack("), pack_count)
        int8_count = pf_norm.count("qwen4_q8p::launch_int8_add(")
        self.assertGreaterEqual(int8_count, 1)
        self.assertEqual(pf_norm.count("prof_emit(qwen4_q8p::launch_int8_add("), int8_count)
        xb_src = strip_comments_keep_lines(XEBIT4_PATH.read_text())
        fwht_body = extract_block_after(xb_src, "inline void launch_xebit4_fwht_f16(")
        self.assertEqual(norm_ws(fwht_body).count("prof_emit(q.parallel_for("), 2)

    def test_launcher_event_return_covers_every_kernel_submission(self):
        fusion = GUARDS.fusion
        # Single-kernel launchers: returned event is the only parallel_for -> outer prof_emit covers all work.
        for fn_sig in ("inline sycl::event launch_router_tiled(", "inline sycl::event launch_beta_g_tiled(",
                       "inline sycl::event launch_down_tiled("):
            body = extract_block_after(fusion, fn_sig)
            self.assertEqual(body.count("parallel_for("), 1, msg=fn_sig)
        # Template dispatch wrappers launch nothing themselves.
        for wrapper in ("inline sycl::event launch_router(sycl::queue&", "inline sycl::event launch_beta_g(sycl::queue&",
                        "inline sycl::event launch_down(sycl::queue&"):
            body = extract_block_after(fusion, wrapper)
            self.assertNotIn("parallel_for(", body)

        # Two-kernel launch_conv: first goes to emit, second is returned on the same queue q (in-order enforced).
        lc = extract_block_after(fusion, "inline sycl::event launch_conv(")
        self.assertEqual(lc.count("q.parallel_for("), 2)
        self.assertIn("emit(q.parallel_for(", lc)
        self.assertIn("return q.parallel_for(", lc)

        # ScopedProfSink semantics: prof_emit consumes pending_bytes once but attributes each event to label.
        # prof_emit lives in runtime/prof_sink.hpp; ScopedProfSink (device.hpp) points s.add at ProfAccum::add_event.
        sink = strip_comments_keep_lines(PROF_SINK_PATH.read_text())
        prof_body = extract_block_after(sink, "inline sycl::event prof_emit(sycl::event ev)")
        self.assertIn("s.add(*s.acc, s.sub_label ? s.sub_label : s.label, ev, b);", prof_body)
        dev = strip_comments_keep_lines(DEVICE_PATH.read_text())
        scoped = extract_block_after(dev, "struct ScopedProfSink")
        self.assertIn("a.add_event(label, std::move(ev), b);", scoped)

    def test_fallback_chains_intact_when_disabled(self):
        graph = GUARDS.graph
        # BA fallback preserved via ba_done flag: brace-matched fusion and fallback if/else chains.
        ba_fusion_pos = graph.index("if (prefill_fuse().ba && prefill_fuse_ok(")
        ba_f_open = graph.index("(", ba_fusion_pos)
        ba_f_close = matching_delim(graph, ba_f_open, "(", ")")
        ba_bopen = graph.index("{", ba_f_close)
        ba_bclose = matching_delim(graph, ba_bopen, "{", "}")
        self.assertIn("ba_done=true;", norm_ws(graph[ba_bopen + 1:ba_bclose]))

        # The #endif directive sits between fusion block and `if (ba_done)`; anchor after ba_bclose.
        ba_fb_anchor = graph.index("if (ba_done) {", ba_bclose)
        self.assertLess(ba_fusion_pos, ba_fb_anchor)
        ba_br, ba_end = extract_if_chain(graph, ba_fb_anchor)
        self.assertGreaterEqual(len(ba_br), 3)
        self.assertEqual(norm_ws(ba_br[0]["cond"]), "ba_done")
        self.assertEqual(ba_br[0]["body"].strip(), "")
        self.assertEqual(norm_ws(ba_br[1]["cond"]), "lw.fused_ba")
        self.assertIn("launch_wide_ba(", ba_br[1]["body"])
        self.assertIsNone(ba_br[-1]["cond"])
        self.assertIn("launch_gdn_beta_g(", ba_br[-1]["body"])
        self.assertLess(ba_end, graph.index("int in_stride = lw.fused_qkv_z", ba_end))

        # Conv fusion is a single else-if between tree conv and original strided <128>/<64> fallback.
        conv_pos = graph.index("else if (prefill_fuse().conv1d && prefill_fuse_ok(")
        tree_conv_pos = graph.rfind("if (rk.tree_active)", 0, conv_pos)
        self.assertGreater(tree_conv_pos, 0)
        self.assertLess(tree_conv_pos, conv_pos)  # tree branch wins first; also !tree in prefill_fuse_ok
        conv_br, conv_end = extract_if_chain(graph, tree_conv_pos)
        ci = next(i for i, b in enumerate(conv_br) if b["start"] <= conv_pos < b["end"])
        self.assertEqual(ci, 1)
        self.assertEqual(norm_ws(conv_br[0]["cond"]), "rk.tree_active")
        self.assertIn("prefill_fuse().conv1d&&prefill_fuse_ok(", norm_ws(conv_br[ci]["cond"]))
        self.assertIn("qwen4_pf::launch_conv(", conv_br[ci]["body"])
        self.assertEqual(len(conv_br), ci + 3)
        self.assertEqual(norm_ws(conv_br[ci + 1]["cond"]), "S==128")
        self.assertIn("launch_conv1d_silu_l2norm_split_strided<128>(", conv_br[ci + 1]["body"])
        self.assertIsNone(conv_br[ci + 2]["cond"])
        self.assertIn("launch_conv1d_silu_l2norm_split_strided<64>(", conv_br[ci + 2]["body"])
        self.assertLess(conv_pos, conv_end)

        # Router fallback preserved via router_done flag: full brace-matched chain.
        rtr_pos = graph.index("if (pf_router) {")
        rtr_bopen = graph.index("{", rtr_pos)
        rtr_bclose = matching_delim(graph, rtr_bopen, "{", "}")
        rtr_fusion_body = norm_ws(graph[rtr_bopen + 1:rtr_bclose])
        self.assertIn("router_done=true;", rtr_fusion_body)
        self.assertIn("qwen4_pf::launch_router(", rtr_fusion_body)
        rtr_fallback_pos = graph.index("if (router_done) {", rtr_bclose)
        rtr_br, rtr_end = extract_if_chain(graph, rtr_fallback_pos)
        self.assertGreaterEqual(len(rtr_br), 3)
        self.assertEqual(norm_ws(rtr_br[0]["cond"]), "router_done")
        self.assertEqual(rtr_br[0]["body"].strip(), "")
        self.assertIn("cfg.expert_count==256&&(eff_top_k==6||eff_top_k==8)&&lw.w_router.type==GGML_BF16",
                      norm_ws(rtr_br[1]["cond"]))
        self.assertIn("launch_router_logits(", rtr_br[1]["body"])
        self.assertIsNone(rtr_br[-1]["cond"])
        self.assertIn("launch_moe_route(", rtr_br[-1]["body"])
        self.assertLess(rtr_fallback_pos, rtr_end)

        # Unfused shared expert down fallback runs whenever shexp_down_fused is false.
        pf_down_pos = graph.index("if (!shexp_down_fused && pf_shexp_down)")
        unfused_pos = graph.index("if (!shexp_down_fused) {", pf_down_pos)
        unfused_block = extract_block_after(graph[unfused_pos:], "if (!shexp_down_fused)")
        self.assertIn("rk.d_shexp_out", unfused_block)
        self.assertIn("launch_add_sigmoid_gated_shexp", unfused_block)

        # Fallback conv reference kernel also prof_emits its launches and writes conv_state last 3 rows.
        ops = strip_comments_keep_lines(OPS_PATH.read_text())
        ref_launch = extract_block_after(ops, "inline void launch_conv1d_silu_l2norm_split_strided(")
        ref_norm = norm_ws(ref_launch)
        self.assertIn("prof_emit(", ref_launch)
        self.assertIn("st[0]=qkvz_in[static_cast<size_t>(M-3)*in_row_stride+c];", ref_norm)
        self.assertIn("st[1]=qkvz_in[static_cast<size_t>(M-2)*in_row_stride+c];", ref_norm)
        self.assertIn("st[2]=qkvz_in[static_cast<size_t>(M-1)*in_row_stride+c];", ref_norm)

    def test_header_declares_non_bit_identical_and_xe_lpg_exclusion(self):
        self.assertIn("Not bit-identical to the former path", GUARDS.raw_fusion)
        self.assertIn("B70_QWEN4_PREFILL_FUSE_FAST=0 restores the former paths", GUARDS.raw_fusion)
        self.assertIn("static_assert(R % 4 == 0);", GUARDS.raw_fusion)
        self.assertIn("Conv<8>", GUARDS.graph)
        self.assertIn("qwen4_hc::store_tile<float>(out, N, M, m, n, y);", GUARDS.raw_fusion)
        hc = strip_comments_keep_lines(HC_PATH.read_text())
        st_body = extract_block_after(hc, "SYCL_ESIMD_FUNCTION inline void store_tile(")
        self.assertIn("if (m + r < M)", st_body)


# ---------------------------------------------------------------------------
# Pure-Python kernel index/selection models (basis-exact, no FP rounding claims).
# These check the boundary math contracts named in #606 offline; they do not
# substitute for running the ESIMD kernels on Card 0.
# ---------------------------------------------------------------------------

def es_select(size: int, stride: int, offset: int, buf: list):
    return [buf[offset + i * stride] for i in range(size)]


class TestOfflineKernelBoundaryMath(unittest.TestCase):
    def test_conv_r8_rolling_state_and_convstate_layout_basis_exact(self):
        # Reference layout (xe2_ops.hpp): conv_state[c*3 + tap] = row_{M-3+tap, c}.
        # Simulate Conv<R=8> s[4] rotation symbolically for every tile m0 and row m,
        # and ConvState's vector pack/store with ESIMD select(size, stride) semantics.
        R = 8
        dim = 256  # two 128-wide heads (Conv c = h * 128), and a multiple of ConvState's 64
        self.assertIn("c = h * S;", GUARDS.fusion)
        for M in (64, 65, 71, 72, 73, 79, 80, 127, 129):
            # Prior state from "previous chunk": symbolic last-3 rows of previous chunk.
            st_init = [f"prev[{M - 3 + tap},{c}]" for c in range(dim) for tap in range(3)]
            # Simulate Conv's row-m convolution weights mapping: y = sum_tap src(tap, m, c) * w_tap.
            # Read Conv source loop structurally first.
            src = GUARDS.fusion
            self.assertIn("s[j] = row(m, c);", src)
            self.assertIn("s[(j + 1) & 3] * w0 + s[(j + 2) & 3] * w1 + s[(j + 3) & 3] * w2 + s[j] * w3", src)
            self.assertIn("s[1] = row(m0 - 3, c);", src)
            self.assertIn("s[2] = row(m0 - 2, c);", src)
            self.assertIn("s[3] = row(m0 - 1, c);", src)

            def conv_row_sources(m0: int):
                # Returns for rows m0..m0+R-1 the 4 source labels multiplying w0,w1,w2,w3.
                # Negative row indices (-3, -2, -1) denote the 3 prior-state rows in conv_state;
                # in C++ s[1], s[2], s[3] are initialized to rows m0-3, m0-2, m0-1 respectively.
                s = [None, ("row", m0 - 3), ("row", m0 - 2), ("row", m0 - 1)]
                out = []
                for b in range(0, R, 4):
                    for j in range(4):
                        m = m0 + b + j
                        s[j] = ("row", m)
                        ops = [s[(j + 1) & 3], s[(j + 2) & 3], s[(j + 3) & 3], s[j]]
                        out.append((m, ops))
                return out

            for m0 in range(0, M + R, R):
                for m, ops in conv_row_sources(m0):
                    if m >= M:
                        continue  # Conv returns before storing rows m >= M
                    expected = [("row", m - 3), ("row", m - 2), ("row", m - 1), ("row", m)]
                    self.assertEqual(ops, expected, msg=(M, m0, m))

            # Verify Conv's m0==0 block_load+select(32,3) reader equals st[c*3+tap] for all c in [0,dim).
            for c in (0, 128):
                for i_base in (0, 32, 64, 96):
                    t = [None] * 96
                    chunk64 = st_init[3 * (c + i_base):3 * (c + i_base) + 64]
                    chunk32 = st_init[3 * (c + i_base) + 64:3 * (c + i_base) + 96]
                    for k in range(64):
                        t[k] = chunk64[k]
                    for k in range(32):
                        t[64 + k] = chunk32[k]
                    for lane, start in enumerate((0, 1, 2)):
                        vals = es_select(32, 3, start, t)
                        for j in range(32):
                            ch = c + i_base + j
                            self.assertEqual(vals[j], st_init[3 * ch + start], msg=(c, i_base, lane, j))

            # Verify ConvState 64-channel block: t.select<64,3>(i) = row_{M-3+i}[c..c+63],
            # then 3 contiguous stores of t[i*64..i*64+63] to st + 3*c + i*64.
            st_after = list(st_init)
            for c0 in range(0, dim, 64):
                t = [None] * 192
                for i in range(3):
                    row_vals = [f"x[{M - 3 + i},{c0 + ch}]" for ch in range(64)]
                    for idx, val in zip(range(i, 192, 3), row_vals):
                        t[idx] = val
                for i in range(3):
                    seg = es_select(64, 1, i * 64, t)
                    for k, val in enumerate(seg):
                        st_after[3 * c0 + i * 64 + k] = val
            for ch in range(dim):
                for tap in range(3):
                    self.assertEqual(st_after[3 * ch + tap], f"x[{M - 3 + tap},{ch}]")
            # M >= 64 => M-3 >= 61 so ConvState never reads negative rows.
            self.assertGreaterEqual(M - 3, 61)

    def test_replicas_bound_to_live_kernel_expressions(self):
        fusion = GUARDS.fusion
        self.assertEqual(GUARDS.k["kExperts"], 256)
        self.assertIn("qwen4_pf::Conv<8>", GUARDS.graph)

        # Conv<R>: tile base m0, channel base c, m0==0 select<32,3> prior-state reader vs
        # m0>0 row() reader, and rolling s[4] recurrence / bounds.
        conv_m = re.search(r"\bstruct Conv\s*\{", fusion)
        self.assertIsNotNone(conv_m)
        cb = fusion.index("{", conv_m.start())
        conv_body = fusion[cb + 1:matching_delim(fusion, cb, "{", "}")]
        m0_br, _ = extract_if_chain(conv_body, conv_body.index("if (m0 == 0)"))
        self.assertEqual(len(m0_br), 2)
        self.assertIsNone(m0_br[1]["cond"])
        m0_zero = norm_ws(m0_br[0]["body"])
        self.assertIn("es::block_load<float,64>(st+static_cast<size_t>(c+i)*3)", m0_zero)
        self.assertIn("es::block_load<float,32>(st+static_cast<size_t>(c+i)*3+64)", m0_zero)
        self.assertIn("s[1].templateselect<32,1>(i)=t.templateselect<32,3>(0);", m0_zero)
        self.assertIn("s[2].templateselect<32,1>(i)=t.templateselect<32,3>(1);", m0_zero)
        self.assertIn("s[3].templateselect<32,1>(i)=t.templateselect<32,3>(2);", m0_zero)
        m0_else = norm_ws(m0_br[1]["body"])
        for frag in ("s[1]=row(m0-3,c);", "s[2]=row(m0-2,c);", "s[3]=row(m0-1,c);"):
            self.assertIn(frag, m0_else)
        conv_n = norm_ws(conv_body)
        self.assertIn("m0=static_cast<int>(it.get_global_id(0))*R,c=h*S;", conv_n)
        self.assertIn("es::simd<float,S>s[4];if(m0==0)", conv_n)
        self.assertIn("for(intb=0;b<R;b+=4)", conv_n)
        self.assertIn("for(intj=0;j<4;++j)", conv_n)
        self.assertIn("constintm=m0+b+j;if(m>=M)return;s[j]=row(m,c);", conv_n)
        self.assertIn("s[(j+1)&3]*w0+s[(j+2)&3]*w1+s[(j+3)&3]*w2+s[j]*w3", conv_n)

        # ConvState: 64-channel tiles, 3 row loads interleaved with select<64,3>, then
        # 3 contiguous select<64,1>(i*64) stores to st + 3*c + i*64.
        cs_m = re.search(r"\bstruct ConvState\s*\{", fusion)
        self.assertIsNotNone(cs_m)
        cs_b = fusion.index("{", cs_m.start())
        cs_n = norm_ws(fusion[cs_b + 1:matching_delim(fusion, cs_b, "{", "}")])
        self.assertIn("constintc=static_cast<int>(it.get_global_id(0))*64;", cs_n)
        self.assertEqual(cs_n.count("for(inti=0;i<3;++i)"), 2)
        self.assertIn("t.templateselect<64,3>(i)=es::block_load<float,64>(x+static_cast<size_t>(M-3+i)*stride+c,kAl64);", cs_n)
        self.assertIn("es::block_store<float,64>(st+static_cast<size_t>(c)*3+i*64,es::simd<float,64>(t.templateselect<64,1>(i*64)));", cs_n)

        # Router::route: softmax inv normalization, 4-quarter greedy argmax with first-index tie-break
        # and -1e38 masking, then wsum + 1e-20 renormalization.
        route_body = extract_block_after(fusion, "void route(int r, int m) const")
        route_n = norm_ws(route_body)
        for frag in (
            "v[i]=es::exp(es::simd<float,64>(v[i]-top));",
            "constfloatinv=sum>0.0f?1.0f/sum:0.0f;",
            "v[i]*=inv;",
            "for(intk=0;k<TOPK;++k)",
            "for(inti=0;i<4;++i)hm[i]=es::hmax<float>(v[i]);",
            "if(hm[i]>gm)gm=hm[i];",
            "int32_twe=kExperts;boolopen=true;",
            "if(open&&(i==3||hm[i]==gm))",
            "c.merge(idx+i*64,v[i]==gm);we=es::hmin<int32_t>(c);",
            "v[i].merge(-1e38f,idx+i*64==we);open=false;",
            "pe[k]=we;pw[k]=gm;wsum+=gm;",
            "pw*=1.0f/(wsum+1e-20f);",
        ):
            self.assertIn(frag, route_n, msg=f"Router replica drifted from source: missing {frag}")

    def _simulate_router_route(self, logits: list[float], top_k: int):
        # Mirror Router::route in qwen4_prefill_fusion_fast.hpp.
        self.assertEqual(len(logits), 256)
        top = max(logits)
        exps = [math.exp(x - top) for x in logits]
        s = sum(exps)
        inv = 1.0 / s if s > 0.0 else 0.0
        v = [x * inv for x in exps]
        pe, pw, wsum = [], [], 0.0
        for _ in range(top_k):
            gm = max(max(v[i * 64:(i + 1) * 64]) for i in range(4))
            we = 256
            open_flag = True
            for i in range(4):
                hm_i = max(v[i * 64:(i + 1) * 64])
                if open_flag and (i == 3 or hm_i == gm):
                    cand = [idx for idx in range(i * 64, i * 64 + 64) if v[idx] == gm]
                    we = min(cand) if cand else 256
                    for idx in range(i * 64, i * 64 + 64):
                        if idx == we:
                            v[idx] = -1e38
                    open_flag = False
            pe.append(we)
            pw.append(gm)
            wsum += gm
        pw = [w / (wsum + 1e-20) for w in pw]
        return pe, pw

    def test_router_topk_ties_near_ties_uniqueness_and_normalization(self):
        for top_k in (6, 8):
            # Exact tie at boundary of top-k: 20 equal maxima -> lowest indices win in order.
            logits = [0.0] * 256
            logits[100] = 5.0
            logits[7] = 5.0
            logits[250] = 5.0
            pe, pw = self._simulate_router_route(logits, top_k)
            self.assertEqual(pe[:3], [7, 100, 250])
            self.assertEqual(len(set(pe)), top_k)
            self.assertTrue(all(0 <= e < 256 for e in pe))
            self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in pw))
            self.assertAlmostEqual(sum(pw), 1.0, places=5)

            # All 256 logits tied: greedy tie-break picks 0..top_k-1.
            pe, pw = self._simulate_router_route([1.5] * 256, top_k)
            self.assertEqual(pe, list(range(top_k)))
            self.assertAlmostEqual(sum(pw), 1.0, places=5)

            # Near-tie margins around expert 0..8 boundary and near-tie pair within 1e-6.
            logits = [float(i) * 0.01 for i in range(256)]
            logits[200] = logits[10] + 1e-6
            logits[201] = logits[10] - 1e-6
            pe, pw = self._simulate_router_route(logits, top_k)
            ref_order = sorted(range(256), key=lambda i: (-math.exp(logits[i] - max(logits)), i))[:top_k]
            self.assertEqual(pe, ref_order)
            self.assertEqual(len(set(pe)), top_k)

    def test_conv_alternating_fused_fallback_consumes_prior_state(self):
        # #606: old three-row conv state is consumed before last-three write across alternating
        # fused and fallback chunks with prior nonzero state, sharing the same conv_ptr buffer.
        lc = extract_block_after(GUARDS.fusion, "inline sycl::event launch_conv(")
        self.assertLess(lc.index("emit(q.parallel_for("), lc.index("ConvState<T>{"))

        conv_m = re.search(r"\bstruct Conv\s*\{", GUARDS.fusion)
        cb = GUARDS.fusion.index("{", conv_m.start())
        conv_body = GUARDS.fusion[cb + 1:matching_delim(GUARDS.fusion, cb, "{", "}")]
        conv_stores = list(re.finditer(r"block_store[^;]*;", conv_body))
        self.assertTrue(conv_stores)
        for m in conv_stores:
            self.assertIsNone(re.search(r"\bst\b", m.group(0)), msg="Conv must not write conv_state")

        gn = norm_ws(GUARDS.graph)
        self.assertIn(norm_ws("const qwen4_pf::Conv<8> conv{rk.d_qkvz, lw.ssm_conv1d, conv_ptr,"), gn)
        self.assertIn(norm_ws(
            "launch_conv1d_silu_l2norm_split_strided<128>(q, rk.d_qkvz, in_stride, lw.ssm_conv1d, conv_ptr,"), gn)

        # Wave-26Z default FP16 conv path (qwen4_gdn_v2::ConvF16) must also preserve read-only st before ConvState<hf>.
        step_hdr = strip_comments_keep_lines((FUSION_PATH.parent / "qwen4_gdn_step_fast.hpp").read_text())
        lc16 = extract_block_after(step_hdr, "inline sycl::event launch_conv(")
        self.assertLess(lc16.index("emit(q.parallel_for("), lc16.index("ConvState<hf>{"))
        conv16_m = re.search(r"\bstruct ConvF16\s*\{", step_hdr)
        self.assertIsNotNone(conv16_m)
        c16b = step_hdr.index("{", conv16_m.start())
        conv16_body = step_hdr[c16b + 1:matching_delim(step_hdr, c16b, "{", "}")]
        conv16_stores = list(re.finditer(r"block_store[^;]*;", conv16_body))
        self.assertTrue(conv16_stores)
        for m in conv16_stores:
            self.assertIsNone(re.search(r"\bst\b", m.group(0)), msg="ConvF16 must not write conv_state")
        self.assertIn(norm_ws("qwen4_gdn_v2::launch_conv(q, conv_v2, conv_ptr,"), gn)

        ops = strip_comments_keep_lines(OPS_PATH.read_text())
        ref_launch = extract_block_after(ops, "void launch_conv1d_silu_l2norm_split_strided(")
        ref_n = norm_ws(ref_launch)
        self.assertIn(norm_ws("if (M >= 16 && ring_n_slabs <= 1 && state_snaps == nullptr)"), ref_n)
        # Fallback main kernel also finishes before the st[0..2] tail overwrite on the in-order queue.
        self.assertLess(ref_n.index("Conv1dSiluL2NormSplitPrefillKernel<S_CONST>{"), ref_n.index("st[0]="))
        for i in range(3):
            self.assertIn(norm_ws(
                f"st[{i}] = qkvz_in[static_cast<size_t>(M - {3 - i}) * in_row_stride + c];"), ref_n)
        kern_n = norm_ws(extract_block_after(ops, "struct Conv1dSiluL2NormSplitPrefillKernel"))
        for s in ("if (m >= 3)", "s0 = st[0]; s1 = st[1]; s2 = st[2];",
                  "s0 = st[2]; s1 = qkvz_in[static_cast<size_t>(0) * in_row_stride + c];"):
            self.assertIn(norm_ws(s), kern_n, msg=s)

        # Basis-exact row-identity chain: negative indices -3, -2, -1 denote prior state[0..2].
        state = [("nonzero_prior_state", tap) for tap in range(3)]
        initial_state = list(state)
        base = 0
        schedule = [
            (63, "fallback"), (64, "fused"), (65, "fused"), (71, "fallback"),
            (72, "fused"), (73, "fallback"), (17, "fallback"), (128, "fused"),
            (129, "fused"), (33, "fallback"), (72, "fused"), (71, "fused"),
        ]
        modes_seen = set()
        for M, mode in schedule:
            rows = [("row", base + m) for m in range(M)]
            tap_row = lambda k: state[k + 3] if k < 0 else rows[k]
            modes_seen.add(mode)

            if mode == "fused":
                self.assertGreaterEqual(M, 64)
                R = 8
                for m0 in range(0, M, R):
                    # m0 == 0 loads st via select<32,3>; m0 > 0 reads rows m0-3..m0-1 from qkvz_in.
                    s = ([None, state[0], state[1], state[2]] if m0 == 0
                         else [None, rows[m0 - 3], rows[m0 - 2], rows[m0 - 1]])
                    for b in range(0, R, 4):
                        for j in range(4):
                            m = m0 + b + j
                            if m >= M:
                                continue
                            s[j] = rows[m]
                            ops_src = [s[(j + 1) & 3], s[(j + 2) & 3], s[(j + 3) & 3], s[j]]
                            expected = [tap_row(m - 3), tap_row(m - 2), tap_row(m - 1), rows[m]]
                            self.assertEqual(ops_src, expected, msg=(mode, M, m0, m))
            else:
                # M >= 16 branch of launch_conv1d_silu_l2norm_split_strided (conv_ring is False here).
                self.assertGreaterEqual(M, 16)
                for m in range(M):
                    if m >= 3:
                        src = [rows[m - 3], rows[m - 2], rows[m - 1]]
                    elif m == 2:
                        src = [state[2], rows[0], rows[1]]
                    elif m == 1:
                        src = [state[1], state[2], rows[0]]
                    else:
                        src = [state[0], state[1], state[2]]
                    self.assertEqual(src + [rows[m]],
                                     [tap_row(m - 3), tap_row(m - 2), tap_row(m - 1), rows[m]],
                                     msg=(mode, M, m))

            # State write happens only after every row m of the chunk consumed the prior state.
            state = [rows[M - 3], rows[M - 2], rows[M - 1]]
            base += M

        self.assertEqual(modes_seen, {"fused", "fallback"})
        self.assertNotEqual(state, initial_state)
        self.assertEqual(state, [("row", base - 3), ("row", base - 2), ("row", base - 1)])


if __name__ == "__main__":
    unittest.main()
