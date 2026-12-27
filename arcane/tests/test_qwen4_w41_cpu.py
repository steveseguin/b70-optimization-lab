#!/usr/bin/env python3
"""Wave-41 CPU contract gate for Qwen4-35B-A3B wide DC-GDN + batched GDN (Track B).

Standalone CPU-only unittest script (no GPU, no SYCL compile, no build.sh).
Without --require-track-a: always runs clean-fixture, mutation and self-hygiene tests, and reports
TRACK_A_PENDING notes (exit 0) if Track A's on-disk edits have not landed yet.
With --require-track-a (or W41_REQUIRE_TRACK_A=1): enforces every Wave-41 source contract on disk.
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
GRAPH_HEADER = MODELS / "qwen4_graph.hpp"
SPANS_HEADER = ROOT / "arcane" / "include" / "kernels" / "ssm" / "gdn_spans.hpp"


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
    """(body_start, body_end) of first function definition named `name`."""
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", code):
        open_p = code.find("(", m.start())
        try:
            close_p = _paren_end(code, open_p)
        except AssertionError:
            continue
        j = _skip_ws(code, close_p)
        # optional const / noexcept / override qualifiers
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


def _try_func_sig_and_body(code: str, name: str) -> tuple[str, str] | None:
    for m in re.finditer(r"\b" + re.escape(name) + r"\s*\(", code):
        open_p = code.find("(", m.start())
        try:
            close_p = _paren_end(code, open_p)
        except AssertionError:
            continue
        j = _skip_ws(code, close_p)
        while j < len(code) and code[j] not in "{;":
            j += 1
        if j < len(code) and code[j] == "{":
            return code[open_p:close_p], code[j:_brace_end(code, j)]
    return None


def _struct_body(code: str, name: str) -> str | None:
    m = re.search(r"\bstruct\s+" + re.escape(name) + r"\b[^{;]*\{", code)
    if not m:
        return None
    return code[m.end():_brace_end(code, m.end() - 1)]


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
                if ts <= pos < te:
                    tlo, thi = (ts + 1, te - 1) if code[ts:te].lstrip().startswith("{") else (ts, te)
                    return walk(tlo, thi, guards + [cond], defs)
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
                m_def = re.match(r"\s*(?:const\s+)?(?:bool|auto)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", stmt)
                if m_def:
                    defs[m_def.group(1)] = m_def.group(2).strip()
            i = semi + 1
        return guards, defs

    return walk(0, len(code), [], {})


# ---------------------------------------------------------------------------
# C++ scalar / ternary expression evaluation for guards & slab-count rules.
# ---------------------------------------------------------------------------

def _inline_defs(cond: str, defs: dict[str, str]) -> str:
    out = cond
    for _ in range(8):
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


def _ternary_to_py(expr: str) -> str:
    """Convert C++ ternary/&&/||/! scalar expression to Python (paren/ternary aware)."""
    s = expr.strip()
    # Strip fully enclosing outer parens.
    while s.startswith("(") and _paren_end(s, 0) == len(s):
        s = s[1:-1].strip()
    # Find top-level '?' and matching ':' (nested ternaries in between).
    depth = 0
    q_pos = -1
    i = 0
    while i < len(s):
        c = s[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "?" and depth == 0:
            if q_pos == -1:
                q_pos = i
            else:
                # nested '?': track via separate stack below instead
                pass
        i += 1
    if "?" in s and _has_top_qmark(s):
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
    out = re.sub(r"\bnullptr\b", "0", out)
    return out


def _has_top_qmark(s: str) -> bool:
    return _top_qmark_pos(s) != -1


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


def eval_int_expr(expr: str, bindings: dict) -> int:
    py = _ternary_to_py(expr)
    py = re.sub(r"\b(?:static_cast|reinterpret_cast)\s*<\s*\w+\s*>\s*\(", "(", py)
    return int(eval(compile(py, "<cpp-expr>", "eval"), {"__builtins__": {}}, dict(bindings)))  # noqa: S307


def eval_guard_bool(cond: str, defs: dict[str, str], bindings: dict) -> bool:
    c = _inline_defs(cond, defs)
    c = re.sub(r"\baccepted\s*\[[^\]]*\]", "(k_s)", c)
    c = re.sub(r"\bdrafted\s*\[[^\]]*\]", "(M_s)", c)
    py = _ternary_to_py(c)
    env = dict(bindings)
    # Any leftover unknown identifier becomes False/0 so auxiliary guards default conservatively.
    py_ids = set(re.findall(r"\b[A-Za-z_]\w*\b", py)) - {"and", "or", "not", "True", "False"}
    for name in py_ids:
        if name not in env:
            env[name] = False
    return bool(eval(compile(py, "<cpp-guard>", "eval"), {"__builtins__": {}}, env))  # noqa: S307


def _host_only_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) line-offset spans excluded when B70_SHARED_HOST_ONLY is defined."""
    lines = text.splitlines(keepends=True)
    spans: list[tuple[int, int]] = []
    stack: list[tuple[str, int]] = []  # (kind, start_offset)
    off = 0
    for ln in lines:
        s = ln.strip()
        m = re.match(r"^#\s*(ifndef|ifdef|if)\b(.*)", s)
        if m:
            directive, rest = m.group(1), m.group(2)
            is_ho = bool(re.search(r"\bB70_SHARED_HOST_ONLY\b", rest)) and (
                directive == "ifndef" or directive == "if" and "!" in rest
            )
            stack.append(("ho" if is_ho else "other", off))
        elif re.match(r"^#\s*endif\b", s):
            if stack:
                kind, start_off = stack.pop()
                if kind == "ho":
                    spans.append((start_off, off + len(ln)))
        off += len(ln)
    return spans


def _inside_spans(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(lo <= pos < hi for lo, hi in spans)


# ---------------------------------------------------------------------------
# Track-A contract checkers (pure functions returning error lists).
# ---------------------------------------------------------------------------

def env_default_true_ok(code: str, env: str) -> bool:
    e = re.escape(env)
    if re.search(rf'env_flag\s*\(\s*"{e}"\s*,\s*true\s*\)', code):
        return True
    if re.search(rf'env_\w*\s*\(\s*"{e}"\s*,\s*true\s*\)', code):
        return True
    if f'getenv("{env}")' in code and ("s[0] == '0'" in code or '"0") != 0' in code or '"0") == 0' in code):
        return True
    return False


def check_graph_w41_flags_and_slabs(graph_text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(graph_text)
    comp = compact_code(graph_text)
    if not preproc_balanced(graph_text):
        fails.append("qwen4_graph.hpp preprocessor imbalance")

    if "wide_dcgdn_on" not in code:
        fails.append("missing wide_dcgdn_on flag/member in qwen4_graph.hpp")
    if not env_default_true_ok(code, "B70_WIDE_DCGDN"):
        fails.append("B70_WIDE_DCGDN missing or not default-true rollback flag")
    if not env_default_true_ok(code, "B70_WIDE_GDN_BATCH"):
        fails.append("B70_WIDE_GDN_BATCH missing or not default-true rollback flag")
    if '"B70_DCGDN"' not in code and "env_flag(\"B70_DCGDN\"" not in code:
        fails.append("B70_DCGDN env flag reference missing")
    if "slot_ssm_slab" not in code:
        fails.append("slot_ssm_slab per-slot active SSM slab tracker missing")
    if "slot_ssm_slab_idx" not in code:
        fails.append("slot_ssm_slab_idx SSM slab index helper/local missing")

    # n_ssm_slabs = (dcgdn_on || wide_dcgdn_on) ? 2 : n_state_slabs (or equivalent truth table).
    assigns = re.findall(r"\bn_ssm_slabs\s*=\s*([^;]+);", code)
    if not assigns:
        fails.append("no n_ssm_slabs assignment found")
    else:
        ok_rule = False
        ns_values = [3, 8, 16]  # distinct from 2 so constant-2 cannot pass
        for rhs in assigns:
            if "wide_dcgdn_on" not in rhs or "dcgdn_on" not in rhs or "n_state_slabs" not in rhs:
                continue
            good = True
            for d in (False, True):
                for w in (False, True):
                    for ns in ns_values:
                        expected = 2 if (d or w) else ns
                        try:
                            got = eval_int_expr(rhs, {"dcgdn_on": d, "wide_dcgdn_on": w, "n_state_slabs": ns})
                        except Exception as e:
                            good = False
                            break
                        if got != expected:
                            good = False
                            break
                    if not good:
                        break
            if good:
                ok_rule = True
                break
        if not ok_rule:
            fails.append("n_ssm_slabs assignment does not equal (dcgdn_on || wide_dcgdn_on) ? 2 : n_state_slabs")
    if "wide_dcgdn_on" not in comp:
        fails.append("compact graph missing wide_dcgdn_on")
    return fails


def check_single_slot_target(graph_text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(graph_text)
    body = _struct_body(code, "SingleSlotTarget")
    if body is None:
        return ["SingleSlotTarget struct not found"]
    bc = compact_code(body)
    if not re.search(r"\bint\s+state_slab\b", body):
        fails.append("SingleSlotTarget missing state_slab (conv slab) field")
    if not re.search(r"\bint\s+ssm_slab\b", body):
        fails.append("SingleSlotTarget missing dedicated int ssm_slab field")
    if "slab_or(" not in bc and "slab_or" not in bc:
        fails.append("SingleSlotTarget missing slab_or conv accessor")
    if "ssm_slab_or" not in bc:
        fails.append("SingleSlotTarget missing ssm_slab_or accessor/field")

    # Functional evaluation of slab_or and ssm_slab_or if they are methods with simple return bodies.
    sm = re.search(r"\bssm_slab_or\s*\([^)]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{([^}]*)\}", body)
    if sm and "return" in sm.group(1):
        ret = sm.group(1).strip()
        mret = re.search(r"\breturn\s+([^;]+);", ret)
        if mret:
            expr = mret.group(1)
            # Expected separation: when ssm_slab != -1 and differs from state_slab, uses ssm_slab.
            got_diff = None
            got_fallback = None
            try:
                # Parameter name in ssm_slab_or(active) may vary; bind common names.
                p_sig = re.search(r"\bssm_slab_or\s*\(([^)]*)\)", body)
                pname = "active_ssm"
                if p_sig:
                    ids = re.findall(r"[A-Za-z_]\w*", p_sig.group(1))
                    if ids:
                        pname = ids[-1]
                base_env = {pname: 0, "active": 0, "active_ssm": 0, "ssm_slab": 5, "state_slab": 1}
                got_diff = eval_int_expr(expr, base_env)
                base_env2 = dict(base_env)
                base_env2["ssm_slab"] = -1
                base_env2[pname] = 7
                got_fallback = eval_int_expr(expr, base_env2)
            except Exception:
                got_diff = got_fallback = None
            if got_diff is not None and got_diff != 5:
                fails.append("SingleSlotTarget::ssm_slab_or ignores dedicated ssm_slab when set")
            if got_fallback is not None and got_fallback != 7:
                fails.append(f"SingleSlotTarget::ssm_slab_or unexpected fallback value {got_fallback} (expected 7) when ssm_slab < 0")
    return fails


def check_slab_separation(graph_text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(graph_text)

    # (a) slot_chunk_pass_xmx indexes SSM slab separately from conv slab.
    b = _try_func_body(code, "slot_chunk_pass_xmx")
    if b is None:
        fails.append("slot_chunk_pass_xmx function not found")
    else:
        bc = compact_code(b)
        if "slot_ssm_slab" not in bc and "ssm_slab_idx" not in bc and re.search(r"\bssm_slab\b", b) is None:
            fails.append("slot_chunk_pass_xmx does not reference separate SSM slab index")
        # Must pass ssm slab into SingleSlotTarget (3+ aggregate args incl. ssm, or named .ssm_slab assignment).
        has_3field_init = False
        for m in re.finditer(r"SingleSlotTarget\s*(?:\w+\s*)?\{([^{}]*)\}", bc):
            parts = _split_brace_args(m.group(1))
            if len(parts) >= 3 and any("ssm" in p for p in parts[2:]):
                has_3field_init = True
        if not has_3field_init and ".ssm_slab=" not in bc and "target.ssm_slab" not in bc:
            fails.append("slot_chunk_pass_xmx does not pass a dedicated SSM slab into SingleSlotTarget")
        # pos==0 SSM state zeroing must not key off conv state_slab alone.
        for mm in re.finditer(r"\bssm_at\s*\(", b):
            op = b.find("(", mm.start())
            args = _split_call_args(b, op)
            if len(args) >= 2 and "ssm_snap_stride" in args[1]:
                clean_arg = args[1].replace("ssm_snap_stride", "")
                if "ssm" not in clean_arg:
                    fails.append("slot_chunk_pass_xmx SSM slab offset uses non-SSM slab variable")

    # (b) visit_rank_snapshot_slices separates c_slab (conv) from s_slab (ssm).
    sb = _try_func_sig_and_body(code, "visit_rank_snapshot_slices")
    if sb is None:
        fails.append("visit_rank_snapshot_slices function not found")
    else:
        sig, body = sb
        if not re.search(r"\bssm_slab(?:_idx)?\b\s*(?:=[^,)]+)?\s*(?:,|\))", sig):
            fails.append("visit_rank_snapshot_slices signature lacks separate ssm_slab parameter")
        m_c = re.search(r"\bc_slab\s*=\s*[^;]+;", body)
        m_s = re.search(r"\bs_slab\s*=\s*[^;]+;", body)
        if not m_c:
            fails.append("visit_rank_snapshot_slices missing c_slab conv slab computation")
        if not m_s or "ssm_slab" not in m_s.group(0):
            fails.append("visit_rank_snapshot_slices s_slab is not derived from separate ssm_slab parameter")
        if not re.search(r"ssm_at\s*\([^;]*\bs_slab\b", body) and not re.search(r"d_ssm_state_slab\s*\+[^;]*\bs_slab\b", body):
            fails.append("visit_rank_snapshot_slices SSM snapshot slice does not index by s_slab")

    # (c) save_slot_host_snapshot passes a separate ssm slab into save_host_snapshot (or uses slot_ssm_slab).
    hs = _try_func_body(code, "save_slot_host_snapshot")
    if hs is None:
        fails.append("save_slot_host_snapshot function not found")
    else:
        found_sep_call = False
        for mm in re.finditer(r"\bsave_host_snapshot\s*\(", hs):
            op = hs.find("(", mm.start())
            args = _split_call_args(hs, op)
            if len(args) >= 5 and any("ssm" in a for a in args[4:]):
                found_sep_call = True
        if not found_sep_call:
            fails.append("save_slot_host_snapshot does not pass slot SSM slab separately to save_host_snapshot")

    # (d) restore_slot_host_snapshot passes separate conv (n_state_slabs) and SSM (n_ssm_slabs) slabs.
    rs = _try_func_body(code, "restore_slot_host_snapshot")
    if rs is None:
        fails.append("restore_slot_host_snapshot function not found")
    else:
        found_sep_restore = False
        for mm in re.finditer(r"\brestore_snapshot_ranks\s*\(", rs):
            op = rs.find("(", mm.start())
            args = _split_call_args(rs, op)
            if (len(args) >= 4
                    and "n_state_slabs" in args[1]
                    and "n_ssm_slabs" in args[2]
                    and "n_state_slabs" not in args[2]):
                found_sep_restore = True
        if not found_sep_restore:
            fails.append("restore_slot_host_snapshot does not pass separate n_state_slabs and n_ssm_slabs to restore_snapshot_ranks")
    return fails


def _split_brace_args(inner: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, c in enumerate(inner):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(inner[start:i])
            start = i + 1
    tail = inner[start:]
    if tail or parts:
        parts.append(tail)
    return parts


def check_replay_rows(graph_text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(graph_text)
    comp = compact_code(code)
    if "gdn_replay_rows" not in code:
        fails.append("gdn_replay_rows identifier missing (d_gdn_replay_buf sizing/stride)")

    stride_exprs = re.findall(r"\bgdn_replay_layer_stride\s*=\s*([^;]+);", code)
    if not stride_exprs or not any("gdn_replay_rows" in e for e in stride_exprs):
        fails.append("gdn_replay_layer_stride is not sized with gdn_replay_rows")

    # Replay row slicing for q/k/v/g/beta must use gdn_replay_rows (or a variable derived from it), not MV_MAX,
    # when wide_dcgdn_on makes replay rows wider than MV_MAX.
    ok_slice = False
    checked_bodies = 0
    slice_helper = _try_func_body(code, "gdn_replay_slice")
    if slice_helper is not None:
        checked_bodies += 1
        sc = compact_code(slice_helper)
        has_rows = "gdn_replay_rows" in sc
        uses_mv_max = "MV_MAX" in sc
        has_sub_offsets = (
            re.search(r"\brows\s*\*\s*qk_dim|\bgdn_replay_rows\b[^;]*qk_dim", slice_helper) is not None
            and re.search(r"\brows\s*\*\s*v_dim_loc|\bgdn_replay_rows\b[^;]*v_dim_loc", slice_helper) is not None
            and re.search(r"\brows\s*\*\s*hv_local|\bgdn_replay_rows\b[^;]*hv_local", slice_helper) is not None
        )
        if has_rows and not uses_mv_max and has_sub_offsets:
            ok_slice = True
        else:
            fails.append("gdn_replay_slice must derive q/k/v/g/beta offsets from gdn_replay_rows without MV_MAX")

    for m in re.finditer(r"\b(?:replay_gdn_rank|replay_wide_gdn\w*|replay_gdn_wide\w*)\s*\(", code):
        op = code.find("(", m.start())
        j = _skip_ws(code, _paren_end(code, op))
        while j < len(code) and code[j] not in "{;":
            j += 1
        if j >= len(code) or code[j] != "{":
            continue
        body = code[j:_brace_end(code, j)]
        if "d_gdn_replay_buf" not in body or "beta_buf" not in body:
            continue
        checked_bodies += 1
        bc = compact_code(body)
        if "gdn_replay_rows" in bc and "MV_MAX" not in bc:
            ok_slice = True
        else:
            fails.append("d_gdn_replay_buf q/k/v/g/beta offsets still hardcode MV_MAX instead of gdn_replay_rows")
    if checked_bodies == 0 or not ok_slice:
        fails.append("no valid gdn_replay_rows-based replay slicing implementation found (gdn_replay_slice or replay_*_rank)")
    return fails


def _advance_guard_bindings(m_val: int, k_val: int) -> dict:
    return {
        "M_s": m_val, "k_s": k_val, "ms": m_val, "ks": k_val,
        "M": m_val, "k": k_val, "m": m_val, "rows": m_val,
        "M_ver": m_val, "M_ver_rows": m_val, "m_ver": m_val,
        "k_accept": k_val, "k_acc": k_val, "kaccepted": k_val, "n_acc": k_val,
        "out_accepted": k_val, "out_drafted": m_val,
        "b": 0, "slot": 0, "s": 0, "first": 0,
        "n_ssm_slabs": 2, "n_state_slabs": 16, "wide_dcgdn_on": True, "dcgdn_on": False,
    }


def check_advance_wide_slots(graph_text: str) -> list[str]:
    fails: list[str] = []
    code = strip_cpp_comments(graph_text)
    body = _try_func_body(code, "advance_wide_slots")
    if body is None:
        return ["advance_wide_slots function not found"]
    flips = list(re.finditer(r"slot_ssm_slab\s*\[[^\]]*\]\s*(?:\^\s*=\s*1|=[^;]*\^\s*1\b)", body))
    if not flips:
        return ["advance_wide_slots has no slot_ssm_slab[...] ^= 1 slab flip"]

    must_flip = [(2, 2), (4, 4), (8, 8), (16, 16)]
    must_not_flip = [(1, 1), (8, 7), (8, 1), (2, 1), (8, 0), (3, 2)]
    any_flip_ok_full = False
    for fm in flips:
        guards, defs = enclosing_guards(body, fm.start())
        guard_conj = " && ".join("(" + g + ")" for g in guards) if guards else "true"
        full_ok = True
        for mv, kv in must_flip:
            try:
                if not eval_guard_bool(guard_conj, defs, _advance_guard_bindings(mv, kv)):
                    full_ok = False
                    break
            except Exception:
                full_ok = False
                break
        no_flip_ok = True
        for mv, kv in must_not_flip:
            try:
                if eval_guard_bool(guard_conj, defs, _advance_guard_bindings(mv, kv)):
                    no_flip_ok = False
                    break
            except Exception:
                no_flip_ok = False
                break
        if full_ok:
            any_flip_ok_full = True
        if not no_flip_ok:
            fails.append("advance_wide_slots flips slot_ssm_slab on M_s==1 or partial accept (guard=" + guard_conj.strip() + ")")
    if not any_flip_ok_full:
        fails.append("advance_wide_slots never flips slot_ssm_slab on full accept M_s>=2 && k_s==M_s")
    return fails


def check_graph_all(graph_text: str) -> list[str]:
    fails: list[str] = []
    fails += check_graph_w41_flags_and_slabs(graph_text)
    fails += check_single_slot_target(graph_text)
    fails += check_slab_separation(graph_text)
    fails += check_replay_rows(graph_text)
    fails += check_advance_wide_slots(graph_text)
    return fails


def check_spans_header(spans_text: str | None) -> list[str]:
    fails: list[str] = []
    if spans_text is None:
        return ["gdn_spans.hpp not found"]
    if not preproc_balanced(spans_text):
        fails.append("gdn_spans.hpp preprocessor imbalance")
    code = strip_cpp_comments(spans_text)
    comp = compact_code(spans_text)
    ho_spans = _host_only_spans(spans_text)
    if not ho_spans:
        fails.append("gdn_spans.hpp lacks B70_SHARED_HOST_ONLY guard for SYCL kernel/launcher code")

    # Kernel / SYCL launch code must be inside host-only exclusion; pack must be outside it.
    gpos = comp.find("grf_size<128>")
    if gpos < 0:
        fails.append("gdn_spans.hpp missing grf_size<128>")
    if "grf_size<256>" in comp:
        fails.append("gdn_spans.hpp contains forbidden grf_size<256>")

    # Map compact offsets approximately by searching raw stripped code for SYCL kernel markers.
    for marker in ("sycl::nd_item", "parallel_for"):
        for m in re.finditer(re.escape(marker), code):
            if not _inside_spans(m.start(), ho_spans):
                fails.append(f"{marker} outside B70_SHARED_HOST_ONLY guard in gdn_spans.hpp")
                break
    if not _host_only_spans(spans_text) or ("#ifndef B70_SHARED_HOST_ONLY" not in code and "#ifndefB70_SHARED_HOST_ONLY" not in comp and not re.search(r"#\s*ifndef\s+B70_SHARED_HOST_ONLY", code)):
        if "#ifndef B70_SHARED_HOST_ONLY" not in code and not re.search(r"#\s*if\s*!defined\s*\(\s*B70_SHARED_HOST_ONLY", code):
            fails.append("gdn_spans.hpp missing #ifndef B70_SHARED_HOST_ONLY directive")

    pack_span = _try_func_span(code, "pack")
    if pack_span is None:
        fails.append("gdn_spans.hpp pack() host function missing")
    elif _inside_spans(pack_span[0], ho_spans):
        fails.append("pack() must remain outside B70_SHARED_HOST_ONLY exclusion for host tests")

    if "2050" in comp:
        fails.append("gdn_spans.hpp still carries legacy pos > 2050 cap on Wave-41 wide packer")

    if "sycl::half" not in code and not re.search(r"\bhalf\b", code):
        fails.append("gdn_spans.hpp lacks sycl::half state support")
    if "float" not in code:
        fails.append("gdn_spans.hpp lacks float state support")
    if "state_f16" not in comp and "sycl::half" not in comp and "half" not in comp:
        fails.append("gdn_spans.hpp batched launch does not select float vs half state")

    if "dc_mode" not in code:
        fails.append("gdn_spans.hpp missing dc_mode support")
    if "final_only_dst" not in code:
        fails.append("gdn_spans.hpp missing final_only_dst support")
    if not re.search(r"\b[A-Za-z_]\w*replay\w*\s*\(", code, re.I) and not re.search(r"\breplay\s*\(", code, re.I):
        fails.append("gdn_spans.hpp lacks batched partial-accept replay packer/launcher")
    return fails


def _scan_source_texts() -> dict[str, str]:
    out: dict[str, str] = {}
    seen_real: set[Path] = set()
    roots = [SRC_DIR, ROOT / "arcane" / "include", ROOT / "arcane" / "tools"]
    for base in roots:
        if not base.is_dir():
            continue
        for ext in ("*.cpp", "*.hpp", "*.cc", "*.h"):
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
                if rel.endswith("include/gdn_spans.hpp") and "kernels/ssm" not in rel:
                    continue  # flat symlink alias to the header itself
                try:
                    out[rel] = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    pass
    return out


def check_single_tu_include(file_texts: dict[str, str]) -> list[str]:
    fails: list[str] = []
    graph_includes = False
    for rel, txt in sorted(file_texts.items()):
        norm = rel.replace("\\", "/")
        if norm.endswith("/gdn_spans.hpp") or norm == "gdn_spans.hpp":
            continue
        if re.search(r'#\s*include\s*[<"](?:[^>"]*/)?gdn_spans\.hpp[>"]', strip_cpp_comments(txt)):
            is_graph = norm.endswith("models/qwen4_graph.hpp") or norm == "qwen4_graph.hpp"
            is_test = norm.startswith("arcane/tests/") or norm.startswith("tests/") or "/tests/" in norm
            if is_graph:
                graph_includes = True
            elif not is_test:
                fails.append(f"{rel} includes gdn_spans.hpp (only qwen4_graph.hpp and arcane/tests allowed)")
    if not graph_includes:
        fails.append("models/qwen4_graph.hpp must include gdn_spans.hpp (single intended production consumer missing)")
    return fails


def run_all_track_a_checks(graph_text: str, spans_text: str | None,
                           file_texts: dict[str, str] | None = None) -> list[str]:
    fails: list[str] = []
    fails += [f"graph: {e}" for e in check_graph_all(graph_text)]
    fails += [f"spans: {e}" for e in check_spans_header(spans_text)]
    if file_texts is None:
        file_texts = _scan_source_texts()
    fails += [f"single_tu: {e}" for e in check_single_tu_include(file_texts)]
    return fails


# ---------------------------------------------------------------------------
# Synthetic clean fixtures + pure-Python reference model (no GPU, no C++ build).
# ---------------------------------------------------------------------------

FIXTURE_GRAPH = r"""
#include "qwen4_wide_verify_xmx.hpp"
#include "gdn_spans.hpp"

class Qwen4Graph {
    int n_state_slabs = 8;
    int n_ssm_slabs = 1;
    bool dcgdn_on = false;
    bool wide_dcgdn_on = false;
    bool wide_gdn_batch_on = true;
    std::array<int, 8> slot_active_slab{};
    std::array<int, 8> slot_ssm_slab{};
    int MV_MAX = 8;

    int slot_ssm_slab_idx(int slot) const {
        return slot * n_ssm_slabs + slot_ssm_slab[slot];
    }

    struct SingleSlotTarget {
        int slot = 0;
        int state_slab = -1;
        int ssm_slab = -1;
        int slab_or(int active) const { return state_slab < 0 ? active : state_slab; }
        int ssm_slab_or(int active_ssm) const { return ssm_slab < 0 ? active_ssm : ssm_slab; }
    };

    void init_flags(int wide_slots) {
        dcgdn_on = (wide_slots == 1) && env_flag("B70_DCGDN", true);
        wide_dcgdn_on = (wide_slots > 1) && env_flag("B70_WIDE_DCGDN", true);
        const bool wide_gdn_batch_on_local = env_flag("B70_WIDE_GDN_BATCH", true);
        (void)wide_gdn_batch_on_local;
        n_ssm_slabs = (dcgdn_on || wide_dcgdn_on) ? 2 : n_state_slabs;
    }

    void allocate_replay() {
        const int gdn_replay_rows = wide_dcgdn_on ? 64 : MV_MAX;
        gdn_replay_layer_stride = static_cast<size_t>(gdn_replay_rows) * (2 * qk_dim + v_dim_loc + 2 * hv_local);
        rk.d_gdn_replay_buf = devs[r].alloc_dev<float>(n_rec_layers * gdn_replay_layer_stride);
    }

    void slot_chunk_pass_xmx(int slot, int pos, const int32_t* toks, int rows, bool skip_head) {
        const bool spec = wide_spec_layout();
        const int state_slab = spec ? slot * n_state_slabs + slot_active_slab[slot] : slot;
        const int ssm_slab = (dcgdn_on || wide_dcgdn_on)
            ? slot * n_ssm_slabs + slot_ssm_slab[slot] : state_slab;
        if (pos == 0) {
            const size_t slab = static_cast<size_t>(state_slab);
            const size_t ssm_idx = static_cast<size_t>(ssm_slab);
            q.memset(rk.d_conv_state_slab + slab * conv_snap_stride, 0, conv_snap_stride * sizeof(float));
            q.memset(ssm_at(rk.d_ssm_state_slab, ssm_idx * ssm_snap_stride), 0, ssm_snap_stride * ssm_bytes());
        }
        run_prefill_chunk(toks, rows, pos, !skip_head, nullptr, df2_skip, SingleSlotTarget{slot, state_slab, ssm_slab});
    }

    size_t visit_rank_snapshot_slices(int r, int pos, bool has_mtp_state, int df2_lo, int df2_hi,
                                      bool capture_mode, Fn&& fn, int slot = 0, int state_slab = -1,
                                      int ssm_slab = -1) {
        if (n_rec_layers > 0) {
            const int c_slab = (state_slab >= 0) ? state_slab : (capture_mode ? rk.active_conv_slab : 0);
            const int s_slab = (ssm_slab >= 0) ? ssm_slab : (capture_mode ? rk.active_ssm_slab : 0);
            emit(rk.d_conv_state_slab + static_cast<size_t>(c_slab) * conv_snap_stride,
                 conv_snap_stride * sizeof(float), false);
            emit(ssm_at(rk.d_ssm_state_slab, size_t(s_slab) * ssm_snap_stride),
                 ssm_snap_stride * ssm_bytes(), false);
        }
        return off;
    }

    bool save_slot_host_snapshot(int slot, int32_t next_tok, size_t protected_prefix_len) {
        const int state_slab = wide_spec_layout() ? slot * n_state_slabs + slot_active_slab[slot] : slot;
        const int ssm_slab = wide_spec_layout() ? slot_ssm_slab_idx(slot) : slot;
        return save_host_snapshot(next_tok, protected_prefix_len, slot, state_slab, ssm_slab);
    }

    void restore_slot_host_snapshot(int slot, const HostCacheEntry& entry) {
        const bool spec = wide_spec_layout();
        restore_snapshot_ranks(slot, spec ? slot * n_state_slabs : slot, spec ? slot * n_ssm_slabs : slot, entry);
    }

    GdnReplaySlice gdn_replay_slice(const RankState& rk, const LayerShard& lw) const {
        const size_t rows = static_cast<size_t>(gdn_replay_rows);
        float* q = rk.d_gdn_replay_buf + static_cast<size_t>(lw.rec_idx) * gdn_replay_layer_stride;
        float* k = q + rows * qk_dim;
        float* v = k + rows * qk_dim;
        float* g = v + rows * v_dim_loc;
        return {q, k, v, g, g + rows * hv_local};
    }

    void replay_gdn_rank(int r, int k) {
        for (int l = 0; l < n_trunk; ++l) {
            float* rp = rk.d_gdn_replay_buf + static_cast<size_t>(lw.rec_idx) * gdn_replay_layer_stride;
            float* q_buf = rp;
            float* k_buf = q_buf + static_cast<size_t>(gdn_replay_rows) * qk_dim;
            float* v_buf = k_buf + static_cast<size_t>(gdn_replay_rows) * qk_dim;
            float* g_buf = v_buf + static_cast<size_t>(gdn_replay_rows) * v_dim_loc;
            float* beta_buf = g_buf + static_cast<size_t>(gdn_replay_rows) * hv_local;
            ScopedProfSink _(pr, "mtp_gdn_replay", 0.0);
            launch_replay(q, q_buf, k_buf, v_buf, g_buf, beta_buf, k);
        }
    }

    void advance_wide_slots(const int32_t* tokens, const int32_t* slots, const int32_t* positions,
                            const int* offsets, const int* accepted, const int* m_rows, int B) {
        for (int b = 0; b < B; ++b) {
            const int slot = slots[offsets[b]];
            const int k_s = accepted[b];
            const int M_s = m_rows[slot];
            slot_active_slab[slot] = (slot_active_slab[slot] + k_s) % n_state_slabs;
            if (n_ssm_slabs == 2 && wide_dcgdn_on) {
                if (M_s >= 2 && k_s == M_s) {
                    slot_ssm_slab[slot] ^= 1;
                } else if (M_s >= 2 && k_s < M_s) {
                    replay_slot_ssm(slot, k_s, M_s);
                }
            }
        }
        wide_state_dirty = true;
    }
};
"""


FIXTURE_SPANS = r"""
#pragma once
#include <cstdint>
#ifndef B70_SHARED_HOST_ONLY
#include "xe2_gdn_fused.hpp"
#endif

namespace b70::m7::gdn {
enum DcMode { kRing = 0, kDeferredCommit = 1, kReplay = 2 };
struct Span { uint8_t first, rows, slot, active; };
struct Batch { Span spans[16]{}; int count = 0, longest = 0; int dc_mode = 0; };

// Host-only Wave-41 wide packer: supports pos beyond 2050, partial-accept spans and DC-GDN slabs.
inline bool pack(Batch& out, const int32_t* slots, const int32_t* pos, int M,
                 const int* active, int capacity, int slabs, int dc_mode = 1) {
    if (!slots || !pos || !active || M < 1 || M > 64 || capacity < 1 || slabs < 1) return false;
    Batch next{};
    next.dc_mode = dc_mode;
    for (int first = 0; first < M;) {
        const int s = slots[first];
        if (s < 0 || s >= capacity || pos[first] < 0) return false;
        int end = first + 1;
        while (end < M && slots[end] == s) ++end;
        const int n = end - first;
        next.spans[next.count++] = {uint8_t(first), uint8_t(n), uint8_t(s), uint8_t(active[s])};
        if (n > next.longest) next.longest = n;
        first = end;
    }
    out = next;
    return true;
}

// Batched partial-accept replay packer: first k_s rows of each slot's replay buffer from active SSM slab.
inline bool pack_replay(Batch& out, const int32_t* slots, const int32_t* k_accept, int B,
                        int replay_rows, int slabs) {
    if (!slots || !k_accept || replay_rows < 2) return false;
    Batch next{};
    next.dc_mode = 2;
    for (int b = 0; b < B; ++b) {
        const int k_s = k_accept[b];
        if (k_s < 1 || k_s > replay_rows) return false;
        next.spans[next.count++] = {uint8_t(b), uint8_t(k_s), uint8_t(slots[b]), uint8_t(0)};
    }
    out = next;
    return true;
}

#ifndef B70_SHARED_HOST_ONLY
template<int S, typename State = float>
struct Grid {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        State* dst = base.final_only_dst;
        (void)dst; (void)it;
    }
    gf::StepArgs base;
};

template<int S>
inline bool try_launch(sycl::queue& q, const gf::Plan& p, gf::StepArgs base,
                       const int32_t* slots, const int32_t* pos, int M,
                       const int* active, int capacity, int dc_mode = 1) {
    Batch batch;
    if (!pack(batch, slots, pos, M, active, capacity, base.ssm_ring_n, dc_mode)) return false;
    auto run = [&]<typename State>() {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(batch.count, 1), Grid<S, State>{base});
        });
    };
    if (base.state_f16) run.template operator()<sycl::half>();
    else run.template operator()<float>();
    return true;
}

template<int S>
inline bool try_launch_replay(sycl::queue& q, const gf::Plan& p, gf::StepArgs base,
                              const int32_t* slots, const int32_t* k_accept, int B, int replay_rows) {
    Batch batch;
    if (!pack_replay(batch, slots, k_accept, B, replay_rows, base.ssm_ring_n)) return false;
    return true;
}
#endif
} // namespace b70::m7::gdn
"""


class Qwen4W41CpuTests(unittest.TestCase):
    def test_pure_python_slab_and_flip_model(self) -> None:
        for d in (False, True):
            for w in (False, True):
                for ns in (4, 8, 16):
                    expected = 2 if (d or w) else ns
                    self.assertEqual(eval_int_expr("(dcgdn_on || wide_dcgdn_on) ? 2 : n_state_slabs",
                                                   {"dcgdn_on": d, "wide_dcgdn_on": w, "n_state_slabs": ns}), expected)
        # Guard model for advance_wide_slots flip condition.
        cond = "(n_ssm_slabs == 2 && wide_dcgdn_on) && (M_s >= 2 && k_s == M_s)"
        for mv, kv in [(2, 2), (8, 8)]:
            self.assertTrue(eval_guard_bool(cond, {}, _advance_guard_bindings(mv, kv)))
        for mv, kv in [(1, 1), (8, 7), (8, 1), (2, 1)]:
            self.assertFalse(eval_guard_bool(cond, {}, _advance_guard_bindings(mv, kv)))

    def test_clean_fixtures_pass_all_contract_checks(self) -> None:
        self.assertTrue(preproc_balanced(FIXTURE_GRAPH))
        self.assertTrue(preproc_balanced(FIXTURE_SPANS))
        self.assertEqual(check_graph_all(FIXTURE_GRAPH), [])
        self.assertEqual(check_spans_header(FIXTURE_SPANS), [])
        files = {
            "arcane/src/models/qwen4_tu.cpp": '#include "qwen4_graph.hpp"\n',
            "arcane/src/models/qwen4_graph.hpp": FIXTURE_GRAPH,
            "arcane/tests/test_gdn_spans_host.cpp": '#include "gdn_spans.hpp"\n',
            "arcane/src/models/other.cpp": 'int other = 0;\n',
        }
        self.assertEqual(check_single_tu_include(files), [])
        self.assertEqual(run_all_track_a_checks(FIXTURE_GRAPH, FIXTURE_SPANS, files), [])

    def test_alternate_guard_styles_accepted(self) -> None:
        # Local bool full = M_s >= 2 && k_s == M_s resolved through enclosing_guards local defs.
        g2 = FIXTURE_GRAPH.replace(
            "if (M_s >= 2 && k_s == M_s) {",
            "const bool full_slab = (M_s >= 2 && k_s == M_s);\n                if (full_slab) {",
        )
        self.assertEqual(check_advance_wide_slots(g2), [])
        # Helper slot_ssm_slab_idx used inside slot_chunk_pass_xmx SSM index.
        g3 = FIXTURE_GRAPH.replace(
            "? slot * n_ssm_slabs + slot_ssm_slab[slot] : state_slab;",
            "? slot_ssm_slab_idx(slot) : state_slab;",
        )
        self.assertEqual(check_slab_separation(g3), [])

    def test_mutations_caught(self) -> None:
        def must_fail(label: str, errs: list[str]) -> None:
            self.assertTrue(errs, f"MUTATION NOT CAUGHT: {label}")

        def mut(text: str, old: str, new: str) -> str:
            self.assertIn(old, text, f"mutation anchor missing: {old!r}")
            return text.replace(old, new, 1)

        must_fail("B70_WIDE_DCGDN default false", check_graph_w41_flags_and_slabs(
            mut(FIXTURE_GRAPH, 'env_flag("B70_WIDE_DCGDN", true)', 'env_flag("B70_WIDE_DCGDN", false)')))
        must_fail("B70_WIDE_GDN_BATCH missing", check_graph_w41_flags_and_slabs(
            FIXTURE_GRAPH.replace('"B70_WIDE_GDN_BATCH"', '"B70_OTHER_GDN"')))
        must_fail("n_ssm_slabs ignores wide_dcgdn_on", check_graph_w41_flags_and_slabs(
            mut(FIXTURE_GRAPH, "n_ssm_slabs = (dcgdn_on || wide_dcgdn_on) ? 2 : n_state_slabs;",
                "n_ssm_slabs = dcgdn_on ? 2 : n_state_slabs;")))
        must_fail("n_ssm_slabs always 2 ignoring n_state_slabs fallback", check_graph_w41_flags_and_slabs(
            mut(FIXTURE_GRAPH, "n_ssm_slabs = (dcgdn_on || wide_dcgdn_on) ? 2 : n_state_slabs;",
                "n_ssm_slabs = 2;")))
        must_fail("slot_ssm_slab_idx missing", check_graph_w41_flags_and_slabs(
            FIXTURE_GRAPH.replace("slot_ssm_slab_idx", "ssm_idx_fn")))

        must_fail("SingleSlotTarget missing ssm_slab field", check_single_slot_target(
            mut(FIXTURE_GRAPH, "int ssm_slab = -1;", "int other_field = -1;")))
        must_fail("SingleSlotTarget ssm_slab_or ignores ssm_slab", check_single_slot_target(
            mut(FIXTURE_GRAPH, "return ssm_slab < 0 ? active_ssm : ssm_slab;", "return ssm_slab < 0 ? active_ssm : state_slab;")))
        must_fail("SingleSlotTarget ssm_slab_or fallback 0", check_single_slot_target(
            mut(FIXTURE_GRAPH, "return ssm_slab < 0 ? active_ssm : ssm_slab;", "return ssm_slab < 0 ? 0 : ssm_slab;")))
        must_fail("SingleSlotTarget ssm_slab_or fallback -1", check_single_slot_target(
            mut(FIXTURE_GRAPH, "return ssm_slab < 0 ? active_ssm : ssm_slab;", "return ssm_slab < 0 ? -1 : ssm_slab;")))

        must_fail("slot_chunk_pass_xmx uses conv slab for SSM", check_slab_separation(
            mut(FIXTURE_GRAPH, "SingleSlotTarget{slot, state_slab, ssm_slab}", "SingleSlotTarget{slot, state_slab}")))
        must_fail("visit_rank_snapshot_slices lacks ssm_slab param", check_slab_separation(
            mut(FIXTURE_GRAPH, "int ssm_slab = -1) {", "int unused_extra = -1) {")))
        must_fail("visit_rank_snapshot_slices s_slab from conv slab", check_slab_separation(
            mut(FIXTURE_GRAPH, "const int s_slab = (ssm_slab >= 0) ? ssm_slab : (capture_mode ? rk.active_ssm_slab : 0);",
                "const int s_slab = c_slab;")))
        must_fail("save_slot_host_snapshot not passing ssm slab", check_slab_separation(
            mut(FIXTURE_GRAPH, "return save_host_snapshot(next_tok, protected_prefix_len, slot, state_slab, ssm_slab);",
                "return save_host_snapshot(next_tok, protected_prefix_len, slot, state_slab);")))
        must_fail("restore_slot_host_snapshot uses conv stride for SSM", check_slab_separation(
            mut(FIXTURE_GRAPH, "spec ? slot * n_ssm_slabs : slot", "spec ? slot * n_state_slabs : slot")))

        must_fail("gdn_replay_layer_stride hardcodes MV_MAX", check_replay_rows(
            mut(FIXTURE_GRAPH, "static_cast<size_t>(gdn_replay_rows) * (2 * qk_dim", "static_cast<size_t>(MV_MAX) * (2 * qk_dim")))
        must_fail("gdn_replay_slice hardcodes MV_MAX", check_replay_rows(
            mut(FIXTURE_GRAPH, "const size_t rows = static_cast<size_t>(gdn_replay_rows);",
                "const size_t rows = static_cast<size_t>(MV_MAX);")))
        must_fail("replay_gdn_rank q_buf/k_buf hardcodes MV_MAX", check_replay_rows(
            FIXTURE_GRAPH.replace("static_cast<size_t>(gdn_replay_rows) * qk_dim", "static_cast<size_t>(MV_MAX) * qk_dim")
                         .replace("const size_t rows = static_cast<size_t>(gdn_replay_rows);", "const size_t rows = static_cast<size_t>(MV_MAX);")))

        must_fail("advance_wide_slots flips on M_s==1", check_advance_wide_slots(
            mut(FIXTURE_GRAPH, "if (M_s >= 2 && k_s == M_s) {", "if (M_s >= 1 && k_s == M_s) {")))
        must_fail("advance_wide_slots flips on partial accept", check_advance_wide_slots(
            mut(FIXTURE_GRAPH, "if (M_s >= 2 && k_s == M_s) {", "if (k_s >= 1) {")))
        must_fail("advance_wide_slots flips unconditionally", check_advance_wide_slots(
            FIXTURE_GRAPH.replace("if (n_ssm_slabs == 2 && wide_dcgdn_on) {\n                if (M_s >= 2 && k_s == M_s) {", "{ {")
            .replace("slot_ssm_slab[slot] ^= 1;", "} slot_ssm_slab[slot] ^= 1; if (false) {", 1)))

        must_fail("pos > 2050 cap reintroduced", check_spans_header(
            FIXTURE_SPANS.replace("pos[first] < 0", "pos[first] < 0 || pos[first] > 2050")))
        must_fail("grf_size<256> used", check_spans_header(
            FIXTURE_SPANS.replace("grf_size<128>", "grf_size<256>")))
        must_fail("grf_size<128> removed", check_spans_header(
            FIXTURE_SPANS.replace("grf_size<128>", "grf_size<64>")))
        must_fail("sycl::half support removed", check_spans_header(
            FIXTURE_SPANS.replace("sycl::half", "double").replace("half", "f32state")))
        must_fail("dc_mode removed", check_spans_header(
            FIXTURE_SPANS.replace("dc_mode", "mode_x")))
        must_fail("final_only_dst removed", check_spans_header(
            FIXTURE_SPANS.replace("final_only_dst", "other_dst")))
        must_fail("batched replay launcher/packer removed", check_spans_header(
            FIXTURE_SPANS.replace("pack_replay", "pack_helper").replace("try_launch_replay", "try_launch_helper2")))
        must_fail("B70_SHARED_HOST_ONLY guard removed around SYCL code", check_spans_header(
            FIXTURE_SPANS.replace("#ifndef B70_SHARED_HOST_ONLY", "#ifndef OTHER_GUARD")))
        must_fail("pack put inside host-only exclusion", check_spans_header(
            FIXTURE_SPANS.replace("#ifndef B70_SHARED_HOST_ONLY\n#include \"xe2_gdn_fused.hpp\"",
                                  "#ifndef OTHER_GUARD\n#include \"xe2_gdn_fused.hpp\"")
                        .replace("// Host-only Wave-41 wide packer:", "#ifndef B70_SHARED_HOST_ONLY\n// Host-only Wave-41 wide packer:")
                        .replace("template<int S, typename State = float>", "#endif\ntemplate<int S, typename State = float>")))

        bad_files = {
            "arcane/src/models/qwen4_graph.hpp": FIXTURE_GRAPH,
            "arcane/tools/b70_engine.cpp": '#include "gdn_spans.hpp"\n',
        }
        must_fail("second source TU includes gdn_spans.hpp", check_single_tu_include(bad_files))
        must_fail("prefixed include path in another TU", check_single_tu_include({
            "arcane/src/models/qwen4_graph.hpp": FIXTURE_GRAPH,
            "arcane/tools/b70_engine.cpp": '#include "kernels/ssm/gdn_spans.hpp"\n',
        }))
        must_fail("missing intended production include in qwen4_graph.hpp", check_single_tu_include({
            "arcane/src/models/qwen4_graph.hpp": FIXTURE_GRAPH.replace('#include "gdn_spans.hpp"', ""),
        }))
        must_fail("test guard not falsely allowing tools header", check_single_tu_include({
            "arcane/src/models/qwen4_graph.hpp": FIXTURE_GRAPH,
            "arcane/include/tools_like.hpp": '#include "gdn_spans.hpp"\n',
        }))

    def test_test_file_self_hygiene(self) -> None:
        self_path = Path(__file__).resolve()
        txt = self_path.read_text(encoding="utf-8")
        self.assertNotIn("/" + "home/steve", txt, "test must not hardcode home directory path")
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", txt), "test contains a Windows colon path")
        self.assertIsNone(re.search(r"(?:^|[\s`(=])/[^\s,|)`\"]*:[^\s,|)`\"]*", txt, flags=re.M),
                          "test contains a colon-containing absolute path")
        self.assertTrue(preproc_balanced(FIXTURE_HDR_DUMMY))

    def test_track_a_on_disk_contract(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W41_REQUIRE_TRACK_A") == "1"
        graph_text = GRAPH_HEADER.read_text(encoding="utf-8") if GRAPH_HEADER.is_file() else ""
        spans_text = SPANS_HEADER.read_text(encoding="utf-8") if SPANS_HEADER.is_file() else None

        if graph_text:
            self.assertTrue(preproc_balanced(graph_text), "qwen4_graph.hpp preprocessor imbalance")
        if spans_text is not None:
            self.assertTrue(preproc_balanced(spans_text), "gdn_spans.hpp preprocessor imbalance")

        errs = run_all_track_a_checks(graph_text, spans_text) if graph_text else ["qwen4_graph.hpp missing"]
        if strict:
            self.assertEqual(errs, [], f"W41 Track-A contract violations ({len(errs)}): {errs[:12]}")
        elif errs:
            for e in errs:
                print(f"TRACK_A_PENDING_NOTE: {e}", flush=True)
            print("TRACK_A_PENDING_SUMMARY: Wave-41 Track A contract not yet fully clean on disk; "
                  "run with --require-track-a once Track A lands.", flush=True)
        else:
            print("W41 Track-A source contract ALL PRESENT and passing on current on-disk headers.", flush=True)


FIXTURE_HDR_DUMMY = "#ifndef A\n#define A\n#endif\n"


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W41_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Qwen4W41CpuTests)
    )
    if result.wasSuccessful():
        print("W41_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
