#!/usr/bin/env python3
"""Wave-44 CPU contract and bitwise FP32 oracle gate for DeepSeek-V4.1-Flash.

Track A: Lossless MLA V4 multi-head K-reuse ESIMD kernel
(`arcane/include/kernels/attention/xe2_dsv41_lossless_mla_v4.hpp` + minimal wiring in
`arcane/src/models/deepseek41_graph.hpp`, with `xe2_dsv41_lossless_mla_fast.hpp` untouched
and zero new `HostCacheKey` bits).

Track B: Lossless FP32 `direct_combine` 256 B/SG `group_load`/`group_store` block path in
`arcane/include/runtime/dsv41_ep.hpp` (`B70_DSV41_EP_VEC4_BLOCK`, exact `"0"` rollback,
exact left-to-right k sum order, `+0.0f` when `!HasShexp`, `D >= 64 && D % 64 == 0`,
`B70_XE_LPG` exclusion) plus Track B2 non-blocking `profile_ep_` async-combine accounting
(GPU timestamps / `wait_phase_combine` instead of a blocking launch-site `cev` wait).

Without `--require-track-a` / `--require-track-b` missing on-disk Track A/B markers print
pending notes and pass. Synthetic clean fixtures, pure-Python bitwise FP32 oracles and
`must_fail` mutations always run and never require Track A or B on disk.
"""
from __future__ import annotations

import math
import os
import re
import struct
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
MLA_V4_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_lossless_mla_v4.hpp"
MLA_FAST_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_lossless_mla_fast.hpp"
GRAPH_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_graph.hpp"
EP_HEADER = ROOT / "arcane" / "include" / "runtime" / "dsv41_ep.hpp"
HC_HEADER = ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"

# Pre-Wave-44 HEAD (Wave-43 close). Used so `hc_key()` / `HostCacheKey` equality still checks
# zero new bits after Wave-44 itself is committed (CI checkout uses fetch-depth: 0).
BASE_COMMIT = "9838533c0899da8c0dc7ce1c17c89515e22d95ee"
# The Dsv41Plan change in Wave-73C: same bytes that the w46, w48 and w49 tests pin.
MLA_FAST_COMMIT = "60405860778f3fc792b9e03f4c4460af03a1092f"

K_EMPTY_DIRECT_SLOT = 0xFFFF
F32_NEG_ZERO = 0x80000000
F32_POS_ZERO = 0x00000000
F32_QNAN = 0x7FC00000
F32_POS_INF = 0x7F800000


# ---------------------------------------------------------------------------
# Exact IEEE-754 binary32 helpers: pure-integer round-to-nearest-even (no double rounding).
# ---------------------------------------------------------------------------

def f32_bits(x: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return (F32_NEG_ZERO if x < 0 else 0) | F32_POS_INF


def f32_val(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _f32_round_mag(m: int, e: int, neg: bool) -> int:
    """Round exact magnitude `m * 2**e` (m >= 0 int) to binary32 bits, ties-to-even, subnormals."""
    sign_bit = F32_NEG_ZERO if neg else F32_POS_ZERO
    if m == 0:
        return sign_bit
    top = m.bit_length() - 1 + e
    quant_exp = -149 if top < -126 else top - 23
    k = e - quant_exp
    if k >= 0:
        q = m << k
    else:
        d = -k
        q, r = divmod(m, 1 << d)
        half = 1 << (d - 1)
        if r > half or (r == half and (q & 1)):
            q += 1
    if q == 0:
        return sign_bit
    top2 = q.bit_length() - 1 + quant_exp
    if top2 > 127:
        return sign_bit | F32_POS_INF
    if top2 < -126:
        return sign_bit | q  # subnormal (q < 2**23)
    exp_field = top2 + 127
    return sign_bit | (exp_field << 23) | (q & 0x7FFFFF)


def f32_mul_bits(a: int, b: int) -> int:
    a &= 0xFFFFFFFF
    b &= 0xFFFFFFFF
    s = (a >> 31) ^ (b >> 31)
    ea, eb = (a >> 23) & 0xFF, (b >> 23) & 0xFF
    fa, fb = a & 0x7FFFFF, b & 0x7FFFFF
    if ea == 0xFF or eb == 0xFF:
        if (ea == 0xFF and fa != 0) or (eb == 0xFF and fb != 0):
            return F32_QNAN
        if (ea == 0xFF and eb == 0 and fb == 0) or (eb == 0xFF and ea == 0 and fa == 0):
            return F32_QNAN
        return (s << 31) | F32_POS_INF
    ma = fa if ea == 0 else (1 << 23) | fa
    mb = fb if eb == 0 else (1 << 23) | fb
    if ma == 0 or mb == 0:
        return s << 31
    e_a = -149 if ea == 0 else ea - 127 - 23
    e_b = -149 if eb == 0 else eb - 127 - 23
    return _f32_round_mag(ma * mb, e_a + e_b, bool(s))


def f32_add_bits(a: int, b: int) -> int:
    """Exact binary32 add via arbitrary-precision integer alignment (RNE, IEEE signed-zero rules)."""
    a &= 0xFFFFFFFF
    b &= 0xFFFFFFFF
    ea, eb = (a >> 23) & 0xFF, (b >> 23) & 0xFF
    fa, fb = a & 0x7FFFFF, b & 0x7FFFFF
    if ea == 0xFF or eb == 0xFF:
        if (ea == 0xFF and fa != 0) or (eb == 0xFF and fb != 0):
            return F32_QNAN
        if ea == 0xFF and eb == 0xFF:
            return a if a == b else F32_QNAN
        return a if ea == 0xFF else b
    ma = fa if ea == 0 else (1 << 23) | fa
    mb = fb if eb == 0 else (1 << 23) | fb
    if ma == 0 and mb == 0:
        return F32_NEG_ZERO if ((a >> 31) and (b >> 31)) else F32_POS_ZERO
    e_a = -149 if ea == 0 else ea - 127 - 23
    e_b = -149 if eb == 0 else eb - 127 - 23
    base_e = min(e_a, e_b)
    va = (-ma if (a >> 31) else ma) << (e_a - base_e)
    vb = (-mb if (b >> 31) else mb) << (e_b - base_e)
    m = va + vb
    if m == 0:
        return F32_POS_ZERO  # exact nonzero cancellation gives +0.0f under round-to-nearest
    return _f32_round_mag(abs(m), base_e, m < 0)


def fma_f32_bits_f64(a: int, b: int, c: int) -> int:
    """Fused multiply-add rounded once via exact integer rational arithmetic (for contrast tests)."""
    def parts(u: int) -> tuple[int, int]:
        e = (u >> 23) & 0xFF
        f = u & 0x7FFFFF
        m = f if e == 0 else (1 << 23) | f
        ee = -149 if e == 0 else e - 127 - 23
        if (u >> 31) & 1:
            m = -m
        return m, ee
    ma, ea = parts(a)
    mb, eb = parts(b)
    mc, ec = parts(c)
    # Only used on finite small-exponent vectors in tests; align exactly.
    be = min(ea + eb, ec)
    exact = ((ma * mb) << (ea + eb - be)) + (mc << (ec - be))
    if exact == 0:
        # FMA of exact cancellation also gives +0.0f under RNE.
        return F32_POS_ZERO
    return _f32_round_mag(abs(exact), be, exact < 0)


# ---------------------------------------------------------------------------
# Bitwise oracles: MLA 16-lane Pass 1 + Pass 2, and EP direct_combine (scalar + Vec4 block).
# ---------------------------------------------------------------------------

def sum16_f32_bits(lanes: list[int]) -> list[int]:
    """Exact `detail::sum16` butterfly: v += permute_group_by_xor(v, 8, 4, 2, 1) (all FP32 adds)."""
    if len(lanes) != 16:
        raise ValueError("sum16 requires 16 lanes")
    v = [x & 0xFFFFFFFF for x in lanes]
    for mask in (8, 4, 2, 1):
        prev = v
        v = [f32_add_bits(prev[i], prev[i ^ mask]) for i in range(16)]
    return v


def mla_lane_dots_bits(q_bits: list[int], k_bits: list[int]) -> list[int]:
    """Lane l sums q[l + 16*t] * k[l + 16*t] over t=0..31 from +0.0f, separate mul then add."""
    if len(q_bits) != 512 or len(k_bits) != 512:
        raise ValueError("MLA head_dim is 512")
    out: list[int] = []
    for lane in range(16):
        acc = F32_POS_ZERO
        for t in range(32):
            idx = lane + 16 * t
            prod = f32_mul_bits(q_bits[idx], k_bits[idx])  # -ffp-contract=off mul
            acc = f32_add_bits(acc, prod)                  # separate add
        out.append(acc)
    return out


def mla_score_bits(q_bits: list[int], k_bits: list[int], scale_bits: int) -> int:
    """V3/V4 Pass 1 score: separate mul+add lane dots -> sum16 tree -> * scale."""
    tree = sum16_f32_bits(mla_lane_dots_bits(q_bits, k_bits))
    if any(v != tree[0] for v in tree):
        raise AssertionError("xor butterfly failed to replicate sum to all 16 lanes")
    return f32_mul_bits(tree[0], scale_bits)


def mla_pv_out_bits(weights_bits: list[int], v_cols: list[int], inv_sum_bits: int) -> int:
    """V3/V4 Pass 2 output element: acc += w[j] * kv[j] over increasing j from +0.0f, then * inv (preserves -0.0f)."""
    acc = F32_POS_ZERO
    if len(weights_bits) != len(v_cols):
        raise ValueError("weights and v_cols length mismatch")
    for w, kv in zip(weights_bits, v_cols):
        acc = f32_add_bits(acc, f32_mul_bits(w, kv))
    return f32_mul_bits(acc, inv_sum_bits)


def direct_combine_elem_f32(slot_vals: list[int | None], has_shexp: bool, shexp_bits: int = F32_POS_ZERO,
                            top_k: int = 6) -> int:
    """Exact `Dsv41EpDirectCombineKernel::combine` scalar order (k=0..TopK-1 left-to-right + tail)."""
    if len(slot_vals) != top_k or top_k < 1:
        raise ValueError("slot_vals must have top_k entries (top_k >= 1)")
    def load(k: int) -> int:
        v = slot_vals[k]
        return F32_POS_ZERO if v is None else (v & 0xFFFFFFFF)
    acc = load(0)
    for k in range(1, top_k):
        acc = f32_add_bits(acc, load(k))
    if has_shexp:
        acc = f32_add_bits(acc, shexp_bits & 0xFFFFFFFF)
    else:
        acc = f32_add_bits(acc, F32_POS_ZERO)
    return acc


def direct_combine_vec_f32(slots: list[list[int] | None], has_shexp: bool,
                           shexp: list[int] | None = None, top_k: int = 6) -> list[int]:
    """Vector row form of `direct_combine_elem_f32`; `None` slot is `kEmptyDirectSlot` (+0.0f)."""
    if len(slots) != top_k:
        raise ValueError("slots length must equal top_k")
    d_len = next((len(s) for s in slots if s is not None), len(shexp) if shexp is not None else 0)
    if shexp is not None and len(shexp) != d_len:
        raise ValueError("shexp length mismatch")
    out: list[int] = []
    for i in range(d_len):
        sv = shexp[i] if shexp is not None else F32_POS_ZERO
        out.append(direct_combine_elem_f32([s[i] if s is not None else None for s in slots],
                                           has_shexp, sv, top_k))
    return out


def vec4_block_eligible(D: int, ptr_addr: int = 16, alignment: int = 16) -> bool:
    """FP32 Vec4 256 B/SG block-message guard: D >= 64 && D % 64 == 0 and 16 B pointer alignment."""
    return D >= 64 and D % 64 == 0 and (ptr_addr % alignment == 0)


def vec4_block_index_map(g: int, D: int) -> tuple[int, int]:
    """Sub-group uniform block index g -> (row m, starting float column d0); 16 lanes x float4 = 64 floats."""
    if not vec4_block_eligible(D):
        raise ValueError("D must satisfy D >= 64 && D % 64 == 0")
    row = D // 64
    return g // row, (g % row) * 64


# ---------------------------------------------------------------------------
# C++ lexical / preprocessor / function helpers (offsets preserved by comment stripping).
# ---------------------------------------------------------------------------

def strip_cpp_comments(text: str) -> str:
    pattern = r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|/\*.*?\*/|//[^\n]*'
    def repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok[0] in ('"', "'"):
            return tok
        return "".join("\n" if ch == "\n" else " " for ch in tok)
    return re.sub(pattern, repl, text, flags=re.S)


def compact_code(text: str) -> str:
    return re.sub(r"\s+", "", strip_cpp_comments(text))


def norm_code(text: str) -> str:
    return re.sub(r"\s+", " ", strip_cpp_comments(text)).strip()


def preproc_balanced(text: str) -> bool:
    depth = 0
    for raw in strip_cpp_comments(text).splitlines():
        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b", raw)
        if not m:
            continue
        tok = m.group(1)
        if tok in ("if", "ifdef", "ifndef"):
            depth += 1
        elif tok == "endif":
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
    raise ValueError(f"unbalanced parens at {p}")


def _brace_end(code: str, p: int) -> int:
    depth = 0
    for i in range(p, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError(f"unbalanced braces at {p}")


def _blank_preproc(code: str) -> str:
    return re.sub(r"(?m)^[ \t]*#[^\n]*", lambda m: " " * len(m.group(0)), code)


_FUNC_RE = re.compile(
    r"\b([A-Za-z_]\w*)\s*\(((?:[^(){};]|\([^(){};]*\))*)\)\s*(?:const\s*)?"
    r"(?:noexcept(?:\s*\([^()]*\))?\s*)?\{"
)


def find_functions(text: str, preprocessed_already: bool = False) -> list[dict]:
    code = _blank_preproc(strip_cpp_comments(text)) if not preprocessed_already else _blank_preproc(text)
    out: list[dict] = []
    control = {"if", "for", "while", "switch", "catch", "return", "sizeof"}
    pos = 0
    while True:
        m = _FUNC_RE.search(code, pos)
        if not m:
            break
        name = m.group(1)
        if name in control:
            pos = m.end()
            continue
        b_open = m.end() - 1
        try:
            b_end = _brace_end(code, b_open)
        except ValueError:
            pos = m.end()
            continue
        out.append({
            "name": name, "start": m.start(), "body_start": b_open, "body_end": b_end,
            "end": b_end, "body": code[m.start():b_end],
            "inner": code[b_open + 1:b_end - 1], "params": m.group(2),
        })
        pos = b_end
    return out


def enclosing_if_conditions(code: str, pos: int) -> list[str]:
    out: list[tuple[int, str]] = []
    for m in re.finditer(r"\bif\s*\(", code):
        if m.start() >= pos:
            break
        try:
            popen = code.index("(", m.start())
            pend = _paren_end(code, popen)
        except (ValueError, IndexError):
            continue
        i = pend
        while i < len(code) and code[i].isspace():
            i += 1
        if i < len(code) and code[i] == "{":
            try:
                bend = _brace_end(code, i)
            except ValueError:
                continue
            if pos < bend:
                out.append((m.start(), code[popen + 1:pend - 1]))
    return [c for _, c in sorted(out)]


def _eval_pp_expr(expr: str, defined: set[str]) -> bool:
    import warnings
    s = expr.strip()
    s = re.sub(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)", lambda m: "1" if m.group(1) in defined else "0", s)
    s = re.sub(r"defined\s+([A-Za-z_]\w*)", lambda m: "1" if m.group(1) in defined else "0", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!\s*(?!=)", " not ", s)
    def id_repl(m: re.Match[str]) -> str:
        w = m.group(0)
        if w in ("and", "or", "not"):
            return w
        return "1" if w in defined else "0"
    s = re.sub(r"\b[A-Za-z_]\w*\b", id_repl, s)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return bool(eval(s, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return False


def preprocess_active(text: str, defined: set[str]) -> str:
    """Keep active lines verbatim and blank directives/inactive lines with spaces (offsets preserved)."""
    code = strip_cpp_comments(text)
    lines = code.splitlines(keepends=True)
    out_lines: list[str] = [""] * len(lines)
    logical: list[tuple[int, int, str]] = []
    i = 0
    while i < len(lines):
        j = i
        buf = lines[i].rstrip("\r\n")
        while buf.endswith("\\") and j + 1 < len(lines):
            j += 1
            buf = buf[:-1] + " " + lines[j].rstrip("\r\n")
        logical.append((i, j, buf))
        for k in range(i, j + 1):
            out_lines[k] = ""
        i = j + 1
    stack: list[list[bool]] = []
    cur_active = True
    keep = [True] * len(lines)
    for i0, j0, txt in logical:
        m = re.match(r"^\s*#\s*([A-Za-z_]+)\s*(.*)$", txt)
        directive = m.group(1) if m else None
        arg = m.group(2) if m else ""
        is_pp = directive in ("if", "ifdef", "ifndef", "elif", "else", "endif")
        if directive == "if":
            cond = _eval_pp_expr(arg, defined)
            stack.append([cur_active, cond, cur_active and cond])
            cur_active = stack[-1][2]
        elif directive in ("ifdef", "ifndef"):
            cond = (arg.strip() in defined) if directive == "ifdef" else (arg.strip() not in defined)
            stack.append([cur_active, cond, cur_active and cond])
            cur_active = stack[-1][2]
        elif directive == "elif":
            if stack:
                top = stack[-1]
                cond = _eval_pp_expr(arg, defined) and not top[1]
                top[2] = top[0] and cond
                top[1] = top[1] or cond
                cur_active = top[2]
        elif directive == "else":
            if stack:
                top = stack[-1]
                cond = not top[1]
                top[2] = top[0] and cond
                top[1] = True
                cur_active = top[2]
        elif directive == "endif":
            if stack:
                stack.pop()
            cur_active = stack[-1][2] if stack else True
        for k in range(i0, j0 + 1):
            if directive is not None:
                keep[k] = False
            else:
                keep[k] = cur_active
    for k, raw in enumerate(lines):
        out_lines[k] = raw if keep[k] else "".join("\n" if ch == "\n" else " " for ch in raw)
    return "".join(out_lines)


def extract_block_text(text: str, anchor: str) -> str:
    code = strip_cpp_comments(text)
    at = code.find(anchor)
    if at < 0:
        raise AssertionError(f"anchor not found: {anchor!r}")
    start = code.find("{", at)
    if start < 0:
        raise AssertionError(f"opening brace not found after anchor: {anchor!r}")
    end = _brace_end(code, start)
    return code[at:end]


def env_flag_on_default_true_helper_ok(ep_text: str) -> bool:
    for f in find_functions(ep_text):
        if f["name"] == "env_flag_on_default_true":
            c = compact_code(f["inner"])
            return "getenv(" in c and "!v||" in c and '"0")!=0' in c and "strcmp(" in c
    return False


def is_default_true_exact_zero_init(init_expr: str, env: str) -> bool:
    ec = compact_code(init_expr)
    while ec.startswith("(") and ec.endswith(")"):
        try:
            if _paren_end(ec, 0) == len(ec):
                ec = ec[1:-1]
            else:
                break
        except ValueError:
            break
    if re.fullmatch(r'(?:\w+::)*env_flag_on_default_true\("' + re.escape(env) + r'"\)', ec):
        return True
    if f'getenv("{env}")' not in ec:
        return False
    if re.search(r"strcmp\(\w+," + re.escape('"0"') + r"\)!=0", ec):
        return True
    if re.search(r"return!\(\w+&&\w+\[0\]=='0'&&\w+\[1\]=='\\0'\)", ec):
        return True
    if re.search(r"\w+\[0\]!='0'\|\|\w+\[1\]!='\\0'", ec):
        return True
    return False


def _reachable_functions(start_bodies: list[str], funcs: list[dict], max_rounds: int = 8) -> list[dict]:
    by_name: dict[str, list[dict]] = {}
    for f in funcs:
        by_name.setdefault(f["name"], []).append(f)
    seen: set[tuple[str, int]] = set()
    reached: list[dict] = []
    queue = list(start_bodies)
    for _ in range(max_rounds):
        nxt: list[str] = []
        for body in queue:
            for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", body):
                for f in by_name.get(m.group(1), []):
                    key = (f["name"], f["start"])
                    if key not in seen:
                        seen.add(key)
                        reached.append(f)
                        nxt.append(f["body"])
        queue = nxt
        if not queue:
            break
    return reached


# ---------------------------------------------------------------------------
# Track A contract checks.
# ---------------------------------------------------------------------------

def direct_mla_v4_include_violations(file_texts: dict[str, str]) -> list[str]:
    """Production .cpp TUs must not directly include the V4 header (graph.hpp already owns it)."""
    bad: list[str] = []
    inc_re = re.compile(r'^\s*#\s*include\s*[<"][^">]*xe2_dsv41_lossless_mla_v4\.hpp[">]', re.M)
    for path, txt in sorted(file_texts.items()):
        if path.endswith(".cpp") and inc_re.search(strip_cpp_comments(txt)):
            bad.append(f"{path} directly includes xe2_dsv41_lossless_mla_v4.hpp")
    return bad


def run_track_a_checks(v4_text: str, graph_text: str, mla_fast_cur: bytes, mla_fast_ref: bytes,
                       hc_cur_text: str, hc_ref_text: str, hc_key_ref_graph_text: str,
                       ep_text: str = "") -> list[str]:
    errs: list[str] = []

    if not v4_text.strip():
        errs.append("xe2_dsv41_lossless_mla_v4.hpp missing or empty")
    else:
        v4_c = compact_code(v4_text)
        v4_nc = strip_cpp_comments(v4_text)
        if not preproc_balanced(v4_text):
            errs.append("V4 header preprocessor directives unbalanced")
        if "grf_size<128>" not in v4_c:
            errs.append("V4 kernel missing grf_size<128>")
        if "grf_size<256>" in v4_c:
            errs.append("V4 kernel must never use grf_size<256>")
        if "esx::fma" in v4_c or re.search(r"\.fma\(", v4_c):
            errs.append("V4 header contains forbidden FMA (esx::fma or .fma(); must be separate mul+add)")

        act_none = compact_code(preprocess_active(v4_text, set()))
        act_lpg = compact_code(preprocess_active(v4_text, {"B70_XE_LPG"}))
        act_host = compact_code(preprocess_active(v4_text, {"B70_SHARED_HOST_ONLY"}))
        directives_have_lpg = bool(re.search(r"(?m)^\s*#\s*if[^\n]*B70_XE_LPG", v4_nc))
        directives_have_host = bool(re.search(r"(?m)^\s*#\s*if[^\n]*B70_SHARED_HOST_ONLY", v4_nc))
        if not directives_have_lpg or not directives_have_host:
            errs.append("V4 header missing #if preprocessor guards naming B70_XE_LPG and B70_SHARED_HOST_ONLY")
        if "grf_size<128>" in act_lpg or "grf_size<128>" in act_host:
            errs.append("V4 grf_size<128> kernel not compiled out under B70_XE_LPG or B70_SHARED_HOST_ONLY")
        if "grf_size<128>" not in act_none:
            errs.append("V4 kernel not active in default (non-LPG, non-host-only) build")

        if "sum16(" not in v4_c:
            errs.append("V4 header missing sum16 reduction tree")
        if "es::alignment<4>" not in v4_c:
            errs.append("V4 header missing explicit es::alignment<4> on scalar slm_block_store<float, 1>")
        if "mul_rounded(" not in v4_c:
            errs.append("V4 header missing separate mul_rounded anti-contraction helper")

    if mla_fast_cur != mla_fast_ref:
        errs.append("xe2_dsv41_lossless_mla_fast.hpp is NOT byte-identical to reference/HEAD (CI hash-pin rule)")

    try:
        struct_cur = norm_code(extract_block_text(hc_cur_text, "struct HostCacheKey"))
        struct_ref = norm_code(extract_block_text(hc_ref_text, "struct HostCacheKey"))
        if struct_cur != struct_ref:
            errs.append("struct HostCacheKey layout changed (new HostCacheKey bits forbidden)")
    except AssertionError as e:
        errs.append(f"struct HostCacheKey extraction failed: {e}")

    try:
        key_cur_raw = extract_block_text(graph_text, "HostCacheKey hc_key()")
        key_ref_raw = extract_block_text(hc_key_ref_graph_text, "HostCacheKey hc_key()")
        key_cur = norm_code(key_cur_raw)
        # Wave-46A explicitly added Balanced-only bit 25 (MXFP8 EP return wire); allow only that exact statement before return k;.
        key_cur = key_cur.replace("if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25); return k;", "return k;", 1)
        key_ref = norm_code(key_ref_raw)
        if key_cur != key_ref:
            errs.append("hc_key() body changed vs baseline (zero new HostCacheKey bits required)")
        if "ll_mla_v4_" in key_cur or "LL_MLA_V4" in key_cur:
            errs.append("hc_key() references ll_mla_v4 flag (V4 is 0-ULP and must not add a key bit)")
    except AssertionError as e:
        errs.append(f"hc_key() extraction failed: {e}")

    graph_nc = strip_cpp_comments(graph_text)
    graph_c = compact_code(graph_text)
    if '#include"xe2_dsv41_lossless_mla_v4.hpp"' not in graph_c:
        errs.append("deepseek41_graph.hpp missing #include of xe2_dsv41_lossless_mla_v4.hpp")

    if '"B70_DSV41_LL_MLA_V4"' not in graph_nc:
        errs.append("deepseek41_graph.hpp does not read B70_DSV41_LL_MLA_V4")
    else:
        if graph_nc.count('"B70_DSV41_LL_MLA_V4"') != 1:
            errs.append("B70_DSV41_LL_MLA_V4 must be parsed once per graph (env string appears more than once)")
        m_init = re.search(r"\bbool\s+ll_mla_v4_\s*(?:=\s*([^;]+)|\{\s*([^}]+)\})\s*;", graph_nc)
        if not m_init:
            errs.append("cached bool member ll_mla_v4_ not found in graph")
        else:
            init_expr = m_init.group(1) or m_init.group(2) or ""
            if not is_default_true_exact_zero_init(init_expr, "B70_DSV41_LL_MLA_V4"):
                errs.append("ll_mla_v4_ is not default-ON with exact '0' rollback")
            if "env_flag_on_default_true" in init_expr and ep_text and not env_flag_on_default_true_helper_ok(ep_text):
                errs.append("env_flag_on_default_true helper is not default-true exact-'0' in dsv41_ep.hpp")

    banner_ok = False
    for m in re.finditer(r'"[^"\n]*ll_mla_v4=%?[^"\n]*"', graph_nc):
        lo = max(0, m.start() - 2500)
        hi = min(len(graph_nc), m.end() + 3500)
        if "ll_mla_v4_" in graph_nc[lo:hi]:
            banner_ok = True
            break
    if "ll_mla_v4=" not in graph_nc or not banner_ok:
        errs.append("startup banner missing ll_mla_v4= token wired to ll_mla_v4_")

    # Dispatch hook: an `if` gated on ll_mla_v4_ calls a V4 entry point ahead of the V3/tiled fallback.
    header_names: set[str] = set()
    if v4_text.strip():
        for f in find_functions(v4_text):
            nm = f["name"]
            if nm in ("operator", "select_lossless_mla_v4") or nm.startswith("select_"):
                continue
            if "v4" in nm.lower() and ("launch" in nm or "try_" in nm):
                header_names.add(nm)
    v4_call_re = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
    hook_ok = False
    hook_order_checked = False
    graph_funcs = find_functions(graph_text)
    fallback_markers = ("attend_and_update_window_tiled(", "attend_and_update_window_tiled_wide(",
                        "try_launch_attend_and_update_window_lossless_fast(")
    for fn in graph_funcs:
        f_inner = fn["inner"]
        if "ll_mla_v4_" not in f_inner:
            continue
        for m in v4_call_re.finditer(f_inner):
            name = m.group(1)
            if name.startswith("select_") or name == "ll_mla_v4_":
                continue
            is_v4_name = name in header_names or "v4" in name.lower()
            if not is_v4_name:
                continue
            # Exact absolute position: fn['inner'] starts at fn['body_start'] + 1.
            call_pos = fn["body_start"] + 1 + m.start()
            conds = enclosing_if_conditions(graph_nc, call_pos)
            if not any("ll_mla_v4_" in cond for cond in conds):
                continue
            f_abs_inner = graph_nc[fn["body_start"] + 1:fn["body_end"]]
            rel_call = m.start()
            fb_positions = [f_abs_inner.find(fb) for fb in fallback_markers if f_abs_inner.find(fb) >= 0]
            if fb_positions and rel_call > min(fb_positions):
                continue
            if fb_positions:
                hook_order_checked = True
            hook_ok = True
            break
        if hook_ok:
            break
    if not hook_ok:
        errs.append("lossless MLA dispatch hook in deepseek41_graph.hpp is not gated by ll_mla_v4_ ahead of V3/tiled fallback")

    return errs


# ---------------------------------------------------------------------------
# Track B contract checks (`dsv41_ep.hpp` Track B1 FP32 Vec4 block path + Track B2 async profile).
# ---------------------------------------------------------------------------

def _extract_if_blocks(code: str, cond_re: str) -> list[tuple[int, int, str, str]]:
    out: list[tuple[int, int, str, str]] = []
    for m in re.finditer(cond_re, code):
        try:
            popen = code.index("(", m.start())
            pend = _paren_end(code, popen)
        except (ValueError, IndexError):
            continue
        i = pend
        while i < len(code) and code[i].isspace():
            i += 1
        if i >= len(code) or code[i] != "{":
            continue
        try:
            bend = _brace_end(code, i)
        except ValueError:
            continue
        out.append((m.start(), bend, code[popen + 1:pend - 1], code[i + 1:bend - 1]))
    return out


def check_track_b(ep_text: str) -> list[str]:
    errs: list[str] = []
    if not ep_text.strip():
        return ["dsv41_ep.hpp missing or empty"]
    ep_nc = strip_cpp_comments(ep_text)
    ep_c = compact_code(ep_text)

    if not env_flag_on_default_true_helper_ok(ep_text):
        errs.append("env_flag_on_default_true helper missing or not default-true exact-'0'")

    # 1. B70_DSV41_EP_VEC4_BLOCK default ON with exact "0" rollback, cached in Ep6Comm.
    if '"B70_DSV41_EP_VEC4_BLOCK"' not in ep_nc:
        errs.append("dsv41_ep.hpp missing B70_DSV41_EP_VEC4_BLOCK env flag")
        flag_member = None
    else:
        flag_member = None
        for m in re.finditer(r"\bbool\s+(\w+)\s*=\s*([^;]+);", ep_nc):
            if '"B70_DSV41_EP_VEC4_BLOCK"' in m.group(2):
                flag_member = m.group(1)
                if not is_default_true_exact_zero_init(m.group(2), "B70_DSV41_EP_VEC4_BLOCK"):
                    errs.append(f"{flag_member} (B70_DSV41_EP_VEC4_BLOCK) is not default-ON exact-'0'")
                break
        if flag_member is None:
            # Constructor initializer form: `member(env_flag_on_default_true("B70_DSV41_EP_VEC4_BLOCK"))`
            cm = re.search(r"\b(\w+)\s*\(\s*(?:\w+::)*env_flag_on_default_true\s*\(\s*\"B70_DSV41_EP_VEC4_BLOCK\"\s*\)\s*\)", ep_nc)
            if cm:
                flag_member = cm.group(1)
            else:
                errs.append("B70_DSV41_EP_VEC4_BLOCK not cached in a bool member of Ep6Comm")
        if flag_member is not None and len(re.findall(r"\b" + re.escape(flag_member) + r"\b", ep_nc)) < 2:
            errs.append(f"cached {flag_member} flag is never used by dispatch")

    # 2. FP32 Vec4 block kernel function (group_load/group_store + float4 + TopK sum loop).
    funcs = find_functions(ep_text)
    candidates = []
    for f in funcs:
        cbody = compact_code(f["body"])
        if "vec4_block" in f["name"] and "group_load" in cbody and "group_store" in cbody:
            candidates.append(f)
    if not candidates:
        for f in funcs:
            cbody = compact_code(f["body"])
            if ("group_load" in cbody and "group_store" in cbody and "TopK" in cbody
                    and ("float4" in cbody or "Vec4" in cbody) and "HalfWire" not in f["params"]
                    and "direct_combine" in f["name"]):
                candidates.append(f)

    if not candidates:
        errs.append("FP32 Vec4 block direct_combine kernel with group_load/group_store not found")
    else:
        cand = candidates[0]
        cname = cand["name"]
        b_nc = strip_cpp_comments(cand["inner"])
        b_c = compact_code(cand["inner"])

        if "group_load" not in b_c or "group_store" not in b_c:
            errs.append(f"{cname} missing sx::group_load/group_store block messages")
        else:
            # Peer hit loads inside the `load` lambda (or before acc init) must use group_load, not just shexp.
            peer_gl = False
            lm_lam = re.search(r"\bload\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*(?:->\s*[^{]+)?\{", cand["inner"])
            if lm_lam:
                raw_nc = strip_cpp_comments(cand["inner"])
                l_open = raw_nc.index("{", lm_lam.start())
                l_end = _brace_end(raw_nc, l_open)
                peer_gl = "group_load" in compact_code(raw_nc[l_open:l_end])
            else:
                acc_init_m = re.search(r"\w+\s*=\s*load\s*\(", cand["inner"])
                cut = acc_init_m.start() if acc_init_m else len(cand["inner"])
                peer_gl = b_c[:len(compact_code(cand["inner"][:cut]))].count("group_load(") >= 1
            if not peer_gl:
                errs.append(f"{cname} peer slot loads do not use group_load block messages")
        if "kEmptyDirectSlot" not in b_nc:
            errs.append(f"{cname} missing kEmptyDirectSlot empty-slot handling")
        if "esx::fma" in b_c or ".fma(" in b_c or re.search(r"\.fma\s*\(", b_nc):
            errs.append(f"{cname} contains FMA (combine sum must stay separate FP32 add order)")

        # Exact left-to-right k=0..TopK-1 FP32 sum: acc = load(0); for (int k = 1; k < TopK; ++k) acc = acc + load(k);
        m_init = re.search(r"\b([A-Za-z_]\w*)\s*=\s*load\s*\(\s*(0|base)\s*\)\s*;", b_nc)
        order_ok = False
        acc_name = ""
        if m_init:
            acc_name = m_init.group(1)
            init_arg = m_init.group(2)
            tail_arg = r"k" if init_arg == "0" else r"(?:base\s*\+\s*k|k\s*\+\s*base)"
            add_rhs = rf"{re.escape(acc_name)}\s*=\s*{re.escape(acc_name)}\s*\+\s*load\s*\(\s*{tail_arg}\s*\)"
            add_rhs_alt = rf"{re.escape(acc_name)}\s*\+=\s*load\s*\(\s*{tail_arg}\s*\)"
            loop_re = (rf"for\s*\(\s*int\s+k\s*=\s*1\s*;\s*k\s*<\s*TopK\s*;\s*(?:\+\+k|k\+\+)\s*\)\s*"
                       rf"(?:\{{)?\s*(?:{add_rhs}|{add_rhs_alt})\s*;")
            lm = re.search(loop_re, b_nc[m_init.end():], flags=re.S)
            if lm:
                # Must be forward order and no `load(k) + acc` reversal in the loop body.
                loop_span = b_nc[m_init.end() + lm.start():m_init.end() + lm.end()]
                if "load" in loop_span and not re.search(r"load\s*\([^)]*\)\s*\+", loop_span):
                    order_ok = True
        if not order_ok:
            errs.append(f"{cname} does not preserve exact left-to-right acc=load(0), k=1..TopK-1 acc=acc+load(k) sum order")

        # HasShexp + explicit +0.0f canonicalization when !HasShexp.
        canon_ok = False
        if acc_name and "HasShexp" in b_nc:
            acc_add_zero = re.compile(rf"{re.escape(acc_name)}\s*(?:=\s*{re.escape(acc_name)}\s*\+\s*|\+=\s*)0\.0f")
            for zm in acc_add_zero.finditer(b_nc):
                prefix = b_nc[max(0, zm.start() - 140):zm.start()]
                if "else" in prefix or "!HasShexp" in prefix:
                    canon_ok = True
                    break
            if not canon_ok:
                # `vec sv(0.0f); if constexpr (HasShexp) group_load(..., sv, ...); acc = acc + sv;`
                if re.search(r"float4\s+\w+\s*\(\s*0\.0f\s*\)", b_nc) and "HasShexp" in b_nc:
                    if re.search(rf"{re.escape(acc_name)}\s*=\s*{re.escape(acc_name)}\s*\+\s*\w+", b_nc):
                        canon_ok = True
        if not canon_ok:
            errs.append(f"{cname} missing HasShexp guard / +0.0f canonicalization when !HasShexp")

        # Guard compiled out under B70_XE_LPG.
        lpg_active = preprocess_active(ep_text, {"B70_XE_LPG"})
        lpg_funcs = find_functions(lpg_active, preprocessed_already=True)
        lpg_survivors = [f for f in lpg_funcs if f["name"] == cname and "group_load" in f["body"]]
        has_lpg_directive = bool(re.search(r"(?m)^\s*#\s*if(?:ndef|\s+!defined\s*\()\s*\(?\s*B70_XE_LPG", ep_nc))
        if not has_lpg_directive or lpg_survivors:
            errs.append(f"{cname} is not excluded by #ifndef B70_XE_LPG / #if !defined(B70_XE_LPG)")

    # D >= 64 && D % 64 == 0 guard on the block path (positive gate or negated early-return form).
    ep_c_np = ep_c.replace("(", "").replace(")", "")
    pos_guard = re.search(r"D>=64.{0,80}D%64==0|D%64==0.{0,80}D>=64", ep_c_np)
    neg_guard = re.search(r"D<64.{0,80}D%64!=0|D%64!=0.{0,80}D<64", ep_c_np)
    if not (pos_guard or neg_guard):
        errs.append("missing D >= 64 && D % 64 == 0 shape guard for FP32 Vec4 block path")

    # 3. Track B2: profile_ep_ under async_combine_ must not block on cev at launch.
    cev_pos = ep_nc.find("event cev =")
    if cev_pos < 0:
        errs.append("combine launch `cev` event site not found in dsv41_ep.hpp")
    else:
        enclosing_fn = None
        for f in funcs:
            if f["start"] <= cev_pos < f["end"]:
                enclosing_fn = f
                break
        search_lo = cev_pos
        search_hi = min(len(ep_nc), (enclosing_fn["end"] if enclosing_fn else cev_pos + 6000), cev_pos + 6000)
        async_blocks = _extract_if_blocks(ep_nc[search_lo:search_hi], r"\bif\s*\(\s*async_combine_\s*\)")
        relevant = [(s, e, cond, body) for (s, e, cond, body) in async_blocks
                    if "phase_combine_ev_" in body or "cev" in body or "profile_ep_" in body]
        if not relevant:
            errs.append("async_combine_ branch after cev launch not found")
        else:
            saved_deferred = False
            for s, e, cond, body in relevant:
                bc = compact_code(body)
                if "wait_and_throw" in bc:
                    errs.append("async_combine_ branch still performs blocking wait_and_throw() at combine launch (Track B2)")
                if "phase_combine_ev_" in bc and "cev" in bc:
                    saved_deferred = True
            if not saved_deferred:
                errs.append("async_combine_ branch does not store cev into phase_combine_ev_ for deferred wait")

    wc_fns = [f for f in funcs if f["name"] == "wait_phase_combine"]
    if not wc_fns:
        errs.append("wait_phase_combine function not found")
    else:
        wc = wc_fns[0]
        wc_c = compact_code(wc["body"])
        if "wait_and_throw" not in wc_c:
            errs.append("wait_phase_combine does not wait on the deferred combine event")
        reach_bodies = [wc["body"]] + [f["body"] for f in _reachable_functions([wc["body"]], funcs)]
        reach_code = strip_cpp_comments("\n".join(reach_bodies))
        has_ts = ("get_profiling_info" in reach_code or "command_start" in reach_code or "command_end" in reach_code)
        if not ("profile_ep_" in reach_code and has_ts):
            errs.append("wait_phase_combine profile_ep_ accounting does not use GPU event timestamps")

    return errs


# ---------------------------------------------------------------------------
# Self-contained clean fixtures (pure CPU tests, independent of on-disk Track A/B state).
# ---------------------------------------------------------------------------

FIXTURE_MLA_FAST = b"// hash-pinned reference fast header\n#pragma once\nstruct V3 {}\n"

FIXTURE_HC = """
#pragma once
struct HostCacheKey {
    int quality_mode = 0;
    int moe_top_k = 0;
    unsigned decode_wire_req = 0;
};
"""

FIXTURE_HC_KEY_GRAPH = """
struct Graph {
    HostCacheKey hc_key() const noexcept {
        HostCacheKey k;
        k.quality_mode = 0;
        return k;
    }
};
"""

FIXTURE_EP = r"""
#pragma once
#include <cstdint>
#include <cstring>
#include <cstdlib>
namespace dsv41_ep {
inline bool env_flag_on_default_true(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !v || std::strcmp(v, "0") != 0;
}
}
constexpr uint16_t kEmptyDirectSlot = 0xFFFFu;

#ifndef B70_XE_LPG
template <int TopK, bool HasShexp>
[[gnu::always_inline]] inline void direct_combine_vec4_block(const sycl::nd_item<1>& it,
    const float* const (&p)[6], const float* shexp, float* out, size_t n_items, int D, const uint16_t* slot_map) {
    namespace sx = sycl::ext::oneapi::experimental;
    constexpr sx::properties block{sx::data_placement_striped, sx::contiguous_memory, sx::full_group, sx::alignment<16>};
    const auto sg = it.get_sub_group();
    const size_t first = it.get_global_id(0) - sg.get_local_linear_id();
    if (first >= n_items) return;
    const uint32_t g = sycl::group_broadcast(sg, uint32_t(first / 16));
    const uint32_t row = uint32_t(D) / 64u;
    const size_t m = g / row, d = size_t(g % row) * 64u, at = size_t(g) * 64u;
    const auto load = [&](int k) {
        const uint16_t e = sycl::group_broadcast(sg, sg.leader() ? slot_map[m * TopK + size_t(k)] : uint16_t{0});
        if (e == kEmptyDirectSlot) return sycl::float4(0.0f);
        const int r = int(e & 7u);
        const float* pr = p[r];
        sycl::float4 v;
        sx::group_load(sg, global(pr + size_t(e >> 3) * size_t(D) + d), v, block);
        return v;
    };
    sycl::float4 acc = load(0);
#pragma unroll
    for (int k = 1; k < TopK; ++k) acc = acc + load(k);
    if constexpr (HasShexp) {
        sycl::float4 sv;
        sx::group_load(sg, global(shexp + at), sv, block);
        acc = acc + sv;
    } else {
        acc = acc + 0.0f;
    }
    sx::group_store(sg, acc, global(out + at), block);
}
#endif

struct Ep6Comm {
    bool ep_vec4_block_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_EP_VEC4_BLOCK");
    bool profile_ep_ = false;
    bool async_combine_ = false;
    bool phase_combine_valid_[2] = {false, false};
    sycl::event phase_combine_ev_[2]{};
    float sub_prof_[1];

    template <int TopK>
    void launch_combine(q_t& qo, int M, int D) {
        if (ep_vec4_block_ && D >= 64 && D % 64 == 0) {
            launch_direct_combine_vec4_block<TopK>(qo, M, D);
        }
    }

    void exchange_tail(q_t& qo, sycl::event& cev_ref, int ph) {
        const sycl::event cev = launch_cev(qo);
        if (async_combine_) {
            if (profile_ep_) {
                phase_combine_ev_[static_cast<size_t>(ph)] = cev;
                phase_combine_valid_[static_cast<size_t>(ph)] = true;
            } else {
                phase_combine_ev_[static_cast<size_t>(ph)] = cev;
                phase_combine_valid_[static_cast<size_t>(ph)] = true;
            }
        } else {
            qo.wait_and_throw();
        }
    }

    double timestamp_diff_us(sycl::event ev) {
        auto t0 = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
        auto t1 = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
        return double(t1 - t0) * 1e-3;
    }

    void wait_phase_combine(int ph) {
        if (ph >= 0 && ph < 2 && phase_combine_valid_[static_cast<size_t>(ph)]) {
            auto& ev = phase_combine_ev_[static_cast<size_t>(ph)];
            ev.wait_and_throw();
            if (profile_ep_) {
                try { sub_prof_[0] += timestamp_diff_us(ev); } catch (...) {}
            }
            phase_combine_valid_[static_cast<size_t>(ph)] = false;
            phase_combine_ev_[static_cast<size_t>(ph)] = {};
        }
    }
};
"""

FIXTURE_V4 = r"""
#pragma once
#include <cstdint>

namespace b70::dsv41_attn {
constexpr bool select_lossless_mla_v4(int M, int ratio, int k_sel) noexcept {
    return M >= 16 && M <= 512 && ratio >= 0 && ratio <= 2 && k_sel >= 0 && k_sel <= 512;
}

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
namespace detail::mla_v4 {
inline float sum16(sub_group_t sg, float v) {
    v += permute_xor(sg, v, 8);
    v += permute_xor(sg, v, 4);
    v += permute_xor(sg, v, 2);
    v += permute_xor(sg, v, 1);
    return v;
}
}

struct Dsv41LosslessMlaH16V4Kernel {
    const float* q_rot;
    const float* out;
    float scale;
    auto get(props_tag_t) const {
        return props{grf_size<128>{}, sub_group_size<16>{}};
    }
    void operator()(nd_item_t it) const {
        const int l = int(it.get_local_linear_id());
        float q_reg[32];
#pragma unroll
        for (int t = 0; t < 32; ++t) q_reg[t] = q_rot[l + 16 * t];
        float dot = 0.0f;
        for (int t = 0; t < 32; ++t) dot = dot + mul_rounded(q_reg[t], scale);
        float score = detail::mla_v4::sum16(it.get_sub_group(), dot);
        es::slm_block_store<float, 1>(0, es::simd<float, 1>(score), es::properties{es::alignment<4>});
        out[l] = score + 0.0f;
    }
};

inline bool try_launch_lossless_mla_v4(queue_t& q, const float* q_rot, float* out, int M, int K_len) {
    if (!select_lossless_mla_v4(M, 2, K_len)) return false;
    q.parallel_for(range_t(M * 64), Dsv41LosslessMlaH16V4Kernel{q_rot, out, 1.0f});
    return true;
}
#endif
} // namespace b70::dsv41_attn
"""

FIXTURE_GRAPH = r"""
#include "xe2_dsv41_lossless_mla_fast.hpp"
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "xe2_dsv41_lossless_mla_v4.hpp"
#endif
struct HostCacheKey { int quality_mode; };
struct Block { int il; float ratio; };
struct Graph {
    bool balanced_mode_ = false;
    bool ll_mla_v4_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_LL_MLA_V4");
    void print_banner() {
        printf("ll_mla_v4=%d\n", int(ll_mla_v4_));
    }
    HostCacheKey hc_key() const noexcept {
        HostCacheKey k;
        k.quality_mode = balanced_mode_ ? 1 : 0;
        return k;
    }
    void attend_and_update_window_tiled(q_t& q, const Block& b, int M) { (void)q; (void)b; (void)M; }
    void attention(q_t& q, const Block& b, int M, int pos0) {
        bool fast_done = false;
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
        if (!balanced_mode_ && ll_mla_v4_ && M >= 16 && verify_rows_ == 0) {
            fast_done = b70::dsv41_attn::try_launch_lossless_mla_v4(q, rk_q, rk_out, M, b.ratio);
        }
#endif
        if (!fast_done) attend_and_update_window_tiled(q, b, M);
    }
    int verify_rows_ = 0;
    float* rk_q = nullptr;
    float* rk_out = nullptr;
};
"""


# ---------------------------------------------------------------------------
# Unittests.
# ---------------------------------------------------------------------------

def _rand_f32_bits(rng: __import__("random").Random, exp_lo: int = 1, exp_hi: int = 254,
                   allow_zero: bool = True) -> int:
    e = rng.randint(exp_lo, exp_hi)
    f = rng.randrange(1 << 23)
    s = rng.randrange(2) << 31
    return s | (e << 23) | f


class DeepSeek41W44CpuTests(unittest.TestCase):
    def _must_fail(self, label: str, fn) -> None:
        """Assert `fn` signals a real failure (raises or returns non-empty error list / False)."""
        failed = False
        try:
            res = fn()
            if isinstance(res, list):
                failed = len(res) > 0
            elif isinstance(res, bool):
                failed = not res
            else:
                raise AssertionError(f"must_fail({label}): helper returned unsupported type {type(res)}")
        except (AssertionError, ValueError, KeyError, IndexError):
            failed = True
        if not failed:
            self.fail(f"must_fail({label}): mutation produced NO failure (no-op or weak oracle)")

    def _mut(self, text: str, old: str, new: str, count: int = 1) -> str:
        self.assertNotEqual(old, new, f"refusing no-op mutation {old!r}")
        actual = text.count(old)
        self.assertEqual(actual, count, f"mutation anchor count mismatch for {old!r}: got {actual}, want {count}")
        out = text.replace(old, new, count)
        self.assertNotEqual(out, text)
        return out

    def test_fp32_integer_primitives_exact(self) -> None:
        import random
        # Cross-check against hardware C float struct.pack rounding over dense random sweeps.
        rng = random.Random(20261227)
        checked = 0
        for _ in range(20000):
            a = _rand_f32_bits(rng, 40, 210)
            b = _rand_f32_bits(rng, 40, 210)
            fa, fb = f32_val(a), f32_val(b)
            self.assertEqual(f32_add_bits(a, b), f32_bits(fa + fb))
            self.assertEqual(f32_mul_bits(a, b), f32_bits(fa * fb))
            checked += 2
        # Subnormal and boundary sweeps (exact integer reference is ground truth; cross-check struct).
        sub_pool = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x00000002, 0x00000003,
                    0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000, 0x00400000, 0x00400001]
        for a in sub_pool:
            for b in sub_pool:
                self.assertEqual(f32_add_bits(a, b), f32_bits(f32_val(a) + f32_val(b)), f"add {a:x}+{b:x}")
                self.assertEqual(f32_mul_bits(a, b), f32_bits(f32_val(a) * f32_val(b)), f"mul {a:x}*{b:x}")
                checked += 2
        # Signed zero and cancellation invariants.
        self.assertEqual(f32_add_bits(F32_NEG_ZERO, F32_NEG_ZERO), F32_NEG_ZERO)
        self.assertEqual(f32_add_bits(F32_NEG_ZERO, F32_POS_ZERO), F32_POS_ZERO)
        self.assertEqual(f32_add_bits(f32_bits(1.5), f32_bits(-1.5)), F32_POS_ZERO)
        # Tie-to-even check: 1.0 + 2^-24 (half ulp of 1.0) is an exact tie and rounds to even 0x3f800000.
        one = f32_bits(1.0)
        half_ulp = f32_bits(2.0 ** -24)
        self.assertEqual(f32_add_bits(one, half_ulp), 0x3F800000)
        # Just above tie (1.0 + 2^-24 + 2^-45, exact small operand) must round up to 0x3f800001.
        above_tie_small = f32_bits(2.0 ** -24 + 2.0 ** -45)
        self.assertEqual(f32_add_bits(one, above_tie_small), 0x3F800001)
        self.assertGreater(checked, 40000)

    def test_mla_16lane_oracle_bitwise(self) -> None:
        import random
        rng = random.Random(44)
        scale = f32_bits(0.08838834764831845)  # 1/sqrt(128) or typical scale; exact FP32 bits used directly
        scale = f32_bits(1.0 / math.sqrt(512.0))

        # Construct a deterministic cancellation + subnormal + -0.0f vector set.
        q = [_rand_f32_bits(rng, 110, 140) for _ in range(512)]
        k = [_rand_f32_bits(rng, 110, 140) for _ in range(512)]
        for i, b in [(0, F32_NEG_ZERO), (16, F32_NEG_ZERO), (32, 0x00000001), (48, 0x007FFFFF),
                     (64, 0x00800000), (80, 0x80000001), (128, f32_bits(1e20)), (144, f32_bits(-1e20))]:
            q[i] = b
            k[i] = f32_bits(1.0) if i % 3 else F32_NEG_ZERO
        lane_dots = mla_lane_dots_bits(q, k)
        self.assertEqual(len(lane_dots), 16)
        tree = sum16_f32_bits(lane_dots)
        self.assertTrue(all(v == tree[0] for v in tree))
        score = mla_score_bits(q, k, scale)

        # Find a deterministic cancellation vector where naive sequential 512-term dot differs from the tree.
        order_sensitive = False
        for trial in range(500):
            q2 = [_rand_f32_bits(rng, 100, 150) for _ in range(512)]
            k2 = [f32_bits(rng.uniform(-2.0, 2.0)) for _ in range(512)]
            # Inject large cancelling pairs with tiny residual mantissas in lanes 0 and 1.
            q2[0] = f32_bits(2.0 ** 20)
            k2[0] = f32_bits(1.0)
            q2[16] = f32_bits(-2.0 ** 20 + 1.0)
            k2[16] = f32_bits(1.0)
            t_lanes = sum16_f32_bits(mla_lane_dots_bits(q2, k2))
            s_seq = F32_POS_ZERO
            for i in range(512):
                s_seq = f32_add_bits(s_seq, f32_mul_bits(q2[i], k2[i]))
            if s_seq != t_lanes[0]:
                order_sensitive = True
                # Butterfly reduction vs sequential lane order also differs in bits.
                seq_lanes = F32_POS_ZERO
                ld = mla_lane_dots_bits(q2, k2)
                for v in ld:
                    seq_lanes = f32_add_bits(seq_lanes, v)
                if seq_lanes != t_lanes[0]:
                    self._must_fail("sequential lane reduction vs sum16 butterfly",
                                    lambda: seq_lanes == t_lanes[0])
                break
        self.assertTrue(order_sensitive, "failed to find a reduction-order-sensitive MLA vector")

        # FMA contraction mutation (round once instead of mul then add) must differ in bits on real vectors.
        found_fma_diff = False
        for _ in range(200):
            qq = [_rand_f32_bits(rng, 90, 160) for _ in range(512)]
            kk = [_rand_f32_bits(rng, 90, 160) for _ in range(512)]
            sep_lane0 = F32_POS_ZERO
            fma_lane0 = F32_POS_ZERO
            for t in range(32):
                idx = 0 + 16 * t
                sep_lane0 = f32_add_bits(sep_lane0, f32_mul_bits(qq[idx], kk[idx]))
                fma_lane0 = fma_f32_bits_f64(qq[idx], kk[idx], fma_lane0)
            if sep_lane0 != fma_lane0:
                found_fma_diff = True
                self._must_fail("FMA-contraction dot vs separate mul+add lane oracle",
                                lambda: sep_lane0 == fma_lane0)
                break
        self.assertTrue(found_fma_diff, "random sweep failed to find FMA vs mul+add difference")

        # Preserve -0.0f from final normalization (matching V3/V4: (-2^-149) * 0.5 -> -0.0f).
        neg_sub = mla_pv_out_bits([0x80000001], [f32_bits(1.0)], f32_bits(0.5))
        self.assertEqual(neg_sub, F32_NEG_ZERO, "PV output must preserve -0.0f from (-2^-149) * 0.5")
        out_zero = mla_pv_out_bits([F32_POS_ZERO, F32_POS_ZERO], [F32_NEG_ZERO, F32_NEG_ZERO], f32_bits(1.0))
        self.assertEqual(out_zero, F32_POS_ZERO, "acc starting at +0.0f keeps +0.0f + (-0.0f) == +0.0f")
        # Subnormal PV products under separate mul+add.
        pv_sub = mla_pv_out_bits([f32_bits(2.0), f32_bits(-2.0)],
                                 [0x00000001, 0x00000001], f32_bits(1.0))
        self.assertEqual(pv_sub, F32_POS_ZERO)  # 2*min_sub + (-2*min_sub) exact cancellation -> +0.0f

    def test_direct_combine_oracle_bitwise_and_block_layout(self) -> None:
        import random
        rng = random.Random(6)
        # Non-associative cancellation: (a + b) + c != a + (b + c) in FP32.
        A, B, C = f32_bits(1e8), f32_bits(-1e8), f32_bits(1.0)
        left = f32_add_bits(f32_add_bits(A, B), C)
        right = f32_add_bits(A, f32_add_bits(B, C))
        self.assertNotEqual(left, right)

        slots = [[A, f32_bits(3.0), F32_NEG_ZERO], [B, f32_bits(-3.0), F32_NEG_ZERO],
                 [C, f32_bits(0.125), F32_POS_ZERO], None,
                 [f32_bits(1e-30), f32_bits(1.0), F32_NEG_ZERO], [f32_bits(-1e-30), F32_NEG_ZERO, F32_NEG_ZERO]]
        shexp = [f32_bits(7.0), F32_NEG_ZERO, F32_POS_ZERO]

        ref = direct_combine_vec_f32(slots, True, shexp, top_k=6)
        # Manual left-to-right k=0..5 then shexp check element 0.
        acc = A
        for v in (B, C, F32_POS_ZERO, f32_bits(1e-30), f32_bits(-1e-30)):
            acc = f32_add_bits(acc, v)
        acc = f32_add_bits(acc, f32_bits(7.0))
        self.assertEqual(ref[0], acc)
        # Column 2 has -0.0f in slots and F32_POS_ZERO shexp -> exact bit expectation.
        self.assertEqual(ref[2], f32_pos_or_zero_expected())

        # Reverse-order mutation k=5..0 differs on non-associative row -> must fail bitwise comparison.
        rev_slots = list(reversed(slots))
        rev = direct_combine_vec_f32(rev_slots, True, shexp, top_k=6)
        self._must_fail("reversed k order direct_combine", lambda: rev[0] == ref[0])

        # Pairwise tree mutation: ((s0+s1)+(s2+s3))+((s4+s5)+sh) must differ on a non-associative row.
        def p_add(a: int, b: int) -> int:
            return f32_add_bits(a, b)
        pair_sensitive = False
        for _ in range(500):
            mag = lambda: f32_bits(rng.choice([-1.0, 1.0]) * (2.0 ** rng.randint(15, 26)) + rng.uniform(-4, 4))
            sv = [mag() for _ in range(6)]
            shv = mag()
            ltr = direct_combine_elem_f32(sv, True, shv, 6)
            pair = p_add(p_add(p_add(sv[0], sv[1]), p_add(sv[2], sv[3])), p_add(p_add(sv[4], sv[5]), shv))
            if pair != ltr:
                pair_sensitive = True
                self._must_fail("pairwise-tree direct_combine", lambda: pair == ltr)
                break
        self.assertTrue(pair_sensitive, "failed to find pairwise-vs-left-to-right sensitive row")

        # !HasShexp exact +0.0f canonicalization: lone -0.0f must produce +0.0f bits.
        lone_neg = direct_combine_vec_f32([[F32_NEG_ZERO], None, None, None, None, None], False, None, top_k=6)
        self.assertEqual(lone_neg, [F32_POS_ZERO])
        # Missing +0.0f canonicalization mutation would preserve -0.0f -> must fail.
        self._must_fail("missing +0.0f canonicalization when !HasShexp", lambda: F32_NEG_ZERO == lone_neg[0])

        # has_shexp=True adds real shexp FP32 value last (left-to-right after k=5).
        sh = direct_combine_vec_f32([None, None, None, None, None, None], True, [f32_bits(2.5)], top_k=6)
        self.assertEqual(sh, [f32_bits(2.5)])

        # Vec4 block mapping & guards: 16 lanes x float4 = 64 floats per SG step, D % 64 == 0.
        self.assertFalse(vec4_block_eligible(63))
        self.assertFalse(vec4_block_eligible(66))
        self.assertFalse(vec4_block_eligible(64, ptr_addr=2))
        self.assertTrue(vec4_block_eligible(64))
        self.assertTrue(vec4_block_eligible(5120))
        self.assertEqual(vec4_block_index_map(0, 5120), (0, 0))
        self.assertEqual(vec4_block_index_map(1, 5120), (0, 64))
        self.assertEqual(vec4_block_index_map(80, 5120), (1, 0))  # row = D/64 = 80 groups per token row

        # Simulate block path on D=128, M=3 rows: every output element matches scalar oracle 0-ULP.
        D, M = 128, 3
        base_slots = [[f32_bits(rng.uniform(-4.0, 4.0)) for _ in range(M * D)] for _ in range(6)]
        # Place empty slots by writing None entries per element via a custom list.
        scalar_out: list[list[int]] = []
        vec4_out: list[int] = [0] * (M * D)
        covered = [False] * (M * D)
        for g in range(M * (D // 64)):
            m_row, d0 = vec4_block_index_map(g, D)
            for lane in range(16):
                for e in range(4):
                    col = d0 + lane * 4 + e
                    flat = m_row * D + col
                    vals = [s[flat] if (r + flat) % 7 != 0 else None for r, s in enumerate(base_slots)]
                    got = direct_combine_elem_f32(vals, has_shexp=True, shexp_bits=base_slots[0][flat] & 0, top_k=6)
                    self.assertFalse(covered[flat])
                    covered[flat] = True
                    vec4_out[flat] = got
        # Compare against per-row scalar oracle on identical slot selection rule.
        for m_row in range(M):
            row_slots: list[list[int] | None] = []
            for r in range(6):
                row = [base_slots[r][m_row * D + c] if (r + m_row * D + c) % 7 != 0 else None for c in range(D)]
                row_slots.append(row)  # type: ignore[arg-type]
            # Build mixed None/value per column directly.
            for col in range(D):
                vals = [row_slots[r][col] for r in range(6)]  # type: ignore[index]
                exp = direct_combine_elem_f32(vals, True, F32_POS_ZERO, 6)  # type: ignore[arg-type]
                self.assertEqual(vec4_out[m_row * D + col], exp)
        self.assertTrue(all(covered))

    def test_track_a_clean_fixture_and_mutations(self) -> None:
        base_args = (FIXTURE_V4, FIXTURE_GRAPH, FIXTURE_MLA_FAST, FIXTURE_MLA_FAST,
                     FIXTURE_HC, FIXTURE_HC, FIXTURE_GRAPH, FIXTURE_EP)
        errs = run_track_a_checks(*base_args)
        self.assertEqual(errs, [], f"clean Track A fixture failed: {errs}")

        def ta(v4: str = FIXTURE_V4, graph: str = FIXTURE_GRAPH, fast_cur: bytes = FIXTURE_MLA_FAST,
               hc: str = FIXTURE_HC, hc_graph_ref: str = FIXTURE_GRAPH) -> list[str]:
            return run_track_a_checks(v4, graph, fast_cur, FIXTURE_MLA_FAST,
                                      hc, FIXTURE_HC, hc_graph_ref, FIXTURE_EP)

        # 1. Default-ON env flag flipped to default-false.
        g_def_false = self._mut(FIXTURE_GRAPH,
                                'env_flag_on_default_true("B70_DSV41_LL_MLA_V4")',
                                'dsv41_ep::env_flag_on_default_true("B70_DSV41_LL_MLA_V4") && false')
        self._must_fail("LL_MLA_V4 default false", lambda: ta(graph=g_def_false))

        # 2. Env flag parsed more than once (uncached getenv in dispatch).
        g_uncached = self._mut(
            FIXTURE_GRAPH,
            'if (!balanced_mode_ && ll_mla_v4_ && M >= 16 && verify_rows_ == 0) {',
            'if (!balanced_mode_ && std::getenv("B70_DSV41_LL_MLA_V4") && ll_mla_v4_ && M >= 16) {')
        self._must_fail("LL_MLA_V4 getenv per dispatch (not cached once)", lambda: ta(graph=g_uncached))

        # 3. grf_size<256> substitution (both GRF checks fire).
        v_grf256 = self._mut(FIXTURE_V4, "grf_size<128>{}", "grf_size<256>{}")
        self._must_fail("grf_size<256> forbidden", lambda: ta(v4=v_grf256))

        # 4. grf_size<128> removed without <256>.
        v_no_grf = self._mut(FIXTURE_V4, "grf_size<128>{}", "grf_size<64>{}")
        self._must_fail("grf_size<128> missing", lambda: ta(v4=v_no_grf))

        # 5. esx::fma introduced (even in a helper used in math).
        v_esx_fma = self._mut(FIXTURE_V4, "float score = detail::mla_v4::sum16(it.get_sub_group(), dot);",
                              "float score = esx::fma(dot, scale, 0.0f);")
        self._must_fail("esx::fma in V4 header", lambda: ta(v4=v_esx_fma))

        # 6. Method .fma( introduced.
        v_dot_fma = self._mut(FIXTURE_V4, "dot = dot + mul_rounded(q_reg[t], scale);", "dot = dot.fma(q_reg[t], scale);")
        self._must_fail(".fma( in V4 header", lambda: ta(v4=v_dot_fma))

        # 7. Xe-LPG preprocessor guard removed -> grf_size<128> kernel leaks into LPG build.
        v_lpg_leak = self._mut(FIXTURE_V4,
                               "#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)",
                               "#if !defined(B70_SHARED_HOST_ONLY)")
        self._must_fail("missing B70_XE_LPG guard", lambda: ta(v4=v_lpg_leak))

        # 8. Host-only guard removed.
        v_host_leak = self._mut(FIXTURE_V4,
                                "#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)",
                                "#if !defined(B70_XE_LPG)")
        self._must_fail("missing B70_SHARED_HOST_ONLY guard", lambda: ta(v4=v_host_leak))

        # 9. xe2_dsv41_lossless_mla_fast.hpp byte modified (hash-pin break).
        bad_fast = FIXTURE_MLA_FAST + b"// touched\n"
        self.assertNotEqual(bad_fast, FIXTURE_MLA_FAST)
        self._must_fail("mla_fast header byte modified", lambda: ta(fast_cur=bad_fast))

        # 10. HostCacheKey bit added to hc_key() (plus dummy use of ll_mla_v4_ to isolate key diff check).
        g_hc_bit = self._mut(FIXTURE_GRAPH, "k.quality_mode = balanced_mode_ ? 1 : 0;",
                             "k.quality_mode = (balanced_mode_ ? 1 : 0) | (ll_mla_v4_ ? 4 : 0);")
        self._must_fail("hc_key() new bit vs reference", lambda: ta(graph=g_hc_bit))

        # 11. struct HostCacheKey field added.
        hc_new_field = self._mut(FIXTURE_HC, "unsigned decode_wire_req = 0;",
                                 "unsigned decode_wire_req = 0;\n    unsigned mla_v4_bit = 0;")
        self._must_fail("struct HostCacheKey new field", lambda: ta(hc=hc_new_field))

        # 12. Dispatch hook gate no longer checks ll_mla_v4_.
        g_ungated = self._mut(FIXTURE_GRAPH,
                              "if (!balanced_mode_ && ll_mla_v4_ && M >= 16 && verify_rows_ == 0) {",
                              "if (!balanced_mode_ && M >= 16) {")
        self._must_fail("V4 hook missing ll_mla_v4_ gate", lambda: ta(graph=g_ungated))

        # 13. Startup banner token removed.
        g_no_banner = self._mut(FIXTURE_GRAPH, 'printf("ll_mla_v4=%d\\n", int(ll_mla_v4_));', 'printf("x=%d\\n", 0);')
        self._must_fail("banner token removed", lambda: ta(graph=g_no_banner))

        # 14. Include of V4 header removed.
        g_no_inc = self._mut(FIXTURE_GRAPH, '#include "xe2_dsv41_lossless_mla_v4.hpp"', "")
        self._must_fail("V4 header include removed", lambda: ta(graph=g_no_inc))

        # 15. Scalar SLM alignment overstated (16B instead of 4B) or mul_rounded removed.
        v_bad_align = self._mut(FIXTURE_V4, "es::alignment<4>", "es::alignment<16>")
        self._must_fail("V4 scalar SLM alignment overstated to 16B", lambda: ta(v4=v_bad_align))
        v_bad_mul = self._mut(FIXTURE_V4, "mul_rounded(q_reg[t], scale)", "q_reg[t] * scale")
        self._must_fail("V4 mul_rounded anti-contraction removed", lambda: ta(v4=v_bad_mul))

        # Direct production TU include isolation check + mutations.
        clean_files = {
            "arcane/src/models/mla_moe_tu.cpp": '#include "deepseek41_graph.hpp"\n',
            "arcane/tools/b70_engine.cpp": '#include "model_factories.hpp"\n',
        }
        self.assertEqual(direct_mla_v4_include_violations(clean_files), [])
        bad_files = dict(clean_files)
        bad_files["arcane/tools/b70_engine.cpp"] = '#include "../include/kernels/attention/xe2_dsv41_lossless_mla_v4.hpp"\n'
        self._must_fail("b70_engine.cpp directly includes V4 header",
                        lambda: direct_mla_v4_include_violations(bad_files))

    def test_track_b_clean_fixture_and_mutations(self) -> None:
        self.assertEqual(check_track_b(FIXTURE_EP), [], f"clean Track B fixture failed: {check_track_b(FIXTURE_EP)}")

        # 1. B70_DSV41_EP_VEC4_BLOCK default false (env_flag_on_default_true -> false literal).
        ep_false = self._mut(FIXTURE_EP,
                             'bool ep_vec4_block_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_EP_VEC4_BLOCK");',
                             'bool ep_vec4_block_ = false;')
        # Default false via helper removed AND literal false -> fails missing/default-true check.
        self._must_fail("EP_VEC4_BLOCK default false literal", lambda: check_track_b(ep_false))

        ep_env_default_false = self._mut(FIXTURE_EP, 'return !v || std::strcmp(v, "0") != 0;',
                                         'return v && std::strcmp(v, "1") == 0;')
        self._must_fail("env_flag_on_default_true mutated to opt-in", lambda: check_track_b(ep_env_default_false))

        # 2. Cached flag never used (only declaration -> <2 occurrences).
        ep_unused = self._mut(FIXTURE_EP, "if (ep_vec4_block_ && D >= 64 && D % 64 == 0) {",
                              "if (D >= 64 && D % 64 == 0) {")
        self._must_fail("cached EP_VEC4_BLOCK flag unused", lambda: check_track_b(ep_unused))

        # 3. group_load replaced by scalar assignment (kernel no longer block-load path).
        ep_no_gl = self._mut(FIXTURE_EP,
                             "sx::group_load(sg, global(pr + size_t(e >> 3) * size_t(D) + d), v, block);",
                             "v = sycl::float4(pr[size_t(e >> 3) * size_t(D) + d]);")
        # Still has group_load for shexp, so group_load alone remains; also remove shexp group_load and group_store to test pure removal:
        self._must_fail("group_load removed from peer loads", lambda: check_track_b(ep_no_gl))

        ep_no_gs = self._mut(FIXTURE_EP, "sx::group_store(sg, acc, global(out + at), block);",
                             "out[at] = acc.x();")
        self._must_fail("group_store removed", lambda: check_track_b(ep_no_gs))

        # 4. Left-to-right sum order reversed (`load(k) + acc`).
        ep_rev_add = self._mut(FIXTURE_EP, "acc = acc + load(k);", "acc = load(k) + acc;")
        self._must_fail("FP32 sum operand order reversed", lambda: check_track_b(ep_rev_add))

        # 5. Reverse loop k = TopK - 1 down to 0.
        ep_rev_loop = self._mut(FIXTURE_EP, "for (int k = 1; k < TopK; ++k) acc = acc + load(k);",
                                "for (int k = TopK - 1; k >= 0; --k) acc = acc + load(k);")
        self._must_fail("k loop reversed", lambda: check_track_b(ep_rev_loop))

        # 6. D % 64 == 0 guard removed.
        ep_no_dmod = self._mut(FIXTURE_EP, "if (ep_vec4_block_ && D >= 64 && D % 64 == 0) {",
                               "if (ep_vec4_block_ && D >= 64) {")
        self._must_fail("D % 64 == 0 guard removed", lambda: check_track_b(ep_no_dmod))

        # 7. D >= 64 lower bound removed.
        ep_no_dmin = self._mut(FIXTURE_EP, "if (ep_vec4_block_ && D >= 64 && D % 64 == 0) {",
                               "if (ep_vec4_block_ && D % 64 == 0) {")
        self._must_fail("D >= 64 guard removed", lambda: check_track_b(ep_no_dmin))

        # 8. +0.0f canonicalization when !HasShexp removed.
        ep_no_zero = self._mut(FIXTURE_EP, "    } else {\n        acc = acc + 0.0f;\n    }",
                               "    } else {\n    }")
        self._must_fail("+0.0f when !HasShexp removed", lambda: check_track_b(ep_no_zero))

        # 9. B70_XE_LPG guard removed around kernel -> candidate survives in LPG active preproc.
        ep_lpg_leak = self._mut(FIXTURE_EP, "#ifndef B70_XE_LPG\n", "#ifndef B70_SOME_OTHER_LPG_MACRO\n")
        self._must_fail("B70_XE_LPG guard removed from Vec4 block kernel", lambda: check_track_b(ep_lpg_leak))

        # 10. FMA injected into combine loop.
        ep_fma = self._mut(FIXTURE_EP, "acc = acc + load(k);", "acc = esx::fma(load(k), sycl::float4(1.0f), acc);")
        self._must_fail("esx::fma in combine sum", lambda: check_track_b(ep_fma))

        # 11. Track B2: blocking cev copy wait reintroduced inside async_combine_ profile branch.
        ep_block_ev = self._mut(FIXTURE_EP,
                                "            if (profile_ep_) {\n"
                                "                phase_combine_ev_[static_cast<size_t>(ph)] = cev;\n"
                                "                phase_combine_valid_[static_cast<size_t>(ph)] = true;\n"
                                "            } else {",
                                "            if (profile_ep_) {\n"
                                "                sycl::event ev = cev;\n"
                                "                ev.wait_and_throw();\n"
                                "            } else {")
        self._must_fail("blocking ev.wait_and_throw() under async_combine_ reintroduced",
                        lambda: check_track_b(ep_block_ev))

        # 12. Track B2: direct cev.wait_and_throw() under async_combine_.
        ep_block_cev = self._mut(FIXTURE_EP,
                                 "        if (async_combine_) {",
                                 "        if (async_combine_) {\n            cev.wait_and_throw();")
        self._must_fail("blocking cev.wait_and_throw() under async_combine_", lambda: check_track_b(ep_block_cev))

        # 13. Track B2: deferred phase_combine_ev_ store removed.
        ep_no_store = self._mut(FIXTURE_EP,
                                "phase_combine_ev_[static_cast<size_t>(ph)] = cev;", "// dropped store", count=2)
        self._must_fail("phase_combine_ev_ deferred store removed", lambda: check_track_b(ep_no_store))

        # 14. Track B2: GPU timestamp query removed from wait_phase_combine reachability.
        ep_no_ts = self._mut(FIXTURE_EP,
                             "auto t0 = ev.get_profiling_info<sycl::info::event_profiling::command_start>();",
                             "auto t0 = uint64_t(0);")
        ep_no_ts = self._mut(ep_no_ts,
                             "auto t1 = ev.get_profiling_info<sycl::info::event_profiling::command_end>();",
                             "auto t1 = uint64_t(0);")
        self._must_fail("GPU event timestamps removed from wait_phase_combine", lambda: check_track_b(ep_no_ts))

    def test_track_a_on_disk(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W44_REQUIRE_TRACK_A") == "1"
        v4_text = read_text_resilient(MLA_V4_HEADER)
        graph_text = read_text_resilient(GRAPH_HEADER)
        ep_text = read_text_resilient(EP_HEADER)
        hc_text = read_text_resilient(HC_HEADER)
        mla_fast_bytes = MLA_FAST_HEADER.read_bytes() if MLA_FAST_HEADER.is_file() else b""
        head_fast = git_show_bytes("HEAD", "arcane/include/kernels/attention/xe2_dsv41_lossless_mla_fast.hpp")
        base_fast = git_show_bytes(MLA_FAST_COMMIT, "arcane/include/kernels/attention/xe2_dsv41_lossless_mla_fast.hpp")
        head_hc = git_show_text("HEAD", "arcane/include/runtime/xe2_host_cache.hpp")
        base_graph = git_show_text(BASE_COMMIT, "arcane/src/models/deepseek41_graph.hpp") or git_show_text(
            "HEAD", "arcane/src/models/deepseek41_graph.hpp")
        base_hc = git_show_text(BASE_COMMIT, "arcane/include/runtime/xe2_host_cache.hpp") or head_hc

        errs = run_track_a_checks(v4_text, graph_text, mla_fast_bytes, head_fast or mla_fast_bytes,
                                  hc_text, base_hc or head_hc, base_graph, ep_text)
        if head_fast and base_fast and mla_fast_bytes != base_fast:
            errs.append("xe2_dsv41_lossless_mla_fast.hpp differs from MLA_FAST_COMMIT bytes")
        prod_sources: dict[str, str] = {}
        for p in (ROOT / "arcane").rglob("*.cpp"):
            rel = p.relative_to(ROOT).as_posix()
            if "/tests/" not in rel and not rel.endswith(".test.cpp"):
                try:
                    prod_sources[rel] = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    pass
        iso_errs = direct_mla_v4_include_violations(prod_sources)

        if strict:
            self.assertEqual(errs, [], f"W44 Track-A contract violations ({len(errs)}): {errs[:16]}")
            self.assertEqual(iso_errs, [], f"W44 Track-A TU isolation violations: {iso_errs}")
        elif errs:
            for e in errs[:32]:
                print(f"TRACK_A_PENDING_NOTE: {e}", flush=True)
            print("TRACK_A_PENDING_SUMMARY: Wave-44 Track A contract not yet fully landed on disk; "
                  "CI runs with --require-track-a once Track A lands.", flush=True)
        else:
            self.assertEqual(iso_errs, [])
            print("W44 Track-A source contract ALL PRESENT and passing on current on-disk headers.", flush=True)

    def test_track_b_on_disk(self) -> None:
        strict = "--require-track-b" in sys.argv or os.environ.get("W44_REQUIRE_TRACK_B") == "1"
        ep_text = read_text_resilient(EP_HEADER)
        errs = check_track_b(ep_text)
        if strict:
            self.assertEqual(errs, [], f"W44 Track-B contract violations ({len(errs)}): {errs[:16]}")
        elif errs:
            for e in errs[:32]:
                print(f"TRACK_B_PENDING_NOTE: {e}", flush=True)
            print("TRACK_B_PENDING_SUMMARY: Wave-44 Track B contract not yet landed on disk; "
                  "CI runs with --require-track-b once Track B lands.", flush=True)
        else:
            print("W44 Track-B source contract ALL PRESENT and passing on current on-disk headers.", flush=True)

    def test_track_b2_on_disk(self) -> None:
        ep_text = read_text_resilient(EP_HEADER)
        graph_text = read_text_resilient(GRAPH_HEADER)
        ep_c = strip_cpp_comments(ep_text)
        g_c = strip_cpp_comments(graph_text)
        self.assertIn("discard_events", ep_c, "Dsv41Ep6Comm must reject discard_events queues")
        self.assertIn("deferred_combine_prof", ep_c, "async combine must not double-count sub_prof_.combine_s")
        self.assertIn("combine_unprofiled", ep_c, "unprofiled async combine must not silently report enqueue time as combine_s")
        self.assertIn("combine_enq_s", ep_c, "EpSubProfile must track async combine enqueue time separately")
        self.assertIn("if (!profile_ep_ || !f || profile_printed_) return;", ep_c,
                      "print_ep_profile must guard null FILE* and be idempotent")
        self.assertIn("ep_comm->wait_pending_combines();", g_c,
                      "~DeepSeek41Graph must drain pending combines before reading sub_profile()")
        async_blk = extract_block_text(ep_c, "if (async_combine_)")
        self.assertNotIn("wait_and_throw()", async_blk,
                         "async_combine_ must remain non-blocking even under profile_ep_")
        wait_blk = extract_block_text(ep_c, "void wait_phase_combine(int ph)")
        clr_pos = wait_blk.find("phase_combine_valid_[i] = false;")
        wt_pos = wait_blk.find("wait_and_throw();")
        self.assertTrue(0 <= clr_pos < wt_pos,
                        "wait_phase_combine must clear tracking state before wait_and_throw()")

    def test_test_file_self_hygiene(self) -> None:
        txt = Path(__file__).resolve().read_text(encoding="utf-8")
        self.assertNotIn("/" + "home/steve", txt, "test must not hardcode home directory path")
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", txt), "test contains a Windows colon path")
        self.assertIsNone(re.search(r"(?:^|[\s`(=])/[^\s,|)`\"]*:[^\s,|)`\"]*", txt, flags=re.M),
                          "test contains a colon-containing absolute path")
        self.assertTrue(preproc_balanced(txt))
        for fx in (FIXTURE_EP, FIXTURE_V4, FIXTURE_GRAPH, FIXTURE_HC, FIXTURE_HC_KEY_GRAPH):
            self.assertTrue(preproc_balanced(fx))


def f32_pos_or_zero_expected() -> int:
    # Column 2 values: -0.0, -0.0, +0.0, empty(+0.0), -0.0, -0.0 -> all sum to +0.0f (since second add is -0+-0=-0,
    # then -0 + +0 = +0 and stays +0) + shexp +0.0f -> +0.0f.
    return F32_POS_ZERO


def git_show_bytes(rev: str, repo_path: str) -> bytes | None:
    r = subprocess.run(["git", "show", f"{rev}:{repo_path}"], cwd=ROOT, capture_output=True, timeout=30)
    return r.stdout if r.returncode == 0 else None


def git_show_text(rev: str, repo_path: str) -> str | None:
    b = git_show_bytes(rev, repo_path)
    return b.decode("utf-8") if b is not None else None


def read_text_resilient(p: Path, retries: int = 3) -> str:
    for _ in range(retries):
        try:
            if p.is_file():
                return p.read_text(encoding="utf-8")
        except OSError:
            pass
    return ""


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W44_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    if "--require-track-b" in sys.argv:
        os.environ["W44_REQUIRE_TRACK_B"] = "1"
        sys.argv.remove("--require-track-b")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W44CpuTests)
    )
    if result.wasSuccessful():
        print("W44_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
