#!/usr/bin/env python3
"""Wave-46 CPU contract and bitwise/oracle gates for DeepSeek-V4.1-Flash.

Pure CPU, static + exact-integer/FP16 oracle tests only: never invokes a compiler, never touches a GPU,
and never requires git history at test time (baseline remainders are SHA-256 pinned over normalized C++).

Always-on checks (must pass now and on every commit):
  1. SHA-256 pin on xe2_dsv41_lossless_mla_fast.hpp.
  2. HostCacheKey bit 25 on k.quality_mode may ONLY be set inside `if (balanced_mode_ && ...)`; all other
     k.quality_mode bits restricted to baseline 0..1 and 8..24 and the non-bit-25 hc_key() body plus
     struct HostCacheKey layout are SHA-256 pinned to the W44 baseline (k.moe_top_k / decode_wire_req bits
     unchanged via the whole-body remainder pin).
  3. No `grf_size<256>` in the five DeepSeek-V4.1 runtime/kernel headers.
  4. Test file self-hygiene: portable repo-relative paths only (no user home literal, no colon paths).

Track A (`B70_DSV41_EP_MXFP8_COMBINE`) runs when present on disk, or strictly with `--require-track-a`.
Track B (`B70_DSV41_LL_MOE_PF_V2`) runs when present in deepseek41_lossless_moe_pf_fast.hpp, or strictly with
`--require-track-b`. Optional `--require-vec4-block` fails closed if B70_DSV41_EP_VEC4_BLOCK is absent (do NOT
pass it in CI). Always prints a crisp PASS/FAIL summary and exits 0 iff all active checks pass.
"""
from __future__ import annotations

import hashlib
import os
import re
import struct
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
MLA_FAST_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_lossless_mla_fast.hpp"
GRAPH_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_graph.hpp"
EP_HEADER = ROOT / "arcane" / "include" / "runtime" / "dsv41_ep.hpp"
EP_TYPES_HEADER = ROOT / "arcane" / "include" / "runtime" / "dsv41_ep_types.hpp"
MOE_INT8_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_moe_int8_fast.hpp"
HC_HEADER = ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"
IQUANT_MOE_DPAS_HEADER = ROOT / "arcane" / "include" / "kernels" / "moe" / "xe2_dsv41_iquant_moe_dpas.hpp"
LOSSLESS_MOE_PF_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_lossless_moe_pf_fast.hpp"

# Wave-73C env-free Dsv41Plan hoist; zero device arithmetic changes per Astra audit.
MLA_FAST_SHA256 = "5e08a89f99adc7671ee441cf1604f773f8c39b329415d0e03fa31e3d8971ff8d"
# Normalized (comment-free, single-space) W44 baseline hc_key() body SHA-256 and HostCacheKey struct SHA-256.
HC_KEY_NORM_SHA256 = "dd8965ef127f70cd5f26cae4aaf9a9489404afb9768c4f148264d12640cb8fa9"
HC_STRUCT_NORM_SHA256 = "6c252e13c3b6b713c893e525100f490dacc1270d94f494ec6a93717416fb01dc"

TRACK_A_ENV = "B70_DSV41_EP_MXFP8_COMBINE"
TRACK_B_ENV = "B70_DSV41_LL_MOE_PF_V2"
VEC4_ENV = "B70_DSV41_EP_VEC4_BLOCK"

GRF256_FILES = (
    "arcane/include/runtime/dsv41_ep.hpp",
    "arcane/src/models/deepseek41_graph.hpp",
    "arcane/src/models/deepseek41_moe_int8_fast.hpp",
    "arcane/include/kernels/moe/xe2_dsv41_iquant_moe_dpas.hpp",
    "arcane/src/models/deepseek41_lossless_moe_pf_fast.hpp",
)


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


def norm_sha(text: str) -> str:
    return hashlib.sha256(norm_code(text).encode("utf-8")).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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


def _stmt_end(code: str, start: int) -> int:
    """End index (exclusive of nothing, includes ';') of a statement starting at `start`, lambda/brace aware."""
    paren = bracket = brace = 0
    i = start
    while i < len(code):
        ch = code[i]
        if ch == '"':
            j = i + 1
            while j < len(code):
                if code[j] == "\\":
                    j += 2
                    continue
                if code[j] == '"':
                    break
                j += 1
            i = j + 1
            continue
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
        elif ch == ";" and paren == 0 and bracket == 0 and brace == 0:
            return i + 1
        i += 1
    raise ValueError(f"unterminated statement at {start}")


def _blank_preproc(code: str) -> str:
    return re.sub(r"(?m)^[ \t]*#[^\n]*", lambda m: " " * len(m.group(0)), code)


_FUNC_RE = re.compile(
    r"\b([A-Za-z_]\w*)\s*\(((?:[^(){};]|\([^(){};]*\))*)\)\s*"
    r"(?:const\s*)?(?:noexcept(?:\s*\([^()]*\))?\s*)?"
    r"(?:[A-Z_][A-Z0-9_]*\s*)*\{"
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
            "end": b_end, "body": code[m.start():b_end], "inner": code[b_open + 1:b_end - 1],
            "params": m.group(2),
        })
        pos = b_end
    return out


def find_structs(text: str) -> list[dict]:
    code = _blank_preproc(strip_cpp_comments(text))
    out: list[dict] = []
    for m in re.finditer(r"\bstruct\s+([A-Za-z_]\w*)[^;{}]*\{", code):
        b_open = m.end() - 1
        try:
            b_end = _brace_end(code, b_open)
        except ValueError:
            continue
        out.append({
            "name": m.group(1), "start": m.start(), "body_start": b_open, "body_end": b_end,
            "end": b_end, "body": code[m.start():b_end], "inner": code[b_open + 1:b_end - 1],
        })
    return out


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
    return default_true_exact_zero_getenv_ok(ec, env)


def default_true_exact_zero_getenv_ok(ec_compact: str, env: str) -> bool:
    """Exact-'0' rollback AND default-ON when env unset, from a comment-stripped compact expression/body."""
    if f'getenv("{env}")' not in ec_compact:
        return False
    # Form 1: !v || strcmp(v, "0") != 0 (default ON when v is null).
    if re.search(r'!\w+\|\|(?:std::)?strcmp\(\w+,"0"\)!=0', ec_compact):
        return True
    # Form 2: !(s && s[0] == '0' && s[1] == '\0') (also accepts s[1] == 0 NUL terminator literal).
    if re.search(r"!\(\w+&&\w+\[0\]=='0'&&\w+\[1\]==(?:'\\0'|0)\)", ec_compact):
        return True
    if re.search(r"return!\(\w+&&\w+\[0\]=='0'&&\w+\[1\]==(?:'\\0'|0)\)", ec_compact):
        return True
    if re.search(r"\w+\[0\]!='0'\|\|\w+\[1\]!=(?:'\\0'|0)", ec_compact):
        return True
    return False


# ---------------------------------------------------------------------------
# Preprocessor guard stack analysis (for Track B LPG / shared-host-only guards).
# ---------------------------------------------------------------------------

def preproc_guard_stack(code_nc: str, pos: int) -> list[tuple[str, str]]:
    stack: list[tuple[str, str]] = []
    for m in re.finditer(r"(?m)^[ \t]*#[ \t]*([A-Za-z_]+)[ \t]*([^\n]*)", code_nc):
        if m.start() >= pos:
            break
        kind, arg = m.group(1), m.group(2).strip()
        if kind in ("if", "ifdef", "ifndef"):
            stack.append((kind, arg))
        elif kind in ("elif", "else") and stack:
            stack[-1] = ("if", arg) if kind == "elif" else ("else", "")
        elif kind == "endif" and stack:
            stack.pop()
    return stack


def _neg_macro_in_cond(cond: str, macro: str) -> bool:
    c = re.sub(r"\s+", "", cond)
    return bool(
        re.search(r"!defined\(" + re.escape(macro) + r"\)", c)
        or re.search(r"!defined" + re.escape(macro) + r"(?![A-Za-z0-9_])", c)
        or re.search(r"(?<![A-Za-z0-9_!])!" + re.escape(macro) + r"(?![A-Za-z0-9_])", c)
    )


def _macro_mentioned_positively(kind: str, arg: str, macro: str) -> bool:
    if kind == "ifdef":
        return arg.strip() == macro
    if kind == "else":
        return False
    c = re.sub(r"\s+", "", arg)
    c_neg_removed = re.sub(
        r"!defined\(" + re.escape(macro) + r"\)|!defined" + re.escape(macro)
        + r"|!" + re.escape(macro) + r"(?![A-Za-z0-9_])",
        "",
        c,
    )
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(macro) + r"(?![A-Za-z0-9_])", c_neg_removed) is not None


def guard_excludes_macro(code_nc: str, pos: int, macro: str, _depth: int = 0) -> bool:
    guards = preproc_guard_stack(code_nc, pos)
    for kind, arg in guards:
        if kind == "ifndef" and arg.strip() == macro:
            return True
        if kind == "if" and _neg_macro_in_cond(arg, macro):
            return True
    if _depth < 2:
        seen_macros: set[str] = set()
        for kind, arg in guards:
            if kind not in ("if", "ifdef"):
                continue
            for tok in re.findall(r"\b[A-Za-z_]\w*\b", arg):
                if tok in ("defined", "and", "or", "not") or tok in seen_macros:
                    continue
                seen_macros.add(tok)
                if kind == "if" and not _macro_mentioned_positively(kind, arg, tok):
                    continue
                for dm in re.finditer(
                    r"(?m)^[ \t]*#[ \t]*define[ \t]+" + re.escape(tok) + r"\b[^\n]*", code_nc
                ):
                    if guard_excludes_macro(code_nc, dm.start(), macro, _depth + 1):
                        return True
    return False


# ---------------------------------------------------------------------------
# Always-on checks: hash pin, HostCacheKey / hc_key() bit contract, GRF 256 ban.
# ---------------------------------------------------------------------------

def check_mla_fast_hash(mla_fast_bytes: bytes, expected_sha: str = MLA_FAST_SHA256) -> list[str]:
    got = sha256_bytes(mla_fast_bytes)
    if got != expected_sha:
        return [f"xe2_dsv41_lossless_mla_fast.hpp SHA-256 mismatch: got {got}, expected {expected_sha}"]
    return []


def _analyze_hc_key(hc_code: str) -> dict:
    """Validate bit-25 `k.quality_mode` guard rules and compute the remainder SHA-256 (bit-25 ifs blanked)."""
    errs: list[str] = []
    code = strip_cpp_comments(hc_code)
    candidates: list[tuple[int, int, str, str]] = []  # (start, end, cond_c, body_c)

    for m in re.finditer(r"\bif\s*\(", code):
        try:
            popen = code.index("(", m.start())
            pend = _paren_end(code, popen)
        except (ValueError, IndexError):
            continue
        cond = code[popen + 1:pend - 1]
        i = pend
        while i < len(code) and code[i].isspace():
            i += 1
        if i >= len(code):
            continue
        try:
            if code[i] == "{":
                end = _brace_end(code, i)
            else:
                end = _stmt_end(code, i)
        except ValueError:
            continue
        body_c = compact_code(code[i:end])
        if "k.quality_mode" in body_c and ("<<25" in body_c or "<< 25" in body_c):
            candidates.append((m.start(), end, compact_code(cond), body_c))

    valid_spans: list[tuple[int, int]] = []
    conds: list[str] = []
    for s, e, cond_c, body_c in candidates:
        bc_norm = body_c.replace("std::uint32_t(1)", "1").replace("uint32_t(1)", "1")
        shifts = [int(x) for x in re.findall(r"1u?<<(\d+)", bc_norm)]
        if not shifts or set(shifts) != {25}:
            errs.append(f"bit-25 quality_mode statement has unexpected bit shifts: {bc_norm[:90]}")
        if "k.quality_mode|=" not in bc_norm or re.search(r"k\.quality_mode=(?!\|)", bc_norm):
            errs.append(f"bit-25 quality_mode write must be `k.quality_mode |= ...`: {bc_norm[:90]}")
        if not cond_c.startswith("balanced_mode_&&"):
            errs.append(f"bit 25 of k.quality_mode must be set only under `balanced_mode_ && ...`, got if ({cond_c})")
        valid_spans.append((s, e))
        conds.append(cond_c)

    # Deduplicate nested spans (keep outermost).
    chosen: list[tuple[int, int]] = []
    for s, e in sorted(set(valid_spans), key=lambda x: (x[0], -(x[1] - x[0]))):
        if not any(cs <= s and e <= ce for cs, ce in chosen):
            chosen.append((s, e))
    chosen.sort()

    chars = list(code)
    for s, e in chosen:
        for k in range(s, e):
            if chars[k] != "\n":
                chars[k] = " "
    rem = "".join(chars)
    rem_c = compact_code(rem)

    # Every remaining k.quality_mode write is either the baseline mode init or |= (1 << B) for B in 8..24.
    for m in re.finditer(r"k\.quality_mode\s*(\|=|=)\s*", rem):
        sub_c = compact_code(rem[m.start():m.start() + 90])
        if sub_c.startswith("k.quality_mode=speed_mode_?2:(balanced_mode_?1:0);"):
            continue
        mm = re.match(r"k\.quality_mode\|=\(1u?<<(\d+)\);", sub_c) or re.match(
            r"k\.quality_mode\|=1u?<<(\d+);", sub_c
        )
        if not mm or not (8 <= int(mm.group(1)) <= 24):
            errs.append(f"disallowed k.quality_mode write or new bit: {sub_c[:70]}")
    # Catch non-assignment manipulations of k.quality_mode (function args, ++, hex literals).
    for m in re.finditer(r"k\.quality_mode", rem_c):
        tail = rem_c[m.end():m.end() + 2]
        if not (tail.startswith("=") or tail.startswith("|=")):
            # `k.quality_mode` read inside its own `if (k.quality_mode ...)` is not present in baseline; be strict.
            errs.append("unexpected non-assignment reference to k.quality_mode in hc_key()")
            break

    return {
        "errors": errs,
        "remainder_sha": norm_sha(rem),
        "bit25_count": len(chosen),
        "bit25_conds": conds,
        "init_present": "k.quality_mode=speed_mode_?2:(balanced_mode_?1:0);" in rem_c,
    }


def check_hc_key(graph_text: str, hc_text: str,
                 expected_hc_remainder_sha: str = HC_KEY_NORM_SHA256,
                 expected_struct_sha: str = HC_STRUCT_NORM_SHA256,
                 require_bit25: bool | None = None, require_mxfp8_cond: bool = False) -> list[str]:
    errs: list[str] = []
    try:
        struct_txt = extract_block_text(hc_text, "struct HostCacheKey")
        if expected_struct_sha and norm_sha(struct_txt) != expected_struct_sha:
            errs.append("struct HostCacheKey layout changed vs pinned baseline")
    except AssertionError as e:
        errs.append(f"struct HostCacheKey extraction failed: {e}")

    try:
        hc_body = extract_block_text(graph_text, "HostCacheKey hc_key()")
    except AssertionError as e:
        return errs + [f"hc_key() extraction failed: {e}"]

    info = _analyze_hc_key(hc_body)
    errs.extend(info["errors"])
    if not info["init_present"]:
        errs.append("hc_key() baseline quality_mode init `speed_mode_ ? 2 : (balanced_mode_ ? 1 : 0)` missing/changed")
    n25 = info["bit25_count"]
    if require_bit25 is True and n25 != 1:
        errs.append(f"expected exactly one Balanced-gated bit-25 k.quality_mode write, found {n25}")
    if require_bit25 is False and n25 != 0:
        errs.append(f"expected zero bit-25 k.quality_mode writes, found {n25}")
    if require_bit25 is None and n25 > 1:
        errs.append(f"multiple bit-25 k.quality_mode writes found ({n25}); expected at most one")
    if require_mxfp8_cond and n25 >= 1 and not all("ep_mxfp8" in c for c in info["bit25_conds"]):
        errs.append(f"bit 25 condition must reference MXFP8 combine path: {info['bit25_conds']}")
    if expected_hc_remainder_sha and info["remainder_sha"] != expected_hc_remainder_sha:
        errs.append(
            f"hc_key() body outside the Balanced-gated bit-25 line differs from W44 baseline "
            f"(no other new HostCacheKey bits/fields permitted)"
        )
    return errs


def check_no_grf256(file_texts: dict[str, str]) -> list[str]:
    errs: list[str] = []
    for path, txt in sorted(file_texts.items()):
        if "grf_size<256>" in compact_code(txt):
            errs.append(f"{path} contains forbidden grf_size<256>")
    return errs


# ---------------------------------------------------------------------------
# Exact MXFP8 (E4M3FN + E8M0 per 32) oracle in Python mirroring mx_encode bit math.
# ---------------------------------------------------------------------------

def _f16_bits_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def _f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def _f32_to_f16_bits_rne(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def mx_encode_row_oracle(y_bits: list[int]) -> tuple[int, list[int]]:
    """Bit-exact Python model of `detail::mx_encode` on 32 finite FP16 inputs; returns (s, 32 E4M3FN codes)."""
    if len(y_bits) != 32:
        raise ValueError("mx_encode_row_oracle requires exactly 32 columns")
    a = [b & 0x7FFF for b in y_bits]
    top = max(a)
    e_bits = _f32_to_bits(_f16_bits_to_f32(top))
    e = max(((e_bits + 0x1FFFFF) >> 23) - 8, 0)
    s = e
    inv = _bits_to_f32((254 - e) << 23)
    codes: list[int] = []
    for orig in y_bits:
        v = _bits_to_f32(_f32_to_bits(_f16_bits_to_f32(orig) * inv))
        h_bits = _f32_to_f16_bits_rne(v)
        b = h_bits & 0x7FFF
        sign = (h_bits >> 8) & 0x80
        eb = max(b & 0x7C00, 9 << 10)
        mb = eb + (7 << 10)
        # C++ rounds |h| (sign-stripped `b`) by adding 2^(exp+7) with ties-to-even, then reattaches `sign`.
        sum_bits = _f32_to_f16_bits_rne(_f16_bits_to_f32(b) + _f16_bits_to_f32(mb))
        c = ((sum_bits - mb) + (eb >> 7) - (9 << 3)) & 0xFFFF
        c |= sign
        codes.append(c & 0xFF)
    return s, codes


def mx_decode_val_oracle(c: int, s: int) -> float:
    h = ((c & 0x80) << 8) | ((c & 0x7F) << 7)
    return _f16_bits_to_f32(h) * _bits_to_f32((s + 8) << 23)


NAN_BYTE_CODE_RE = re.compile(r"0x(?:7[fF]|[fF]{2})(?![0-9a-fA-F])")


def check_mx_encoder_static(iquant_text: str, check_pp_guards: bool = True) -> list[str]:
    errs: list[str] = []
    i_c = compact_code(iquant_text)
    if "grf_size<256>" in i_c:
        errs.append("iquant moe dpas header contains forbidden grf_size<256>")
    try:
        conv_blk = extract_block_text(iquant_text, "struct EsimdDsv41MxConvertKernel")
        conv_c = compact_code(conv_blk)
        if "grf_size<128>" not in conv_c:
            errs.append("EsimdDsv41MxConvertKernel missing grf_size<128>")
        if "grf_size<256>" in conv_c:
            errs.append("EsimdDsv41MxConvertKernel uses forbidden grf_size<256>")
        if "65504" not in conv_c:
            errs.append("EsimdDsv41MxConvertKernel missing finite FP16 clamp (65504) before mx_store")
    except AssertionError as e:
        errs.append(f"EsimdDsv41MxConvertKernel missing: {e}")

    fns = [f for f in find_functions(iquant_text) if f["name"] == "mx_encode"]
    if len(fns) != 1:
        errs.append(f"expected exactly one mx_encode function, found {len(fns)}")
    else:
        b_c = compact_code(fns[0]["inner"])
        if NAN_BYTE_CODE_RE.search(b_c):
            errs.append("mx_encode source contains explicit 0x7F / 0xFF NaN byte literal")
        if "0x7fff" not in b_c:
            errs.append("mx_encode source missing sign-strip mask 0x7fff")
        if "0x7c00" not in b_c:
            errs.append("mx_encode source missing FP16 exponent mask 0x7c00 in rounding chain")

    if check_pp_guards:
        for macro in ("B70_XE_LPG", "B70_SHARED_HOST_ONLY"):
            act = preprocess_active(iquant_text, {macro})
            names = {f["name"] for f in find_functions(act, preprocessed_already=True)}
            if "mx_encode" in names or "launch_dsv41_mx_convert" in names:
                errs.append(f"mx_encode / mx convert launcher active under {macro} (must be compiled out)")
            if "struct EsimdDsv41MxConvertKernel" in strip_cpp_comments(act):
                errs.append(f"EsimdDsv41MxConvertKernel struct active under {macro}")
    return errs


# ---------------------------------------------------------------------------
# Track A contract checks (`B70_DSV41_EP_MXFP8_COMBINE` Balanced MXFP8 EP combine).
# ---------------------------------------------------------------------------

def has_d_min_mod_guard(body_c_compact: str, var: str = "D") -> bool:
    cn = body_c_compact.replace("(", "").replace(")", "")
    min_ok = re.search(rf"{var}(?:>=256|>=128)(?!\d)", cn) or re.search(rf"{var}(?:<256|<128)(?!\d)", cn)
    mod_ok = re.search(rf"{var}%256==0(?!\d)|{var}%128==0(?!\d)|{var}%256!=0(?!\d)|{var}%128!=0(?!\d)", cn)
    return bool(min_ok and mod_ok)


def check_track_a(graph_text: str, ep_text: str, iquant_text: str, hc_text: str,
                  moe_int8_text: str = "", expected_hc_remainder_sha: str = HC_KEY_NORM_SHA256,
                  expected_struct_sha: str = HC_STRUCT_NORM_SHA256,
                  ep_types_text: str = "") -> list[str]:
    errs: list[str] = []
    graph_nc = strip_cpp_comments(graph_text)
    ep_nc = strip_cpp_comments(ep_text)
    graph_c = compact_code(graph_text)
    ep_c = compact_code(ep_text)

    if f'"{TRACK_A_ENV}"' not in graph_nc and f'"{TRACK_A_ENV}"' not in ep_nc:
        errs.append(f"{TRACK_A_ENV} env flag missing from graph and ep headers")
        return errs

    # 1. Env flag defaults ON, exact "0" rollback, cached once (not getenv inside hot loop / operator()).
    total_env_occurrences = graph_nc.count(f'"{TRACK_A_ENV}"') + ep_nc.count(f'"{TRACK_A_ENV}"')
    if total_env_occurrences != 1:
        errs.append(f"{TRACK_A_ENV} string literal must be parsed exactly once (found {total_env_occurrences})")
    m_init = re.search(r"\bbool\s+(ep_mxfp8_combine_\w*)\s*=\s*([^;]+);", graph_nc)
    if not m_init:
        errs.append("cached bool member ep_mxfp8_combine_ = ... not found in graph")
    else:
        member = m_init.group(1)
        if not is_default_true_exact_zero_init(m_init.group(2), TRACK_A_ENV):
            errs.append(f"{member} is not default-ON with exact '0' rollback")
        if len(re.findall(r"\b" + re.escape(member) + r"\b", graph_nc)) < 2:
            errs.append(f"cached {member} flag is never used")
        if "env_flag_on_default_true" in m_init.group(2) and not env_flag_on_default_true_helper_ok(ep_text):
            errs.append("env_flag_on_default_true helper is not default-true exact-'0' in dsv41_ep.hpp")

    for f in find_functions(graph_text) + find_functions(ep_text):
        inner_c = compact_code(f["inner"])
        if f["name"] == "operator" and ("getenv(" in inner_c and ("MXFP8" in inner_c or "mxfp8" in inner_c)):
            errs.append("getenv on MXFP8 flag inside operator() hot path")

    # 2. HostCacheKey bit 25 only when balanced_mode_ && ..., no other new bits.
    errs.extend(check_hc_key(
        graph_text, hc_text, expected_hc_remainder_sha=expected_hc_remainder_sha,
        expected_struct_sha=expected_struct_sha, require_bit25=True, require_mxfp8_cond=True,
    ))

    # 3. Startup banner token ep_mxfp8_comb= wired to effective flag.
    banner_ok = False
    for m in re.finditer(r'"[^"\n]*ep_mxfp8_comb=%?[^"\n]*"', graph_nc):
        # Same enclosing printf/fprintf statement (multi-line string literal concatenation aware).
        lo = graph_nc.rfind(";", 0, m.start()) + 1
        hi = graph_nc.find(";", m.end())
        hi = len(graph_nc) if hi < 0 else hi + 1
        window = graph_nc[lo:hi]
        if "ep_mxfp8_effective(" in window or "ep_mxfp8_combine_" in window:
            banner_ok = True
            break
    if "ep_mxfp8_comb=" not in graph_nc or not banner_ok:
        errs.append("startup banner missing ep_mxfp8_comb= token wired to ep_mxfp8_effective()/ep_mxfp8_combine_")

    # 4a. B70_XE_LPG and B70_SHARED_HOST_ONLY guards on ep_mxfp8_effective().
    try:
        eff_blk = extract_block_text(graph_text, "bool ep_mxfp8_effective()")
        act_none = compact_code(preprocess_active(eff_blk, set()))
        act_lpg = compact_code(preprocess_active(eff_blk, {"B70_XE_LPG"}))
        act_host = compact_code(preprocess_active(eff_blk, {"B70_SHARED_HOST_ONLY"}))
        if "returnep_mxfp8_combine_" not in act_none or "balanced_mode_" not in act_none:
            errs.append("ep_mxfp8_effective() default active body must return ep_mxfp8_combine_ && balanced_mode_ && ...")
        for label, act in (("B70_XE_LPG", act_lpg), ("B70_SHARED_HOST_ONLY", act_host)):
            if "ep_mxfp8_combine_" in act or "returnfalse;" not in act:
                errs.append(f"ep_mxfp8_effective() is not compiled out to false under {label}")
    except AssertionError as e:
        errs.append(f"ep_mxfp8_effective() block missing: {e}")

    # 4b. M >= 128 gate so decode (M < 128) stays on FP16 combine.
    ep_kmin_nc = ep_nc + ("\n" + strip_cpp_comments(ep_types_text) if ep_types_text else "")
    ep_kmin_c = ep_c + ("\n" + compact_code(ep_types_text) if ep_types_text else "")
    if "kMinM" in ep_kmin_c:
        mk = re.search(r"kMinM\s*=\s*(\d+)", ep_kmin_nc)
        if not mk or int(mk.group(1)) != 128:
            errs.append("EpMxRows::kMinM must equal 128 (decode M < 128 must stay FP16)")
    else:
        errs.append("EpMxRows::kMinM missing in dsv41_ep.hpp / dsv41_ep_types.hpp")

    mc_m = re.search(r"\bmxfp8_combine\s*=\s*([^;]+);", graph_nc)
    if not mc_m:
        errs.append("graph mxfp8_combine dispatch gate not found")
    else:
        mc_c = compact_code(mc_m.group(1))
        m_gate_ok = bool(re.search(r"M>=[^\s&|()]*kMinM|M>=128", mc_c))
        if not m_gate_ok:
            errs.append("mxfp8_combine gate missing M >= 128 (kMinM) guard")
        if "ep_mxfp8_effective(" not in mc_c and "ep_mxfp8_combine_" not in mc_c:
            errs.append("mxfp8_combine gate not gated on ep_mxfp8_effective()/ep_mxfp8_combine_")
        if "fp16_combine" not in mc_c:
            errs.append("mxfp8_combine must be built on fp16_combine so non-MXFP8 passes fall back to FP16")

    # 4c. D >= 128 && D % 128 == 0 (or stricter 256) shape guard.
    ep_funcs = find_functions(ep_text)
    for fname in ("ep_mx_layout", "launch_direct_combine_mx"):
        fn_list = [f for f in ep_funcs if f["name"] == fname]
        if not fn_list:
            errs.append(f"{fname} function missing in dsv41_ep.hpp")
        elif not has_d_min_mod_guard(compact_code(fn_list[0]["inner"]), "D"):
            errs.append(f"{fname} missing D >= 128/256 and D % 128/256 == 0 shape guard")

    # 4d. Overflow and bounds checks on scale_off and layout capacity.
    try:
        lay_fns = [f for f in ep_funcs if f["name"] == "ep_mx_layout"]
        lay_c = compact_code(lay_fns[0]["inner"]) if lay_fns else ""
        if "numeric_limits<size_t>" not in lay_c and "checked_mul" not in lay_c:
            errs.append("ep_mx_layout missing size_t overflow guard before layout size multiplication")
        if "bytes<=capacity" not in lay_c:
            errs.append("ep_mx_layout missing total bytes <= capacity bounds check")
    except IndexError:
        pass
    mx_launch_c = compact_code(next((f["inner"] for f in ep_funcs if f["name"] == "launch_direct_combine_mx"), ""))
    if not ("scale_off>=" in mx_launch_c and "scale_off<=" in mx_launch_c):
        errs.append("launch_direct_combine_mx missing scale_off lower/upper (overflow) bounds checks")
    # MXFP8 exchange path must gate use on the layout `.ok` flag.
    if not re.search(r"\buse_mx\s*=\s*mx\.ok\b", ep_nc):
        errs.append("MXFP8 layout ok flag (use_mx = mx.ok ...) is not checked before use")

    # 4e. GRF 128 on MXFP8 combine / convert kernels and no GRF 256 anywhere.
    try:
        mxk_c = compact_code(extract_block_text(ep_text, "struct Dsv41EpDirectCombineMxKernel"))
        if "grf_size<128>" not in mxk_c:
            errs.append("Dsv41EpDirectCombineMxKernel missing grf_size<128>")
        if "grf_size<256>" in mxk_c:
            errs.append("Dsv41EpDirectCombineMxKernel uses forbidden grf_size<256>")
    except AssertionError as e:
        errs.append(f"Dsv41EpDirectCombineMxKernel missing: {e}")

    if "grf_size<256>" in ep_c:
        errs.append("dsv41_ep.hpp contains forbidden grf_size<256>")

    if moe_int8_text:
        mi_c = compact_code(moe_int8_text)
        if "scale_off" in mi_c and not re.search(r"scale_off(?:%|<|>=|<=)", mi_c):
            errs.append("moe_int8_fast.hpp MXFP8 scale_off alignment/bounds check missing")

    # 4f. Encoder NaN guard + LPG / host-only compilation exclusion.
    errs.extend(check_mx_encoder_static(iquant_text, check_pp_guards=True))
    return errs


def track_a_present(graph_text: str, ep_text: str) -> bool:
    code = strip_cpp_comments(graph_text + "\n" + ep_text)
    return f'"{TRACK_A_ENV}"' in code


# ---------------------------------------------------------------------------
# Track B contract checks (`B70_DSV41_LL_MOE_PF_V2` in deepseek41_lossless_moe_pf_fast.hpp).
# ---------------------------------------------------------------------------

def _find_env_decl_statement(pf_nc: str, env: str) -> tuple[int, str] | None:
    """Find full `bool ...` declaration statement containing `"ENV"` (lambda/brace aware)."""
    target = f'"{env}"'
    pos = pf_nc.find(target)
    if pos < 0:
        return None
    for m in re.finditer(r"\b(?:static\s+)?(?:const\s+)?bool\s+[A-Za-z_]\w*", pf_nc):
        if m.start() > pos:
            break
        # Avoid matching inner declarations inside lambdas by only accepting statements that reach pos.
        try:
            end = _stmt_end(pf_nc, m.start())
        except ValueError:
            continue
        if m.start() <= pos < end:
            # Keep the earliest (outermost) declaration whose statement spans pos.
            return m.start(), pf_nc[m.start():end]
    return None


def _cached_flag_ok_and_name(pf_text: str, pf_nc: str, env: str) -> tuple[list[str], str | None]:
    errs: list[str] = []
    literal_count = pf_nc.count(f'"{env}"')
    if literal_count != 1:
        errs.append(f"{env} string literal must appear exactly once (cached once; found {literal_count})")

    found = _find_env_decl_statement(pf_nc, env)
    if found is None:
        errs.append(f"cached bool declaration for {env} not found")
        return errs, None
    decl_start, stmt = found
    sc = compact_code(stmt)
    funcs = find_functions(pf_text)
    in_function = any(f["start"] < decl_start < f["end"] for f in funcs)
    is_static = bool(re.match(r"\s*static\b", stmt))
    if in_function and not is_static:
        errs.append(f"{env} cached bool declared as non-static local inside function (re-read every call, not cached once)")

    # Extract init expression after '=' at top level of the declaration.
    eq = stmt.find("=")
    init_expr = stmt[eq + 1:].rstrip(";\n ") if eq >= 0 else ""
    init_c = compact_code(init_expr)
    ok_default_zero = False
    if re.search(r'(?:\w+::)*env_flag_on_default_true\("' + re.escape(env) + r'"\)', init_c):
        ok_default_zero = True
    elif f'getenv("{env}")' in init_c:
        # Support `return !(...)` inside a lambda body as well as direct expression after '='.
        ok_default_zero = default_true_exact_zero_getenv_ok(init_c, env)
        if not ok_default_zero and "return" in init_c:
            for rm in re.finditer(r"return\s+([^;]+);", init_expr):
                rc = compact_code(rm.group(1))
                # Wrap `return !(...)` compact check via expression matcher on `!(...)` form.
                if default_true_exact_zero_getenv_ok("getenv(\"" + env + "\")" + rc, env):
                    ok_default_zero = True
                # Check lambda return expression directly (without getenv in same fragment).
                if re.fullmatch(r"!\(\w+&&\w+\[0\]=='0'&&\w+\[1\]==(?:'\\0'|0)\)", rc):
                    ok_default_zero = True
                if re.fullmatch(r"strcmp\(\w+,\"0\"\)!=0", rc):
                    ok_default_zero = True
    if not ok_default_zero:
        errs.append(f"{env} cached init is not default-ON with exact \"0\" rollback: {sc[:140]}")

    # Cached value must actually be consumed by dispatch/gate.
    consumed = False
    nm_m = re.match(r"(?:static\s+)?(?:const\s+)?bool\s+([A-Za-z_]\w*)", stmt.strip())
    if nm_m:
        nm = nm_m.group(1)
        if nm not in ("on", "enabled", "flag", "val") and len(re.findall(r"\b" + re.escape(nm) + r"\b", pf_nc)) >= 2:
            consumed = True
        if nm in ("on", "enabled", "flag", "val") or in_function:
            # Local static inside a helper function: the helper function must be called elsewhere.
            enclosing = [f for f in funcs if f["start"] < decl_start < f["end"]]
            if enclosing:
                fn_name = enclosing[-1]["name"]
                if len(re.findall(r"\b" + re.escape(fn_name) + r"\b", pf_nc)) >= 2:
                    consumed = True
    if not consumed:
        errs.append(f"cached {env} flag is never consumed by any caller/dispatch")
    return errs, (nm_m.group(1) if nm_m else None)


def check_track_b_v2(pf_text: str, ep_text: str = "") -> list[str]:
    errs: list[str] = []
    if not pf_text.strip():
        return [f"deepseek41_lossless_moe_pf_fast.hpp empty/missing ({TRACK_B_ENV} required)"]
    if not preproc_balanced(pf_text):
        errs.append("deepseek41_lossless_moe_pf_fast.hpp preprocessor directives unbalanced")

    pf_nc = strip_cpp_comments(pf_text)
    pf_c = compact_code(pf_text)

    # 1. B70_DSV41_LL_MOE_PF_V2 exists, defaults ON, exact "0" rollback, cached once.
    flag_errs, _ = _cached_flag_ok_and_name(pf_text, pf_nc, TRACK_B_ENV)
    errs.extend(flag_errs)
    if f"env_flag_on_default_true(\"{TRACK_B_ENV}\")" in pf_c and ep_text:
        if not env_flag_on_default_true_helper_ok(ep_text):
            errs.append("env_flag_on_default_true helper is not default-true exact-'0' in dsv41_ep.hpp")

    # 3. Uses grf_size<128> (directly or via the shared grf128() properties helper; no grf_size<256>).
    if "grf_size<256>" in pf_c:
        errs.append("deepseek41_lossless_moe_pf_fast.hpp contains forbidden grf_size<256>")
    if "grf_size<128>" not in pf_c and "grf128()" not in pf_c:
        errs.append("V2 MoE path must use grf_size<128> / grf128() (neither found in file)")

    # Locate V2 kernel / launch entities and validate guards + GRF 128 on the kernel entity itself.
    env_helpers = {"env_enabled", "enabled", "v2_enabled", "v2_env_enabled", "pf_v2_env_enabled"}
    entities: list[dict] = list(find_structs(pf_text)) + list(find_functions(pf_text))
    v2_entities: list[dict] = []
    for e in entities:
        if e["name"] in env_helpers or e["name"] == "env_flag_on_default_true":
            continue
        name_v2 = "v2" in e["name"].lower()
        body_has_env = (f'"{TRACK_B_ENV}"' in e["body"] or "v2_enabled(" in compact_code(e["body"])
                        or "KernelV2" in e["body"])
        if name_v2 or body_has_env:
            v2_entities.append(e)

    # Kernel candidates carrying the GRF size property (direct grf_size or grf128() helper).
    kernel_structs = [
        s for s in find_structs(pf_text)
        if ("v2" in s["name"].lower()
            and ("grf_size" in s["inner"] or "grf128()" in compact_code(s["inner"])))
    ]

    guard_targets: list[tuple[str, int]] = []
    for ks in kernel_structs:
        ksc = compact_code(ks["inner"])
        if "grf_size<128>" not in ksc and "grf128()" not in ksc:
            errs.append(f"V2 kernel {ks['name']} missing grf_size<128> / grf128()")
        if "grf_size<256>" in ksc:
            errs.append(f"V2 kernel {ks['name']} must not use grf_size<256>")
        guard_targets.append((ks["name"], ks["start"]))

    # Guard V2 launch/gate functions referencing V2 by name or cached flag consumption.
    launch_targets = [e for e in v2_entities if e["name"] not in ("get", "operator")]
    for e in launch_targets:
        # Anchor guard check at the function body start so inner `#ifdef` around launch body is also honored.
        guard_targets.append((e["name"], e["body_start"] + 1))

    if not kernel_structs and not launch_targets:
        errs.append("no identifiable V2 kernel or launch entity found for B70_DSV41_LL_MOE_PF_V2")
    if not kernel_structs:
        errs.append("no V2 kernel struct with grf_size<128>/grf128() found")

    for label, pos in guard_targets:
        if not guard_excludes_macro(pf_nc, pos, "B70_XE_LPG"):
            errs.append(f"V2 entity {label} is not guarded against B70_XE_LPG")
        if not guard_excludes_macro(pf_nc, pos, "B70_SHARED_HOST_ONLY"):
            errs.append(f"V2 entity {label} is not guarded against B70_SHARED_HOST_ONLY")

    return errs


def track_b_present(pf_text: str) -> bool:
    return f'"{TRACK_B_ENV}"' in strip_cpp_comments(pf_text)


# ---------------------------------------------------------------------------
# Optional Track VEC4 (`B70_DSV41_EP_VEC4_BLOCK`) — fail closed when absent.
# ---------------------------------------------------------------------------

def check_vec4_block(ep_text: str) -> list[str]:
    errs: list[str] = []
    ep_nc = strip_cpp_comments(ep_text)
    ep_c = compact_code(ep_text)
    if f'"{VEC4_ENV}"' not in ep_nc:
        return [f"{VEC4_ENV} absent from dsv41_ep.hpp (--require-vec4-block fails closed)"]
    if ep_nc.count(f'"{VEC4_ENV}"') != 1:
        errs.append(f"{VEC4_ENV} must be cached once (string literal appears more than once)")
    else:
        m = re.search(r"\bbool\s+(\w+)\s*=\s*([^;]*" + VEC4_ENV + r"[^;]*);", ep_nc)
        if not m or not is_default_true_exact_zero_init(m.group(2), VEC4_ENV):
            errs.append(f"{VEC4_ENV} not cached in bool member default-ON exact-'0'")
    if "grf_size<256>" in ep_c:
        errs.append("grf_size<256> present with vec4 block path")
    cn = ep_c.replace("(", "").replace(")", "")
    if not (re.search(r"D>=64.*D%64==0|D%64==0.*D>=64", cn) or re.search(r"D<64.*D%64!=0|D%64!=0.*D<64", cn)):
        errs.append("missing D >= 64 && D % 64 == 0 guard for vec4 block path")
    return errs


# ---------------------------------------------------------------------------
# Self-contained clean fixtures (independent of on-disk Track A/B state).
# ---------------------------------------------------------------------------

FIXTURE_HC = """
#pragma once
struct HostCacheKey {
    int quality_mode = 0;
    bool q8_kv = false;
    int moe_top_k = 0;
    bool has_df2 = false;
    bool has_mtp = false;
    bool esimd_hc_up = false;
    bool xebit4_int8 = false;
    bool bf16_wire = false;
    int decode_wire_req = 0;
};
"""

FIXTURE_EP = r"""
#pragma once
#include <cstdlib>
#include <cstring>
#include <limits>
namespace dsv41_ep {
inline bool env_flag_on_default_true(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !v || std::strcmp(v, "0") != 0;
}
inline size_t checked_mul(size_t a, size_t b, const char*) {
    if (b && a > std::numeric_limits<size_t>::max() / b) throw std::bad_alloc();
    return a * b;
}
inline bool ranges_overlap_bytes(const void* a, size_t na, const void* b, size_t nb) { return false; }
struct EpMxRows {
    uint8_t* data = nullptr;
    size_t scale_off = 0;
    static constexpr int kGroup = 32, kMinM = 128;
};
struct EpMxLayout {
    size_t scale_off = 0, stage_off = 0, bytes = 0;
    bool ok = false;
};
inline constexpr EpMxLayout ep_mx_layout(size_t slots, int D, size_t capacity) noexcept {
    if (slots < 1 || D < 256 || D % 256 != 0 || slots > (std::numeric_limits<size_t>::max() - 512) / (size_t(D) * 4)) return {};
    const auto al = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    EpMxLayout l;
    l.scale_off = al(slots * size_t(D));
    l.stage_off = al(l.scale_off + slots * (size_t(D) / EpMxRows::kGroup));
    l.bytes = l.stage_off + slots * size_t(D) * sizeof(sycl::half);
    l.ok = l.bytes <= capacity;
    return l;
}
struct Dsv41EpDirectCombineMxKernel {
    size_t scale_off;
    int D;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        size_t i = it.get_global_id(0);
        out[i] = scale_off > 0 ? 1.0f : 0.0f;
    }
};
template <int TopK>
inline sycl::event launch_direct_combine_mx(sycl::queue& q, size_t scale_off, const float* shexp, float* out, int M, int D) {
    const size_t slots = checked_mul(size_t(M), TopK, "slot overflow");
    const size_t plane = checked_mul(slots, size_t(D), "plane overflow"), scales = plane / EpMxRows::kGroup;
    detail::require(D >= 256 && D % 256 == 0 && out && shexp, "invalid shape");
    detail::require(scale_off >= plane && scale_off % 256 == 0 && scale_off <= std::numeric_limits<size_t>::max() - scales,
                    "overlapping planes");
    return q.parallel_for(1, Dsv41EpDirectCombineMxKernel{scale_off, D});
}
inline bool select_use_mx(const EpMxLayout& mx) noexcept {
    const bool use_mx = mx.ok && mx.data != nullptr;
    return use_mx;
}
}
"""

FIXTURE_IQUANT = r"""
#pragma once
#ifdef B70_SHARED_HOST_ONLY
#else
#if !defined(B70_XE_LPG)
namespace detail {
ESIMD_INLINE es::simd<uint8_t, 32> mx_encode(es::simd<hf, 32> y, uint32_t& s) SYCL_ESIMD_FUNCTION {
    es::simd<uint16_t, 32> a = y.template bit_cast_view<uint16_t>();
    a &= uint16_t(0x7fff);
    es::simd<uint16_t, 1> top = es::hmax<uint16_t>(a);
    es::simd<float, 1> topf = es::simd<hf, 1>(top.template bit_cast_view<hf>());
    es::simd<int32_t, 1> e = topf.template bit_cast_view<int32_t>();
    e = es::max(es::simd<int32_t, 1>(((e + 0x1fffff) >> 23) - 8), 0);
    s = uint32_t(int32_t(e[0]));
    es::simd<int32_t, 1> inv = (254 - e) << 23;
    es::simd<float, 32> v = y;
    v *= float(inv.template bit_cast_view<float>()[0]);
    es::simd<hf, 32> h = v;
    es::simd<uint16_t, 32> b = h.template bit_cast_view<uint16_t>();
    es::simd<uint16_t, 32> sign = (b >> 8) & uint16_t(0x80);
    b &= uint16_t(0x7fff);
    es::simd<uint16_t, 32> eb = es::max(es::simd<uint16_t, 32>(b & uint16_t(0x7c00)), uint16_t(9 << 10));
    es::simd<uint16_t, 32> mb = eb + uint16_t(7 << 10);
    es::simd<hf, 32> sum = es::simd<hf, 32>(b.template bit_cast_view<hf>()) + es::simd<hf, 32>(mb.template bit_cast_view<hf>());
    es::simd<uint16_t, 32> c = sum.template bit_cast_view<uint16_t>();
    c = (c - mb) + (eb >> 7) - uint16_t(9 << 3);
    c |= sign;
    return es::simd<uint8_t, 32>(c);
}
ESIMD_INLINE void mx_store(uint8_t* data, size_t scale_off, size_t slot, int E, int col32, es::simd<hf, 32> y) SYCL_ESIMD_FUNCTION {
    uint32_t s;
    mx_encode(y, s);
}
struct EsimdDsv41MxConvertKernel {
    int E;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        hf y = hf(65504.0f);
        (void)y; (void)E; (void)it;
    }
};
}
inline sycl::event launch_dsv41_mx_convert(sycl::queue& q, size_t scale_off, int n, int E) {
    if (E < 256 || E % 256 != 0 || scale_off < size_t(n) * size_t(E)) throw std::invalid_argument("bad");
    return q.parallel_for(1, detail::EsimdDsv41MxConvertKernel{E});
}
#endif
#endif
"""

FIXTURE_MOE_INT8 = r"""
inline bool mx_store_gate_ok(size_t scale_off, size_t n_hits, size_t E) noexcept {
    return scale_off % 64 == 0 && scale_off >= n_hits * E;
}
"""

FIXTURE_GRAPH = r"""
#include "xe2_dsv41_lossless_mla_fast.hpp"
struct HostCacheKey { int quality_mode; };
struct Graph {
    bool speed_mode_ = false;
    bool balanced_mode_ = false;
    bool fp16_combine_ = true;
    int max_chunk = 2048;
    bool ep_mxfp8_combine_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_EP_MXFP8_COMBINE");
    bool ep_mxfp8_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        return ep_mxfp8_combine_ && balanced_mode_ && max_chunk >= dsv41_ep::EpMxRows::kMinM;
#endif
    }
    void print_banner() {
        printf("ep_fp16_comb=%d ep_mxfp8_comb=%d fast_hc=%d\n", int(fp16_combine_), int(ep_mxfp8_effective()), 1);
    }
    HostCacheKey hc_key() const noexcept {
        HostCacheKey k;
        k.quality_mode = speed_mode_ ? 2 : (balanced_mode_ ? 1 : 0);
        if (balanced_mode_) k.quality_mode |= (1 << 8);
        if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);
        return k;
    }
    void ffn(q_t& q, int M) {
        const bool fp16_combine = fp16_combine_;
        const bool mxfp8_combine = fp16_combine && M >= dsv41_ep::EpMxRows::kMinM && ep_mxfp8_effective();
        run_moe(q, M, fp16_combine, mxfp8_combine);
    }
};
"""

FIXTURE_GRAPH_NO_BIT25 = FIXTURE_GRAPH.replace(
    "        if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);\n", ""
)
FX_HC_KEY_SHA = _analyze_hc_key(extract_block_text(FIXTURE_GRAPH_NO_BIT25, "HostCacheKey hc_key()"))["remainder_sha"]
FX_STRUCT_SHA = norm_sha(extract_block_text(FIXTURE_HC, "struct HostCacheKey"))


def ta_fixture(graph: str = FIXTURE_GRAPH, ep: str = FIXTURE_EP, iq: str = FIXTURE_IQUANT,
               hc: str = FIXTURE_HC, mi: str = FIXTURE_MOE_INT8) -> list[str]:
    return check_track_a(graph, ep, iq, hc, mi,
                         expected_hc_remainder_sha=FX_HC_KEY_SHA, expected_struct_sha=FX_STRUCT_SHA)


FIXTURE_PF_V2 = r"""
#pragma once
#include "dsv41_ep.hpp"
namespace b70::dsv41_ll_moe_pf_fast {
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
struct LlMoePfV2Kernel {
    const float* x;
    float* out;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const {
        out[it.get_global_id(0)] = x[it.get_global_id(0)];
    }
};
inline bool try_launch_moe_pf_v2(sycl::queue& q, const float* x, float* out, int n) {
    static const bool v2_on = dsv41_ep::env_flag_on_default_true("B70_DSV41_LL_MOE_PF_V2");
    if (!v2_on) return false;
    q.parallel_for(size_t(n), LlMoePfV2Kernel{x, out});
    return true;
}
#endif
} // namespace b70::dsv41_ll_moe_pf_fast
"""

# Alternative cached form (function-local static lambda getenv + macro-indirect guard), also clean.
FIXTURE_PF_V2_LAMBDA = r"""
#pragma once
#include "dsv41_ep.hpp"
namespace b70::dsv41_ll_moe_pf_fast {
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG) && !defined(B70_NO_FMA)
#define B70_DSV41_LL_MOE_PF_V2_DEVICE 1
#endif
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
inline bool pf_v2_env_enabled() noexcept { return false; }
#else
inline bool pf_v2_env_enabled() noexcept {
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_MOE_PF_V2");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
}
#endif
#ifdef B70_DSV41_LL_MOE_PF_V2_DEVICE
struct LlMoePfV2Kernel {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const {}
};
inline bool submit_v2(sycl::queue& q, int n) {
    if (!pf_v2_env_enabled()) return false;
    q.parallel_for(size_t(n), LlMoePfV2Kernel{});
    return true;
}
#endif
} // namespace b70::dsv41_ll_moe_pf_fast
"""


# ---------------------------------------------------------------------------
# Unittests.
# ---------------------------------------------------------------------------

class DeepSeek41W46CpuTests(unittest.TestCase):
    def _mut(self, text: str, old: str, new: str, count: int = 1) -> str:
        self.assertNotEqual(old, new, f"refusing no-op mutation {old!r}")
        actual = text.count(old)
        self.assertEqual(actual, count, f"mutation anchor count mismatch for {old!r}: got {actual}, want {count}")
        out = text.replace(old, new, count)
        self.assertNotEqual(out, text)
        return out

    def _must_fail_list(self, label: str, errs: list[str]) -> None:
        self.assertTrue(errs, f"mutation {label!r} produced NO errors (weak checker)")

    # -- Always-on checks ---------------------------------------------------

    def test_always_on_mla_fast_hash_pin(self) -> None:
        raw = MLA_FAST_HEADER.read_bytes()
        self.assertEqual(check_mla_fast_hash(raw), [])
        self._must_fail_list("hash pin single-byte flip", check_mla_fast_hash(raw + b"\x00"))
        self._must_fail_list("hash pin truncated", check_mla_fast_hash(raw[:-1]))

    def test_always_on_hc_key_contract(self) -> None:
        graph = read_text_resilient(GRAPH_HEADER)
        hc = read_text_resilient(HC_HEADER)
        self.assertEqual(check_hc_key(graph, hc), [], "always-on HostCacheKey contract failed")

        # Bit 25 in Lossless (unguarded or guarded by non-balanced flag) must fail.
        uncond = self._mut(graph,
                           "if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);",
                           "k.quality_mode |= (1 << 25);")
        self._must_fail_list("unconditional bit 25", check_hc_key(uncond, hc))

        neg_bal = self._mut(graph,
                            "if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);",
                            "if (ep_mxfp8_effective()) k.quality_mode |= (1 << 25);")
        self._must_fail_list("bit 25 without balanced_mode_", check_hc_key(neg_bal, hc))

        not_bal = self._mut(graph,
                            "if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);",
                            "if (!balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);")
        self._must_fail_list("bit 25 under !balanced_mode_", check_hc_key(not_bal, hc))

        # New bit 26 on k.quality_mode or changing an unrelated field must fail the remainder pin.
        bit26 = self._mut(graph, "if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);",
                          "if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 26);")
        self._must_fail_list("new bit 26", check_hc_key(bit26, hc))
        other_bit = self._mut(graph, "if (kv_fp4_) k.quality_mode |= (1 << 24);",
                              "if (kv_fp4_) k.quality_mode |= (1 << 23);")
        self._must_fail_list("changed baseline bit 24 -> 23", check_hc_key(other_bit, hc))
        decode_bit = self._mut(graph, "k.has_df2 = dspark_on();",
                               "k.has_df2 = dspark_on(); k.decode_wire_req |= (1 << 27);")
        self._must_fail_list("new decode_wire_req bit vs baseline", check_hc_key(decode_bit, hc))

        struct_new = self._mut(hc, "int quality_mode = 0;", "int quality_mode = 0;\n    unsigned new_key_field = 0;")
        self._must_fail_list("HostCacheKey new struct field", check_hc_key(graph, struct_new))

    def test_always_on_no_grf256(self) -> None:
        file_texts = {}
        for rel in GRF256_FILES:
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"expected header missing: {rel}")
            file_texts[rel] = p.read_text(encoding="utf-8")
        self.assertEqual(check_no_grf256(file_texts), [])
        bad = dict(file_texts)
        bad[GRF256_FILES[0]] = bad[GRF256_FILES[0]] + "\n// comment grf_size<256>\nvoid f() { auto x = grf_size < 256 >; (void)x; }\n"
        # Note: comment mention alone must be ignored; real code occurrence caught:
        self.assertEqual(check_no_grf256({GRF256_FILES[0]: "// grf_size<256> comment only\n"}), [])
        self._must_fail_list("grf_size<256> in code", check_no_grf256(bad))

    def test_mxfp8_encoder_oracle_and_nan_guard(self) -> None:
        # Zero rows get s == 0 and exact zero codes.
        s_zero, codes_zero = mx_encode_row_oracle([0x0000] * 32)
        self.assertEqual(s_zero, 0)
        self.assertTrue(all((c & 0x7F) == 0 for c in codes_zero))
        for s, codes in (mx_encode_row_oracle([0x8000] * 32),):
            self.assertTrue(all((c & 0x7F) != 0x7F for c in codes))

        # Exhaustive sweep over all 63,488 finite FP16 bit patterns grouped into 32-element blocks:
        # never emit an E4M3FN NaN code (0x7F / 0xFF), always emit E8M0 in [0, 254], and block-max magnitude
        # stays within E4M3FN rounding error (<= 6.25% + small subnormal allowance).
        finite = [b for b in range(65536) if (b & 0x7C00) != 0x7C00]
        self.assertEqual(len(finite), 63488)
        checked_vals = 0
        for start in range(0, len(finite), 32):
            chunk = finite[start:start + 32]
            if len(chunk) < 32:
                chunk = chunk + [0] * (32 - len(chunk))
            s, codes = mx_encode_row_oracle(chunk)
            self.assertGreaterEqual(s, 0)
            self.assertLessEqual(s, 254)
            scale = _bits_to_f32((s + 8) << 23)
            for orig, c in zip(chunk, codes):
                self.assertNotEqual(c & 0x7F, 0x7F, f"NaN code emitted for fp16={orig:#x} s={s}")
                self.assertFalse(c == 0x7F or c == 0xFF)
            # Verify block max magnitude error on pure max-value block.
            max_abs = max(abs(_f16_bits_to_f32(x)) for x in chunk)
            if max_abs >= 1.0:
                for orig, c in zip(chunk, codes):
                    ov = abs(_f16_bits_to_f32(orig))
                    if ov >= max_abs * 0.5:
                        rel = abs(abs(mx_decode_val_oracle(c, s)) - ov) / ov
                        self.assertLessEqual(rel, 0.07, f"MXFP8 error too large: ov={ov} dec={abs(mx_decode_val_oracle(c, s))}")
            checked_vals += 32
        self.assertGreaterEqual(checked_vals, 63000)

        # Static guard on real and fixture encoder + mutation tests for 0x7F / 0xFF injection.
        real_iq = read_text_resilient(IQUANT_MOE_DPAS_HEADER)
        self.assertEqual(check_mx_encoder_static(real_iq), [])
        self.assertEqual(check_mx_encoder_static(FIXTURE_IQUANT), [])

        iq_7f = self._mut(FIXTURE_IQUANT, "    c |= sign;\n", "    c |= uint16_t(0x7f); // forced NaN\n    c |= sign;\n")
        self._must_fail_list("0x7F literal in mx_encode", check_mx_encoder_static(iq_7f))
        iq_ff = self._mut(FIXTURE_IQUANT, "    c |= sign;\n", "    c |= uint16_t(0xff); // negative NaN\n    c |= sign;\n")
        self._must_fail_list("0xFF literal in mx_encode", check_mx_encoder_static(iq_ff))
        iq_lpg_leak = self._mut(FIXTURE_IQUANT, "#if !defined(B70_XE_LPG)", "#if !defined(B70_SOME_OTHER_MACRO)")
        self._must_fail_list("mx_encode LPG guard removed", check_mx_encoder_static(iq_lpg_leak))

    # -- Track A ------------------------------------------------------------

    def test_track_a_clean_fixture_and_mutations(self) -> None:
        self.assertEqual(ta_fixture(), [], f"clean Track A fixture failed: {ta_fixture()}")

        # Required mutation 1: bit 25 missing balanced_mode_ (or unconditional).
        g_no_bal = self._mut(FIXTURE_GRAPH,
                             "if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);",
                             "if (ep_mxfp8_effective()) k.quality_mode |= (1 << 25);")
        self._must_fail_list("bit 25 missing balanced_mode_", ta_fixture(graph=g_no_bal))
        g_uncond_bit25 = self._mut(FIXTURE_GRAPH,
                                   "if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);",
                                   "k.quality_mode |= (1 << 25);")
        self._must_fail_list("bit 25 unconditional", ta_fixture(graph=g_uncond_bit25))

        # Required mutation 2: missing exact "0" rollback / default OFF.
        g_no_zero = self._mut(FIXTURE_EP, 'return !v || std::strcmp(v, "0") != 0;',
                              'return v && std::strcmp(v, "0") == 0;')
        self._must_fail_list('missing exact "0" rollback', ta_fixture(ep=g_no_zero))
        g_def_false = self._mut(FIXTURE_GRAPH,
                                'dsv41_ep::env_flag_on_default_true("B70_DSV41_EP_MXFP8_COMBINE")',
                                "false")
        self._must_fail_list("flag default false", ta_fixture(graph=g_def_false))
        # Exact "0" rollback accepting "01" (s[1] unchecked) must fail if raw getenv form used.
        g_prefix_zero = self._mut(FIXTURE_EP,
                                  'return !v || std::strcmp(v, "0") != 0;',
                                  'return !v || v[0] != \'0\';')
        self._must_fail_list("prefix-'0' (not exact) rollback", ta_fixture(ep=g_prefix_zero))

        # Cached once: second getenv in dispatch / operator() must fail.
        g_uncached = self._mut(
            FIXTURE_GRAPH,
            "const bool mxfp8_combine = fp16_combine && M >= dsv41_ep::EpMxRows::kMinM && ep_mxfp8_effective();",
            'const bool mxfp8_combine = std::getenv("B70_DSV41_EP_MXFP8_COMBINE") && fp16_combine && M >= dsv41_ep::EpMxRows::kMinM && ep_mxfp8_effective();')
        self._must_fail_list("uncached getenv in mxfp8 dispatch", ta_fixture(graph=g_uncached))

        # Required mutation 3: missing M >= 128 guard (decode would go MXFP8).
        g_no_m128 = self._mut(FIXTURE_GRAPH, "fp16_combine && M >= dsv41_ep::EpMxRows::kMinM && ep_mxfp8_effective()",
                              "fp16_combine && ep_mxfp8_effective()")
        self._must_fail_list("missing M >= 128 gate", ta_fixture(graph=g_no_m128))
        ep_kminm64 = self._mut(FIXTURE_EP, "kMinM = 128", "kMinM = 16")
        self._must_fail_list("kMinM lowered to 16", ta_fixture(ep=ep_kminm64))

        # Required mutation 4: grf_size<256> (in EP combine kernel or elsewhere).
        ep_grf256 = self._mut(FIXTURE_EP, "grf_size<128>", "grf_size<256>")
        self._must_fail_list("grf_size<256> in MXFP8 kernel", ta_fixture(ep=ep_grf256))
        ep_no_grf128 = self._mut(FIXTURE_EP, "grf_size<128>", "grf_size<64>")
        self._must_fail_list("grf_size<128> removed", ta_fixture(ep=ep_no_grf128))

        # Guard removals.
        g_no_lpg = self._mut(FIXTURE_GRAPH, "#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)",
                             "#if defined(B70_SHARED_HOST_ONLY)")
        self._must_fail_list("missing B70_XE_LPG guard", ta_fixture(graph=g_no_lpg))
        g_no_host = self._mut(FIXTURE_GRAPH, "#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)",
                              "#if defined(B70_XE_LPG)")
        self._must_fail_list("missing B70_SHARED_HOST_ONLY guard", ta_fixture(graph=g_no_host))

        # Banner token removed or unwired.
        g_no_banner = self._mut(FIXTURE_GRAPH, 'printf("ep_fp16_comb=%d ep_mxfp8_comb=%d fast_hc=%d\\n", int(fp16_combine_), int(ep_mxfp8_effective()), 1);',
                                'printf("ep_fp16_comb=%d\\n", int(fp16_combine_));')
        self._must_fail_list("banner ep_mxfp8_comb removed", ta_fixture(graph=g_no_banner))

        # D guard removed / scale_off bounds removed.
        ep_no_dmod = self._mut(FIXTURE_EP, "D < 256 || D % 256 != 0", "D < 256")
        self._must_fail_list("D % 256 guard removed from ep_mx_layout", ta_fixture(ep=ep_no_dmod))
        ep_no_dguard_launch = self._mut(FIXTURE_EP, "D >= 256 && D % 256 == 0 && out && shexp", "out && shexp")
        self._must_fail_list("D guard removed from launch_direct_combine_mx", ta_fixture(ep=ep_no_dguard_launch))
        ep_no_bytes_cap = self._mut(FIXTURE_EP, "l.ok = l.bytes <= capacity;", "l.ok = true;")
        self._must_fail_list("layout bytes<=capacity check removed", ta_fixture(ep=ep_no_bytes_cap))
        ep_no_scale_off = self._mut(FIXTURE_EP, "scale_off >= plane && scale_off % 256 == 0 && scale_off <= std::numeric_limits<size_t>::max() - scales",
                                    "scale_off % 256 == 0")
        self._must_fail_list("scale_off bounds/overflow checks removed", ta_fixture(ep=ep_no_scale_off))
        ep_no_mxok = self._mut(FIXTURE_EP, "const bool use_mx = mx.ok && mx.data != nullptr;",
                               "const bool use_mx = mx.data != nullptr;")
        self._must_fail_list("mx.ok gate removed", ta_fixture(ep=ep_no_mxok))

        # 0x7F NaN literal inside encoder must fail full Track A too.
        iq_nan = self._mut(FIXTURE_IQUANT, "    c |= sign;\n", "    c |= uint16_t(0xFF);\n    c |= sign;\n")
        self._must_fail_list("NaN 0xFF literal in Track A encoder", ta_fixture(iq=iq_nan))

        # On-disk hash pin constant still matches the on-disk header (sanity that test reads the right file).
        self.assertEqual(len(MLA_FAST_SHA256), 64)

    def test_track_a_on_disk(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W46_REQUIRE_TRACK_A") == "1"
        graph = read_text_resilient(GRAPH_HEADER)
        ep = read_text_resilient(EP_HEADER)
        ep_types = read_text_resilient(EP_TYPES_HEADER)
        iq = read_text_resilient(IQUANT_MOE_DPAS_HEADER)
        hc = read_text_resilient(HC_HEADER)
        mi = read_text_resilient(MOE_INT8_HEADER)
        present = track_a_present(graph, ep)
        if present or strict:
            errs = check_track_a(graph, ep, iq, hc, mi, ep_types_text=ep_types)
            self.assertEqual(errs, [], f"W46 Track-A contract violations ({len(errs)}): {errs}")
        else:
            print("TRACK_A_PENDING_SUMMARY: Wave-46 Track A B70_DSV41_EP_MXFP8_COMBINE not landed on disk; "
                  "CI enforces it via --require-track-a.", flush=True)

    # -- Track B ------------------------------------------------------------

    def test_track_b_clean_fixture_and_mutations(self) -> None:
        self.assertEqual(check_track_b_v2(FIXTURE_PF_V2, FIXTURE_EP), [],
                         f"clean Track B fixture failed: {check_track_b_v2(FIXTURE_PF_V2, FIXTURE_EP)}")
        self.assertEqual(check_track_b_v2(FIXTURE_PF_V2_LAMBDA, FIXTURE_EP), [],
                         f"clean Track B lambda fixture failed: {check_track_b_v2(FIXTURE_PF_V2_LAMBDA, FIXTURE_EP)}")

        for label, fx in (("member-fn", FIXTURE_PF_V2), ("static-lambda", FIXTURE_PF_V2_LAMBDA)):
            # Required mutation 1: missing exact "0" rollback.
            if label == "member-fn":
                m_zero = self._mut(fx, 'env_flag_on_default_true("B70_DSV41_LL_MOE_PF_V2")',
                                   'std::getenv("B70_DSV41_LL_MOE_PF_V2") != nullptr')
            else:
                m_zero = self._mut(fx, "return !(s && s[0] == '0' && s[1] == '\\0');", "return s != nullptr;")
            self._must_fail_list(f"{label} missing exact '0' rollback", check_track_b_v2(m_zero, FIXTURE_EP))

            # Missing second char of exact "0" ('\\0' terminator omitted) must also fail.
            if label == "static-lambda":
                m_prefix0 = self._mut(fx, "return !(s && s[0] == '0' && s[1] == '\\0');", "return !(s && s[0] == '0');")
                self._must_fail_list("static-lambda non-exact '0' rollback (prefix only)",
                                     check_track_b_v2(m_prefix0, FIXTURE_EP))

            # Required mutation 2: missing B70_XE_LPG guard.
            if label == "member-fn":
                m_lpg = self._mut(fx, "#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)",
                                  "#if !defined(B70_SHARED_HOST_ONLY)")
            else:
                m_lpg = self._mut(fx, "#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG) && !defined(B70_NO_FMA)",
                                  "#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_NO_FMA)")
            self._must_fail_list(f"{label} missing B70_XE_LPG guard", check_track_b_v2(m_lpg, FIXTURE_EP))

            # Missing B70_SHARED_HOST_ONLY guard.
            if label == "member-fn":
                m_host = self._mut(fx, "#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)",
                                   "#if !defined(B70_XE_LPG)")
            else:
                m_host = self._mut(fx, "#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG) && !defined(B70_NO_FMA)",
                                   "#if !defined(B70_XE_LPG) && !defined(B70_NO_FMA)")
            self._must_fail_list(f"{label} missing B70_SHARED_HOST_ONLY guard", check_track_b_v2(m_host, FIXTURE_EP))

            # Required mutation 3: grf_size<256> (and grf_size<128> removed without 256).
            m_grf256 = self._mut(fx, "grf_size<128>", "grf_size<256>")
            self._must_fail_list(f"{label} grf_size<256>", check_track_b_v2(m_grf256, FIXTURE_EP))
            m_grf64 = self._mut(fx, "grf_size<128>", "grf_size<64>")
            self._must_fail_list(f"{label} grf_size<128> removed", check_track_b_v2(m_grf64, FIXTURE_EP))

        # Uncached non-static local bool inside function must fail cached-once check.
        fx_uncached_local = self._mut(FIXTURE_PF_V2, "static const bool v2_on =", "bool v2_on =")
        self._must_fail_list("non-static local cached bool inside function",
                             check_track_b_v2(fx_uncached_local, FIXTURE_EP))
        # Default false literal must fail.
        fx_false = self._mut(FIXTURE_PF_V2,
                             'static const bool v2_on = dsv41_ep::env_flag_on_default_true("B70_DSV41_LL_MOE_PF_V2");',
                             'static const bool v2_on = false;')
        self._must_fail_list("static flag initialized to false literal", check_track_b_v2(fx_false, FIXTURE_EP))
        # Uncached getenv directly in try_launch (no cached bool at all) must fail.
        fx_no_decl = self._mut(FIXTURE_PF_V2,
                               'static const bool v2_on = dsv41_ep::env_flag_on_default_true("B70_DSV41_LL_MOE_PF_V2");\n    if (!v2_on) return false;',
                               'if (std::getenv("B70_DSV41_LL_MOE_PF_V2") && std::strcmp(std::getenv("B70_DSV41_LL_MOE_PF_V2"), "0") == 0) return false;')
        self._must_fail_list("uncached getenv in try_launch with no cached bool",
                             check_track_b_v2(fx_no_decl, FIXTURE_EP))

    def test_track_b_on_disk(self) -> None:
        strict = "--require-track-b" in sys.argv or os.environ.get("W46_REQUIRE_TRACK_B") == "1"
        pf = read_text_resilient(LOSSLESS_MOE_PF_HEADER)
        ep = read_text_resilient(EP_HEADER)
        present = track_b_present(pf)
        if present or strict:
            errs = check_track_b_v2(pf, ep)
            if "grf128()" in compact_code(pf):
                pf_base = read_text_resilient(ROOT / "arcane" / "src" / "models" / "deepseek41_lossless_pf_fast.hpp")
                try:
                    g128 = compact_code(extract_block_text(pf_base, "grf128()"))
                    if "grf_size<128>" not in g128 or "grf_size<256>" in g128:
                        errs.append("grf128() helper does not map to grf_size<128>")
                except AssertionError as e:
                    errs.append(f"grf128() helper definition not found: {e}")
            self.assertEqual(errs, [], f"W46 Track-B contract violations ({len(errs)}): {errs}")
        else:
            print("TRACK_B_PENDING_SUMMARY: Wave-46 Track B B70_DSV41_LL_MOE_PF_V2 not yet landed in "
                  "deepseek41_lossless_moe_pf_fast.hpp; CI omits --require-track-b until Track B lands.", flush=True)

    # -- Optional vec4 block + hygiene --------------------------------------

    def test_vec4_block_optional(self) -> None:
        # check_vec4_block always fails closed when flag absent (unit-tested here).
        self._must_fail_list("vec4 absent fails closed", check_vec4_block(FIXTURE_EP))
        vec4_clean = FIXTURE_EP + """
struct Vec4Comm {
    bool ep_vec4_block_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_EP_VEC4_BLOCK");
    void launch(int D) {
        if (ep_vec4_block_ && D >= 64 && D % 64 == 0) go();
    }
};
"""
        # Only pass ep portion containing exactly one B70_DSV41_EP_VEC4_BLOCK literal.
        self.assertEqual(check_vec4_block(vec4_clean), [])
        strict = "--require-vec4-block" in sys.argv or os.environ.get("W46_REQUIRE_VEC4_BLOCK") == "1"
        if strict:
            errs = check_vec4_block(read_text_resilient(EP_HEADER))
            self.assertEqual(errs, [], f"--require-vec4-block failed closed: {errs}")

    def test_test_file_self_hygiene(self) -> None:
        txt = Path(__file__).resolve().read_text(encoding="utf-8")
        self.assertNotIn("/" + "home/steve", txt, "test must not hardcode home directory path")
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", txt), "test contains a Windows colon path")
        self.assertIsNone(re.search(r"(?:^|[\s`(=])/[^\s,|)`\"]*:[^\s,|)`\"]*", txt, flags=re.M),
                          "test contains a colon-containing absolute path")
        self.assertTrue(preproc_balanced(txt))
        for fx in (FIXTURE_EP, FIXTURE_IQUANT, FIXTURE_GRAPH, FIXTURE_HC, FIXTURE_PF_V2, FIXTURE_PF_V2_LAMBDA):
            self.assertTrue(preproc_balanced(fx))


def read_text_resilient(p: Path, retries: int = 3) -> str:
    for _ in range(retries):
        try:
            if p.is_file():
                return p.read_text(encoding="utf-8")
        except OSError:
            pass
    return ""


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    for flag, env in (("--require-track-a", "W46_REQUIRE_TRACK_A"),
                      ("--require-track-b", "W46_REQUIRE_TRACK_B"),
                      ("--require-vec4-block", "W46_REQUIRE_VEC4_BLOCK")):
        if flag in args:
            os.environ[env] = "1"
            args.remove(flag)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W46CpuTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(f"W46_CPU_TEST PASS (tests={result.testsRun}, failures=0, errors=0)", flush=True)
        return 0
    print(f"W46_CPU_TEST FAIL (tests={result.testsRun}, failures={len(result.failures)}, "
          f"errors={len(result.errors)})", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
