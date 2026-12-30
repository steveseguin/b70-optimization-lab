#!/usr/bin/env python3
"""Wave-43 CPU contract gate for DeepSeek-V4.1-Flash-1214 Wave-43 (Track A A1 + A2, optional Track B).

Wave stamp: models: opus=W43 kimi=W43 astra=W43 carbon=W43

Pure host Python stdlib (`unittest`); zero GPU runs, zero SYCL/icpx/ocloc compiles, no engine build.

Always-strict checks (pass on Wave-43 base `02538724c2` and after Track A lands):
  - `HostCacheKey` struct and `hc_key()` normalized source unchanged vs base (Q6_K `ll_pf_fast` is `0-ULP`, 0 new bits);
  - single-TU `mla_moe_tu.o` include isolation for `deepseek41_lossless_pf_fast.hpp` and `deepseek41_graph.hpp`
    across all production `.cpp` TUs (tests excluded);
  - pure-Python exact `Q6_K` 210 B block dequant + lane-map cross-check + FP32 FMA/non-FMA dot reference, covering
    `ql`/`qh`/`scales`/`d` unpacking, negative scales, signed zero, fp16 subnormal scales, zero and Inf/NaN handling.

Track A source markers (A1 `deepseek41_lossless_pf_fast.hpp` + `deepseek41_lossless_prefill_slice.hpp` +
`deepseek41_graph.hpp`, A2 `deepseek41_dspark.hpp`):
  - Strict under `--require-track-a` (or `W43_REQUIRE_TRACK_A=1`), used by CI.
  - Bare run without `--require-track-a` prints `TRACK_A_PENDING_NOTE` for any marker not yet landed and exits 0.
    Reads and checks are resilient to Track A concurrently editing files on disk.

Track B markers (`B70_DSV41_EP_COMB_FAST` in `dsv41_ep.hpp`, `B70_DSV41_IQ2XS_M512` in `deepseek41_moe_int8_fast.hpp`)
are informational/optional and NEVER fail `--require-track-a` (Track B may drop one after micro-bench).
"""
from __future__ import annotations

import ctypes
import math
import os
import posixpath
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
ARCANE_DIR = ROOT / "arcane"
MODELS = ARCANE_DIR / "src" / "models"
GRAPH_HEADER = MODELS / "deepseek41_graph.hpp"
PF_FAST_HEADER = MODELS / "deepseek41_lossless_pf_fast.hpp"
PREFILL_SLICE_HEADER = MODELS / "deepseek41_lossless_prefill_slice.hpp"
DSPARK_HEADER = MODELS / "deepseek41_dspark.hpp"
EP_HEADER = ARCANE_DIR / "include" / "runtime" / "dsv41_ep.hpp"
MOE_INT8_HEADER = MODELS / "deepseek41_moe_int8_fast.hpp"
W29K_GPU_TEST = ARCANE_DIR / "tests" / "test_w29k_dsv41_tok512_gpu.cpp"
HC_HEADER = ARCANE_DIR / "include" / "runtime" / "xe2_host_cache.hpp"
MLA_MOE_TU = MODELS / "mla_moe_tu.cpp"
ENGINE_CPP = ARCANE_DIR / "tools" / "b70_engine.cpp"

BASE_COMMIT = "02538724c2"
WAVE_STAMP = "models: opus=W43 kimi=W43 astra=W43 carbon=W43"

Q6K_BLOCK_BYTES = 210
Q6K_QK = 256

_LIBM = None
try:
    _LIBM = ctypes.CDLL("libm.so.6")
    _LIBM.fmaf.restype = ctypes.c_float
    _LIBM.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
except Exception:  # pragma: no cover - fallback for hosts without libm.so.6
    _LIBM = None


# ---------------------------------------------------------------------------
# C++ lexical / brace / preprocessor helpers (comment stripping preserves offsets).
# ---------------------------------------------------------------------------

def strip_cpp_comments(text: str) -> str:
    pattern = r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|/\*.*?\*/|//[^\n]*'
    def repl(m: re.Match) -> str:
        if m.group(1) is not None:
            return m.group(1)
        return "".join("\n" if ch == "\n" else " " for ch in m.group(0))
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


def _paren_open_backwards(code: str, close_paren_pos: int) -> int:
    depth = 0
    for i in range(close_paren_pos, -1, -1):
        if code[i] == ")":
            depth += 1
        elif code[i] == "(":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"no matching '(' for {close_paren_pos}")


def _split_call_args(code: str, open_paren: int) -> list[str]:
    close = _paren_end(code, open_paren)
    inner = code[open_paren + 1:close - 1]
    args: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(inner):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(inner[start:i].strip())
            start = i + 1
    tail = inner[start:].strip()
    if tail or args:
        args.append(tail)
    return args


def _blank_preproc(code: str) -> str:
    return re.sub(r"(?m)^[ \t]*#[^\n]*", lambda m: " " * len(m.group(0)), code)


_FUNC_RE = re.compile(
    r"\b([A-Za-z_]\w*)\s*\(((?:[^(){};]|\([^(){};]*\))*)\)\s*(?:const\s*)?"
    r"(?:noexcept(?:\s*\([^()]*\))?\s*)?\{"
)


def find_functions(text: str, preprocessed_already: bool = False) -> list[dict]:
    """Return function definition spans on comment-stripped text (brace-matched)."""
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
    """All `if (...)` condition strings whose brace-delimited body encloses `pos` (innermost last)."""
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
        if i >= len(code) or code[i] != "{":
            continue
        try:
            bend = _brace_end(code, i)
        except ValueError:
            continue
        if i < pos < bend:
            out.append((i, code[popen + 1:pend - 1]))
    out.sort(key=lambda t: t[0], reverse=True)
    return [c for _, c in out]


def _eval_pp_expr(expr: str, defined: set[str]) -> bool:
    s = expr.strip()
    if not s:
        return False
    s = re.sub(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)", lambda m: "1" if m.group(1) in defined else "0", s)
    s = re.sub(r"defined\s+([A-Za-z_]\w*)", lambda m: "1" if m.group(1) in defined else "0", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"\btrue\b", "1", s)
    s = re.sub(r"\bfalse\b", "0", s)
    def id_repl(m: re.Match) -> str:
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
    """Keep active C++ lines verbatim and blank directive/inactive lines with spaces (offsets preserved)."""
    code = strip_cpp_comments(text)
    # Join backslash line continuations logically while remembering physical line indices.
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

    # Build active line indices.
    keep = [True] * len(lines)
    stack: list[list[bool]] = []  # [parent_active, branch_taken, current_active]
    cur_active = True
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
            raw = lines[k]
            if is_pp or directive is not None:
                # Blank all preprocessor directive lines from code view (never C++ tokens).
                keep[k] = False
            else:
                keep[k] = cur_active

    for k, raw in enumerate(lines):
        if keep[k]:
            out_lines[k] = raw
        else:
            out_lines[k] = "".join("\n" if ch == "\n" else " " for ch in raw)
    return "".join(out_lines)


def env_default_true_exact_zero(text: str, env: str) -> bool:
    """True iff `text` reads `env` and enables by default (exact `"0"` disables; not inverted)."""
    if not text:
        return False
    ccode = compact_code(text)
    if f'"{env}"' not in ccode:
        return False
    e = re.escape(env)
    if re.search(rf'\b\w*env_\w+\s*\("{e}",true\)', ccode):
        return True
    if f'getenv("{env}")' not in ccode:
        return False
    # Explicitly reject inverted `!strcmp(s, "0")` (that is default-false / exact-"1" opt-in).
    if "!strcmp(" in ccode and '"0")' in ccode:
        return False
    if re.search(r"return!\(([A-Za-z_]\w*)&&\1\[0\]=='0'&&\1\[1\]=='\\0'\)", ccode):
        return True
    if re.search(r"strcmp\([A-Za-z_]\w*," + re.escape('"0"') + r"\)!=0", ccode):
        return True
    if re.search(r"string_view\([A-Za-z_]\w*\)!=\"0\"", ccode):
        return True
    if re.search(r"if\([^;{}]*\[0\]=='0'[^;{}]*\)returnfalse;", ccode) and "returntrue;" in ccode:
        return True
    if re.search(r'if\([^;{}]*strcmp\([^;{}]*"0"\)==0\)returnfalse;', ccode) and "returntrue;" in ccode:
        return True
    return False


def _reachable_functions(start_bodies: list[str], funcs: list[dict], max_rounds: int = 10) -> list[dict]:
    by_name: dict[str, list[dict]] = {}
    for f in funcs:
        by_name.setdefault(f["name"], []).append(f)
    seen_keys: set[tuple[str, int]] = set()
    reached: list[dict] = []
    queue: list[str] = list(start_bodies)
    rounds = 0
    while queue and rounds < max_rounds:
        rounds += 1
        next_q: list[str] = []
        for body in queue:
            for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", body):
                nm = m.group(1)
                for f in by_name.get(nm, []):
                    key = (f["name"], f["start"])
                    if key not in seen_keys:
                        seen_keys.add(key)
                        reached.append(f)
                        next_q.append(f["body"])
        queue = next_q
    return reached


def _uncond_false_body(body: str) -> bool:
    comp = compact_code(body)
    if "?" in comp:
        return False
    returns = re.findall(r"\breturn\b", strip_cpp_comments(body))
    return len(returns) == 1 and "returnfalse;" in comp and "if(" not in comp


# ---------------------------------------------------------------------------
# Single-TU include graph helpers (production TUs only; tests excluded).
# ---------------------------------------------------------------------------

_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[">]', re.M)


def _resolve_include(src_path: str, target: str, all_paths: set[str], basename_idx: dict[str, list[str]]) -> str | None:
    norm_t = posixpath.normpath(target)
    cand = posixpath.normpath(posixpath.join(posixpath.dirname(src_path), norm_t))
    if cand in all_paths:
        return cand
    # Search arcane-style roots inside synthetic or real path sets.
    for root in ("arcane/src", "arcane/include", "arcane/include/runtime", "arcane/include/loaders"):
        r = posixpath.normpath(posixpath.join(root, norm_t))
        if r in all_paths:
            return r
    for p in sorted(all_paths):
        if p.endswith("/" + norm_t):
            return p
    bn = posixpath.basename(norm_t)
    cands = basename_idx.get(bn, [])
    if len(cands) == 1:
        return cands[0]
    for p in cands:
        if p.endswith("/" + norm_t):
            return p
    return cands[0] if cands else None


def compute_include_closures(file_texts: dict[str, str]) -> dict[str, set[str]]:
    norm_files = {posixpath.normpath(k): v for k, v in file_texts.items()}
    all_paths = set(norm_files)
    basename_idx: dict[str, list[str]] = {}
    for p in all_paths:
        basename_idx.setdefault(posixpath.basename(p), []).append(p)
    direct: dict[str, list[str]] = {}
    for p, txt in norm_files.items():
        try:
            code = strip_cpp_comments(txt)
        except Exception:
            code = txt
        deps: list[str] = []
        for target in _INCLUDE_RE.findall(code):
            r = _resolve_include(p, target, all_paths, basename_idx)
            if r and r not in deps:
                deps.append(r)
        direct[p] = deps

    closures: dict[str, set[str]] = {}
    for p in norm_files:
        seen: set[str] = set()
        stack = list(direct[p])
        while stack:
            q = stack.pop()
            if q in seen:
                continue
            seen.add(q)
            stack.extend(direct.get(q, []))
        closures[p] = seen
    return closures


def check_single_tu_isolation(file_texts: dict[str, str]) -> list[str]:
    fails: list[str] = []
    norm_files = {posixpath.normpath(k): v for k, v in file_texts.items()}
    closures = compute_include_closures(norm_files)

    pf_hits = sorted(p for p, c in closures.items()
                     if p.endswith(".cpp") and "arcane/tests" not in p and not p.startswith("tests/")
                     and any(h.endswith("deepseek41_lossless_pf_fast.hpp") for h in c))
    expected_pf = ["arcane/src/models/mla_moe_tu.cpp"]
    if pf_hits != expected_pf and not (len(pf_hits) == 1 and pf_hits[0].endswith("mla_moe_tu.cpp") and len(expected_pf) == 1 and not any("arcane/" in k for k in norm_files)):
        fails.append(f"deepseek41_lossless_pf_fast.hpp must reach ONLY mla_moe_tu.cpp among production TUs; got {pf_hits}")

    graph_hits = sorted(p for p, c in closures.items()
                        if p.endswith(".cpp") and "arcane/tests" not in p and not p.startswith("tests/")
                        and any(h.endswith("deepseek41_graph.hpp") for h in c))
    if len(graph_hits) != 1 or not graph_hits[0].endswith("mla_moe_tu.cpp"):
        fails.append(f"deepseek41_graph.hpp must reach ONLY mla_moe_tu.cpp among production TUs; got {graph_hits}")

    for eng_key in ("arcane/tools/b70_engine.cpp", "b70_engine.cpp"):
        if eng_key in norm_files:
            c = closures[eng_key]
            if any(h.endswith("deepseek41_lossless_pf_fast.hpp") or h.endswith("deepseek41_graph.hpp") for h in c):
                fails.append("b70_engine.cpp transitively includes graph or lossless_pf_fast header")

    graph_path = next((k for k in norm_files if k.endswith("deepseek41_graph.hpp")), None)
    if graph_path is None:
        fails.append("deepseek41_graph.hpp missing from source set")
    else:
        deps = closures.get(graph_path, set())
        if not any(h.endswith("deepseek41_lossless_pf_fast.hpp") for h in deps):
            fails.append("deepseek41_graph.hpp does not pull deepseek41_lossless_pf_fast.hpp")
    tu_key = next((k for k in norm_files if k.endswith("mla_moe_tu.cpp")), None)
    if tu_key is None or not any(h.endswith("deepseek41_graph.hpp") for h in closures.get(tu_key, set())):
        fails.append("mla_moe_tu.cpp does not include deepseek41_graph.hpp")
    return fails


def _scan_production_sources() -> dict[str, str]:
    out: dict[str, str] = {}
    for base in (ARCANE_DIR / "src", ARCANE_DIR / "tools", ARCANE_DIR / "include"):
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.suffix not in (".cpp", ".hpp", ".h", ".cc", ".cxx"):
                continue
            try:
                out[p.relative_to(ROOT).as_posix()] = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    return out


# ---------------------------------------------------------------------------
# A1: Lossless Q6_K ll_pf_fast contract checks.
# ---------------------------------------------------------------------------

def _is_real_launcher_body(body: str) -> bool:
    return "parallel_for" not in body and "submit<" not in body and "submit (" not in body if False else (
        "parallel_for" in body or "submit<" in body or "submit<" in compact_code(body)
    )


def _in_order_guarded(fn_body: str, reached: list[dict]) -> bool:
    comp = compact_code(fn_body)
    if re.search(r"!q\.is_in_order\(\)", comp):
        return True
    for f in reached:
        fc = compact_code(f["body"])
        if "!q.is_in_order()" in fc or re.search(r"!in_order\b|in_order&&", fc):
            # Must be connected: fn passes q.is_in_order() into a helper or checks it directly.
            if "q.is_in_order()" in comp or "is_in_order" in fc:
                if re.search(r"q\.is_in_order\(\)", comp) and (re.search(r"in_order&&", fc) or "!in_order" in fc or "!q.is_in_order()" in fc):
                    return True
    return False


def _ranges_ok_present(reached_bodies: list[str]) -> bool:
    for body in reached_bodies:
        comp = compact_code(body)
        has_align = ("&63u" in comp or "&63" in comp or "%64" in comp or "&0x3F" in comp.lower())
        has_overlap = ("overlap" in comp.lower() or
                       bool(re.search(r"if\([^)]*\+[^)]*&&[^)]*\+[^)]*\)", comp)))
        has_bytes = ".bytes" in comp
        if has_align and has_overlap and has_bytes:
            return True
    return False


def check_a1_pf_fast_header(pf_text: str) -> list[str]:
    fails: list[str] = []
    if not pf_text:
        return ["deepseek41_lossless_pf_fast.hpp missing or unreadable"]
    if not preproc_balanced(pf_text):
        fails.append("pf_fast.hpp preprocessor #if/#endif imbalance")
        return fails
    comp = compact_code(pf_text)
    if "grf_size<128>" not in comp:
        fails.append("pf_fast.hpp missing grf_size<128>")
    if "grf_size<256>" in comp:
        fails.append("pf_fast.hpp uses forbidden grf_size<256> (icpx caps ESIMD at 128 GRFs)")

    funcs = find_functions(pf_text)
    try_q6k = [f for f in funcs if f["name"].startswith("try_") and "q6k" in f["name"].lower()]
    real_q6k = [f for f in try_q6k if _is_real_launcher_body(f["inner"])]
    if not real_q6k:
        fails.append("pf_fast.hpp has no non-stub Q6_K try_* ESIMD launcher (submit/parallel_for)")
        return fails

    # Master env_enabled() default-true with exact "0" rollback, and Q6K flag must not pollute master switch.
    env_enabled_fns = [f for f in funcs if f["name"] == "env_enabled"]
    master_ok = any(env_default_true_exact_zero(f["body"], "B70_DSV41_LL_PF_FAST") for f in env_enabled_fns)
    if not master_ok:
        fails.append("master env_enabled() missing B70_DSV41_LL_PF_FAST default-true exact-0 rollback")
    for f in env_enabled_fns:
        if '"B70_DSV41_LL_PF_FAST_Q6K"' in f["body"]:
            fails.append("master env_enabled() must not read B70_DSV41_LL_PF_FAST_Q6K (Q6K=0 disables ONLY Q6_K)")

    q6k_env_fns = [f for f in funcs if '"B70_DSV41_LL_PF_FAST_Q6K"' in f["body"]]
    if not any(env_default_true_exact_zero(f["body"], "B70_DSV41_LL_PF_FAST_Q6K") for f in q6k_env_fns):
        fails.append("B70_DSV41_LL_PF_FAST_Q6K default-true exact-0 rollback parser not found")

    for f in real_q6k:
        label = f"{f['name']}@{f['start']}"
        reached = _reachable_functions([f["inner"]], funcs)
        reached_bodies = [f["inner"]] + [r["body"] for r in reached]
        joined = "\n".join(reached_bodies)

        if not _in_order_guarded(f["inner"], reached):
            fails.append(f"{label}: missing q.is_in_order() guard on Q6_K dispatch path")
        if not _ranges_ok_present(reached_bodies):
            fails.append(f"{label}: missing 64B alignment / disjoint ranges_ok check on Q6_K path")
        if "ranges_ok" not in joined:
            fails.append(f"{label}: ranges_ok helper not reached from Q6_K try_")

        # Q6K-specific rollback must be on this launcher's dispatch path.
        q6k_rb_here = ('"B70_DSV41_LL_PF_FAST_Q6K"' in joined and
                       (env_default_true_exact_zero(joined, "B70_DSV41_LL_PF_FAST_Q6K") or
                        any(env_default_true_exact_zero(r["body"], "B70_DSV41_LL_PF_FAST_Q6K")
                            for r in reached if '"B70_DSV41_LL_PF_FAST_Q6K"' in r["body"])))
        if not q6k_rb_here:
            fails.append(f"{label}: B70_DSV41_LL_PF_FAST_Q6K rollback not gating Q6_K dispatch")

        # Master LL_PF_FAST=0 disable must also be on this launcher's dispatch path.
        master_on_path = False
        for r in reached + [f]:
            if '"B70_DSV41_LL_PF_FAST"' in r["body"] and env_default_true_exact_zero(r["body"], "B70_DSV41_LL_PF_FAST"):
                master_on_path = True
            if r["name"] == "env_enabled" and master_ok and "env_enabled" in joined:
                master_on_path = True
        if "env_enabled(" not in compact_code(joined) and '"B70_DSV41_LL_PF_FAST"' not in joined:
            master_on_path = False
        if not master_on_path:
            fails.append(f"{label}: master B70_DSV41_LL_PF_FAST=0 disable not gating Q6_K dispatch")

    # Hardware/mode guards: under LPG / NO_FMA / INK_NO_FMA / SHARED_HOST_ONLY no Q6K kernel submission is reachable.
    for macro in ("B70_XE_LPG", "B70_NO_FMA", "INK_NO_FMA", "B70_SHARED_HOST_ONLY"):
        pp = preprocess_active(pf_text, {macro})
        pp_funcs = find_functions(pp, preprocessed_already=True)
        for f in pp_funcs:
            if f["name"].startswith("try_") and "q6k" in f["name"].lower() and _is_real_launcher_body(f["inner"]):
                reached = _reachable_functions([f["inner"]], pp_funcs)
                has_uncond_false_guard = (
                    "returnfalse;" in compact_code(f["inner"]) and
                    any(_uncond_false_body(r["body"]) for r in reached
                        if r["name"].startswith("selected") or r["name"].startswith("env_"))
                )
                if not has_uncond_false_guard:
                    fails.append(f"{macro} defined: Q6_K launcher {f['name']} not gated off")
    return fails


def check_a1_prefill_slice(slice_text: str) -> list[str]:
    fails: list[str] = []
    if not slice_text:
        return ["deepseek41_lossless_prefill_slice.hpp missing or unreadable"]
    if not preproc_balanced(slice_text):
        fails.append("prefill_slice.hpp preprocessor #if/#endif imbalance")
        return fails
    comp = compact_code(slice_text)
    q6k_tries = [m for m in re.finditer(r"dsv41_ll_pf_fast::(try_\w+)\s*\(", comp) if "q6k" in m.group(1).lower()]
    if not q6k_tries:
        fails.append("prefill_slice.hpp has no dsv41_ll_pf_fast::try_* Q6_K dispatch wired")
        return fails

    funcs = find_functions(slice_text)
    for m in q6k_tries:
        fn_name = m.group(1)
        target_call = f"dsv41_ll_pf_fast::{fn_name}("
        matched_fn = False
        for f in funcs:
            fc = compact_code(f["body"])
            call_pos = fc.find(target_call)
            if call_pos < 0:
                continue
            # Only consider functions whose compact body matches this exact slice site context.
            if "GGML_Q6_K" not in fc and "pf_fast_q6k" not in fc and "Q6_K" not in fc:
                continue
            matched_fn = True
            before = fc[:call_pos]
            has_plan_first = ("plan.total_rows" in before or
                              re.search(r"if\(!plan_\w*\([^;]*\)returnfalse;", before) is not None)
            if not has_plan_first:
                fails.append(f"prefill_slice Q6K try_ {fn_name} in {f['name']} not ordered after slice plan acceptance")
        if not matched_fn:
            # Direct context window check on compact slice text (plan acceptance + GGML_Q6_K nearby).
            win = comp[max(0, m.start() - 500):m.end() + 30]
            if not (("GGML_Q6_K" in win or "pf_fast_q6k" in win or "kpf::Family" in win) and "plan" in win):
                fails.append(f"prefill_slice Q6_K try_ {fn_name} lacks GGML_Q6_K / slice plan guard context")

    # If pf_fast_q6k() gate helper exists it must preserve mode_override / verify_chunk_width guards (directly or via pf_fast_q5k()).
    for f in funcs:
        if f["name"] == "pf_fast_q6k":
            reached = _reachable_functions([f["inner"]], funcs)
            bodies_comp = compact_code(f["inner"]) + "".join(compact_code(r["body"]) for r in reached)
            if "verify_chunk_width()" not in bodies_comp or "env_enabled()" not in bodies_comp:
                fails.append("pf_fast_q6k() must check verify_chunk_width() and underlying env/mode gate")
    return fails


def check_a1_graph(graph_text: str) -> list[str]:
    fails: list[str] = []
    if not graph_text:
        return ["deepseek41_graph.hpp missing or unreadable"]
    if not preproc_balanced(graph_text):
        fails.append("deepseek41_graph.hpp preprocessor #if/#endif imbalance")
        return fails
    funcs = find_functions(graph_text)
    eff = [f for f in funcs if f["name"] == "ll_pf_fast_effective"]
    if not eff:
        fails.append("ll_pf_fast_effective() missing in deepseek41_graph.hpp")
        return fails
    ok_eff = False
    for f in eff:
        fc = compact_code(f["body"])
        lossless_only = ("!balanced_mode_" in fc or
                         bool(re.search(r"if\([^;]*\bbalanced_mode_\b[^;]*\)returnfalse;", fc)))
        env_master = "env_enabled()" in fc or '"B70_DSV41_LL_PF_FAST"' in fc
        q6_aware = ("q6" in fc.lower())
        if lossless_only and env_master and q6_aware:
            ok_eff = True
    macro_off_ok = True
    for macro in ("B70_XE_LPG", "B70_NO_FMA", "INK_NO_FMA", "B70_SHARED_HOST_ONLY"):
        pp = preprocess_active(graph_text, {macro})
        pp_eff = [f for f in find_functions(pp, preprocessed_already=True) if f["name"] == "ll_pf_fast_effective"]
        if macro == "B70_SHARED_HOST_ONLY" and not pp_eff:
            continue  # Entire DeepSeek41Graph class excluded under B70_SHARED_HOST_ONLY.
        if not pp_eff or not all(_uncond_false_body(f["inner"]) for f in pp_eff):
            macro_off_ok = False
    if not (ok_eff and macro_off_ok):
        fails.append("ll_pf_fast_effective() must be Lossless-only (!balanced_mode_), Q6K-aware (q6), keep macro guards & env_enabled()")
    if "ll_pf_fast=%d" not in graph_text and "ll_pf_fast=%" not in graph_text:
        fails.append("graph banner missing ll_pf_fast= field")
    return fails


# ---------------------------------------------------------------------------
# A2: DSpark Balanced cold-JIT warmup contract (`deepseek41_dspark.hpp`).
# ---------------------------------------------------------------------------

def _fn_containing(funcs: list[dict], pos: int) -> dict | None:
    best = None
    for f in funcs:
        if f["start"] <= pos < f["body_end"]:
            if best is None or f["body_end"] - f["start"] < best["body_end"] - best["start"]:
                best = f
    return best


def _is_set_dense_xmx_packed_path(fn: dict | None, call_off_in_fn: int) -> bool:
    if not fn or fn["name"] != "set_dense_xmx":
        return False
    comp = compact_code(fn["inner"])
    # `dense_xmx_ = packed;` followed by early `if (!packed) ... return;` before the warmup call.
    if "dense_xmx_=packed" not in comp:
        return False
    if re.search(r"if\(!packed\)[^{]*\{[^}]*return;", comp):
        early_ret_end = comp.index("return;", comp.index("if(!packed)")) + len("return;")
        # Find where the early-return region ends relative to call: ensure warmup call is NOT inside `if (!packed)`.
        b_open_idx = fn["inner"].index("{") if "{" in fn["inner"] else 0
        pre_compact = compact_code(fn["inner"][:call_off_in_fn])
        # If inside `if (!packed)` block, enclosing_if_conditions would include `!packed` and not `dense_xmx_`.
        if "return;" in pre_compact and "dense_xmx_=packed" in pre_compact:
            return True
        _ = early_ret_end
    return False


def _warmup_chain_info(dspark_text: str) -> tuple[bool, list[str]]:
    fails: list[str] = []
    code = strip_cpp_comments(dspark_text)
    funcs = find_functions(code)
    project_head_spans = [(f["body_start"], f["body_end"]) for f in funcs if f["name"] == "project_head"]

    call_sites: list[tuple[int, int, str]] = []
    for m in re.finditer(r"\blaunch_dense_dpas_m8\s*\(", code):
        if any(a <= m.start() < b for a, b in project_head_spans):
            continue
        call_sites.append((m.start(), m.end(), "direct"))
    ph_calls_dpas = any(
        "launch_dense_dpas_m8" in f["body"] for f in funcs if f["name"] == "project_head"
    )
    if not call_sites and ph_calls_dpas:
        for m in re.finditer(r"\bproject_head\s*\(", code):
            fn = _fn_containing(funcs, m.start())
            if fn and "warm" in fn["name"].lower() and "draft" not in fn["name"].lower():
                call_sites.append((m.start(), m.end(), "project_head"))

    if not call_sites:
        return False, ["deepseek41_dspark.hpp has no new warmup launch_dense_dpas_m8 call site outside project_head"]

    best_errors: list[str] | None = None
    for cpos, cend, ckind in call_sites:
        errs: list[str] = []
        fn = _fn_containing(funcs, cpos)
        if fn is None:
            continue

        # Collect enclosing `if` conditions at the call, plus along caller chain (up to 4 hops).
        conds: list[str] = list(enclosing_if_conditions(code, cpos))
        conds.extend(c for f in [fn] for c in enclosing_if_conditions(code, f["start"]))
        cur_fns = [fn]
        seen_names = {fn["name"]}
        for _depth in range(4):
            next_fns: list[dict] = []
            for cand in funcs:
                if cand["name"] in seen_names:
                    continue
                for cf in cur_fns:
                    cm = re.search(r"\b" + re.escape(cf["name"]) + r"\s*\(", cand["body"])
                    if cm:
                        abs_call = cand["start"] + cm.start()
                        conds.extend(enclosing_if_conditions(code, abs_call))
                        # If the callee call is inside `try {` block, enclosing brace scan handles it via if `{`.
                        # Also include conditions in enclosing braces of caller up to function scope.
                        next_fns.append(cand)
                        seen_names.add(cand["name"])
                        break
            cur_fns = next_fns
            if not cur_fns:
                break

        conds_comp = [compact_code(c) for c in conds]
        chain_bodies = [fn["body"]]
        # Include enclosing function bodies where the relevant `if` conditions live.
        for f in funcs:
            if any(f["start"] <= p < f["body_end"] for p in [cpos]):
                chain_bodies.append(f["body"])

        # 1. B70_DSV41_DSPARK_WARMUP default-true exact-0 rollback gating this call.
        # Find variables assigned from an env read of B70_DSV41_DSPARK_WARMUP, or helper names reading it.
        warm_vars: set[str] = set()
        warm_helpers: set[str] = set()
        all_dspark_bodies = [f["body"] for f in funcs]
        for bm in re.finditer(r"\b(?:static\s+)?(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*=", code):
            semi = code.find(";", bm.end())
            if semi != -1 and '"B70_DSV41_DSPARK_WARMUP"' in code[bm.end():semi]:
                warm_vars.add(bm.group(1))
        for m in re.finditer(r'"B70_DSV41_DSPARK_WARMUP"', code):
            # Enclosing function name (zero-arg helper reading env, or helper with trivial params).
            mf = _fn_containing(funcs, m.start())
            if mf and mf["params"].strip() in ("", "void"):
                warm_helpers.add(mf["name"])

        warm_cond_ok = False
        for cc in conds_comp:
            if '"B70_DSV41_DSPARK_WARMUP"' in cc and "env_flag" in cc and ",true)" in cc:
                warm_cond_ok = True
            if '"B70_DSV41_DSPARK_WARMUP"' in cc and "env_" in cc and ",true)" in cc:
                warm_cond_ok = True
            if any(re.search(r"\b" + re.escape(v) + r"\b", cc) for v in warm_vars):
                # Variable read from env must itself be default-true.
                if env_default_true_exact_zero("\n".join(all_dspark_bodies), "B70_DSV41_DSPARK_WARMUP") or \
                        env_default_true_exact_zero(fn["body"], "B70_DSV41_DSPARK_WARMUP") or \
                        any(env_default_true_exact_zero(b, "B70_DSV41_DSPARK_WARMUP") for b in chain_bodies) or \
                        any(env_default_true_exact_zero(b, "B70_DSV41_DSPARK_WARMUP") for b in all_dspark_bodies if "B70_DSV41_DSPARK_WARMUP" in b):
                    warm_cond_ok = True
            if any(re.search(r"\b" + re.escape(h) + r"\s*\(", cc) for h in warm_helpers):
                warm_cond_ok = True
        # Also accept early-return guard `if (!warm_var) return;` or `if (!dspark_warmup_enabled()) return;` in enclosing fn body.
        fn_comp = compact_code(fn["inner"])
        for m in re.finditer(r"if\([^;{}]*\)return;", fn_comp):
            g = m.group(0)
            if '"B70_DSV41_DSPARK_WARMUP"' in g and ",true)" in g:
                warm_cond_ok = True
            if any(v in g for v in warm_vars) or any(h in g for h in warm_helpers):
                warm_cond_ok = True
            if re.search(r'strcmp\([^,]+,"0"\)==0', g) and '"B70_DSV41_DSPARK_WARMUP"' in fn_comp:
                warm_cond_ok = True
        # Early-return guards in enclosing callers (e.g. `if (!dspark_warmup_flag()) return;`).
        for cand in funcs:
            for ccf in [fn]:
                cm = re.search(r"\b" + re.escape(ccf["name"]) + r"\s*\(", cand["body"])
                if cm and cand["name"] != fn["name"]:
                    cand_pre = compact_code(cand["body"][:cm.start()])
                    for m in re.finditer(r"if\([^;{}]*\)return;", cand_pre):
                        g = m.group(0)
                        if any(v in g for v in warm_vars) or any(h in g for h in warm_helpers):
                            warm_cond_ok = True

        parser_default_true = any(
            env_default_true_exact_zero(b, "B70_DSV41_DSPARK_WARMUP")
            for b in all_dspark_bodies if '"B70_DSV41_DSPARK_WARMUP"' in b
        ) or env_default_true_exact_zero(dspark_text, "B70_DSV41_DSPARK_WARMUP") or bool(
            re.search(r'getenv\("B70_DSV41_DSPARK_WARMUP"\).*?strcmp\([^,]+,"0"\)==0', fn_comp)
        )

        if not parser_default_true:
            errs.append("B70_DSV41_DSPARK_WARMUP default-true exact-'0' parser missing")
        if not warm_cond_ok:
            errs.append("B70_DSV41_DSPARK_WARMUP rollback guard not gating warmup call")

        # 2. Balanced-only dense_xmx_ guard (never Lossless).
        dense_cond_ok = False
        for cc in conds_comp:
            # Remove negated occurrences !dense_xmx_ first; positive dense_xmx_ must remain.
            stripped_neg = cc.replace("!dense_xmx_", "")
            if re.search(r"\bdense_xmx_\b", stripped_neg):
                dense_cond_ok = True
        if not dense_cond_ok and re.search(r"if\([^;{}]*!dense_xmx_[^;{}]*\)return;", fn_comp):
            dense_cond_ok = True
        if not dense_cond_ok and _is_set_dense_xmx_packed_path(fn, cpos - fn["body_start"]):
            dense_cond_ok = True
        if not dense_cond_ok:
            errs.append("warmup call lacks positive dense_xmx_ Balanced-only guard (never Lossless)")

        # 3. #ifndef B70_XE_LPG guard: leaf call is preprocessed away OR its enclosing helper has no active callers
        #    in the B70_XE_LPG preprocessed text (e.g. #ifndef wraps the caller's call site to the helper).
        lit = "launch_dense_dpas_m8" if ckind == "direct" else "project_head"
        pp_off = preprocess_active(dspark_text, set())
        pp_lpg = preprocess_active(dspark_text, {"B70_XE_LPG"})
        active_default = pp_off[cpos:cpos + len(lit)] == lit
        lpg_ok = (pp_lpg[cpos:cpos + len(lit)] != lit)
        if not lpg_ok and active_default:
            fn_lpg = _fn_containing(find_functions(pp_lpg, preprocessed_already=True), cpos)
            if fn_lpg is not None:
                external_callers = []
                for m in re.finditer(r"\b" + re.escape(fn_lpg["name"]) + r"\s*\(", pp_lpg):
                    if fn_lpg["start"] <= m.start() < fn_lpg["body_end"]:
                        continue
                    caller = _fn_containing(find_functions(pp_lpg, preprocessed_already=True), m.start())
                    if caller is None or caller["name"] != "project_head":
                        external_callers.append(m.start())
                lpg_ok = (len(external_callers) == 0)
        if not (active_default and lpg_ok):
            errs.append("warmup launch_dense_dpas_m8 call is not inside #ifndef B70_XE_LPG guard")

        # 4. Dummy launch args (K=5120/kEmbd/kTpEmbd, nd=5/kBlockMax) and queue drain afterward.
        popen = code.index("(", cpos)
        try:
            args = _split_call_args(code, popen)
        except ValueError:
            args = []
        if ckind == "direct":
            if len(args) < 8:
                errs.append("warmup launch_dense_dpas_m8 has too few arguments")
            else:
                k_arg = compact_code(args[6])
                m_arg = compact_code(args[7])
                if k_arg not in ("5120", "kEmbd", "kTpEmbd", "dsv41_graph_detail::kEmbd"):
                    errs.append(f"warmup K arg {args[6]!r} is not 5120/kEmbd/kTpEmbd")
                if m_arg not in ("5", "kBlockMax", "dsv41_dspark::kBlockSize", "5u"):
                    errs.append(f"warmup nd arg {args[7]!r} is not 5/kBlockMax")
        else:
            if len(args) < 6:
                errs.append("warmup project_head has too few arguments")
            else:
                m_arg = compact_code(args[5])
                if m_arg not in ("5", "B_", "kBlockMax", "dsv41_dspark::kBlockSize", "5u"):
                    errs.append(f"warmup nd arg {args[5]!r} is not 5/B_/kBlockMax")

        tail = code[cend:fn["body_end"]]
        tail_comp = compact_code(tail)
        drained_here = (".wait_and_throw()" in tail_comp or ".wait()" in tail_comp or
                        "->wait_and_throw()" in tail_comp or "->wait()" in tail_comp or
                        ".drain()" in tail_comp or "->drain()" in tail_comp)
        drained_caller = False
        if not drained_here:
            for cand in funcs:
                cm = re.search(r"\b" + re.escape(fn["name"]) + r"\s*\(", cand["body"])
                if cm:
                    ct = compact_code(cand["body"][cm.end():])
                    if ".wait" in ct or "drain()" in ct:
                        drained_caller = True
                        break
        if not (drained_here or drained_caller):
            errs.append("warmup launch_dense_dpas_m8 is not followed by queue drain/wait")

        if best_errors is None or len(errs) < len(best_errors):
            best_errors = errs

    if best_errors:
        fails.extend(best_errors)
        return False, fails
    return True, []


def check_a2_dspark(dspark_text: str, graph_text: str = "") -> list[str]:
    if not dspark_text:
        return ["deepseek41_dspark.hpp missing or unreadable"]
    if not preproc_balanced(dspark_text):
        return ["deepseek41_dspark.hpp preprocessor #if/#endif imbalance"]
    ok, errs = _warmup_chain_info(dspark_text)
    if ok:
        return []
    if graph_text and preproc_balanced(graph_text):
        gok, gerrs = _warmup_chain_info(graph_text)
        if gok:
            return []
        _ = gerrs
    return errs


# ---------------------------------------------------------------------------
# Track B optional / informational checks (NEVER fail Track A gates).
# ---------------------------------------------------------------------------

def check_track_b_optional(ep_text: str, moe_int8_text: str) -> list[str]:
    notes: list[str] = []
    for label, text, env in (
        ("dsv41_ep.hpp", ep_text, "B70_DSV41_EP_COMB_FAST"),
        ("deepseek41_moe_int8_fast.hpp", moe_int8_text, "B70_DSV41_IQ2XS_M512"),
    ):
        if not text or f'"{env}"' not in text:
            notes.append(f"TRACK_B_OPTIONAL_NOTE: {env} not present in {label} (optional; Track B may drop after micro-bench)")
            continue
        funcs = [f["body"] for f in find_functions(text) if f'"{env}"' in f["body"]]
        default_true = any(env_default_true_exact_zero(b, env) for b in funcs) or env_default_true_exact_zero(text, env)
        notes.append(f"TRACK_B_OPTIONAL: {env} present in {label}, default_true={default_true} (informational only)")
    return notes


# ---------------------------------------------------------------------------
# Aggregate Track A source contract check.
# ---------------------------------------------------------------------------

def run_all_track_a_checks(pf_text: str, slice_text: str, graph_text: str, dspark_text: str,
                           file_texts: dict[str, str] | None = None) -> list[str]:
    fails: list[str] = []
    try:
        fails += [f"A1: {e}" for e in check_a1_pf_fast_header(pf_text)]
    except Exception as e:
        fails.append(f"A1 pf_fast check raised (mid-edit or malformed): {e!r}")
    try:
        fails += [f"A1 slice: {e}" for e in check_a1_prefill_slice(slice_text)]
    except Exception as e:
        fails.append(f"A1 slice check raised: {e!r}")
    try:
        fails += [f"A1 graph: {e}" for e in check_a1_graph(graph_text)]
    except Exception as e:
        fails.append(f"A1 graph check raised: {e!r}")
    try:
        fails += [f"A2: {e}" for e in check_a2_dspark(dspark_text, graph_text)]
    except Exception as e:
        fails.append(f"A2 dspark check raised: {e!r}")
    try:
        if file_texts is not None:
            fails += [f"TU: {e}" for e in check_single_tu_isolation(file_texts)]
    except Exception as e:
        fails.append(f"Single-TU check raised: {e!r}")
    return fails


# ---------------------------------------------------------------------------
# Pure-Python exact Q6_K block decode & dot reference (no GPU, no C++ compile).
# ---------------------------------------------------------------------------

def f16_bits_to_f32(bits: int) -> float:
    """Exact IEEE-754 binary16 -> binary32 value decode (preserves signed zero, subnormals, Inf, NaN)."""
    bits &= 0xFFFF
    sign = -1.0 if (bits & 0x8000) else 1.0
    exp = (bits >> 10) & 0x1F
    mant = bits & 0x3FF
    if exp == 0:
        if mant == 0:
            return math.copysign(0.0, sign)
        return sign * math.ldexp(float(mant), -24)
    if exp == 0x1F:
        if mant == 0:
            return math.copysign(math.inf, sign)
        return math.nan
    return sign * math.ldexp(float(1024 + mant), exp - 25)


def f32_round(x: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def fma_f32(a: float, b: float, acc: float, use_fma: bool = True) -> float:
    if use_fma and _LIBM is not None and all(math.isfinite(v) for v in (a, b, acc)):
        return float(_LIBM.fmaf(a, b, acc))
    if use_fma and not all(math.isnan(v) for v in (a, b, acc)):
        # Handle Inf/NaN via hardware float64 fma-equivalent fallback; NaN sign/payload left as propagated.
        if _LIBM is not None and not (math.isinf(a * b) and math.isinf(acc) and (a * b) * acc < 0):
            try:
                return float(_LIBM.fmaf(a, b, acc))
            except Exception:
                pass
    return f32_round(f32_round(a * b) + acc) if not use_fma else f32_round(a * b + acc)


def q6_k_dequant_block(blk: bytes | bytearray, offset: int = 0) -> list[float]:
    """Canonical GGUF Q6_K 210 B superblock dequant (`gguf.hpp` layout)."""
    if len(blk) < offset + Q6K_BLOCK_BYTES:
        raise ValueError("short Q6_K block buffer")
    p = offset
    d = f16_bits_to_f32(blk[p + 208] | (blk[p + 209] << 8))
    ql = blk[p:p + 128]
    qh = blk[p + 128:p + 192]
    sc = [(b - 256 if b >= 128 else b) for b in blk[p + 192:p + 208]]
    out = [0.0] * 256
    for half in range(2):
        ql_o = half * 64
        qh_o = half * 32
        sc_o = half * 8
        for l in range(32):
            is_idx = l // 16
            q1 = ((ql[ql_o + l] & 0xF) | (((qh[qh_o + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[ql_o + l + 32] & 0xF) | (((qh[qh_o + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[ql_o + l] >> 4) | (((qh[qh_o + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[ql_o + l + 32] >> 4) | (((qh[qh_o + l] >> 6) & 3) << 4)) - 32
            out[half * 128 + l + 0] = f32_round(f32_round(d * float(sc[sc_o + is_idx + 0])) * float(q1))
            out[half * 128 + l + 32] = f32_round(f32_round(d * float(sc[sc_o + is_idx + 2])) * float(q2))
            out[half * 128 + l + 64] = f32_round(f32_round(d * float(sc[sc_o + is_idx + 4])) * float(q3))
            out[half * 128 + l + 96] = f32_round(f32_round(d * float(sc[sc_o + is_idx + 6])) * float(q4))
    return out


def q6_k_lane_map_weights(blk: bytes | bytearray, offset: int = 0) -> dict[tuple[int, int, str], float]:
    """Exact `xe2_dsv41_lossless_q6k.hpp` lane map: (half_i, lane, kind) -> weights wl0..3 / wh0..3."""
    p = offset
    out: dict[tuple[int, int, str], float] = {}
    for half_i in range(2):
        sc_base = p + 192 + half_i * 8
        for lane in range(16):
            q_sel = lane >> 3
            l4 = (lane & 7) * 4
            is_idx = (lane >> 2) & 1
            qh_sh_lo = q_sel * 2
            qh_sh_hi = 4 + q_sel * 2
            sc_idx_lo = q_sel * 2 + is_idx
            sc_idx_hi = 4 + q_sel * 2 + is_idx
            ql_addr = p + half_i * 64 + lane * 4
            qh_addr = p + 128 + half_i * 32 + l4
            qlv = int.from_bytes(blk[ql_addr:ql_addr + 4], "little")
            qhv = int.from_bytes(blk[qh_addr:qh_addr + 4], "little")
            sc_lo_b = blk[sc_base + sc_idx_lo]
            sc_hi_b = blk[sc_base + sc_idx_hi]
            out[(half_i, lane, "sc_lo_i8")] = float(sc_lo_b - 256 if sc_lo_b >= 128 else sc_lo_b)
            out[(half_i, lane, "sc_hi_i8")] = float(sc_hi_b - 256 if sc_hi_b >= 128 else sc_hi_b)
            for t in range(4):
                ql_lo = (qlv >> (8 * t)) & 0xF
                ql_hi = (qlv >> (8 * t + 4)) & 0xF
                qh_lo = (qhv >> (8 * t + qh_sh_lo)) & 3
                qh_hi = (qhv >> (8 * t + qh_sh_hi)) & 3
                out[(half_i, lane, f"wl{t}")] = float(ql_lo | (qh_lo << 4)) - 32.0
                out[(half_i, lane, f"wh{t}")] = float(ql_hi | (qh_hi << 4)) - 32.0
    return out


def lane_map_to_dequant_row(lm: dict, d_bits: int) -> list[float]:
    """Reconstruct the 256 dequantized weights from the lane-map representation (d * sc * q)."""
    d = f16_bits_to_f32(d_bits)
    out = [0.0] * 256
    for half_i in range(2):
        for lane in range(16):
            q_sel = lane >> 3
            l4 = (lane & 7) * 4
            base_pos = half_i * 128 + q_sel * 32 + l4
            sc_lo = f32_round(d * lm[(half_i, lane, "sc_lo_i8")])
            sc_hi = f32_round(d * lm[(half_i, lane, "sc_hi_i8")])
            for t in range(4):
                out[base_pos + t] = f32_round(sc_lo * lm[(half_i, lane, f"wl{t}")])
                out[base_pos + 64 + t] = f32_round(sc_hi * lm[(half_i, lane, f"wh{t}")])
    return out


def q6_k_dot_row(x: list[float], w: bytes | bytearray, *, use_fma: bool = True, lane_order: bool = True) -> float:
    """Exact accumulation-order dot product of one Q6_K row against FP32 activations `x` (`K = 256 * blocks`)."""
    if len(x) % 256 != 0 or len(w) != (len(x) // 256) * Q6K_BLOCK_BYTES:
        raise ValueError("x length must be a multiple of 256 matching w blocks")
    blocks = len(x) // 256
    if lane_order:
        lanes = [0.0] * 16
        for b in range(blocks):
            boff = b * Q6K_BLOCK_BYTES
            d_r = f16_bits_to_f32(w[boff + 208] | (w[boff + 209] << 8))
            for half_i in range(2):
                x_base = b * 256 + half_i * 128
                sc_h = [(v - 256 if v >= 128 else v) for v in w[boff + 192 + half_i * 8:boff + 192 + half_i * 8 + 8]]
                for lane in range(16):
                    q_sel = lane >> 3
                    l4 = (lane & 7) * 4
                    is_idx = (lane >> 2) & 1
                    sc_idx_lo = q_sel * 2 + is_idx
                    sc_idx_hi = 4 + q_sel * 2 + is_idx
                    sc_lo = f32_round(d_r * float(sc_h[sc_idx_lo]))
                    sc_hi = f32_round(d_r * float(sc_h[sc_idx_hi]))
                    ql_addr = boff + half_i * 64 + lane * 4
                    qh_addr = boff + 128 + half_i * 32 + l4
                    qlv = int.from_bytes(w[ql_addr:ql_addr + 4], "little")
                    qhv = int.from_bytes(w[qh_addr:qh_addr + 4], "little")
                    qh_sh_lo = q_sel * 2
                    qh_sh_hi = 4 + q_sel * 2
                    wl = [float(((qlv >> (8 * t)) & 0xF) | (((qhv >> (8 * t + qh_sh_lo)) & 3) << 4)) - 32.0 for t in range(4)]
                    wh = [float(((qlv >> (8 * t + 4)) & 0xF) | (((qhv >> (8 * t + qh_sh_hi)) & 3) << 4)) - 32.0 for t in range(4)]
                    xo = x_base + q_sel * 32 + l4
                    xl = x[xo:xo + 4]
                    xh = x[xo + 64:xo + 68]
                    dl = fma_f32(wl[3], xl[3], fma_f32(wl[2], xl[2], fma_f32(wl[1], xl[1], f32_round(wl[0] * xl[0]), use_fma), use_fma), use_fma)
                    dh = fma_f32(wh[3], xh[3], fma_f32(wh[2], xh[2], fma_f32(wh[1], xh[1], f32_round(wh[0] * xh[0]), use_fma), use_fma), use_fma)
                    lanes[lane] = fma_f32(sc_hi, dh, fma_f32(sc_lo, dl, lanes[lane], use_fma), use_fma)
        for dist in (8, 4, 2, 1):
            for l in range(dist):
                lanes[l] = fma_f32(lanes[l + dist], 1.0, lanes[l], use_fma)
        return f32_round(lanes[0] + 0.0)
    acc = 0.0
    for b in range(blocks):
        boff = b * Q6K_BLOCK_BYTES
        dq = q6_k_dequant_block(w, boff)
        for half_i in range(2):
            x_base = b * 256 + half_i * 128
            dq_h = dq[half_i * 128:(half_i + 1) * 128]
            for j in range(128):
                acc = fma_f32(dq_h[j], x[x_base + j], acc, use_fma)
    return f32_round(acc + 0.0)


def git_show_text(rev: str, repo_path: str) -> str:
    r = subprocess.run(["git", "show", f"{rev}:{repo_path}"], cwd=ROOT,
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise AssertionError(f"git show {rev}:{repo_path} failed: {r.stderr!r}")
    return r.stdout


def read_text_resilient(p: Path, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            return p.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            if attempt + 1 < retries:
                time.sleep(0.05)
    return ""


# ---------------------------------------------------------------------------
# Synthetic clean fixtures (self-contained Wave-43 contract model).
# ---------------------------------------------------------------------------

FIXTURE_PF_FAST = r"""
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cmath>
namespace b70::dsv41_ll_pf_fast {

enum class Family : int { wq_b = 0, q6k_wq_b, q6k_wo_a, q6k_dual_qkv, none };
inline bool env_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_PF_FAST");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
#endif
}
inline bool q6k_env_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_PF_FAST_Q6K");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
#endif
}
struct Range { const void* p; size_t bytes; };
template <size_t C>
inline bool ranges_ok(const Range (&r)[C]) noexcept {
    for (size_t i = 0; i < C; ++i) {
        const uintptr_t a = uintptr_t(r[i].p);
        if (!a || (a & 63u) || !r[i].bytes || r[i].bytes > UINTPTR_MAX - a) return false;
        for (size_t j = 0; j < i; ++j) {
            const uintptr_t b = uintptr_t(r[j].p);
            if (a < b + r[j].bytes && b < a + r[i].bytes) return false;
        }
    }
    return true;
}
inline bool m_ok(bool in_order, int M) noexcept { return in_order && M > 8 && M <= 512; }
inline bool selected(Family f, int M) noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    (void)f; (void)M;
    return false;
#else
    return f != Family::none && M >= 17 && env_enabled();
#endif
}
inline bool selected_q6k(Family f, int M) noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    (void)f; (void)M;
    return false;
#else
    return selected(f, M) && q6k_env_enabled();
#endif
}
inline bool q6k_multi_ok(bool in_order, const void* w, const void* x, const void* y, int M, int N, int K) noexcept {
    if (!m_ok(in_order, M)) return false;
    const Range r[] = {{w, size_t(N) * (K / 256) * 210}, {x, size_t(M) * K * 4}, {y, size_t(M) * N * 4}};
    return ranges_ok(r);
}
inline auto grf128() {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
}
#ifndef B70_SHARED_HOST_ONLY
#ifdef B70_XE_LPG
[[nodiscard]] inline bool try_q6k_multirow(sycl::queue&, const void*, const float*, float*, int, int, int) { return false; }
#else
[[nodiscard]] inline bool try_q6k_multirow(sycl::queue& q, const void* w, const float* x, float* y, int M, int N, int K) {
    if (!selected_q6k(Family::q6k_wq_b, M) || !q6k_multi_ok(q.is_in_order(), w, x, y, M, N, K)) return false;
    q.parallel_for(sycl::nd_range<1>(size_t(M), size_t(16)), kn{grf128()});
    return true;
}
#endif
#endif
} // namespace b70::dsv41_ll_pf_fast
"""

FIXTURE_SLICE = r"""
#include "deepseek41_lossless_pf_fast.hpp"
namespace dsv41_lossless_pf_slice {
inline bool pf_fast_q6k() noexcept {
    return kpf::detail::mode_override() == kpf::Mode::automatic && kpf::detail::env_enabled() &&
           verify_chunk_width() >= kVerifyChunkMax;
}
inline bool try_launch_sliced_multirow_lossless(sycl::queue& q, uint32_t type, const void* w, const float* x,
                                                float* y, int M, int N, int K) {
    const auto plan = plan_multirow(q.is_in_order(), type, w, M, N, K);
    if (type == GGML_Q6_K && plan.total_rows && pf_fast_q6k() &&
        dsv41_ll_pf_fast::try_q6k_multirow(q, w, x, y, M, N, K))
        return true;
    return plan.run();
}
}
"""

FIXTURE_GRAPH = r"""
#include "deepseek41_dspark.hpp"
#include "deepseek41_lossless_prefill_slice.hpp"
#include "deepseek41_lossless_moe_pf_fast.hpp"
class DeepSeek41Graph {
    bool balanced_mode_ = false;
    bool row_invariant = true;
    bool lossless_pf_slice_ = true;
    int max_chunk = 512;
    bool ll_pf_fast_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
        return false;
#else
        if (balanced_mode_ || !row_invariant || !lossless_pf_slice_ || max_chunk < 17 ||
            !dsv41_ll_pf_fast::env_enabled())
            return false;
        const bool q8 = dsv41_lossless_pf_slice::pf_fast_q8();
        const bool q5 = dsv41_lossless_pf_slice::pf_fast_q5k();
        const bool q6k = dsv41_lossless_pf_slice::pf_fast_q6k();
        return q8 || q5 || q6k;
#endif
    }
    void banner() { std::fprintf(stderr, "ll_pf_fast=%d\n", int(ll_pf_fast_effective())); }
};
"""

FIXTURE_DSPARK = r"""
class DeepSeek41DsparkDrafter {
    bool dense_xmx_ = false;
    bool warmup_tp_head_done_ = false;
    void warmup_dense_tp_head() {
        for (int r = 0; r < 6; ++r) {
            auto& qr = devs_[r].q;
            const int rows = (r == owner_rank_) ? 21760 : 21504;
            uint8_t* w = (r == owner_rank_) ? (output_w_.ptr + row0 * rb) : L_.rank[r].tp_head_w.ptr;
            float* xin = tp_link_ ? tp_link_->head_in() : L_.head_in;
            float* yout = tp_link_ ? L_.rank[r].tp.base : L_.base_logits;
            dense_kquant_iq4xs_dpas::launch_dense_dpas_m8(qr, output_w_.type, w, xin, yout, rows, kEmbd, 5,
                                                          nullptr, false, nullptr, kVocab);
            qr.wait_and_throw();
        }
        warmup_tp_head_done_ = true;
    }
    void set_dense_xmx(bool packed, const DevWeight& head_w) noexcept {
        dense_xmx_ = packed;
        output_w_ = head_w;
        if (!packed) {
            release_q8p_shadow();
            return;
        }
#ifndef B70_XE_LPG
        if (dense_xmx_ && live_ && !warmup_tp_head_done_ &&
            env_flag("B70_DSV41_DSPARK_WARMUP", true)) {
            try { warmup_dense_tp_head(); } catch (...) {}
        }
#endif
    }
};
"""

FIXTURE_ENGINE_CPP = '#include "model_factories.hpp"\n'
FIXTURE_TU_CPP = '#include "deepseek41_graph.hpp"\n'
FIXTURE_LM_MOE = '#include "deepseek41_lossless_pf_fast.hpp"\n'
FIXTURE_SLICE_WITH_INC = '#include "deepseek41_lossless_pf_fast.hpp"\n'
FIXTURE_GRAPH_WITH_INC = '#include "deepseek41_lossless_prefill_slice.hpp"\n#include "deepseek41_lossless_moe_pf_fast.hpp"\n#include "deepseek41_dspark.hpp"\n'

FIXTURE_FILES = {
    "arcane/src/models/mla_moe_tu.cpp": FIXTURE_TU_CPP,
    "arcane/src/models/deepseek41_graph.hpp": FIXTURE_GRAPH_WITH_INC,
    "arcane/src/models/deepseek41_lossless_prefill_slice.hpp": FIXTURE_SLICE_WITH_INC,
    "arcane/src/models/deepseek41_lossless_moe_pf_fast.hpp": FIXTURE_LM_MOE,
    "arcane/src/models/deepseek41_lossless_pf_fast.hpp": FIXTURE_PF_FAST,
    "arcane/tools/b70_engine.cpp": FIXTURE_ENGINE_CPP,
}

# Header-only snippets for fixture isolation: attach real #include lines to fixture bodies.
FIXTURE_GRAPH_FOR_AGG = (
    '#include "deepseek41_lossless_prefill_slice.hpp"\n'
    '#include "deepseek41_dspark.hpp"\n' + FIXTURE_GRAPH
)
FIXTURE_SLICE_FOR_AGG = (
    '#include "deepseek41_lossless_pf_fast.hpp"\n' + FIXTURE_SLICE
)


# ---------------------------------------------------------------------------
# Unittests.
# ---------------------------------------------------------------------------

class DeepSeek41W43CpuTests(unittest.TestCase):
    def test_host_cache_key_zero_new_bits(self) -> None:
        graph_raw = read_text_resilient(GRAPH_HEADER)
        hc_raw = read_text_resilient(HC_HEADER)
        base_graph = git_show_text(BASE_COMMIT, "arcane/src/models/deepseek41_graph.hpp")
        base_hc = git_show_text(BASE_COMMIT, "arcane/include/runtime/xe2_host_cache.hpp")
        self.assertIn("hc_key()", graph_raw)
        self.assertIn("struct HostCacheKey", hc_raw)
        key_cur = norm_code(extract_block_text(graph_raw, "HostCacheKey hc_key()"))
        # Wave-46A explicitly added Balanced-only bit 25 (MXFP8 EP return wire); allow only that exact statement before return k;.
        key_cur = key_cur.replace("if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25); return k;", "return k;", 1)
        key_base = norm_code(extract_block_text(base_graph, "HostCacheKey hc_key()"))
        struct_cur = norm_code(extract_block_text(hc_raw, "struct HostCacheKey"))
        struct_base = norm_code(extract_block_text(base_hc, "struct HostCacheKey"))
        self.assertEqual(key_cur, key_base, f"hc_key() changed vs {BASE_COMMIT} (new HostCacheKey bits forbidden)")
        self.assertEqual(struct_cur, struct_base, f"struct HostCacheKey changed vs {BASE_COMMIT}")

    def test_single_tu_isolation_on_disk(self) -> None:
        texts = _scan_production_sources()
        errs = check_single_tu_isolation(texts)
        self.assertEqual(errs, [], f"Single-TU isolation failed: {errs}")

    def test_q6_k_pure_python_reference(self) -> None:
        # 1. fp16 conversion exactness vs struct '<e' across edge patterns and random sweep.
        edge_h = [0x0000, 0x8000, 0x0001, 0x0002, 0x03FF, 0x0400, 0x7BFF, 0x7C00, 0xFC00, 0x7E00,
                  0x3C00, 0xBC00, 0x0008, 0x80FF]
        rng_h = random.Random(7)
        for h in edge_h + [rng_h.randrange(65536) for _ in range(3000)]:
            ref = struct.unpack("<e", struct.pack("<H", h))[0]
            got = f16_bits_to_f32(h)
            if math.isnan(ref):
                self.assertTrue(math.isnan(got))
            else:
                self.assertEqual(got, ref)
                if got == 0.0:
                    self.assertEqual(math.copysign(1.0, got), math.copysign(1.0, ref))
        self.assertEqual(math.copysign(1.0, f16_bits_to_f32(0x8000)), -1.0)
        self.assertEqual(f16_bits_to_f32(0x0001), 2.0 ** -24)
        self.assertAlmostEqual(f16_bits_to_f32(0x3C00), 1.0)

        # 2. Block layout: 210 B offsets, ql/qh/scales/d unpack, lane map == canonical dequant.
        rng = random.Random(43)
        for trial in range(120):
            blk = bytearray(rng.randbytes(210))
            if trial % 10 == 0:
                blk[208:210] = (0x0001).to_bytes(2, "little")  # smallest positive fp16 subnormal d
            elif trial % 10 == 1:
                blk[208:210] = (0x8000).to_bytes(2, "little")  # negative zero d
            elif trial % 10 == 2:
                blk[208:210] = (0x0000).to_bytes(2, "little")  # +0.0 d
            elif trial % 10 == 3:
                blk[208:210] = (0x7C00).to_bytes(2, "little")  # +Inf d
            # Pack a padded buffer with an offset guard to test block stride 210.
            buf = bytearray(b"\xAA" * 37 + blk + b"\x55" * 11)
            w_canon = q6_k_dequant_block(buf, 37)
            lm = q6_k_lane_map_weights(buf, 37)
            w_lane = lane_map_to_dequant_row(lm, int.from_bytes(blk[208:210], "little"))
            self.assertEqual(len(w_canon), 256)
            for a, b in zip(w_canon, w_lane):
                if math.isnan(a):
                    self.assertTrue(math.isnan(b))
                elif a == 0.0 and b == 0.0:
                    self.assertEqual(math.copysign(1.0, a), math.copysign(1.0, b))
                else:
                    self.assertEqual(struct.pack("<f", a), struct.pack("<f", b))
            # All-zero 6-bit code (ql=0, qh=0) gives q = -32 across all 256 entries.
            if trial == 0:
                zblk = bytearray(210)
                zblk[192:208] = bytes([1] * 16)
                zblk[208:210] = (0x3C00).to_bytes(2, "little")  # d = 1.0
                zw = q6_k_dequant_block(zblk)
                self.assertTrue(all(v == -32.0 for v in zw), "zero ql/qh with sc=1, d=1 must decode to -32 everywhere")
            # Max code (ql=0xFF, qh=0xFF) gives q = (15|48)-32 = +31.
            if trial == 1:
                mblk = bytearray([0xFF] * 192) + bytearray([1] * 16) + bytearray((0x3C00).to_bytes(2, "little"))
                mw = q6_k_dequant_block(mblk)
                self.assertTrue(all(v == 31.0 for v in mw), "ql/qh all-ones with sc=1, d=1 must decode to +31 everywhere")
            # Negative int8 scale sign check (sc = 0xFF = -1, d=1, q=0 via ql=0, qh bits for -32? q=0 needs code 32).
            if trial == 2:
                sblk = bytearray(210)
                # ql low nibble = 0, qh 2-bit = 2 -> (0 | (2<<4)) - 32 = 0.
                sblk[0] = 0x00
                sblk[128] = 0x02
                sblk[192] = 0xFF  # sc[0] = -1
                sblk[208:210] = (0x3C00).to_bytes(2, "little")
                sw = q6_k_dequant_block(sblk)
                self.assertEqual(sw[0], 0.0)  # q = 0 -> exact 0 regardless of negative scale
                sblk[0] = 0x01  # q = 1
                sw2 = q6_k_dequant_block(sblk)
                self.assertEqual(sw2[0], -1.0)  # d=1 * sc=-1 * q=1 = -1.0

        # 3. Dot product: exact accumulation order vs independent double-precision sum, plus non-FMA parity.
        for use_fma in (True, False):
            for d_bits, label in ((0x3C00, "d=1"), (0x0001, "subnormal d"), (0x8000, "-0.0 d"), (0x0000, "+0.0 d")):
                blk = bytearray(rng.randbytes(210))
                blk[208:210] = d_bits.to_bytes(2, "little")
                w = bytes(blk) * 2  # K = 512 (2 superblocks)
                x = [rng.uniform(-2.0, 2.0) for _ in range(512)]
                if label == "subnormal d":
                    x[0] = 2.0 ** -20
                    x[64] = -0.0
                dot = q6_k_dot_row(x, w, use_fma=use_fma)
                dq = q6_k_dequant_block(blk) * 2  # not exact block repeat math — compute per block properly below
                dq_all = q6_k_dequant_block(blk) + q6_k_dequant_block(blk)
                _ = dq
                ref = math.fsum(a * b for a, b in zip(dq_all, x))
                self.assertAlmostEqual(dot, ref, delta=max(1e-4, abs(ref) * 1e-4), msg=f"dot mismatch for {label}")
                # Non-FMA vs FMA agree within a few ulps for normal scales.
                other = q6_k_dot_row(x, w, use_fma=not use_fma)
                self.assertAlmostEqual(dot, other, delta=max(1e-3, abs(ref) * 1e-5))

        # Cancellation order regression: 16-lane tree matches FP32 bit pattern (1.0), unlike scalar order (0.0).
        blk1 = bytearray(210)
        for i in range(64):
            blk1[i] = 0x11
            blk1[64 + i] = 0x11
        for i in range(64):
            blk1[128 + i] = 0xAA  # 2-bit high = 2 -> (1 | (2<<4)) - 32 = +1
        blk1[192:208] = bytes([1] * 16)
        blk1[208:210] = (0x3C00).to_bytes(2, "little")
        w1280 = bytes(blk1) * 5
        x1280 = [0.0] * 1280
        x1280[0] = 16777216.0
        x1280[4] = 1.0
        x1280[32] = -16777216.0
        self.assertEqual(struct.pack("<f", q6_k_dot_row(x1280, w1280, use_fma=True, lane_order=True)),
                         struct.pack("<f", 1.0))
        self.assertEqual(struct.pack("<f", q6_k_dot_row(x1280, w1280, use_fma=True, lane_order=False)),
                         struct.pack("<f", 0.0))

    def test_ranges_ok_semantics_reference(self) -> None:
        # Pure-Python mirror of ranges_ok rules verified against boundary table.
        def ranges_ok_ref(ranges: list[tuple[int, int]]) -> bool:
            for i, (a, n) in enumerate(ranges):
                if not a or (a & 63) or not n or n > (2 ** 64 - 1) - a:
                    return False
                for j in range(i):
                    b, m = ranges[j]
                    if a < b + m and b < a + n:
                        return False
            return True
        self.assertTrue(ranges_ok_ref([(64, 128), (192, 64), (256, 64)]))
        self.assertTrue(ranges_ok_ref([(64, 128), (192, 64)]))  # touching [64,192) and [192,256) disjoint
        self.assertFalse(ranges_ok_ref([(64, 129), (192, 64)]))  # 1-byte overlap
        self.assertFalse(ranges_ok_ref([(65, 64), (256, 64)]))   # 1-byte misaligned base
        self.assertFalse(ranges_ok_ref([(0, 64)]))               # null pointer
        self.assertFalse(ranges_ok_ref([(64, 0)]))               # empty range
        self.assertFalse(ranges_ok_ref([((2 ** 64) - 32, 64)]))  # address overflow

    def test_clean_fixtures_pass_all_contract_checks(self) -> None:
        errs = run_all_track_a_checks(FIXTURE_PF_FAST, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG,
                                      FIXTURE_DSPARK, FIXTURE_FILES)
        self.assertEqual(errs, [], f"Clean synthetic fixtures failed contract checks: {errs}")
        self.assertEqual(check_single_tu_isolation(FIXTURE_FILES), [])

    def test_alternate_guard_styles_accepted(self) -> None:
        # `getenv` + strcmp form for Q6K flag and separate `if (!dense_xmx_) return;` early-return guard for warmup.
        alt_pf = FIXTURE_PF_FAST.replace(
            'const char* s = std::getenv("B70_DSV41_LL_PF_FAST_Q6K");\n        return !(s && s[0] == \'0\' && s[1] == \'\\0\');',
            'const char* s = std::getenv("B70_DSV41_LL_PF_FAST_Q6K");\n        if (s && std::strcmp(s, "0") == 0) return false;\n        return true;',
        )
        self.assertEqual(check_a1_pf_fast_header(alt_pf), [])
        alt_dspark = FIXTURE_DSPARK.replace(
            'if (dense_xmx_ && live_ && !warmup_tp_head_done_ &&\n            env_flag("B70_DSV41_DSPARK_WARMUP", true)) {',
            'if (!dense_xmx_ || !live_ || warmup_tp_head_done_) return;\n'
            '        if (live_ && !warmup_tp_head_done_) {',
        )
        # `!dense_xmx_` alone is NOT a positive Balanced guard; reject it and require positive dense_xmx_.
        self.assertTrue(check_a2_dspark(alt_dspark), "negated-only !dense_xmx_ must not satisfy Balanced guard")
        alt_dspark_pos = FIXTURE_DSPARK.replace(
            'if (dense_xmx_ && live_ && !warmup_tp_head_done_ &&\n            env_flag("B70_DSV41_DSPARK_WARMUP", true)) {',
            'if (dense_xmx_ && live_ && !warmup_tp_head_done_ && warmup_on()) {',
        ).replace(
            '    void warmup_dense_tp_head() {',
            '    bool warmup_on() const noexcept { return env_flag("B70_DSV41_DSPARK_WARMUP", true); }\n'
            '    void warmup_dense_tp_head() {',
        )
        self.assertEqual(check_a2_dspark(alt_dspark_pos), [])
        # Also test `if (!dspark_warmup_flag) return;` with helper reading B70_DSV41_DSPARK_WARMUP.
        helper_dspark = FIXTURE_DSPARK.replace(
            '    void warmup_dense_tp_head() {',
            '    bool dspark_warmup_flag() const noexcept {\n'
            '        const char* s = std::getenv("B70_DSV41_DSPARK_WARMUP");\n'
            '        return !(s && s[0] == \'0\' && s[1] == \'\\0\');\n'
            '    }\n'
            '    void warmup_dense_tp_head() {',
        ).replace(
            'if (dense_xmx_ && live_ && !warmup_tp_head_done_ &&\n            env_flag("B70_DSV41_DSPARK_WARMUP", true)) {',
            'if (dense_xmx_) {\n            if (!dspark_warmup_flag()) return;',
        )
        self.assertEqual(check_a2_dspark(helper_dspark), [], "helper/env flag style must pass A2")

    def test_mutations_caught(self) -> None:
        def must_fail(label: str, errs: list[str]) -> None:
            self.assertTrue(errs, f"MUTATION NOT CAUGHT: {label}")

        def mut(text: str, old: str, new: str) -> str:
            self.assertIn(old, text, f"mutation anchor missing: {old!r}")
            return text.replace(old, new, 1)

        # Clean fixture baselines.
        self.assertEqual(run_all_track_a_checks(FIXTURE_PF_FAST, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG,
                                              FIXTURE_DSPARK, FIXTURE_FILES), [])

        # Required mutation 1: missing Lossless guard (both A1 !balanced_mode_ and A2 dense_xmx_).
        g_no_ll = mut(FIXTURE_GRAPH_FOR_AGG, "if (balanced_mode_ || !row_invariant", "if (!row_invariant")
        must_fail("graph missing Lossless-only !balanced_mode_ guard",
                  run_all_track_a_checks(FIXTURE_PF_FAST, FIXTURE_SLICE_FOR_AGG, g_no_ll, FIXTURE_DSPARK, FIXTURE_FILES))

        d_no_bal = FIXTURE_DSPARK.replace("if (dense_xmx_ && live_ && !warmup_tp_head_done_ &&", "if (live_ && !warmup_tp_head_done_ &&")
        must_fail("A2 warmup missing dense_xmx_ Balanced-only guard (would run in Lossless)",
                  run_all_track_a_checks(FIXTURE_PF_FAST, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, d_no_bal, FIXTURE_FILES))

        # Required mutation 2: grf_size<256>.
        pf_256 = mut(FIXTURE_PF_FAST, "grf_size<128>", "grf_size<256>")
        must_fail("grf_size<256> in pf_fast.hpp",
                  run_all_track_a_checks(pf_256, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, FIXTURE_DSPARK, FIXTURE_FILES))

        # Required mutation 3: missing master LL_PF_FAST=0 disable on Q6K path.
        pf_no_master = mut(FIXTURE_PF_FAST,
                           "return selected(f, M) && q6k_env_enabled();",
                           "return f != Family::none && M >= 17 && q6k_env_enabled();")
        must_fail("missing master LL_PF_FAST=0 disable on Q6K path",
                  run_all_track_a_checks(pf_no_master, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, FIXTURE_DSPARK, FIXTURE_FILES))
        # Also master env_enabled inverted or default false.
        pf_master_false = mut(FIXTURE_PF_FAST,
                              'const char* s = std::getenv("B70_DSV41_LL_PF_FAST");\n        return !(s && s[0] == \'0\' && s[1] == \'\\0\');',
                              'const char* s = std::getenv("B70_DSV41_LL_PF_FAST");\n        return s && s[0] == \'1\';')
        must_fail("master env_enabled not default-true exact-0",
                  run_all_track_a_checks(pf_master_false, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, FIXTURE_DSPARK, FIXTURE_FILES))

        # Required mutation 4: missing DSPARK_WARMUP rollback (default false or removed from guard).
        d_warm_false = mut(FIXTURE_DSPARK, 'env_flag("B70_DSV41_DSPARK_WARMUP", true)', 'env_flag("B70_DSV41_DSPARK_WARMUP", false)')
        must_fail("DSPARK_WARMUP default false",
                  run_all_track_a_checks(FIXTURE_PF_FAST, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, d_warm_false, FIXTURE_FILES))
        d_warm_unguarded = FIXTURE_DSPARK.replace(
            'if (dense_xmx_ && live_ && !warmup_tp_head_done_ &&\n            env_flag("B70_DSV41_DSPARK_WARMUP", true)) {',
            'if (dense_xmx_) {',
        )
        must_fail("DSPARK_WARMUP env removed from guard",
                  run_all_track_a_checks(FIXTURE_PF_FAST, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, d_warm_unguarded, FIXTURE_FILES))

        # Required mutation 5: missing is_in_order guard on Q6K launcher.
        pf_no_io = mut(FIXTURE_PF_FAST,
                       "!q6k_multi_ok(q.is_in_order(), w, x, y, M, N, K)",
                       "!q6k_multi_ok(true, w, x, y, M, N, K)")
        must_fail("missing is_in_order guard on Q6K",
                  run_all_track_a_checks(pf_no_io, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, FIXTURE_DSPARK, FIXTURE_FILES))

        # Extra high-value mutations.
        pf_q6k_false = mut(FIXTURE_PF_FAST,
                           'const char* s = std::getenv("B70_DSV41_LL_PF_FAST_Q6K");\n        return !(s && s[0] == \'0\' && s[1] == \'\\0\');',
                           'const char* s = std::getenv("B70_DSV41_LL_PF_FAST_Q6K");\n        return s && s[0] == \'1\';')
        must_fail("LL_PF_FAST_Q6K default false",
                  run_all_track_a_checks(pf_q6k_false, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, FIXTURE_DSPARK, FIXTURE_FILES))
        pf_no_rb = mut(FIXTURE_PF_FAST, "return selected(f, M) && q6k_env_enabled();", "return selected(f, M);")
        must_fail("LL_PF_FAST_Q6K env flag read but unused by Q6K dispatch",
                  run_all_track_a_checks(pf_no_rb, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, FIXTURE_DSPARK, FIXTURE_FILES))
        pf_q6k_pollutes_master = mut(FIXTURE_PF_FAST,
                                     'const char* s = std::getenv("B70_DSV41_LL_PF_FAST");',
                                     'const char* s = std::getenv("B70_DSV41_LL_PF_FAST_Q6K");')
        must_fail("LL_PF_FAST_Q6K pollutes master env_enabled()",
                  run_all_track_a_checks(pf_q6k_pollutes_master, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, FIXTURE_DSPARK, FIXTURE_FILES))
        pf_no_ranges = mut(FIXTURE_PF_FAST,
                           "return m_ok(in_order, M) ? ranges_ok(r) : false;" if "return m_ok" in FIXTURE_PF_FAST else "return ranges_ok(r);",
                           "return true;")
        must_fail("ranges_ok removed from Q6K path",
                  run_all_track_a_checks(pf_no_ranges, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, FIXTURE_DSPARK, FIXTURE_FILES))
        d_no_lpg = FIXTURE_DSPARK.replace("#ifndef B70_XE_LPG\n        if (dense_xmx_", "#ifndef SOME_OTHER_MACRO\n        if (dense_xmx_")
        must_fail("A2 warmup missing #ifndef B70_XE_LPG guard",
                  run_all_track_a_checks(FIXTURE_PF_FAST, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, d_no_lpg, FIXTURE_FILES))
        d_no_drain = FIXTURE_DSPARK.replace("            qr.wait_and_throw();\n", "")
        must_fail("A2 warmup missing queue drain",
                  run_all_track_a_checks(FIXTURE_PF_FAST, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, d_no_drain, FIXTURE_FILES))
        # Unauthorized TU include of pf_fast header.
        bad_files = dict(FIXTURE_FILES)
        bad_files["arcane/tools/b70_engine.cpp"] = '#include "../src/models/deepseek41_lossless_pf_fast.hpp"\n'
        must_fail("b70_engine.cpp includes pf_fast header",
                  check_single_tu_isolation(bad_files))
        bad_tu2 = dict(FIXTURE_FILES)
        bad_tu2["arcane/src/models/other_tu.cpp"] = '#include "deepseek41_lossless_prefill_slice.hpp"\n'
        bad_tu2["arcane/src/models/deepseek41_lossless_prefill_slice.hpp"] = FIXTURE_SLICE_WITH_INC
        # Add slice file resolution: ensure path exists in map (it does) and closure pulls pf_fast.
        must_fail("second production TU includes prefill_slice (pulls pf_fast)",
                  check_single_tu_isolation(bad_tu2))
        # Track B optional helper reports info and never enters Track A failures.
        bad_b = check_track_b_optional('bool f(){ return env_flag("B70_DSV41_EP_COMB_FAST", false); }',
                                       'bool g(){ return env_flag("B70_DSV41_IQ2XS_M512", false); }')
        self.assertTrue(all("informational" in n for n in bad_b))

    def test_track_b_optional_on_disk_informational(self) -> None:
        notes = check_track_b_optional(read_text_resilient(EP_HEADER), read_text_resilient(MOE_INT8_HEADER))
        for n in notes:
            print(n, flush=True)
        self.assertTrue(notes)  # Informational only; never fails.

    def test_tok512_w43_w47_real_predicate_contract_asan_ubsan(self) -> None:
        """Issue #696: real failing CPU contract compiled directly from deepseek41_moe_int8_fast.hpp predicates."""
        src = read_text_resilient(MOE_INT8_HEADER)
        self.assertTrue(src, "deepseek41_moe_int8_fast.hpp must exist")
        m_min = re.search(r"inline\s+constexpr\s+int\s+kMinRows\s*=\s*\d+\s*;", src)
        if m_min is None:
            m_min = re.search(r"inline\s+constexpr\s+int\s+kMinRows\s*=\s*\d+[^;]*;", src)
        self.assertIsNotNone(m_min, "kMinRows declaration not found in deepseek41_moe_int8_fast.hpp")
        start = src.find("inline constexpr int kMinRowsIq2")
        self.assertGreater(start, 0, "kMinRowsIq2 anchor not found in deepseek41_moe_int8_fast.hpp")
        tok_wins_at = src.find("inline bool tok_wins(", start)
        self.assertGreater(tok_wins_at, start, "tok_wins() not found in deepseek41_moe_int8_fast.hpp")
        tok_wins_open = src.find("{", tok_wins_at)
        tok_wins_end = _brace_end(src, tok_wins_open)
        predicate_slice = src[start:tok_wins_end]
        self.assertIn("iq2xs_m512_enabled", predicate_slice)
        self.assertIn("iq2xxs_tok512_enabled", predicate_slice)
        self.assertIn("tok_tall_wins", predicate_slice)
        self.assertIn("tok_formats", predicate_slice)
        self.assertIn("tok_wins", predicate_slice)

        # Verify try_launch() dispatch & output-dtype contract + graph banner distinction.
        tl_at = src.find("inline bool try_launch(")
        self.assertGreater(tl_at, 0, "try_launch() not found")
        tl_body_open = src.find(") {", tl_at)
        self.assertGreater(tl_body_open, tl_at, "try_launch() body opening brace not found")
        try_launch_blk = norm_code(src[tl_at:_brace_end(src, tl_body_open + 2)])
        self.assertIn("if (tr && !tok_wins(gu_type, dn_type, p, iq2s, opt)) return false;", try_launch_blk)
        self.assertIn("dn_type != GGML_IQ2_XS || p.n_tiles_9to16 == 0 || (opt.iq2xs_m512 && p.M > kMaxRowsIq2xsDownV4)",
                      try_launch_blk)
        self.assertIn("if constexpr (WT == GGML_IQ2_XS)", try_launch_blk)
        self.assertIn("DownWideKernel<WT, T>", try_launch_blk)
        self.assertIn("if (mx) go.template operator()<WT>(opt.mx.data);", try_launch_blk)
        self.assertIn("else if (out_hf) go.template operator()<WT>(out_hf);", try_launch_blk)
        self.assertIn("else go.template operator()<WT>(out);", try_launch_blk)

        graph_src = read_text_resilient(GRAPH_HEADER)
        banner_blk = norm_code(extract_block_text(graph_src, "bool iq2xxs_tok512_effective()"))
        self.assertIn("e.gate.type == GGML_IQ2_XXS && e.down.type != GGML_IQ2_XS", banner_blk,
                      "iq2xxs_tok512_effective() static banner must exclude IQ2_XS down (distinct from short-plan tok_wins)")

        harness = (
            '#define B70_SHARED_HOST_ONLY 1\n'
            '#include "ggml_types.hpp"\n'
            '#include "dsv41_ep_types.hpp"\n'
            '#undef B70_SHARED_HOST_ONLY\n'
            '#include <cstdint>\n'
            '#include <cstdio>\n'
            '#include <cstdlib>\n'
            '#include <stdexcept>\n'
            '#include <string>\n'
            'namespace dp { struct Dsv41MoEDpasPreparedPlan { int M = 0; bool use_inline = false; bool meta_uploaded = true; int n_tiles_9to16 = 0; }; }\n'
            'namespace b70::dsv41_moe_int8_probe {\n'
            'using namespace b70;\n'
            + m_min.group(0) + '\n'
            + predicate_slice + '\n'
            + r'''
static void req(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

int main() {
    // 1. Env rollback check (driven by subprocess env in Python).
    const char* env_xs = std::getenv("B70_DSV41_IQ2XS_M512");
    const char* env_xxs = std::getenv("B70_DSV41_IQ2XXS_TOK512");
    (void)env_xxs;
    const bool want_xs_env = !(env_xs && env_xs[0] == '0' && env_xs[1] == '\0');
    req(iq2xs_m512_enabled() == want_xs_env, "iq2xs_m512_enabled env mismatch");
    const bool want_xxs_env =
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
        false;
#else
        !(env_xxs && env_xxs[0] == '0' && env_xxs[1] == '\0');
#endif
    req(iq2xxs_tok512_enabled() == want_xxs_env, "iq2xxs_tok512_enabled env/guard mismatch");
    const Options def_opt{};
    req(def_opt.iq2xs_m512 == want_xs_env && def_opt.iq2xxs_tok512 == want_xxs_env, "Options default env mismatch");

    // 2. Exhaustive matrix over M, short/tall, metadata/inline, format pairs, and every Option flag.
    const int ms[] = {16, 17, 19, 20, 47, 48, 128, 129, 300, 301, 512, 513};
    const uint32_t gates[] = {GGML_IQ1_S, GGML_IQ2_S, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ3_XXS, GGML_IQ1_M, GGML_Q2_K};
    const uint32_t downs[] = {GGML_IQ2_XXS, GGML_IQ2_S, GGML_IQ3_XXS, GGML_IQ2_XS, GGML_IQ1_S, GGML_IQ1_M, GGML_Q2_K};
    size_t checks = 0;

    for (int M : ms) {
        for (uint32_t gt : gates) {
            for (uint32_t dt : downs) {
                for (int iq2s_i = 0; iq2s_i < 2; ++iq2s_i) {
                    const bool iq2s = iq2s_i != 0;
                    for (int v_mask = 0; v_mask < 5; ++v_mask) {
                        // v_mask: 0=all on, 1=v2 off, 2=v3 off, 3=v4 off, 4=allow_down off
                        for (int flags = 0; flags < 16; ++flags) {
                            Options o{};
                            o.v2 = (v_mask != 1);
                            o.v3 = (v_mask != 2);
                            o.v4 = (v_mask != 3);
                            o.allow_gate_up = true;
                            o.allow_down = (v_mask != 4);
                            o.tok300 = (flags & 1) != 0;
                            o.tok512 = (flags & 2) != 0;
                            o.iq2xs_m512 = (flags & 4) != 0;
                            o.iq2xxs_tok512 = (flags & 8) != 0;

                            // Expected down_wins (v2=v3=v4=true inside tok_formats).
                            const bool exp_gu = (gt == GGML_IQ1_S && M >= 17) ||
                                                (gt == GGML_IQ2_XXS && M >= 17) ||
                                                (iq2s && gt == GGML_IQ2_S && M >= 17);
                            const int exp_xs_max = o.iq2xs_m512 ? 512 : 300;
                            const bool exp_dn = (iq2s && dt == GGML_IQ2_XS && M >= 17 && M <= exp_xs_max) ||
                                                (dt == GGML_IQ3_XXS && M >= 17) ||
                                                (dt == GGML_IQ2_XXS && M >= 17) ||
                                                (iq2s && dt == GGML_IQ2_S && M >= 17);
                            const bool exp_tall_win = o.tok300 && o.tok512 &&
                                (gt == GGML_IQ1_S || gt == GGML_IQ2_S || (o.iq2xxs_tok512 && gt == GGML_IQ2_XXS));
                            const int exp_max_rows = exp_tall_win ? 512 : (o.tok300 || gt == GGML_IQ2_XXS ? 300 : 128);
                            const bool exp_fmt = o.v2 && o.v3 && o.v4 && o.allow_gate_up && o.allow_down &&
                                                 exp_gu && exp_dn && M <= exp_max_rows;
                            req(tok_tall_wins(gt, o) == exp_tall_win, "tok_tall_wins mismatch");
                            req(tok_max_rows(gt, o) == exp_max_rows, "tok_max_rows mismatch");
                            req(tok_formats(gt, dt, M, iq2s, o) == exp_fmt, "tok_formats mismatch");
                            ++checks;

                            for (int tall_i = 0; tall_i < 2; ++tall_i) {
                                const dp::Dsv41MoEDpasPreparedPlan p{M, false, true, tall_i ? 4 : 0};
                                bool exp_win = false;
                                if (exp_fmt) {
                                    if (tall_i) {
                                        exp_win = exp_tall_win &&
                                            (dt != GGML_IQ2_XS || (gt != GGML_IQ2_XXS && o.iq2xs_m512 && M > 300));
                                    } else {
                                        exp_win = (gt != GGML_IQ1_S || M <= 128) || (gt == GGML_IQ1_S && o.tok300);
                                    }
                                }
                                req(tok_wins(gt, dt, p, iq2s, o) == exp_win, "tok_wins mismatch");
                                ++checks;
                            }
                            // Inline and unuploaded metadata must always refuse.
                            const dp::Dsv41MoEDpasPreparedPlan p_inl{M, true, true, 0};
                            const dp::Dsv41MoEDpasPreparedPlan p_nom{M, false, false, 0};
                            req(!tok_wins(gt, dt, p_inl, iq2s, o), "use_inline must refuse");
                            req(!tok_wins(gt, dt, p_nom, iq2s, o), "meta_uploaded=false must refuse");
                            // allow_gate_up=false must always refuse.
                            Options o_nogu = o;
                            o_nogu.allow_gate_up = false;
                            req(!tok_formats(gt, dt, M, iq2s, o_nogu), "allow_gate_up=false must refuse");
                        }
                    }
                }
            }
        }
    }

    // 3. Explicit targeted assertions for Wave-43B (IQ2_XS) and Wave-47B (IQ2_XXS) edge cases.
    const Options cur{.tok300 = true, .tok512 = true, .iq2xs_m512 = true, .iq2xxs_tok512 = true};
    const Options w43_off{.tok300 = true, .tok512 = true, .iq2xs_m512 = false, .iq2xxs_tok512 = true};
    const Options w47_off{.tok300 = true, .tok512 = true, .iq2xs_m512 = true, .iq2xxs_tok512 = false};
    // IQ1_S / IQ2_XS tall: M=300 declined, M=301 & M=512 accepted with iq2xs_m512, declined on rollback, M=513 declined.
    req(!tok_wins(GGML_IQ1_S, GGML_IQ2_XS, {300, false, true, 4}, true, cur), "IQ1_S/IQ2_XS tall M=300 declined");
    req(tok_wins(GGML_IQ1_S, GGML_IQ2_XS, {301, false, true, 4}, true, cur), "IQ1_S/IQ2_XS tall M=301 accepted");
    req(tok_wins(GGML_IQ1_S, GGML_IQ2_XS, {512, false, true, 4}, true, cur), "IQ1_S/IQ2_XS tall M=512 accepted");
    req(!tok_wins(GGML_IQ1_S, GGML_IQ2_XS, {513, false, true, 4}, true, cur), "IQ1_S/IQ2_XS tall M=513 declined");
    req(!tok_wins(GGML_IQ1_S, GGML_IQ2_XS, {301, false, true, 4}, true, w43_off), "IQ1_S/IQ2_XS tall rollback declined");
    // Mixed IQ2_XXS / IQ2_XS: short eligible at M=301..512 when both flags on; tall intentionally excluded!
    req(tok_wins(GGML_IQ2_XXS, GGML_IQ2_XS, {301, false, true, 0}, true, cur), "IQ2_XXS/IQ2_XS short M=301 accepted");
    req(tok_wins(GGML_IQ2_XXS, GGML_IQ2_XS, {512, false, true, 0}, true, cur), "IQ2_XXS/IQ2_XS short M=512 accepted");
    req(!tok_wins(GGML_IQ2_XXS, GGML_IQ2_XS, {301, false, true, 4}, true, cur), "IQ2_XXS/IQ2_XS tall M=301 excluded");
    req(!tok_wins(GGML_IQ2_XXS, GGML_IQ2_XS, {512, false, true, 4}, true, cur), "IQ2_XXS/IQ2_XS tall M=512 excluded");
    req(!tok_wins(GGML_IQ2_XXS, GGML_IQ2_XS, {301, false, true, 0}, true, w47_off), "IQ2_XXS/IQ2_XS short M=301 needs iq2xxs_tok512");
    req(!tok_wins(GGML_IQ2_XXS, GGML_IQ2_XS, {301, false, true, 0}, true, w43_off), "IQ2_XXS/IQ2_XS short M=301 needs iq2xs_m512");
    // IQ2_XXS / {IQ2_XXS, IQ2_S, IQ3_XXS}: short & tall M=301..512 admitted with iq2xxs_tok512; declined on rollback.
    for (uint32_t dt : {uint32_t(GGML_IQ2_XXS), uint32_t(GGML_IQ2_S), uint32_t(GGML_IQ3_XXS)}) {
        req(tok_wins(GGML_IQ2_XXS, dt, {301, false, true, 0}, true, cur), "IQ2_XXS short M=301 accepted");
        req(tok_wins(GGML_IQ2_XXS, dt, {512, false, true, 4}, true, cur), "IQ2_XXS tall M=512 accepted");
        req(!tok_wins(GGML_IQ2_XXS, dt, {301, false, true, 0}, true, w47_off), "IQ2_XXS short M=301 rollback declined");
        req(!tok_wins(GGML_IQ2_XXS, dt, {300, false, true, 4}, true, w47_off), "IQ2_XXS tall M=300 rollback declined");
    }
    // down_wins without v4 caps IQ2_XS at 128 even when m512=true.
    req(down_wins(GGML_IQ2_XS, 128, true, true, true, false, true), "IQ2_XS v4=false M=128 accepted");
    req(!down_wins(GGML_IQ2_XS, 129, true, true, true, false, true), "IQ2_XS v4=false M=129 declined");
    req(!down_wins(GGML_IQ2_XS, 128, false, true, true, true, true), "IQ2_XS iq2s=false declined");

    std::printf("W43_W47_TOK512_PREDICATE_PASS checks=%zu\n", checks);
    return 0;
}
} // namespace b70::dsv41_moe_int8_probe
int main() { return b70::dsv41_moe_int8_probe::main(); }
'''
        )

        inc_flags = [
            f"-I{ARCANE_DIR / 'include' / 'loaders'}",
            f"-I{ARCANE_DIR / 'include' / 'runtime'}",
        ]
        base_flags = [
            "-O2", "-std=c++20", "-fsanitize=address,undefined", "-Wall", "-Wextra", "-Werror",
            "-g", "-no-pie", "-fno-sanitize-recover=all", *inc_flags,
        ]
        base_env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0",
                        UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
        with tempfile.TemporaryDirectory(prefix="w43-tok512-pred-") as tmp:
            tmp_path = Path(tmp)
            base_env["TMPDIR"] = tmp
            cpp_path = tmp_path / "tok512_pred.cpp"
            exe_bmg = tmp_path / "tok512_pred_bmg"
            exe_lpg = tmp_path / "tok512_pred_lpg"
            cpp_path.write_text(harness, encoding="utf-8")

            r1 = subprocess.run(["g++", *base_flags, str(cpp_path), "-o", str(exe_bmg)],
                                capture_output=True, text=True, env=base_env, timeout=120)
            self.assertEqual(r1.returncode, 0, f"tok512 predicate compile failed\n{r1.stdout}\n{r1.stderr}")
            r2 = subprocess.run(["g++", *base_flags, "-DB70_XE_LPG", str(cpp_path), "-o", str(exe_lpg)],
                                capture_output=True, text=True, env=base_env, timeout=120)
            self.assertEqual(r2.returncode, 0, f"tok512 LPG predicate compile failed\n{r2.stdout}\n{r2.stderr}")

            for xs_val, xxs_val in ((None, None), ("1", "1"), ("00", "00"), ("0", "1"), ("1", "0"), ("0", "0")):
                run_env = dict(base_env)
                run_env.pop("B70_DSV41_IQ2XS_M512", None)
                run_env.pop("B70_DSV41_IQ2XXS_TOK512", None)
                if xs_val is not None:
                    run_env["B70_DSV41_IQ2XS_M512"] = xs_val
                if xxs_val is not None:
                    run_env["B70_DSV41_IQ2XXS_TOK512"] = xxs_val
                run = subprocess.run(["timeout", "60", str(exe_bmg)], capture_output=True, text=True,
                                     env=run_env, timeout=70)
                self.assertEqual(run.returncode, 0,
                                 f"tok512 predicate run (xs={xs_val}, xxs={xxs_val}) failed\n{run.stdout}\n{run.stderr}")
                self.assertIn("W43_W47_TOK512_PREDICATE_PASS", run.stdout)
            run_lpg = subprocess.run(["timeout", "60", str(exe_lpg)], capture_output=True, text=True,
                                     env=base_env, timeout=70)
            self.assertEqual(run_lpg.returncode, 0, f"tok512 LPG run failed\n{run_lpg.stdout}\n{run_lpg.stderr}")
            self.assertIn("W43_W47_TOK512_PREDICATE_PASS", run_lpg.stdout)
            print(run_lpg.stdout.strip(), flush=True)

    def test_w29k_gpu_fixture_pins_w43_w47_flags_and_covers_new_policy(self) -> None:
        """Issue #696: W29K fixture must pin historical baseline off and test W43B/W47B defaults + rollbacks."""
        src = read_text_resilient(W29K_GPU_TEST)
        self.assertTrue(src, "test_w29k_dsv41_tok512_gpu.cpp must exist")
        code = strip_cpp_comments(src)
        self.assertIn(".iq2xs_m512 = false", code)
        self.assertIn(".iq2xxs_tok512 = false", code)
        self.assertIn(".iq2xs_m512 = true", code)
        self.assertIn(".iq2xxs_tok512 = true", code)
        self.assertIn("run_opt(", code)
        self.assertIn("w47_static_eligible_new", code)
        self.assertIn("w47_xxs_xs_short_accepted", code)
        self.assertIn("w47_xxs_xs_tall_declined", code)
        # Historical W29K baseline must never use bare `const i8::Options on{}` without explicit pinning.
        self.assertNotIn("const i8::Options on{}", code)

    def test_test_file_self_hygiene(self) -> None:
        txt = Path(__file__).resolve().read_text(encoding="utf-8")
        self.assertNotIn("/" + "home/steve", txt, "test must not hardcode home directory path")
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", txt), "test contains a Windows colon path")
        self.assertIsNone(re.search(r"(?:^|[\s`(=])/[^\s,|)`\"]*:[^\s,|)`\"]*", txt, flags=re.M),
                          "test contains a colon-containing absolute path")
        for fx in (FIXTURE_PF_FAST, FIXTURE_SLICE_FOR_AGG, FIXTURE_GRAPH_FOR_AGG, FIXTURE_DSPARK):
            self.assertTrue(preproc_balanced(fx))
        self.assertTrue(preproc_balanced(txt))

    def test_track_a_on_disk_contract(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W43_REQUIRE_TRACK_A") == "1"
        pf_text = read_text_resilient(PF_FAST_HEADER)
        slice_text = read_text_resilient(PREFILL_SLICE_HEADER)
        graph_text = read_text_resilient(GRAPH_HEADER)
        dspark_text = read_text_resilient(DSPARK_HEADER)
        file_texts = _scan_production_sources()
        errs = run_all_track_a_checks(pf_text, slice_text, graph_text, dspark_text, file_texts)
        if strict:
            self.assertEqual(errs, [], f"W43 Track-A contract violations ({len(errs)}): {errs[:12]}")
        elif errs:
            for e in errs[:32]:
                print(f"TRACK_A_PENDING_NOTE: {e}", flush=True)
            print("TRACK_A_PENDING_SUMMARY: Wave-43 Track A contract not yet fully clean on disk; "
                  "run with --require-track-a once Track A lands.", flush=True)
        else:
            print("W43 Track-A source contract ALL PRESENT and passing on current on-disk headers.", flush=True)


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


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W43_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W43CpuTests)
    )
    if result.wasSuccessful():
        print("W43_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
