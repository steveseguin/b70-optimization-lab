#!/usr/bin/env python3
"""Wave-49 CPU contract gates for DeepSeek-V4.1-Flash (Python stdlib + host g++ only; never SYCL/icpx/ocloc or GPU).

Tracks:
  A  (`deepseek41_hc_fast.hpp` + `deepseek41_graph.hpp`):
     `B70_DSV41_HC_PF_1PASS` Balanced 1-pass hc_norm for M >= 160 (default ON, exact "0" rollback), guarded by
     `B70_XE_LPG` and `B70_SHARED_HOST_ONLY`, `grf_size<128>` only, non-negated dispatch behind `hc_pf_1pass_`,
     existing 13..159 (`kMaxM = 159`) and `i8_rows_win` (`M <= 128`) behavior untouched.
  B1 (`deepseek41_prefill_fast.hpp`):
     `B70_DSV41_Q8P_SLM_PF` Q8_0_P SLM-staged XMX (`qwen4_q8p::launch_f16`) inside
     `launch_dsv41_q8p_fp16_prepacked`, include of `qwen4_q8p_prefill_fast.hpp` only when neither
     `B70_SHARED_HOST_ONLY` nor `B70_XE_LPG` is defined, non-negated dispatch with W48 XMX fallback preserved.
  B2 (`deepseek41_lossless_pf_fast.hpp`, strictly barrier-free and zero-SLM):
     `B70_DSV41_LL_PF_W_STREAM` (weight streaming L1 cache hints, template `WSTREAM` A/B knob),
     `B70_DSV41_LL_PF_Q5_V2` (`LlPfFastQ5V2Kernel`), `B70_DSV41_LL_PF_Q6_V2` (`LlPfFastQ6V2Kernel`).
     All default ON with exact `"0"` rollback, false under `B70_XE_LPG`/`B70_NO_FMA`/`INK_NO_FMA`, `grf_size<128>`,
     `B70_SHARED_HOST_ONLY`/`B70_XE_LPG` kernel guards, non-negated V2 dispatch with V1 kernels preserved.
  B3 (`xe2_dsv41_lossless_mla_v4.hpp`):
     `B70_DSV41_LOSSLESS_MLA_V4_OPT` (`OptKernel` or templated `Kernel<bool ...>`), default ON exact `"0"` rollback,
     guarded by `B70_SHARED_HOST_ONLY`/`B70_XE_LPG`/`B70_NO_FMA`/`INK_NO_FMA`, base V4 fallback preserved.

Always-on checks (independent of whether Tracks A/B have landed):
  - SHA-256 pins on xe2_dsv41_lossless_mla_fast.hpp, qwen4_q8p_prefill_fast.hpp and qwen4_hc_prefill_fast.hpp.
  - No `grf_size<256>` in any W49-touched header.
  - Privacy hygiene: zero user-home absolute paths or Windows/colon absolute paths in this test and W49 headers.
  - Zero `es::barrier` / `es::slm_init` / `split_barrier` in `deepseek41_lossless_pf_fast.hpp` (W48B anti-pattern).
  - `deepseek41_graph.hpp` HostCacheKey unchanged: max bit 25 (`ep_mxfp8_effective`), no W49 env flags in hc_key().
  - Clean fixture checks, negative mutation self-tests and host g++ -std=c++20 runtime flag semantics self-tests.

CLI (repeatable / combinable; `--require-all` enables every requirement):
  default              always-on checks + fixtures/g++ self-tests run strictly; present non-required tracks
                       are checked on disk (warnings when incomplete in-flight); absent tracks print PENDING.
  --skip-missing       explicit spelling of default skip-missing behavior.
  --require-track-a    enforce Track A (`B70_DSV41_HC_PF_1PASS`).
  --require-b1         enforce B1 (`B70_DSV41_Q8P_SLM_PF`).
  --require-b2-wstream enforce B2 weight streaming (`B70_DSV41_LL_PF_W_STREAM`).
  --require-b2-q5      enforce B2 Q5 V2 (`B70_DSV41_LL_PF_Q5_V2`).
  --require-b2-q6      enforce B2 Q6 V2 (`B70_DSV41_LL_PF_Q6_V2`).
  --require-b3         enforce B3 (`B70_DSV41_LOSSLESS_MLA_V4_OPT`).
  --require-all        enable all six requirements above.
"""
from __future__ import annotations

import ast
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

TEST_DIR = str(Path(__file__).resolve().parent)
if TEST_DIR not in sys.path:
    sys.path.insert(0, TEST_DIR)
import test_dsv41_w46_cpu as w46  # noqa: E402
import test_dsv41_w47_cpu as w47  # noqa: E402
import test_dsv41_w48_cpu as w48  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HC_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_hc_fast.hpp"
PREFILL_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_prefill_fast.hpp"
LL_PF_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_lossless_pf_fast.hpp"
MLA_V4_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_lossless_mla_v4.hpp"
MLA_FAST_KERNEL_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_lossless_mla_fast.hpp"
Q8P_KERNEL_HEADER = ROOT / "arcane" / "src" / "models" / "qwen4_q8p_prefill_fast.hpp"
HC_QWEN4_KERNEL_HEADER = ROOT / "arcane" / "src" / "models" / "qwen4_hc_prefill_fast.hpp"
GRAPH_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_graph.hpp"
HOST_CACHE_HEADER = ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"

EXPECTED_HASH_PINS = {
    # Wave-73C env-free Dsv41Plan hoist; zero device arithmetic changes per Astra audit.
    "xe2_dsv41_lossless_mla_fast.hpp": "5e08a89f99adc7671ee441cf1604f773f8c39b329415d0e03fa31e3d8971ff8d",
    "qwen4_q8p_prefill_fast.hpp": "2f8e74ae105b71cfe653f40d60bec60883a301189f71b1b4011f216fe8ee0b9b",
    "qwen4_hc_prefill_fast.hpp": "2ee0de59511f118e8315a855a5355c0e9ed9b17e4b7822023f5abac43a59e8e2",
}

ENV_A = "B70_DSV41_HC_PF_1PASS"
ENV_B1 = "B70_DSV41_Q8P_SLM_PF"
ENV_B2_WSTREAM = "B70_DSV41_LL_PF_W_STREAM"
ENV_B2_Q5 = "B70_DSV41_LL_PF_Q5_V2"
ENV_B2_Q6 = "B70_DSV41_LL_PF_Q6_V2"
ENV_B3 = "B70_DSV41_LOSSLESS_MLA_V4_OPT"
LL_PF_MASTER_ENV = "B70_DSV41_LL_PF_FAST"
LL_PF_Q6K_ENV = "B70_DSV41_LL_PF_FAST_Q6K"

ALL_W49_ENVS = (ENV_A, ENV_B1, ENV_B2_WSTREAM, ENV_B2_Q5, ENV_B2_Q6, ENV_B3)

W49_HEADERS = (
    ("deepseek41_hc_fast.hpp", HC_HEADER),
    ("deepseek41_prefill_fast.hpp", PREFILL_HEADER),
    ("deepseek41_lossless_pf_fast.hpp", LL_PF_HEADER),
    ("xe2_dsv41_lossless_mla_v4.hpp", MLA_V4_HEADER),
)

strip_cpp_comments = w46.strip_cpp_comments
compact_code = w46.compact_code
preproc_balanced = w46.preproc_balanced
preprocess_active = w46.preprocess_active
find_structs = w46.find_structs
default_true_exact_zero_getenv_ok = w46.default_true_exact_zero_getenv_ok
iter_functions = w47.iter_functions
find_function = w47.find_function
enclosing_ifs = w47.enclosing_ifs
read_text_resilient = w47.read_text_resilient


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------------------
# Generic lexical / privacy / env-flag / dispatch helpers.
# ---------------------------------------------------------------------------

WIN_COLON_RE = re.compile(r"[A-Za-z]:[\\/]")
ABS_COLON_RE = re.compile(r"(?:^|[\s`(=,\"'])/[^\s,|)`\"']*:[^\s,|)`\"']*", flags=re.M)


def _active_include_lines(text: str, defined: set[str]) -> list[str]:
    """Return active `#include` lines under `defined` macros (preprocess_active blanks all directives)."""
    code = strip_cpp_comments(text)
    lines = code.splitlines()
    out: list[str] = []
    stack: list[list[bool]] = []
    cur_active = True
    for raw in lines:
        m = re.match(r"^\s*#\s*([A-Za-z_]+)\s*(.*)$", raw)
        directive = m.group(1) if m else None
        arg = m.group(2) if m else ""
        if directive == "if":
            cond = w46._eval_pp_expr(arg, defined)
            stack.append([cur_active, cond, cur_active and cond])
            cur_active = stack[-1][2]
        elif directive in ("ifdef", "ifndef"):
            cond = (arg.strip() in defined) if directive == "ifdef" else (arg.strip() not in defined)
            stack.append([cur_active, cond, cur_active and cond])
            cur_active = stack[-1][2]
        elif directive == "elif":
            if stack:
                top = stack[-1]
                cond = w46._eval_pp_expr(arg, defined) and not top[1]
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
        elif directive == "include" and cur_active:
            out.append(raw.strip())
    return out


def privacy_errors(text: str, label: str) -> list[str]:
    """Scan comment-stripped text so URL schemes or C++ comments cannot trigger colon-path false positives,
    while the test-file hygiene test also scans raw file text separately."""
    nc = strip_cpp_comments(text)
    errs: list[str] = []
    home_lit = "/" + "home/"
    if home_lit in nc:
        errs.append(f"{label} contains forbidden absolute home path ({home_lit})")
    m_win = WIN_COLON_RE.search(nc)
    if m_win:
        errs.append(f"{label} contains Windows drive colon path near {m_win.group(0)!r}")
    m_abs = ABS_COLON_RE.search(nc)
    if m_abs:
        errs.append(f"{label} contains colon-containing absolute path {m_abs.group(0)!r}")
    return errs


def _paren_close(code: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(code)):
        if code[i] == "(":
            depth += 1
        elif code[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unbalanced parentheses")


def _outer_functions(text: str) -> list[dict]:
    nc = strip_cpp_comments(text)
    struct_spans = [(s["start"], s["end"]) for s in find_structs(nc)]
    out: list[dict] = []
    for f in iter_functions(nc):
        if any(lo <= f["start"] < hi for lo, hi in struct_spans):
            continue
        out.append(f)
    return out


def _find_env_fns(text: str, env: str) -> list[dict]:
    """Outermost free/namespace functions whose comment-stripped body reads getenv(env)."""
    cands = [f for f in _outer_functions(text)
             if f'getenv("{env}")' in compact_code(f["inner"])]
    # Deduplicate by function name/start and drop nested lambdas (iter_functions already bounds functions).
    seen: set[tuple[int, str]] = set()
    uniq: list[dict] = []
    for f in sorted(cands, key=lambda d: d["start"]):
        key = (f["start"], f["name"])
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq


def _fn_returns_false_under(text: str, fn_name: str, macro: str) -> bool:
    """True iff under macro the function either compiles out completely or returns false without getenv."""
    act = preprocess_active(text, {macro})
    af = find_function(act, fn_name)
    if af is None:
        return True
    ac = compact_code(af["inner"])
    return "returnfalse;" in ac and "getenv(" not in ac and "return true;" not in ac and "returntrue;" not in ac


def _check_env_flag_fn(text: str, env: str, false_macros: tuple[str, ...],
                       label: str) -> tuple[list[str], list[str]]:
    """Verify default-true exact-'0' reader(s) for env and macro guards. Returns (errors, fn_names)."""
    errs: list[str] = []
    fns = _find_env_fns(text, env)
    if not fns:
        return [f"{label}: no function reads std::getenv/getenv(\"{env}\")"], []
    names: list[str] = []
    for f in fns:
        name = f["name"]
        if name not in names:
            names.append(name)
        def_c = compact_code(preprocess_active(text[f["start"]:f["end"]], set()))
        if not default_true_exact_zero_getenv_ok(def_c, env):
            errs.append(f"{label}: {name}() is not default-ON with exact '\"0\"' rollback ({env}): {def_c[:150]}")
        if "return!on;" in def_c or "return !on;" in def_c:
            errs.append(f"{label}: {name}() negates its return value")
        for macro in false_macros:
            if not _fn_returns_false_under(text, name, macro):
                af = find_function(preprocess_active(text, {macro}), name)
                snippet = compact_code(af["inner"])[:120] if af is not None else "<missing>"
                errs.append(f"{label}: {name}() is not disabled cleanly under {macro} "
                            f"(expected false without getenv or compiled out): {snippet}")
    return errs, names


def _cond_mentions_positively(cond_c: str, name: str) -> bool:
    """cond_c is compact (no whitespace). Check name appears NOT negated by `!` and NOT inside `!(...)`."""
    if re.search(r"!\s*\(\s*" + re.escape(name), cond_c):
        return False
    for m in re.finditer(re.escape(name) + r"\(", cond_c):
        before = cond_c[:m.start()]
        if before.endswith("!"):
            continue
        # Check for `!(x && name()` form where `!(...)` wraps the whole condition.
        if not _inside_not_paren(cond_c, m.start()):
            return True
    return False


def _inside_not_paren(cond_c: str, pos: int) -> bool:
    # Scan parens stack up to pos for `!(` enclosing frames.
    stack: list[bool] = []
    for i in range(pos):
        ch = cond_c[i]
        if ch == "(":
            stack.append(i > 0 and cond_c[i - 1] == "!")
        elif ch == ")":
            if stack:
                stack.pop()
    return any(stack)


def _has_early_return_guard(f_body: str, pos_in_f: int, env_fns: list[str]) -> bool:
    """Top-level `if (!fn() || ...) return false;` before pos dominates the launch at pos."""
    nc = strip_cpp_comments(f_body)
    for m in re.finditer(r"\bif\s*\(", nc[:pos_in_f]):
        open_p = nc.index("(", m.start())
        try:
            close_p = _paren_close(nc, open_p)
        except ValueError:
            continue
        if close_p >= pos_in_f:
            continue
        tail = nc[close_p + 1:pos_in_f]
        tm = re.match(r"\s*(\{\s*return\s+false\s*;\s*\}|return\s+false\s*;)", tail)
        if not tm:
            continue
        # Must be at top brace depth of function body (body starts with '{').
        depth = nc[:m.start()].count("{") - nc[:m.start()].count("}")
        if depth != 1:
            continue
        cond_c = compact_code(nc[open_p + 1:close_p])
        for fn_name in env_fns:
            # Condition must have !fn() in a pure negative OR-chain or direct negation (so fn()==false forces return).
            if re.search(r"!(?:[A-Za-z_]\w*::)*" + re.escape(fn_name) + r"\(", cond_c):
                # Reject compound `if (other && !fn())` unless `!fn()` is in an OR chain or sole term.
                # Split top-level by `||` (parens-aware approximation: check no `&&` outside parens).
                if _negation_dominates_cond(cond_c, fn_name):
                    return True
    return False


def _negation_dominates_cond(cond_c: str, fn_name: str) -> bool:
    """True iff disabling fn (fn() == false) forces cond_c true (so early return always fires).

    Exact safe subset: no top-level `&&`, and some top-level `||` clause is literally `!fn()` (or `( !fn() )`).
    """
    if _top_level_op_present(cond_c, "&&"):
        return False
    for clause in _split_top_level(cond_c, "||"):
        c = clause
        while c.startswith("(") and c.endswith(")"):
            try:
                if _paren_close(c, 0) != len(c) - 1:
                    break
            except ValueError:
                break
            c = c[1:-1]
        if re.fullmatch(r"!(?:[A-Za-z_]\w*::)*" + re.escape(fn_name) + r"\(\)", c):
            return True
    return False


def _top_level_op_present(code: str, op: str) -> bool:
    depth = 0
    for i in range(len(code)):
        if code[i] == "(":
            depth += 1
        elif code[i] == ")":
            depth -= 1
        elif depth == 0 and code.startswith(op, i):
            return True
    return False


def _split_top_level(code: str, sep: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    while i < len(code):
        ch = code[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and code.startswith(sep, i):
            parts.append(code[start:i])
            i += len(sep)
            start = i
            continue
        i += 1
    parts.append(code[start:])
    return parts


def _check_non_negated_dispatch(text: str, env_fn_names: list[str], target_re: str,
                                label: str, allow_extra_gate_re: str | None = None,
                                extra_search_texts: tuple[str, ...] = ()) -> list[str]:
    """Check target kernel/launch token is dispatched under non-negated env flag control and flag is not dead.

    Accepts positive enclosing `if (fn())` (or `fn() && ...`), positive ternary `fn() ? ... : ...`,
    top-level early-return `if (!fn() || ...) return false;` before target, or a `bool` template helper whose
    instantiation is positively gated by fn() in a caller. Rejects `if (!fn()) { target }` or dead flag fns.
    """
    errs: list[str] = []
    nc = strip_cpp_comments(text)
    fns = _outer_functions(nc)
    extra_names: set[str] = set()
    callers: list[tuple[dict, int]] = []

    for f in fns:
        body = f["body"]
        for m in re.finditer(target_re, body):
            pos = m.start()
            eifs = enclosing_ifs(body, pos)
            for e in eifs:
                cond_c = e["cond_c"]
                for fn_name in env_fn_names:
                    if re.search(r"!(?:[A-Za-z_]\w*::)*" + re.escape(fn_name) + r"\(", cond_c) and \
                            not _negation_is_early_guard_only(cond_c, fn_name):
                        errs.append(f"{label}: {fn_name}() negated `!{fn_name}()` encloses target dispatch "
                                    f"in {f['name']} (cond={cond_c[:80]})")
                        break
            callers.append((f, pos))

    if not callers:
        errs.append(f"{label}: dispatch target /{target_re}/ never appears inside any non-struct function body")
        return errs

    gated_hits = 0
    ungated_fns: list[str] = []
    for f, pos in callers:
        body = f["body"]
        bc = compact_code(body)
        eifs = enclosing_ifs(body, pos)
        ok = False
        for e in eifs:
            for fn_name in env_fn_names:
                if _cond_mentions_positively(e["cond_c"], fn_name):
                    ok = True
                    break
            if ok:
                break
        # Local alias knob form: `const bool v2 = flag_fn(); if (v2) { submit<V2...>(); }`
        # or `bool ok_v2 = flag_fn()` / template arg `Kernel<..., flag_fn()>` directly in the statement.
        if not ok:
            alias_names: list[str] = []
            for fn_name in env_fn_names:
                for am in re.finditer(r"\bbool\s+([A-Za-z_]\w*)\s*=\s*(?:[A-Za-z_]\w*::)*" +
                                      re.escape(fn_name) + r"\(\)", bc):
                    alias_names.append(am.group(1))
            for e in eifs:
                cond_c = e["cond_c"]
                for an in alias_names:
                    if re.search(r"(?<![!\w])" + re.escape(an) + r"(?![\w(])", cond_c) and \
                            f"!{an}" not in cond_c:
                        ok = True
                        break
                if ok:
                    break
            if not ok:
                # Flag function called non-negated directly inside template args near target in compact body.
                for bm in re.finditer(target_re, bc):
                    stmt_start = max(bc.rfind(";", 0, bm.start()), bc.rfind("{", 0, bm.start())) + 1
                    stmt_end = bc.find(";", bm.end())
                    window = bc[stmt_start:stmt_end if stmt_end != -1 else bm.end() + 160]
                    for fn_name in env_fn_names:
                        if re.search(r"<[^;]*?(?<!!)(?:[A-Za-z_]\w*::)*" + re.escape(fn_name) + r"\(\)",
                                     window) and "<" in window[:window.index(fn_name)]:
                            ok = True
                            break
                    if ok:
                        break
        if not ok and _has_early_return_guard(body, pos, env_fn_names):
            ok = True
        if not ok:
            # Positive ternary gate `fn() ? ... target ... : ...` in compact function body.
            for fn_name in env_fn_names:
                for tm in re.finditer(r"(?<!!)(?:[A-Za-z_]\w*::)*" + re.escape(fn_name) +
                                      r"\(\)\?([^;]*?)\:([^;]*)", bc):
                    if re.search(target_re, tm.group(1)):
                        ok = True
                        break
                if ok:
                    break
        if not ok and allow_extra_gate_re:
            # Template helper parameterized on bool knob; must be instantiated by a gated caller below.
            hdr = nc[max(0, f["start"] - 220):f["start"]]
            if re.search(r"template\s*<[^>]*\bbool\b", hdr) and re.search(allow_extra_gate_re, bc):
                ok = True
                extra_names.add(f["name"])
        if ok:
            gated_hits += 1
        else:
            hdr = nc[max(0, f["start"] - 220):f["start"]]
            if not re.search(r"template\s*<[^>]*\bbool\b", hdr):
                ungated_fns.append(f["name"])

    # Also check calls to template helpers from positively gated free functions.
    if extra_names:
        for g in fns:
            g_body = g["body"]
            for gfn in env_fn_names:
                for call_m in re.finditer(r"\b(" + "|".join(sorted(map(re.escape, extra_names))) + r")\b", g_body):
                    pos = call_m.start()
                    if _has_early_return_guard(g_body, pos, env_fn_names):
                        gated_hits += 1
                    elif any(_cond_mentions_positively(e["cond_c"], gfn) for e in enclosing_ifs(g_body, pos)):
                        gated_hits += 1

    if gated_hits == 0:
        errs.append(f"{label}: no non-negated positive gate ({env_fn_names}) dominates any target dispatch")
    if ungated_fns:
        errs.append(f"{label}: target dispatch in {sorted(set(ungated_fns))} is not gated on {env_fn_names} "
                    "(every direct target instantiation must be flag-gated, not just one)")

    # Flag reader function itself must actually be called somewhere outside its own definition
    # (member methods inside Graph/structs count too, and constructor member initializers count).
    called_outside = False
    for src in (nc,) + tuple(strip_cpp_comments(t) for t in extra_search_texts):
        for g in iter_functions(src):
            for fn_name in env_fn_names:
                if g["name"] == fn_name:
                    continue
                if re.search(r"\b" + re.escape(fn_name) + r"\s*\(", g["body"]):
                    called_outside = True
                    break
            if called_outside:
                break
        if not called_outside:
            for fn_name in env_fn_names:
                if re.search(r"(\(\s*[^)]*|=[^{;]*)\b" + re.escape(fn_name) + r"\s*\(\s*\)", src):
                    called_outside = True
        if called_outside:
            break
    if not called_outside:
        errs.append(f"{label}: env flag reader {env_fn_names} is never called from any other function (dead flag)")
    return errs


def _negation_is_early_guard_only(cond_c: str, fn_name: str) -> bool:
    # For an enclosing if body containing target, `!fn()` in cond_c is ONLY acceptable if the if body always
    # returns early — in which case target would not be in the body. So never accept !fn() in enclosing conds.
    return False


def _gpp_flag_semantics_errors(text: str, specs: list[tuple[str, str]], false_macros: tuple[str, ...],
                               label: str) -> list[str]:
    """Compile extracted verbatim flag reader functions with host `g++ -std=c++20` and check runtime behavior.

    specs: list of (fn_name, env_name). Only tests macro M at runtime for functions whose extracted verbatim
    body contains the inner `#if` guard (outer-`#if` compiled-out functions were already checked statically).
    """
    errs: list[str] = []
    gpp = shutil.which("g++") or shutil.which("c++")
    if not gpp:
        return [f"{label}: host g++ compiler not found for standalone flag semantics check"]
    nc = strip_cpp_comments(text)
    simple_pool: dict[str, dict] = {}
    for f in _outer_functions(nc):
        if f["params"].strip() != "":
            continue
        ic = compact_code(f["inner"])
        if "getenv(" in ic and ("returnfalse;" in ic or "bool" in text[max(0, f["start"] - 24):f["start"]]):
            simple_pool.setdefault(f["name"], f)

    # Optional helper env_flag(name, default) (e.g. from platform.hpp) may be chained by flag readers.
    extra_helpers: dict[str, str] = {}
    plat_path = ROOT / "arcane" / "include" / "runtime" / "platform.hpp"
    plat_text = plat_path.read_text(encoding="utf-8") if plat_path.is_file() else ""
    if plat_text and "bool env_flag(" in plat_text:
        ef = find_function(plat_text, "env_flag")
        if ef is not None:
            extra_helpers["env_flag"] = "inline bool " + plat_text[ef["start"]:ef["end"]].strip() + "\n"

    snippets: dict[str, str] = {}

    def _extract(name: str) -> None:
        if name in snippets:
            return
        if name not in simple_pool:
            raise ValueError(f"flag helper {name}() not in safe zero-arg getenv pool")
        f = simple_pool[name]
        # Pull zero-arg getenv callees first (e.g. env_enabled() / q6k_env_enabled() chaining).
        inner_compact = compact_code(f["inner"])
        for callee in re.findall(r"\b([A-Za-z_]\w*)\s*\(\s*\)", inner_compact):
            if callee != name and callee in simple_pool:
                _extract(callee)
        snippets[name] = "inline bool " + text[f["start"]:f["end"]].strip() + "\n"

    try:
        for fn_name, _ in specs:
            _extract(fn_name)
    except (ValueError, KeyError) as e:
        return [f"{label}: C++ verbatim flag extraction failed: {e}"]

    ordered_fns: list[str] = []
    for fn_name, _ in specs:
        for dep in snippets:
            if dep not in ordered_fns:
                ordered_fns.append(dep)
    # Emit in dependency-safe order: repeatedly emit functions whose simple_pool callees are all already emitted.
    emitted: list[str] = []
    pending = list(snippets)
    while pending:
        progress = False
        for name in list(pending):
            ic = compact_code(simple_pool[name]["inner"])
            callees = [c for c in re.findall(r"\b([A-Za-z_]\w*)\s*\(\s*\)", ic)
                       if c in simple_pool and c != name]
            if all(c in emitted for c in callees):
                emitted.append(name)
                pending.remove(name)
                progress = True
        if not progress:
            emitted.extend(pending)
            break

    decls = [fn_name for fn_name, _ in specs]
    harness_main = (
        "int main() {\n"
        + "".join(f'    std::printf("{fn_name}=%d\\n", {fn_name}() ? 1 : 0);\n' for fn_name in decls)
        + "    return 0;\n}\n"
    )
    body_src = "".join(snippets[n] for n in emitted)
    if "env_flag(" in body_src and "env_flag" in extra_helpers:
        body_src = extra_helpers["env_flag"] + body_src
    src = "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n" + body_src + harness_main

    n_flags = len(specs)
    all_on = (1,) * n_flags
    all_off = (0,) * n_flags
    normal_cases: list[tuple[dict[str, str], tuple[int, ...]]] = [({}, all_on)]
    for i, (_, env) in enumerate(specs):
        normal_cases.append(({env: "0"}, all_on[:i] + (0,) + all_on[i + 1:]))
        for val in ("00", "0abc", "false", "1"):
            normal_cases.append(({env: val}, all_on))

    # Build macro configs: normal default + B70_SHARED_HOST_ONLY (host-only define should keep default behavior
    # for PF flags whose guards are LPG/FMA, and is expected false for macros in false_macros).
    macro_configs: list[tuple[str, list[str], list[tuple[dict[str, str], tuple[int, ...]]]]] = [
        ("default", [], normal_cases),
    ]
    inner_guarded_by_cfg: dict[str, list[int]] = {}
    for macro in false_macros:
        # A flag is inner-guarded for macro M iff its function survives full-header preprocessing under -DM
        # (i.e. its #if guard is INSIDE the function body, not an outer #if that compiles it out). Static check
        # already verified such functions return false without getenv in full header under M; here we also
        # verify the extracted verbatim function returns 0 at runtime under -DM.
        act_full = preprocess_active(text, {macro})
        inner_guarded: list[int] = []
        for i, (fn_name, _) in enumerate(specs):
            if find_function(act_full, fn_name) is not None:
                inner_guarded.append(i)
        if inner_guarded:
            inner_guarded_by_cfg[macro] = inner_guarded
            exp_placeholder = tuple(0 for _ in range(n_flags))
            macro_cases: list[tuple[dict[str, str], tuple[int, ...]]] = [({}, exp_placeholder)]
            for i in inner_guarded:
                env = specs[i][1]
                for val in ("1", "0", "abc"):
                    macro_cases.append(({env: val}, exp_placeholder))
            macro_configs.append((macro, [f"-D{macro}"], macro_cases))

    extra_envs = set(re.findall(r'getenv\("([^"]+)"\)', src) + re.findall(r'env_flag\("([^"]+)"', src))
    env_names_all = tuple(sorted({env for _, env in specs} | {LL_PF_MASTER_ENV, LL_PF_Q6K_ENV} | extra_envs))
    base_env = {k: v for k, v in os.environ.items() if k not in env_names_all}
    with tempfile.TemporaryDirectory(prefix="w49_flag_gpp_") as td:
        tdp = Path(td)
        src_path = tdp / "flags.cpp"
        src_path.write_text(src, encoding="utf-8")
        for cfg_label, flags, cases in macro_configs:
            exe_path = tdp / f"chk_{cfg_label}"
            cmd = [gpp, "-std=c++20", *flags, str(src_path), "-o", str(exe_path)]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
            except subprocess.TimeoutExpired:
                errs.append(f"{label}: g++ compile timed out under {cfg_label}")
                continue
            if r.returncode != 0:
                errs.append(f"{label}: g++ -std=c++20 compile failed under {cfg_label}: {r.stderr.strip()[:400]}")
                continue
            for extra_env, want in cases:
                env = dict(base_env)
                env.update(extra_env)
                try:
                    rr = subprocess.run([str(exe_path)], capture_output=True, text=True,
                                        timeout=10, env=env)
                except subprocess.TimeoutExpired:
                    errs.append(f"{label}: compiled flag binary timed out under {cfg_label} env={extra_env}")
                    continue
                got_lines = rr.stdout.strip().splitlines()
                got_map: dict[str, int] = {}
                for ln in got_lines:
                    m = re.fullmatch(r"(\w+)=(\d)", ln.strip())
                    if m:
                        got_map[m.group(1)] = int(m.group(2))
                if rr.returncode != 0 or any(fn not in got_map for fn in decls):
                    errs.append(f"{label}: bad compiled binary output under {cfg_label} env={extra_env}: "
                                f"rc={rr.returncode} out={rr.stdout!r} err={rr.stderr.strip()[:160]!r}")
                    continue
                got = tuple(got_map[fn] for fn in decls)
                if cfg_label in inner_guarded_by_cfg:
                    idxs = inner_guarded_by_cfg[cfg_label]
                    got = tuple(got[i] for i in idxs)
                    want = tuple(0 for _ in idxs)
                if got != want:
                    errs.append(f"{label}: C++ runtime flag mismatch under {cfg_label} env={extra_env}: "
                                f"got {got}, want {want}")
    return errs


# ---------------------------------------------------------------------------
# Always-on repository checks (hash pins, grf256, privacy, SLM/barrier ban, HostCacheKey).
# ---------------------------------------------------------------------------

def check_hash_pins(actual_shas: dict[str, str]) -> list[str]:
    errs: list[str] = []
    for name, want in EXPECTED_HASH_PINS.items():
        got = actual_shas.get(name, "MISSING")
        if got != want:
            errs.append(f"{name} SHA-256 mismatch: {got} != pinned pre-W49 baseline {want}")
    return errs


def check_no_grf256_and_privacy(file_map: dict[str, str], require_non_empty: bool = True) -> list[str]:
    errs: list[str] = []
    for name, txt in file_map.items():
        if require_non_empty and not txt.strip():
            errs.append(f"{name} is missing/empty (cannot verify grf256/privacy)")
            continue
        if txt.strip() and not preproc_balanced(txt):
            errs.append(f"{name} preprocessor directives unbalanced")
        if "grf_size<256>" in compact_code(txt):
            errs.append(f"{name} contains forbidden grf_size<256>")
        errs.extend(privacy_errors(txt, name))
    return errs


def check_ll_pf_barrier_free(pf_text: str) -> list[str]:
    errs: list[str] = []
    if not pf_text.strip():
        return ["deepseek41_lossless_pf_fast.hpp empty/missing (barrier-free check required)"]
    pfc = compact_code(pf_text)
    for tok in ("es::barrier", "slm_init", "split_barrier"):
        if tok in pfc:
            errs.append(f"deepseek41_lossless_pf_fast.hpp must stay 100% barrier-free and zero-SLM: found {tok} "
                        "(W48B SLM/split_barrier anti-pattern)")
    return errs


def check_hc_key_unchanged_w49(graph_text: str, hc_text: str) -> list[str]:
    errs: list[str] = list(w48.check_hc_unchanged(graph_text, hc_text))
    if not graph_text.strip():
        return errs
    nc = strip_cpp_comments(graph_text)
    try:
        hc_body = w46.extract_block_text(nc, "HostCacheKey hc_key()")
        hc_c = compact_code(hc_body).lower()
        for env in ALL_W49_ENVS:
            if env.lower() in hc_c or env in hc_body:
                errs.append(f"hc_key() must not reference W49 env flag {env}")
        for marker in ("hc_pf_1pass", "q8p_slm_pf", "w_stream", "wstream", "q5_v2", "q6_v2", "mla_v4_opt"):
            if marker in hc_c:
                errs.append(f"hc_key() references W49 knob {marker} (HostCacheKey must not grow new bits)")
    except AssertionError as e:
        errs.append(f"hc_key() extraction failed: {e}")
    return errs


# ---------------------------------------------------------------------------
# Track A: Balanced 1-pass hc_norm M >= 160 (B70_DSV41_HC_PF_1PASS).
# ---------------------------------------------------------------------------

BASE_HC_STRUCTS = ("Args", "EsimdProps", "SliceKernel", "MixOut", "SliceNormMix")


def track_a_present(hc_text: str, graph_text: str) -> bool:
    nc = strip_cpp_comments(hc_text + "\n" + graph_text)
    return f'"{ENV_A}"' in nc or "hc_pf_1pass" in nc


def check_track_a(hc_text: str, graph_text: str, run_cpp: bool = False) -> list[str]:
    errs: list[str] = []
    if not hc_text.strip():
        return [f"deepseek41_hc_fast.hpp empty/missing ({ENV_A} required)"]
    if not graph_text.strip():
        return [f"deepseek41_graph.hpp empty/missing ({ENV_A} dispatch wiring required)"]
    if not preproc_balanced(hc_text) or not preproc_balanced(graph_text):
        errs.append("Track A header preprocessor directives unbalanced")

    if "grf_size<256>" in compact_code(hc_text):
        errs.append("deepseek41_hc_fast.hpp contains forbidden grf_size<256>")

    # 1. Env flag default-ON exact "0" rollback, false/compiled-out under LPG / SHARED_HOST_ONLY.
    errs_a, names_a = _check_env_flag_fn(hc_text, ENV_A, ("B70_XE_LPG", "B70_SHARED_HOST_ONLY"), "Track A hc_fast")
    errs.extend(errs_a)
    names_g = [n for n in names_a if _find_env_fns(graph_text, ENV_A)]
    if not names_a and _find_env_fns(graph_text, ENV_A):
        errs_g, names_a = _check_env_flag_fn(graph_text, ENV_A, ("B70_XE_LPG", "B70_SHARED_HOST_ONLY"), "Track A graph")
        errs.extend(errs_g)
    elif _find_env_fns(graph_text, ENV_A):
        errs_g, _ = _check_env_flag_fn(graph_text, ENV_A, ("B70_XE_LPG", "B70_SHARED_HOST_ONLY"), "Track A graph")
        errs.extend(errs_g)

    # 2. Existing 13..159 and i8_rows_win behavior preserved.
    hcc = compact_code(hc_text)
    if not re.search(r"\bkMaxM\s*=\s*159\b", hcc):
        errs.append("Track A must keep existing kMaxM = 159 untouched for the 13..159 path")
    i8w = find_function(hc_text, "i8_rows_win")
    if i8w is None or "M<=128" not in compact_code(i8w["inner"]):
        errs.append("Track A must preserve i8_rows_win(M) M <= 128 guard")

    # 3. New 1-pass kernel struct with grf128 and referenced from a function body.
    structs = find_structs(hc_text)
    new_kernels = [s for s in structs if s["name"] not in BASE_HC_STRUCTS and
                   ("Kernel" in s["name"] or "Pf" in s["name"] or "OnePass" in s["name"] or "1Pass" in s["name"])]
    # Also accept any new struct with grf_size<128> that is not baseline.
    if not new_kernels:
        new_kernels = [s for s in structs if s["name"] not in BASE_HC_STRUCTS]
    all_fns = _outer_functions(hc_text)
    valid_kernel_names: list[str] = []
    esimd_props_ok = any(
        s["name"] == "EsimdProps" and "grf_size<128>" in compact_code(s["inner"]) and
        "grf_size<256>" not in compact_code(s["inner"])
        for s in structs
    )
    hc_nc = strip_cpp_comments(hc_text)
    for ks in new_kernels:
        ksc = compact_code(ks["inner"])
        inherits_esimd_props = esimd_props_ok and bool(
            re.search(rf"\bstruct\s+{re.escape(ks['name'])}\s*:\s*[^{{]*\bEsimdProps\b", hc_nc))
        if "grf_size<128>" in ksc or "grf128()" in ksc or "grf128" in ksc or inherits_esimd_props:
            valid_kernel_names.append(ks["name"])
    if not valid_kernel_names:
        errs.append("Track A: no new grf128/grf_size<128> 1-pass kernel struct found in deepseek41_hc_fast.hpp")

    # 4. New M >= 160 entry/try function in hc_fast (160 lower bound + scratch bound, no M<=159-only cap).
    entry_fns = [f for f in all_fns
                 if ("160" in f["inner"] and ("scratch" in f["inner"].lower() or "pf_scratch_floats" in f["inner"])
                     and ("try_" in f["name"] or "1pass" in f["name"].lower() or "pf_" in f["name"]))]
    if not entry_fns:
        errs.append("Track A: no M >= 160 (with scratch bound) 1-pass entry/try function found in hc_fast")

    # 5. Graph wiring: hc_pf_1pass_ flag member positively used in dispatch gating; base fallback preserved.
    gnc = strip_cpp_comments(graph_text)
    if "hc_pf_1pass_" not in gnc:
        errs.append("deepseek41_graph.hpp missing hc_pf_1pass_ member gate")
    else:
        gc = compact_code(graph_text)
        pos_gate = bool(re.search(r"if\([^;{}]{0,120}(?<!!)\bhc_pf_1pass_", gc) or
                        re.search(r"return[^;{}]{0,160}(?<!!)\bhc_pf_1pass_", gc))
        if not pos_gate:
            errs.append("deepseek41_graph.hpp hc_pf_1pass_ is not used as a positive (non-negated) dispatch gate")
        if re.search(r"if\(!hc_pf_1pass_[^)]*\)\{[^}]*dsv41_hc_fast::", gc):
            errs.append("deepseek41_graph.hpp dispatches dsv41_hc_fast path under negated !hc_pf_1pass_")

    # 6. Non-negated flag-gated dispatch of the new 1-pass kernel / entry function, and fallback preserved.
    kernel_targets = [r"\b" + re.escape(kn) + r"\b" for kn in valid_kernel_names]
    entry_names = [f["name"] for f in entry_fns]
    all_hc_fns = iter_functions(strip_cpp_comments(hc_text))
    for kn in valid_kernel_names:
        if not any(re.search(r"\b" + re.escape(kn) + r"\b", f["body"]) for f in all_hc_fns):
            errs.append(f"Track A kernel {kn} is never referenced/launched from any function body")

    graph_pred_fns = {
        gf["name"] for gf in iter_functions(gnc)
        if re.search(r"return[^;{}]*(?<!!)hc_pf_1pass_\s*&&", compact_code(gf["body"]))
        and "!hc_pf_1pass_" not in compact_code(gf["body"])
    }
    graph_1pass_gated = False
    for f in iter_functions(gnc):
        fb = f["body"]
        for en in entry_names:
            for m in re.finditer(r"\b" + re.escape(en) + r"\s*\(", fb):
                # Ignore the function's own signature at offset 0 of its body.
                if m.start() <= 2:
                    continue
                if any(("hc_pf_1pass_" in e["cond_c"] and "!hc_pf_1pass_" not in e["cond_c"]) or
                       any(re.search(rf"(?<!!)\b{re.escape(pn)}\s*\(", e["cond_c"]) for pn in graph_pred_fns)
                       for e in enclosing_ifs(fb, m.start())) or (
                        re.search(r"(?<!!)hc_pf_1pass_\s*&&", compact_code(fb))):
                    graph_1pass_gated = True

    if kernel_targets:
        hc_errs = _check_non_negated_dispatch(
            hc_text, names_a or ["hc_pf_1pass_enabled"], "|".join(kernel_targets),
            "Track A hc_fast 1-pass kernel dispatch", extra_search_texts=(graph_text,)) if names_a else []
        if names_a and hc_errs and not graph_1pass_gated:
            errs.extend(hc_errs)
        elif names_a and hc_errs and graph_1pass_gated:
            # Graph gates entry fn; only reject inverted `!flag` dispatch or dead flag inside hc_fast.
            errs.extend([e for e in hc_errs if "non-negated" not in e and ("negated" in e or "dead flag" in e)])

    # Also tighten Track A: every new kernel struct must have grf_size<128> (no un-overridden EsimdProps bypass)
    # and PfRowKernel must keep denorm_allow (Astra W49 P0).
    hc_bmg = preprocess_active(hc_text, set())
    for ks in new_kernels:
        kname = ks["name"]
        ksc = compact_code(ks["inner"])
        has_own_get = bool(re.search(r"\bget\s*\(", strip_cpp_comments(ks["inner"])))
        inherits_ok = esimd_props_ok and not has_own_get and bool(
            re.search(rf"\bstruct\s+{re.escape(kname)}\s*:\s*(?:public\s+)?EsimdProps\b", hc_bmg))
        if not ("grf_size<128>" in ksc or "grf128()" in ksc or inherits_ok):
            errs.append(f"Track A kernel {kname} missing grf_size<128> (or public EsimdProps without get() override)")
    pf_row = next((s for s in structs if s["name"] == "PfRowKernel"), None)
    if pf_row is not None and "denorm_allow" not in strip_cpp_comments(pf_row["inner"]):
        errs.append("Track A PfRowKernel missing fp_mode::denorm_allow (required for subnormal 0-ULP parity)")
    # Flag reader must be called from hc_fast or graph member initializer (specifically hc_pf_1pass_).
    if names_a:
        called_any = False
        for src in (strip_cpp_comments(hc_text), gnc):
            for g in iter_functions(src):
                if g["name"] in names_a:
                    continue
                if any(re.search(r"\b" + re.escape(n) + r"\s*\(", g["body"]) for n in names_a):
                    called_any = True
            if not called_any and src is gnc:
                if any(re.search(rf"\bhc_pf_1pass_\s*=\s*(?:[a-zA-Z0-9_]+::)*{re.escape(n)}\s*\(\s*\)", gnc)
                       for n in names_a):
                    called_any = True
            elif not called_any and any(len(re.findall(r"\b" + re.escape(n) + r"\s*\(", src)) > 1 for n in names_a):
                called_any = True
        if not called_any:
            errs.append(f"Track A env flag reader {names_a} is never called from any other function (dead flag)")

    if "try_combine_norm_mix" not in hc_text and "try_norm_mix" not in hc_text:
        errs.append("V1 hc_fast try_combine_norm_mix/try_norm_mix fallback missing")
    if "try_combine_norm_mix" not in graph_text and "PostCombineCollapseRmsNorm" not in graph_text:
        errs.append("W48 Balanced hc_norm fallback path missing in graph")

    if run_cpp and names_a:
        errs.extend(_gpp_flag_semantics_errors(hc_text, [(n, ENV_A) for n in names_a],
                                               ("B70_XE_LPG", "B70_SHARED_HOST_ONLY"), "Track A"))
    return errs


# ---------------------------------------------------------------------------
# B1: Q8_0_P SLM-staged XMX in deepseek41_prefill_fast.hpp (B70_DSV41_Q8P_SLM_PF).
# ---------------------------------------------------------------------------

def b1_present(text: str) -> bool:
    return f'"{ENV_B1}"' in strip_cpp_comments(text)


def check_b1(text: str, run_cpp: bool = False) -> list[str]:
    errs: list[str] = []
    if not text.strip():
        return [f"deepseek41_prefill_fast.hpp empty/missing ({ENV_B1} required)"]
    if not preproc_balanced(text):
        errs.append("deepseek41_prefill_fast.hpp preprocessor directives unbalanced")
    if "grf_size<256>" in compact_code(text):
        errs.append("deepseek41_prefill_fast.hpp contains forbidden grf_size<256>")

    # Include guard semantics: qwen4_q8p_prefill_fast.hpp included by default, NOT under SHARED_HOST_ONLY or XE_LPG.
    inc_tok = '"qwen4_q8p_prefill_fast.hpp"'
    if inc_tok not in text:
        errs.append('deepseek41_prefill_fast.hpp missing #include "qwen4_q8p_prefill_fast.hpp"')
    else:
        inc_lines = [ln for ln in text.splitlines() if "qwen4_q8p_prefill_fast.hpp" in ln and "#include" in ln]
        if not inc_lines:
            errs.append("qwen4_q8p_prefill_fast.hpp #include directive not found")
        if any(inc_tok in ln or '"qwen4_q8p_prefill_fast.hpp"' in ln
               for ln in _active_include_lines(text, {"B70_SHARED_HOST_ONLY"})):
            errs.append("qwen4_q8p_prefill_fast.hpp include is not guarded out under B70_SHARED_HOST_ONLY")
        if any(inc_tok in ln or '"qwen4_q8p_prefill_fast.hpp"' in ln
               for ln in _active_include_lines(text, {"B70_XE_LPG"})):
            errs.append("qwen4_q8p_prefill_fast.hpp include is not guarded out under B70_XE_LPG")

    eerrs, names = _check_env_flag_fn(text, ENV_B1, ("B70_XE_LPG", "B70_SHARED_HOST_ONLY"), "B1")
    errs.extend(eerrs)

    fn = find_function(text, "launch_dsv41_q8p_fp16_prepacked")
    if fn is None:
        errs.append("launch_dsv41_q8p_fp16_prepacked() not found")
    else:
        body = fn["body"]
        bc = compact_code(body)
        if "launch_f16(" not in bc:
            errs.append("launch_dsv41_q8p_fp16_prepacked() does not call qwen4_q8p::launch_f16")
        if "try_launch_esimd_xmx_q8p_fp16" not in body and "EsimdXmxQ8PFp16Kernel" not in body:
            errs.append("launch_dsv41_q8p_fp16_prepacked() lost its W48 EsimdXmx Q8P fallback path")
        if "aligned(" not in bc and "aligned<" not in bc:
            errs.append("B1 SLM dispatch missing alignment check (qwen4_q8p::aligned)")
        if "valid_q8p_gemm(" not in bc:
            errs.append("launch_dsv41_q8p_fp16_prepacked() missing valid_q8p_gemm() guard")
        if "shape_ok(" not in bc:
            errs.append("launch_dsv41_q8p_fp16_prepacked() missing qwen4_q8p::shape_ok() guard")
        if "prof_emit(" not in bc or "prof_emit(qwen4_q8p::launch_f16" not in bc:
            errs.append("launch_dsv41_q8p_fp16_prepacked() missing prof_emit() around launch_f16")
        if names:
            errs.extend(_check_non_negated_dispatch(text, names, r"launch_f16\s*\(", "B1 launch_f16 dispatch",
                                                   extra_search_texts=(text,)))
    if run_cpp and names:
        errs.extend(_gpp_flag_semantics_errors(text, [(n, ENV_B1) for n in names],
                                               ("B70_XE_LPG", "B70_SHARED_HOST_ONLY", "B70_NO_FMA", "INK_NO_FMA"), "B1"))
    return errs


# ---------------------------------------------------------------------------
# B2: Barrier-free Lossless LL PF W_STREAM / Q5_V2 / Q6_V2.
# ---------------------------------------------------------------------------

B2_MASTER_GUARDS = ("B70_XE_LPG", "B70_NO_FMA", "INK_NO_FMA")


def _b2_common(pf_text: str) -> list[str]:
    errs: list[str] = []
    if not pf_text.strip():
        return ["deepseek41_lossless_pf_fast.hpp empty/missing (B2 required)"]
    if not preproc_balanced(pf_text):
        errs.append("deepseek41_lossless_pf_fast.hpp preprocessor directives unbalanced")
    if "grf_size<256>" in compact_code(pf_text):
        errs.append("deepseek41_lossless_pf_fast.hpp contains forbidden grf_size<256>")
    errs.extend(check_ll_pf_barrier_free(pf_text))
    for fn_name in ("env_enabled", "q6k_env_enabled"):
        if find_function(pf_text, fn_name) is None:
            errs.append(f"B2 master helper {fn_name}() missing (rollback chain broken)")
    me, _ = _check_env_flag_fn(pf_text, LL_PF_MASTER_ENV, B2_MASTER_GUARDS, "B2 master LL_PF_FAST")
    errs.extend(me)
    for v1_name in ("LlPfFastQ8Kernel", "LlPfFastQ5Kernel", "LlPfFastQ6Kernel"):
        if not any(s["name"] == v1_name for s in find_structs(pf_text)):
            errs.append(f"V1 {v1_name} struct missing (rollback target gone)")
        else:
            # V1 kernel still instantiated in at least one try_ function body.
            fns = _outer_functions(pf_text)
            if not any(v1_name in f["body"] for f in fns):
                errs.append(f"V1 {v1_name} no longer referenced from any try/launch function body")
    return errs


def _check_v2_kernel(pf_text: str, struct_name: str, label: str) -> list[str]:
    errs: list[str] = []
    ks = next((s for s in find_structs(pf_text) if s["name"] == struct_name), None)
    if ks is None:
        # Template alias form: `using LlPfFastQ6V2Kernel = LlPfFastQ6Kernel<..., true>;`
        am = re.search(r"\busing\s+" + re.escape(struct_name) + r"\s*=\s*([^;]+);", strip_cpp_comments(pf_text))
        if am is None:
            errs.append(f"{label}: {struct_name} struct or using-alias not found")
            return errs
        alias_rhs = am.group(1)
        base_m = re.search(r"\b(LlPfFast\w+Kernel)\b", alias_rhs)
        base_name = base_m.group(1) if base_m else ""
        base_ks = next((s for s in find_structs(pf_text) if s["name"] == base_name), None)
        if base_ks is None:
            errs.append(f"{label}: alias target struct {base_name!r} not found")
            return errs
        base_c = compact_code(base_ks["inner"])
        if "grf_size<128>" not in base_c and "grf128" not in base_c:
            errs.append(f"{label}: alias target {base_name} missing grf_size<128>")
        if struct_name == "LlPfFastQ6V2Kernel" and not re.search(r",\s*true\s*>", alias_rhs):
            errs.append(f"{label}: {struct_name} alias must instantiate {base_name}<..., true>")
        for macro in ("B70_SHARED_HOST_ONLY", "B70_XE_LPG"):
            if struct_name in preprocess_active(pf_text, {macro}):
                errs.append(f"{label}: {struct_name} alias is not guarded out under {macro}")
            if base_name in preprocess_active(pf_text, {macro}):
                errs.append(f"{label}: underlying struct {base_name} is not guarded out under {macro}")
        return errs
    ksc = compact_code(ks["inner"])
    if "grf_size<128>" not in ksc and "grf128" not in ksc:
        # Also allow inheriting grf properties from a base struct in header declaration line.
        hdr_c = compact_code(ks["body"][:ks["body"].index("{") + 1])
        if "grf_size<128>" not in hdr_c and "Kernel" not in hdr_c:
            errs.append(f"{label}: {struct_name} missing grf_size<128> / grf128()")
    if "grf_size<256>" in ksc:
        errs.append(f"{label}: {struct_name} contains forbidden grf_size<256>")
    if "barrier" in ksc or "slm_init" in ksc:
        errs.append(f"{label}: {struct_name} must be barrier-free and zero-SLM")
    for macro in ("B70_SHARED_HOST_ONLY", "B70_XE_LPG"):
        if struct_name in preprocess_active(pf_text, {macro}):
            errs.append(f"{label}: {struct_name} kernel struct is not guarded out under {macro}")
    return errs


def b2_wstream_present(pf_text: str) -> bool:
    return f'"{ENV_B2_WSTREAM}"' in strip_cpp_comments(pf_text)


def check_b2_wstream(pf_text: str, run_cpp: bool = False) -> list[str]:
    errs = _b2_common(pf_text)
    if not pf_text.strip():
        return errs
    pfc = compact_code(pf_text)
    eerrs, names = _check_env_flag_fn(pf_text, ENV_B2_WSTREAM, B2_MASTER_GUARDS, "B2 W_STREAM")
    errs.extend(eerrs)

    if "cache_hint::streaming" not in pfc:
        errs.append("B2 W_STREAM missing streaming cache hint (cache_hint::streaming)")
    if "cache_hint::cached" not in pfc:
        errs.append("B2 W_STREAM must keep cached hints present for activations / L2")
    if "WSTREAM" not in pfc and not re.search(r"template\s*<[^>]*\bbool\s+\w*[Ww][Ss]tream", strip_cpp_comments(pf_text)):
        errs.append("B2 W_STREAM missing template bool WSTREAM (or bool wstream) A/B knob")

    # Streaming weight loads must sit behind WSTREAM knob and be selected non-negated by flag function (not dead).
    target_re = r"cache_hint::streaming"
    if names and "cache_hint::streaming" in pfc:
        errs.extend(_check_wstream_dispatch(pf_text, names))
    if run_cpp and names:
        errs.extend(_gpp_flag_semantics_errors(pf_text, [(n, ENV_B2_WSTREAM) for n in names],
                                               B2_MASTER_GUARDS, "B2 W_STREAM"))
    return errs


def _bool_alias_vars(bc: str, names: list[str]) -> set[str]:
    """`bc` is compact (whitespace-free) code; extract local variable names assigned from a flag fn."""
    out: set[str] = set()
    for n in names:
        for am in re.finditer(r"([A-Za-z_]\w*)=(?:[A-Za-z_]\w*::)*" + re.escape(n) + r"\(\)", bc):
            tok = am.group(1)
            for pfx in ("constbool", "bool", "const"):
                if tok.startswith(pfx) and len(tok) > len(pfx):
                    tok = tok[len(pfx):]
                    break
            if tok and tok[0].isalpha() and tok not in ("return",):
                out.add(tok)
    return out


def _call_positively_gated(f_body: str, pos: int, fn_names: list[str], aliases: set[str]) -> bool:
    for e in enclosing_ifs(f_body, pos):
        cond_c = e["cond_c"]
        if any(_cond_mentions_positively(cond_c, n) for n in fn_names):
            return True
        for an in aliases:
            if re.search(r"(?<![!\w])" + re.escape(an) + r"(?![\w])", cond_c) and \
                    not re.search(r"!" + re.escape(an) + r"(?![\w])", cond_c):
                return True
    if _has_early_return_guard(f_body, pos, fn_names):
        return True
    bc = compact_code(f_body)
    for n in fn_names:
        for tm in re.finditer(r"(?<!!)(?:[A-Za-z_]\w*::)*" + re.escape(n) + r"\(\)\?([^;]*?)\:([^;]*)", bc):
            if re.search(r"\btrue\b", tm.group(1)):
                return True
    for an in aliases:
        for tm in re.finditer(r"(?<![!\w])" + re.escape(an) + r"\?([^;]*?)\:([^;]*)", bc):
            if re.search(r"\btrue\b", tm.group(1)):
                return True
    return False


def _check_wstream_dispatch(pf_text: str, names: list[str]) -> list[str]:
    """Ensure WSTREAM flag is called positively and every WSTREAM=true instantiation is flag-gated."""
    errs: list[str] = []
    nc = strip_cpp_comments(pf_text)
    fns = _outer_functions(nc)

    for f in fns:
        body = f["body"]
        for m in re.finditer(r"cache_hint::streaming|streaming", body):
            for e in enclosing_ifs(body, m.start()):
                for n in names:
                    if re.search(r"!" + r"(?:[A-Za-z_]\w*::)*" + re.escape(n) + r"\(", e["cond_c"]):
                        errs.append(f"B2 W_STREAM streaming hint gated under negated !{n}() in {f['name']}")

    # Dead-flag check: flag reader must be called outside its own definition(s).
    positive_call = False
    for f in iter_functions(nc):
        if f["name"] in names:
            continue
        bc = compact_code(f["body"])
        for n in names:
            if _cond_mentions_positively(bc, n) or _has_early_return_guard(f["body"], len(f["body"]) - 1, names):
                positive_call = True
    if not positive_call:
        errs.append("B2 W_STREAM flag reader is never used in a non-negated positive selection (dead/inverted flag)")

    # In both `submit` overloads (`<Kernel, FAM, C, WSTREAM>` and `<Kernel, FAM, C, WSTREAM, V2>`),
    # WSTREAM is template argument index 3 (0-based: 0=Kernel, 1=FAM, 2=C, 3=WSTREAM).
    ws_idx: int | None = 3

    ws_true_sites = 0
    for f in fns:
        body = f["body"]
        bc = compact_code(body)
        aliases = _bool_alias_vars(bc, names)
        for m in re.finditer(r"\bsubmit\s*<", body):
            if ws_idx is None:
                break
            open_lt = m.end() - 1
            depth = 0
            close_gt = -1
            for i in range(open_lt, len(body)):
                if body[i] == "<":
                    depth += 1
                elif body[i] == ">":
                    depth -= 1
                    if depth == 0:
                        close_gt = i
                        break
            if close_gt == -1:
                continue
            targs_c = compact_code(body[open_lt + 1:close_gt])
            args = _split_template_args(targs_c)
            if ws_idx >= len(args):
                continue
            ws_arg = args[ws_idx]
            is_ws_on = (ws_arg == "true") or (ws_arg in aliases)
            if not is_ws_on:
                continue
            ws_true_sites += 1
            if not _call_positively_gated(body, m.start(), names, aliases):
                errs.append(f"B2 W_STREAM WSTREAM=true instantiation submit<{targs_c}> in {f['name']} is "
                            f"NOT positively gated on {names} (must be unreachable when {names} flag is 0)")
        # Also handle non-submit helper instantiations like load_weights<true,...> in fixture/alternative forms:
        if ws_true_sites == 0 and ws_idx is None:
            for m in re.finditer(r"\b(?:load_weights\w*|submit_w\w*)\s*<\s*true\b", body):
                if _call_positively_gated(body, m.start(), names, aliases):
                    ws_true_sites += 1
    return errs


def b2_q5_present(pf_text: str) -> bool:
    nc = strip_cpp_comments(pf_text)
    return f'"{ENV_B2_Q5}"' in nc or "LlPfFastQ5V2Kernel" in nc


def check_b2_q5(pf_text: str, run_cpp: bool = False) -> list[str]:
    errs = _b2_common(pf_text)
    if not pf_text.strip():
        return errs
    errs.extend(_check_v2_kernel(pf_text, "LlPfFastQ5V2Kernel", "B2 Q5"))
    eerrs, names = _check_env_flag_fn(pf_text, ENV_B2_Q5, B2_MASTER_GUARDS, "B2 Q5_V2")
    errs.extend(eerrs)
    if names:
        errs.extend(_check_non_negated_dispatch(
            pf_text, names, r"\bLlPfFastQ5V2Kernel\b", "B2 Q5_V2 dispatch"))
    if run_cpp and names:
        errs.extend(_gpp_flag_semantics_errors(pf_text, [(n, ENV_B2_Q5) for n in names],
                                               B2_MASTER_GUARDS, "B2 Q5_V2"))
    return errs


def _split_template_args(s: str) -> list[str]:
    args: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(s[start:i].strip())
            start = i + 1
    tail = s[start:].strip()
    if tail:
        args.append(tail)
    return args


def _check_q6_v2_dispatch(pf_text: str, names: list[str]) -> list[str]:
    """Check non-negated Q6 V2 dispatch across both direct `LlPfFastQ6V2Kernel` and
    template-bool `submit_q6<..., V2=true>` / `LlPfFastQ6Kernel<..., V2=true>` styles."""
    direct_errs = _check_non_negated_dispatch(
        pf_text, names, r"\bLlPfFastQ6V2Kernel\b", "B2 Q6_V2 dispatch")
    if not direct_errs:
        return []
    # Try template-bool V2 instantiation style (submit_q6<FAM,C,WS,V2> or LlPfFastQ6Kernel<FAM,C,WS,V2>).
    nc = strip_cpp_comments(pf_text)
    fns = [f for f in _outer_functions(nc)]
    v2_hits: list[tuple[dict, int, str]] = []
    fallback_v1_in_try = False
    for f in fns:
        body = f["body"]
        is_try_q6 = f["name"].startswith("try_q6")
        for m in re.finditer(r"\b(submit_q6|submit|LlPfFastQ6Kernel)\s*<", body):
            fn_tok = m.group(1)
            open_lt = m.end() - 1
            # Find matching '>' accounting for nested template '<...>'.
            depth = 0
            close_gt = -1
            for i in range(open_lt, len(body)):
                if body[i] == "<":
                    depth += 1
                elif body[i] == ">":
                    depth -= 1
                    if depth == 0:
                        close_gt = i
                        break
            if close_gt == -1:
                continue
            targs_c = compact_code(body[open_lt + 1:close_gt])
            args = _split_template_args(targs_c)
            v2_on = False
            v2_off = False
            if fn_tok == "submit_q6":
                # Signature: template <int FAM, class C, bool WSTREAM = false, bool V2 = false>
                v2_arg = args[3] if len(args) >= 4 else "false"
                if v2_arg == "true":
                    v2_on = True
                elif v2_arg == "false":
                    v2_off = True
            elif fn_tok == "LlPfFastQ6Kernel":
                # struct signature: template <int FAM, class C, bool WSTREAM = false, bool V2 = false>
                if len(args) >= 4 and args[3] == "true":
                    v2_on = True
                elif len(args) < 4 or args[3] == "false":
                    v2_off = True
            if v2_on:
                v2_hits.append((f, m.start(), fn_tok + "<" + targs_c + ">"))
            elif v2_off and is_try_q6:
                fallback_v1_in_try = True

    # `submit<LlPfFastQ6Kernel, FAM, C, WSTREAM, V2>`: V2 is template argument index 4 when 5 args are given
    # (the 4-arg WSTREAM-only submit overload defaults V2=false).
    submit_v2_idx: int | None = 4

    for f in fns:
        body = f["body"]
        is_try_q6 = f["name"].startswith("try_q6")
        for m in re.finditer(r"\bsubmit\s*<", body):
            open_lt = m.end() - 1
            depth = 0
            close_gt = -1
            for i in range(open_lt, len(body)):
                if body[i] == "<":
                    depth += 1
                elif body[i] == ">":
                    depth -= 1
                    if depth == 0:
                        close_gt = i
                        break
            if close_gt == -1:
                continue
            targs_c = compact_code(body[open_lt + 1:close_gt])
            args = _split_template_args(targs_c)
            if not args:
                continue
            k0 = args[0]
            if "Q6" not in k0:
                continue
            v2_arg = ("true" if "V2" in k0 else
                      (args[submit_v2_idx] if (len(args) >= 5 and submit_v2_idx is not None) else "false"))
            if v2_arg == "true":
                v2_hits.append((f, m.start(), "submit<" + targs_c + ">"))
            elif v2_arg == "false" and is_try_q6:
                fallback_v1_in_try = True

    if not v2_hits:
        # Fall back to original direct-dispatch diagnostics (explains what was missing).
        return direct_errs
    errs: list[str] = []
    all_sites_ok = True
    for f, pos, desc in v2_hits:
        body = f["body"]
        bc = compact_code(body)
        # ONLY variable names actually initialized from the flag fn count as flag aliases (never hardcode 'v2').
        local_aliases = _bool_alias_vars(bc, names)
        site_neg = False
        for e in enclosing_ifs(body, pos):
            cond_c = e["cond_c"]
            for n in names:
                if re.search(r"!(?:[A-Za-z_]\w*::)*" + re.escape(n) + r"\(", cond_c):
                    errs.append(f"B2 Q6_V2 V2=true instantiation {desc} gated under negated !{n}() in {f['name']}")
                    site_neg = True
            for an in local_aliases:
                if re.search(r"!" + re.escape(an) + r"(?![\w])", cond_c):
                    errs.append(f"B2 Q6_V2 V2=true instantiation {desc} gated under negated !{an} in {f['name']}")
                    site_neg = True
        if site_neg or not _call_positively_gated(body, pos, names, local_aliases):
            all_sites_ok = False
            errs.append(f"B2 Q6_V2 V2=true instantiation {desc} in {f['name']} is not positively gated on {names} "
                        "(every V2=true instantiation must be unreachable when Q6_V2 flag is 0)")
    pos_ok = all_sites_ok

    # Dead-flag guard: q6_v2 reader itself must actually be called somewhere outside its definition.
    flag_called = False
    for g in iter_functions(nc):
        if g["name"] in names:
            continue
        if any(re.search(r"\b" + re.escape(n) + r"\s*\(", g["body"]) for n in names):
            flag_called = True
    if not flag_called:
        errs.append("B2 Q6_V2 flag reader is never called outside its definition (dead flag — V2 hardcoded?)")

    if not pos_ok and not errs:
        errs.append("B2 Q6_V2 V2=true template instantiation is never positively gated on q6_v2 flag "
                    "(ungated or dead flag)")
    if not fallback_v1_in_try:
        errs.append("B2 Q6_V2 V2=false / V1 fallback instantiation missing from try_q6k_* functions")
    return errs


def b2_q6_present(pf_text: str) -> bool:
    nc = strip_cpp_comments(pf_text)
    return f'"{ENV_B2_Q6}"' in nc or "LlPfFastQ6V2Kernel" in nc


def check_b2_q6(pf_text: str, run_cpp: bool = False) -> list[str]:
    errs = _b2_common(pf_text)
    if not pf_text.strip():
        return errs
    errs.extend(_check_v2_kernel(pf_text, "LlPfFastQ6V2Kernel", "B2 Q6"))
    eerrs, names = _check_env_flag_fn(pf_text, ENV_B2_Q6, B2_MASTER_GUARDS, "B2 Q6_V2")
    errs.extend(eerrs)
    if names:
        errs.extend(_check_q6_v2_dispatch(pf_text, names))
    if run_cpp and names:
        errs.extend(_gpp_flag_semantics_errors(pf_text, [(n, ENV_B2_Q6) for n in names],
                                               B2_MASTER_GUARDS, "B2 Q6_V2"))
    return errs


# ---------------------------------------------------------------------------
# B3: Lossless MLA V4 opt in xe2_dsv41_lossless_mla_v4.hpp (B70_DSV41_LOSSLESS_MLA_V4_OPT).
# ---------------------------------------------------------------------------

def b3_present(text: str) -> bool:
    nc = strip_cpp_comments(text)
    return f'"{ENV_B3}"' in nc or re.search(r"\bstruct\s+OptKernel\b", nc) is not None


def check_b3(text: str, run_cpp: bool = False) -> list[str]:
    errs: list[str] = []
    if not text.strip():
        return [f"xe2_dsv41_lossless_mla_v4.hpp empty/missing ({ENV_B3} required)"]
    if not preproc_balanced(text):
        errs.append("xe2_dsv41_lossless_mla_v4.hpp preprocessor directives unbalanced")
    nc = strip_cpp_comments(text)
    ncc = compact_code(text)
    if "grf_size<256>" in ncc:
        errs.append("xe2_dsv41_lossless_mla_v4.hpp contains forbidden grf_size<256>")

    for macro in ("B70_SHARED_HOST_ONLY", "B70_XE_LPG", "B70_NO_FMA", "INK_NO_FMA"):
        if macro not in nc:
            errs.append(f"B3 header missing guard macro {macro}")

    eerrs, names = _check_env_flag_fn(text, ENV_B3, B2_MASTER_GUARDS + ("B70_SHARED_HOST_ONLY",), "B3")
    errs.extend(eerrs)

    has_opt_kernel = bool(re.search(r"\bstruct\s+OptKernel\b", nc))
    has_tmpl_kernel = bool(re.search(r"template\s*<[^>]*\bbool\b[^>]*>\s*(?:struct|class)\s+Kernel\b", nc))
    if not (has_opt_kernel or has_tmpl_kernel):
        errs.append("B3 neither OptKernel struct nor templated `template <bool ...> struct Kernel` found")

    if "grf_size<128>" not in ncc and "grf128" not in ncc:
        errs.append("B3 header missing grf_size<128> / grf128()")
    for inv in ("mul_rounded", "denorm_allow", "RopeRowKernel", "try_attend_and_update_window_tiled_v4"):
        if inv not in nc:
            errs.append(f"B3 baseline invariant {inv} missing")

    # Target dispatch token: OptKernel or Kernel<true / templated bool arg from flag.
    if has_opt_kernel:
        target_re = r"\bOptKernel\b"
    else:
        target_re = r"\bKernel\s*<\s*true\b|\bKernel\s*<\s*(?:[A-Za-z_]\w*::)*Opt\b|\bKernel\s*<\s*!\s*(?:[A-Za-z_]\w*::)*"
        # Generic Kernel<...> instantiation in launch function also matched via function-body check below.
        target_re = r"\bKernel\s*<"

    if names:
        if has_opt_kernel:
            errs.extend(_check_non_negated_dispatch(text, names, target_re, "B3 OptKernel dispatch"))
        else:
            # For template Kernel<bool>, Opt selection via `using K = Kernel<true>` or `Kernel<true>` or
            # `bool Opt = flag_fn()` inside try/launch: check flag fn positively gates a branch selecting
            # Kernel<true> (or template arg from flag) while base Kernel remains referenced in launch/submit.
            launch = find_function(text, "launch")
            fns = _outer_functions(text)
            dispatch_fns = [f for f in fns if "Kernel<" in compact_code(f["body"]) or
                            "submit<" in compact_code(f["body"]) or "parallel_for" in compact_code(f["body"])]
            pos_ok = False
            neg_bad = False
            for f in dispatch_fns:
                fb = f["body"]
                bc = compact_code(fb)
                # Template arg directly from flag fn: e.g. submit_t<qwen...> or template<bool Opt> run dispatch.
                for m in re.finditer(r"\bKernel\s*<", fb):
                    for e in enclosing_ifs(fb, m.start()):
                        for n in names:
                            if _cond_mentions_positively(e["cond_c"], n):
                                pos_ok = True
                            if re.search(r"!" + r"(?:[A-Za-z_]\w*::)*" + re.escape(n) + r"\(", e["cond_c"]):
                                neg_bad = True
                for n in names:
                    # Pattern: `if (opt_enabled()) ...` with early return or ternary or template arg `Kernel<opt_enabled()>`:
                    if re.search(r"(?<!!)(?:[A-Za-z_]\w*::)*" + re.escape(n) + r"\(\)", bc):
                        if "?" in bc and (":" in bc):
                            # Ternary Kernel<true> vs Kernel<false>
                            tern = re.search(r"(?<!!)(?:[A-Za-z_]\w*::)*" + re.escape(n) + r"\(\)\?[^;]{0,120}Kernel<true>[^;]{0,80}:\s*(?:\w+::)*Kernel<false>", bc)
                            if tern:
                                pos_ok = True
                        if re.search(r"\bKernel\s*<[^>]*\b" + re.escape(n) + r"\(\)\s*>", bc):
                            # `Kernel<opt_enabled()>` — flag fn directly in template arg, non-negated.
                            pos_ok = True
                        # Early return `if (!opt_enabled()) return false;` inside try_attend... before V4 opt submit.
                        if _has_early_return_guard(fb, len(fb) - 1, names) and "OptKernel" in nc:
                            pos_ok = True
            if neg_bad:
                errs.append("B3 OptKernel/Kernel<true> dispatch enclosed by negated !opt_flag() gate")
            if not pos_ok:
                errs.extend(_check_non_negated_dispatch(text, names, target_re, "B3 Kernel<bool> dispatch"))

    # Base V4 kernel instantiation still present (fallback).
    if has_opt_kernel and not re.search(r"\bKernel\s*(?:\{|<)", compact_code(text).replace("OptKernel", "BaseOpt")):
        if "Kernel{" not in compact_code(text).replace("OptKernel", ""):
            errs.append("B3 base V4 Kernel fallback instantiation missing")
    base_c = compact_code(text).replace("OptKernel", "")
    if not (re.search(r"\bKernel\s*(?:\{|<\s*false\b)", base_c)):
        errs.append("B3 base V4 Kernel (or Kernel<false>) fallback reference missing")

    if run_cpp and names:
        errs.extend(_gpp_flag_semantics_errors(text, [(n, ENV_B3) for n in names],
                                               B2_MASTER_GUARDS, "B3"))
    return errs


# ---------------------------------------------------------------------------
# Clean self-contained fixtures (independent of on-disk Track A/B landing order).
# ---------------------------------------------------------------------------

FIXTURE_HC_A = r"""
#pragma once
#include <cstdlib>
#include <cstdint>
namespace b70::dsv41_hc_fast {
inline constexpr uint32_t kMinM = 13, kMaxM = 159;
constexpr bool i8_rows_win(uint32_t M) { return M >= 17 && M <= 128; }
constexpr size_t pf_scratch_floats(size_t M) { return M * 8 * 32; }

inline bool hc_pf_1pass_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_HC_PF_1PASS");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
#endif
}

struct HcPf1PassKernel {
    static constexpr uint32_t SLM = 0;
    auto get(int) const { return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>}; }
    void run() const { do_work(); }
};

inline bool try_hc_pf_1pass(sycl::queue& q, uint32_t M, float* scratch, size_t scratch_len) {
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
    (void)q; (void)M; (void)scratch; (void)scratch_len;
    return false;
#else
    if (M < 160 || M > 512 || scratch_len < pf_scratch_floats(M)) return false;
    if (hc_pf_1pass_enabled()) {
        q.parallel_for(size_t(M), HcPf1PassKernel{});
        return true;
    }
    return false;
#endif
}

inline bool try_combine_norm_mix(sycl::queue& q, uint32_t M) { q.parallel_for(size_t(M), int(0)); return true; }
}
"""

FIXTURE_GRAPH_A = r"""
#pragma once
struct GraphHc {
    bool hc_pf_1pass_ = true;
    bool balanced_mode_ = true;
    bool try_hc_fast(sycl::queue& q, int M, float* rk_q, size_t max_chunk) {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        if (hc_pf_1pass_ && M >= 160 && M <= 512 && balanced_mode_) {
            if (dsv41_hc_fast::try_hc_pf_1pass(q, uint32_t(M), rk_q, max_chunk * 8192)) return true;
        }
        if (use_hc_fast_small(M)) return dsv41_hc_fast::try_combine_norm_mix(q, uint32_t(M));
        return false;
#endif
    }
    bool use_hc_fast_small(int M) const { return balanced_mode_ && M >= 13 && M <= 159; }
};
"""

FIXTURE_B1 = r"""
#pragma once
#include <cstdlib>
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "qwen4_q8p_prefill_fast.hpp"
#endif

namespace dsv41_prefill {
inline bool q8p_slm_pf_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_Q8P_SLM_PF");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
#endif
}

inline bool launch_dsv41_q8p_fp16_prepacked(sycl::queue& q, const uint8_t* W, const sycl::half* P,
                                           float* Y, int N, int K, int M) {
    if (!q.is_in_order() || !valid_q8p_gemm(W, P, Y, N, K, M, K, N, false)) return false;
    if (q8p_slm_pf_enabled() && qwen4_q8p::shape_ok(N, K, M)
            && qwen4_q8p::aligned(W) && qwen4_q8p::aligned(P) && qwen4_q8p::aligned(Y)) {
        prof_emit(qwen4_q8p::launch_f16(q, W, P, Y, N, K, M));
        return true;
    }
    const int Mpad = ((M + 31) / 32) * 32;
    return try_launch_esimd_xmx_q8p_fp16<GGML_Q8_0_P, 4, 8, false, true>(q, W, P, Y, nullptr, N, K, M, Mpad, false, 1);
}
}
"""


def _ll_pf_fixture_body(extra: str, v2_decl: str, extra_try_fns: str) -> str:
    return r"""
#pragma once
#include <cstdlib>
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
struct LlPfFastQ8Kernel { auto get() { return grf128(); } };
struct LlPfFastQ5Kernel { auto get() { return grf128(); } };
struct LlPfFastQ6Kernel { auto get() { return grf128(); } };
inline auto grf128() { return sycl::ext::intel::experimental::properties{sycl::ext::intel::experimental::grf_size<128>}; }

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
    return on && env_enabled();
#endif
}
""" + v2_decl + "\n" + extra + "\n" + extra_try_fns + "\n#endif\n"


FIXTURE_B2_WSTREAM = _ll_pf_fixture_body(
    r"""
template <bool WSTREAM = false, int FAM = 0, class C = int>
struct Q8WStreamCfg {};
""",
    r"""
template <bool WSTREAM, int FAM, class C>
inline void load_weights() {
    if constexpr (WSTREAM) {
        auto v = es::load<es::cache_hint_L1<es::cache_hint::streaming>, es::cache_hint_L2<es::cache_hint::cached>>(0);
    } else {
        auto v = es::load<es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>>(0);
    }
}
inline bool wstream_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_PF_W_STREAM");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on && env_enabled();
#endif
}
""",
    r"""
inline bool try_q8_multirow(int M) {
    if (!env_enabled() || M <= 8) return false;
    if (wstream_enabled()) { load_weights<true, 0, int>(); }
    else { load_weights<false, 0, int>(); }
    q_dispatch<LlPfFastQ8Kernel>(M);
    return true;
}
inline void run_q5() { q_dispatch<LlPfFastQ5Kernel>(16); }
inline void run_q6() { q_dispatch<LlPfFastQ6Kernel>(16); }
""",
)

FIXTURE_B2_Q5 = _ll_pf_fixture_body(
    "",
    r"""
inline bool q5_v2_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_PF_Q5_V2");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on && env_enabled();
#endif
}
struct LlPfFastQ5V2Kernel {
    auto get() { return grf128(); }
    void operator()() const { auto v = esx::lsc_load_2d<float>(0); }
};
""",
    r"""
inline bool try_q5k_multirow(int M) {
    if (!env_enabled() || M <= 8) return false;
    if (q5_v2_enabled()) submit<LlPfFastQ5V2Kernel>(M);
    else submit<LlPfFastQ5Kernel>(M);
    return true;
}
inline void run_q8() { submit<LlPfFastQ8Kernel>(16); }
inline void run_q6() { submit<LlPfFastQ6Kernel>(16); }
""",
)

FIXTURE_B2_Q6 = _ll_pf_fixture_body(
    "",
    r"""
inline bool q6_v2_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_PF_Q6_V2");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on && env_enabled();
#endif
}
struct LlPfFastQ6V2Kernel {
    auto get() { return grf128(); }
    void operator()() const { auto v = esx::lsc_load_2d<float>(0); }
};
""",
    r"""
inline bool try_q6k_multirow(int M) {
    if (!q6k_env_enabled() || M <= 8) return false;
    if (q6_v2_enabled()) submit<LlPfFastQ6V2Kernel>(M);
    else submit<LlPfFastQ6Kernel>(M);
    return true;
}
inline void run_q8() { submit<LlPfFastQ8Kernel>(16); }
inline void run_q5() { submit<LlPfFastQ5Kernel>(16); }
""",
)

FIXTURE_B3 = r"""
#pragma once
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace b70::dsv41_attn {
namespace detail::mla_v4 {
ESIMD_INLINE V16 mul_rounded(A a, B b) SYCL_ESIMD_FUNCTION { return a * b; }
struct RopeRowKernel { void run() {} };
struct Kernel {
    auto get() const { return sycl::ext::intel::experimental::grf_size<128>; }
    void operator()() const {
        auto p = sycl::ext::intel::experimental::fp_mode::denorm_allow;
        auto r = mul_rounded(a, b);
    }
};
struct OptKernel {
    auto get() const { return sycl::ext::intel::experimental::grf_size<128>; }
    void operator()() const {
        auto p = sycl::ext::intel::experimental::fp_mode::denorm_allow;
        auto r = mul_rounded(a, b);
    }
};
inline bool mla_v4_opt_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LOSSLESS_MLA_V4_OPT");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
#endif
}
inline void launch(sycl::queue& q, int M) {
    q.parallel_for(size_t(M) * 32, RopeRowKernel{});
    if (mla_v4_opt_enabled()) {
        q.parallel_for(size_t(M), OptKernel{});
    } else {
        q.parallel_for(size_t(M), Kernel{});
    }
}
template <bool Opt> void launch_t(sycl::queue& q, int M) { q.parallel_for(size_t(M), Opt ? 1 : 0); }
} // namespace detail::mla_v4
inline bool try_attend_and_update_window_tiled_v4(sycl::queue& q, int M) {
    if (!select_lossless_mla_v4(M)) return false;
    detail::mla_v4::launch(q, M);
    return true;
}
}
#endif
"""


# ---------------------------------------------------------------------------
# Unittests: always-on on-disk gates + fixture/mutation self-tests + on-disk per-track gates.
# ---------------------------------------------------------------------------

REQUIRE_FLAGS = (
    ("--require-track-a", "W49_REQUIRE_TRACK_A", "track-a"),
    ("--require-b1", "W49_REQUIRE_B1", "b1"),
    ("--require-b2-wstream", "W49_REQUIRE_B2_WSTREAM", "b2-wstream"),
    ("--require-b2-q5", "W49_REQUIRE_B2_Q5", "b2-q5"),
    ("--require-b2-q6", "W49_REQUIRE_B2_Q6", "b2-q6"),
    ("--require-b3", "W49_REQUIRE_B3", "b3"),
)


def _is_required(key: str) -> bool:
    env_name = next(e for _, e, k in REQUIRE_FLAGS if k == key)
    return os.environ.get(env_name) == "1"


class DeepSeek41W49CpuTests(unittest.TestCase):
    def _mut(self, text: str, old: str, new: str, count: int = 1) -> str:
        self.assertNotEqual(old, new, f"refusing no-op mutation {old!r}")
        actual = text.count(old)
        self.assertEqual(actual, count, f"mutation anchor count mismatch for {old!r}: got {actual}, want {count}")
        out = text.replace(old, new, count)
        self.assertNotEqual(out, text)
        return out

    def _must_fail(self, label: str, errs: list[str]) -> None:
        self.assertTrue(errs, f"negative mutation {label!r} produced NO errors (tautological/weak check)")

    def _run_on_disk(self, key: str, present: bool, checker, label: str, env: str) -> None:
        strict = _is_required(key)
        if not present and not strict:
            print(f"{label.upper()}_PENDING: {env} not yet on disk; non-strict skip "
                  f"(enforce with --require-{key}).", flush=True)
            return
        errs = checker()
        if not errs:
            print(f"{label.upper()}_ON_DISK PASS: {env} strict contract verified", flush=True)
            return
        if strict:
            self.fail(f"W49 {label} ({env}) violations ({len(errs)}): {errs}")
        print(f"WARNING {label.upper()}_ON_DISK_WARN ({len(errs)} issue(s) in non-required/in-progress track "
              f"{env}; enforce strictly with --require-{key}): {errs}", flush=True)

    # -- Always-on repository checks ----------------------------------------

    def test_always_hash_pins(self) -> None:
        actual = {}
        for name, path in (("xe2_dsv41_lossless_mla_fast.hpp", MLA_FAST_KERNEL_HEADER),
                           ("qwen4_q8p_prefill_fast.hpp", Q8P_KERNEL_HEADER),
                           ("qwen4_hc_prefill_fast.hpp", HC_QWEN4_KERNEL_HEADER)):
            actual[name] = sha256_bytes(path.read_bytes()) if path.is_file() else "MISSING"
        self.assertEqual(check_hash_pins(actual), [])

    def test_always_no_grf256_and_privacy_on_w49_headers(self) -> None:
        fmap = {name: read_text_resilient(path) for name, path in W49_HEADERS}
        self.assertEqual(check_no_grf256_and_privacy(fmap), [])
        # Negative fixtures prove checker sensitivity.
        bad_grf = dict(fmap)
        bad_grf["x.hpp"] = "struct X { int a; }; // note\n auto p = grf_size<256>;\n"
        self._must_fail("grf_size<256> detected", check_no_grf256_and_privacy(bad_grf, require_non_empty=False))
        bad_home = dict(fmap)
        bad_home["x.hpp"] = 'const char* p = "' + "/" + "home/" + 'user/file";'
        self._must_fail("home path detected in header", check_no_grf256_and_privacy(bad_home, require_non_empty=False))
        bad_win = dict(fmap)
        bad_win["x.hpp"] = 'const char* p = "' + "C" + ':\\\\work\\\\x.h";'
        self._must_fail("Windows colon path detected in header", check_no_grf256_and_privacy(bad_win, require_non_empty=False))

    def test_always_ll_pf_barrier_free_on_disk(self) -> None:
        pf = read_text_resilient(LL_PF_HEADER)
        self.assertEqual(check_ll_pf_barrier_free(pf), [])
        for bad in ("es::barrier();", "at::es::slm_init<131072>();", "esx::split_barrier<0>();"):
            self._must_fail(f"forbidden {bad}", check_ll_pf_barrier_free(pf + "\nvoid bad() { " + bad + " }\n"))

    def test_always_hc_key_unchanged(self) -> None:
        graph = read_text_resilient(GRAPH_HEADER)
        hc = read_text_resilient(HOST_CACHE_HEADER)
        self.assertTrue(graph and hc)
        self.assertEqual(check_hc_key_unchanged_w49(graph, hc), [])
        bad_bit26 = self._mut(graph, "k.quality_mode |= (1 << 25);",
                              "k.quality_mode |= (1 << 25);\n        if (balanced_mode_) k.quality_mode |= (1 << 26);")
        self._must_fail("hc_key bit 26 rejected", check_hc_key_unchanged_w49(bad_bit26, hc))
        bad_env = self._mut(graph, "HostCacheKey k = hc_glue::make_key(false);",
                            f'HostCacheKey k = hc_glue::make_key(false); if (std::getenv("{ENV_A}")) k.quality_mode |= 4;')
        self._must_fail("hc_key W49 env flag rejected", check_hc_key_unchanged_w49(bad_env, hc))

    # -- Track A ------------------------------------------------------------

    def test_track_a_fixtures_and_mutations(self) -> None:
        self.assertEqual(check_track_a(FIXTURE_HC_A, FIXTURE_GRAPH_A), [])
        self._must_fail("Track A non-exact '0' prefix rollback", check_track_a(
            self._mut(FIXTURE_HC_A, "return !(s && s[0] == '0' && s[1] == '\\0');", "return !(s && s[0] == '0');"),
            FIXTURE_GRAPH_A))
        self._must_fail("Track A default false", check_track_a(
            self._mut(FIXTURE_HC_A, "return !(s && s[0] == '0' && s[1] == '\\0');", "return s == nullptr;"),
            FIXTURE_GRAPH_A))
        self._must_fail("Track A LPG guard removed", check_track_a(
            self._mut(FIXTURE_HC_A, "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)\n    return false;",
                      "#if defined(B70_SHARED_HOST_ONLY)\n    return false;"), FIXTURE_GRAPH_A))
        self._must_fail("Track A SHARED_HOST_ONLY guard removed", check_track_a(
            self._mut(FIXTURE_HC_A, "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)\n    return false;",
                      "#if defined(B70_XE_LPG)\n    return false;"), FIXTURE_GRAPH_A))
        self._must_fail("Track A grf256 in kernel", check_track_a(
            self._mut(FIXTURE_HC_A, "grf_size<128>", "grf_size<256>"), FIXTURE_GRAPH_A))
        self._must_fail("Track A kMaxM changed", check_track_a(
            self._mut(FIXTURE_HC_A, "kMaxM = 159", "kMaxM = 512"), FIXTURE_GRAPH_A))
        self._must_fail("Track A negated dispatch in hc_fast (graph ungated)", check_track_a(
            self._mut(FIXTURE_HC_A, "    if (hc_pf_1pass_enabled()) {\n        q.parallel_for(size_t(M), HcPf1PassKernel{});",
                      "    if (!hc_pf_1pass_enabled()) {\n        q.parallel_for(size_t(M), HcPf1PassKernel{});"),
            FIXTURE_GRAPH_A.replace("dsv41_hc_fast::try_hc_pf_1pass(q, uint32_t(M), rk_q, max_chunk * 8192)",
                                    "dsv41_hc_fast::try_hc_pf_1pass_disabled(q, uint32_t(M), rk_q)")))
        self._must_fail("Track A dead flag (never called)", check_track_a(
            self._mut(FIXTURE_HC_A, "    if (hc_pf_1pass_enabled()) {", "    if (true) {"),
            FIXTURE_GRAPH_A))
        self._must_fail("Track A graph hc_pf_1pass_ missing", check_track_a(
            FIXTURE_HC_A, FIXTURE_GRAPH_A.replace("hc_pf_1pass_", "hc_other_")))
        self._must_fail("Track A graph negated gate", check_track_a(
            FIXTURE_HC_A, self._mut(FIXTURE_GRAPH_A, "if (hc_pf_1pass_ && M >= 160", "if (!hc_pf_1pass_ && M >= 160")))
        self._must_fail("Track A empty header fails closed", check_track_a("", ""))

    def test_track_a_on_disk(self) -> None:
        hc = read_text_resilient(HC_HEADER)
        graph = read_text_resilient(GRAPH_HEADER)
        self._run_on_disk("track-a", track_a_present(hc, graph),
                          lambda: check_track_a(hc, graph, run_cpp=True), "track_a", ENV_A)

    # -- B1 -----------------------------------------------------------------

    def test_b1_fixtures_and_mutations(self) -> None:
        self.assertEqual(check_b1(FIXTURE_B1), [])
        self._must_fail("B1 include not guarded under SHARED_HOST_ONLY", check_b1(
            self._mut(FIXTURE_B1, '#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)\n#include "qwen4_q8p_prefill_fast.hpp"',
                      '#if !defined(B70_XE_LPG)\n#include "qwen4_q8p_prefill_fast.hpp"')))
        self._must_fail("B1 include not guarded under XE_LPG", check_b1(
            self._mut(FIXTURE_B1, '#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)\n#include "qwen4_q8p_prefill_fast.hpp"',
                      '#if !defined(B70_SHARED_HOST_ONLY)\n#include "qwen4_q8p_prefill_fast.hpp"')))
        self._must_fail("B1 flag non-exact '0'", check_b1(
            self._mut(FIXTURE_B1, "return !(s && s[0] == '0' && s[1] == '\\0');", "return s[0] != '0';")))
        self._must_fail("B1 missing LPG guard in flag fn", check_b1(
            self._mut(FIXTURE_B1, "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY) || defined(B70_NO_FMA) || defined(INK_NO_FMA)\n    return false;\n#else",
                      "#if defined(B70_SHARED_HOST_ONLY)\n    return false;\n#else")))
        self._must_fail("B1 negated dispatch of launch_f16", check_b1(
            self._mut(FIXTURE_B1, "    if (q8p_slm_pf_enabled() && qwen4_q8p::shape_ok(N, K, M)",
                      "    if (!q8p_slm_pf_enabled() && qwen4_q8p::shape_ok(N, K, M)")))
        self._must_fail("B1 ungated launch_f16 (flag unused)", check_b1(
            self._mut(FIXTURE_B1, "    if (q8p_slm_pf_enabled() && qwen4_q8p::shape_ok(N, K, M)",
                      "    if (qwen4_q8p::shape_ok(N, K, M)")))
        self._must_fail("B1 fallback removed", check_b1(
            self._mut(FIXTURE_B1, "try_launch_esimd_xmx_q8p_fp16", "fallback_removed_fn")))
        self._must_fail("B1 empty header fails closed", check_b1(""))

    def test_b1_on_disk(self) -> None:
        txt = read_text_resilient(PREFILL_HEADER)
        self._run_on_disk("b1", b1_present(txt), lambda: check_b1(txt, run_cpp=True), "b1", ENV_B1)

    # -- B2 W_STREAM / Q5 / Q6 ----------------------------------------------

    def test_b2_wstream_fixtures_and_mutations(self) -> None:
        self.assertEqual(check_b2_wstream(FIXTURE_B2_WSTREAM), [])
        self._must_fail("W_STREAM non-exact '0'", check_b2_wstream(
            self._mut(FIXTURE_B2_WSTREAM,
                      'std::getenv("B70_DSV41_LL_PF_W_STREAM");\n        return !(s && s[0] == \'0\' && s[1] == \'\\0\');',
                      'std::getenv("B70_DSV41_LL_PF_W_STREAM");\n        return !(s && s[0] == \'0\');')))
        self._must_fail("W_STREAM missing INK_NO_FMA guard", check_b2_wstream(
            self._mut(FIXTURE_B2_WSTREAM,
                      "#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)\n    return false;\n#else\n    static const bool on = [] {\n        const char* s = std::getenv(\"B70_DSV41_LL_PF_W_STREAM\");",
                      "#if defined(B70_XE_LPG) || defined(B70_NO_FMA)\n    return false;\n#else\n    static const bool on = [] {\n        const char* s = std::getenv(\"B70_DSV41_LL_PF_W_STREAM\");")))
        self._must_fail("W_STREAM es::barrier added", check_b2_wstream(
            FIXTURE_B2_WSTREAM + "\nvoid bad_b() { es::barrier(); }\n"))
        self._must_fail("W_STREAM es::slm_init added", check_b2_wstream(
            FIXTURE_B2_WSTREAM + "\nvoid bad_s() { es::slm_init<1024>(); }\n"))
        self._must_fail("W_STREAM template knob removed", check_b2_wstream(
            FIXTURE_B2_WSTREAM.replace("WSTREAM", "OTHER_KNOB")))
        self._must_fail("W_STREAM flag never used positively", check_b2_wstream(
            self._mut(FIXTURE_B2_WSTREAM, "if (wstream_enabled()) { load_weights<true, 0, int>(); }",
                      "if (true) { load_weights<true, 0, int>(); }")))
        self._must_fail("W_STREAM streaming hint under negated flag", check_b2_wstream(
            self._mut(FIXTURE_B2_WSTREAM, "if (wstream_enabled()) { load_weights<true, 0, int>(); }",
                      "if (!wstream_enabled()) { load_weights<true, 0, int>(); }")))

    def test_b2_wstream_on_disk(self) -> None:
        pf = read_text_resilient(LL_PF_HEADER)
        self._run_on_disk("b2-wstream", b2_wstream_present(pf),
                          lambda: check_b2_wstream(pf, run_cpp=True), "b2_wstream", ENV_B2_WSTREAM)

    def test_b2_q5_fixtures_and_mutations(self) -> None:
        self.assertEqual(check_b2_q5(FIXTURE_B2_Q5), [])
        self._must_fail("Q5_V2 struct missing", check_b2_q5(
            FIXTURE_B2_Q5.replace("LlPfFastQ5V2Kernel", "LlPfFastQ5KernelX")))
        self._must_fail("Q5_V2 struct not guarded under SHARED_HOST_ONLY", check_b2_q5(
            self._mut(FIXTURE_B2_Q5,
                      "#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)\nstruct LlPfFastQ8Kernel",
                      "#if !defined(B70_SHARED_HOST_ONLY)\nstruct LlPfFastQ8Kernel")))
        # Move V2 struct outside outer guard explicitly to test per-struct macro guard.
        v2_block = (
            "struct LlPfFastQ5V2Kernel {\n"
            "    auto get() { return grf128(); }\n"
            "    void operator()() const { auto v = esx::lsc_load_2d<float>(0); }\n"
            "};"
        )
        moved = FIXTURE_B2_Q5.replace(v2_block, "").replace(
            "\n#endif\n", "") + "\n#if !defined(B70_XE_LPG)\n" + v2_block + "\n#endif\n"
        self._must_fail("Q5_V2 unguarded by SHARED_HOST_ONLY", check_b2_q5(moved))
        self._must_fail("Q5_V2 non-exact '0'", check_b2_q5(
            self._mut(FIXTURE_B2_Q5, "return !(s && s[0] == '0' && s[1] == '\\0');\n    }();\n    return on && env_enabled();\n#endif\n}\nstruct LlPfFastQ5V2Kernel",
                      "return s && s[0] != '0';\n    }();\n    return on && env_enabled();\n#endif\n}\nstruct LlPfFastQ5V2Kernel")))
        self._must_fail("Q5_V2 grf256", check_b2_q5(
            self._mut(FIXTURE_B2_Q5, "struct LlPfFastQ5V2Kernel {\n    auto get() { return grf128(); }",
                      "struct LlPfFastQ5V2Kernel {\n    auto get() { return sycl::ext::intel::experimental::grf_size<256>; }")))
        self._must_fail("Q5_V2 negated dispatch", check_b2_q5(
            self._mut(FIXTURE_B2_Q5, "if (q5_v2_enabled()) submit<LlPfFastQ5V2Kernel>(M);",
                      "if (!q5_v2_enabled()) submit<LlPfFastQ5V2Kernel>(M);")))
        self._must_fail("Q5_V2 ungated V2 launch (dead flag)", check_b2_q5(
            self._mut(FIXTURE_B2_Q5, "if (q5_v2_enabled()) submit<LlPfFastQ5V2Kernel>(M);",
                      "submit<LlPfFastQ5V2Kernel>(M);")))
        self._must_fail("Q5_V2 V1 Q5 fallback removed from functions", check_b2_q5(
            self._mut(FIXTURE_B2_Q5, "else submit<LlPfFastQ5Kernel>(M);", "else submit<LlPfFastQ8Kernel>(M);")))

    def test_b2_q5_on_disk(self) -> None:
        pf = read_text_resilient(LL_PF_HEADER)
        self._run_on_disk("b2-q5", b2_q5_present(pf),
                          lambda: check_b2_q5(pf, run_cpp=True), "b2_q5", ENV_B2_Q5)

    def test_b2_q6_fixtures_and_mutations(self) -> None:
        self.assertEqual(check_b2_q6(FIXTURE_B2_Q6), [])
        self._must_fail("Q6_V2 missing NO_FMA guard in fn", check_b2_q6(
            self._mut(FIXTURE_B2_Q6,
                      "#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)\n    return false;\n#else\n    static const bool on = [] {\n        const char* s = std::getenv(\"B70_DSV41_LL_PF_Q6_V2\");",
                      "#if defined(B70_XE_LPG) || defined(INK_NO_FMA)\n    return false;\n#else\n    static const bool on = [] {\n        const char* s = std::getenv(\"B70_DSV41_LL_PF_Q6_V2\");")))
        self._must_fail("Q6_V2 negated dispatch", check_b2_q6(
            self._mut(FIXTURE_B2_Q6, "if (q6_v2_enabled()) submit<LlPfFastQ6V2Kernel>(M);",
                      "if (!q6_v2_enabled()) submit<LlPfFastQ6V2Kernel>(M);")))
        # Early-return guard `if (!q6_v2_enabled()) return false;` before V2 submit is valid non-negated control.
        canonical_er = self._mut(
            FIXTURE_B2_Q6,
            "    if (q6_v2_enabled()) submit<LlPfFastQ6V2Kernel>(M);\n    else submit<LlPfFastQ6Kernel>(M);",
            "    if (!q6_v2_enabled()) return false;\n    submit<LlPfFastQ6V2Kernel>(M);\n    return true;")
        # Ensure V1 Q6 still referenced in another try fn so fallback check passes:
        canonical_er = canonical_er.replace("inline void run_q5()", "inline bool try_q6_fallback(int M) { submit<LlPfFastQ6Kernel>(M); return true; }\ninline void run_q5()")
        self.assertEqual(check_b2_q6(canonical_er), [])

    def test_b2_q6_on_disk(self) -> None:
        pf = read_text_resilient(LL_PF_HEADER)
        self._run_on_disk("b2-q6", b2_q6_present(pf),
                          lambda: check_b2_q6(pf, run_cpp=True), "b2_q6", ENV_B2_Q6)

    # -- B3 -----------------------------------------------------------------

    def test_b3_fixtures_and_mutations(self) -> None:
        self.assertEqual(check_b3(FIXTURE_B3), [])
        self._must_fail("B3 missing INK_NO_FMA macro anywhere", check_b3(
            FIXTURE_B3.replace(" || defined(INK_NO_FMA)", "")))
        self._must_fail("B3 missing NO_FMA false return", check_b3(
            self._mut(FIXTURE_B3, "#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)\n    return false;",
                      "#if defined(B70_XE_LPG) || defined(INK_NO_FMA)\n    return false;")))
        self._must_fail("B3 non-exact '0' prefix", check_b3(
            self._mut(FIXTURE_B3, "return !(s && s[0] == '0' && s[1] == '\\0');", "return !(s && s[0] == '0');")))
        self._must_fail("B3 OptKernel negated gate", check_b3(
            self._mut(FIXTURE_B3, "    if (mla_v4_opt_enabled()) {\n        q.parallel_for(size_t(M), OptKernel{});",
                      "    if (!mla_v4_opt_enabled()) {\n        q.parallel_for(size_t(M), OptKernel{});")))
        self._must_fail("B3 grf256 introduced", check_b3(
            self._mut(FIXTURE_B3, "grf_size<128>", "grf_size<256>", count=2)))
        self._must_fail("B3 mul_rounded removed", check_b3(
            FIXTURE_B3.replace("mul_rounded", "plain_mul")))
        self._must_fail("B3 empty header fails closed", check_b3(""))

    def test_b3_on_disk(self) -> None:
        txt = read_text_resilient(MLA_V4_HEADER)
        self._run_on_disk("b3", b3_present(txt), lambda: check_b3(txt, run_cpp=True), "b3", ENV_B3)

    # -- Host g++ semantics self-tests on clean + broken fixtures ------------

    def test_host_gpp_flag_semantics_fixtures_and_mutants(self) -> None:
        # B1 / Track A / B2 / B3 runtime flag checks via host g++ -std=c++20 (never SYCL/icpx/GPU).
        self.assertEqual(check_b1(FIXTURE_B1, run_cpp=True), [])
        self.assertEqual(check_b2_q5(FIXTURE_B2_Q5, run_cpp=True), [])
        self.assertEqual(check_b2_q6(FIXTURE_B2_Q6, run_cpp=True), [])
        self.assertEqual(check_b2_wstream(FIXTURE_B2_WSTREAM, run_cpp=True), [])
        self.assertEqual(check_b3(FIXTURE_B3, run_cpp=True), [])

        # Mutant that passes static default-true helper? Static helper catches most, so also test g++ helper directly:
        broken_prefix = self._mut(
            FIXTURE_B1,
            "return !(s && s[0] == '0' && s[1] == '\\0');",
            "return strcmp(s, \"0\") != 0 && !(s == nullptr);")
        # strcmp(s, "0") != 0 without `!s ||` first crashes on nullptr -> g++ harness catches non-zero/segfault or
        # static checker catches non-standard pattern. Test static check catches it:
        self._must_fail("prefix mutant rejected", check_b1(broken_prefix))

        # Inverted runtime rollback that still has s[0]!='0'||s[1]!=0 substring? Test runtime harness directly:
        sneaky = self._mut(
            FIXTURE_B1,
            "return !(s && s[0] == '0' && s[1] == '\\0');",
            "const bool is0 = (s && s[0] == '0' && s[1] == '\\0'); return is0 ? false : !(s && s[0] == '0');")
        # Static checker must reject because inner '0' exact pattern is still present — so use g++ harness directly
        # on a function with inner `#if` returning wrong runtime value under macro:
        lpg_true_sneaky = self._mut(
            FIXTURE_B1,
            "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY) || defined(B70_NO_FMA) || defined(INK_NO_FMA)\n    return false;",
            "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY) || defined(B70_NO_FMA) || defined(INK_NO_FMA)\n    if (std::getenv(\"B70_DSV41_Q8P_SLM_PF\")) return false; return true;")
        gpp_errs = _gpp_flag_semantics_errors(
            lpg_true_sneaky, [("q8p_slm_pf_enabled", ENV_B1)],
            ("B70_XE_LPG", "B70_SHARED_HOST_ONLY"), "sneaky LPG mutant")
        self._must_fail("g++ harness catches macro returns true on default env", gpp_errs)

    def test_strict_flags_fail_closed_on_empty(self) -> None:
        self._must_fail("Track A empty", check_track_a("", ""))
        self._must_fail("B1 empty", check_b1(""))
        self._must_fail("B2 wstream empty", check_b2_wstream(""))
        self._must_fail("B2 q5 empty", check_b2_q5(""))
        self._must_fail("B2 q6 empty", check_b2_q6(""))
        self._must_fail("B3 empty", check_b3(""))
        # Missing flag fn on present B2 header fails closed for strict track.
        self._must_fail("B2 q5 on header without Q5_V2 env fails closed",
                        check_b2_q5(FIXTURE_B2_Q5.replace(ENV_B2_Q5, "B70_OTHER_ENV")))

    def test_test_file_self_hygiene(self) -> None:
        txt = Path(__file__).resolve().read_text(encoding="utf-8")
        self.assertNotIn("/" + "home/", txt, "test must not contain absolute home directory paths")
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", txt), "test contains a Windows colon path")
        self.assertIsNone(re.search(r"(?:^|[\s`(=,\"'])/[^\s,|)`\"']*:[^\s,|)`\"']*", txt, flags=re.M),
                          "test contains a colon-containing absolute path")
        ast.parse(txt)
        for fx in (FIXTURE_HC_A, FIXTURE_GRAPH_A, FIXTURE_B1, FIXTURE_B2_WSTREAM, FIXTURE_B2_Q5,
                   FIXTURE_B2_Q6, FIXTURE_B3):
            self.assertTrue(preproc_balanced(fx), "fixture preprocessor directives unbalanced")


def _git_w49_status_note() -> str:
    try:
        r = subprocess.run(["git", "diff", "--name-only", "--", "arcane/src/models", "arcane/include/kernels"],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=15)
        changed = [ln for ln in r.stdout.splitlines() if ln.strip()] if r.returncode == 0 else []
        r2 = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "--", "arcane/src/models"],
                            cwd=str(ROOT), capture_output=True, text=True, timeout=15)
        untracked = [ln for ln in r2.stdout.splitlines() if ln.strip()] if r2.returncode == 0 else []
        return f"git diff modified={changed} untracked={untracked}"
    except Exception as e:
        return f"git status unavailable ({e!r}); reading headers directly from disk"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    has_require_all = "--require-all" in args or os.environ.get("W49_REQUIRE_ALL") == "1"
    while "--require-all" in args:
        args.remove("--require-all")
    if has_require_all:
        os.environ["W49_REQUIRE_ALL"] = "1"
        for _, env, _ in REQUIRE_FLAGS:
            os.environ[env] = "1"

    for flag, env, _ in REQUIRE_FLAGS:
        while flag in args:
            os.environ[env] = "1"
            args.remove(flag)
    skip_missing = False
    while "--skip-missing" in args:
        args.remove("--skip-missing")
        skip_missing = True

    required_keys = [k for _, e, k in REQUIRE_FLAGS if os.environ.get(e) == "1"]
    hc_t = read_text_resilient(HC_HEADER)
    gr_t = read_text_resilient(GRAPH_HEADER)
    pf_t = read_text_resilient(PREFILL_HEADER)
    ll_t = read_text_resilient(LL_PF_HEADER)
    v4_t = read_text_resilient(MLA_V4_HEADER)
    presence = {
        "track-a": track_a_present(hc_t, gr_t),
        "b1": b1_present(pf_t),
        "b2-wstream": b2_wstream_present(ll_t),
        "b2-q5": b2_q5_present(ll_t),
        "b2-q6": b2_q6_present(ll_t),
        "b3": b3_present(v4_t),
    }
    print("W49 git context: " + _git_w49_status_note(), flush=True)
    print(f"W49 CPU mode: required={required_keys or 'none'} "
          f"skip_missing={skip_missing or not required_keys} "
          f"present={ {k: v for k, v in presence.items() if v} }", flush=True)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W49CpuTests)
    if args:
        suite = unittest.defaultTestLoader.loadTestsFromNames(args, None)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(f"W49_CPU_TEST PASS (tests={result.testsRun}, failures=0, errors=0, required={required_keys})", flush=True)
        return 0
    print(f"W49_CPU_TEST FAIL (tests={result.testsRun}, failures={len(result.failures)}, "
          f"errors={len(result.errors)}, required={required_keys})", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
