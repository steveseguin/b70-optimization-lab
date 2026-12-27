#!/usr/bin/env python3
"""Wave-47 CPU contract gates for DeepSeek-V4.1-Flash (pure Python, zero GPU/compiler invocations).

Track A (`deepseek41_lossless_moe_pf_fast.hpp`):
  - `B70_DSV41_LL_MOE_PF_V2` cached once, default ON, exact "0" rollback, consumed by V2 dispatch.
  - V2 kernel (`LlMoePfFastV2Kernel`) uses `grf128()` / `grf_size<128>` and unified `CAP == 12`; zero `grf_size<256>`;
    zero illegal FP32 `es::gather` vector sizes > 8 (IGC legal FP32 gather VS in {1, 2, 3, 4, 8}, e.g. `<float, 128, 8>`).
  - `B70_XE_LPG` and `B70_SHARED_HOST_ONLY` disable the V2 helper and compile out / guard the V2 kernel cleanly.
  - V1 `group_hits(GGML_IQ3_XXS) == 8`, `kMinGroupCap == 8` and V1 `LlMoePfFastKernel` fallback stay intact.

Track B (`deepseek41_moe_int8_fast.hpp`, `deepseek41_graph.hpp`):
  - `B70_DSV41_IQ2XXS_TOK512` once per header (`iq2xxs_tok512_enabled()` and `moe_iq2xxs_tok512_`), default ON exact "0".
  - `iq2xxs_tok512_enabled()` and `iq2xxs_tok512_effective()` return false under LPG / SHARED_HOST_ONLY.
  - `tok_tall_wins` gates `GGML_IQ2_XXS` by `o.iq2xxs_tok512` (checked by full boolean truth table).
  - `try_launch` routes IQ2_XXS token rows with 16-row tiles into `GateUpWideKernel<WT, true, true>` (not blocked by an
    unqualified `WT != GGML_IQ2_XXS` guard) while `if constexpr (WT == GGML_IQ1_S)` still guards the 2-arg
    `GateUpWideKernel<WT, true>` path and `tok_wins` rollback gates remain intact.
  - `moe_int8_options()` passes `.iq2xxs_tok512 = moe_iq2xxs_tok512_`; banner `iq2xxs_tok512=%d` wired to
    `iq2xxs_tok512_effective()`; `hc_key()` unchanged (bit 25 only, no bit 26, remainder and struct SHA pinned).

CLI:
  default            checks each track that is present on disk strictly (and prints clear pending summaries for absent
                     tracks; fixtures + negative mutation self-tests ALWAYS run). With both present, both run strict.
  --skip-missing     explicit spelling of default skip-missing behavior.
  --require-track-a  fail closed if Track A is missing on disk; enforce Track A on-disk contract.
  --require-track-b  fail closed if Track B is missing on disk; enforce Track B on-disk contract.
"""
from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

TEST_DIR = str(Path(__file__).resolve().parent)
if TEST_DIR not in sys.path:
    sys.path.insert(0, TEST_DIR)
import test_dsv41_w46_cpu as w46  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LOSSLESS_MOE_PF_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_lossless_moe_pf_fast.hpp"
PF_GRF_HELPER_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_lossless_pf_fast.hpp"
MOE_INT8_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_moe_int8_fast.hpp"
GRAPH_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_graph.hpp"
HC_HEADER = ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"
EP_HEADER = ROOT / "arcane" / "include" / "runtime" / "dsv41_ep.hpp"

TRACK_A_ENV = "B70_DSV41_LL_MOE_PF_V2"
TRACK_B_ENV = "B70_DSV41_IQ2XXS_TOK512"

LEGAL_FP32_GATHER_VS = (1, 2, 3, 4, 8)

strip_cpp_comments = w46.strip_cpp_comments
compact_code = w46.compact_code
preproc_balanced = w46.preproc_balanced
preprocess_active = w46.preprocess_active
guard_excludes_macro = w46.guard_excludes_macro
is_default_true_exact_zero_init = w46.is_default_true_exact_zero_init
default_true_exact_zero_getenv_ok = w46.default_true_exact_zero_getenv_ok
extract_block_text = w46.extract_block_text
find_structs = w46.find_structs
find_functions = w46.find_functions
paren_end = w46._paren_end
brace_end = w46._brace_end
stmt_end = w46._stmt_end


def read_text_resilient(p: Path, retries: int = 3) -> str:
    for _ in range(retries):
        try:
            if p.is_file():
                return p.read_text(encoding="utf-8")
        except OSError:
            pass
    return ""


def iter_functions(text: str) -> list[dict]:
    """Offset-preserving function finder tolerant of `{}` default arguments and trailing qualifiers."""
    code = w46._blank_preproc(strip_cpp_comments(text))
    control = {"if", "for", "while", "switch", "catch", "return", "sizeof", "decltype", "static_assert", "alignof"}
    out: list[dict] = []
    seen: set[tuple[str, int]] = set()
    qual_re = re.compile(
        r"(?:\s+|const\b|noexcept\b(?:\s*\([^()]*\))?|override\b|final\b|constexpr\b|->\s*[^;{]+|[A-Z_][A-Z0-9_]*\b)*"
    )
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", code):
        name = m.group(1)
        if name in control:
            continue
        popen = code.index("(", m.start())
        try:
            pend = paren_end(code, popen)
        except ValueError:
            continue
        qm = qual_re.match(code, pend)
        j = qm.end() if qm else pend
        while j < len(code) and code[j].isspace():
            j += 1
        if j >= len(code) or code[j] != "{":
            continue
        k = m.start() - 1
        while k >= 0 and code[k].isspace():
            k -= 1
        if k >= 0 and code[k] in ".>=:":
            continue
        try:
            bend = brace_end(code, j)
        except ValueError:
            continue
        key = (name, j)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "name": name, "start": m.start(), "body_start": j, "body_end": bend,
            "end": bend, "body": code[m.start():bend], "inner": code[j + 1:bend - 1],
            "params": code[popen + 1:pend - 1],
        })
    return out


def find_function(text: str, name: str) -> dict | None:
    cands = [f for f in iter_functions(text) if f["name"] == name]
    if not cands:
        return None
    # Outer-most non-nested definition with this name (largest span) avoids matching a nested lambda name.
    return max(cands, key=lambda f: f["end"] - f["start"])


def _stmt_span(code: str, cond_end: int) -> tuple[int, int]:
    i = cond_end
    while i < len(code) and code[i].isspace():
        i += 1
    if i >= len(code):
        raise ValueError("missing statement body")
    if code[i] == "{":
        return i, brace_end(code, i)
    return i, stmt_end(code, i)


def enclosing_ifs(code: str, pos: int) -> list[dict]:
    """All `if` / `if constexpr` statements whose body strictly spans `pos` (innermost last)."""
    out: list[dict] = []
    for m in re.finditer(r"\bif\s+(constexpr\s+)?\(", code):
        popen = code.index("(", m.start())
        try:
            pend = paren_end(code, popen)
            bs, be = _stmt_span(code, pend)
        except (ValueError, IndexError):
            continue
        if m.start() < pos < be:
            out.append({
                "start": m.start(), "end": be, "body_start": bs,
                "is_constexpr": bool(m.group(1)),
                "cond_c": compact_code(code[popen + 1:pend - 1]),
            })
    out.sort(key=lambda d: d["start"])
    return out


# ---------------------------------------------------------------------------
# Track A: B70_DSV41_LL_MOE_PF_V2 Lossless MoE prefill V2 (`LlMoePfFastV2Kernel`).
# ---------------------------------------------------------------------------

def _fp32_gather_errors(pf_text: str) -> list[str]:
    errs: list[str] = []
    pf_c = compact_code(pf_text)
    if "gather<float,256,16>" in pf_c:
        errs.append("forbidden es::gather<float, 256, 16> present")
    for m in re.finditer(r"\bgather\s*<\s*float\s*,\s*([^>]+)>", pf_c):
        raw_args = m.group(1).split(",")
        nums: list[int] = []
        for a in raw_args:
            a_s = a.strip().rstrip("uUlL")
            if not re.fullmatch(r"\d+", a_s):
                nums = []
                break
            nums.append(int(a_s))
        if not nums:
            # Non-literal template args: still reject the exact literal 16/32/64 VS form below.
            continue
        vs = nums[-1]
        if vs not in LEGAL_FP32_GATHER_VS:
            errs.append(
                f"illegal FP32 es::gather vector size VS={vs} (must be one of {LEGAL_FP32_GATHER_VS}); "
                f"call site gather<float, {', '.join(str(n) for n in nums)}>"
            )
    # Non-literal first numeric arg with literal 16/32/64/128/256 VS trailing parameter.
    for m in re.finditer(r"\bgather\s*<\s*float\s*,\s*[^>,]+\s*,\s*(16|32|64|128|256)\s*>", pf_c):
        errs.append(f"illegal FP32 gather with vector size > 8: {m.group(0)}")
    return errs


def check_track_a(pf_text: str, ep_text: str = "", grf_helper_text: str = "") -> list[str]:
    errs: list[str] = []
    if not pf_text.strip():
        return [f"deepseek41_lossless_moe_pf_fast.hpp empty/missing ({TRACK_A_ENV} required)"]
    if not preproc_balanced(pf_text):
        errs.append("deepseek41_lossless_moe_pf_fast.hpp preprocessor directives unbalanced")

    pf_nc = strip_cpp_comments(pf_text)
    pf_c = compact_code(pf_text)

    # 1. Env flag literal once, cached once, default ON exact "0", consumed.
    env_lits = pf_nc.count(f'"{TRACK_A_ENV}"')
    if env_lits != 1:
        errs.append(f"{TRACK_A_ENV} literal must appear exactly once (cached once; found {env_lits})")
    flag_errs, _ = w46._cached_flag_ok_and_name(pf_text, pf_nc, TRACK_A_ENV)
    errs.extend(flag_errs)
    if f'env_flag_on_default_true("{TRACK_A_ENV}")' in pf_c and ep_text:
        if not w46.env_flag_on_default_true_helper_ok(ep_text):
            errs.append("env_flag_on_default_true helper is not default-true exact-'0' in dsv41_ep.hpp")

    v2_env_fns = [f for f in iter_functions(pf_text) if f'"{TRACK_A_ENV}"' in f["inner"]]
    v2_env_fn_name = v2_env_fns[0]["name"] if v2_env_fns else None
    if v2_env_fns:
        v2_env_f = max(v2_env_fns, key=lambda f: f["end"] - f["start"])
        v2_env_fn_name = v2_env_f["name"]
        for macro in ("B70_XE_LPG", "B70_SHARED_HOST_ONLY"):
            # Clean disablement is either returning false without reading env (inner guard) or being compiled out
            # by an enclosing preprocessor guard (outer guard). Check active full-header semantics for both.
            act_full = preprocess_active(pf_text, {macro})
            act_fns = [f for f in iter_functions(act_full) if f["name"] == v2_env_f["name"]]
            for af in act_fns:
                act_inner_c = compact_code(af["inner"])
                if "returnfalse;" not in act_inner_c or f'"{TRACK_A_ENV}"' in act_inner_c or "getenv(" in act_inner_c:
                    errs.append(f"{v2_env_f['name']}() is active and does not cleanly return false without getenv under {macro}")

    # 2. GRF 128 and zero grf_size<256> anywhere; FP32 gather VS ceiling.
    if "grf_size<256>" in pf_c:
        errs.append("deepseek41_lossless_moe_pf_fast.hpp contains forbidden grf_size<256>")
    errs.extend(_fp32_gather_errors(pf_text))
    if grf_helper_text and "grf128()" in pf_c:
        try:
            g128 = compact_code(extract_block_text(grf_helper_text, "grf128()"))
            if "grf_size<128>" not in g128 or "grf_size<256>" in g128:
                errs.append("dsv41_ll_pf_fast::grf128() helper does not map cleanly to grf_size<128>")
        except AssertionError as e:
            errs.append(f"grf128() helper extraction failed: {e}")

    # 3. V2 kernel struct(s): grf128 / grf_size<128>, unified CAP == 12, LPG + SHARED_HOST_ONLY guards.
    structs = find_structs(pf_text)
    v2_kernels = [
        s for s in structs
        if "v2" in s["name"].lower() and ("grf_size" in s["inner"] or "grf128()" in compact_code(s["inner"]))
    ]
    if not v2_kernels:
        errs.append("no V2 kernel struct with grf_size<128>/grf128() found")

    v1_kernel = next((s for s in structs if s["name"] == "LlMoePfFastKernel"), None)
    if v1_kernel is None:
        errs.append("V1 LlMoePfFastKernel struct missing (exact-0 rollback target gone)")
    else:
        v1_inner_c = compact_code(v1_kernel["inner"])
        m_v1_cap = re.search(r"\bCAP\s*=\s*([^;]+);", v1_kernel["inner"])
        if not m_v1_cap or "group_hits(" not in w46.compact_code(m_v1_cap.group(1)):
            errs.append("V1 LlMoePfFastKernel CAP no longer derives from group_hits(T)")
        if "group_hits" not in v1_inner_c and "CAP" not in v1_inner_c:
            errs.append("V1 LlMoePfFastKernel inner structure altered")

    max_group_m = re.search(r"\bkMaxGroup\s*=\s*(\d+)", pf_nc)
    max_group_val = max_group_m.group(1) if max_group_m else None
    all_funcs = iter_functions(pf_text)

    for ks in v2_kernels:
        ksc = compact_code(ks["inner"])
        if "grf_size<128>" not in ksc and "grf128()" not in ksc:
            errs.append(f"V2 kernel {ks['name']} missing grf_size<128> / grf128()")
        m_cap = re.search(r"\bCAP\s*=\s*([^;]+);", ks["inner"])
        if not m_cap:
            errs.append(f"V2 kernel {ks['name']} has no CAP constant declaration")
        else:
            cap_expr = compact_code(m_cap.group(1)).rstrip(";")
            cap_ok = cap_expr == "12" or (cap_expr == "kMaxGroup" and max_group_val == "12")
            if not cap_ok or "group_hits" in cap_expr:
                errs.append(f"V2 kernel {ks['name']} CAP is not unified 12: {cap_expr}")

        if not guard_excludes_macro(pf_nc, ks["start"], "B70_XE_LPG"):
            errs.append(f"V2 kernel {ks['name']} is not guarded against B70_XE_LPG")
        if not guard_excludes_macro(pf_nc, ks["start"], "B70_SHARED_HOST_ONLY"):
            errs.append(f"V2 kernel {ks['name']} is not guarded against B70_SHARED_HOST_ONLY")
        for macro in ("B70_XE_LPG", "B70_SHARED_HOST_ONLY"):
            act = preprocess_active(pf_text, {macro})
            if any(s["name"] == ks["name"] for s in find_structs(act)):
                errs.append(f"V2 kernel {ks['name']} struct still active under {macro}")

    # 4. V2 kernel actually launched from function code, V1 fallback still referenced in function code,
    #    and plan building uses unified CAP (never group_hits(T) directly, which would rebuild 8-hit IQ3_XXS chunks).
    v2_knames = [ks["name"] for ks in v2_kernels]
    fns_with_v2: list[dict] = []
    for f in all_funcs:
        if any(kn in f["body"] for kn in v2_knames):
            fns_with_v2.append(f)
    if not fns_with_v2:
        errs.append("V2 kernel struct is never referenced/launched from any function body")

    plan_call_caps: list[str] = []
    for bm in re.finditer(r"\bbuild_plan\s*\(", pf_nc):
        # Skip the definition signature `int build_plan(const EpHit* src, ...)` (contains typed parameter declarations).
        lo = pf_nc.rfind(";", 0, bm.start()) + 1
        prefix_c = compact_code(pf_nc[lo:bm.start()])
        if re.search(r"(?:^|\s|::)int$", prefix_c) or prefix_c.endswith("int"):
            continue
        popen = pf_nc.index("(", bm.start())
        try:
            pend = paren_end(pf_nc, popen)
        except ValueError:
            continue
        plan_call_caps.append(compact_code(pf_nc[popen + 1:pend - 1]))
    if not any(("cap" in a.lower() or "12" in a) and "group_hits(" not in a for a in plan_call_caps):
        errs.append(f"no build_plan() call uses unified CAP/12 cap argument (found caps: {plan_call_caps})")
    for a in plan_call_caps:
        if "group_hits(" in a:
            errs.append(f"build_plan() called with group_hits() cap (breaks unified V2 CAP=12): {a[:100]}")

    if not any("LlMoePfFastKernel" in f["body"] for f in all_funcs):
        errs.append("V1 LlMoePfFastKernel type is never referenced from any function body (no V1 rollback fallback)")
    if v2_env_fn_name and fns_with_v2:
        v2_callee_names = {f["name"] for f in fns_with_v2}
        dispatch_gate_ok = False
        for f in all_funcs:
            body_c = compact_code(f["body"])
            if v2_env_fn_name + "(" in body_c and (
                any(kn in f["body"] for kn in v2_knames)
                or any(cn + "(" in body_c or cn + "<" in body_c for cn in v2_callee_names)
            ):
                dispatch_gate_ok = True
                break
        if not dispatch_gate_ok:
            errs.append(f"V2 flag helper {v2_env_fn_name}() is not wired into V2 dispatch")

    # 5. V1 group_hits(GGML_IQ3_XXS) == 8 and kMinGroupCap == 8 untouched.
    gh = find_function(pf_text, "group_hits")
    if gh is None:
        errs.append("V1 group_hits() function missing")
    else:
        gh_c = compact_code(gh["inner"])
        if not re.search(r"(?:==GGML_IQ3_XXS|GGML_IQ3_XXS==\w+)\?8:12|GGML_IQ3_XXS\?8:12", gh_c):
            errs.append(f"V1 group_hits must keep `t == GGML_IQ3_XXS ? 8 : 12`, got {gh_c}")
    kmgc = re.search(r"\bkMinGroupCap\s*=\s*(\d+)", pf_nc)
    if not kmgc or kmgc.group(1) != "8":
        errs.append("kMinGroupCap must stay == 8")

    return errs


def track_a_present(pf_text: str) -> bool:
    return f'"{TRACK_A_ENV}"' in strip_cpp_comments(pf_text) or "LlMoePfFastV2Kernel" in strip_cpp_comments(pf_text)


# ---------------------------------------------------------------------------
# Track B: B70_DSV41_IQ2XXS_TOK512 in deepseek41_moe_int8_fast.hpp & graph.
# ---------------------------------------------------------------------------

def check_iq2xxs_moe(moe_text: str) -> list[str]:
    errs: list[str] = []
    if not moe_text.strip():
        return [f"deepseek41_moe_int8_fast.hpp empty/missing ({TRACK_B_ENV} required)"]
    if not preproc_balanced(moe_text):
        errs.append("deepseek41_moe_int8_fast.hpp preprocessor directives unbalanced")
    moe_nc = strip_cpp_comments(moe_text)
    moe_c = compact_code(moe_text)

    # 1. iq2xxs_tok512_enabled(): literal once in file, cached static bool, default ON exact "0", guards false.
    lit_cnt = moe_nc.count(f'"{TRACK_B_ENV}"')
    if lit_cnt != 1:
        errs.append(f"{TRACK_B_ENV} literal must appear exactly once in moe_int8 header (found {lit_cnt})")
    en = find_function(moe_text, "iq2xxs_tok512_enabled")
    if en is None:
        errs.append("iq2xxs_tok512_enabled() function not found")
    else:
        en_src = moe_text[en["start"]:en["end"]]
        def_c = compact_code(preprocess_active(en_src, set()))
        if "staticconstbool" not in def_c and "staticbool" not in def_c:
            errs.append("iq2xxs_tok512_enabled() must cache its flag in a function-local `static const bool`")
        if not default_true_exact_zero_getenv_ok(def_c, TRACK_B_ENV):
            errs.append(f"iq2xxs_tok512_enabled() is not default-ON with exact '0' rollback: {def_c[:160]}")
        for macro in ("B70_XE_LPG", "B70_SHARED_HOST_ONLY"):
            act_c = compact_code(preprocess_active(en_src, {macro}))
            if "returnfalse;" not in act_c or "getenv(" in act_c or f'"{TRACK_B_ENV}"' in act_c:
                errs.append(f"iq2xxs_tok512_enabled() does not cleanly return false without getenv under {macro}")
    if len(re.findall(r"\biq2xxs_tok512_enabled\s*\(", moe_nc)) < 2:
        errs.append("iq2xxs_tok512_enabled() is never called (Options must wire it into iq2xxs_tok512)")

    # 2. Options::iq2xxs_tok512 field wired to iq2xxs_tok512_enabled().
    opts = next((s for s in find_structs(moe_text) if s["name"] == "Options"), None)
    if opts is None:
        errs.append("struct Options not found in moe_int8 header")
    else:
        om = re.search(r"\bbool\s+iq2xxs_tok512\s*=\s*([^;]+);", opts["inner"])
        if not om or "iq2xxs_tok512_enabled()" not in compact_code(om.group(1)):
            errs.append("Options must declare `bool iq2xxs_tok512 = iq2xxs_tok512_enabled();`")

    # 3. tok_tall_wins truth-table equivalence with tok300 && tok512 && (IQ1_S || IQ2_S || (iq2xxs_tok512 && IQ2_XXS)).
    tt = find_function(moe_text, "tok_tall_wins")
    if tt is None:
        errs.append("tok_tall_wins() not found")
    else:
        rets = re.findall(r"\breturn\s+([^;]+);", tt["inner"])
        if len(rets) != 1:
            errs.append(f"tok_tall_wins expected single return expression, found {len(rets)}")
        else:
            rc = compact_code(rets[0])
            # Replace gu_type symbol with GT token for evaluator, normalizing param name.
            param_m = re.match(r"\s*uint32_t\s+([A-Za-z_]\w*)", tt["params"])
            gvar = param_m.group(1) if param_m else "gu_type"
            rc_g = re.sub(r"\b" + re.escape(gvar) + r"\b", "GT", rc)
            bad_expr = False
            try:
                for gt, gt_name in ((1, "GGML_IQ1_S"), (2, "GGML_IQ2_S"), (3, "GGML_IQ2_XXS"), (99, "other")):
                    rc_eval = rc_g
                    for tok_name, tok_id in (("GGML_IQ1_S", 1), ("GGML_IQ2_S", 2), ("GGML_IQ2_XXS", 3)):
                        rc_eval = re.sub(rf"\bGT\s*==\s*{tok_name}\b|(?<![\w]){tok_name}\s*==\s*GT\b",
                                         f"({gt} == {tok_id})", rc_eval)
                    rc_eval = rc_eval.replace("&&", " and ").replace("||", " or ")
                    rc_eval = re.sub(r"!\s*(?!=)", " not ", rc_eval)
                    for t300 in (False, True):
                        for t512 in (False, True):
                            for tiq in (False, True):
                                want = t300 and t512 and (gt in (1, 2) or (tiq and gt == 3))
                                got = bool(eval(rc_eval, {"__builtins__": {}}, {  # noqa: S307
                                    "T300": t300, "T512": t512, "TIQ": tiq,
                                    "o": type("O", (), {"tok300": t300, "tok512": t512, "iq2xxs_tok512": tiq})(),
                                }))
                                if got != want:
                                    bad_expr = True
                                    break
                            if bad_expr:
                                break
                        if bad_expr:
                            break
                    if bad_expr:
                        break
            except Exception as e:
                errs.append(f"tok_tall_wins expression not evaluable: {e!r} ({rc})")
                bad_expr = True
            if bad_expr:
                errs.append("tok_tall_wins truth table mismatch (GGML_IQ2_XXS must be gated by o.iq2xxs_tok512)")

    # 4. tok_wins / try_launch dispatch and rollback gates.
    tw = find_function(moe_text, "tok_wins")
    if tw is None:
        errs.append("tok_wins() not found")
    elif "tok_tall_wins(gu_type,o)" not in compact_code(tw["inner"]):
        errs.append("tok_wins must keep tok_tall_wins(gu_type, o) gate for 16-row tile plans")

    tl = find_function(moe_text, "try_launch")
    if tl is None:
        errs.append("try_launch() not found")
        return errs
    tl_nc = tl["body"]
    tl_c = compact_code(tl_nc)
    if "tr&&!tok_wins(" not in tl_c:
        errs.append("try_launch missing `if (tr && !tok_wins(...)) return false;` token-rows rollback gate")

    # Locate `if (tok_wide)` block inside try_launch.
    tok_blk_span: tuple[int, int] | None = None
    for m in re.finditer(r"\bif\s*\(\s*tok_wide\s*\)", tl_nc):
        popen = tl_nc.index("(", m.start())
        try:
            pend = paren_end(tl_nc, popen)
            _, be = _stmt_span(tl_nc, pend)
        except (ValueError, IndexError):
            continue
        tok_blk_span = (m.start(), be)
        break
    if tok_blk_span is None:
        errs.append("try_launch `if (tok_wide)` block not found")
        return errs

    # 3-arg GateUpWideKernel<WT, true, true> must appear inside tok_wide under n_tiles_9to16 > 0 without
    # an enclosing condition that excludes GGML_IQ2_XXS unconditionally.
    three_arg_re = re.compile(r"GateUpWideKernel\s*<\s*WT\s*,\s*true\s*,\s*true\s*>")
    two_arg_re = re.compile(r"GateUpWideKernel\s*<\s*WT\s*,\s*true\s*>")
    three_matches = list(three_arg_re.finditer(tl_nc))
    if len(three_matches) != 1:
        errs.append(f"expected exactly one GateUpWideKernel<WT, true, true> in try_launch (found {len(three_matches)})")
    else:
        pos3 = three_matches[0].start()
        if not (tok_blk_span[0] < pos3 < tok_blk_span[1]):
            errs.append("GateUpWideKernel<WT, true, true> is not inside the `if (tok_wide)` block")
        eifs = enclosing_ifs(tl_nc, pos3)
        conds = [e["cond_c"] for e in eifs]
        if not any("tok_wide" in c for c in conds):
            errs.append("GateUpWideKernel<WT, true, true> not dominated by tok_wide guard")
        if not any("n_tiles_9to16>0" in c for c in conds):
            errs.append("GateUpWideKernel<WT, true, true> not guarded by `p.n_tiles_9to16 > 0`")
        for e in eifs:
            c = e["cond_c"]
            if "GGML_IQ2_XXS" in c and ("WT!=" in c or "GGML_IQ2_XXS!=" in c):
                if "iq2xxs_tok512" not in c and "tok_tall_wins" not in c:
                    errs.append(f"GateUpWideKernel<WT, true, true> blocked by enclosing WT/IQ2_XXS exclusion `{c}`")

    # 2-arg GateUpWideKernel<WT, true> must appear exactly once, guarded by `if constexpr (WT == GGML_IQ1_S)`.
    two_matches = list(two_arg_re.finditer(tl_nc))
    if len(two_matches) != 1:
        errs.append(f"expected exactly one 2-arg GateUpWideKernel<WT, true> in try_launch (found {len(two_matches)})")
    else:
        pos2 = two_matches[0].start()
        guard_ok = False
        for e in enclosing_ifs(tl_nc, pos2):
            if e["is_constexpr"] and e["cond_c"] == "WT==GGML_IQ1_S":
                body_txt = tl_nc[e["body_start"]:e["end"]]
                if two_arg_re.search(body_txt) and not three_arg_re.search(body_txt):
                    guard_ok = True
        if not guard_ok:
            errs.append("2-arg GateUpWideKernel<WT, true> is not guarded by `if constexpr (WT == GGML_IQ1_S)`")

    if "grf_size<256>" in moe_c:
        errs.append("moe_int8 header contains forbidden grf_size<256>")
    return errs


def check_iq2xxs_graph(graph_text: str, hc_text: str,
                       expected_hc_remainder_sha: str = w46.HC_KEY_NORM_SHA256,
                       expected_struct_sha: str = w46.HC_STRUCT_NORM_SHA256,
                       ep_text: str = "") -> list[str]:
    errs: list[str] = []
    if not graph_text.strip():
        return [f"deepseek41_graph.hpp empty/missing ({TRACK_B_ENV} required)"]
    graph_nc = strip_cpp_comments(graph_text)
    graph_c = compact_code(graph_text)

    # 1. moe_iq2xxs_tok512_ cached member default ON exact "0", literal once in graph header.
    lit_cnt = graph_nc.count(f'"{TRACK_B_ENV}"')
    if lit_cnt != 1:
        errs.append(f"{TRACK_B_ENV} literal must appear exactly once in graph header (found {lit_cnt})")
    m_init = re.search(r"\bbool\s+moe_iq2xxs_tok512_\s*=\s*([^;]+);", graph_nc)
    if not m_init:
        errs.append("member `bool moe_iq2xxs_tok512_ = ...;` not found in graph header")
    elif not is_default_true_exact_zero_init(m_init.group(1), TRACK_B_ENV):
        errs.append("moe_iq2xxs_tok512_ init is not default-ON with exact '0' rollback")
    if f'env_flag_on_default_true("{TRACK_B_ENV}")' in graph_c and ep_text:
        if not w46.env_flag_on_default_true_helper_ok(ep_text):
            errs.append("env_flag_on_default_true helper is not default-true exact-'0' in dsv41_ep.hpp")

    # 2. moe_int8_options() passes .iq2xxs_tok512 = moe_iq2xxs_tok512_.
    mio = find_function(graph_text, "moe_int8_options")
    if mio is None:
        errs.append("moe_int8_options() not found in graph header")
    elif ".iq2xxs_tok512=moe_iq2xxs_tok512_" not in compact_code(mio["body"]):
        errs.append("moe_int8_options() does not pass `.iq2xxs_tok512 = moe_iq2xxs_tok512_`")

    # 3. iq2xxs_tok512_effective(): false under SHARED_HOST_ONLY / XE_LPG, gated by member otherwise.
    eff = find_function(graph_text, "iq2xxs_tok512_effective")
    if eff is None:
        errs.append("iq2xxs_tok512_effective() not found in graph header")
    else:
        eff_src = graph_text[eff["start"]:eff["end"]]
        act_def = compact_code(preprocess_active(eff_src, set()))
        if "moe_iq2xxs_tok512_" not in act_def or act_def.strip() in ("returntrue;", "returnfalse;"):
            errs.append("iq2xxs_tok512_effective() default active body must depend on moe_iq2xxs_tok512_")
        for macro in ("B70_SHARED_HOST_ONLY", "B70_XE_LPG"):
            act = compact_code(preprocess_active(eff_src, {macro}))
            if "returnfalse;" not in act or "moe_iq2xxs_tok512_" in act:
                errs.append(f"iq2xxs_tok512_effective() is not compiled out to false under {macro}")

    # 4. Startup banner iq2xxs_tok512=%d wired to iq2xxs_tok512_effective().
    banner_ok = False
    for m in re.finditer(r'"[^"\n]*iq2xxs_tok512=%d[^"\n]*"', graph_nc):
        lo = graph_nc.rfind(";", 0, m.start()) + 1
        hi = graph_nc.find(";", m.end())
        hi = len(graph_nc) if hi < 0 else hi + 1
        if "iq2xxs_tok512_effective(" in graph_nc[lo:hi]:
            banner_ok = True
            break
    if not banner_ok:
        errs.append("startup banner missing `iq2xxs_tok512=%d` wired to iq2xxs_tok512_effective()")

    # 5. hc_key() unmodified: bit 25 only, no bit 26, no iq2xxs_tok512 reference, remainder & struct SHA pinned.
    try:
        hc_body = extract_block_text(graph_text, "HostCacheKey hc_key()")
        hc_c = compact_code(hc_body)
        if "iq2xxs_tok512" in hc_c.lower():
            errs.append("hc_key() must not reference iq2xxs_tok512")
        if re.search(r"quality_mode\s*\|=[^;]*<<\s*(?:26|27|28|29|30|31)\b", hc_body):
            errs.append("hc_key() adds forbidden quality_mode bit >= 26")
    except AssertionError as e:
        errs.append(f"hc_key() extraction failed: {e}")
    errs.extend(w46.check_hc_key(
        graph_text, hc_text,
        expected_hc_remainder_sha=expected_hc_remainder_sha,
        expected_struct_sha=expected_struct_sha,
        require_bit25=True, require_mxfp8_cond=True,
    ))
    return errs


def check_track_b(moe_text: str, graph_text: str, hc_text: str,
                  expected_hc_remainder_sha: str = w46.HC_KEY_NORM_SHA256,
                  expected_struct_sha: str = w46.HC_STRUCT_NORM_SHA256,
                  ep_text: str = "") -> list[str]:
    return (check_iq2xxs_moe(moe_text)
            + check_iq2xxs_graph(graph_text, hc_text, expected_hc_remainder_sha,
                                 expected_struct_sha, ep_text))


def track_b_present(moe_text: str, graph_text: str) -> bool:
    return (f'"{TRACK_B_ENV}"' in strip_cpp_comments(moe_text)
            or f'"{TRACK_B_ENV}"' in strip_cpp_comments(graph_text))


# ---------------------------------------------------------------------------
# Self-contained clean fixtures (independent of on-disk Track A/B landing order).
# ---------------------------------------------------------------------------

FIXTURE_HC = """
#pragma once
struct HostCacheKey {
    int quality_mode = 0;
    bool q8_kv = false;
};
"""

FIXTURE_PF_A = r"""
#pragma once
namespace b70::dsv41_ll_moe_pf_fast {

inline constexpr int kMaxGroup = 12;
inline constexpr int kMinGroupCap = 8;
inline constexpr int group_hits(uint32_t t) noexcept { return t == GGML_IQ3_XXS ? 8 : 12; }

#if !defined(B70_XE_LPG) || defined(B70_SOMETHING_ELSE)
// negative-only macro decoy outside V2 entities must not be mistaken for an LPG guard on V2
#endif

inline bool v2_env_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_MOE_PF_V2");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
#endif
}

#define B70_DSV41_LL_MOE_PF_V2_DEVICE 1

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace detail_ns {
template <uint32_t T, bool GATE>
struct LlMoePfFastKernel {
    static constexpr int PW = T == GGML_IQ3_XXS ? 8 : 4, CAP = group_hits(T);
    auto get(int) const { return dsv41_ll_pf_fast::grf128(); }
    void run() const { auto x = es::gather<float, 64, 4>(p, off); (void)x; }
};

template <uint32_t T, bool GATE>
struct LlMoePfFastV2Kernel {
    static constexpr int HP = 8, CAP = 12;
    auto get(int) const { return dsv41_ll_pf_fast::grf128(); }
    void run() const { auto x = es::gather<float, 128, 8>(p, off); (void)x; }
};

inline int build_plan(const void*, int, int cap, void*, void*) { return cap; }

template <uint32_t T, bool GATE>
void submit_v2(sycl::queue& q, int n) {
    using KernelV2 = LlMoePfFastV2Kernel<T, GATE>;
    Cache& c = cache(q);
    int ng = build_plan(hits, n, KernelV2::CAP, groups, hits_out);
    c.last_cap = KernelV2::CAP;
    q.parallel_for(size_t(n), KernelV2{});
}

template <uint32_t T, bool GATE>
void submit(sycl::queue& q, int n) {
    using Kernel = LlMoePfFastKernel<T, GATE>;
    if (v2_env_enabled()) {
        submit_v2<T, GATE>(q, n);
        return;
    }
    int ng = build_plan(hits, n, Kernel::CAP, groups, hits_out);
    q.parallel_for(size_t(n), Kernel{});
}
} // namespace detail_ns
#endif // !B70_SHARED_HOST_ONLY && !B70_XE_LPG
} // namespace b70::dsv41_ll_moe_pf_fast
"""

# Alternative clean Track A form: grf_size<128> directly, env_flag_on_default_true helper, branch inside submit.
FIXTURE_PF_A_ALT = r"""
#pragma once
inline constexpr int kMaxGroup = 12;
inline constexpr int kMinGroupCap = 8;
inline constexpr int group_hits(uint32_t t) noexcept { return t == GGML_IQ3_XXS ? 8 : 12; }

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
struct LlMoePfFastKernel {
    static constexpr int CAP = group_hits(TPL_T);
};
struct LlMoePfFastV2Kernel {
    static constexpr int CAP = 12;
    auto get(int) const { return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>}; }
};
inline bool pf_v2_env_enabled() noexcept {
    static const bool v2_on = dsv41_ep::env_flag_on_default_true("B70_DSV41_LL_MOE_PF_V2");
    return v2_on;
}
#endif
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
inline bool submit_dispatch(int t) {
    if (pf_v2_env_enabled()) {
        LlMoePfFastV2Kernel k;
        build_plan(p, n, LlMoePfFastV2Kernel::CAP, g, h);
        q.parallel_for(t, k);
        return true;
    }
    LlMoePfFastKernel v1;
    q.parallel_for(t, v1);
    return true;
}
#endif
"""

FIXTURE_MOE_INT8_B = r"""
#pragma once
namespace b70::dsv41_moe_int8 {
inline bool iq2xs_m512_enabled() noexcept { return true; }
inline bool iq2xxs_tok512_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("B70_DSV41_IQ2XXS_TOK512");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
#endif
}

struct Options {
    bool tok300 = true;
    bool tok512 = true;
    bool iq2xs_m512 = true;
    bool iq2xxs_tok512 = iq2xxs_tok512_enabled();
    const uint8_t* tok_rows = nullptr;
};

inline bool tok_tall_wins(uint32_t gu_type, const Options& o) noexcept {
    return o.tok300 && o.tok512 &&
           (gu_type == GGML_IQ1_S || gu_type == GGML_IQ2_S || (o.iq2xxs_tok512 && gu_type == GGML_IQ2_XXS));
}
inline bool tok_wins(uint32_t gu_type, uint32_t dn_type, const Plan& p, bool iq2s, const Options& o) noexcept {
    if (p.n_tiles_9to16 > 0)
        return tok_tall_wins(gu_type, o) && (dn_type != GGML_IQ2_XS);
    return fuse_wins(gu_type, p);
}
inline bool try_launch(int q, uint32_t gu_type, uint32_t dn_type, const Plan& p, const Options& opt = {}) {
    const bool tr = opt.tok_rows != nullptr;
    if (tr && !tok_wins(gu_type, dn_type, p, false, opt)) return false;
    const bool tok_wide = tr && !fuse;
    const auto go = [&]<uint32_t WT>() {
        if (tok_wide) {
            const auto run = [&]<class K>() { launch<K>(q); };
            if (p.n_tiles_9to16 > 0) return run.template operator()<GateUpWideKernel<WT, true, true>>();
            if constexpr (WT == GGML_IQ1_S) return run.template operator()<GateUpWideKernel<WT, true>>();
        }
        const auto fused = [&]<bool TOK>() { return run.template operator()<GateUpSplitKernel<WT, true, TOK>>(); };
        if (tr) return fused.template operator()<true>();
    };
    go.template operator()<GGML_IQ2_XXS>();
    return true;
}
} // namespace b70::dsv41_moe_int8
"""

FIXTURE_GRAPH_B = r"""
#pragma once
struct Options {};
struct HostCacheKey {
    int quality_mode = 0;
    bool q8_kv = false;
};
struct FakeGraph {
    bool balanced_mode_ = true;
    bool speed_mode_ = false;
    bool kv_fp4_ = false;
    bool tok_rows_300_ = true;
    bool tok_rows_512_ = true;
    bool moe_iq2xxs_tok512_ = dsv41_ep::env_flag_on_default_true("B70_DSV41_IQ2XXS_TOK512");
    bool moe_int8_options_dummy_ = false;

    bool ep_mxfp8_effective() const noexcept { return balanced_mode_; }
    bool tok_rows_512_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        return balanced_mode_ && tok_rows_512_;
#endif
    }
    bool iq2xxs_tok512_effective() const noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        return false;
#else
        return moe_iq2xxs_tok512_ && tok_rows_512_effective();
#endif
    }
    Options moe_int8_options() const noexcept {
        return Options{.tok512 = tok_rows_512_, .iq2xxs_tok512 = moe_iq2xxs_tok512_};
    }
    void banner() {
        std::fprintf(stderr, "[DeepSeek41] ready: ep_mxfp8_comb=%d tok_rows_512=%d iq2xxs_tok512=%d fast_hc=%d\n",
                     1, 1, int(iq2xxs_tok512_effective()), 1);
    }
    HostCacheKey hc_key() const noexcept {
        HostCacheKey k{};
        k.quality_mode = speed_mode_ ? 2 : (balanced_mode_ ? 1 : 0);
        if (kv_fp4_) k.quality_mode |= (1 << 24);
        if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);
        return k;
    }
};
"""

FIXTURE_GRAPH_B_NO_BIT25 = FIXTURE_GRAPH_B.replace(
    "        if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);\n", ""
)
FX_HC_KEY_SHA = w46.norm_sha(extract_block_text(FIXTURE_GRAPH_B_NO_BIT25, "HostCacheKey hc_key()"))
FX_STRUCT_SHA = w46.norm_sha(extract_block_text(FIXTURE_HC, "struct HostCacheKey"))


def tb_fixture(moe: str = FIXTURE_MOE_INT8_B, graph: str = FIXTURE_GRAPH_B, hc: str = FIXTURE_HC,
               ep: str = "") -> list[str]:
    return check_track_b(moe, graph, hc, expected_hc_remainder_sha=FX_HC_KEY_SHA,
                         expected_struct_sha=FX_STRUCT_SHA, ep_text=ep)


# ---------------------------------------------------------------------------
# Unittests: on-disk contracts (present/strict aware) + negative mutation self-tests.
# ---------------------------------------------------------------------------

class DeepSeek41W47CpuTests(unittest.TestCase):
    def _mut(self, text: str, old: str, new: str, count: int = 1) -> str:
        self.assertNotEqual(old, new, f"refusing no-op mutation {old!r}")
        actual = text.count(old)
        self.assertEqual(actual, count, f"mutation anchor count mismatch for {old!r}: got {actual}, want {count}")
        out = text.replace(old, new, count)
        self.assertNotEqual(out, text)
        return out

    def _must_fail(self, label: str, errs: list[str]) -> None:
        self.assertTrue(errs, f"negative mutation {label!r} produced NO errors (tautological/weak check)")

    # -- Track A ------------------------------------------------------------

    def test_track_a_clean_fixtures_and_mutations(self) -> None:
        for name, fx in (("main", FIXTURE_PF_A), ("alt", FIXTURE_PF_A_ALT)):
            errs = check_track_a(fx)
            self.assertEqual(errs, [], f"clean Track A fixture {name} failed: {errs}")

        # Env literal count / cached once / default-ON exact-"0" rollback.
        self._must_fail("env literal twice", check_track_a(
            self._mut(FIXTURE_PF_A, "return on;", 'return on || std::getenv("B70_DSV41_LL_MOE_PF_V2") != nullptr;')))
        self._must_fail("flag default false (getenv != null requires set)", check_track_a(
            self._mut(FIXTURE_PF_A, "return !(s && s[0] == '0' && s[1] == '\\0');", "return s != nullptr;")))
        self._must_fail("non-exact prefix '0' rollback", check_track_a(
            self._mut(FIXTURE_PF_A, "return !(s && s[0] == '0' && s[1] == '\\0');",
                      "return !(s && s[0] == '0');")))
        self._must_fail("non-static local bool (re-read every call)", check_track_a(
            self._mut(FIXTURE_PF_A, "static const bool on = []", "const bool on = []")))
        self._must_fail("env helper default false literal (alt)", check_track_a(
            self._mut(FIXTURE_PF_A_ALT,
                      'dsv41_ep::env_flag_on_default_true("B70_DSV41_LL_MOE_PF_V2")', "false")))

        # grf_size<128>/grf128() on V2 kernel and zero grf_size<256> anywhere.
        self._must_fail("V2 kernel grf128 replaced with grf64", check_track_a(
            self._mut(FIXTURE_PF_A,
                      "struct LlMoePfFastV2Kernel {\n    static constexpr int HP = 8, CAP = 12;\n    auto get(int) const { return dsv41_ll_pf_fast::grf128(); }",
                      "struct LlMoePfFastV2Kernel {\n    static constexpr int HP = 8, CAP = 12;\n    auto get(int) const { return dsv41_ll_pf_fast::grf64(); }")))
        self._must_fail("V2 alt grf_size<128> -> grf_size<64>", check_track_a(
            self._mut(FIXTURE_PF_A_ALT, "grf_size<128>", "grf_size<64>")))
        self._must_fail("grf_size<256> anywhere in file (non-V2-kernel site)", check_track_a(
            self._mut(FIXTURE_PF_A, "inline int build_plan(",
                      "inline void bad_grf_policy() { auto g = grf_size<256>; (void)g; }\ninline int build_plan(")))

        # Illegal FP32 gather VS > 8 vs legal V1 d32x4 and legal V2 d32x8.
        for bad_g in ("es::gather<float, 256, 16>", "es::gather<float, 16>", "es::gather<float, 32>",
                      "es::gather<float, 64>", "es::gather<float, 64, 16>"):
            mut = self._mut(FIXTURE_PF_A, "auto x = es::gather<float, 128, 8>(p, off); (void)x;",
                            f"auto x = {bad_g}(p, off); (void)x;")
            self._must_fail(f"illegal FP32 gather {bad_g}", check_track_a(mut))
        # Legal d32x8 with different N (64, 8) also passes (VS is 8).
        legal_g = self._mut(FIXTURE_PF_A, "es::gather<float, 128, 8>", "es::gather<float, 64, 8>")
        self.assertEqual(check_track_a(legal_g), [], "legal VS=8 gather<float,64,8> must pass")

        # LPG and SHARED_HOST_ONLY guards on helper and on V2 kernel struct.
        self._must_fail("helper missing B70_XE_LPG guard", check_track_a(
            self._mut(FIXTURE_PF_A, "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)",
                      "#if defined(B70_SHARED_HOST_ONLY)")))
        self._must_fail("helper missing B70_SHARED_HOST_ONLY guard", check_track_a(
            self._mut(FIXTURE_PF_A, "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)",
                      "#if defined(B70_XE_LPG)")))
        self._must_fail("helper returns cached on under B70_XE_LPG", check_track_a(
            self._mut(FIXTURE_PF_A, "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)\n    return false;",
                      "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)\n    return true;")))
        self._must_fail("V2 kernel outer guard missing B70_XE_LPG", check_track_a(
            self._mut(FIXTURE_PF_A, "#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)\nnamespace detail_ns",
                      "#if !defined(B70_SHARED_HOST_ONLY)\nnamespace detail_ns")))
        self._must_fail("V2 kernel outer guard missing B70_SHARED_HOST_ONLY", check_track_a(
            self._mut(FIXTURE_PF_A, "#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)\nnamespace detail_ns",
                      "#if !defined(B70_XE_LPG)\nnamespace detail_ns")))

        # Unified V2 CAP == 12 and V1 invariants.
        self._must_fail("V2 CAP uses group_hits(T)", check_track_a(
            self._mut(FIXTURE_PF_A, "static constexpr int HP = 8, CAP = 12;",
                      "static constexpr int HP = 8, CAP = group_hits(T);")))
        self._must_fail("V2 CAP lowered to 8", check_track_a(
            self._mut(FIXTURE_PF_A, "static constexpr int HP = 8, CAP = 12;",
                      "static constexpr int HP = 8, CAP = 8;")))
        self._must_fail("V2 build_plan uses group_hits(T)", check_track_a(
            self._mut(FIXTURE_PF_A, "build_plan(hits, n, KernelV2::CAP, groups, hits_out)",
                      "build_plan(hits, n, group_hits(T), groups, hits_out)")))
        self._must_fail("V1 group_hits IQ3_XXS changed 8 -> 12", check_track_a(
            self._mut(FIXTURE_PF_A, "return t == GGML_IQ3_XXS ? 8 : 12;", "return t == GGML_IQ3_XXS ? 12 : 12;")))
        self._must_fail("kMinGroupCap 8 -> 12", check_track_a(
            self._mut(FIXTURE_PF_A, "kMinGroupCap = 8", "kMinGroupCap = 12")))

        # V2 actually wired/launched, V1 fallback still present.
        self._must_fail("V2 flag helper never called by dispatch", check_track_a(
            self._mut(FIXTURE_PF_A, "if (v2_env_enabled()) {", "if (false) {")))
        self._must_fail("V2 kernel never launched from any function", check_track_a(
            self._mut(FIXTURE_PF_A, "using KernelV2 = LlMoePfFastV2Kernel<T, GATE>;",
                      "using KernelV2 = LlMoePfFastKernel<T, GATE>;")))
        self._must_fail("V1 rollback kernel type removed from submit fallback", check_track_a(
            self._mut(FIXTURE_PF_A, "using Kernel = LlMoePfFastKernel<T, GATE>;",
                      "using Kernel = LlMoePfFastV2Kernel<T, GATE>;")))

    def test_track_a_on_disk(self) -> None:
        strict = ("--require-track-a" in sys.argv or os.environ.get("W47_REQUIRE_TRACK_A") == "1")
        pf = read_text_resilient(LOSSLESS_MOE_PF_HEADER)
        ep = read_text_resilient(EP_HEADER)
        grf_h = read_text_resilient(PF_GRF_HELPER_HEADER)
        present = track_a_present(pf)
        if present or strict:
            errs = check_track_a(pf, ep, grf_h)
            self.assertEqual(errs, [], f"W47 Track-A contract violations ({len(errs)}): {errs}")
            print("TRACK_A_ON_DISK PASS: B70_DSV41_LL_MOE_PF_V2 strict contract verified", flush=True)
        else:
            print("TRACK_A_PENDING_SUMMARY: Wave-47 Track A B70_DSV41_LL_MOE_PF_V2 not yet on disk; "
                  "skipped on-disk Track A check (fixtures + mutation self-tests ran; "
                  "CI enforces via --require-track-a).", flush=True)

    # -- Track B ------------------------------------------------------------

    def test_track_b_clean_fixture_and_moe_mutations(self) -> None:
        errs = tb_fixture()
        self.assertEqual(errs, [], f"clean Track B fixture failed: {errs}")

        # Literal once in moe_int8.
        self._must_fail("moe env literal twice", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "return on;", 'return on && std::getenv("B70_DSV41_IQ2XXS_TOK512") != nullptr;')))
        # Default false / non-exact zero rollback / non-static cache.
        self._must_fail("moe flag default false when unset", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "return !(v && v[0] == '0' && v[1] == '\\0');", "return v && v[0] == '1';")))
        self._must_fail("moe flag non-exact prefix '0' rollback", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "return !(v && v[0] == '0' && v[1] == '\\0');", "return !(v && v[0] == '0');")))
        self._must_fail("moe flag not static-cached", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "static const bool on = []", "const bool on = []")))
        # Missing LPG / SHARED_HOST_ONLY guards in iq2xxs_tok512_enabled().
        self._must_fail("moe helper missing B70_XE_LPG guard", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)",
                          "#if defined(B70_SHARED_HOST_ONLY)")))
        self._must_fail("moe helper missing B70_SHARED_HOST_ONLY guard", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)",
                          "#if defined(B70_XE_LPG)")))
        # Options wiring missing / default true literal bypassing helper.
        self._must_fail("Options iq2xxs_tok512 hardcoded true", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "bool iq2xxs_tok512 = iq2xxs_tok512_enabled();",
                          "bool iq2xxs_tok512 = true;")))
        # tok_tall_wins gating mutations.
        self._must_fail("tok_tall_wins IQ2_XXS ungated by o.iq2xxs_tok512", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "(o.iq2xxs_tok512 && gu_type == GGML_IQ2_XXS)",
                          "gu_type == GGML_IQ2_XXS")))
        self._must_fail("tok_tall_wins flag polarity inverted", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "(o.iq2xxs_tok512 && gu_type == GGML_IQ2_XXS)",
                          "(!o.iq2xxs_tok512 && gu_type == GGML_IQ2_XXS)")))
        self._must_fail("tok_tall_wins drops tok300 gate", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "return o.tok300 && o.tok512 &&", "return o.tok512 &&")))
        self._must_fail("tok_wins loses tok_tall_wins gate", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "return tok_tall_wins(gu_type, o) && (dn_type != GGML_IQ2_XS);",
                          "return dn_type != GGML_IQ2_XS;")))
        # try_launch mutations: leftover WT exclusion, missing n_tiles_9to16 gate, missing IQ1_S guard, missing tok_wins gate.
        self._must_fail("try_launch keeps `if constexpr (WT != GGML_IQ2_XXS)` around tok_wide", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "        if (tok_wide) {",
                          "        if constexpr (WT != GGML_IQ2_XXS) if (tok_wide) {")))
        self._must_fail("try_launch 3-arg wide branch drops n_tiles_9to16 > 0 guard", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B,
                          "if (p.n_tiles_9to16 > 0) return run.template operator()<GateUpWideKernel<WT, true, true>>();",
                          "if (opt.tok_rows != nullptr) return run.template operator()<GateUpWideKernel<WT, true, true>>();")))
        self._must_fail("try_launch drops `if constexpr (WT == GGML_IQ1_S)` on 2-arg branch", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B,
                          "if constexpr (WT == GGML_IQ1_S) return run.template operator()<GateUpWideKernel<WT, true>>();",
                          "return run.template operator()<GateUpWideKernel<WT, true>>();")))
        self._must_fail("try_launch changes IQ1_S guard to IQ2_XXS", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "if constexpr (WT == GGML_IQ1_S)", "if constexpr (WT == GGML_IQ2_XXS)")))
        self._must_fail("try_launch 2-arg call moved outside IQ1_S guard", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B,
                          "if constexpr (WT == GGML_IQ1_S) return run.template operator()<GateUpWideKernel<WT, true>>();",
                          "if constexpr (WT == GGML_IQ1_S) { return; }\n            return run.template operator()<GateUpWideKernel<WT, true>>();")))
        self._must_fail("try_launch drops `tr && !tok_wins` early decline", tb_fixture(
            moe=self._mut(FIXTURE_MOE_INT8_B, "if (tr && !tok_wins(gu_type, dn_type, p, false, opt)) return false;", "")))

    def test_track_b_graph_mutations(self) -> None:
        # Literal count / default-ON exact "0" on graph member.
        self._must_fail("graph env literal twice", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B, "bool moe_int8_options_dummy_ = false;",
                            'bool moe_int8_options_dummy_ = std::getenv("B70_DSV41_IQ2XXS_TOK512") != nullptr;')))
        self._must_fail("graph member default false", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B, 'dsv41_ep::env_flag_on_default_true("B70_DSV41_IQ2XXS_TOK512")', "false")))
        self._must_fail("graph member non-exact rollback (atoi)", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B, 'dsv41_ep::env_flag_on_default_true("B70_DSV41_IQ2XXS_TOK512")',
                            'env_flag("B70_DSV41_IQ2XXS_TOK512", true)')))
        # moe_int8_options wiring.
        self._must_fail("moe_int8_options drops iq2xxs_tok512", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B, ", .iq2xxs_tok512 = moe_iq2xxs_tok512_", "")))
        # effective() guards and member dependency.
        self._must_fail("iq2xxs_tok512_effective missing LPG guard", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B,
                            "#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)\n        return false;\n#else\n        return moe_iq2xxs_tok512_ && tok_rows_512_effective();",
                            "#if defined(B70_SHARED_HOST_ONLY)\n        return false;\n#else\n        return moe_iq2xxs_tok512_ && tok_rows_512_effective();")))
        self._must_fail("iq2xxs_tok512_effective missing SHARED_HOST_ONLY guard", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B,
                            "#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)\n        return false;\n#else\n        return moe_iq2xxs_tok512_ && tok_rows_512_effective();",
                            "#if defined(B70_XE_LPG)\n        return false;\n#else\n        return moe_iq2xxs_tok512_ && tok_rows_512_effective();")))
        self._must_fail("iq2xxs_tok512_effective ignores moe_iq2xxs_tok512_", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B, "return moe_iq2xxs_tok512_ && tok_rows_512_effective();",
                            "return tok_rows_512_effective();")))
        # Banner token missing or unwired to member instead of effective().
        self._must_fail("banner iq2xxs_tok512 token removed", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B, " iq2xxs_tok512=%d", "")))
        self._must_fail("banner wired to raw member instead of iq2xxs_tok512_effective()", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B, "int(iq2xxs_tok512_effective())", "int(moe_iq2xxs_tok512_)")))

        # hc_key() untouched: bit 26, bit 25 unconditioned by balanced/mxfp8, bit25 extra write, struct change.
        self._must_fail("hc_key new bit 26 write", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B,
                            "        if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);\n",
                            "        if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);\n        if (moe_iq2xxs_tok512_) k.quality_mode |= (1 << 26);\n")))
        self._must_fail("hc_key references iq2xxs_tok512 on bit 23", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B, "if (kv_fp4_) k.quality_mode |= (1 << 24);",
                            "if (kv_fp4_ && moe_iq2xxs_tok512_) k.quality_mode |= (1 << 24);")))
        self._must_fail("hc_key bit 25 rewritten with tok512 condition", tb_fixture(
            graph=self._mut(FIXTURE_GRAPH_B, "if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25);",
                            "if (balanced_mode_ && moe_iq2xxs_tok512_) k.quality_mode |= (1 << 25);")))
        self._must_fail("HostCacheKey struct field added", tb_fixture(
            hc=self._mut(FIXTURE_HC, "int quality_mode = 0;", "int quality_mode = 0;\n    int tok512_mode = 0;")))

    def test_track_b_on_disk(self) -> None:
        strict = ("--require-track-b" in sys.argv or os.environ.get("W47_REQUIRE_TRACK_B") == "1")
        mi = read_text_resilient(MOE_INT8_HEADER)
        graph = read_text_resilient(GRAPH_HEADER)
        hc = read_text_resilient(HC_HEADER)
        ep = read_text_resilient(EP_HEADER)
        present = track_b_present(mi, graph)
        if present or strict:
            errs = check_track_b(mi, graph, hc, ep_text=ep)
            self.assertEqual(errs, [], f"W47 Track-B contract violations ({len(errs)}): {errs}")
            print("TRACK_B_ON_DISK PASS: B70_DSV41_IQ2XXS_TOK512 strict contract verified", flush=True)
        else:
            print("TRACK_B_PENDING_SUMMARY: Wave-47 Track B B70_DSV41_IQ2XXS_TOK512 not yet on disk; "
                  "skipped on-disk Track B check (fixtures + mutation self-tests ran; "
                  "CI enforces via --require-track-b).", flush=True)

    def test_strict_flag_fails_closed_on_empty_inputs(self) -> None:
        # Proves checkers fail closed when a required track is absent (pure in-memory check, never touches disk state).
        self._must_fail("empty Track A header fails closed", check_track_a(""))
        self._must_fail("absent Track A flag fails closed on V1-only text",
                        check_track_a("inline constexpr int kMinGroupCap = 8;"))
        self._must_fail("empty Track B moe header fails closed", check_iq2xxs_moe(""))
        self._must_fail("empty Track B graph header fails closed", check_iq2xxs_graph("", ""))

    def test_test_file_self_hygiene(self) -> None:
        txt = Path(__file__).resolve().read_text(encoding="utf-8")
        self.assertNotIn("/" + "home/steve", txt, "test must not hardcode the operator home path")
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", txt), "test contains a Windows colon path")
        self.assertIsNone(re.search(r"(?:^|[\s`(=])/[^\s,|)`\"]*:[^\s,|)`\"]*", txt, flags=re.M),
                          "test contains a colon-containing absolute path")
        self.assertTrue(preproc_balanced(txt))
        for fx in (FIXTURE_HC, FIXTURE_PF_A, FIXTURE_PF_A_ALT, FIXTURE_MOE_INT8_B, FIXTURE_GRAPH_B):
            self.assertTrue(preproc_balanced(fx), "fixture preprocessor directives unbalanced")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    for flag, env in (("--require-track-a", "W47_REQUIRE_TRACK_A"),
                      ("--require-track-b", "W47_REQUIRE_TRACK_B")):
        while flag in args:
            os.environ[env] = "1"
            args.remove(flag)
    skip_missing = False
    while "--skip-missing" in args:
        args.remove("--skip-missing")
        skip_missing = True

    ra = os.environ.get("W47_REQUIRE_TRACK_A") == "1"
    rb = os.environ.get("W47_REQUIRE_TRACK_B") == "1"
    pf_present = track_a_present(read_text_resilient(LOSSLESS_MOE_PF_HEADER))
    tb_present = track_b_present(read_text_resilient(MOE_INT8_HEADER), read_text_resilient(GRAPH_HEADER))
    if ra and rb:
        print("W47 CPU mode: STRICT BOTH (--require-track-a --require-track-b): enforcing Track A and Track B on disk.", flush=True)
    elif ra or rb:
        print(f"W47 CPU mode: PARTIAL STRICT (require A={ra}, require B={rb}); other present track(s) strict, missing non-required skipped.", flush=True)
    elif pf_present and tb_present:
        print("W47 CPU mode: DEFAULT BOTH PRESENT -> running strict on-disk contracts for Track A AND Track B.", flush=True)
    else:
        mode_note = "explicit --skip-missing" if skip_missing else "default skip-missing"
        print(f"W47 CPU mode: {mode_note} (Track A present={pf_present}, Track B present={tb_present}); "
              "present tracks checked strictly, absent tracks reported pending.", flush=True)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W47CpuTests)
    # Allow running an individual unittest selector if passed after custom flags.
    if args:
        suite = unittest.defaultTestLoader.loadTestsFromNames(args, None)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(f"W47_CPU_TEST PASS (tests={result.testsRun}, failures=0, errors=0)", flush=True)
        return 0
    print(f"W47_CPU_TEST FAIL (tests={result.testsRun}, failures={len(result.failures)}, "
          f"errors={len(result.errors)})", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
