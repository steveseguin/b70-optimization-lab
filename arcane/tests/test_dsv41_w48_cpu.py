#!/usr/bin/env python3
"""Wave-48 CPU contract gates for DeepSeek-V4.1-Flash (Python stdlib + host g++ only; never SYCL/icpx/ocloc or GPU).

Track A (`deepseek41_mla_int8_fast.hpp`):
  - `ragged_h64_v3_enabled()` reads `B70_DSV41_MLA_RAGGED_H64_V3` default-true, exact `"0"` rollback
    (`s && s[0] == '0' && s[1] == '\\0'`), and returns `false` without `getenv` under `B70_XE_LPG` / `B70_SHARED_HOST_ONLY`.
  - `RaggedH64V3Kernel` uses `grf_size<128>` (or `grf128()`) and no `grf_size<256>`, `SLM == 131072u` (or inherits V1 SLM),
    and `split_barrier`; V1 `RaggedH64Kernel` remains intact.
  - `try_attend_and_update_window` dispatches `RaggedH64V3Kernel` gated on `ragged_h64_v3_enabled()`.
  - `xe2_dsv41_lossless_mla_fast.hpp` SHA-256 pinned to 7305a8497fe7e53828c9d0d7f329aa975bf9777ee54677e2d8dc8227442e6bd9.
  - `deepseek41_graph.hpp` adds zero new `HostCacheKey` bits (no new bit 26; W46 hc_key/struct remainder SHA pins intact).

Track B (`deepseek41_lossless_pf_fast.hpp`):
  - `slm_v2_enabled()` reads `B70_DSV41_LL_PF_SLM_V2` default-true exact `"0"` rollback, guarded under
    `B70_XE_LPG` / `B70_NO_FMA` / `INK_NO_FMA`, chained with `env_enabled()`.
  - `q5_slm_enabled()` reads `B70_DSV41_LL_PF_Q5_SLM` default-true exact `"0"` rollback, guarded identically,
    chained with `slm_v2_enabled()`.
  - `LlPfFastQ8V2Kernel` and `LlPfFastQ5V2Kernel` use `grf128()` / `grf_size<128>` (no `grf_size<256>`) and `split_barrier`;
    V1 `LlPfFastQ8Kernel` / `LlPfFastQ5Kernel` + `env_enabled()` + `q6k_env_enabled()` remain intact.
  - Host C++ semantics compiled with `g++ -std=c++20` (and `-DB70_SHARED_HOST_ONLY`, `-DB70_XE_LPG`) verifying exact `"0"`
    rollback, chaining, and macro disablement at runtime. Only host `g++` is ever invoked (never `icpx`/`ocloc`).

CLI:
  default            checks each track that is present on disk strictly; prints `PENDING` for absent tracks.
                     Fixture and negative mutation self-tests ALWAYS run (g++ self-test always runs too).
  --skip-missing     explicit spelling of default skip-missing behavior.
  --require-track-a  fail closed if Track A is missing on disk; enforce Track A on-disk contract.
  --require-track-b  fail closed if Track B is missing on disk; enforce Track B on-disk contract.
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[2]
MLA_INT8_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_mla_int8_fast.hpp"
LL_PF_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_lossless_pf_fast.hpp"
GRAPH_HEADER = ROOT / "arcane" / "src" / "models" / "deepseek41_graph.hpp"
HC_HEADER = ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"
MLA_FAST_KERNEL_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_lossless_mla_fast.hpp"

TRACK_A_ENV = "B70_DSV41_MLA_RAGGED_H64_V3"
SLM_V2_ENV = "B70_DSV41_LL_PF_SLM_V2"
Q5_SLM_ENV = "B70_DSV41_LL_PF_Q5_SLM"
LL_PF_FAST_ENV = "B70_DSV41_LL_PF_FAST"

# Wave-73C env-free Dsv41Plan hoist; zero device arithmetic changes per Astra audit.
EXPECTED_MLA_FAST_KERNEL_SHA256 = "5e08a89f99adc7671ee441cf1604f773f8c39b329415d0e03fa31e3d8971ff8d"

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


def _fn_active_in_full_header(text: str, fn_name: str, macro: str) -> dict | None:
    act = preprocess_active(text, {macro})
    return find_function(act, fn_name)


def _called_free_helper_has_split_barrier(text: str, ks: dict) -> bool:
    """True iff a helper function/method outside ks that ks calls uses split_barrier (member names excluded)."""
    struct_spans = [(s["start"], s["end"]) for s in find_structs(text)]
    member_defs = set(re.findall(
        r"\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\b|noexcept\b|SYCL_ESIMD_FUNCTION\b|override\b|\s)*\{",
        ks["inner"],
    ))
    call_names = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", ks["inner"])) - member_defs
    for fn in iter_functions(text):
        if any(lo < fn["start"] < hi for lo, hi in struct_spans):
            continue
        if fn["name"] in call_names and "split_barrier" in compact_code(fn["body"]):
            return True
    return False


def _check_default_true_exact_zero_fn(text: str, fn_name: str, env: str,
                                      false_macros: tuple[str, ...]) -> tuple[list[str], dict | None]:
    errs: list[str] = []
    f = find_function(text, fn_name)
    if f is None:
        return [f"{fn_name}() function not found"], None
    def_c = compact_code(preprocess_active(text[ f["start"]:f["end"] ], set()))
    if "getenv(" not in def_c or not default_true_exact_zero_getenv_ok(def_c, env):
        errs.append(f"{fn_name}() is not default-true with exact '\"0\"' rollback ({env}): {def_c[:160]}")
    for macro in false_macros:
        af = _fn_active_in_full_header(text, fn_name, macro)
        if af is None:
            errs.append(f"{fn_name}() missing/disappears unexpectedly under {macro} (expected inline function returning false)")
            continue
        ac = compact_code(af["inner"])
        if "returnfalse;" not in ac or "getenv(" in ac or f'"{env}"' in ac:
            errs.append(f"{fn_name}() under {macro} does not cleanly return false without getenv: {ac[:120]}")
    return errs, f


# ---------------------------------------------------------------------------
# Track A: B70_DSV41_MLA_RAGGED_H64_V3 RaggedH64V3Kernel.
# ---------------------------------------------------------------------------

def check_hc_unchanged(graph_text: str, hc_text: str) -> list[str]:
    errs: list[str] = []
    if not graph_text.strip():
        return ["deepseek41_graph.hpp empty/missing for HostCacheKey check"]
    errs.extend(w46.check_hc_key(
        graph_text, hc_text,
        require_bit25=True, require_mxfp8_cond=True,
    ))
    graph_nc = strip_cpp_comments(graph_text)
    if f'"{TRACK_A_ENV}"' in graph_nc:
        errs.append(f"{TRACK_A_ENV} must not be referenced in deepseek41_graph.hpp (HostCacheKey untouched)")
    try:
        hc_body = w46.extract_block_text(graph_text, "HostCacheKey hc_key()")
        hc_c = compact_code(hc_body).lower()
        if "ragged_h64_v3" in hc_c or "h64_v3" in hc_c:
            errs.append("hc_key() references ragged_h64_v3 (HostCacheKey must be unchanged)")
        for m in re.finditer(r"quality_mode\s*\|=\s*\(?\s*1u?\s*<<\s*(\d+)", hc_c):
            if int(m.group(1)) >= 26:
                errs.append(f"hc_key() adds new k.quality_mode bit {m.group(1)} >= 26")
    except AssertionError as e:
        errs.append(f"hc_key() extraction failed: {e}")
    return errs


def check_track_a(mla_text: str, graph_text: str = "", hc_text: str = "",
                  mla_kernel_sha: str = EXPECTED_MLA_FAST_KERNEL_SHA256,
                  check_graph: bool = True) -> list[str]:
    errs: list[str] = []
    if not mla_text.strip():
        return [f"deepseek41_mla_int8_fast.hpp empty/missing ({TRACK_A_ENV} required)"]
    if not preproc_balanced(mla_text):
        errs.append("deepseek41_mla_int8_fast.hpp preprocessor directives unbalanced")

    mla_c = compact_code(mla_text)
    if "grf_size<256>" in mla_c:
        errs.append("deepseek41_mla_int8_fast.hpp contains forbidden grf_size<256>")

    # 1. ragged_h64_v3_enabled() default-true exact-'0' and LPG / SHARED_HOST_ONLY false.
    f_errs, _ = _check_default_true_exact_zero_fn(
        mla_text, "ragged_h64_v3_enabled", TRACK_A_ENV,
        ("B70_XE_LPG", "B70_SHARED_HOST_ONLY"),
    )
    errs.extend(f_errs)

    # 2. V1 RaggedH64Kernel intact and V3 kernel grf128 / SLM 131072u / split_barrier.
    structs = find_structs(mla_text)
    v1 = next((s for s in structs if s["name"] == "RaggedH64Kernel"), None)
    if v1 is None:
        errs.append("V1 RaggedH64Kernel struct missing (rollback target gone)")
    else:
        v1_c = compact_code(v1["inner"])
        if "grf_size<128>" not in v1_c and "grf128()" not in v1_c:
            errs.append("V1 RaggedH64Kernel lost grf_size<128>/grf128()")
        if "131072" not in compact_code(v1["inner"] + " " + v1["body"][:400]):
            errs.append("V1 RaggedH64Kernel SLM 131072u invariant missing")

    v3 = next((s for s in structs if s["name"] == "RaggedH64V3Kernel"), None)
    if v3 is None:
        errs.append("RaggedH64V3Kernel struct not found")
    else:
        v3_c = compact_code(v3["inner"])
        hdr_c = compact_code(v3["body"][:v3["body"].index("{") + 1])
        has_grf128 = ("grf_size<128>" in v3_c or "grf128()" in v3_c
                      or ("grf_size<128>" not in v3_c and "grf128()" not in v3_c
                          and "get(" not in v3_c and "RaggedH64Kernel" in hdr_c and v1 is not None))
        if not has_grf128:
            errs.append(f"RaggedH64V3Kernel missing grf_size<128>/grf128(): {v3_c[:120]}")
        if "grf_size<256>" in v3_c:
            errs.append("RaggedH64V3Kernel contains forbidden grf_size<256>")

        slm_m = re.search(r"\bSLM\s*=\s*([^;]+);", v3["inner"])
        slm_ok = False
        if slm_m is not None:
            slm_expr = compact_code(slm_m.group(1))
            if slm_expr in ("131072", "131072u", "131072U", "RaggedH64Kernel::SLM", "Base::SLM", "V1::SLM"):
                slm_ok = (v1 is not None) or ("131072" in slm_expr)
            elif re.fullmatch(r"RaggedH64Kernel<[^>]*>::SLM", slm_expr) and v1 is not None:
                slm_ok = True
        elif "RaggedH64Kernel" in hdr_c and v1 is not None:
            # Inherits V1 SLM constant (which is static_asserted to 131072u).
            slm_ok = True
        if not slm_ok:
            errs.append("RaggedH64V3Kernel SLM is not exact 131072u nor exact V1::SLM alias")
        if "slm_init<SLM>()" not in v3_c and "slm_init<131072u>()" not in v3_c and "RaggedH64Kernel" not in hdr_c:
            errs.append("RaggedH64V3Kernel missing slm_init<SLM>()")

        # split_barrier directly in V3 struct or in a free helper it calls or a base class, with paired signal/wait.
        sb_ok = "split_barrier" in v3_c or _called_free_helper_has_split_barrier(mla_text, v3)
        if not sb_ok:
            for other in structs:
                if other["name"] in hdr_c and "split_barrier" in compact_code(other["inner"]):
                    sb_ok = True
                    break
        if not sb_ok:
            errs.append("RaggedH64V3Kernel does not use split_barrier")
        elif "split_barrier" in v3_c:
            has_sig = "split_barrier_action::signal" in v3_c or "signal()" in v3_c
            has_wait = "split_barrier_action::wait" in v3_c or "wait()" in v3_c
            if not (has_sig and has_wait):
                errs.append("RaggedH64V3Kernel split_barrier missing paired signal/wait")

    # 3. try_attend_and_update_window dispatches RaggedH64V3Kernel gated on ragged_h64_v3_enabled().
    tl = find_function(mla_text, "try_attend_and_update_window")
    if tl is None:
        errs.append("try_attend_and_update_window() not found")
    else:
        tl_body = tl["body"]
        tl_c = compact_code(tl_body)
        if "RaggedH64V3Kernel" not in tl_body:
            errs.append("try_attend_and_update_window() does not reference/dispatch RaggedH64V3Kernel")
        if "ragged_h64_v3_enabled()" not in tl_c:
            errs.append("try_attend_and_update_window() does not gate on ragged_h64_v3_enabled()")
        else:
            v3_positions = [m.start() for m in re.finditer(r"\bRaggedH64V3Kernel\b", tl_body)]
            dominated = False
            for pos in v3_positions:
                if any("ragged_h64_v3_enabled" in e["cond_c"] for e in enclosing_ifs(tl_body, pos)):
                    dominated = True
                    break
            if not dominated:
                # Fallback forms: ternary gated directly, or outer `if (ragged_h64_v3_enabled())` invoking a V3 helper/lambda.
                ternary_ok = bool(re.search(r"ragged_h64_v3_enabled\(\)\?[^;]*RaggedH64V3Kernel", tl_c)) or bool(
                    re.search(r"RaggedH64V3Kernel[^;]*:.*?ragged_h64_v3_enabled\(\)", tl_c))
                outer_if_ok = any("ragged_h64_v3_enabled" in e["cond_c"] for e in enclosing_ifs(tl_body, len(tl_body) - 2))
                if not (ternary_ok or outer_if_ok):
                    errs.append("RaggedH64V3Kernel in try_attend_and_update_window is not gated by ragged_h64_v3_enabled()")
        if "RaggedH64Kernel" not in tl_body:
            errs.append("V1 RaggedH64Kernel fallback no longer referenced in try_attend_and_update_window")
        # When the real header uses launch_h64 / kMaxCompRows, enforce exact guard + non-negated dispatch + V1 else fallback.
        if "launch_h64" in mla_text and "kMaxCompRows" in mla_text:
            lh = find_function(mla_text, "launch_h64")
            lh_c = compact_code(lh["body"]) if lh else tl_c
            if "n_comp<=V3::kMaxCompRows" not in lh_c:
                errs.append("RaggedH64V3 dispatch missing n_comp <= V3::kMaxCompRows 32-bit offset guard")
            if "!ragged_h64_v3_enabled()" in lh_c or "if(ragged_h64_v3_enabled()" not in lh_c:
                errs.append("RaggedH64V3 dispatch missing non-negated if (ragged_h64_v3_enabled() ...)")
            if "elseq.parallel_for(" not in lh_c and "else{q.parallel_for(" not in lh_c:
                errs.append("RaggedH64V3 dispatch missing else V1 parallel_for fallback")
        env_fn = find_function(mla_text, "ragged_h64_v3_enabled")
        if env_fn is not None and "return!on;" in compact_code(env_fn["body"]):
            errs.append("ragged_h64_v3_enabled() negates its return value")

    # 4. Hash-pinned xe2_dsv41_lossless_mla_fast.hpp untouched.
    if mla_kernel_sha != EXPECTED_MLA_FAST_KERNEL_SHA256:
        errs.append(f"xe2_dsv41_lossless_mla_fast.hpp SHA-256 mismatch: {mla_kernel_sha} != {EXPECTED_MLA_FAST_KERNEL_SHA256}")

    # 5. Zero new HostCacheKey bits in deepseek41_graph.hpp.
    if check_graph:
        errs.extend(check_hc_unchanged(graph_text, hc_text))
    return errs


def track_a_present(mla_text: str) -> bool:
    nc = strip_cpp_comments(mla_text)
    return f'"{TRACK_A_ENV}"' in nc or "RaggedH64V3Kernel" in nc or "ragged_h64_v3_enabled" in nc


# ---------------------------------------------------------------------------
# Track B: B70_DSV41_LL_PF_SLM_V2 / B70_DSV41_LL_PF_Q5_SLM V2 SLM kernels.
# ---------------------------------------------------------------------------

def _uses_split_barrier(text: str, ks: dict, structs: list[dict]) -> bool:
    ksc = compact_code(ks["inner"])
    hdr_c = compact_code(ks["body"][:ks["body"].index("{") + 1])
    if "split_barrier" in ksc:
        return True
    if _called_free_helper_has_split_barrier(text, ks):
        return True
    for other in structs:
        if other["name"] in hdr_c and "split_barrier" in compact_code(other["inner"]):
            return True
    return False


def _check_pf_env_fn(text: str, fn_name: str, env: str, chain_fn: str) -> list[str]:
    errs, _ = _check_default_true_exact_zero_fn(
        text, fn_name, env, ("B70_XE_LPG", "B70_NO_FMA", "INK_NO_FMA"),
    )
    f = find_function(text, fn_name)
    if f is not None:
        def_c = compact_code(preprocess_active(text[f["start"]:f["end"]], set()))
        if chain_fn + "()" not in def_c:
            errs.append(f"{fn_name}() is not chained with {chain_fn}(): {def_c[:140]}")
    return errs


def check_track_b(pf_text: str, run_cpp: bool = False) -> list[str]:
    errs: list[str] = []
    if not pf_text.strip():
        return [f"deepseek41_lossless_pf_fast.hpp empty/missing ({SLM_V2_ENV} required)"]
    if not preproc_balanced(pf_text):
        errs.append("deepseek41_lossless_pf_fast.hpp preprocessor directives unbalanced")

    pf_c = compact_code(pf_text)
    if "grf_size<256>" in pf_c:
        errs.append("deepseek41_lossless_pf_fast.hpp contains forbidden grf_size<256>")

    # 1. slm_v2_enabled() and q5_slm_enabled() flags, guards, and chaining.
    errs.extend(_check_pf_env_fn(pf_text, "slm_v2_enabled", SLM_V2_ENV, "env_enabled"))
    errs.extend(_check_pf_env_fn(pf_text, "q5_slm_enabled", Q5_SLM_ENV, "slm_v2_enabled"))

    # 2. V1 helpers and kernels remain intact.
    for fn_name in ("env_enabled", "q6k_env_enabled"):
        if find_function(pf_text, fn_name) is None:
            errs.append(f"V1 {fn_name}() helper missing")
    structs = find_structs(pf_text)
    for v1_name in ("LlPfFastQ8Kernel", "LlPfFastQ5Kernel"):
        if not any(s["name"] == v1_name for s in structs):
            errs.append(f"V1 {v1_name} struct missing (rollback target gone)")

    # 3. V2 kernels grf128/grf_size<128>, split_barrier, referenced in launch functions.
    all_fns = iter_functions(pf_text)
    for v2_name in ("LlPfFastQ8V2Kernel", "LlPfFastQ5V2Kernel"):
        ks = next((s for s in structs if s["name"] == v2_name), None)
        if ks is None:
            errs.append(f"{v2_name} struct not found")
            continue
        ksc = compact_code(ks["inner"])
        if "grf_size<128>" not in ksc and "grf128()" not in ksc:
            errs.append(f"{v2_name} missing grf128() / grf_size<128>")
        if "grf_size<256>" in ksc:
            errs.append(f"{v2_name} contains forbidden grf_size<256>")
        if not _uses_split_barrier(pf_text, ks, structs):
            errs.append(f"{v2_name} does not use split_barrier")
        if not any(v2_name in f["body"] for f in all_fns):
            errs.append(f"{v2_name} is never referenced/launched from any function body")

    # V1 Q8/Q5 kernels still referenced in function bodies (V1 fallback not deleted).
    for v1_name in ("LlPfFastQ8Kernel", "LlPfFastQ5Kernel"):
        if any(s["name"] == v1_name for s in structs) and not any(v1_name in f["body"] for f in all_fns):
            errs.append(f"V1 {v1_name} no longer referenced from any function body (V1 fallback gone)")

    if run_cpp and not errs:
        errs.extend(_compiled_slm_flag_errors(pf_text))
    return errs


def track_b_present(pf_text: str) -> bool:
    nc = strip_cpp_comments(pf_text)
    return (f'"{SLM_V2_ENV}"' in nc or f'"{Q5_SLM_ENV}"' in nc
            or "LlPfFastQ8V2Kernel" in nc or "slm_v2_enabled" in nc)


# ---------------------------------------------------------------------------
# Host g++ standalone C++ check (never touches SYCL/icpx/ocloc/GPU).
# ---------------------------------------------------------------------------

_CPP_HARNESS_MAIN = r"""
int main() {
    std::printf("slm_v2=%d q5=%d\n", slm_v2_enabled() ? 1 : 0, q5_slm_enabled() ? 1 : 0);
    return 0;
}
"""


def _extract_verbatim_fn_cpp(text: str, name: str) -> str:
    f = find_function(text, name)
    if f is None:
        raise ValueError(f"function {name}() not found for C++ extraction")
    return "inline bool " + text[f["start"]:f["end"]].strip() + "\n"


def _compiled_slm_flag_errors(pf_text: str) -> list[str]:
    """Compile extracted flag functions with host `g++ -std=c++20` and check runtime env/macro behavior."""
    errs: list[str] = []
    gpp = shutil.which("g++") or shutil.which("c++")
    if not gpp:
        return ["host g++ compiler not found for standalone flag semantics check"]
    try:
        env_fn = _extract_verbatim_fn_cpp(pf_text, "env_enabled")
        slm_fn = _extract_verbatim_fn_cpp(pf_text, "slm_v2_enabled")
        q5_fn = _extract_verbatim_fn_cpp(pf_text, "q5_slm_enabled")
    except ValueError as e:
        return [f"C++ extraction failed: {e}"]

    src = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + env_fn + slm_fn + q5_fn + _CPP_HARNESS_MAIN
    )

    normal_cases = [
        ({}, (1, 1)),
        ({SLM_V2_ENV: "0"}, (0, 0)),
        ({Q5_SLM_ENV: "0"}, (1, 0)),
        ({SLM_V2_ENV: "0", Q5_SLM_ENV: "0"}, (0, 0)),
        ({SLM_V2_ENV: "00"}, (1, 1)),
        ({SLM_V2_ENV: "0abc"}, (1, 1)),
        ({SLM_V2_ENV: "false"}, (1, 1)),
        ({Q5_SLM_ENV: "00"}, (1, 1)),
        ({Q5_SLM_ENV: "0x"}, (1, 1)),
        ({LL_PF_FAST_ENV: "0"}, (0, 0)),
        ({LL_PF_FAST_ENV: "0", SLM_V2_ENV: "1"}, (0, 0)),
    ]
    disabled_cases = [
        ({}, (0, 0)),
        ({SLM_V2_ENV: "1", Q5_SLM_ENV: "1"}, (0, 0)),
        ({SLM_V2_ENV: "1", Q5_SLM_ENV: "0"}, (0, 0)),
        ({SLM_V2_ENV: "0"}, (0, 0)),
    ]

    base_env = {k: v for k, v in os.environ.items()
                if k not in (SLM_V2_ENV, Q5_SLM_ENV, LL_PF_FAST_ENV)}
    # Note: B70_SHARED_HOST_ONLY is the standalone host-only build switch (SYCL structs compiled out);
    # env_enabled() itself is guarded by B70_XE_LPG / B70_NO_FMA / INK_NO_FMA, so exact-"0" behavior holds there too.
    macro_configs = [
        ("default", [], normal_cases),
        ("B70_SHARED_HOST_ONLY", ["-DB70_SHARED_HOST_ONLY"], normal_cases),
        ("B70_XE_LPG", ["-DB70_XE_LPG"], disabled_cases),
        ("B70_NO_FMA", ["-DB70_NO_FMA"], disabled_cases),
    ]

    with tempfile.TemporaryDirectory(prefix="w48_pf_slm_gpp_") as td:
        tdp = Path(td)
        src_path = tdp / "flag_check.cpp"
        src_path.write_text(src, encoding="utf-8")
        for label, flags, cases in macro_configs:
            exe_path = tdp / f"check_{label}"
            cmd = [gpp, "-std=c++20", *flags, str(src_path), "-o", str(exe_path)]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
            except subprocess.TimeoutExpired:
                errs.append(f"g++ compile timed out under {label}")
                continue
            if r.returncode != 0:
                errs.append(f"g++ -std=c++20 compile failed under {label}: {r.stderr.strip()[:400]}")
                continue
            for extra_env, want in cases:
                env = dict(base_env)
                env.update(extra_env)
                try:
                    rr = subprocess.run([str(exe_path)], capture_output=True, text=True,
                                        timeout=10, env=env)
                except subprocess.TimeoutExpired:
                    errs.append(f"compiled flag binary timed out under {label} env={extra_env}")
                    continue
                out = rr.stdout.strip()
                m = re.fullmatch(r"slm_v2=(\d) q5=(\d)", out)
                if rr.returncode != 0 or not m:
                    errs.append(f"compiled flag binary bad output under {label} env={extra_env}: "
                                f"rc={rr.returncode} out={out!r} err={rr.stderr.strip()[:160]!r}")
                    continue
                got = (int(m.group(1)), int(m.group(2)))
                if got != want:
                    errs.append(f"C++ runtime flag mismatch under {label} env={extra_env}: got {got}, want {want}")
    return errs


# ---------------------------------------------------------------------------
# Self-contained clean fixtures (independent of on-disk Track A/B landing order).
# ---------------------------------------------------------------------------

FIXTURE_MLA_A = r"""
#pragma once
#include <cstdlib>
struct RaggedH64Kernel {
    static constexpr unsigned TH = 32;
    static constexpr uint32_t SLM = 131072u;
    static_assert(SLM == 131072u);
    auto get(int) const { return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>}; }
    void run() const { es::slm_init<SLM>(); }
};

inline bool ragged_h64_v3_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_MLA_RAGGED_H64_V3");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
#endif
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
struct RaggedH64V3Kernel {
    static constexpr uint32_t SLM = 131072u;
    auto get(int) const { return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>}; }
    void run() const {
        at::es::slm_init<SLM>();
        esx::split_barrier<esx::split_barrier_action::signal>();
        esx::split_barrier<esx::split_barrier_action::wait>();
    }
};
#endif

inline bool try_attend_and_update_window(sycl::queue& q, int M, int blocks) {
    if (M < 32) return false;
    if (ragged_h64_v3_enabled()) {
        using K = RaggedH64V3Kernel;
        q.parallel_for(sycl::nd_range<2>{{size_t(blocks), K::TH}, {1, K::TH}}, K{});
        return true;
    }
    using K = RaggedH64Kernel;
    q.parallel_for(sycl::nd_range<2>{{size_t(blocks), K::TH}, {1, K::TH}}, K{});
    return true;
}
"""

# Alternative clean Track A form: inherits V1 SLM and uses grf128() helper and ternary/lambda dispatch.
FIXTURE_MLA_A_ALT = r"""
#pragma once
inline auto grf128() {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
}
struct RaggedH64Kernel {
    static constexpr uint32_t SLM = 131072u;
    static_assert(SLM == 131072u);
    auto get(int) const { return grf128(); }
};
inline bool ragged_h64_v3_enabled() noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    return false;
#else
    const char* s = std::getenv("B70_DSV41_MLA_RAGGED_H64_V3");
    static const bool on = !(s && s[0] == '0' && s[1] == 0);
    return on;
#endif
}
struct RaggedH64V3Kernel : RaggedH64Kernel {
    auto get(int) const { return grf128(); }
    void run() const { esx::split_barrier<esx::split_barrier_action::signal>(); esx::split_barrier<esx::split_barrier_action::wait>(); }
};
inline bool try_attend_and_update_window(sycl::queue& q, int blocks) {
    if (blocks <= 0) return false;
    if (ragged_h64_v3_enabled()) {
        const auto launch_v3 = [&]() {
            RaggedH64V3Kernel k{};
            q.parallel_for(size_t(blocks), k);
        };
        launch_v3();
        return true;
    }
    q.parallel_for(size_t(blocks), RaggedH64Kernel{});
    return true;
}
"""

FIXTURE_PF_B = r"""
#pragma once
#include <cstdlib>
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
inline bool slm_v2_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_PF_SLM_V2");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on && env_enabled();
#endif
}
inline bool q5_slm_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_PF_Q5_SLM");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on && slm_v2_enabled();
#endif
}

inline auto grf128() {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
}

struct LlPfFastQ8Kernel {
    auto get(int) const { return grf128(); }
};
struct LlPfFastQ5Kernel {
    auto get(int) const { return grf128(); }
};

struct LlPfFastQ8V2Kernel {
    auto get(int) const { return grf128(); }
    void run() const {
        esx::split_barrier<esx::split_barrier_action::signal>();
        esx::split_barrier<esx::split_barrier_action::wait>();
    }
};
struct LlPfFastQ5V2Kernel {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void run() const {
        esx::split_barrier<esx::split_barrier_action::signal>();
        esx::split_barrier<esx::split_barrier_action::wait>();
    }
};

template <class Q>
void submit_q8(Q& q, int n) {
    if (slm_v2_enabled()) {
        q.parallel_for(size_t(n), LlPfFastQ8V2Kernel{});
    } else {
        q.parallel_for(size_t(n), LlPfFastQ8Kernel{});
    }
}
template <class Q>
void submit_q5(Q& q, int n) {
    if (q5_slm_enabled()) {
        q.parallel_for(size_t(n), LlPfFastQ5V2Kernel{});
    } else {
        q.parallel_for(size_t(n), LlPfFastQ5Kernel{});
    }
}
"""


# ---------------------------------------------------------------------------
# Unittests: on-disk contracts (present/strict aware) + negative mutation self-tests.
# ---------------------------------------------------------------------------

class DeepSeek41W48CpuTests(unittest.TestCase):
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
        for name, fx in (("main", FIXTURE_MLA_A), ("alt_inherit_ternary_lambda", FIXTURE_MLA_A_ALT)):
            errs = check_track_a(fx, check_graph=False)
            self.assertEqual(errs, [], f"clean Track A fixture {name} failed: {errs}")

        env_fn_old = "return !(s && s[0] == '0' && s[1] == '\\0');"
        self._must_fail("env flag default false", check_track_a(
            self._mut(FIXTURE_MLA_A, env_fn_old, "return s != nullptr;"), check_graph=False))
        self._must_fail("env flag non-exact prefix '0' rollback", check_track_a(
            self._mut(FIXTURE_MLA_A, env_fn_old, "return !(s && s[0] == '0');"), check_graph=False))
        self._must_fail("env flag default inverted", check_track_a(
            self._mut(FIXTURE_MLA_A, "const char* s = std::getenv(\"B70_DSV41_MLA_RAGGED_H64_V3\");",
                      "const char* s = std::getenv(\"B70_DSV41_WRONG_ENV\");"), check_graph=False))
        self._must_fail("ragged_h64_v3_enabled missing LPG guard", check_track_a(
            self._mut(FIXTURE_MLA_A, "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)\n    return false;",
                      "#if defined(B70_SHARED_HOST_ONLY)\n    return false;"), check_graph=False))
        self._must_fail("ragged_h64_v3_enabled missing SHARED_HOST_ONLY guard", check_track_a(
            self._mut(FIXTURE_MLA_A, "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)\n    return false;",
                      "#if defined(B70_XE_LPG)\n    return false;"), check_graph=False))
        self._must_fail("ragged_h64_v3_enabled returns true under LPG", check_track_a(
            self._mut(FIXTURE_MLA_A, "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)\n    return false;",
                      "#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)\n    return true;"), check_graph=False))

        self._must_fail("V3 grf_size<128> replaced with grf64", check_track_a(
            self._mut(FIXTURE_MLA_A,
                      "struct RaggedH64V3Kernel {\n    static constexpr uint32_t SLM = 131072u;\n    auto get(int) const { return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>}; }",
                      "struct RaggedH64V3Kernel {\n    static constexpr uint32_t SLM = 131072u;\n    auto get(int) const { return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<64>}; }"),
            check_graph=False))
        self._must_fail("V3 grf_size<256> forbidden", check_track_a(
            self._mut(FIXTURE_MLA_A, "sycl::ext::intel::experimental::grf_size<128>}; }\n    void run() const {\n        at::es::slm_init<SLM>();\n        esx::split_barrier",
                      "sycl::ext::intel::experimental::grf_size<256>}; }\n    void run() const {\n        at::es::slm_init<SLM>();\n        esx::split_barrier"),
            check_graph=False))
        self._must_fail("V3 SLM wrong size 98304u", check_track_a(
            self._mut(FIXTURE_MLA_A, "static constexpr uint32_t SLM = 131072u;\n    auto get",
                      "static constexpr uint32_t SLM = 98304u;\n    auto get"), check_graph=False))
        self._must_fail("V3 split_barrier removed", check_track_a(
            self._mut(FIXTURE_MLA_A,
                      "        esx::split_barrier<esx::split_barrier_action::signal>();\n        esx::split_barrier<esx::split_barrier_action::wait>();\n",
                      "        es::barrier();\n"),
            check_graph=False))
        self._must_fail("V3 split_barrier and helper call absent", check_track_a(
            self._mut(FIXTURE_MLA_A,
                      "    void run() const {\n        at::es::slm_init<SLM>();\n        esx::split_barrier<esx::split_barrier_action::signal>();\n        esx::split_barrier<esx::split_barrier_action::wait>();\n    }",
                      "    void run() const { at::es::slm_init<SLM>(); do_work_no_barrier(); }\n    void do_work_no_barrier() const {}"),
            check_graph=False))
        self._must_fail("V1 RaggedH64Kernel removed", check_track_a(
            self._mut(FIXTURE_MLA_A, "struct RaggedH64Kernel {", "struct RaggedH64KernelRenamed {"),
            check_graph=False))
        self._must_fail("V3 dispatch ungated (if true)", check_track_a(
            self._mut(FIXTURE_MLA_A, "    if (ragged_h64_v3_enabled()) {", "    if (true) {"),
            check_graph=False))
        self._must_fail("V3 never dispatched in try_attend_and_update_window", check_track_a(
            self._mut(FIXTURE_MLA_A, "using K = RaggedH64V3Kernel;", "using K = RaggedH64Kernel;"),
            check_graph=False))
        self._must_fail("V1 fallback removed from try_attend_and_update_window", check_track_a(
            self._mut(FIXTURE_MLA_A, "    using K = RaggedH64Kernel;\n", ""),
            check_graph=False))
        self._must_fail("hash pin mismatch on lossless MLA kernel header", check_track_a(
            FIXTURE_MLA_A, mla_kernel_sha="0" * 64, check_graph=False))

    def test_hc_key_unchanged_on_disk_and_mutations(self) -> None:
        graph = read_text_resilient(GRAPH_HEADER)
        hc = read_text_resilient(HC_HEADER)
        self.assertTrue(graph and hc, "graph and host cache headers must exist on disk")
        self.assertEqual(check_hc_unchanged(graph, hc), [])
        # Negative mutations on real graph text (in-memory only).
        bad26 = self._mut(graph, "k.quality_mode |= (1 << 25);",
                          "k.quality_mode |= (1 << 25);\n        if (balanced_mode_) k.quality_mode |= (1 << 26);")
        self._must_fail("hc_key adds quality_mode bit 26", check_hc_unchanged(bad26, hc))
        bad_env = self._mut(graph, "HostCacheKey k = hc_glue::make_key(false);",
                            f'HostCacheKey k = hc_glue::make_key(false); if (std::getenv("{TRACK_A_ENV}")) k.quality_mode |= 2;')
        self._must_fail("graph references MLA V3 env flag", check_hc_unchanged(bad_env, hc))
        bad_struct = self._mut(hc, "struct HostCacheKey", "struct HostCacheKeyX", count=1)
        self._must_fail("HostCacheKey struct renamed", check_hc_unchanged(graph, bad_struct))

    def test_track_a_on_disk(self) -> None:
        strict = ("--require-track-a" in sys.argv or os.environ.get("W48_REQUIRE_TRACK_A") == "1")
        mla = read_text_resilient(MLA_INT8_HEADER)
        present = track_a_present(mla)
        if present or strict:
            graph = read_text_resilient(GRAPH_HEADER)
            hc = read_text_resilient(HC_HEADER)
            khdr = MLA_FAST_KERNEL_HEADER
            sha = sha256_bytes(khdr.read_bytes()) if khdr.is_file() else "MISSING"
            errs = check_track_a(mla, graph, hc, mla_kernel_sha=sha, check_graph=True)
            self.assertEqual(errs, [], f"W48 Track-A contract violations ({len(errs)}): {errs}")
            print("TRACK_A_ON_DISK PASS: B70_DSV41_MLA_RAGGED_H64_V3 strict contract verified", flush=True)
        else:
            print("TRACK_A_PENDING: Wave-48 Track A B70_DSV41_MLA_RAGGED_H64_V3 not yet on disk; "
                  "skipped on-disk Track A check (fixtures + mutation self-tests ran; "
                  "CI enforces via --require-track-a).", flush=True)

    # -- Track B ------------------------------------------------------------

    def test_track_b_clean_fixture_and_mutations(self) -> None:
        errs = check_track_b(FIXTURE_PF_B)
        self.assertEqual(errs, [], f"clean Track B fixture failed: {errs}")

        slm_ret = ('const char* s = std::getenv("B70_DSV41_LL_PF_SLM_V2");\n'
                   "        return !(s && s[0] == '0' && s[1] == '\\0');\n    }();\n    return on && env_enabled();")
        self._must_fail("slm_v2 non-exact '0' prefix rollback", check_track_b(self._mut(
            FIXTURE_PF_B, slm_ret,
            'const char* s = std::getenv("B70_DSV41_LL_PF_SLM_V2");\n'
            "        return !(s && s[0] == '0');\n    }();\n    return on && env_enabled();")))
        self._must_fail("slm_v2 default false", check_track_b(self._mut(
            FIXTURE_PF_B, slm_ret,
            'const char* s = std::getenv("B70_DSV41_LL_PF_SLM_V2");\n'
            "        return s && s[0] == '1';\n    }();\n    return on && env_enabled();")))
        self._must_fail("slm_v2 not chained with env_enabled()", check_track_b(self._mut(
            FIXTURE_PF_B, "return on && env_enabled();\n#endif\n}\ninline bool q5_slm_enabled",
            "return on;\n#endif\n}\ninline bool q5_slm_enabled")))
        self._must_fail("slm_v2 missing B70_NO_FMA guard", check_track_b(self._mut(
            FIXTURE_PF_B, "#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)\n    return false;\n#else\n    static const bool on = [] {\n        const char* s = std::getenv(\"B70_DSV41_LL_PF_SLM_V2\");",
            "#if defined(B70_XE_LPG) || defined(INK_NO_FMA)\n    return false;\n#else\n    static const bool on = [] {\n        const char* s = std::getenv(\"B70_DSV41_LL_PF_SLM_V2\");")))
        self._must_fail("slm_v2 missing INK_NO_FMA guard", check_track_b(self._mut(
            FIXTURE_PF_B, "#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)\n    return false;\n#else\n    static const bool on = [] {\n        const char* s = std::getenv(\"B70_DSV41_LL_PF_SLM_V2\");",
            "#if defined(B70_XE_LPG) || defined(B70_NO_FMA)\n    return false;\n#else\n    static const bool on = [] {\n        const char* s = std::getenv(\"B70_DSV41_LL_PF_SLM_V2\");")))

        self._must_fail("q5_slm not chained with slm_v2_enabled()", check_track_b(self._mut(
            FIXTURE_PF_B, "return on && slm_v2_enabled();", "return on;")))
        self._must_fail("q5_slm default false", check_track_b(self._mut(
            FIXTURE_PF_B,
            "const char* s = std::getenv(\"B70_DSV41_LL_PF_Q5_SLM\");\n        return !(s && s[0] == '0' && s[1] == '\\0');",
            "const char* s = std::getenv(\"B70_DSV41_LL_PF_Q5_SLM\");\n        return s != nullptr;")))
        self._must_fail("q5_slm missing LPG guard", check_track_b(self._mut(
            FIXTURE_PF_B, "#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)\n    return false;\n#else\n    static const bool on = [] {\n        const char* s = std::getenv(\"B70_DSV41_LL_PF_Q5_SLM\");",
            "#if defined(B70_NO_FMA) || defined(INK_NO_FMA)\n    return false;\n#else\n    static const bool on = [] {\n        const char* s = std::getenv(\"B70_DSV41_LL_PF_Q5_SLM\");")))

        self._must_fail("LlPfFastQ8V2Kernel missing grf128/grf128", check_track_b(self._mut(
            FIXTURE_PF_B,
            "struct LlPfFastQ8V2Kernel {\n    auto get(int) const { return grf128(); }",
            "struct LlPfFastQ8V2Kernel {\n    auto get(int) const { return grf64(); }")))
        self._must_fail("LlPfFastQ8V2Kernel grf_size<256>", check_track_b(self._mut(
            FIXTURE_PF_B,
            "struct LlPfFastQ5V2Kernel {\n    auto get(sycl::ext::oneapi::experimental::properties_tag) const {\n        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};",
            "struct LlPfFastQ5V2Kernel {\n    auto get(sycl::ext::oneapi::experimental::properties_tag) const {\n        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};")))
        self._must_fail("LlPfFastQ5V2Kernel split_barrier removed", check_track_b(self._mut(
            FIXTURE_PF_B,
            "        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};\n    }\n    void run() const {\n        esx::split_barrier<esx::split_barrier_action::signal>();\n        esx::split_barrier<esx::split_barrier_action::wait>();\n    }",
            "        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};\n    }\n    void run() const { es::barrier(); }")))
        self._must_fail("V1 LlPfFastQ8Kernel struct removed", check_track_b(self._mut(
            FIXTURE_PF_B, "struct LlPfFastQ8Kernel {", "struct LlPfFastQ8KernelOld {")))
        self._must_fail("V1 LlPfFastQ5Kernel struct removed", check_track_b(self._mut(
            FIXTURE_PF_B, "struct LlPfFastQ5Kernel {", "struct LlPfFastQ5KernelOld {")))
        self._must_fail("q6k_env_enabled removed", check_track_b(self._mut(
            FIXTURE_PF_B, "inline bool q6k_env_enabled() noexcept", "inline bool q6k_env_enabled_old() noexcept")))
        self._must_fail("V2 Q5 kernel never launched from function", check_track_b(self._mut(
            FIXTURE_PF_B, "q.parallel_for(size_t(n), LlPfFastQ5V2Kernel{});",
            "q.parallel_for(size_t(n), LlPfFastQ5Kernel{});")))

    def test_track_b_compiled_host_cpp_semantics(self) -> None:
        # Runs the real g++ -std=c++20 harness on clean fixture and on broken fixtures (ZERO GPU / icpx).
        self.assertEqual(_compiled_slm_flag_errors(FIXTURE_PF_B), [])

        prefix_zero = self._mut(
            FIXTURE_PF_B,
            "const char* s = std::getenv(\"B70_DSV41_LL_PF_SLM_V2\");\n        return !(s && s[0] == '0' && s[1] == '\\0');",
            "const char* s = std::getenv(\"B70_DSV41_LL_PF_SLM_V2\");\n        return !(s && s[0] == '0');")
        self._must_fail("compiled C++ catches non-exact '0' rollback ('00'/'0abc')",
                        _compiled_slm_flag_errors(prefix_zero))

        lpg_broken = self._mut(
            FIXTURE_PF_B,
            "#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)",
            "#if defined(B70_NO_FMA) || defined(INK_NO_FMA)",
            count=4)
        self._must_fail("compiled C++ catches missing B70_XE_LPG false guard",
                        _compiled_slm_flag_errors(lpg_broken))


    def test_track_b_on_disk(self) -> None:
        strict = ("--require-track-b" in sys.argv or os.environ.get("W48_REQUIRE_TRACK_B") == "1")
        pf = read_text_resilient(LL_PF_HEADER)
        present = track_b_present(pf)
        if present or strict:
            errs = check_track_b(pf, run_cpp=True)
            self.assertEqual(errs, [], f"W48 Track-B contract violations ({len(errs)}): {errs}")
            print("TRACK_B_ON_DISK PASS: B70_DSV41_LL_PF_SLM_V2 / B70_DSV41_LL_PF_Q5_SLM strict contract verified",
                  flush=True)
        else:
            print("TRACK_B_PENDING: Wave-48 Track B B70_DSV41_LL_PF_SLM_V2 / B70_DSV41_LL_PF_Q5_SLM not yet on disk; "
                  "skipped on-disk Track B check (fixtures + mutation self-tests + host g++ self-test ran; "
                  "CI enforces via --require-track-b).", flush=True)

    def test_strict_flag_fails_closed_on_empty_inputs(self) -> None:
        self._must_fail("empty Track A header fails closed",
                        check_track_a("", check_graph=False))
        self._must_fail("V1-only Track A text fails closed",
                        check_track_a("struct RaggedH64Kernel { static constexpr uint32_t SLM = 131072u; };",
                                      check_graph=False))
        self._must_fail("empty Track B header fails closed", check_track_b("", run_cpp=True))
        self._must_fail("V1-only Track B text fails closed",
                        check_track_b("inline bool env_enabled() noexcept { return true; }"
                                      "inline bool q6k_env_enabled() noexcept { return true; }"))

    def test_test_file_self_hygiene(self) -> None:
        txt = Path(__file__).resolve().read_text(encoding="utf-8")
        self.assertNotIn("/" + "home/", txt, "test must not contain absolute home directory paths")
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", txt), "test contains a Windows colon path")
        self.assertIsNone(re.search(r"(?:^|[\s`(=,\"'])/[^\s,|)`\"']*:[^\s,|)`\"']*", txt, flags=re.M),
                          "test contains a colon-containing absolute path")
        self.assertTrue(preproc_balanced(txt))
        for fx in (FIXTURE_MLA_A, FIXTURE_MLA_A_ALT, FIXTURE_PF_B):
            self.assertTrue(preproc_balanced(fx), "fixture preprocessor directives unbalanced")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    for flag, env in (("--require-track-a", "W48_REQUIRE_TRACK_A"),
                      ("--require-track-b", "W48_REQUIRE_TRACK_B")):
        while flag in args:
            os.environ[env] = "1"
            args.remove(flag)
    skip_missing = False
    while "--skip-missing" in args:
        args.remove("--skip-missing")
        skip_missing = True

    ra = os.environ.get("W48_REQUIRE_TRACK_A") == "1"
    rb = os.environ.get("W48_REQUIRE_TRACK_B") == "1"
    ta_present = track_a_present(read_text_resilient(MLA_INT8_HEADER))
    tb_present = track_b_present(read_text_resilient(LL_PF_HEADER))
    if ra and rb:
        print("W48 CPU mode: STRICT BOTH (--require-track-a --require-track-b): enforcing Track A and Track B on disk.",
              flush=True)
    elif ra or rb:
        print(f"W48 CPU mode: PARTIAL STRICT (require A={ra}, require B={rb}); "
              "other present track(s) strict, missing non-required PENDING.", flush=True)
    elif ta_present and tb_present:
        print("W48 CPU mode: DEFAULT BOTH PRESENT -> running strict on-disk contracts for Track A AND Track B.",
              flush=True)
    else:
        mode_note = "explicit --skip-missing" if skip_missing else "default skip-missing"
        print(f"W48 CPU mode: {mode_note} (Track A present={ta_present}, Track B present={tb_present}); "
              "present tracks checked strictly, absent tracks PENDING.", flush=True)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W48CpuTests)
    if args:
        suite = unittest.defaultTestLoader.loadTestsFromNames(args, None)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(f"W48_CPU_TEST PASS (tests={result.testsRun}, failures=0, errors=0)", flush=True)
        return 0
    print(f"W48_CPU_TEST FAIL (tests={result.testsRun}, failures={len(result.failures)}, "
          f"errors={len(result.errors)})", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
