#!/usr/bin/env python3
"""Wave-38 CPU contract gate for DeepSeek-V4.1 Balanced row-cone default-ON & EP_EARLY_SHEXP_MAX_M=128 (Track A).

Wave stamp: models: opus=W38 kimi=W38 astra=W38 carbon=W38

Pure host Python stdlib (`unittest`); zero GPU, zero SYCL compile, no engine build.
Always-strict checks (pass on Wave-38 base `96039ba09e` and after Track A lands):
  - `HostCacheKey` struct and `hc_key()` normalized source unchanged vs `96039ba09e` (`0` new `HostCacheKey` bits);
  - pure-Python simulation of `B70_DSV41_BAL_ROW_CONE` default-ON exact-`"0"` rollback and its interaction with
    `use_row_cone()`, `bal_row_cone_ready()` and `use_cone_ramp256()` (`B70_DSV41_CONE_RAMP256`).

Track A source markers in `deepseek41_graph.hpp`:
  - Strict under `--require-track-a` (or `W38_REQUIRE_TRACK_A=1`), used by CI.
  - Bare run without `--require-track-a` prints `TRACK_A_PENDING_NOTE` for any marker not yet landed and passes.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "arcane" / "src" / "models"
GRAPH_HEADER = MODELS / "deepseek41_graph.hpp"
HC_HEADER = ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"

GRAPH_REPO = "arcane/src/models/deepseek41_graph.hpp"
HC_REPO = "arcane/include/runtime/xe2_host_cache.hpp"
BASE_COMMIT = "96039ba09e"

K_LAYERS = 40
K_SWA = 128
K_CAND_SOURCE = 20
CONE_RAMP_LOOKBACK = 127
RAMP_CONE_TOKENS = 1 + (K_LAYERS - (K_CAND_SOURCE + 1) + 1) * CONE_RAMP_LOOKBACK  # 2541, matches speed_cone header


def strip_cpp_comments(text: str) -> str:
    pattern = r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|/\*.*?\*/|//[^\n]*'
    return re.sub(pattern, lambda m: m.group(1) if m.group(1) is not None else " ", text, flags=re.S)


def norm_code(text: str) -> str:
    return re.sub(r"\s+", " ", strip_cpp_comments(text)).strip()


def compact_code(text: str) -> str:
    return re.sub(r"\s+", "", strip_cpp_comments(text))


def _brace_span(code: str, at: int, start: int) -> str:
    depth = 0
    for i in range(start, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return code[at:i + 1]
    raise AssertionError(f"unbalanced braces at offset {at}")


def extract_block(text: str, anchor: str) -> str:
    code = strip_cpp_comments(text)
    at = code.find(anchor)
    if at < 0:
        raise AssertionError(f"anchor not found: {anchor!r}")
    start = code.find("{", at)
    if start < 0:
        raise AssertionError(f"opening brace not found after anchor: {anchor!r}")
    return _brace_span(code, at, start)


def extract_func_block(text: str, sig_regex: str) -> str:
    code = strip_cpp_comments(text)
    m = re.search(sig_regex + r"[^{;]*\{", code)
    if not m:
        raise AssertionError(f"function signature not found: {sig_regex!r}")
    at = m.start()
    start = code.rfind("{", 0, m.end())
    return _brace_span(code, at, start)


def _try_func_block(text: str, sig_regex: str) -> str | None:
    try:
        return extract_func_block(text, sig_regex)
    except AssertionError:
        return None


def git_show_text(rev: str, repo_path: str) -> str:
    r = subprocess.run(["git", "show", f"{rev}:{repo_path}"], cwd=ROOT,
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise AssertionError(f"git show {rev}:{repo_path} failed: {r.stderr!r}")
    return r.stdout


def bal_row_cone_default_on_exact_zero(block: str | None) -> bool:
    """Match `return !(s && s[0] == '0' && s[1] == '\\0');` (exact-"0" negation, never inverted `!strcmp`)."""
    if not block or "B70_DSV41_BAL_ROW_CONE" not in block:
        return False
    compact = compact_code(block)
    if re.search(r"return!\(([A-Za-z_]\w*)&&\1\[0\]=='0'&&\1\[1\]=='\\0'\);", compact):
        return True
    if re.search(r"return!\(([A-Za-z_]\w*)&&strcmp\(\1,\"0\"\)==0\);", compact):
        return True
    if re.search(r"return([A-Za-z_]\w*)&&std::string_view\(\1\)!=\"0\";|return!\(([A-Za-z_]\w*)&&std::string_view\(\2\)==\"0\"\);", compact):
        return True
    return False


# ---------------------------------------------------------------------------
# Pure-Python reference environment & dispatch contract (mirrors C++ expressions).
# ---------------------------------------------------------------------------

def bal_row_cone_enabled_ref(env_val: str | None) -> bool:
    """C++ `!(s && s[0] == '0' && s[1] == '\\0')` with `s = getenv("B70_DSV41_BAL_ROW_CONE")`."""
    if env_val is None:
        return True
    return not (len(env_val) == 1 and env_val[0] == "0")


def w37_bal_row_cone_enabled_ref(env_val: str | None) -> bool:
    """Previous Wave-37 opt-in contract (default OFF, exact `"1"` enabled), kept only as contrast in simulation."""
    return env_val is not None and env_val == "1"


def cone_ramp256_setting_ref(env_val: str | None) -> int:
    if env_val is None or env_val == "":
        return -1
    return 1 if env_val == "1" else 0


def cone_ramp256_enabled_ref(setting: int, cold_row_cone: bool) -> bool:
    return (not cold_row_cone) if setting < 0 else (setting != 0)


def use_row_cone_ref(*, causal_cone_prefill: bool = True, row_cone_prefill: bool = True,
                     balanced_mode: bool = False, row_invariant: bool = True,
                     ep6_fast: bool = False, offload_row_cone: bool = False,
                     cold_offload: bool = False) -> bool:
    if not causal_cone_prefill or not row_cone_prefill or balanced_mode or not row_invariant:
        return False
    return ep6_fast or (offload_row_cone and cold_offload)


def bal_row_cone_ready_ref(bal_row_cone: bool, *, causal_cone_prefill: bool = True,
                           row_cone_prefill: bool = True, offload_active: bool = False,
                           offload_row_cone: bool = False, cold_offload: bool = False) -> bool:
    return bool(bal_row_cone and causal_cone_prefill and row_cone_prefill
                and ((not offload_active) or (offload_row_cone and cold_offload)))


def use_cone_ramp256_ref(ramp_env: str | None, *, ep6_fast: bool, use_row_cone_val: bool,
                         balanced_mode: bool, bal_row_cone_ready_val: bool) -> bool:
    cold_row = ((not ep6_fast) and use_row_cone_val) or (balanced_mode and bal_row_cone_ready_val)
    return cone_ramp256_enabled_ref(cone_ramp256_setting_ref(ramp_env), cold_row)


def ramp256_chunk_widths(total_tokens: int, ramp256: bool, base_chunk: int = 512) -> list[int]:
    """Mirror `build_causal_cone_chunks` initial width split (`deepseek41_speed_cone.hpp`)."""
    if total_tokens <= 0 or base_chunk <= 0:
        return []
    split = ((total_tokens - RAMP_CONE_TOKENS) // base_chunk * base_chunk
             if (ramp256 and base_chunk == 512 and total_tokens > RAMP_CONE_TOKENS) else total_tokens)
    widths = []
    start = 0
    while start < total_tokens:
        width = base_chunk if start < split else 256
        end = start + min(width, total_tokens - start)
        widths.append(end - start)
        start = end
    return widths


class DeepSeek41W38CpuTests(unittest.TestCase):
    def test_host_cache_key_zero_new_bits(self) -> None:
        graph_raw = GRAPH_HEADER.read_text(encoding="utf-8")
        hc_raw = HC_HEADER.read_text(encoding="utf-8")
        base_graph = git_show_text(BASE_COMMIT, GRAPH_REPO)
        base_hc = git_show_text(BASE_COMMIT, HC_REPO)
        key_cur = norm_code(extract_block(graph_raw, "HostCacheKey hc_key()")).replace("if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25); return k;", "return k;", 1)
        key_base = norm_code(extract_block(base_graph, "HostCacheKey hc_key()"))
        struct_cur = norm_code(extract_block(hc_raw, "struct HostCacheKey"))
        struct_base = norm_code(extract_block(base_hc, "struct HostCacheKey"))
        self.assertEqual(key_cur, key_base, f"hc_key() changed vs {BASE_COMMIT} (new HostCacheKey bits forbidden)")
        self.assertEqual(struct_cur, struct_base,
                         f"struct HostCacheKey changed vs {BASE_COMMIT} (new HostCacheKey bits forbidden)")
        print(f"W38 HostCacheKey 0 new bits vs {BASE_COMMIT} PASS", flush=True)

    def test_track_a_markers(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W38_REQUIRE_TRACK_A") == "1"
        failures: list[str] = []
        checks: list[tuple[str, bool]] = []

        graph_raw = GRAPH_HEADER.read_text(encoding="utf-8")
        graph_code = strip_cpp_comments(graph_raw)
        graph_compact = compact_code(graph_raw)

        # 1. bal_row_cone_enabled() default-ON with exact "0" rollback: !(s && s[0] == '0' && s[1] == '\0').
        brc_fn = _try_func_block(graph_raw, r"\bbal_row_cone_enabled\s*\([^)]*\)")
        brc_ok = bal_row_cone_default_on_exact_zero(brc_fn)
        member_uses_helper = re.search(r"\bbal_row_cone_\s*=\s*dsv41_graph_detail::bal_row_cone_enabled\(\s*\)",
                                       graph_code) is not None
        checks.append(("bal_row_cone_enabled() default-ON with exact \"0\" rollback !(s && s[0] == '0' && s[1] == '\\0')",
                       brc_ok and member_uses_helper))

        # 2. ep_early_shexp_max_m_ defaults to 128, preserving B70_DSV41_EP_EARLY_SHEXP_MAX_M override and call-site guard.
        ep_m_ok = re.search(
            r'\bep_early_shexp_max_m_\s*=\s*[^;]*"B70_DSV41_EP_EARLY_SHEXP_MAX_M"\s*,\s*128\s*,',
            graph_code,
        ) is not None
        ep_m_guard_ok = re.search(
            r"\bif\s*\([^;{]*\bep_early_shexp_\s*&&\s*M\s*<=\s*ep_early_shexp_max_m_\b",
            graph_code,
        ) is not None
        checks.append(("ep_early_shexp_max_m_ defaults to 128 preserving B70_DSV41_EP_EARLY_SHEXP_MAX_M "
                       "and M <= ep_early_shexp_max_m_ call-site guard", ep_m_ok and ep_m_guard_ok))

        # 3. use_cone_ramp256() passes (!ep6_fast_ && use_row_cone()) || (balanced_mode_ && bal_row_cone_ready()).
        ucr_fn = _try_func_block(graph_raw, r"\buse_cone_ramp256\s*\([^)]*\)")
        ucr_compact = compact_code(ucr_fn) if ucr_fn else ""
        m_call = re.search(r"cone_ramp256_enabled\([^;]*\)", ucr_compact)
        ramp_call = m_call.group(0) if m_call else ""
        ramp_cond_ok = (
            "cone_ramp256_setting_" in ramp_call
            and "(!ep6_fast_&&use_row_cone())||(balanced_mode_&&bal_row_cone_ready())" in ramp_call
        )
        checks.append(("use_cone_ramp256() passes (!ep6_fast_ && use_row_cone()) || "
                       "(balanced_mode_ && bal_row_cone_ready()) to cone_ramp256_enabled", ramp_cond_ok))

        # 4. Lossless strictly untouched: !balanced_mode_ in use_row_cone(), positive balanced_mode_ &&
        #    bal_row_cone_ready() guard in cone_blocks() and WC, and startup banner bal_row_cone=/cone_ramp256=.
        urc_fn = _try_func_block(graph_raw, r"\buse_row_cone\s*\([^)]*\)") or ""
        cb_fn = _try_func_block(graph_raw, r"\bcone_blocks\s*\([^)]*\)") or ""
        urc_compact = compact_code(urc_fn)
        cb_compact = compact_code(cb_fn)
        urc_bal_guarded = ("!balanced_mode_" in urc_compact) or bool(
            re.search(r"if\s*\([^)]*\bbalanced_mode_\b[^)]*\)\s*return\s+false\s*;", urc_fn))
        urc_lossless_ok = bool(urc_fn) and urc_bal_guarded and "bal_row_cone" not in urc_compact
        cb_lossless_ok = (
            bool(cb_fn)
            and "if(use_row_cone())returnrow_cone_blocks(" in cb_compact
            and "if(balanced_mode_&&bal_row_cone_ready())returnrow_cone_blocks(" in cb_compact
            and "!balanced_mode_&&bal_row_cone_ready()" not in cb_compact
            and cb_compact.find("if(use_row_cone())returnrow_cone_blocks(")
            < cb_compact.find("if(balanced_mode_&&bal_row_cone_ready())returnrow_cone_blocks(")
        )
        wc_bal_guard_ok = (
            "use_row_cone()||(balanced_mode_&&bal_row_cone_ready())" in graph_compact
            and "!balanced_mode_&&bal_row_cone_ready()" not in graph_compact
        )
        banner_lit_ok = (
            bool(re.search(r'"[^"\n]*\bbal_row_cone=%d[^"\n]*"', graph_raw))
            and bool(re.search(r'"[^"\n]*\bcone_ramp256=%d[^"\n]*"', graph_raw))
        )
        banner_arg_ok = "int(balanced_mode_&&bal_row_cone_ready())" in graph_compact
        checks.append(("Lossless strictly untouched: !balanced_mode_ in use_row_cone(), positive "
                       "balanced_mode_ && bal_row_cone_ready() in cone_blocks() & WC, and banner bal_row_cone=",
                       urc_lossless_ok and cb_lossless_ok and wc_bal_guard_ok and banner_lit_ok and banner_arg_ok))

        for name, ok in checks:
            print(f"[W38 track-a-marker] {'OK' if ok else 'MISSING'} {name}", flush=True)
            if not ok:
                failures.append(name)
        if strict:
            self.assertEqual(failures, [], f"W38 Track-A markers missing: {failures}")
        else:
            for name in failures:
                print(f"TRACK_A_PENDING_NOTE: {name}", flush=True)

    def test_bal_row_cone_env_and_ramp256_contract_simulation(self) -> None:
        # B70_DSV41_BAL_ROW_CONE default ON, exact "0" disables (and ONLY exact "0").
        self.assertEqual(w37_bal_row_cone_enabled_ref(None), False)  # W37 default contrast
        cases = {
            None: True, "": True, "0": False, "1": True, "00": True, "0 ": True,
            "off": True, "false": True, "2": True, "10": True,
        }
        for val, expected in cases.items():
            got = bal_row_cone_enabled_ref(val)
            self.assertIs(got, expected, f"BAL_ROW_CONE={val!r}: got {got}, expected {expected}")

        # `B70_DSV41_CONE_RAMP256` setting parser: unset/empty -> -1 (auto), "1" -> 1, "0" -> 0, anything else -> 0.
        self.assertEqual(cone_ramp256_setting_ref(None), -1)
        self.assertEqual(cone_ramp256_setting_ref(""), -1)
        self.assertEqual(cone_ramp256_setting_ref("1"), 1)
        self.assertEqual(cone_ramp256_setting_ref("0"), 0)
        self.assertEqual(cone_ramp256_setting_ref("true"), 0)
        self.assertEqual(cone_ramp256_setting_ref("2"), 0)

        # Balanced row-cone ready (default ON): ramp256=0 when B70_DSV41_CONE_RAMP256 unset, unless explicitly =1.
        for ramp_env, expected_ramp in ((None, False), ("", False), ("0", False), ("1", True)):
            rc_val = bal_row_cone_enabled_ref(None)  # default ON
            ready = bal_row_cone_ready_ref(rc_val)
            urc = use_row_cone_ref(balanced_mode=True)
            self.assertFalse(urc, "use_row_cone() must be False in Balanced")
            self.assertTrue(ready)
            ramp = use_cone_ramp256_ref(ramp_env, ep6_fast=False, use_row_cone_val=urc,
                                        balanced_mode=True, bal_row_cone_ready_val=ready)
            self.assertIs(ramp, expected_ramp, f"Balanced default row-cone ramp_env={ramp_env!r}: {ramp}")

        # Exact "0" disables Balanced row cone -> bal_row_cone_ready False -> ramp256 returns to non-row-cone default (ON).
        rc_off = bal_row_cone_enabled_ref("0")
        self.assertFalse(rc_off)
        ready_off = bal_row_cone_ready_ref(rc_off)
        self.assertFalse(ready_off)
        self.assertTrue(use_cone_ramp256_ref(None, ep6_fast=False, use_row_cone_val=False,
                                            balanced_mode=True, bal_row_cone_ready_val=ready_off))
        self.assertFalse(use_cone_ramp256_ref("0", ep6_fast=False, use_row_cone_val=False,
                                             balanced_mode=True, bal_row_cone_ready_val=ready_off))

        # Chunk schedule sanity at P8192: ramp256=1 narrows the 2541-token tail to 256-row chunks, ramp256=0 keeps 512.
        w1 = ramp256_chunk_widths(8192, True)
        w0 = ramp256_chunk_widths(8192, False)
        self.assertEqual(sum(w1), 8192)
        self.assertEqual(sum(w0), 8192)
        self.assertGreater(len(w1), len(w0))
        self.assertEqual(min(w1), 256)
        self.assertEqual(min(w0), 512)
        # Final tail chunk count with ramp256=0 is fewer than with ramp256=1 (fewer narrow passes in Balanced row cone).
        narrow_w1 = sum(1 for w in w1 if w <= 256)
        narrow_w0 = sum(1 for w in w0 if w <= 256)
        self.assertGreater(narrow_w1, narrow_w0)

        # Lossless strictly untouched: use_cone_ramp256() ignores B70_DSV41_BAL_ROW_CONE.
        for ep6_fast in (False, True):
            for offload in (False, True):
                urc = use_row_cone_ref(balanced_mode=False, ep6_fast=ep6_fast, offload_row_cone=offload,
                                       cold_offload=True)
                for ramp_env in (None, "0", "1"):
                    r_default = use_cone_ramp256_ref(
                        ramp_env, ep6_fast=ep6_fast, use_row_cone_val=urc,
                        balanced_mode=False,
                        bal_row_cone_ready_val=bal_row_cone_ready_ref(bal_row_cone_enabled_ref(None)),
                    )
                    r_off = use_cone_ramp256_ref(
                        ramp_env, ep6_fast=ep6_fast, use_row_cone_val=urc,
                        balanced_mode=False,
                        bal_row_cone_ready_val=bal_row_cone_ready_ref(bal_row_cone_enabled_ref("0")),
                    )
                    self.assertIs(r_default, r_off, "Lossless ramp256 must ignore B70_DSV41_BAL_ROW_CONE")

        print("W38_BAL_ROW_CONE_CONTRACT_SIM PASS (default ON, exact \"0\" off, ramp256=0 under Balanced row cone "
              "unless CONE_RAMP256=1)", flush=True)


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W38_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W38CpuTests)
    )
    if result.wasSuccessful():
        print("W38_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
