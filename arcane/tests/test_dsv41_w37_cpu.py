#!/usr/bin/env python3
"""Wave-37 CPU contract gate for DeepSeek-V4.1 Balanced row cone (Track A) and Lossless LL PF FAST V2 (Track B1).

Wave stamp: models: opus=W37 kimi=W37 astra=W37 carbon=W37

Pure host Python stdlib (`unittest`); zero GPU, zero SYCL compile, no engine build.
Always-strict checks (must pass on Wave-36 base `fd9e075d65` as well as after Track A / B1 land):
  - `HostCacheKey` struct and `hc_key()` normalized source unchanged vs `fd9e075d65` (`0` new `HostCacheKey` bits);
  - pure-Python block-math simulation of `row_cone_blocks(rem)` vs `causal_cone_blocks(rem, 512)` skipped block-row
    fractions and block-work reductions vs full 40 layers at `P4096/P8192/P16384/P32768`.

Parallel-track source markers (bare run prints `*_PENDING_NOTE` and passes while tracks are in flight):
  - Track A strict ONLY under `--require-track-a` (or `W37_REQUIRE_TRACK_A=1`);
  - Track B1 strict ONLY under `--require-track-b1` (or `W37_REQUIRE_TRACK_B1=1`).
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
PF_FAST_HEADER = MODELS / "deepseek41_lossless_pf_fast.hpp"
HC_HEADER = ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"

GRAPH_REPO = "arcane/src/models/deepseek41_graph.hpp"
HC_REPO = "arcane/include/runtime/xe2_host_cache.hpp"
BASE_COMMIT = "fd9e075d65"

TRACK_B1_GPU_TEST = ROOT / "arcane" / "tests" / "test_w37_dsv41_ll_q8_v2_gpu.cpp"

K_LAYERS = 40
K_SWA = 128
K_CAND_SOURCE = 20
WC_CAP = 512

SIM_EXPECTED = {
    4096: (1.43, 0.025),
    8192: (1.64, 0.025),
    16384: (1.76, 0.025),
    32768: (1.83, 0.025),
}


def strip_cpp_comments(text: str) -> str:
    pattern = r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|/\*.*?\*/|//[^\n]*'
    return re.sub(pattern, lambda m: m.group(1) if m.group(1) is not None else " ", text, flags=re.S)


def norm_code(text: str) -> str:
    return re.sub(r"\s+", " ", strip_cpp_comments(text)).strip()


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


_FUNC_TABLE_CACHE: dict[int, dict[str, str]] = {}


def _func_table(text: str) -> dict[str, str]:
    """Pre-index top-level/nested function definitions by name once (avoids O(N) regex per callee lookup)."""
    key = id(text)
    tbl = _FUNC_TABLE_CACHE.get(key)
    if tbl is not None and tbl.get("__src__") is text:
        return tbl
    code = strip_cpp_comments(text)
    tbl: dict[str, str] = {"__src__": text}
    skip = {"if", "for", "while", "switch", "catch", "return", "sizeof", "static_assert", "decltype"}
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?\{", code):
        name = m.group(1)
        if name in skip or name in tbl:
            continue
        start = code.find("{", m.start())
        try:
            tbl[name] = _brace_span(code, m.start(), start)
        except AssertionError:
            continue
    _FUNC_TABLE_CACHE[key] = tbl
    return tbl


def _callees_contain(text: str, caller_block: str, predicate, depth: int = 2) -> bool:
    tbl = _func_table(text)
    visited: set[str] = set()
    steps = 0

    def rec(blk: str, d: int) -> bool:
        nonlocal steps
        steps += 1
        if steps > 3000:
            return False
        if predicate(blk):
            return True
        if d <= 0:
            return False
        for callee in set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", blk)):
            if callee in visited or callee not in tbl:
                continue
            visited.add(callee)
            if rec(tbl[callee], d - 1):
                return True
        return False

    return rec(caller_block, depth)


def git_show_text(rev: str, repo_path: str) -> str:
    r = subprocess.run(["git", "show", f"{rev}:{repo_path}"], cwd=ROOT,
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise AssertionError(f"git show {rev}:{repo_path} failed: {r.stderr!r}")
    return r.stdout


def _has_exact_zero_check(snippet_norm: str) -> bool:
    compact = re.sub(r"\s+", "", snippet_norm)
    if "strcmp" in compact and '"0"' in compact:
        return True
    if '"0"' in compact and "string_view" in compact:
        return True
    if re.search(r"\[\s*0\s*\]\s*==\s*'0'", compact) and "\\0" in compact:
        return True
    return False


def _has_exact_one_check(snippet_norm: str) -> bool:
    compact = re.sub(r"\s+", "", snippet_norm)
    if "strcmp" in compact and '"1"' in compact:
        return True
    if '"1"' in compact and "string_view" in compact and "==" in compact:
        return True
    if re.search(r"\[\s*0\s*\]\s*==\s*'1'", compact) and "\\0" in compact:
        return True
    return False


# ---------------------------------------------------------------------------
# Pure-Python reference block math (matches dsv41_graph_detail constants/functions).
# ---------------------------------------------------------------------------

def row_cone_blocks_ref(rem: int) -> int:
    if rem <= 0:
        return K_LAYERS
    steps = 1 + (rem - 1) // (K_SWA - 1)
    return int(max(K_CAND_SOURCE + 1, min(K_LAYERS, K_LAYERS + 1 - steps)))


def causal_cone_blocks_ref(rem: int, width: int) -> int:
    if rem <= 0 or width <= 0:
        return K_LAYERS
    g = (K_SWA - 1 + width - 1) // width
    future = (rem + width - 1) // width
    steps = (future + g - 1) // g
    return int(max(K_CAND_SOURCE + 1, min(K_LAYERS, K_LAYERS + 1 - steps)))


def simulate_cone_prefill_blocks(total_tokens: int, cap: int = WC_CAP) -> dict:
    """Non-overlapping `cap`-row chunks over `total_tokens`; non-final chunks have `rem = total - end > 0`.

    The last chunk has `rem == 0` (final prediction/rings need all 40 blocks). Block-work is the summed number of
    executed transformer blocks across all chunks (`40 * n_chunks` without a cone).
    """
    if total_tokens <= 0 or total_tokens % cap != 0 or cap <= 0:
        raise ValueError("simulation expects positive multiple of cap")
    n_chunks = total_tokens // cap
    full_work = K_LAYERS * n_chunks
    row_work = 0
    caus_work = 0
    row_chunk_blocks: list[int] = []
    caus_chunk_blocks: list[int] = []
    for i in range(n_chunks):
        end = (i + 1) * cap
        rem = total_tokens - end
        rb = row_cone_blocks_ref(rem)
        cb = causal_cone_blocks_ref(rem, cap)
        row_chunk_blocks.append(rb)
        caus_chunk_blocks.append(cb)
        row_work += rb
        caus_work += cb
    return {
        "P": total_tokens,
        "cap": cap,
        "n_chunks": n_chunks,
        "full_40_work_blocks": full_work,
        "row_cone_work_blocks": row_work,
        "causal_512_work_blocks": caus_work,
        "row_cone_skipped_blocks": full_work - row_work,
        "causal_512_skipped_blocks": full_work - caus_work,
        "row_cone_skipped_frac": round(1.0 - row_work / full_work, 6),
        "causal_512_skipped_frac": round(1.0 - caus_work / full_work, 6),
        "row_cone_speedup_vs_full40": round(full_work / row_work, 6),
        "causal_512_speedup_vs_full40": round(full_work / caus_work, 6),
        "row_vs_causal_work_ratio": round(caus_work / row_work, 6),
        "row_first_last_blocks": [row_chunk_blocks[0], row_chunk_blocks[-1]],
        "causal_first_last_blocks": [caus_chunk_blocks[0], caus_chunk_blocks[-1]],
    }


class DeepSeek41W37CpuTests(unittest.TestCase):
    def test_host_cache_key_zero_new_bits(self) -> None:
        graph_raw = GRAPH_HEADER.read_text(encoding="utf-8")
        hc_raw = HC_HEADER.read_text(encoding="utf-8")
        base_graph = git_show_text(BASE_COMMIT, GRAPH_REPO)
        base_hc = git_show_text(BASE_COMMIT, HC_REPO)
        key_cur = norm_code(extract_block(graph_raw, "HostCacheKey hc_key()"))
        key_base = norm_code(extract_block(base_graph, "HostCacheKey hc_key()"))
        struct_cur = norm_code(extract_block(hc_raw, "struct HostCacheKey"))
        struct_base = norm_code(extract_block(base_hc, "struct HostCacheKey"))
        self.assertEqual(key_cur, key_base, f"hc_key() changed vs {BASE_COMMIT} (new HostCacheKey bits forbidden)")
        self.assertEqual(struct_cur, struct_base,
                         f"struct HostCacheKey changed vs {BASE_COMMIT} (new HostCacheKey bits forbidden)")
        print(f"W37 HostCacheKey 0 new bits vs {BASE_COMMIT} PASS", flush=True)

    def test_track_a_markers(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W37_REQUIRE_TRACK_A") == "1"
        failures: list[str] = []
        checks: list[tuple[str, bool]] = []

        graph_raw = GRAPH_HEADER.read_text(encoding="utf-8")
        graph_code = strip_cpp_comments(graph_raw)

        # 1. B70_DSV41_BAL_ROW_CONE opt-in default-0 (exact "1" enables) and bal_row_cone_ member.
        env_positions = [m.start() for m in re.finditer(r'"B70_DSV41_BAL_ROW_CONE"', graph_code)]
        default0_exact1_ok = False
        for pos in env_positions:
            win = graph_code[max(0, pos - 250):pos + 800]
            win_norm = norm_code(win)
            win_compact = re.sub(r"\s+", "", win)
            exact1 = _has_exact_one_check(win_norm)
            default_off = (
                "false" in win_norm
                or "s&&" in win_compact
                or "s!=nullptr" in win_compact
                or "nullptr!==" in win_compact
                or "?true:false" in win_compact
            )
            if exact1 and default_off:
                default0_exact1_ok = True
                break
        member_declared = re.search(r"\bbool\s+bal_row_cone_\b", graph_code) is not None or (
            "bal_row_cone_" in graph_code)
        checks.append(("B70_DSV41_BAL_ROW_CONE opt-in default-0 (exact \"1\" enables) and bal_row_cone_ member",
                       bool(env_positions) and default0_exact1_ok and member_declared))

        # 2. bal_row_cone= logged in startup banner string literal.
        banner_ok = bool(re.search(r'"[^"\n]*\bbal_row_cone=[^"\n]*"', graph_raw))
        checks.append(("bal_row_cone= logged in startup banner", banner_ok))

        # 3. row_cone_blocks used for Balanced when bal_row_cone_ enabled without modifying Lossless behavior.
        cb = _try_func_block(graph_raw, r"\bcone_blocks\s*\([^)]*\)") or ""
        psc = _try_func_block(graph_raw, r"\bprefill_slot_chunk\s*\([^)]*\)\s*override") or (
            _try_func_block(graph_raw, r"\bprefill_slot_chunk\s*\([^)]*\)") or "")
        urc = _try_func_block(graph_raw, r"\buse_row_cone\s*\([^)]*\)") or ""

        cb_bal_flag = bool(cb) and _callees_contain(
            graph_raw, cb, lambda b: "bal_row_cone_" in b, depth=3)
        cb_row_blocks = bool(cb) and _callees_contain(
            graph_raw, cb, lambda b: "row_cone_blocks" in b, depth=3)
        direct_bal_row_blocks = bool(
            (cb and "bal_row_cone_" in cb and "row_cone_blocks" in cb)
            or (psc and "bal_row_cone_" in psc and "row_cone_blocks" in psc)
            or _callees_contain(graph_raw, cb, lambda b: "bal_row_cone_" in b and "row_cone_blocks" in b, depth=3)
        )
        causal_fallback_kept = bool(
            (cb and ("cone_planned_blocks_" in cb or "causal_cone_blocks" in cb))
            or (psc and "causal_cone_blocks" in psc and "cone_planned_blocks_" in psc)
        )
        lossless_urc_unmodified = bool(urc) and "balanced_mode_" in urc and "bal_row_cone_" not in urc
        bal_row_wired_ok = bool(
            (cb_bal_flag and cb_row_blocks and direct_bal_row_blocks and causal_fallback_kept)
            and lossless_urc_unmodified
        )
        checks.append(("row_cone_blocks used for Balanced when bal_row_cone_ enabled; Lossless use_row_cone unchanged",
                       bal_row_wired_ok))

        # 4. slot_cone_dirty_ / slot_lcp_target_ / WR miss guards preserved.
        dirty_vec = re.search(r"vector\s*<[^>]*>\s*slot_cone_dirty_", graph_code) is not None
        fwd_blk = _try_func_block(graph_raw, r"\bforward_wide_batch_masked\s*\([^)]*\)") or ""
        decode_guard_ok = bool(fwd_blk) and _callees_contain(
            graph_raw, fwd_blk, lambda b: "slot_cone_dirty_" in b, depth=3)
        snap_blk = _try_func_block(graph_raw, r"\bdsv41_save_slot_snapshot\s*\([^)]*\)") or ""
        snap_guard_ok = bool(snap_blk) and "slot_cone_dirty_" in snap_blk
        checks.append(("slot_cone_dirty_ declared and guards W/WN decode and slot snapshot save",
                       dirty_vec and decode_guard_ok and snap_guard_ok))

        lcp_clamp_ok = bool(psc) and _callees_contain(
            graph_raw, psc,
            lambda b: "slot_lcp_target_" in re.sub(r"\s+", "", b) and "rem" in b,
            depth=3,
        )
        checks.append(("slot_lcp_target_ preserved in WC rem calculation", lcp_clamp_ok))

        wr_blk = _try_func_block(graph_raw, r"\brestore_wide_slot_prefix\s*\([^)]*\)") or ""
        wr_miss_guard_ok = bool(wr_blk) and _callees_contain(
            graph_raw, wr_blk,
            lambda b: "slot_cone_dirty_" in b and ("miss" in b or "logic_error" in b or "return false" in b),
            depth=2,
        )
        checks.append(("WR miss guard preserved (dirty cone slot cannot restore on host-cache miss)", wr_miss_guard_ok))

        for name, ok in checks:
            print(f"[W37 track-a-marker] {'OK' if ok else 'MISSING'} {name}", flush=True)
            if not ok:
                failures.append(name)
        if strict:
            self.assertEqual(failures, [], f"W37 Track-A markers missing: {failures}")
        else:
            for name in failures:
                print(f"TRACK_A_PENDING_NOTE: {name}", flush=True)

    def test_track_b1_markers(self) -> None:
        strict = "--require-track-b1" in sys.argv or os.environ.get("W37_REQUIRE_TRACK_B1") == "1"
        failures: list[str] = []
        checks: list[tuple[str, bool]] = []

        raw = PF_FAST_HEADER.read_text(encoding="utf-8")
        code = strip_cpp_comments(raw)
        pp_joined = code.replace("\\\n", " ")

        env_reads = [m.start() for m in re.finditer(r'getenv\s*\(\s*"B70_DSV41_LL_PF_FAST_V2"', code)]
        exact_zero_ok = False
        for pos in env_reads:
            win = norm_code(code[max(0, pos - 300):pos + 800])
            if _has_exact_zero_check(win):
                exact_zero_ok = True
                break
        checks.append(("B70_DSV41_LL_PF_FAST_V2 exact-\"0\" rollback in deepseek41_lossless_pf_fast.hpp",
                       "B70_DSV41_LL_PF_FAST_V2" in code and bool(env_reads) and exact_zero_ok))

        three_guard_ok = any(
            all(tok in ln for tok in ("B70_XE_LPG", "B70_NO_FMA", "INK_NO_FMA"))
            and ("defined(" in re.sub(r"\s+", "", ln))
            for ln in pp_joined.splitlines() if ln.lstrip().startswith("#")
        )
        sh_only_guard_ok = any(
            "B70_SHARED_HOST_ONLY" in ln
            and ("!defined" in ln.replace(" ", "") or ln.lstrip().startswith("#ifndef"))
            for ln in pp_joined.splitlines() if ln.lstrip().startswith("#")
        )
        checks.append(("Guards B70_XE_LPG, B70_NO_FMA, INK_NO_FMA and B70_SHARED_HOST_ONLY preserved",
                       three_guard_ok and sh_only_guard_ok))

        checks.append(("arcane/tests/test_w37_dsv41_ll_q8_v2_gpu.cpp exists", TRACK_B1_GPU_TEST.is_file()))

        for name, ok in checks:
            print(f"[W37 track-b1-marker] {'OK' if ok else 'MISSING'} {name}", flush=True)
            if not ok:
                failures.append(name)
        if strict:
            self.assertEqual(failures, [], f"W37 Track-B1 markers missing: {failures}")
        else:
            for name in failures:
                print(f"TRACK_B1_PENDING_NOTE: {name}", flush=True)

    def test_bal_row_cone_block_math_simulation(self) -> None:
        # Anchor unit values from header semantics.
        self.assertEqual(row_cone_blocks_ref(0), 40)
        self.assertEqual(row_cone_blocks_ref(127), 40)
        self.assertEqual(row_cone_blocks_ref(128), 39)
        self.assertEqual(row_cone_blocks_ref(10**9), 21)
        self.assertEqual(causal_cone_blocks_ref(0, 512), 40)
        self.assertEqual(causal_cone_blocks_ref(513, 512), 39)
        self.assertEqual(causal_cone_blocks_ref(20 * 512, 512), 21)

        summaries: dict[int, dict] = {}
        for p in (4096, 8192, 16384, 32768):
            s = simulate_cone_prefill_blocks(p, WC_CAP)
            summaries[p] = s
            exp_ratio, tol = SIM_EXPECTED[p]
            self.assertAlmostEqual(s["row_cone_speedup_vs_full40"], exp_ratio, delta=tol,
                                   msg=f"P{p} unexpected row-cone block-work reduction: {s}")
            # Row cone must skip strictly more block-rows than the 512-wide causal chunk cone.
            self.assertGreater(s["row_cone_skipped_frac"], s["causal_512_skipped_frac"], msg=f"P{p}: {s}")
            # Never skips below kCandSource+1 = 21 blocks on non-final chunks, and final chunk always runs 40.
            self.assertGreaterEqual(min(s["row_first_last_blocks"][0], s["row_first_last_blocks"][1]), 21)
            self.assertEqual(s["row_first_last_blocks"][1], 40)
            self.assertEqual(s["causal_first_last_blocks"][1], 40)
            # 40 - row_cone_work_blocks == skipped blocks count consistency.
            self.assertEqual(s["row_cone_work_blocks"] + s["row_cone_skipped_blocks"], s["full_40_work_blocks"])
            self.assertEqual(s["causal_512_work_blocks"] + s["causal_512_skipped_blocks"], s["full_40_work_blocks"])
            print(
                f"W37_MATH_SIM P{p}: skipped_frac row={s['row_cone_skipped_frac']:.4f} "
                f"vs causal512={s['causal_512_skipped_frac']:.4f}; "
                f"block-work vs full 40 layers: row={s['row_cone_speedup_vs_full40']:.4f}x "
                f"causal512={s['causal_512_speedup_vs_full40']:.4f}x (target ~{exp_ratio}x)",
                flush=True,
            )

        print("W37_BAL_ROW_CONE_MATH_SIM PASS", flush=True)


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W37_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    if "--require-track-b1" in sys.argv:
        os.environ["W37_REQUIRE_TRACK_B1"] = "1"
        sys.argv.remove("--require-track-b1")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W37CpuTests)
    )
    if result.wasSuccessful():
        print("W37_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
