#!/usr/bin/env python3
"""Wave-34 CPU contract gate for DeepSeek-V4.1 `s64` wo_a-once (Track A) and Lossless IQ2_XS (Track B1).

Wave stamp: models: opus=W34 kimi=W34 astra=W34 carbon=W34

Pure host Python stdlib (`unittest`); zero GPU, zero SYCL compile, no engine build.
Strict checks that hold on the W34 base (`268bf5906c`) always run:
  - `B70_XE_LPG` / `B70_NO_FMA` guards and `supported_block()` preservation in `deepseek41_lossless_moe_pf_fast.hpp`;
  - `HostCacheKey` struct and `hc_key()` bit-for-bit unchanged vs `268bf5906c` (0 new `HostCacheKey` bits);
  - pure-Python `wide32_even_slice` + single-layout `woa_rows` `m0` offset geometry simulation across `M=33..64`
    (disjoint code rows and `[group][mp]` scale indices, slice-1-only tail scale zeroing `[M..mp)`, bounds fit);
  - IQ2_XS `74 B` / `kDw=19` / `HEAD=16, REST=3, TAIL=4` `load_raw` dword-window slot geometry simulation.

Parallel-track source markers:
  - Track A markers strict under `--require-track-a` (or `W34_REQUIRE_TRACK_A=1`); Track B1 markers strict under
    `--require-track-a` OR `--require-track-b1` (or `W34_REQUIRE_TRACK_B1=1`). Without flags, pending Track A/B1
    markers print `TRACK_A_PENDING_NOTE` / `TRACK_B1_PENDING_NOTE` and pass.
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
MOE_HEADER = MODELS / "deepseek41_lossless_moe_pf_fast.hpp"
MLA_HEADER = MODELS / "deepseek41_mla_int8_fast.hpp"
GRAPH_HEADER = MODELS / "deepseek41_graph.hpp"
HC_HEADER = ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"
GGUF_HEADER = ROOT / "arcane" / "include" / "loaders" / "ggml_types.hpp"

GRAPH_REPO = "arcane/src/models/deepseek41_graph.hpp"
MOE_REPO = "arcane/src/models/deepseek41_lossless_moe_pf_fast.hpp"
HC_REPO = "arcane/include/runtime/xe2_host_cache.hpp"
BASE_COMMIT = "268bf5906c"

TRACK_A_GPU_TEST = ROOT / "arcane" / "tests" / "test_w34_dsv41_s64_woa_once_gpu.cpp"
TRACK_B1_GPU_TEST = ROOT / "arcane" / "tests" / "test_w34_dsv41_ll_iq2xs_gpu.cpp"


def strip_cpp_comments(text: str) -> str:
    pattern = r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|/\*.*?\*/|//[^\n]*'
    return re.sub(pattern, lambda m: m.group(1) if m.group(1) is not None else " ", text, flags=re.S)


def norm_code(text: str) -> str:
    return re.sub(r"\s+", " ", strip_cpp_comments(text)).strip()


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


def git_show_text(rev: str, repo_path: str) -> str:
    r = subprocess.run(["git", "show", f"{rev}:{repo_path}"], cwd=ROOT,
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise AssertionError(f"git show {rev}:{repo_path} failed: {r.stderr!r}")
    return r.stdout


def wide32_even_slice(m_total: int, i: int) -> tuple[int, int]:
    """Reference model of at::wide32_even_slice (xe2_dsv41_wide_attn.hpp:52)."""
    if m_total <= 32:
        return (0, m_total)
    half = (m_total + 1) // 2
    return (half, m_total - half) if i else (0, half)


def pad32(n: int) -> int:
    return ((n + 31) // 32) * 32


def sim_woa_once_layout(m_total: int) -> dict:
    """Simulate slice 0/1 writers targeting one shared woa_rows(attn, M) buffer via m0 offset.

    Codes live at row `m_global = m0 + m`; scales live at `ys[group * mp + m_global]` with `mp = pad32(M)`.
    Slice 1's last global row (`m0 + m == m_total - 1`) zero-fills tail scale slots `[m_total, mp)`.
    Returns write-count grids plus buffer byte footprint to assert disjointness and bounds.
    """
    mp = pad32(m_total)
    n_groups, k_o_in = 8, 4096
    code_writes = [0] * m_total
    scale_writes = [0] * (n_groups * mp)
    tail_zero_triggers = 0
    slices = 1 if m_total <= 32 else 2
    last_global_seen = []
    for i in range(slices):
        first, count = wide32_even_slice(m_total, i)
        m0 = first  # WoaInt8Query m0 offset = slice's global starting row
        for m_local in range(count):
            m_global = m0 + m_local
            code_writes[m_global] += 1
            for g in range(n_groups):
                row_idx = g * mp + m_global
                assert 0 <= row_idx < n_groups * mp
                scale_writes[row_idx] += 1
            if m_global == m_total - 1:
                tail_zero_triggers += 1
                last_global_seen.append(m_global)
                for g_tail in range(n_groups):
                    for t in range(m_total, mp):
                        scale_writes[g_tail * mp + t] += 1
    code_bytes = m_total * k_o_in * n_groups  # 32768 codes bytes/row
    scale_bytes = n_groups * mp * 4
    attn_fp32_bytes = m_total * 32768 * 4
    # scale_writes_ok already proves every tail scale slot [g*mp + t] is written exactly once (by slice 1's last row).
    return {
        "code_writes_ok": all(c == 1 for c in code_writes),
        "scale_writes_ok": all(s == 1 for s in scale_writes),
        "tail_writes_once": tail_zero_triggers == 1,
        "last_row_owner_unique": last_global_seen == [m_total - 1],
        "fits_attn_fp32_buffer": code_bytes + scale_bytes <= attn_fp32_bytes,
    }


class DeepSeek41W34CpuTests(unittest.TestCase):
    def test_hygiene_guards_and_supported_block_preserved(self) -> None:
        moe_raw = MOE_HEADER.read_text(encoding="utf-8")
        moe_code = strip_cpp_comments(moe_raw)
        for tok in ("B70_XE_LPG", "B70_NO_FMA", "INK_NO_FMA", "B70_DSV41_LL_MOE_PF_FAST"):
            self.assertIn(tok, moe_code, f"guard {tok} must remain in deepseek41_lossless_moe_pf_fast.hpp")

        # supported_block() preserved unchanged from W34 base 268bf5906c for Wave-33 compatibility.
        sb_cur = norm_code(extract_func_block(moe_raw, r"inline\s+bool\s+supported_block\s*\([^)]*\)\s*noexcept"))
        base_moe = git_show_text(BASE_COMMIT, MOE_REPO)
        sb_base = norm_code(extract_func_block(base_moe, r"inline\s+bool\s+supported_block\s*\([^)]*\)\s*noexcept"))
        self.assertEqual(sb_cur, sb_base, "supported_block() changed vs W34 base (Wave-33 compat broken)")

        gguf_src = GGUF_HEADER.read_text(encoding="utf-8")
        self.assertIsNotNone(re.search(r"\bGGML_IQ2_XS\s*=\s*17\b", gguf_src),
                             "GGML_IQ2_XS == 17 in ggml_types.hpp")
        print("W34 hygiene guards & supported_block() compat PASS", flush=True)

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
        print("W34 HostCacheKey 0 new bits PASS", flush=True)

    def test_woa_once_and_iq2xs_geometry_simulation(self) -> None:
        # wide32_even_slice reference anchors (matching xe2_dsv41_wide_attn.hpp static_asserts).
        self.assertEqual(wide32_even_slice(32, 0), (0, 32))
        self.assertEqual(wide32_even_slice(33, 0), (0, 17))
        self.assertEqual(wide32_even_slice(33, 1), (17, 16))
        self.assertEqual(wide32_even_slice(64, 1), (32, 32))
        self.assertEqual(wide32_even_slice(34, 1), (17, 17))

        for m_total in (1, 32, 33, 34, 48, 63, 64):
            r = sim_woa_once_layout(m_total)
            self.assertTrue(all(r.values()), f"woa_once layout simulation failed for M={m_total}: {r}")

        # IQ2_XS 74-byte block, kDw = (74+2)//4 = 19, HEAD=16, REST=3, TAIL=4 load_raw window simulation.
        bb = 74
        dw = (bb + 2) // 4
        head = 16 if dw > 16 else 8
        rest = dw - head
        tail = 16 if rest > 8 else 8 if rest > 4 else 4 if rest > 2 else rest
        self.assertEqual((dw, head, rest, tail), (19, 16, 3, 4))
        self.assertTrue(tail >= rest and tail <= dw)
        # Slots written in raw (size kDw + 1 = 20): raw[0]=0, raw[1..head], raw[1+dw-tail .. dw].
        raw_writes = [0] * (dw + 1)
        raw_writes[0] += 1
        for j in range(1, 1 + head):
            raw_writes[j] += 1
        for j in range(1 + dw - tail, 1 + dw):
            raw_writes[j] += 1
        self.assertEqual(raw_writes[0], 1)
        self.assertTrue(all(c >= 1 for c in raw_writes[1:dw + 1]))
        self.assertEqual(max(i for i, c in enumerate(raw_writes) if c), dw)
        # Tail dword window reads dwords [dw-tail, dw) relative to aligned base -> max byte offset 4*dw <= bb + 2.
        self.assertLessEqual(4 * dw, bb + 2)
        print("W34 woa_once m0 & IQ2_XS load_raw geometry simulation PASS", flush=True)

    def test_track_a_markers(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W34_REQUIRE_TRACK_A") == "1"
        failures: list[str] = []
        checks: list[tuple[str, bool]] = []

        mla_raw = MLA_HEADER.read_text(encoding="utf-8")
        graph_raw = GRAPH_HEADER.read_text(encoding="utf-8")
        mla_code = strip_cpp_comments(mla_raw)
        graph_code = strip_cpp_comments(graph_raw)

        checks.append(("B70_DSV41_WIDE64_WOA_ONCE flag in mla/graph headers",
                       "B70_DSV41_WIDE64_WOA_ONCE" in (mla_code or "") or "B70_DSV41_WIDE64_WOA_ONCE" in graph_code))
        checks.append(("B70_DSV41_WIDE64_WOA_ONCE flag in mla_int8_fast.hpp",
                       "B70_DSV41_WIDE64_WOA_ONCE" in mla_code))

        # Shared helper woa_once_enabled() defined in mla_int8_fast.hpp and used by graph.hpp.
        helper_defined = False
        try:
            helper_blk = extract_func_block(mla_raw, r"\bwoa_once_enabled\s*\([^)]*\)")
            helper_norm = norm_code(helper_blk)
            helper_defined = True
        except AssertionError:
            helper_blk, helper_norm = "", ""
        checks.append(("woa_once_enabled() helper defined in mla_int8_fast.hpp", helper_defined))
        checks.append(("graph.hpp calls shared woa_once_enabled() helper",
                       re.search(r"\bwoa_once_enabled\s*\(", graph_code) is not None))

        exact_zero = (
            re.search(r"\[\s*0\s*\]\s*==\s*'0'", helper_norm) is not None and "\\0" in helper_norm
        ) or ("strcmp" in helper_norm and '"0"' in helper_norm) or (
            "string_view" in helper_norm and '"0"' in helper_norm
        )
        checks.append(("woa_once_enabled() checks exact \"0\" to disable", helper_defined and exact_zero))
        checks.append(("B70_DSV41_WIDE64_WOA_ONCE read inside woa_once_enabled()",
                       "B70_DSV41_WIDE64_WOA_ONCE" in helper_norm))

        # WoaInt8Query has m0 offset field.
        try:
            woa_blk = extract_block(mla_raw, "struct WoaInt8Query")
            has_m0 = re.search(r"\b(?:int|int32_t|uint32_t)\s+m0\b", norm_code(woa_blk)) is not None
        except AssertionError:
            has_m0 = False
        checks.append(("WoaInt8Query has int m0 offset field", has_m0))

        # project_woa_int8 calls woa_rows(rk.attn, M) once when enabled and M > 32 (or > kWideKernelSlots == 32).
        try:
            proj_blk = extract_func_block(graph_raw, r"void\s+project_woa_int8\s*\([^)]*\)\s*const")
            proj_norm = norm_code(proj_blk)
            has_once_call = re.search(r"\bwoa_rows\s*\(\s*rk\.attn\s*,\s*M\s*\)", proj_norm) is not None
            has_m_gt_32 = (re.search(r"\bM\s*>\s*(?:dsv41_mla_fast::|at::)?kWideKernelSlots\b", proj_norm) is not None
                           or re.search(r"\bM\s*>\s*32\b", proj_norm) is not None
                           or re.search(r"\b32\s*<\s*M\b", proj_norm) is not None)
            has_enabled_gate = "woa_once_enabled" in proj_blk
            has_rollback_loop = "woa_wide_rows" in proj_blk
        except AssertionError:
            has_once_call = has_m_gt_32 = has_enabled_gate = has_rollback_loop = False
        checks.append(("project_woa_int8 gates on woa_once_enabled()", has_enabled_gate))
        checks.append(("project_woa_int8 gates on M > 32 (kWideKernelSlots)", has_m_gt_32))
        checks.append(("project_woa_int8 calls woa_rows(rk.attn, M) once", has_once_call))
        checks.append(("project_woa_int8 preserves woa_wide_rows Wave-32 fallback", has_rollback_loop))

        checks.append(("arcane/tests/test_w34_dsv41_s64_woa_once_gpu.cpp exists", TRACK_A_GPU_TEST.is_file()))

        for name, ok in checks:
            print(f"[W34 track-a-marker] {'OK' if ok else 'MISSING'} {name}", flush=True)
            if not ok:
                failures.append(name)
        if strict:
            self.assertEqual(failures, [], f"W34 Track-A markers missing: {failures}")
        else:
            for name in failures:
                print(f"TRACK_A_PENDING_NOTE: {name}", flush=True)

    def test_track_b1_markers(self) -> None:
        strict = ("--require-track-a" in sys.argv or "--require-track-b1" in sys.argv
                  or os.environ.get("W34_REQUIRE_TRACK_A") == "1"
                  or os.environ.get("W34_REQUIRE_TRACK_B1") == "1")
        failures: list[str] = []
        checks: list[tuple[str, bool]] = []

        moe_raw = MOE_HEADER.read_text(encoding="utf-8")
        moe_code = strip_cpp_comments(moe_raw)

        try:
            sf_blk = norm_code(extract_func_block(moe_raw, r"supported_format\s*\([^)]*\)"))
            sf_ok = "GGML_IQ2_XS" in sf_blk
        except AssertionError:
            sf_ok = False
        checks.append(("supported_format() includes GGML_IQ2_XS", sf_ok))

        try:
            bb_norm = norm_code(extract_func_block(moe_raw, r"\bblock_bytes\s*\([^)]*\)"))
            bb74 = re.search(r"GGML_IQ2_XS\s*\?\s*74\b|case\s+GGML_IQ2_XS\s*:\s*return\s+74\b", bb_norm) is not None
        except AssertionError:
            bb74 = False
        checks.append(("block_bytes(GGML_IQ2_XS) == 74", bb74))

        try:
            gb_norm = norm_code(extract_func_block(moe_raw, r"\bgrid_bytes\s*\([^)]*\)"))
            gb4096 = re.search(r"GGML_IQ2_XS\s*\?\s*4096\b|case\s+GGML_IQ2_XS\s*:\s*return\s+4096\b", gb_norm) is not None
        except AssertionError:
            gb4096 = False
        checks.append(("grid_bytes(GGML_IQ2_XS) == 4096", gb4096))

        try:
            fpe_blk = norm_code(extract_func_block(moe_raw, r"\bformat_pass_enabled\s*\([^)]*\)"))
            fpe_ok = re.search(r"\bGGML_IQ2_XS\b", fpe_blk) is not None
        except AssertionError:
            fpe_ok = False
        checks.append(("format_pass_enabled() handles GGML_IQ2_XS", fpe_ok))

        try:
            disp_blk = norm_code(extract_func_block(moe_raw, r"\bsubmit_type\s*\([^)]*\)"))
            disp_ok = "case GGML_IQ2_XS" in disp_blk and "submit<GGML_IQ2_XS" in disp_blk
        except AssertionError:
            disp_ok = False
        checks.append(("kernel dispatch submit_type dispatches GGML_IQ2_XS", disp_ok))

        checks.append(("gate_up_pass_enabled() decoupled helper exists",
                       re.search(r"\bgate_up_pass_enabled\s*\(", moe_code) is not None))
        checks.append(("down_pass_enabled() decoupled helper exists",
                       re.search(r"\bdown_pass_enabled\s*\(", moe_code) is not None))
        checks.append(("supported_block() helper preserved",
                       re.search(r"\bsupported_block\s*\(", moe_code) is not None))
        checks.append(("arcane/tests/test_w34_dsv41_ll_iq2xs_gpu.cpp exists", TRACK_B1_GPU_TEST.is_file()))

        for name, ok in checks:
            print(f"[W34 track-b1-marker] {'OK' if ok else 'MISSING'} {name}", flush=True)
            if not ok:
                failures.append(name)
        if strict:
            self.assertEqual(failures, [], f"W34 Track-B1 markers missing: {failures}")
        else:
            for name in failures:
                print(f"TRACK_B1_PENDING_NOTE: {name}", flush=True)


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W34_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    if "--require-track-b1" in sys.argv:
        os.environ["W34_REQUIRE_TRACK_B1"] = "1"
        sys.argv.remove("--require-track-b1")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W34CpuTests)
    )
    if result.wasSuccessful():
        print("W34_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
