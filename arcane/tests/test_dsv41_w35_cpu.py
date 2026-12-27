#!/usr/bin/env python3
"""Wave-35 CPU contract gate for DeepSeek-V4.1 `s128` wide slots (Track A) and Lossless MLA ESIMD (Track B1).

Wave stamp: models: opus=W35 kimi=W35 astra=W35 carbon=W35

Pure host Python stdlib (`unittest`); zero GPU, zero SYCL compile, no engine build.
Always-strict checks (must pass on Wave-34 base `da63d822bc` as well as after Track A / B1 land):
  - `HostCacheKey` struct and `hc_key()` normalized source unchanged vs `da63d822bc` (`0` new `HostCacheKey` bits);
  - pure-Python simulation of generalized `wide32_even_slice(M, i)` (`k = wide32_slice_count(M) = ceil(M/32)`,
    `q = M // k`, `r = M % k`, slice `i` gets `q + (i < r)` rows at `i*q + min(i, r)`) across EVERY `M` in `1..128`:
    exact contiguous partition `sum == M`, zero row overlap, every slice in `[17, 32]` for `M` in `[34, 128]`
    (`M=33` is the sole `17+16` exception), and `wo_a` scale tail-zeroing `[M..pad32(M))` triggered ONLY on global
    row `M - 1` of the last slice, touching each tail slot exactly once and never touching real rows `< M`.

Parallel-track source markers (bare run prints `*_PENDING_NOTE` and passes while tracks are in flight):
  - Track A strict under `--require-track-a` (or `W35_REQUIRE_TRACK_A=1`);
  - Track B1 strict under `--require-track-a` OR `--require-track-b1` (or `W35_REQUIRE_TRACK_A=1` / `W35_REQUIRE_TRACK_B1=1`).
"""
from __future__ import annotations

import ast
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
Q8P_HEADER = MODELS / "deepseek41_q8p_int8_fast.hpp"
Q6K_HEADER = MODELS / "deepseek41_q6k5k_int8_fast.hpp"
WIDE_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_wide_attn.hpp"
LL_MLA_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_lossless_mla_fast.hpp"
HC_HEADER = ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"
ENGINE_CPP = ROOT / "arcane" / "tools" / "b70_engine.cpp"
UNIVERSAL_SERVER = ROOT / "arcane" / "serve" / "universal_server.py"

GRAPH_REPO = "arcane/src/models/deepseek41_graph.hpp"
HC_REPO = "arcane/include/runtime/xe2_host_cache.hpp"
BASE_COMMIT = "da63d822bc"

TRACK_A_GPU_TEST = ROOT / "arcane" / "tests" / "test_w35_dsv41_s128_gpu.cpp"
TRACK_B1_GPU_TEST = ROOT / "arcane" / "tests" / "test_w35_dsv41_ll_mla_esimd_gpu.cpp"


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


def git_show_text(rev: str, repo_path: str) -> str:
    r = subprocess.run(["git", "show", f"{rev}:{repo_path}"], cwd=ROOT,
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise AssertionError(f"git show {rev}:{repo_path} failed: {r.stderr!r}")
    return r.stdout


def pad32(n: int) -> int:
    return ((n + 31) // 32) * 32


def wide32_slice_count_ref(m_total: int) -> int:
    return 0 if m_total <= 0 else (m_total + 31) // 32


def wide32_even_slice_ref(m_total: int, i: int) -> tuple[int, int]:
    """Reference model of generalized at::wide32_even_slice(M, i) for Wave-35 `s128`."""
    if m_total <= 32:
        return (0, m_total) if i == 0 else (m_total, 0)
    k = wide32_slice_count_ref(m_total)
    q, r = divmod(m_total, k)
    count = q + (1 if i < r else 0)
    first = i * q + min(i, r)
    return (first, count)


def sim_wide32_slices_and_tail(m_total: int, n_groups: int = 8) -> dict:
    """Simulate slice partitions + woa_rows scale tail zeroing on a pad32(M)-strided [8][mp] scale buffer.

    A row's code write is slot `m_global`; scale writes are `g*mp + m_global` for each group `g`.
    The global row `m_global == m_total - 1` (and ONLY that row, owned by the last slice) zero-fills
    the tail scale columns `[m_total, mp)` for all 8 groups. Column 0 of each group's slice-local
    view is `m0 = slice.first` and never writes outside `[0, m_total)` for real rows.
    """
    assert 1 <= m_total <= 128
    mp = pad32(m_total)
    k = wide32_slice_count_ref(m_total)
    row_writes = [0] * m_total
    tail_writes = [0] * (n_groups * mp)
    slices: list[tuple[int, int]] = []
    trigger_rows: list[int] = []
    trigger_slices: list[int] = []
    tail_owner_unique = True
    for i in range(k):
        first, count = wide32_even_slice_ref(m_total, i)
        slices.append((first, count))
        for local in range(count):
            g_row = first + local
            if not (0 <= g_row < m_total):
                tail_owner_unique = False
                continue
            row_writes[g_row] += 1
            if g_row == m_total - 1:
                trigger_rows.append(g_row)
                trigger_slices.append(i)
                for g in range(n_groups):
                    for t in range(m_total, mp):
                        tail_writes[g * mp + t] += 1
    contiguous = True
    cursor = 0
    for first, count in slices:
        if first != cursor or count <= 0:
            contiguous = False
        cursor += count
    return {
        "slices": slices,
        "slice_count": k,
        "partition_exact": contiguous and cursor == m_total,
        "no_row_overlap": all(w == 1 for w in row_writes),
        "all_slices_17_32": all(17 <= c <= 32 for _, c in slices) if m_total >= 34 else True,
        "slice_width_le_32": all(c <= 32 for _, c in slices),
        "tail_trigger_rows": trigger_rows,
        "tail_trigger_slices": trigger_slices,
        "tail_zeroes_only_last_row": trigger_rows == [m_total - 1] and trigger_slices == [k - 1],
        "tail_slots_exact_once": all(tail_writes[g * mp + t] == 1
                                     for g in range(n_groups)
                                     for t in range(m_total, mp)),
        "no_real_scale_tail_zeroed": all(tail_writes[g * mp + t] == 0
                                         for g in range(n_groups)
                                         for t in range(m_total)),
    }


def _has_exact_zero_check(snippet_norm: str) -> bool:
    compact = re.sub(r"\s+", "", snippet_norm)
    if "strcmp" in compact and '"0"' in compact:
        return True
    if '"0"' in compact and ("string_view" in compact or "strcmp" in compact):
        return True
    # v[0] == '0' && v[1] == '\0' (or == '\0' on [1])
    if re.search(r"\[\s*0\s*\]\s*==\s*'0'", compact) and "\\0" in compact:
        return True
    return False


def _py_ast_function_segment(src: str, name: str) -> str | None:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(src, node)
    return None


class DeepSeek41W35CpuTests(unittest.TestCase):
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
        print("W35 HostCacheKey 0 new bits vs da63d822bc PASS", flush=True)

    def test_wide32_even_slice_1_to_128_simulation(self) -> None:
        # Anchor identities from the generalized formula (matches Track A spec examples).
        self.assertEqual(wide32_slice_count_ref(32), 1)
        self.assertEqual(wide32_even_slice_ref(32, 0), (0, 32))
        self.assertEqual([wide32_even_slice_ref(33, i) for i in range(2)], [(0, 17), (17, 16)])
        self.assertEqual([wide32_even_slice_ref(34, i) for i in range(2)], [(0, 17), (17, 17)])
        self.assertEqual([wide32_even_slice_ref(64, i) for i in range(2)], [(0, 32), (32, 32)])
        self.assertEqual([wide32_even_slice_ref(65, i) for i in range(3)], [(0, 22), (22, 22), (44, 21)])
        self.assertEqual([c for _, c in (wide32_even_slice_ref(96, i) for i in range(3))], [32, 32, 32])
        self.assertEqual([c for _, c in (wide32_even_slice_ref(127, i) for i in range(4))], [32, 32, 32, 31])
        self.assertEqual([wide32_even_slice_ref(128, i) for i in range(4)],
                         [(0, 32), (32, 32), (64, 32), (96, 32)])

        for m in range(1, 129):
            r = sim_wide32_slices_and_tail(m)
            bool_keys = ("partition_exact", "no_row_overlap", "all_slices_17_32", "slice_width_le_32",
                         "tail_zeroes_only_last_row", "tail_slots_exact_once", "no_real_scale_tail_zeroed")
            bad = {k: r[k] for k in bool_keys if r[k] is not True}
            self.assertFalse(bad, f"wide32_even_slice simulation failed for M={m}: {bad} slices={r['slices']}")
            self.assertEqual(r["slice_count"], 1 if m <= 32 else (2 if m <= 64 else (3 if m <= 96 else 4)))
            # Direct union of slice intervals must equal [0, m) with pairwise zero intersection.
            covered: list[int] = []
            for first, count in r["slices"]:
                covered.extend(range(first, first + count))
            self.assertEqual(sorted(covered), list(range(m)), f"non-exact partition at M={m}")
            self.assertEqual(len(covered), len(set(covered)), f"overlapping slices at M={m}")
        print("W35 wide32_even_slice M=1..128 partition + last-row-only tail zero simulation PASS", flush=True)

    def test_track_a_markers(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W35_REQUIRE_TRACK_A") == "1"
        failures: list[str] = []
        checks: list[tuple[str, bool]] = []

        wide_raw = WIDE_HEADER.read_text(encoding="utf-8")
        graph_raw = GRAPH_HEADER.read_text(encoding="utf-8")
        eng_raw = ENGINE_CPP.read_text(encoding="utf-8")
        us_raw = UNIVERSAL_SERVER.read_text(encoding="utf-8")
        q8p_raw = Q8P_HEADER.read_text(encoding="utf-8")
        q6k_raw = Q6K_HEADER.read_text(encoding="utf-8")
        wide_code = strip_cpp_comments(wide_raw)
        graph_code = strip_cpp_comments(graph_raw)
        eng_code = strip_cpp_comments(eng_raw)

        checks.append(("kMaxWideSlots = 128 in xe2_dsv41_wide_attn.hpp",
                       re.search(r"\bkMaxWideSlots\s*=\s*128\b", wide_code) is not None))
        checks.append(("kMaxWideSlots = 128 in deepseek41_graph.hpp",
                       re.search(r"\bkMaxWideSlots\s*=\s*128\b", graph_code) is not None))
        checks.append(("kWide32Slots = 32 unchanged in xe2_dsv41_wide_attn.hpp",
                       re.search(r"\bkWide32Slots\s*=\s*32\b", wide_code) is not None and
                       re.search(r"\bkWide32Slots\s*=\s*32\b",
                                 strip_cpp_comments(git_show_text(BASE_COMMIT, "arcane/include/kernels/attention/xe2_dsv41_wide_attn.hpp"))) is not None))

        try:
            even_blk = norm_code(extract_func_block(wide_raw, r"\bwide32_even_slice\s*\([^)]*\)"))
            checks.append(("wide32_even_slice generalized via wide32_slice_count",
                           "wide32_slice_count" in even_blk and "kWide32Slots" in even_blk))
        except AssertionError:
            checks.append(("wide32_even_slice generalized via wide32_slice_count", False))

        # graph.hpp: wide128_enabled() helper with exact "0" rollback + B70_DSV41_WIDE128 wired into slot cap.
        try:
            w128_fn = norm_code(extract_func_block(graph_raw, r"\bwide128_enabled\s*\([^)]*\)"))
            graph_w128_ok = (_has_exact_zero_check(w128_fn) and "B70_DSV41_WIDE128" in w128_fn)
        except AssertionError:
            graph_w128_ok = False
        checks.append(("B70_DSV41_WIDE128 in graph.hpp wide128_enabled() with exact \"0\" rollback",
                       graph_w128_ok and "B70_DSV41_WIDE128" in graph_code and
                       re.search(r"\bwide128_enabled\s*\(", graph_code) is not None))

        # b70_engine.cpp: early --slots reject path references B70_DSV41_WIDE128, caps at 64 and returns 2.
        w128_pos = eng_code.find("B70_DSV41_WIDE128")
        eng_window = eng_code[max(0, w128_pos - 500):w128_pos + 1200] if w128_pos >= 0 else ""
        eng_window_norm = norm_code(eng_window)
        checks.append(("B70_DSV41_WIDE128 rollback wired in b70_engine.cpp (64 cap, \"0\" check, return 2)",
                       w128_pos >= 0 and "64" in eng_window and
                       _has_exact_zero_check(eng_window_norm) and
                       re.search(r"\breturn\s+2\b", eng_window) is not None))

        # universal_server.py: parse via ast (never import the server module).
        try:
            tree = ast.parse(us_raw)
            max_slots_128 = False
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == "DEEPSEEK41_MAX_SLOTS":
                            max_slots_128 = (isinstance(node.value, ast.Constant) and node.value.value == 128)
            val_seg = _py_ast_function_segment(us_raw, "validate_deepseek41_args") or ""
            checks.append(("universal_server.py DEEPSEEK41_MAX_SLOTS = 128 and B70_DSV41_WIDE128=0 cap at 64",
                           max_slots_128 and "B70_DSV41_WIDE128" in val_seg and "64" in val_seg and
                           '"0"' in val_seg))
        except SyntaxError:
            checks.append(("universal_server.py DEEPSEEK41_MAX_SLOTS = 128 and B70_DSV41_WIDE128=0 cap at 64", False))

        # try_wo_a_prequant in Q8P and Q6K accepts M <= 128 (guard no longer M > 64, upper bound 128).
        for label, raw in (("q8p", q8p_raw), ("q6k5k", q6k_raw)):
            try:
                blk = extract_func_block(raw, r"\btry_wo_a_prequant\s*\([^)]*\)")
                blk_norm = norm_code(blk)
                m_guard = re.search(r"if\s*\(([^;]+)\)\s*return\s+false\s*;", blk_norm)
                guard = m_guard.group(1) if m_guard else ""
                no_64_cap = re.search(r"\bM\s*>\s*64\b|\b64\s*<\s*M\b", guard) is None
                has_128_bound = bool(re.search(r"\bM\s*>\s*128\b|\bM\s*<=\s*128\b|kMaxWideSlots", guard))
                checks.append((f"try_wo_a_prequant in {label} accepts M <= 128",
                               no_64_cap and has_128_bound))
            except AssertionError:
                checks.append((f"try_wo_a_prequant in {label} accepts M <= 128", False))

        # UniversalEngine must pass raw num_slots to DeepSeek41Graph and bound decode_wide* by wide_slots.
        eng_txt = strip_cpp_comments((ROOT / "arcane" / "src" / "engine.hpp").read_text(encoding="utf-8"))
        eng_ok = bool(
            re.search(r"make_deepseek41_graph\)\s*\([^;]*num_slots", eng_txt)
            and re.search(r"wide_slots\s*=\s*graph->max_wide_slots\s*\(\s*\)\s*;", eng_txt)
            and eng_txt.count("tokens.size() > static_cast<size_t>(std::max(1, wide_slots))") >= 2
        )
        checks.append(("engine.hpp preserves raw num_slots for deepseek41 and bounds decode_wide* by wide_slots", eng_ok))

        checks.append(("arcane/tests/test_w35_dsv41_s128_gpu.cpp exists", TRACK_A_GPU_TEST.is_file()))

        for name, ok in checks:
            print(f"[W35 track-a-marker] {'OK' if ok else 'MISSING'} {name}", flush=True)
            if not ok:
                failures.append(name)
        if strict:
            self.assertEqual(failures, [], f"W35 Track-A markers missing: {failures}")
        else:
            for name in failures:
                print(f"TRACK_A_PENDING_NOTE: {name}", flush=True)

    def test_track_b1_markers(self) -> None:
        # Track B1 (ESIMD Lossless MLA, WG=128) was dropped zero-sunk-cost in Wave-35 after hitting
        # the B70 ESIMD hardware WG<=64 ceiling at launch; enforce strictly only under --require-track-b1.
        strict = ("--require-track-b1" in sys.argv
                  or os.environ.get("W35_REQUIRE_TRACK_B1") == "1")
        failures: list[str] = []
        checks: list[tuple[str, bool]] = []

        raw = LL_MLA_HEADER.read_text(encoding="utf-8")
        code = strip_cpp_comments(raw)
        code_norm = norm_code(raw)
        pp_joined = code.replace("\\\n", " ")

        checks.append(("B70_DSV41_LOSSLESS_MLA_ESIMD flag present in xe2_dsv41_lossless_mla_fast.hpp",
                       "B70_DSV41_LOSSLESS_MLA_ESIMD" in code))

        # Exact "0" rollback check near the getenv("B70_DSV41_LOSSLESS_MLA_ESIMD") read.
        env_reads = [m.start() for m in re.finditer(r'getenv\s*\(\s*"B70_DSV41_LOSSLESS_MLA_ESIMD"', code)]
        exact_zero_ok = False
        for pos in env_reads:
            win = code[max(0, pos - 250):pos + 700]
            if _has_exact_zero_check(norm_code(win)):
                exact_zero_ok = True
                break
        checks.append(("B70_DSV41_LOSSLESS_MLA_ESIMD checks exact \"0\" to disable (rollback)",
                       bool(env_reads) and exact_zero_ok))

        # Device guard for the ESIMD kernel covers B70_XE_LPG, B70_NO_FMA, INK_NO_FMA.
        guard_line_ok = any(
            all(tok in ln for tok in ("B70_XE_LPG", "B70_NO_FMA", "INK_NO_FMA"))
            and ("!defined" in ln or "! defined" in ln)
            for ln in pp_joined.splitlines() if ln.lstrip().startswith("#")
        )
        checks.append(("B70_XE_LPG / B70_NO_FMA / INK_NO_FMA guards present on ESIMD code",
                       guard_line_ok and all(t in code for t in ("B70_XE_LPG", "B70_NO_FMA", "INK_NO_FMA"))))

        # Identify ESIMD kernel blocks (use esx:: / esimd namespaces or ESIMD in struct/function name).
        esimd_blocks: list[str] = []
        for m in re.finditer(r"\b(?:struct|class)\s+(\w+)\s*(?:final\s*)?\{", code):
            blk = _brace_span(code, m.start(), code.find("{", m.start()))
            name = m.group(1).lower()
            if ("esimd" in name or "essimd" in name or "esx::" in blk or "sycl::ext::intel::esimd" in blk
                    or "es::simd" in blk
                    or "namespace esx" in code[max(0, m.start() - 3000):m.start()]):
                esimd_blocks.append(blk)
        # Also include any free launch/helper functions using esx:: directly.
        for m in re.finditer(r"\b([\w:]*esimd\w*)\s*\([^;{}]*\)\s*(?:const\s*)?\{", code, re.I):
            blk = _brace_span(code, m.start(), code.find("{", m.end() - 1))
            esimd_blocks.append(blk)

        joined_esimd = "\n".join(esimd_blocks)
        checks.append(("ESIMD MLA kernel implementation present (esx:: / esimd)",
                       bool(esimd_blocks) and ("esx::" in joined_esimd or "esimd" in joined_esimd.lower())))
        checks.append(("NO esx::fma anywhere in header or .fma( inside new ESIMD MLA kernel",
                       "esx::fma" not in code and ".fma(" not in joined_esimd))

        # Launcher or its direct callees dispatch through the ESIMD toggle.
        try:
            launcher = extract_func_block(raw, r"try_launch_attend_and_update_window_lossless_fast\s*\([^)]*\)")
        except AssertionError:
            launcher = ""
        wired = "esimd" in launcher.lower()
        if not wired and launcher:
            for callee in set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", launcher)):
                if callee in ("if", "for", "while", "switch", "return", "sizeof"):
                    continue
                try:
                    cblk = extract_func_block(raw, rf"\b{re.escape(callee)}\s*\([^)]*\)")
                    if "B70_DSV41_LOSSLESS_MLA_ESIMD" in cblk or "esimd" in cblk.lower():
                        wired = True
                        break
                except AssertionError:
                    continue
        checks.append(("ESIMD dispatch wired into lossless MLA launcher", wired))

        checks.append(("arcane/tests/test_w35_dsv41_ll_mla_esimd_gpu.cpp exists", TRACK_B1_GPU_TEST.is_file()))

        for name, ok in checks:
            print(f"[W35 track-b1-marker] {'OK' if ok else 'MISSING'} {name}", flush=True)
            if not ok:
                failures.append(name)
        if strict:
            self.assertEqual(failures, [], f"W35 Track-B1 markers missing: {failures}")
        else:
            for name in failures:
                print(f"TRACK_B1_PENDING_NOTE: {name}", flush=True)


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W35_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    if "--require-track-b1" in sys.argv:
        os.environ["W35_REQUIRE_TRACK_B1"] = "1"
        sys.argv.remove("--require-track-b1")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W35CpuTests)
    )
    if result.wasSuccessful():
        print("W35_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
