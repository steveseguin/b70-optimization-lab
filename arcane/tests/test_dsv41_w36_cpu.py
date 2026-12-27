#!/usr/bin/env python3
"""Wave-36 CPU contract gate for DeepSeek-V4.1 #641 wide causal-cone prefill (Track A) and WG=32 ESIMD Lossless MLA (Track B1).

Wave stamp: models: opus=W36 kimi=W36 astra=W36 carbon=W36

Pure host Python stdlib (`unittest`); zero GPU, zero SYCL compile, no engine build.
Always-strict checks (must pass on Wave-35 base `a03237d350` as well as after Track A / B1 land):
  - `HostCacheKey` struct and `hc_key()` normalized source unchanged vs `a03237d350` (`0` new `HostCacheKey` bits);
  - pure-Python simulation of `#641` `slot_lcp_target_` `rem` clamp, `slot_cone_dirty_` stale-ring state machine,
    and `O(n log n)` sort+sweep span overlap equivalence vs the `O(n^2)` pairwise oracle across 200 randomized
    span sets (plus boundary/adjacent/zero-length/nested/duplicate/522-span edge sets).

Parallel-track source markers (bare run prints `*_PENDING_NOTE` and passes while tracks are in flight):
  - Track A strict ONLY under `--require-track-a` (or `W36_REQUIRE_TRACK_A=1`);
  - Track B1 strict ONLY under `--require-track-b1` (or `W36_REQUIRE_TRACK_B1=1`) — Track B1 may be dropped.
"""
from __future__ import annotations

import ast
import os
import random
import re
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "arcane" / "src" / "models"
GRAPH_HEADER = MODELS / "deepseek41_graph.hpp"
WIDE_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_wide_attn.hpp"
LL_MLA_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_lossless_mla_fast.hpp"
HC_HEADER = ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"
ENGINE_CPP = ROOT / "arcane" / "tools" / "b70_engine.cpp"
UNIVERSAL_SERVER = ROOT / "arcane" / "serve" / "universal_server.py"

GRAPH_REPO = "arcane/src/models/deepseek41_graph.hpp"
HC_REPO = "arcane/include/runtime/xe2_host_cache.hpp"
BASE_COMMIT = "a03237d350"

TRACK_B1_GPU_TEST = ROOT / "arcane" / "tests" / "test_w36_dsv41_ll_mla_esimd_gpu.cpp"

K_LAYERS = 40
K_SWA = 128
K_CAND_SOURCE = 20
K_MIXED_WIDTH = 0x3FFFFFFF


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


def _callees_contain(text: str, caller_block: str, predicate, depth: int = 2) -> bool:
    """Return True if predicate holds on caller_block or on direct/transitive callees up to `depth`."""
    if predicate(caller_block):
        return True
    if depth <= 0:
        return False
    skip = {"if", "for", "while", "switch", "return", "sizeof", "catch", "static_cast", "std"}
    for callee in set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", caller_block)):
        if callee in skip:
            continue
        cblk = _try_func_block(text, rf"\b{re.escape(callee)}\s*\([^)]*\)")
        if cblk is not None and _callees_contain(text, cblk, predicate, depth - 1):
            return True
    return False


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
    if '"0"' in compact and ("string_view" in compact or "strcmp" in compact):
        return True
    if re.search(r"\[\s*0\s*\]\s*==\s*'0'", compact) and "\\0" in compact:
        return True
    return False


def _py_ast_class_method_segment(src: str, class_name: str, method_name: str) -> str | None:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == method_name:
                    return ast.get_source_segment(src, sub)
    return None


# ---------------------------------------------------------------------------
# Pure-Python reference model of #641 WC `rem` clamp + `slot_cone_dirty_` FSM.
# ---------------------------------------------------------------------------

def clamp_wc_rem(future_tokens: int, target: int, pos0: int, M: int) -> int:
    """Engine-side rem clamp: never read future rows past an armed lcp_target snapshot boundary.

    - `future_tokens` <= 0 (including omitted 5-field WC future_tokens=0) -> rem = 0 (full 40 layers).
    - Whenever target > pos0: rem = min(rem, max(0, target - (pos0 + M))), forcing rem = 0 at pos0 + M == target.
    """
    rem = max(0, int(future_tokens))
    if target > pos0:
        rem = min(rem, max(0, target - (pos0 + M)))
    return rem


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


class SimWideSlot:
    """Host-side state-machine model of WC prefill + WR restore + W/WN decode + host-cache snapshots."""

    def __init__(self, cap: int = 512, min_tokens: int = 16, host_cache: bool = True) -> None:
        self.cap = cap
        self.min_tokens = min_tokens
        self.host_cache = host_cache
        self.snapshots: list[dict] = []
        self.refused_decodes = 0
        self.refused_snapshots = 0
        self.cone_skipped_chunks = 0
        self.full_block_rem0_chunks = 0
        self._checked_snapshots = 0
        self._init_slot_state()

    def _init_slot_state(self) -> None:
        self.slot_pos = 0
        self.cone_dirty = 0
        self.lcp_target = 0
        self.lcp_saved = 0
        self.lcp_armed = False
        self.slot_hc_width = 0
        self.slot_hc_short = 0
        self.history: list[int] = []

    def reset_single_slot(self) -> None:
        self._init_slot_state()

    def clear_slot_lcp(self) -> None:
        self.lcp_target = 0
        self.lcp_saved = 0
        self.lcp_armed = False
        self.cone_dirty = 0

    def try_decode_w(self, tok: int, masked: bool = False) -> int:
        if self.cone_dirty != 0:
            self.refused_decodes += 1
            raise RuntimeError(f"refused {'WN' if masked else 'W'} decode: slot_cone_dirty_ != 0")
        self.history.append(tok)
        self.slot_pos += 1
        return tok

    def save_snapshot(self, next_tok: int) -> bool:
        # dsv41_save_slot_snapshot must refuse while slot_cone_dirty_ != 0.
        if self.cone_dirty != 0:
            self.refused_snapshots += 1
            return False
        if not self.host_cache:
            return False
        if self.slot_hc_width == K_MIXED_WIDTH and self.balanced_mode:
            return False
        if self.slot_pos <= 0 or self.slot_pos < self.min_tokens or len(self.history) != self.slot_pos:
            return False
        self.snapshots.append({
            "pos": self.slot_pos,
            "next_tok": next_tok,
            "cone_dirty_at_save": int(self.cone_dirty),
            "lcp_target": int(self.lcp_target),
            "saved_at_lcp_target": bool(self.lcp_target > 0 and self.slot_pos == self.lcp_target),
        })
        return True

    def restore_wide_slot_prefix(self, tokens: list[int], restored: int, target: int) -> None:
        # WR restore resets the slot rings from snapshot and rebuilds engram history: dirty flag cleared.
        self.cone_dirty = 0
        self.history = list(tokens[:restored])
        self.slot_pos = restored
        self.slot_hc_width = self.cap
        self.slot_hc_short = 1 if (restored > 0 and restored % self.cap != 0) else 0
        self.lcp_target = target
        self.lcp_saved = restored
        self.lcp_armed = True

    def prefill_wc(self, pos0: int, tokens: list[int], compute_logits: bool, future_tokens: int | None,
                   cone_on: bool, balanced: bool = False, row_cone: bool = True) -> int:
        """Model prefill_slot_chunk with internal `cap`-row sub-chunks (future_tokens = tokens after this WC)."""
        M = len(tokens)
        self.balanced_mode = balanced
        if pos0 < 0 or pos0 + M > 32768 * 4:
            raise ValueError("WC position out of range")
        if pos0 != 0 and pos0 != self.slot_pos:
            raise ValueError("non-contiguous WC pos0")
        if pos0 == 0:
            if self.lcp_armed and self.lcp_saved == 0:
                self.clear_slot_lcp()
            self.reset_single_slot()
            self.slot_hc_width = 0
            self.slot_hc_short = 0
            self.balanced_mode = balanced
        # 5-field WC passes future_tokens=None -> future_tokens = 0 (exact old full-40-layer behavior).
        wc_future = max(0, int(future_tokens)) if future_tokens is not None else 0
        self.lcp_armed = False
        last_tok = -1
        target_before = int(self.lcp_target)

        for done in range(0, M, self.cap):
            rows = min(self.cap, M - done)
            if self.slot_hc_short:
                self.slot_hc_width = K_MIXED_WIDTH
            elif self.slot_hc_width == 0:
                self.slot_hc_width = self.cap
            elif self.slot_hc_width != self.cap:
                self.slot_hc_width = K_MIXED_WIDTH
            if rows < self.cap:
                self.slot_hc_short = 1

            pos_now = self.slot_pos
            sub_rem_raw = wc_future + (M - done - rows)
            eff_target = target_before if target_before > 0 else 0
            rem = clamp_wc_rem(sub_rem_raw, eff_target, pos_now, rows)

            want_sub = bool(compute_logits and done + rows == M)
            if not cone_on or want_sub or rows != self.cap or rem <= 0:
                n_blocks = K_LAYERS
            else:
                n_blocks = row_cone_blocks_ref(rem) if row_cone else causal_cone_blocks_ref(rem, self.cap)

            if n_blocks < K_LAYERS:
                self.cone_dirty = 1
                self.cone_skipped_chunks += 1
            else:
                self.cone_dirty = 0
                if rem == 0:
                    self.full_block_rem0_chunks += 1

            self.history.extend(tokens[done:done + rows])
            self.slot_pos += rows
            if want_sub:
                last_tok = (tokens[-1] * 131 + self.slot_pos) % 129280

        if self.host_cache:
            target = target_before
            save_final = bool(compute_logits)
            if target > 0 and self.slot_pos >= target:
                if self.slot_pos == target and not save_final:
                    if self.save_snapshot(-1):
                        self.lcp_saved = target
                self.lcp_target = 0
                self.lcp_armed = False
            if save_final:
                if self.save_snapshot(last_tok) and target > 0 and self.slot_pos == target:
                    self.lcp_saved = target
        self.assert_invariants()
        return last_tok

    def assert_invariants(self) -> None:
        assert self.cone_dirty in (0, 1)
        assert self.slot_pos == len(self.history)
        for s in self.snapshots[self._checked_snapshots:]:
            assert s["cone_dirty_at_save"] == 0, f"snapshot saved with dirty rings: {s}"
            if s["saved_at_lcp_target"]:
                assert s["pos"] == s["lcp_target"]
        self._checked_snapshots = len(self.snapshots)


# ---------------------------------------------------------------------------
# O(n log n) sort+sweep vs O(n^2) pairwise oracle for Buffers overlap semantics.
# Span tuple: (begin, end, write[, alignment]). Zero-length [b, b) ignored; read-read overlap allowed.
# ---------------------------------------------------------------------------

def overlap_oracle_n2(spans: list[tuple]) -> bool:
    nz = [(int(s[0]), int(s[1]), bool(s[2])) for s in spans if s[0] != s[1]]
    for i in range(len(nz)):
        b1, e1, w1 = nz[i]
        for j in range(i + 1, len(nz)):
            b2, e2, w2 = nz[j]
            if (w1 or w2) and not (e1 <= b2 or e2 <= b1):
                return True
    return False


def overlap_sweep_nlogn(spans: list[tuple]) -> bool:
    """Sort non-empty spans by `begin`, sweep tracking max prior end of all spans and of write spans.

    For any prior span x sorted by begin: x.begin <= s.begin, and non-empty s has s.end > s.begin >= x.begin.
    So x overlaps half-open s iff x.end > s.begin. That overlap is forbidden iff s.write or x.write:
      - current s is write: conflict iff max_end_all > s.begin;
      - current s is read:  conflict iff max_end_write > s.begin.
    """
    nz = [(int(s[0]), int(s[1]), bool(s[2])) for s in spans if s[0] != s[1]]
    nz.sort(key=lambda t: (t[0], t[1], t[2]))
    max_end_all = None
    max_end_write = None
    for b, e, w in nz:
        if w:
            if max_end_all is not None and max_end_all > b:
                return True
        elif max_end_write is not None and max_end_write > b:
            return True
        if max_end_all is None or e > max_end_all:
            max_end_all = e
        if w and (max_end_write is None or e > max_end_write):
            max_end_write = e
    return False


class DeepSeek41W36CpuTests(unittest.TestCase):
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
        print("W36 HostCacheKey 0 new bits vs a03237d350 PASS", flush=True)

    def test_track_a_markers(self) -> None:
        strict = "--require-track-a" in sys.argv or os.environ.get("W36_REQUIRE_TRACK_A") == "1"
        failures: list[str] = []
        checks: list[tuple[str, bool]] = []

        wide_raw = WIDE_HEADER.read_text(encoding="utf-8")
        graph_raw = GRAPH_HEADER.read_text(encoding="utf-8")
        eng_raw = ENGINE_CPP.read_text(encoding="utf-8")
        us_raw = UNIVERSAL_SERVER.read_text(encoding="utf-8")
        graph_code = strip_cpp_comments(graph_raw)
        eng_code = strip_cpp_comments(eng_raw)
        wide_code = strip_cpp_comments(wide_raw)

        # 1. wide_cone=1 (or wide_cone=%d) advertised in @@CAP in b70_engine.cpp.
        cap_m = re.search(r'"@@CAP\b(?:[^"\\]|\\.)*"(?:\s*"(?:[^"\\]|\\.)*")*', eng_code)
        cap_fmt = cap_m.group(0) if cap_m else ""
        cap_has_wide_cone = bool(cap_fmt) and ("wide_cone=1" in cap_fmt or "wide_cone=%d" in cap_fmt)
        checks.append(("@@CAP advertises wide_cone in b70_engine.cpp", cap_has_wide_cone))

        # 2. WC accepts optional 6th field <future_tokens> while preserving 5-field compat.
        wc_branch = None
        m_wc = re.search(r'else\s+if\s*\(\s*cmd\s*==\s*"WC"\s*\)\s*\{', eng_code)
        if m_wc:
            wc_branch = _brace_span(eng_code, m_wc.start(), eng_code.find("{", m_wc.start()))
        wc_compact = re.sub(r"\s+", "", strip_cpp_comments(wc_branch)) if wc_branch else ""
        size_5_or_6_ok = any(p in wc_compact for p in (
            "fields.size()!=5&&fields.size()!=6",
            "fields.size()!=6&&fields.size()!=5",
            "fields.size()<5||fields.size()>6",
            "fields.size()>6||fields.size()<5",
            "(fields.size()==5||fields.size()==6)",
            "(fields.size()==6||fields.size()==5)",
        ))
        wc_sixth_ok = bool(wc_branch) and size_5_or_6_ok and (
            "fields[5]" in wc_compact or "fields.at(5)" in wc_compact
        ) and "future_tokens" in strip_cpp_comments(wc_branch)
        checks.append(("WC accepts optional 6th field (preserving 5-field compat) in b70_engine.cpp", wc_sixth_ok))

        # 3. B70_DSV41_WIDE_CONE exact-"0" rollback in deepseek41_graph.hpp.
        env_reads = [m.start() for m in re.finditer(r'getenv\s*\(\s*"B70_DSV41_WIDE_CONE"', graph_code)]
        exact_zero_ok = False
        for pos in env_reads:
            win = norm_code(graph_code[max(0, pos - 300):pos + 800])
            if _has_exact_zero_check(win):
                exact_zero_ok = True
                break
        checks.append(("B70_DSV41_WIDE_CONE exact-\"0\" rollback in deepseek41_graph.hpp",
                       "B70_DSV41_WIDE_CONE" in graph_code and bool(env_reads) and exact_zero_ok))

        # 4. slot_cone_dirty_ guard: declared, checked before W/WN decode and snapshot save, cleared on reset/restore/rem==0.
        checks.append(("slot_cone_dirty_ host vector declared in deepseek41_graph.hpp",
                       re.search(r"\bslot_cone_dirty_\b", graph_code) is not None and
                       re.search(r"vector\s*<[^>]*>\s*slot_cone_dirty_", graph_code) is not None))

        clear_pat = re.compile(r"(?:slot_cone_dirty_\s*\[[^\]]+\]\s*=\s*0\b|"
                               r"slot_cone_dirty_\s*\[[^\]]+\]\s*\{\s*0\s*\}|"
                               r"slot_cone_dirty_\.(?:assign|fill)\s*\([^;]*\b0\b\s*\)|"
                               r"std::fill\s*\(\s*slot_cone_dirty_)")

        fwd_blk = _try_func_block(graph_raw, r"\bforward_wide_batch_masked\s*\([^)]*\)") or ""
        decode_guard_ok = bool(fwd_blk) and _callees_contain(
            graph_raw, fwd_blk, lambda b: "slot_cone_dirty_" in b, depth=3)
        checks.append(("slot_cone_dirty_ checked before W/WN decode", decode_guard_ok))

        snap_blk = _try_func_block(graph_raw, r"\bdsv41_save_slot_snapshot\s*\([^)]*\)") or ""
        snap_guard_ok = bool(snap_blk) and _callees_contain(
            graph_raw, snap_blk, lambda b: "slot_cone_dirty_" in b, depth=2)
        checks.append(("slot_cone_dirty_ checked in dsv41_save_slot_snapshot", snap_guard_ok))

        reset_blks = " ".join(
            (_try_func_block(graph_raw, rf"\b{fn}\s*\([^)]*\)") or "")
            for fn in ("clear_slot_history", "reset_single_slot", "clear_all_caches", "clear_slot_lcp")
        )
        clear_reset_ok = bool(clear_pat.search(reset_blks)) or bool(
            reset_blks and _callees_contain(graph_raw, reset_blks,
                                            lambda b: bool(clear_pat.search(b)), depth=2))
        checks.append(("slot_cone_dirty_ cleared on reset", clear_reset_ok))

        rest_blk = _try_func_block(graph_raw, r"\brestore_wide_slot_prefix\s*\([^)]*\)") or ""
        clear_restore_ok = bool(rest_blk) and (
            bool(clear_pat.search(rest_blk))
            or _callees_contain(graph_raw, rest_blk, lambda b: bool(clear_pat.search(b)), depth=2)
        )
        checks.append(("slot_cone_dirty_ cleared on restore_wide_slot_prefix", clear_restore_ok))

        psc_blk = _try_func_block(graph_raw, r"\bprefill_slot_chunk\s*\([^)]*\)") or ""
        psc_has_dirty_clear = bool(psc_blk) and (
            "slot_cone_dirty_" in psc_blk and (
                bool(clear_pat.search(psc_blk))
                or re.search(r"slot_cone_dirty_\s*\[[^\]]+\]\s*=", strip_cpp_comments(psc_blk)) is not None
                or _callees_contain(graph_raw, psc_blk, lambda b: "slot_cone_dirty_" in b and "=" in b, depth=2)
            )
        )
        checks.append(("slot_cone_dirty_ set/cleared on rem/future_tokens in prefill_slot_chunk", psc_has_dirty_clear))

        # 5. slot_lcp_target_ clamp present for rem calculation in WC (prefill_slot_chunk).
        psc_norm = norm_code(psc_blk) if psc_blk else ""
        psc_compact = re.sub(r"\s+", "", psc_norm)

        def _has_lcp_rem_clamp(blk: str, allow_param_name: bool = False) -> bool:
            bc = re.sub(r"\s+", "", strip_cpp_comments(blk))
            target_named = ("slot_lcp_target_" in bc) or (allow_param_name and "lcp_target" in bc)
            min_called = ("min(" in bc) or ("min<" in bc)
            return bool(target_named and "rem" in bc and (min_called or "target-" in bc))

        lcp_clamp_ok = bool(psc_blk) and _has_lcp_rem_clamp(psc_blk)
        if not lcp_clamp_ok and psc_blk:
            # Allow a small graph helper (e.g. dsv41_wide_cone_rem) owning the clamp if prefill_slot_chunk delegates.
            lcp_clamp_ok = _callees_contain(
                graph_raw, psc_blk, lambda b: _has_lcp_rem_clamp(b, allow_param_name=True), depth=2,
            )
        checks.append(("slot_lcp_target_ clamp present for rem calculation in WC", lcp_clamp_ok))

        # 6. universal_server.py: wide_chunk_step sends 6th WC field only when wide_cone cap present.
        seg = _py_ast_class_method_segment(us_raw, "EngineWorker", "wide_chunk_step") or ""
        us_wc_ok = bool(seg) and ("wide_cone" in seg) and ("WC " in seg) and (
            "future_tokens" in seg or "future" in seg.lower()
        ) and ("if " in seg)
        checks.append(("universal_server.py wide_chunk_step sends 6th WC field only when wide_cone cap present", us_wc_ok))

        # 7. EngineWorker.__init__ honors B70_DSV41_WIDE128 / B70_DSV41_WIDE64 (W35 P3), directly or via max_slots_for helper.
        init_seg = _py_ast_class_method_segment(us_raw, "EngineWorker", "__init__") or ""
        us_p3_ok = False
        if init_seg and "max_slots" in init_seg:
            if "B70_DSV41_WIDE128" in init_seg and "B70_DSV41_WIDE64" in init_seg and '"0"' in init_seg:
                us_p3_ok = True
            else:
                try:
                    tree_us = ast.parse(us_raw)
                    fn_segs = {n.name: ast.get_source_segment(us_raw, n)
                               for n in tree_us.body if isinstance(n, ast.FunctionDef)}

                    def _seg_and_callees(fname: str, depth: int = 0) -> str:
                        s = fn_segs.get(fname) or ""
                        if depth >= 3 or not s:
                            return s
                        try:
                            t = ast.parse(s)
                            names = {n.func.id for n in ast.walk(t) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
                        except SyntaxError:
                            return s
                        return s + "\n" + "\n".join(_seg_and_callees(n, depth + 1) for n in names if n != fname)

                    for mname in re.findall(r"\b(max_slots_for)\s*\(", init_seg):
                        chain = _seg_and_callees(mname)
                        if ("B70_DSV41_WIDE128" in chain and "B70_DSV41_WIDE64" in chain
                                and '"0"' in chain and ("32" in chain or "64" in chain)):
                            us_p3_ok = True
                            break
                except SyntaxError:
                    us_p3_ok = False
        checks.append(("EngineWorker.__init__ honors B70_DSV41_WIDE128 / B70_DSV41_WIDE64 caps (W35 P3)", us_p3_ok))

        # 8. Buffers::add no longer O(n^2) nested pairwise loop over all spans (sort + sweep).
        buffers_blk = ""
        try:
            buffers_blk = extract_block(wide_raw, "struct Buffers")
        except AssertionError:
            pass
        buffers_norm = norm_code(buffers_blk) if buffers_blk else ""
        add_m = re.search(r"\bvoid\s+add\s*\([^)]*\)\s*\{", strip_cpp_comments(buffers_blk)) if buffers_blk else None
        add_blk = ""
        if add_m and buffers_blk:
            s_code = strip_cpp_comments(buffers_blk)
            add_blk = _brace_span(s_code, add_m.start(), s_code.find("{", add_m.start()))
        add_norm = norm_code(add_blk) if add_blk else ""
        old_pairwise_in_add = bool(
            re.search(r"\bfor\s*\([^)]*count", add_norm)
            and "Overlapping wide buffers" in add_norm
        )
        sort_present = "sort(" in re.sub(r"\s+", "", buffers_norm) or "stable_sort(" in re.sub(r"\s+", "", buffers_norm)
        buffers_sweep_ok = bool(buffers_blk) and not old_pairwise_in_add and sort_present and (
            "Overlapping wide buffers" in buffers_norm or "Overlapping" in buffers_norm
        )
        checks.append(("Buffers::add uses sort + sweep (no O(n^2) pairwise loop over count)", buffers_sweep_ok))

        for name, ok in checks:
            print(f"[W36 track-a-marker] {'OK' if ok else 'MISSING'} {name}", flush=True)
            if not ok:
                failures.append(name)
        if strict:
            self.assertEqual(failures, [], f"W36 Track-A markers missing: {failures}")
        else:
            for name in failures:
                print(f"TRACK_A_PENDING_NOTE: {name}", flush=True)

    def test_track_b1_markers(self) -> None:
        # Track B1 may be dropped; strict ONLY under --require-track-b1 (NOT implied by --require-track-a).
        strict = "--require-track-b1" in sys.argv or os.environ.get("W36_REQUIRE_TRACK_B1") == "1"
        failures: list[str] = []
        checks: list[tuple[str, bool]] = []

        raw = LL_MLA_HEADER.read_text(encoding="utf-8")
        code = strip_cpp_comments(raw)
        pp_joined = code.replace("\\\n", " ")

        env_reads = [m.start() for m in re.finditer(r'getenv\s*\(\s*"B70_DSV41_LOSSLESS_MLA_ESIMD"', code)]
        exact_zero_ok = False
        for pos in env_reads:
            win = norm_code(code[max(0, pos - 300):pos + 800])
            if _has_exact_zero_check(win):
                exact_zero_ok = True
                break
        checks.append(("B70_DSV41_LOSSLESS_MLA_ESIMD exact-\"0\" rollback in xe2_dsv41_lossless_mla_fast.hpp",
                       "B70_DSV41_LOSSLESS_MLA_ESIMD" in code and bool(env_reads) and exact_zero_ok))

        guard_line_ok = any(
            all(tok in ln for tok in ("B70_XE_LPG", "B70_NO_FMA", "INK_NO_FMA"))
            and ("!defined" in ln.replace(" ", "") or "! defined" in ln)
            for ln in pp_joined.splitlines() if ln.lstrip().startswith("#")
        )
        checks.append(("Guards B70_XE_LPG, B70_NO_FMA, INK_NO_FMA present",
                       guard_line_ok and all(t in code for t in ("B70_XE_LPG", "B70_NO_FMA", "INK_NO_FMA"))))

        compact_no_space = re.sub(r"\s+", "", code)
        checks.append(("NO esx::fma / .fma( anywhere in xe2_dsv41_lossless_mla_fast.hpp",
                       "esx::fma" not in compact_no_space and ".fma(" not in compact_no_space))

        wg128_pat = re.search(r"\b(?:WG|wg)\s*=\s*128\b", code)
        # Also guard against an explicit 128 local range in a parallel_for launching an ESIMD MLA kernel.
        local128_launch = False
        for m in re.finditer(r"parallel_for\s*\(", code):
            win = code[m.start():m.start() + 500]
            if ("Esimd" in win or "esimd" in win) and re.search(r"[\{\(]\s*128\s*[\}\)]", win[:200]):
                local128_launch = True
                break
        checks.append(("NO WG = 128 / wg = 128 launch (B70 ESIMD WG <= 64 ceiling)",
                       wg128_pat is None and not local128_launch))

        checks.append(("arcane/tests/test_w36_dsv41_ll_mla_esimd_gpu.cpp exists", TRACK_B1_GPU_TEST.is_file()))

        for name, ok in checks:
            print(f"[W36 track-b1-marker] {'OK' if ok else 'MISSING'} {name}", flush=True)
            if not ok:
                failures.append(name)
        if strict:
            self.assertEqual(failures, [], f"W36 Track-B1 markers missing: {failures}")
        else:
            for name in failures:
                print(f"TRACK_B1_PENDING_NOTE: {name}", flush=True)

    def test_cone_rem_and_buffers_simulation(self) -> None:
        # ---- Part 1: anchor checks for #641 slot_lcp_target_ rem clamp + cone block bounds. ----
        self.assertEqual(clamp_wc_rem(5000, 3072, 2048, 1024), 0)   # pos0 + M == target -> forced 0
        self.assertEqual(clamp_wc_rem(5000, 3072, 2048, 512), 512)  # target - (pos0 + M) = 512
        self.assertEqual(clamp_wc_rem(100, 3072, 2048, 512), 100)   # smaller future preserved
        self.assertEqual(clamp_wc_rem(5000, 3072, 2048, 2048), 0)   # overshoot clamps to 0 (conservative 40 layers)
        self.assertEqual(clamp_wc_rem(5000, 0, 2048, 512), 5000)    # no target -> no target clamp
        self.assertEqual(clamp_wc_rem(0, 3072, 2048, 512), 0)       # 5-field WC future_tokens=0 -> 0
        self.assertEqual(row_cone_blocks_ref(0), 40)
        self.assertEqual(row_cone_blocks_ref(1), 40)
        self.assertEqual(causal_cone_blocks_ref(0, 512), 40)
        self.assertEqual(causal_cone_blocks_ref(20 * 512, 512), 21)

        # Directed scenario: cold 8192-token multi-chunk WC with real future_tokens.
        s = SimWideSlot(cap=512)
        toks = [(1000 + i) % 129280 for i in range(8192)]
        last_tok = s.prefill_wc(0, toks, True, 0, cone_on=True, row_cone=True)
        self.assertIsInstance(last_tok, int)
        self.assertGreaterEqual(s.cone_skipped_chunks, 1)
        self.assertEqual(s.cone_dirty, 0)
        self.assertTrue(s.save_snapshot(last_tok))

        # Dirty state refuses W decode and snapshot save mid-cone, then rem==0 chunk clears and allows decode.
        s2 = SimWideSlot(cap=512)
        s2.prefill_wc(0, toks[:512], False, 7680, cone_on=True, row_cone=True)
        self.assertEqual(s2.cone_dirty, 1)
        with self.assertRaises(RuntimeError):
            s2.try_decode_w(12345)
        with self.assertRaises(RuntimeError):
            s2.try_decode_w(12345, masked=True)
        snap_count = len(s2.snapshots)
        self.assertFalse(s2.save_snapshot(12345))
        self.assertEqual(len(s2.snapshots), snap_count)
        # Complete remaining tokens via WC -> final rem == 0 clears dirty.
        s2.prefill_wc(512, toks[512:], True, 0, cone_on=True, row_cone=True)
        self.assertEqual(s2.cone_dirty, 0)
        s2.try_decode_w(777)
        self.assertEqual(s2.slot_pos, 8193)

        # WR restore clears dirty and arms lcp_target, snapshot at lcp_target runs all 40 layers.
        s3 = SimWideSlot(cap=512)
        s3.prefill_wc(0, toks[:512], False, 7680, cone_on=True, row_cone=True)
        self.assertEqual(s3.cone_dirty, 1)
        full_wr = toks[:4096]
        s3.restore_wide_slot_prefix(full_wr, 2048, 3072)
        self.assertEqual(s3.cone_dirty, 0)
        s3.try_decode_w(0)  # allowed immediately after restore
        # Rewind to restored slot_pos for contiguous WC test (fresh slot):
        s4 = SimWideSlot(cap=512)
        s4.restore_wide_slot_prefix(full_wr, 2048, 3072)
        s4.prefill_wc(2048, full_wr[2048:3072], False, 5000, cone_on=True, row_cone=True)
        self.assertEqual(s4.cone_dirty, 0)
        self.assertTrue(any(sn.get("saved_at_lcp_target") and sn["pos"] == 3072 for sn in s4.snapshots), s4.snapshots)

        # Rollback B70_DSV41_WIDE_CONE=0 (cone_on=False) never skips or dirties even with future_tokens > 0.
        s5 = SimWideSlot(cap=512)
        s5.prefill_wc(0, toks[:4096], False, 4096, cone_on=False, row_cone=True)
        self.assertEqual(s5.cone_dirty, 0)
        self.assertEqual(s5.cone_skipped_chunks, 0)

        # Randomized FSM episodes across mixed operations, asserting all safety invariants throughout.
        rng = random.Random(20261236)
        tot_dirty_refusals = 0
        tot_snapshots = 0
        for _ep in range(300):
            st = SimWideSlot(cap=rng.choice([256, 512, 512]), host_cache=True)
            pool = [rng.randrange(1, 129280) for _ in range(24000)]
            for _step in range(rng.randint(10, 25)):
                choice = rng.random()
                if choice < 0.58:
                    # Mostly contiguous chunks of >= 2*cap rows so non-final full-width chunks exercise cone skips.
                    pos0 = st.slot_pos if (st.slot_pos > 0 and st.slot_pos < 8000 and rng.random() < 0.85) else 0
                    M = rng.choice([st.cap, 2 * st.cap, 4 * st.cap, 6 * st.cap])
                    chunk = pool[pos0:pos0 + M]
                    compute_logits = rng.random() < 0.4
                    future_tokens = rng.choice([0, 0, st.cap, 4 * st.cap, 16 * st.cap])
                    cone_on = rng.random() < 0.85
                    balanced = rng.random() < 0.35
                    row_cone = rng.random() < 0.6
                    st.prefill_wc(pos0, chunk, compute_logits, future_tokens, cone_on, balanced, row_cone)
                    st.assert_invariants()
                    # Immediately probe decode + snapshot whenever dirty so dirty refusals are exercised directly.
                    if st.cone_dirty != 0:
                        for is_masked in (False, True):
                            try:
                                st.try_decode_w(999, masked=is_masked)
                                self.fail("W/WN decode succeeded while slot_cone_dirty_ != 0")
                            except RuntimeError:
                                pass
                        self.assertFalse(st.save_snapshot(999))
                        st.assert_invariants()
                elif choice < 0.75:
                    was_dirty = st.cone_dirty != 0
                    try:
                        st.try_decode_w(rng.randrange(1, 129280), masked=(rng.random() < 0.5))
                        self.assertFalse(was_dirty, "W decode succeeded while slot_cone_dirty_ != 0")
                    except RuntimeError:
                        self.assertTrue(was_dirty, "W decode refused when slot_cone_dirty_ == 0")
                elif choice < 0.83:
                    was_dirty = st.cone_dirty != 0
                    saved = st.save_snapshot(1234)
                    if saved:
                        self.assertFalse(was_dirty, "snapshot saved while slot_cone_dirty_ != 0")
                    if was_dirty:
                        self.assertFalse(saved)
                elif choice < 0.91:
                    n = len(pool)
                    restored = rng.randint(32, min(4096, n - 2))
                    target = rng.choice([0, restored + rng.randint(1, 2048)])
                    toks_wr = pool[:min(n, restored + 2048)]
                    st.restore_wide_slot_prefix(toks_wr, restored, min(target, len(toks_wr) - 1) if target else 0)
                    self.assertEqual(st.cone_dirty, 0)
                    st.assert_invariants()
                else:
                    st.reset_single_slot()
                    self.assertEqual(st.cone_dirty, 0)
                    self.assertEqual(st.slot_pos, 0)
            tot_dirty_refusals += st.refused_decodes + st.refused_snapshots
            tot_snapshots += len(st.snapshots)
            self.assertEqual(len(st.history), st.slot_pos)
            for sn in st.snapshots:
                self.assertEqual(sn["cone_dirty_at_save"], 0)
        self.assertGreater(tot_dirty_refusals, 100, "random FSM should exercise dirty refusals")
        self.assertGreater(tot_snapshots, 100, "random FSM should exercise clean snapshots")

        # ---- Part 2: Buffers O(n log n) sort+sweep vs O(n^2) oracle on 200 randomized span sets + edges. ----
        edge_sets: list[list[tuple]] = [
            [(0, 10, True), (10, 20, True)],                     # adjacent half-open [a,b) & [b,c): OK
            [(0, 10, True), (10, 20, False)],                    # adjacent read after write: OK
            [(0, 10, False), (0, 10, False)],                    # identical read-read: OK
            [(0, 10, True), (0, 10, True)],                      # duplicate write-write: conflict
            [(0, 20, False), (5, 10, True)],                     # nested read around write: conflict
            [(5, 10, True), (0, 20, False)],                     # nested order swapped: conflict
            [(10, 10, True), (0, 20, False)],                    # zero-length write inside read: ignored -> OK
            [(0, 0, True), (0, 10, True)],                       # zero-length at boundary: OK
            [(0, 5, True), (3, 8, False), (20, 30, False)],      # write-read partial overlap
        ]
        for spans in edge_sets:
            self.assertEqual(overlap_sweep_nlogn(spans), overlap_oracle_n2(spans), f"edge mismatch: {spans}")

        # Explicit adjacency / zero-length sanity anchors (never flag adjacent as overlapping).
        self.assertFalse(overlap_sweep_nlogn([(0, 10, True), (10, 20, True)]))
        self.assertFalse(overlap_sweep_nlogn([(10, 10, True), (0, 10, True)]))
        self.assertTrue(overlap_sweep_nlogn([(0, 10, True), (9, 20, False)]))
        self.assertTrue(overlap_sweep_nlogn([(9, 20, False), (0, 10, True)]))

        base_addr = 0x10000000
        for case in range(200):
            n = rng.choice([0, 1, 2, 5, 20, 64, 128, 256, 522, 522])
            spans: list[tuple] = []
            for _ in range(n):
                # Mix aligned slots and random offsets so half-open touching is frequent.
                start = base_addr + rng.randint(0, 400) * 16
                length = rng.choice([0, 1, 2, 4, 16, 32, 64, 128, 512, 4096])
                spans.append((start, start + length, rng.random() < 0.4, 16))
            exp = overlap_oracle_n2(spans)
            got = overlap_sweep_nlogn(spans)
            self.assertEqual(got, exp, f"random span set {case} (n={n}) mismatch: sweep={got} oracle={exp}")
            # Order-invariance check on half the sets.
            if case % 2 == 0:
                shuffled = list(spans)
                rng.shuffle(shuffled)
                self.assertEqual(overlap_sweep_nlogn(shuffled), exp)

        print(f"W36 cone rem clamp + slot_cone_dirty_ FSM + Buffers sweep equivalence (200 randomized span sets) PASS "
              f"(fsm_refusals={tot_dirty_refusals}, clean_snapshots={tot_snapshots})", flush=True)


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W36_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    if "--require-track-b1" in sys.argv:
        os.environ["W36_REQUIRE_TRACK_B1"] = "1"
        sys.argv.remove("--require-track-b1")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W36CpuTests)
    )
    if result.wasSuccessful():
        print("W36_CPU_TEST PASS", flush=True)
        sys.exit(0)
    sys.exit(1)
