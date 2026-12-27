#!/usr/bin/env python3
"""Wave-2Y CPU checks for Muse DF2 shortlist / extra-band LRU work.

Standalone script (no GPU required):
  python3 -B arcane/tests/test_muse_2y_shortlist_cpu.py [--strict]

Checks:
  1. Data integrity (always gated):
     - arcane/share/muse-vocab-freq.txt: 49,152 lines, each `<token_id> <count>` with exactly 2 fields,
       no duplicate token IDs, token IDs in [0, 202048), non-negative integer counts in non-increasing order.
  2. Pure-Python reference LRU band eviction policy (always gated):
     - pinned special-token bands (tokens 200000..200031, i.e. bands 12500 and 12501) survive >512 distinct
       extra bands and are never evicted even when oldest;
     - most-recently-used bands stay resident;
     - least-recently-used unpinned band is evicted at capacity (512 extra bands);
     - reset restores pinned bands and clears unpinned bands; base/out-of-vocab tokens are not inserted as extras.
  3. Header contracts in arcane/src/models/muse_glimmer_graph.hpp (scoped to function/class bodies, comments stripped):
       - 49152 then 30720 auto-shortlist fallback iterating kAutoRows and passing budget through to the real
         `bytes + id_bytes > budget` refusal in copy_df2_short_head
       - B70_MUSE_DF2_EXTRA_LRU env knob defaulting on, df2_extra_lru_ passed to Df2ExtraBands::init, lru_ = lru,
         and `!lru_` guarding BOTH reorder and eviction returns inside touch()
       - special-token loop 200000..200031 (tok < 200032 or tok <= 200031) calling record_df2_token(tok, true),
         record_df2_token forwarding pinned to touch(), pinned_[e] = pinned and `if (pinned) return;`
       - multi-slot host staging: snapshot() into >=2 ring slots with copies of both .bands and .skip, View pointing
         at ring_[slot_], and args.extra_bands_host / extra_skip_host fed from that snapshot (never nullptr or
         df2_extra_bands_.data()).
     Prints PASS or PENDING per contract. Without --strict, PENDING contracts exit 0. With --strict, PENDING fails.
  4. Pure-host C++ behavioral test (g++ -O2 -std=c++20 -fsanitize=address,undefined): compiles Df2ExtraBands verbatim
     and checks pinned survival, LRU eviction, lru=false freeze and ring snapshot isolation.
  5. In-memory mutation self-test: 16 broken header variants must each FAIL their target contract (and the unmutated
     header must pass all 4). --self-test runs only the header contracts, mutation self-test and C++ behavioral test.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ARCANE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_VOCAB_FREQ = ARCANE_DIR / "share" / "muse-vocab-freq.txt"
DEFAULT_HEADER = ARCANE_DIR / "src" / "models" / "muse_glimmer_graph.hpp"

VOCAB_SIZE = 202048
FREQ_LINES_EXPECTED = 49152
BAND_TOKENS = 16
MAX_EXTRA_BANDS = 512
SPECIAL_TOKEN_LO = 200000
SPECIAL_TOKEN_HI_EXCL = 200032  # tokens 200000..200031 inclusive


def check_vocab_freq(path):
    raw_lines = Path(path).read_text(encoding="utf-8").splitlines()
    errors = []
    if len(raw_lines) != FREQ_LINES_EXPECTED:
        errors.append(f"expected {FREQ_LINES_EXPECTED} lines, got {len(raw_lines)}")
    toks = []
    counts = []
    for lineno, ln in enumerate(raw_lines, 1):
        parts = ln.split()
        if len(parts) != 2:
            errors.append(f"line {lineno}: expected 2 fields, got {len(parts)}: {ln!r}")
            continue
        t_s, c_s = parts
        if not re.fullmatch(r"\d+", t_s) or not re.fullmatch(r"\d+", c_s):
            errors.append(f"line {lineno}: non-integer fields: {ln!r}")
            continue
        tok, cnt = int(t_s), int(c_s)
        if not (0 <= tok < VOCAB_SIZE):
            errors.append(f"line {lineno}: token id {tok} outside [0, {VOCAB_SIZE})")
        toks.append(tok)
        counts.append(cnt)
    if len(toks) != len(set(toks)):
        seen = set()
        dup_set = set()
        for t in toks:
            if t in seen:
                dup_set.add(t)
            seen.add(t)
        dupes = sorted(dup_set)[:10]
        errors.append(f"duplicate token ids found ({len(dup_set)} distinct, sample={dupes})")
    non_inc = all(counts[i] >= counts[i + 1] for i in range(len(counts) - 1))
    if not non_inc:
        first_bad = next(i for i in range(len(counts) - 1) if counts[i] < counts[i + 1]) + 1
        errors.append(f"counts not non-increasing near line {first_bad}: {counts[first_bad - 1]} < {counts[first_bad]}")
    return errors


class Df2ExtraLruSim:
    """Reference model of 512-slot extra-band LRU with pinned special bands and base-band exclusion."""

    def __init__(self, capacity=MAX_EXTRA_BANDS, base_bands=frozenset(), vocab_size=VOCAB_SIZE):
        self.capacity = capacity
        self.base_bands = set(base_bands)
        self.vocab_size = vocab_size
        self.pinned = set()
        self.lru = []  # oldest -> newest unpinned extra bands (pinned tracked separately, never evicted)
        self.extra_bands = []  # insertion order for reporting (all non-base extras currently resident)
        self.reset()

    def is_pinned_band(self, band):
        return band in self.pinned

    def _in_base(self, band):
        return band in self.base_bands

    def reset(self):
        self.lru.clear()
        self.pinned.clear()
        self.extra_bands.clear()
        for tok in range(SPECIAL_TOKEN_LO, SPECIAL_TOKEN_HI_EXCL):
            self.record(tok)

    def record(self, tok):
        if tok < 0 or tok >= self.vocab_size:
            return
        band = tok // BAND_TOKENS
        if self._in_base(band):
            return
        is_special = (SPECIAL_TOKEN_LO // BAND_TOKENS) <= band <= ((SPECIAL_TOKEN_HI_EXCL - 1) // BAND_TOKENS)
        if band in self.pinned:
            return  # Pinned bands stay pinned and are never in the unpinned LRU eviction list.
        if band in self.lru:
            self.lru.remove(band)
            self.lru.append(band)
            return
        # New extra band: make room by evicting LRU unpinned band(s) only (never evict pinned).
        while len(self.lru) + len(self.pinned) >= self.capacity and self.lru:
            victim = self.lru.pop(0)
            if victim in self.extra_bands:
                self.extra_bands.remove(victim)
        if is_special:
            self.pinned.add(band)
        else:
            self.lru.append(band)
        self.extra_bands.append(band)

    def record_tokens(self, toks):
        for t in toks:
            self.record(t)

    @property
    def resident_bands(self):
        return set(self.extra_bands)


def check_lru_reference():
    errors = []
    special_bands = {t // BAND_TOKENS for t in range(SPECIAL_TOKEN_LO, SPECIAL_TOKEN_HI_EXCL)}
    if special_bands != {12500, 12501}:
        errors.append(f"unexpected special band ids: {sorted(special_bands)}")

    sim = Df2ExtraLruSim(capacity=512)
    assert_pinned_present = special_bands.issubset(sim.resident_bands)
    if not assert_pinned_present:
        errors.append(f"reset did not pin special bands: resident={sorted(sim.resident_bands)}")

    # Stream >512 distinct non-special, non-base bands (and multiple tokens per band).
    start_band = 3000  # well below special bands 12500/12501
    distinct_unpinned = 2000
    for b in range(start_band, start_band + distinct_unpinned):
        sim.record(b * BAND_TOKENS)
        sim.record(b * BAND_TOKENS + 7)  # same band touched twice: must not duplicate entries
    resident = sim.resident_bands
    if not special_bands.issubset(resident):
        errors.append("pinned special bands were evicted after >512 distinct extra bands")
    if len(resident) != sim.capacity or len(sim.extra_bands) != sim.capacity:
        errors.append(f"resident count {len(resident)} (list {len(sim.extra_bands)}) != capacity {sim.capacity}")
    expected_unpinned_last = set(
        range(start_band + distinct_unpinned - (512 - len(special_bands)), start_band + distinct_unpinned)
    )
    if (resident - special_bands) != expected_unpinned_last:
        errors.append("after streaming distinct bands, surviving unpinned bands are not the most recent ones")

    # MRU touch protects an old band and LRU unpinned band is evicted next.
    sim2 = Df2ExtraLruSim(capacity=512)
    for b in range(5000, 5000 + 600):
        sim2.record(b * BAND_TOKENS)
    # Oldest unpinned right now is band 5000 + (600 - 510) = 5090 (510 unpinned + 2 pinned = 512).
    lru_oldest = sim2.lru[0]
    lru_second = sim2.lru[1]
    sim2.record(lru_oldest * BAND_TOKENS + 3)  # touch LRU band -> becomes MRU
    if sim2.lru[-1] != lru_oldest:
        errors.append("touching a resident band did not move it to MRU")
    new_band = 9000
    sim2.record(new_band * BAND_TOKENS)
    if lru_second in sim2.resident_bands:
        errors.append("least-recently-used unpinned band was not evicted when at capacity")
    if lru_oldest not in sim2.resident_bands:
        errors.append("most-recently-used touched band was wrongly evicted")
    if new_band not in sim2.resident_bands:
        errors.append("newly inserted band is not resident")

    # Pinned bands never evicted even after many more streams and never touched since reset.
    sim3 = Df2ExtraLruSim(capacity=512)
    for k in range(5):
        for b in range(10000 + k * 1000, 10000 + (k + 1) * 1000):
            if 12500 <= b <= 12501:
                continue
            sim3.record(b * BAND_TOKENS)
    if not special_bands.issubset(sim3.resident_bands):
        errors.append("pinned bands evicted under repeated churn without being touched")
    if len(sim3.lru) + len(sim3.pinned) > 512:
        errors.append("LRU + pinned exceeds capacity")

    # Reset clears unpinned and re-pins special bands; out-of-range and base bands excluded.
    base_set = {0, 1, 2, 3}
    sim4 = Df2ExtraLruSim(capacity=512, base_bands=base_set)
    sim4.record(-1)
    sim4.record(VOCAB_SIZE)
    sim4.record(1 * BAND_TOKENS + 3)  # band 1 is in base_bands -> excluded from extras
    if 1 in sim4.resident_bands:
        errors.append("base band leaked into extra resident set")
    sim4.record(7000 * BAND_TOKENS)
    sim4.reset()
    if sim4.resident_bands != special_bands:
        errors.append(f"after reset expected only pinned special bands, got {sorted(sim4.resident_bands)[:8]}")

    return errors


def strip_cpp_comments(text):
    """Remove // and /* */ comments while preserving string literals (so comments don't fake contracts)."""
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    out = []
    for line in text.splitlines():
        res = []
        in_str = None
        esc = False
        i = 0
        while i < len(line):
            ch = line[i]
            if in_str:
                res.append(ch)
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == in_str:
                    in_str = None
                i += 1
                continue
            if ch in ("\"", "'"):
                in_str = ch
                res.append(ch)
                i += 1
                continue
            if ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                break
            res.append(ch)
            i += 1
        out.append("".join(res))
    return "\n".join(out)


def _matching_brace(text, open_pos):
    """Index of the '}' matching text[open_pos] == '{', skipping C++ string and character literals (comments already stripped)."""
    depth = 0
    in_str = None
    esc = False
    for i in range(open_pos, len(text)):
        ch = text[i]
        if in_str is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'"):
            in_str = ch
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("unbalanced braces in C++ text")


def _body_after_match(code, m):
    open_pos = code.find("{", m.end() - 1)
    if open_pos < 0:
        raise ValueError("no opening brace after declaration")
    close_pos = _matching_brace(code, open_pos)
    return code[open_pos + 1: close_pos]


def _function_body(code, pattern):
    m = re.search(pattern, code)
    return _body_after_match(code, m) if m else ""


def extract_cpp_class(code, class_name):
    """Return `class <name> { ... };` verbatim from comment-stripped code."""
    m = re.search(r"\bclass\s+" + re.escape(class_name) + r"\s*\{", code)
    if not m:
        raise ValueError(f"class {class_name} not found")
    close_pos = _matching_brace(code, code.find("{", m.end() - 1))
    tail = close_pos + 1
    has_semi = tail < len(code) and code[tail] == ";"
    if has_semi:
        tail += 1
    return code[m.start():tail] + ("" if has_semi else ";")


def check_header_text(raw):
    code = strip_cpp_comments(raw)
    results = {}
    cls_body = _function_body(code, r"class\s+Df2ExtraBands\s*\{") if re.search(r"class\s+Df2ExtraBands\s*\{", code) else ""

    # 1) 49152 then 30720 in kAutoRows, loop over kAutoRows passing `rows` and `budget` to copy_df2_short_head, and
    #    a real `bytes + id_bytes > budget` refusal inside copy_df2_short_head.
    init_body = _function_body(code, r"bool\s+init_df2_short_head\s*\([^)]*\)\s*\{")
    copy_body = _function_body(code, r"bool\s+copy_df2_short_head\s*\([^)]*\)\s*\{")
    arr_ok = bool(re.search(r"kAutoRows\s*\[\s*\]\s*=\s*\{\s*49152\s*,\s*30720\s*\}", init_body))
    loop_m = re.search(r"for\s*\([^:()]+\s*:\s*kAutoRows\s*\)\s*\{", init_body)
    loop_ok = False
    if loop_m:
        loop_body = _body_after_match(init_body, loop_m)
        loop_ok = bool(re.search(r"copy_df2_short_head\s*\(\s*path\s*,\s*rows\s*,\s*budget\b", loop_body))
    non_auto_budget_ok = bool(
        re.search(r"copy_df2_short_head\s*\(\s*path\s*,\s*df2_shortlist_\s*/\s*64\s*\*\s*64\s*,\s*budget\s*,\s*why\s*\)", init_body)
    )
    budget_gate_ok = bool(
        re.search(r"if\s*\(\s*bytes\s*\+\s*id_bytes\s*>\s*budget\s*\)\s*return\s+[^;]{0,300}\bfalse\s*;", copy_body)
    )
    results["auto_49152_budget_fallback_30720"] = bool(arr_ok and loop_ok and non_auto_budget_ok and budget_gate_ok)

    # 2) Env knob default on -> df2_extra_lru_ -> init(lru) -> lru_ = lru, and `!lru_` guarding BOTH reorder and eviction.
    lru_default_ok = bool(re.search(r'env_flag\(\s*"B70_MUSE_DF2_EXTRA_LRU"\s*,\s*true\s*\)', code))
    lru_init_body = _function_body(code, r"\binit_df2_bands\s*\(\s*\)\s*\{")
    lru_wiring_ok = bool(re.search(r"df2_extra_bands_\.init\s*\(\s*bands\s*,\s*df2_extra_lru_\s*\)", lru_init_body))
    touch_body = _function_body(cls_body, r"void\s+touch\s*\([^)]*\)\s*\{") if cls_body else ""
    lru_member_ok = bool(
        cls_body
        and re.search(r"\blru_\s*=\s*lru\s*;", cls_body)
        and re.search(r"\bbool\s+lru_\s*=\s*true\s*;", cls_body)
    )
    lru_guards_ok = bool(
        re.search(r"if\s*\(\s*!lru_\s*\|\|\s*pinned_\[e\]\s*\|\|\s*e\s*==\s*newest_\s*\)\s*return\s*;", touch_body)
        and re.search(r"if\s*\(\s*!lru_\s*\|\|\s*oldest_\s*==\s*kNone\s*\)\s*return\s*;", touch_body)
    )
    results["extra_lru_env_default_on_rollback_0"] = bool(
        lru_default_ok and lru_wiring_ok and lru_member_ok and lru_guards_ok
    )

    # 3) Exact special-token loop 200000..200031 pinned, touch pinned check and pin storage, touch call wired with pinned.
    reset_body = _function_body(code, r"\breset_df2_bands\s*\(\s*\)\s*\{")
    record_body = _function_body(code, r"\brecord_df2_token\s*\([^)]*\)\s*\{")
    special_loop_ok = bool(
        re.search(r"df2_extra_bands_\.reset\s*\(\s*\)\s*;", reset_body)
        and re.search(
            r"for\s*\(\s*int32_t\s+tok\s*=\s*200000\s*;\s*tok\s*(?:<\s*200032|<=\s*200031)\s*;\s*(?:\+\+tok|tok\+\+)\s*\)"
            r"\s*(?:\{\s*)?record_df2_token\s*\(\s*tok\s*,\s*true\s*\)\s*;",
            reset_body,
        )
    )
    pin_touch_ok = bool(
        re.search(r"df2_extra_bands_\.touch\s*\([^;]*,\s*pinned\s*\)\s*;", record_body)
        and re.search(r"\bpinned_\[e\]\s*=\s*pinned\s*;", cls_body)
        and re.search(r"if\s*\(\s*pinned\s*\)\s*return\s*;", cls_body)
    )
    results["special_bands_200000_200031_pinned"] = bool(special_loop_ok and pin_touch_ok)

    # 4) Multi-slot ring snapshot feeding both extra_bands_host and extra_skip_host (never nullptr / direct .data()).
    snap_body = _function_body(cls_body, r"\bView\s+snapshot\s*\(\s*\)\s*\{") if cls_body else ""
    kslots_m = re.search(r"\bkSlots\s*=\s*(\d+)\b", cls_body)
    kslots_ok = bool(kslots_m and int(kslots_m.group(1)) >= 2)
    ring_copy_ok = bool(
        re.search(r"slot_\s*=\s*\(\s*slot_\s*\+\s*1\s*\)\s*%\s*kSlots", snap_body)
        and re.search(r"std::copy(?:_n)?\s*\([^;]*ring_\[slot_\]\.bands", snap_body)
        and re.search(r"std::copy(?:_n)?\s*\([^;]*ring_\[slot_\]\.skip", snap_body)
        and re.search(
            r"return\s*\{\s*ring_\[slot_\]\.bands\.data\(\)\s*,\s*ring_\[slot_\]\.skip\.data\(\)\s*,\s*count_\s*\}",
            snap_body,
        )
    )
    snap_var_m = re.search(r"\bauto\s+(\w+)\s*=\s*df2_extra_bands_\.snapshot\s*\(\s*\)\s*;", code)
    bands_rhs = [m.strip() for m in re.findall(r"\bextra_bands_host\s*=\s*([^;]+);", code)]
    skip_rhs = [m.strip() for m in re.findall(r"\bextra_skip_host\s*=\s*([^;]+);", code)]

    def rhs_clean(rhs_list, want):
        return bool(
            want in rhs_list
            and all(r != "nullptr" and "df2_extra_bands_" not in r for r in rhs_list)
        )

    wiring_ok = False
    if snap_var_m:
        v = snap_var_m.group(1)
        wiring_ok = rhs_clean(bands_rhs, f"{v}.bands") and rhs_clean(skip_rhs, f"{v}.skip") and bool(
            re.search(r"\bnum_extra\s*=\s*" + re.escape(v) + r"\.count\s*;", code)
        )
    results["multi_slot_host_staging_extra_bands"] = bool(kslots_ok and ring_copy_ok and wiring_ok)
    results["_details"] = {
        "extra_bands_host_rhs": bands_rhs,
        "extra_skip_host_rhs": skip_rhs,
        "kslots": int(kslots_m.group(1)) if kslots_m else 0,
        "ring_copy_ok": ring_copy_ok,
        "loop_ok": loop_ok,
        "budget_gate_ok": budget_gate_ok,
    }
    return results


def check_header_contracts(header_path):
    return check_header_text(Path(header_path).read_text(encoding="utf-8"))


def header_contracts_ok(res):
    return all(ok for name, ok in res.items() if not name.startswith("_"))


def run_mutation_self_test(header_raw):
    """In-memory broken variants: each must fail its target contract (and baseline must pass all 4)."""
    errors = []
    base = check_header_text(header_raw)
    if not header_contracts_ok(base):
        bad = [k for k, v in base.items() if not k.startswith("_") and not v]
        errors.append(f"unmutated header failed baseline contracts: {bad}")
        return errors

    mutations = [
        ("auto_kAutoRows_swapped_30720_49152", "auto_49152_budget_fallback_30720",
         "static constexpr int kAutoRows[] = {49152, 30720};",
         "static constexpr int kAutoRows[] = {30720, 49152};"),
        ("auto_loop_only_30720", "auto_49152_budget_fallback_30720",
         "static constexpr int kAutoRows[] = {49152, 30720};",
         "static constexpr int kAutoRows[] = {30720};"),
        ("budget_comparison_removed", "auto_49152_budget_fallback_30720",
         "if (bytes + id_bytes > budget)", "if (false)"),
        ("lru_init_arg_forced_off", "extra_lru_env_default_on_rollback_0",
         "df2_extra_bands_.init(bands, df2_extra_lru_);",
         "df2_extra_bands_.init(bands, false);"),
        ("lru_member_forced_off", "extra_lru_env_default_on_rollback_0",
         "lru_ = lru;", "lru_ = false;"),
        ("lru_eviction_unguarded", "extra_lru_env_default_on_rollback_0",
         "if (!lru_ || oldest_ == kNone) return;", "if (oldest_ == kNone) return;"),
        ("lru_reorder_unguarded", "extra_lru_env_default_on_rollback_0",
         "if (!lru_ || pinned_[e] || e == newest_) return;", "if (pinned_[e] || e == newest_) return;"),
        ("pin_assignment_forced_false", "special_bands_200000_200031_pinned",
         "pinned_[e] = pinned;", "pinned_[e] = false;"),
        ("special_loop_stops_early", "special_bands_200000_200031_pinned",
         "for (int32_t tok = 200000; tok < 200032; ++tok)",
         "for (int32_t tok = 200000; tok < 200016; ++tok)"),
        ("special_tokens_recorded_unpinned", "special_bands_200000_200031_pinned",
         "record_df2_token(tok, true);", "record_df2_token(tok, false);"),
        ("band_touch_call_disabled", "special_bands_200000_200031_pinned",
         "df2_extra_bands_.touch(band, df2_short_head_ ? band_base_mask_[band] : uint16_t(0), pinned);",
         "(void)band;"),
        ("pin_never_skips_lru_list", "special_bands_200000_200031_pinned",
         "if (pinned) return;", ""),
        ("extra_bands_host_nullptr", "multi_slot_host_staging_extra_bands",
         "args.extra_bands_host = extra.bands;", "args.extra_bands_host = nullptr;"),
        ("extra_skip_host_nullptr", "multi_slot_host_staging_extra_bands",
         "args.extra_skip_host = extra.skip;", "args.extra_skip_host = nullptr;"),
        ("extra_bands_host_direct_data_ptr", "multi_slot_host_staging_extra_bands",
         "args.extra_bands_host = extra.bands;", "args.extra_bands_host = df2_extra_bands_.data();"),
        ("ring_shrunk_to_one_slot", "multi_slot_host_staging_extra_bands",
         "kSlots = 4;", "kSlots = 1;"),
    ]
    for name, target_key, old, new in mutations:
        count = header_raw.count(old)
        if count != 1:
            errors.append(f"mutation {name}: expected exactly 1 occurrence of pattern, found {count}: {old!r}")
            continue
        mutated = header_raw.replace(old, new, 1)
        res = check_header_text(mutated)
        if res.get(target_key) is not False or header_contracts_ok(res):
            errors.append(
                f"mutation {name} was NOT caught: target={target_key}={res.get(target_key)} "
                f"all_pass={header_contracts_ok(res)}"
            )
    return errors


CPP_BEHAVIORAL_MAIN = r"""
static int c_checks = 0, c_failures = 0;
static void c_check(bool ok, const char* what, int line) {
    ++c_checks;
    if (!ok) {
        if (c_failures < 40) std::printf("CPP_FAIL line=%d %s\n", line, what);
        ++c_failures;
    }
}
#define C_CHECK(cond) c_check((cond), #cond, __LINE__)

struct SnapCopy {
    std::vector<uint16_t> bands, skip;
    int count = 0;
};
static SnapCopy copy_view(const Df2ExtraBands::View& v) {
    SnapCopy s;
    s.count = v.count;
    if (v.count > 0) {
        s.bands.assign(v.bands, v.bands + v.count);
        s.skip.assign(v.skip, v.skip + v.count);
    }
    return s;
}
static bool has_band(const SnapCopy& s, uint16_t b) {
    return std::find(s.bands.begin(), s.bands.end(), b) != s.bands.end();
}
static int index_of_band(const SnapCopy& s, uint16_t b) {
    for (size_t i = 0; i < s.bands.size(); ++i)
        if (s.bands[i] == b) return int(i);
    return -1;
}
static void pin_special(Df2ExtraBands& b) {
    for (int tok = 200000; tok < 200032; ++tok) b.touch(size_t(tok) / 16, uint16_t(0x1100u + (tok / 16)), true);
}

int main() {
    static_assert(Df2ExtraBands::kCap == 512, "capacity contract");
    const int vocab_bands = 202048 / 16;
    C_CHECK(Df2ExtraBands::kSlots >= 2);
    C_CHECK((200000 / 16) == 12500 && (200031 / 16) == 12501);

    // 1) Pinned special bands 12500 / 12501 survive >512 unpinned insertions and never enter the unpinned eviction pool.
    {
        Df2ExtraBands b;
        C_CHECK(!b.enabled());
        b.init(vocab_bands, true);
        C_CHECK(b.enabled());
        b.reset();
        pin_special(b);
        for (int band = 100; band < 800; ++band) b.touch(size_t(band), uint16_t(band & 0xffff), false);
        SnapCopy s = copy_view(b.snapshot());
        C_CHECK(s.count == 512 && int(s.bands.size()) == 512 && int(s.skip.size()) == 512);
        C_CHECK(has_band(s, 12500) && has_band(s, 12501));
        for (size_t i = 0; i < s.bands.size(); ++i) {
            if (s.bands[i] == 12500 || s.bands[i] == 12501)
                C_CHECK(s.skip[i] == uint16_t(0x1100u + s.bands[i]));
        }
        // 510 unpinned survivors must be the most recently inserted 510: 290..799.
        for (int band = 100; band < 800; ++band)
            C_CHECK(has_band(s, uint16_t(band)) == (band >= 290));
    }

    // 2) LRU eviction: touching an old unpinned band makes it MRU; the next eviction removes the old LRU band instead.
    //    Touching a pinned band neither reorders the unpinned LRU nor rewrites the pinned band's skip mask.
    {
        Df2ExtraBands b;
        b.init(vocab_bands, true);
        b.reset();
        pin_special(b);
        for (int band = 5000; band < 5510; ++band) b.touch(size_t(band), uint16_t(band & 0xffff), false);
        b.touch(5000, uint16_t(0xbeef), false);        // LRU unpinned -> MRU unpinned
        b.touch(12500, uint16_t(0xdead), false);       // pinned touch is ignored
        b.touch(9000, uint16_t(0x2222), false);        // forces eviction of current oldest unpinned (5001, not 5000)
        SnapCopy s = copy_view(b.snapshot());
        C_CHECK(s.count == 512);
        C_CHECK(has_band(s, 5000) && !has_band(s, 5001) && has_band(s, 9000));
        C_CHECK(has_band(s, 12500) && has_band(s, 12501));
        const int pi = index_of_band(s, 12500);
        C_CHECK(pi >= 0 && s.skip[pi] == uint16_t(0x1100u + 12500));
    }

    // 3) lru=false freezes insertion, eviction and reorder once full (as touch() implements).
    {
        Df2ExtraBands b;
        b.init(vocab_bands, false);
        for (int i = 0; i < 512; ++i) b.touch(size_t(2000 + i), uint16_t(i + 1), false);
        SnapCopy before = copy_view(b.snapshot());
        C_CHECK(before.count == 512);
        b.touch(9999, uint16_t(7), false);              // new band: refused at capacity when !lru_
        b.touch(2000, uint16_t(99), false);             // existing band: refused reorder when !lru_
        b.touch(2500, uint16_t(100), true);             // even with pinned=true on an existing entry, !lru_ returns
        SnapCopy after = copy_view(b.snapshot());
        C_CHECK(after.count == before.count && after.bands == before.bands && after.skip == before.skip);
        C_CHECK(!has_band(after, 9999));

        // Also frozen below capacity for re-touch order: lru=false leaves a fresh band's position untouched on re-touch.
        Df2ExtraBands b2;
        b2.init(vocab_bands, false);
        b2.touch(10, uint16_t(1), false);
        b2.touch(11, uint16_t(2), false);
        b2.touch(10, uint16_t(3), false);
        SnapCopy s2 = copy_view(b2.snapshot());
        C_CHECK(s2.count == 2 && s2.bands[0] == 10 && s2.bands[1] == 11);
    }

    // 4) Multi-slot ring snapshot isolation: snapshots stay valid across the next kSlots - 1 snapshot() calls while
    //    Df2ExtraBands is mutated, and newer snapshots use distinct ring buffers and reflect the mutations.
    {
        Df2ExtraBands b;
        b.init(vocab_bands, true);
        b.reset();
        pin_special(b);
        for (int band = 100; band < 120; ++band) b.touch(size_t(band), uint16_t(1000 + band), false);

        const Df2ExtraBands::View v0 = b.snapshot();
        const SnapCopy e0 = copy_view(v0);
        C_CHECK(v0.count == e0.count && e0.count == 22);
        C_CHECK(has_band(e0, 100) && has_band(e0, 119) && has_band(e0, 12500) && has_band(e0, 12501));
        std::vector<const uint16_t*> seen_band_ptrs;
        std::vector<const uint16_t*> seen_skip_ptrs;
        seen_band_ptrs.push_back(v0.bands);
        seen_skip_ptrs.push_back(v0.skip);

        // v0 occupies one ring slot. The next kSlots - 1 snapshot() calls use the other kSlots - 1 slots, so none of
        // them may overwrite v0's buffers. Each check below reads v0's original raw pointers directly.
        for (int step = 0; step < Df2ExtraBands::kSlots - 1; ++step) {
            for (int j = 0; j < 5; ++j)
                b.touch(size_t(3000 + step * 100 + j), uint16_t(2000 + step * 10 + j), false);
            for (int j = 0; j < 3; ++j) b.touch(size_t(105 + j), uint16_t(77), false);
            const Df2ExtraBands::View vs = b.snapshot();
            const SnapCopy es = copy_view(vs);
            C_CHECK(has_band(es, uint16_t(3000 + step * 100)));
            C_CHECK(es.bands != e0.bands || es.skip != e0.skip);
            C_CHECK(std::find(seen_band_ptrs.begin(), seen_band_ptrs.end(), vs.bands) == seen_band_ptrs.end());
            C_CHECK(std::find(seen_skip_ptrs.begin(), seen_skip_ptrs.end(), vs.skip) == seen_skip_ptrs.end());
            seen_band_ptrs.push_back(vs.bands);
            seen_skip_ptrs.push_back(vs.skip);
            C_CHECK(v0.count == e0.count);
            C_CHECK(std::equal(e0.bands.begin(), e0.bands.end(), v0.bands));
            C_CHECK(std::equal(e0.skip.begin(), e0.skip.end(), v0.skip));
        }

        b.reset();
        C_CHECK(b.snapshot().count == 0);
    }

    std::printf("CPP_DF2_BEHAVIORAL checks=%d failures=%d %s\n", c_checks, c_failures, c_failures ? "FAIL" : "PASS");
    return c_failures ? 1 : 0;
}
"""


def run_cpp_behavioral_test(header_raw):
    """Compile class Df2ExtraBands verbatim (plus minimal host stubs) with g++ ASan+UBSan and run behavioral checks."""
    errors = []
    code = strip_cpp_comments(header_raw)
    try:
        cls_src = extract_cpp_class(code, "Df2ExtraBands")
    except Exception as e:
        return [f"failed to extract class Df2ExtraBands verbatim: {e}"]

    cpp_src = (
        "#include <algorithm>\n#include <array>\n#include <cstddef>\n#include <cstdint>\n"
        "#include <cstdio>\n#include <vector>\n"
        "namespace muse { namespace kq { inline constexpr int kDf2HeadMaxExtraBands = 512; } }\n\n"
        + cls_src + "\n" + CPP_BEHAVIORAL_MAIN
    )

    with tempfile.TemporaryDirectory(prefix="muse2y_lru_cpp_") as tmp:
        tmp_path = Path(tmp)
        cpp_file = tmp_path / "df2_extra_bands_test.cpp"
        bin_file = tmp_path / "df2_extra_bands_test"
        cpp_file.write_text(cpp_src, encoding="utf-8")
        cmd = [
            "g++", "-O2", "-std=c++20", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            str(cpp_file), "-o", str(bin_file),
        ]
        try:
            comp = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        except Exception as e:
            return [f"g++ invocation failed: {e}"]
        if comp.returncode != 0:
            return ["g++ ASan/UBSan compile failed:\n" + (comp.stdout + comp.stderr)[-6000:]]
        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "halt_on_error=1:detect_leaks=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        try:
            run = subprocess.run([str(bin_file)], capture_output=True, text=True, timeout=60, env=env)
        except Exception as e:
            return [f"C++ behavioral binary failed to run: {e}"]
        out = (run.stdout or "") + (run.stderr or "")
        if run.returncode != 0:
            errors.append(f"C++ behavioral binary exited {run.returncode}:\n{out[-6000:]}")
        elif "CPP_DF2_BEHAVIORAL" not in run.stdout or "CPP_DF2_BEHAVIORAL checks=" not in run.stdout:
            errors.append(f"C++ behavioral binary missing summary line:\n{out[-2000:]}")
        else:
            line = next((ln for ln in run.stdout.splitlines() if ln.startswith("CPP_DF2_BEHAVIORAL")), "")
            print("  " + line)
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="Wave-2Y CPU shortlist/LRU checks (standalone, no GPU).")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail (exit 1) if any header contract is still PENDING; without it PENDING header contracts exit 0.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run header contracts, in-memory broken-header mutation checks and the C++ ASan/UBSan behavioral test (skip vocab file).",
    )
    parser.add_argument("--vocab-freq", default=str(DEFAULT_VOCAB_FREQ))
    parser.add_argument("--header", default=str(DEFAULT_HEADER))
    args = parser.parse_args(argv)

    freq_errors = [] if args.self_test else check_vocab_freq(args.vocab_freq)
    if not args.self_test:
        if freq_errors:
            print("FAIL data integrity (muse-vocab-freq.txt):")
            for e in freq_errors:
                print("  - " + e)
        else:
            print(f"PASS data integrity (muse-vocab-freq.txt: {FREQ_LINES_EXPECTED} unique tokens, valid range, non-increasing counts)")

        lru_errors = check_lru_reference()
        if lru_errors:
            print("FAIL lru reference simulation:")
            for e in lru_errors:
                print("  - " + e)
        else:
            print("PASS lru reference simulation (pinned 200000..200031 bands, MRU retention, LRU unpinned eviction, capacity 512)")
    else:
        lru_errors = []

    try:
        header_raw = Path(args.header).read_text(encoding="utf-8")
        header_res = check_header_text(header_raw)
    except Exception as e:
        print(f"FAIL header contracts: could not read/parse {args.header}: {e}")
        header_raw = ""
        header_res = {}

    pending = []
    for name, ok in header_res.items():
        if name.startswith("_"):
            continue
        if ok:
            print(f"PASS header contract: {name}")
        else:
            print(f"{'FAIL' if args.strict or args.self_test else 'PENDING'} header contract: {name}")
            pending.append(name)
    header_status = "PASS" if not pending else ("FAIL" if (args.strict or args.self_test) else "PENDING")
    print(f"HEADER_CONTRACTS={header_status}" + (f" ({', '.join(pending)})" if pending else ""))

    mutation_errors = run_mutation_self_test(header_raw) if header_raw else ["no header text"]
    if mutation_errors:
        print("FAIL header contract mutation self-test:")
        for e in mutation_errors:
            print("  - " + e)
    else:
        print("PASS header contract mutation self-test (16 in-memory broken variants all fail their target contract)")

    cpp_errors = run_cpp_behavioral_test(header_raw) if header_raw else ["no header text"]
    if cpp_errors:
        print("FAIL C++ Df2ExtraBands behavioral test (g++ -fsanitize=address,undefined):")
        for e in cpp_errors:
            print("  - " + e)
    else:
        print("PASS C++ Df2ExtraBands behavioral test (verbatim class, ASan+UBSan: pinned, LRU, lru=false freeze, ring isolation)")

    core_ok = not freq_errors and not lru_errors and not mutation_errors and not cpp_errors
    strict_ok = (not pending) if (args.strict or args.self_test) else True
    ok = core_ok and strict_ok
    print("PASS" if (ok and not pending) else ("PENDING" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
