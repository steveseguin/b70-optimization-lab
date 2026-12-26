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
  3. Header contracts in arcane/src/models/muse_glimmer_graph.hpp (Track B may still be editing):
       - 49152 auto-shortlist target with 30720 budget fallback
       - B70_MUSE_DF2_EXTRA_LRU env knob defaulting on (=0 rollback)
       - special-token bands 200000..200031 pinned in reset_df2_bands / LRU logic
       - multi-slot host staging for df2_extra_bands_
     Prints PASS or PENDING per contract. Without --strict, PENDING contracts exit 0 (Track B may still be
     writing). With --strict, any PENDING contract is a FAIL (exit 1).
"""
import argparse
from pathlib import Path
import re
import sys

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


def check_header_contracts(header_path):
    raw = Path(header_path).read_text(encoding="utf-8")
    code = strip_cpp_comments(raw)
    lines = code.splitlines()
    results = {}

    # 1) 49152 auto-shortlist target BEFORE 30720 budget fallback inside init_df2_short_head.
    pair_ok = False
    m_init = re.search(r"bool\s+init_df2_short_head\s*\([^)]*\)\s*\{", code)
    if m_init:
        body = code[m_init.end(): m_init.end() + 1200]
        arr_ok = bool(re.search(r"kAutoRows\s*\[\s*\]\s*=\s*\{\s*49152\s*,\s*30720\s*\}", body))
        loop_ok = "for (const int rows : kAutoRows)" in body or "kAutoRows" in body
        budget_ok = bool(re.search(r"\bbudget\b", body))
        pair_ok = arr_ok and loop_ok and budget_ok
    results["auto_49152_budget_fallback_30720"] = pair_ok

    # 2) B70_MUSE_DF2_EXTRA_LRU env knob defaulting on AND gating LRU eviction/reorder.
    lru_default_ok = bool(re.search(r'env_flag\(\s*"B70_MUSE_DF2_EXTRA_LRU"\s*,\s*true\s*\)', code))
    lru_gate_ok = False
    m_cls = re.search(r"class\s+Df2ExtraBands\s*\{", code)
    cls_body = code[m_cls.end(): m_cls.end() + 2600] if m_cls else ""
    if cls_body:
        lru_gate_ok = bool(
            re.search(r"\blru_\s*=\s*lru\s*;", cls_body)
            and re.search(r"if\s*\(\s*!lru_\s*\|\|", cls_body)
            and cls_body.count("!lru_") >= 2
        )
    results["extra_lru_env_default_on_rollback_0"] = lru_default_ok and lru_gate_ok

    # 3) special-token bands 200000..200031 pinned explicitly in reset_df2_bands().
    special_ok = False
    for m in re.finditer(r"reset_df2_bands\s*\([^)]*\)\s*\{", code):
        body = code[m.end(): m.end() + 600]
        if (
            re.search(r"\b200000\b", body)
            and re.search(r"\b20003[12]\b", body)
            and re.search(r"record_df2_token\s*\(\s*tok\s*,\s*true\s*\)", body)
            and "if (pinned) return;" in cls_body
        ):
            special_ok = True
            break
    results["special_bands_200000_200031_pinned"] = special_ok

    # 4) Multi-slot (>=2) host staging ring inside Df2ExtraBands fed to extra_bands_host.
    staging_ok = False
    assign_matches = list(re.finditer(r"extra_bands_host\s*=\s*([^;]+);", code))
    non_direct_rhs = [m.group(1).strip() for m in assign_matches if "df2_extra_bands_.data()" not in m.group(1)]
    kslots_m = re.search(r"\bkSlots\s*=\s*(\d+)\b", cls_body)
    kslots_ok = bool(kslots_m and int(kslots_m.group(1)) >= 2)
    ring_copy_ok = bool(
        re.search(r"slot_\s*=\s*\(\s*slot_\s*\+\s*1\s*\)\s*%\s*kSlots", cls_body)
        and re.search(r"std::copy_n\s*\([^;]*ring_\s*\[\s*slot_\s*\]\.bands", cls_body)
        and re.search(r"std::copy_n\s*\([^;]*ring_\s*\[\s*slot_\s*\]\.skip", cls_body)
    )
    if non_direct_rhs and kslots_ok and ring_copy_ok:
        staging_ok = True
    results["multi_slot_host_staging_extra_bands"] = staging_ok
    results["_details"] = {
        "extra_bands_host_rhs": [m.group(1).strip() for m in assign_matches],
        "non_direct_rhs": non_direct_rhs,
        "kslots": int(kslots_m.group(1)) if kslots_m else 0,
        "ring_copy_ok": ring_copy_ok,
    }
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Wave-2Y CPU shortlist/LRU checks (standalone, no GPU).")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail (exit 1) if any header contract is still PENDING; without it PENDING header contracts exit 0.",
    )
    parser.add_argument("--vocab-freq", default=str(DEFAULT_VOCAB_FREQ))
    parser.add_argument("--header", default=str(DEFAULT_HEADER))
    args = parser.parse_args(argv)

    freq_errors = check_vocab_freq(args.vocab_freq)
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

    header_res = check_header_contracts(args.header)
    pending = []
    for name, ok in header_res.items():
        if name.startswith("_"):
            continue
        if ok:
            print(f"PASS header contract: {name}")
        else:
            print(f"PENDING header contract: {name}")
            pending.append(name)
    header_status = "PASS" if not pending else ("FAIL" if args.strict else "PENDING")
    print(f"HEADER_CONTRACTS={header_status}" + (f" ({', '.join(pending)})" if pending else ""))

    core_ok = not freq_errors and not lru_errors
    strict_ok = (not pending) if args.strict else True
    ok = core_ok and strict_ok
    print("PASS" if (ok and not pending) else ("PENDING" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
