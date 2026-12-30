#!/usr/bin/env python3
"""Issue #656 host-only consistency gate for Muse Wave-1A baseline receipts.

Verifies:
1. All three Golden Lossless Token SHA-256 Oracle digests in
   `results/muse-glimmer-1x-wave1a-baseline.md` match the exact 64-character
   hex strings in `results/muse-glimmer-1x-wave1a-baseline.json`.
2. Every per-arm prompt digest (`6 arms x 3 prompts = 18` comparisons) agrees
   with JSON `oracle_match` and with the Markdown table's `Oracle Match` column.
3. Observed decode/prefill speeds and provenance notes (raw `--spec 0` vs
   effective `@@READY` speculation, Wave-29B checkout `89dad88215` vs retained
   Wave-29A binary `49cac9ab7715...`) remain consistent.
4. Negative self-tests prove the validator rejects any full-hash mismatch,
   changed suffix with identical prefix, wrong prompt mapping, or wrong per-arm
   match summary.
"""
from __future__ import annotations

import copy
import json
import re
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
BASELINE_JSON = ROOT / "results" / "muse-glimmer-1x-wave1a-baseline.json"
BASELINE_MD = ROOT / "results" / "muse-glimmer-1x-wave1a-baseline.md"

PROMPTS = ("code", "math", "prose")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

ARM_LABEL_MAP = {
    "Plain Lossless": "plain_lossless",
    "Plain Balanced": "plain_balanced",
    "Plain Speed": "plain_speed",
    "DF2 Lossless": "df2_lossless",
    "DF2 Balanced": "df2_balanced",
    "DF2 Speed": "df2_speed",
}


def parse_markdown_oracles(md: str) -> dict[str, str]:
    section_match = re.search(
        r"^## Golden Lossless Token SHA-256 Oracle\s*$(.*?)(?:^## |\Z)",
        md,
        flags=re.MULTILINE | re.DOTALL,
    )
    if not section_match:
        raise ValueError("Missing '## Golden Lossless Token SHA-256 Oracle' section")
    oracles: dict[str, str] = {}
    for line in section_match.group(1).splitlines():
        m = re.match(r"^\s*-\s*`([a-z]+)`:\s*`([0-9a-fA-F]+)`\s*$", line)
        if m:
            key, val = m.group(1), m.group(2)
            if key in oracles:
                raise ValueError(f"Duplicate oracle entry in Markdown for {key!r}")
            oracles[key] = val
    return oracles


def parse_markdown_table(md: str) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for line in md.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 7 or cells[0] in ("Arm", "---"):
            continue
        arm_cell = re.sub(r"\*\*", "", cells[0])
        arm_key = None
        for prefix, key in ARM_LABEL_MAP.items():
            if arm_cell == prefix or arm_cell.startswith(prefix + " ("):
                arm_key = key
                break
        if arm_key is None:
            continue
        rows[arm_key] = {
            "arm_cell": arm_cell,
            "vram": cells[1],
            "decode_mean": cells[2],
            "per_prompt": cells[3],
            "p2048": cells[4],
            "p4096": cells[5],
            "oracle_match": cells[6],
        }
    return rows


def validate_wave1a_baseline(data: dict, md: str) -> list[str]:
    errors: list[str] = []

    json_oracles = data.get("oracle_sha256")
    if not isinstance(json_oracles, dict):
        return ["JSON missing 'oracle_sha256' object"]
    for p in PROMPTS:
        h = json_oracles.get(p)
        if not isinstance(h, str) or not HEX64_RE.match(h):
            errors.append(f"JSON oracle_sha256[{p!r}] is not a valid 64-hex digest: {h!r}")

    try:
        md_oracles = parse_markdown_oracles(md)
    except ValueError as exc:
        errors.append(str(exc))
        md_oracles = {}

    if set(md_oracles.keys()) != set(PROMPTS):
        errors.append(f"Markdown oracle keys {sorted(md_oracles.keys())} != {sorted(PROMPTS)}")
    for p in PROMPTS:
        jh = json_oracles.get(p, "")
        mh = md_oracles.get(p, "")
        if mh != jh:
            errors.append(
                f"Full-hash mismatch for prompt {p!r}: md={mh!r} != json={jh!r}"
            )

    arms = data.get("arms", {})
    md_rows = parse_markdown_table(md)
    if set(md_rows.keys()) != set(ARM_LABEL_MAP.values()):
        errors.append(
            f"Markdown table arms {sorted(md_rows.keys())} != {sorted(ARM_LABEL_MAP.values())}"
        )

    for arm_key in ARM_LABEL_MAP.values():
        arm = arms.get(arm_key)
        if not isinstance(arm, dict):
            errors.append(f"JSON missing arm {arm_key!r}")
            continue
        prompts_obj = arm.get("prompts", {})
        recorded_match = arm.get("oracle_match", {})
        matched = 0
        mismatched_prompts: list[str] = []
        for p in PROMPTS:
            prec = prompts_obj.get(p, {})
            sha = prec.get("sha256")
            if not isinstance(sha, str) or not HEX64_RE.match(sha):
                errors.append(f"{arm_key}.{p}.sha256 invalid: {sha!r}")
                continue
            actual_eq = sha == json_oracles.get(p)
            if recorded_match.get(p) is not actual_eq:
                errors.append(
                    f"{arm_key}.oracle_match[{p!r}]={recorded_match.get(p)!r} "
                    f"disagrees with sha256 equality ({actual_eq})"
                )
            if actual_eq:
                matched += 1
            else:
                mismatched_prompts.append(p)

        row = md_rows.get(arm_key)
        if row is not None:
            m = re.search(r"(\d+)/(\d+)", row["oracle_match"])
            if not m:
                errors.append(f"Markdown {arm_key} Oracle Match cell missing X/Y: {row['oracle_match']!r}")
            else:
                md_matched, md_total = int(m.group(1)), int(m.group(2))
                if md_matched != matched or md_total != len(PROMPTS):
                    errors.append(
                        f"Markdown {arm_key} Oracle Match {md_matched}/{md_total} != actual {matched}/{len(PROMPTS)}"
                    )
            for mp in mismatched_prompts:
                if f"`{mp}`" not in row["oracle_match"]:
                    errors.append(
                        f"Markdown {arm_key} Oracle Match cell {row['oracle_match']!r} "
                        f"does not name differing prompt `{mp}`"
                    )
            if not mismatched_prompts and "differs" in row["oracle_match"].lower():
                errors.append(
                    f"Markdown {arm_key} Oracle Match claims a difference when all 3/3 match: {row['oracle_match']!r}"
                )

            # Verify observed decode mean speed stays intact (2-decimal rounding).
            dm = re.search(r"`(\d+\.\d+)`", row["decode_mean"])
            if not dm:
                errors.append(f"Markdown {arm_key} missing decode mean: {row['decode_mean']!r}")
            else:
                expected_decode = f"{arm['decode_mean_tok_s']:.2f}"
                if dm.group(1) != expected_decode:
                    errors.append(
                        f"Markdown {arm_key} decode mean {dm.group(1)} != JSON {expected_decode}"
                    )

    # Provenance checks: raw --spec 0 vs effective @@READY speculation and W29B checkout vs W29A binary.
    engine_sha = data.get("engine_sha256", "")
    if not HEX64_RE.match(engine_sha) or engine_sha not in md:
        errors.append("Markdown missing full retained Wave-29A engine_sha256 from JSON")
    git_head = data.get("engine_git_head", "")
    if not git_head or git_head not in md:
        errors.append("Markdown missing Wave-29B checkout head (engine_git_head) from JSON")
    for required_token in ("--spec 0", "@@READY", "mtp=3", "mtp=6", "mtp_adaptive=1", "mtp=15"):
        if required_token not in md:
            errors.append(f"Markdown missing speculation provenance marker {required_token!r}")

    return errors


class Wave1ABaselineConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
        cls.md = BASELINE_MD.read_text(encoding="utf-8")

    def test_repo_wave1a_baseline_is_consistent(self) -> None:
        errors = validate_wave1a_baseline(self.data, self.md)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_rejects_full_hash_mismatch(self) -> None:
        bad_md = self.md.replace(
            self.data["oracle_sha256"]["code"],
            "0" * 64,
        )
        errors = validate_wave1a_baseline(self.data, bad_md)
        self.assertTrue(any("Full-hash mismatch for prompt 'code'" in e for e in errors), errors)

    def test_rejects_changed_suffix_with_same_prefix(self) -> None:
        # Exact regression shape of #656: same 12-char prefix, different 52-char suffix.
        orig = self.data["oracle_sha256"]["math"]
        corrupted = orig[:12] + ("f" if orig[12] != "f" else "0") + orig[13:]
        self.assertEqual(corrupted[:12], orig[:12])
        self.assertNotEqual(corrupted, orig)
        bad_md = self.md.replace(orig, corrupted)
        errors = validate_wave1a_baseline(self.data, bad_md)
        self.assertTrue(any("Full-hash mismatch for prompt 'math'" in e for e in errors), errors)

    def test_rejects_swapped_prompt_mapping(self) -> None:
        code_h = self.data["oracle_sha256"]["code"]
        math_h = self.data["oracle_sha256"]["math"]
        swapped_md = (
            self.md.replace(f"- `code`: `{code_h}`", "__SWAP_CODE__")
            .replace(f"- `math`: `{math_h}`", f"- `math`: `{code_h}`")
            .replace("__SWAP_CODE__", f"- `code`: `{math_h}`")
        )
        errors = validate_wave1a_baseline(self.data, swapped_md)
        self.assertTrue(any("prompt 'code'" in e for e in errors), errors)
        self.assertTrue(any("prompt 'math'" in e for e in errors), errors)

    def test_rejects_incorrect_per_arm_match_summary(self) -> None:
        bad_md = self.md.replace("2/3 (`prose` differs)", "**3/3**")
        errors = validate_wave1a_baseline(self.data, bad_md)
        self.assertTrue(any("plain_speed Oracle Match 3/3 != actual 2/3" in e for e in errors), errors)

        bad_data = copy.deepcopy(self.data)
        bad_data["arms"]["plain_speed"]["oracle_match"]["prose"] = True
        errors2 = validate_wave1a_baseline(bad_data, self.md)
        self.assertTrue(any("plain_speed.oracle_match['prose']" in e for e in errors2), errors2)


if __name__ == "__main__":
    unittest.main()
