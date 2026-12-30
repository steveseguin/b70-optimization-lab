#!/usr/bin/env python3
"""Offline Wave 8 (arcane-v2.11) site-sync readiness and validator regression suite.

Verifies without touching any site HTML, README, CLI version, or release tags:
1. All live site validators (`sync_arcane_site_data.py`, `check_site_freshness.py`,
   `check_site_theme.py`) pass cleanly on the current repository checkout.
2. `minicpm-o.html` is covered by `sync_arcane_site_data.PAGES` and renders
   idempotently on the current checkout.
3. Frozen synthetic HTML snippets verify that `check_site_freshness.prose()`
   catches stale version prose on pre-bump / stale post-bump / later-release
   transitions while emitting ZERO warnings on an updated matching page (so this
   regression survives the actual Wave 8 v2.11 page and receipt bump — #798).
4. Explicit frozen receipt filenames verify `receipt_order` across v2.10 -> v2.11
   -> v2.12 (including suffix ordering and equality) without assuming the live
   checkout's max receipt is strictly < v2.11 (#798).
5. Opt-in `ARCANE_LIVE_DATA` markers render deterministically and idempotently,
   and malformed or unknown selectors fail closed.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = str(ROOT / "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import check_site_freshness as freshness  # noqa: E402
import check_site_theme as theme  # noqa: E402
import sync_arcane_site_data as sync  # noqa: E402


def _make_simulated_manifest(
    base_manifest: dict,
    *,
    version: str,
    wave: str,
    date: str,
) -> dict:
    sim = json.loads(json.dumps(base_manifest))
    sim["version"] = version
    sim["wave"] = wave
    sim["date"] = date
    sim["release"]["version"] = version
    return sim


class TestV211SiteSyncReadiness(unittest.TestCase):
    def test_current_checkout_site_validators_pass_cleanly(self) -> None:
        manifest = sync.build_manifest(ROOT)
        self.assertTrue(manifest["version"].startswith("v"))
        self.assertGreater(len(manifest["sources"]), 0)
        self.assertGreater(len(manifest["architectures"]["gguf"]), 0)

        # Strict JSON round-trip with no NaN/Inf.
        serialized = json.dumps(manifest, ensure_ascii=False, allow_nan=False)
        self.assertGreater(len(serialized), 1000)

        # Zero pending sync drift on current checkout.
        self.assertEqual(sync.plan(ROOT, manifest), {})

        # Freshness validator passes with 0 errors and 0 warnings on current checkout.
        _, errors, warnings = freshness.check(ROOT)
        self.assertEqual(errors, [], f"check_site_freshness errors: {errors}")
        self.assertEqual(warnings, [], f"check_site_freshness warnings: {warnings}")

        # Theme & WCAG AA contrast audit passes across all site pages including minicpm-o.html.
        theme_errors, page_count = theme.audit_site_theme(ROOT)
        self.assertGreaterEqual(page_count, 10)
        self.assertEqual(theme_errors, [], f"check_site_theme errors: {theme_errors}")

    def test_minicpmo_page_covered_by_pages_and_synthetic_bump_transitions(self) -> None:
        self.assertIn("minicpm-o.html", sync.PAGES)
        minicpm_path = ROOT / "minicpm-o.html"
        self.assertTrue(minicpm_path.is_file())
        minicpm_text = minicpm_path.read_text(encoding="utf-8")

        manifest = sync.build_manifest(ROOT)
        # Idempotent render on current checkout (survives both pre-bump v2.10 and post-bump v2.11+).
        self.assertEqual(sync.render_page(minicpm_text, "minicpm-o.html", manifest), minicpm_text)

        # Frozen synthetic snippets verify prose freshness across all 4 release lifecycle states (#798):
        #   (1) pre-bump (v2.10 manifest + v2.10 prose) -> 0 warnings
        #   (2) valid post-bump (v2.11 manifest + v2.11 prose) -> 0 warnings
        #   (3) stale post-bump (v2.11 manifest + stale v2.10 prose) -> MUST warn
        #   (4) later release (v2.12 manifest + stale v2.11 prose) -> MUST warn
        snippet_v210 = (
            "<!doctype html><html><body>"
            "<p class=\"eyebrow\">One Intel Arc Pro B70 · Arcane v2.10</p>"
            "<p>Current release: Arcane v2.10 universal build.</p>"
            "</body></html>"
        )
        snippet_v211 = (
            "<!doctype html><html><body>"
            "<p class=\"eyebrow\">One Intel Arc Pro B70 · Arcane v2.11</p>"
            "<p>Current release: Arcane v2.11 universal build.</p>"
            "</body></html>"
        )

        m_v210 = _make_simulated_manifest(manifest, version="v2.10", wave="Wave-74", date="2026-12-28")
        m_v211 = _make_simulated_manifest(manifest, version="v2.11", wave="Wave-75M5", date="2026-12-31")
        m_v212 = _make_simulated_manifest(manifest, version="v2.12", wave="Wave-76", date="2027-01-15")

        # (1) Pre-bump valid: v2.10 prose matches v2.10 manifest -> 0 warnings
        self.assertEqual(
            list(freshness.prose(snippet_v210, freshness.release_rates(m_v210), m_v210, "v2.10")),
            [],
        )
        # (2) Valid post-bump: updated v2.11 prose matches v2.11 manifest -> 0 warnings
        self.assertEqual(
            list(freshness.prose(snippet_v211, freshness.release_rates(m_v211), m_v211, "v2.11")),
            [],
        )
        # (3) Stale post-bump: stale v2.10 prose under v2.11 manifest -> MUST warn
        stale_v211 = list(freshness.prose(snippet_v210, freshness.release_rates(m_v211), m_v211, "v2.11"))
        self.assertTrue(
            any("v2.10" in w and "v2.11" in w for w in stale_v211),
            f"Expected stale v2.10 warning under simulated v2.11, got: {stale_v211}",
        )
        # (4) Later release: stale v2.11 prose under v2.12 manifest -> MUST warn
        stale_v212 = list(freshness.prose(snippet_v211, freshness.release_rates(m_v212), m_v212, "v2.12"))
        self.assertTrue(
            any("v2.11" in w and "v2.12" in w for w in stale_v212),
            f"Expected stale v2.11 warning under simulated v2.12, got: {stale_v212}",
        )

    def test_wave8_v211_marker_rendering_and_frozen_receipt_ordering(self) -> None:
        manifest = sync.build_manifest(ROOT)

        # Compare frozen explicit receipt filenames rather than live checkout max (#798),
        # so adding arcane-v2.11-receipts.json or arcane-v2.11-universal-receipts.json never self-fails.
        v210_receipts = (
            Path("arcane-v2.10-receipts.json"),
            Path("arcane-v2.10-universal-receipts.json"),
            Path("arcane-v2.10a-receipts.json"),
        )
        v211_receipts = (
            Path("arcane-v2.11-receipts.json"),
            Path("arcane-v2.11-universal-receipts.json"),
            Path("arcane-v2.11a-receipts.json"),
        )
        v212_receipts = (
            Path("arcane-v2.12-receipts.json"),
            Path("arcane-v2.12-universal-receipts.json"),
        )

        # All v2.11 variants strictly follow all v2.10 variants; all v2.12 strictly follow all v2.11.
        for old_r in v210_receipts:
            for new_r in v211_receipts:
                self.assertGreater(
                    sync.receipt_order(new_r),
                    sync.receipt_order(old_r),
                    f"{new_r.name} must sort after {old_r.name}",
                )
        for cur_r in v211_receipts:
            for next_r in v212_receipts:
                self.assertGreater(
                    sync.receipt_order(next_r),
                    sync.receipt_order(cur_r),
                    f"{next_r.name} must sort after {cur_r.name}",
                )

        # Equality and suffix ordering within the same version family.
        for r in v211_receipts:
            self.assertEqual(sync.receipt_order(r), sync.receipt_order(Path(r.name)))
        self.assertGreater(
            sync.receipt_order(Path("arcane-v2.11-universal-receipts.json")),
            sync.receipt_order(Path("arcane-v2.11-receipts.json")),
        )

        # Simulated checkout receipt discovery across pre-bump, post-bump, and later-release sets.
        pre_bump = [Path("arcane-v2.9-receipts.json"), Path("arcane-v2.10-universal-receipts.json")]
        post_bump = pre_bump + [Path("arcane-v2.11-universal-receipts.json")]
        later_rel = post_bump + [Path("arcane-v2.12-receipts.json")]
        self.assertEqual(max(pre_bump, key=sync.receipt_order).name, "arcane-v2.10-universal-receipts.json")
        self.assertEqual(max(post_bump, key=sync.receipt_order).name, "arcane-v2.11-universal-receipts.json")
        self.assertEqual(max(later_rel, key=sync.receipt_order).name, "arcane-v2.12-receipts.json")

        # Real checkout receipts directory has at least one receipt and sorts deterministically.
        checkout_receipts = list((ROOT / "docs/release-notes").glob("arcane-*-receipts.json"))
        self.assertGreater(len(checkout_receipts), 0)
        latest_checkout = max(checkout_receipts, key=sync.receipt_order)
        self.assertGreaterEqual(
            sync.receipt_order(latest_checkout),
            sync.receipt_order(Path("arcane-v2.10-universal-receipts.json")),
        )

        # Opt-in Wave 8 markers render deterministically for minicpm-o.html.
        v211_manifest = _make_simulated_manifest(manifest, version="v2.11", wave="Wave-75M5", date="2026-12-31")
        sample_html = (
            '<p class="eyebrow">One Intel Arc Pro B70 · Arcane '
            '<!-- ARCANE_LIVE_DATA:START version -->v2.10<!-- ARCANE_LIVE_DATA:END --></p>\n'
            '<span class="lab-stamp"><!-- ARCANE_LIVE_DATA:START -->stale<!-- ARCANE_LIVE_DATA:END --></span>\n'
        )
        rendered = sync.render_page(sample_html, "minicpm-o.html", v211_manifest)
        self.assertIn("<!-- ARCANE_LIVE_DATA:START version -->v2.11<!-- ARCANE_LIVE_DATA:END -->", rendered)
        self.assertIn("Arcane v2.11 · Wave-75M5 · 2026-12-31 UTC", rendered)
        # Re-rendering is strictly idempotent.
        self.assertEqual(sync.render_page(rendered, "minicpm-o.html", v211_manifest), rendered)

        # Malformed / unclosed / unknown markers fail closed.
        for bad in (
            "<!-- ARCANE_LIVE_DATA:START version -->v2.10",
            "<!-- ARCANE_LIVE_DATA:START unknown_selector -->x<!-- ARCANE_LIVE_DATA:END -->",
            "<!-- ARCANE_LIVE_DATA:START version --><!-- ARCANE_LIVE_DATA:START wave -->x<!-- ARCANE_LIVE_DATA:END -->",
        ):
            with self.assertRaises(ValueError):
                sync.render_page(bad, "minicpm-o.html", v211_manifest)


if __name__ == "__main__":
    unittest.main(verbosity=2)
