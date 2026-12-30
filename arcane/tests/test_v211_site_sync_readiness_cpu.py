#!/usr/bin/env python3
"""Offline Wave 8 (arcane-v2.11) site-sync readiness and validator regression suite.

Verifies without touching any site HTML, README, CLI version, or release tags:
1. All live site validators (`sync_arcane_site_data.py`, `check_site_freshness.py`,
   `check_site_theme.py`) pass cleanly on the current repository checkout.
2. `minicpm-o.html` is covered by `sync_arcane_site_data.PAGES` so Wave 8 v2.11
   receipts and bundle bumps cannot leave stale v2.10 prose undetected on
   `minicpm-o.html`, and opted-in `ARCANE_LIVE_DATA` markers render cleanly.
3. Receipt filename ordering (`receipt_order`) places `v2.11` receipts strictly
   after all existing `v2.10` receipts, and marker parsing fails closed on
   malformed or unknown selectors.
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

    def test_minicpmo_page_covered_by_pages_and_catches_v211_version_drift(self) -> None:
        self.assertIn("minicpm-o.html", sync.PAGES)
        minicpm_path = ROOT / "minicpm-o.html"
        self.assertTrue(minicpm_path.is_file())
        minicpm_text = minicpm_path.read_text(encoding="utf-8")

        manifest = sync.build_manifest(ROOT)
        # Idempotent render on current checkout (no HTML changes required before Wave 8).
        self.assertEqual(sync.render_page(minicpm_text, "minicpm-o.html", manifest), minicpm_text)

        # Simulate Wave 8 bump to v2.11 in memory: check_site_freshness.prose() MUST flag
        # stale v2.10 prose on minicpm-o.html so Wave 8 cannot ship stale v2.10 claims!
        v211_manifest = json.loads(json.dumps(manifest))
        v211_manifest["version"] = "v2.11"
        v211_manifest["wave"] = "Wave-75M5"
        v211_manifest["date"] = "2026-12-31"
        v211_manifest["release"]["version"] = "v2.11"
        rates = freshness.release_rates(v211_manifest)
        v211_warnings = list(freshness.prose(minicpm_text, rates, v211_manifest, "v2.11"))
        self.assertTrue(
            any("v2.10" in w and "v2.11" in w for w in v211_warnings),
            f"Expected stale v2.10 warning on minicpm-o.html under simulated v2.11, got: {v211_warnings}",
        )

    def test_wave8_v211_marker_rendering_and_receipt_ordering(self) -> None:
        manifest = sync.build_manifest(ROOT)
        latest_existing = max(
            (ROOT / "docs/release-notes").glob("arcane-*-receipts.json"),
            key=sync.receipt_order,
        )
        for v211_name in (
            "arcane-v2.11-receipts.json",
            "arcane-v2.11-universal-receipts.json",
            "arcane-v2.11a-receipts.json",
        ):
            self.assertGreater(
                sync.receipt_order(Path(v211_name)),
                sync.receipt_order(latest_existing),
                f"{v211_name} must sort after {latest_existing.name}",
            )

        # Opt-in Wave 8 markers render deterministically for minicpm-o.html.
        v211_manifest = json.loads(json.dumps(manifest))
        v211_manifest["version"] = "v2.11"
        v211_manifest["wave"] = "Wave-75M5"
        v211_manifest["date"] = "2026-12-31"
        v211_manifest["release"]["version"] = "v2.11"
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
