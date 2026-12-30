#!/usr/bin/env python3
"""Issue #642 unit tests for WCAG AA contrast enforcement in tools/check_site_theme.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import check_site_theme as theme  # noqa: E402


class SiteThemeContrastTests(unittest.TestCase):
    def test_wcag_luminance_reference_ratios(self) -> None:
        # #642 documented failing pair in dark mode: #f8fafc on #3b82f6 = 3.515:1 (< 4.5:1)
        bad_dark = theme.contrast_ratio("#f8fafc", "#3b82f6")
        self.assertIsNotNone(bad_dark)
        self.assertAlmostEqual(bad_dark, 3.515, places=2)
        self.assertLess(bad_dark, 4.5)

        # #642 fixed dark pair: #111317 (--spot-ink) on #3b82f6 (--spot) = 5.056:1 (>= 4.5:1)
        good_dark = theme.contrast_ratio("#111317", "#3b82f6")
        self.assertIsNotNone(good_dark)
        self.assertAlmostEqual(good_dark, 5.056, places=2)
        self.assertGreaterEqual(good_dark, 4.5)

        # Light mode white on #1056cc = 6.511:1 (>= 4.5:1)
        good_light = theme.contrast_ratio("#ffffff", "#1056cc")
        self.assertIsNotNone(good_light)
        self.assertAlmostEqual(good_light, 6.511, places=2)
        self.assertGreaterEqual(good_light, 4.5)

        # Dark hero keeps light --hero-ink (#f8fafc) on genuinely dark --hero-bg (#103c8a)
        dark_hero = theme.contrast_ratio("#f8fafc", "#103c8a")
        self.assertIsNotNone(dark_hero)
        self.assertGreater(dark_hero, 9.0)

    def test_pair_checker_catches_hero_ink_on_spot_regression(self) -> None:
        themes = {
            "light": {"--spot": "#1056cc", "--spot-ink": "#ffffff", "--hero-ink": "#ffffff"},
            "dark": {"--spot": "#3b82f6", "--spot-ink": "#111317", "--hero-ink": "#f8fafc"},
        }
        bad_css = ".dl-btn.primary { background: var(--spot); color: var(--hero-ink); }"
        errs = theme.check_css_pair_contrasts("regression.css", bad_css, themes)
        self.assertEqual(len(errs), 1)
        self.assertIn("[dark]", errs[0])
        self.assertIn("3.515:1", errs[0])

        good_css = ".dl-btn.primary { background: var(--spot); color: var(--spot-ink); }"
        self.assertEqual(theme.check_css_pair_contrasts("fixed.css", good_css, themes), [])

    def test_live_repo_passes_theme_and_wcag_aa_audit(self) -> None:
        errors, page_count = theme.audit_site_theme(ROOT)
        self.assertGreater(page_count, 10)
        self.assertEqual(errors, [], f"Site theme WCAG AA audit failed:\n" + "\n".join(errors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
