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

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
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

    def test_temp_copy_wave8_v211_sync_write_dry_run_end_to_end(self) -> None:
        """Wave FX: full temp-directory sync_arcane_site_data.py --write dry-run with synthetic v2.11 receipt.

        Copies real site pages and receipt inputs into an isolated temp directory (never mutating real repo files),
        adds a synthetic `arcane-v2.11-universal-release-receipts.json`, runs `--check` -> `--write` -> `--check`
        -> idempotent `--write` -> `check_site_freshness.py`, and verifies strict JSON + updated markers.
        """
        sync_script = ROOT / "tools" / "sync_arcane_site_data.py"
        freshness_script = ROOT / "tools" / "check_site_freshness.py"

        # Snapshot real repo checksums before the test to prove zero mutations to tracked site files.
        real_tracked = [ROOT / sync.MANIFEST] + [ROOT / p for p in sync.PAGES if (ROOT / p).is_file()]
        real_before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in real_tracked}

        v211_order = sync.receipt_order(Path("arcane-v2.11-universal-release-receipts.json"))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # 1. Copy all pre-v2.11 release receipts so this dry-run survives both pre-bump and post-bump checkouts (#798).
            notes_dst = tmp / "docs" / "release-notes"
            notes_dst.mkdir(parents=True)
            for src in sorted((ROOT / "docs" / "release-notes").glob("arcane-*-receipts.json"), key=sync.receipt_order):
                if sync.receipt_order(src) < v211_order:
                    shutil.copy2(src, notes_dst / src.name)

            # 2. Copy supporting metadata, native worker & recent source inputs, CLI catalog, and real site pages.
            for rel in (
                "arcane/README.md",
                "cli/b70_cli/catalog.py",
                sync.MANIFEST,
                *sync.PAGES,
                sync.recent.MUSE,
                *(f"data/inference-results/{d}.json" for d in sync.recent.EP6),
                sync.native.SUITE,
            ):
                src_p = ROOT / rel
                if src_p.is_file():
                    dst_p = tmp / rel
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_p, dst_p)
            for folder in (sync.native.FOLDER, sync.native.GLIMMER):
                src_dir = ROOT / folder
                if src_dir.is_dir():
                    shutil.copytree(src_dir, tmp / folder)

            # 3. Write a realistic synthetic Wave 8 v2.11 universal release receipt in the temp copy.
            synth_rel = "docs/release-notes/arcane-v2.11-universal-release-receipts.json"
            synth_receipt = {
                "wave": "Wave-8",
                "version": "v2.11-universal",
                "timestamp_utc": "2026-12-31T06:00:00Z",
                "status": "passed",
                "release_state": "dry-run synthetic v2.11 staging receipt",
                "total_new_gpu_faults": 0,
                "tag": "arcane-v2.11-universal",
                "commit": "deadbeef01",
                "notes": "Synthetic offline Wave 8 dry-run receipt for sync_arcane_site_data.py readiness verification.",
            }
            synth_path = tmp / synth_rel
            synth_bytes = (json.dumps(synth_receipt, indent=2, allow_nan=False) + "\n").encode("utf-8")
            synth_path.write_bytes(synth_bytes)
            synth_sha = hashlib.sha256(synth_bytes).hexdigest()

            def _run_tool(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [sys.executable, "-B", str(script), "--root", str(tmp), *args],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

            # 4. Pre-write --check MUST detect stale manifest & marked pages.
            pre_chk = _run_tool(sync_script, "--check")
            self.assertEqual(pre_chk.returncode, 1, f"Expected stale exit 1, got: {pre_chk.stdout} {pre_chk.stderr}")
            self.assertIn("Stale Arcane data:", pre_chk.stderr)
            self.assertNotIn("Traceback", pre_chk.stderr)

            # 5. --write MUST succeed cleanly with 0 errors and update manifest + marked site pages.
            wr = _run_tool(sync_script, "--write")
            self.assertEqual(wr.returncode, 0, f"sync --write failed:\nSTDOUT:{wr.stdout}\nSTDERR:{wr.stderr}")
            self.assertIn("OK: v2.11 Wave-8", wr.stdout)
            self.assertNotIn("Traceback", wr.stderr)

            # 6. Validate generated manifest strictly (no NaN/Inf, exact v2.11 fields & receipt SHA-256).
            def _no_nonfinite(tok: str) -> None:
                raise ValueError(f"Non-finite constant: {tok}")

            gen_manifest = json.loads(
                (tmp / sync.MANIFEST).read_text(encoding="utf-8"),
                parse_constant=_no_nonfinite,
            )
            self.assertEqual(gen_manifest["version"], "v2.11")
            self.assertEqual(gen_manifest["wave"], "Wave-8")
            self.assertEqual(gen_manifest["date"], "2026-12-31")
            self.assertEqual(gen_manifest["commit"], "deadbeef01")
            self.assertEqual(gen_manifest["latest_receipt"], synth_rel)
            self.assertEqual(gen_manifest["sources"][-1]["path"], synth_rel)
            self.assertEqual(gen_manifest["sources"][-1]["sha256"], synth_sha)
            for req_key in ("release", "native", "recent", "architectures", "lab", "multimodal", "coverage"):
                self.assertIn(req_key, gen_manifest, f"Generated v2.11 manifest missing {req_key}")

            # 7. Verify ARCANE_LIVE_DATA markers / embedded benchmark JSON updated on real page copies.
            updated_marker_pages = 0
            for page_name in sync.PAGES:
                p = tmp / page_name
                if not p.is_file():
                    continue
                txt = p.read_text(encoding="utf-8")
                if "ARCANE_LIVE_DATA:" in txt or "arcane-live-benchmarks" in txt.lower():
                    updated_marker_pages += 1
                    self.assertIn("v2.11", txt, f"{page_name} markers did not update to v2.11")
            self.assertGreater(updated_marker_pages, 0, "Expected at least one marked site page to update")

            # 8. Post-write --check MUST pass with exit 0, and a second --write MUST be byte-idempotent.
            post_chk = _run_tool(sync_script, "--check")
            self.assertEqual(post_chk.returncode, 0, f"post-write --check failed: {post_chk.stdout} {post_chk.stderr}")

            snap_targets = [tmp / sync.MANIFEST] + [tmp / p for p in sync.PAGES if (tmp / p).is_file()]
            snap_before = {p: p.read_bytes() for p in snap_targets}
            wr2 = _run_tool(sync_script, "--write")
            self.assertEqual(wr2.returncode, 0, wr2.stdout + wr2.stderr)
            self.assertNotIn("Updated ", wr2.stdout)
            self.assertEqual(snap_before, {p: p.read_bytes() for p in snap_targets})

            # 9. check_site_freshness.py (non-strict, since unmarked prose still references v2.10) MUST pass with 0 errors.
            fr = _run_tool(freshness_script)
            self.assertEqual(fr.returncode, 0, f"check_site_freshness failed:\nSTDOUT:{fr.stdout}\nSTDERR:{fr.stderr}")
            self.assertIn("OK: Arcane v2.11 Wave-8", fr.stdout)

        # 10. Confirm real repo working tree was NEVER touched.
        real_after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in real_tracked}
        self.assertEqual(real_before, real_after)

    def test_wave8_turnkey_release_cut_hooks_and_tooling_gates(self) -> None:
        """Wave GB: verify claims validator, stage-pages dry-run, make-release.sh module coverage, and catalog v2.11 bump hook."""
        # 1. tools/validate-claims.py and tools/stage-pages.py --dry-run must exit 0 cleanly.
        vc = subprocess.run(
            [sys.executable, "-B", str(ROOT / "tools" / "validate-claims.py")],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(vc.returncode, 0, f"validate-claims.py failed:\n{vc.stdout}\n{vc.stderr}")
        self.assertIn("OK:", vc.stdout)

        sp = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", str(ROOT / "tools" / "test_stage_pages.py")],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(sp.returncode, 0, f"test_stage_pages.py failed:\n{sp.stdout}\n{sp.stderr}")
        self.assertIn("OK", sp.stderr)

        # 2. arcane/scripts/make-release.sh must copy & import-check every non-test runtime module in arcane/serve/
        #    and verify clean-env (env -i) universal_server.py --help in smoke-test.sh (#806).
        mr_text = (ROOT / "arcane" / "scripts" / "make-release.sh").read_text(encoding="utf-8")
        for mod in (
            "universal_server.py",
            "audio_helper_server.py",
            "tts_helper_server.py",
            "host_ram.py",
            "residency.py",
            "ws_stdlib.py",
            "realtime_bridge.py",
            "vision_shm_ring.py",
            "omni_vision_policy.py",
        ):
            self.assertTrue((ROOT / "arcane" / "serve" / mod).is_file(), f"Missing runtime module arcane/serve/{mod}")
            self.assertIn(mod, mr_text, f"make-release.sh does not bundle arcane/serve/{mod}")
        self.assertIn('env -i PATH=/usr/bin:/bin python3 -I -B "$PKG_ROOT/serve/universal_server.py" --help', mr_text)

        # 3. cli/b70_cli/catalog.py parses cleanly via check_site_freshness.managed_bundle_version,
        #    advertises MiniCPM-o 5.5 4-tower omni support, and a temp-copy v2.11 catalog bump parses as 'v2.11'.
        cur_ver = freshness.managed_bundle_version(ROOT)
        self.assertTrue(cur_ver.startswith("v"), f"Unexpected managed_bundle_version: {cur_ver!r}")
        cat_text = (ROOT / "cli" / "b70_cli" / "catalog.py").read_text(encoding="utf-8")
        self.assertIn("MiniCPM-o 5.5 (Q4_K_M + Omni)", cat_text)
        self.assertIn("token2wav", cat_text)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cat_dst = tmp / "cli" / "b70_cli" / "catalog.py"
            cat_dst.parent.mkdir(parents=True)
            bumped, n_sub = re.subn(
                r'("version"\s*:\s*)"v\d+\.\d+(?:\.\d+)?[a-z]*(?:-universal)?"',
                r'\1"v2.11-universal"',
                cat_text,
                count=1,
            )
            self.assertEqual(n_sub, 1)
            cat_dst.write_text(bumped, encoding="utf-8")
            self.assertEqual(freshness.managed_bundle_version(tmp), "v2.11")

        # 4. All synced Wave 8 pages are tracked in sync_arcane_site_data.PAGES (models/index.html is a separate manual/PR #787 surface).
        for page in ("index.html", "downloads.html", "minicpm-o.html", "own-runtime.html", "README.md", "llms.txt"):
            self.assertIn(page, sync.PAGES)
        self.assertTrue((ROOT / "models" / "index.html").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
