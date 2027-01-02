#!/usr/bin/env python3
"""Comprehensive unittest suite for compare_benchmarks.py."""

from __future__ import annotations

import ast
import copy
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compare_benchmarks as cb

SAMPLE_PATH = HERE / "sample_receipts.json"


def _base_receipt(**overrides):
    rec = {
        "id": "r-base",
        "engine": "arcane",
        "engine_version": "v2.12",
        "status": "verified_live",
        "provenance": "arcane_verified_silicon",
        "model": "qwen4-35b-a3b",
        "model_display": "Qwen4-35B-A3B",
        "quant": "UD-Q4_K_XL",
        "hardware": "1x_b70_linux_native",
        "silicon_kind": "native",
        "ctx_bucket": "4k",
        "temp_mode": "T=0",
        "temperature": 0.0,
        "drafter_class": "dflash2",
        "precision_mode": "lossless",
        "kv_dtype": "fp16",
        "scope": "fresh_e2e_single_slot",
        "workload": "Matched 4K E2E",
        "metric_name": "tg_tok_s",
        "metric_value": 250.7,
        "metric_unit": "tok/s",
        "ndiff_zero": True,
        "commit_sha": "abc1234",
        "node": "steve-b70s",
    }
    rec.update(overrides)
    return rec


def _ext_receipt(**overrides):
    rec = _base_receipt(
        id="ext-base",
        engine="xe-serve",
        engine_version="v0.20.1",
        status="reported_unverified",
        provenance="vendor_author",
        commit_sha="",
        node="",
        ndiff_zero=None,
    )
    rec.update(overrides)
    return rec


class TestStdlibOnly(unittest.TestCase):
    def test_compare_benchmarks_uses_only_stdlib(self):
        tree = ast.parse((HERE / "compare_benchmarks.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, sys.stdlib_module_names, f"non-stdlib import: {top}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertIn(top, sys.stdlib_module_names, f"non-stdlib import: {top}")


class TestBucketIsolationAndRejection(unittest.TestCase):
    def test_exact_9_tuple_match_is_comparable(self):
        a = cb.validate_and_parse_receipt(_base_receipt(id="a"))
        b = cb.validate_and_parse_receipt(_ext_receipt(id="b", metric_value=240.0))
        res = cb.compare_receipts(a, b)
        self.assertTrue(res.comparable)
        self.assertEqual(res.mismatches, ())
        grouped = cb.group_by_bucket([a, b])
        self.assertEqual(len(grouped), 1)
        self.assertEqual(len(next(iter(grouped.values()))), 2)

    def test_each_bucket_key_field_isolates_receipts(self):
        mutations = {
            "model": {"model": "qwen3.8-27b"},
            "quant": {"quant": "EXL3_4.17"},
            "hardware": {"hardware": "2x_b70_linux_native"},
            "ctx_bucket": {"ctx_bucket": "32k"},
            "temp_mode": {"temp_mode": "T>0", "temperature": 1.0},
            "drafter_class": {"drafter_class": "plain"},
            "precision_mode": {"precision_mode": "balanced"},
            "kv_dtype": {"kv_dtype": "q8_0", "precision_mode": "balanced"},
            "scope": {"scope": "multi_slot_c8"},
        }
        a = cb.validate_and_parse_receipt(_base_receipt(id="a"))
        for key_field, patch in mutations.items():
            with self.subTest(field=key_field):
                b = cb.validate_and_parse_receipt(_ext_receipt(id="b", **patch))
                res = cb.compare_receipts(a, b)
                self.assertFalse(res.comparable)
                self.assertIn(key_field, [m.field for m in res.mismatches])
                self.assertEqual(len(cb.group_by_bucket([a, b])), 2)

    def test_t0_vs_t_gt_0_rejected_with_clear_reason(self):
        a = cb.validate_and_parse_receipt(_base_receipt(id="t0", temp_mode="T=0", temperature=0.0))
        b = cb.validate_and_parse_receipt(_ext_receipt(id="t1", temp_mode="T>0", temperature=1.0))
        res = cb.compare_receipts(a, b)
        self.assertFalse(res.comparable)
        reasons = [m.reason for m in res.mismatches]
        self.assertTrue(any("T=0 (greedy) vs T>0 (sampled)" in r for r in reasons))

    def test_vit_only_vs_fresh_e2e_rejected(self):
        fresh = cb.validate_and_parse_receipt(
            _base_receipt(
                id="fresh-e2e",
                model="minicpm-o-5.5",
                scope="fresh_full_detail_1080p_e2e",
                metric_name="fps",
                metric_unit="FPS",
                metric_value=5.12,
                vit_only=False,
            )
        )
        vit = cb.validate_and_parse_receipt(
            _ext_receipt(
                id="vit-only",
                model="minicpm-o-5.5",
                scope="vit_only",
                metric_name="fps",
                metric_unit="FPS",
                metric_value=19.5,
                vit_only=True,
            )
        )
        res = cb.compare_receipts(fresh, vit)
        self.assertFalse(res.comparable)
        self.assertTrue(any("ViT-only vs full E2E" in m.reason for m in res.mismatches))
        seps = cb.find_separated_model_pairs([fresh, vit])
        self.assertEqual(len(seps), 1)

    def test_cached_adaptive_vs_fresh_full_detail_rejected(self):
        fresh = cb.validate_and_parse_receipt(
            _base_receipt(
                id="fresh-full",
                model="minicpm-o-5.5",
                scope="fresh_full_detail_1080p_e2e",
                metric_name="fps",
                metric_unit="FPS",
                metric_value=5.10,
            )
        )
        cached = cb.validate_and_parse_receipt(
            _ext_receipt(
                id="cached-adapt",
                model="minicpm-o-5.5",
                scope="cached_adaptive_1080p",
                cached_or_adaptive=True,
                metric_name="fps",
                metric_unit="FPS",
                metric_value=19.5,
            )
        )
        res = cb.compare_receipts(fresh, cached)
        self.assertFalse(res.comparable)
        self.assertTrue(
            any("cached/adaptive vs fresh full-detail" in m.reason for m in res.mismatches)
        )

    def test_simulated_vram_cap_vs_native_rejected(self):
        native = cb.validate_and_parse_receipt(
            _base_receipt(id="native-b580", hardware="1x_b580_linux_native", silicon_kind="native")
        )
        sim = cb.validate_and_parse_receipt(
            _ext_receipt(
                id="cap-sim",
                hardware="1x_b580_cap_sim_9.2gib",
                silicon_kind="vram_cap_sim",
                vram_cap_gib=9.2,
                is_simulated=True,
            )
        )
        res = cb.compare_receipts(native, sim)
        self.assertFalse(res.comparable)
        self.assertTrue(
            any("simulated --vram-cap vs native silicon" in m.reason for m in res.mismatches)
        )
        seps = cb.find_separated_model_pairs([native, sim])
        self.assertEqual(len(seps), 1)
        # Ensure deduplicated reason string
        self.assertEqual(
            seps[0]["reasons"].count("simulated --vram-cap vs native silicon"), 1
        )
        # Asymmetric cross-engine cap_sim (a=b570 cap_sim, b=b580 native) must also separate
        a_sim = cb.validate_and_parse_receipt(
            _ext_receipt(
                id="a-b570-cap-sim",
                engine="engine-a",
                hardware="1x_b570_cap_sim_9gib",
                silicon_kind="vram_cap_sim",
                vram_cap_gib=9.0,
                is_simulated=True,
            )
        )
        b_nat = cb.validate_and_parse_receipt(
            _ext_receipt(
                id="b-b580-native",
                engine="engine-b",
                hardware="1x_b580_linux_native",
                silicon_kind="native",
            )
        )
        asym_seps = cb.find_separated_model_pairs([a_sim, b_nat])
        self.assertEqual(len(asym_seps), 1)
        self.assertIn("simulated --vram-cap vs native silicon", asym_seps[0]["reasons"])

    def test_cross_os_linux_vs_win11_rejected(self):
        lin = cb.validate_and_parse_receipt(_base_receipt(id="lin", hardware="1x_b70_linux_native"))
        win = cb.validate_and_parse_receipt(_ext_receipt(id="win", hardware="1x_b70_win11_native"))
        res = cb.compare_receipts(lin, win)
        self.assertFalse(res.comparable)
        self.assertTrue(any("cross-OS mismatch" in m.reason for m in res.mismatches))

    def test_shared_unspec_fails_strict_comparison(self):
        a = cb.validate_and_parse_receipt(_base_receipt(id="a", temp_mode="T_unspec", temperature=None))
        b = cb.validate_and_parse_receipt(_ext_receipt(id="b", temp_mode="T_unspec", temperature=None))
        self.assertFalse(cb.compare_receipts(a, b, strict_no_unspec=True).comparable)

    def test_bare_headline_fails_comparison(self):
        a = cb.validate_and_parse_receipt(_base_receipt(id="a"))
        b = cb.validate_and_parse_receipt(
            _ext_receipt(id="bare", bare_headline=True, metric_value=484.0)
        )
        res = cb.compare_receipts(a, b)
        self.assertFalse(res.comparable)
        self.assertIn("bare_headline", [m.field for m in res.mismatches])


class TestValidationAndAntiSpoofing(unittest.TestCase):
    def test_invalid_receipts_raise_validation_error(self):
        bad_cases = [
            ("cap_sim_claiming_native", _base_receipt(vram_cap_gib=9.2, silicon_kind="native")),
            ("is_simulated_claiming_native", _base_receipt(is_simulated=True, silicon_kind="native")),
            ("capsim_without_slug", _base_receipt(silicon_kind="vram_cap_sim", hardware="1x_b580_linux_native")),
            ("native_with_capsim_slug", _base_receipt(silicon_kind="native", hardware="1x_b570_cap_sim_9gib")),
            ("vit_only_claiming_fresh_e2e", _base_receipt(vit_only=True, scope="fresh_full_detail_1080p_e2e")),
            ("scope_mix_vit_and_e2e", _base_receipt(scope="vit_only_fresh_e2e")),
            ("cached_claiming_fresh", _base_receipt(cached_or_adaptive=True, scope="fresh_full_detail_1080p_e2e")),
            ("scope_mix_fresh_and_cached", _base_receipt(scope="fresh_cached_adaptive")),
            ("lossless_with_int4_kv", _base_receipt(precision_mode="lossless", kv_dtype="int4")),
            ("lossless_with_q8_kv", _base_receipt(precision_mode="lossless", kv_dtype="q8_0")),
            ("lossless_with_ndiff_false", _base_receipt(precision_mode="lossless", ndiff_zero=False)),
            ("t0_with_positive_temp", _base_receipt(temp_mode="T=0", temperature=0.7)),
            ("t_gt0_with_zero_temp", _base_receipt(temp_mode="T>0", temperature=0.0)),
            ("external_spoof_verified", _ext_receipt(status="verified_live")),
            ("external_spoof_provenance", _ext_receipt(provenance="arcane_verified_silicon")),
            ("bare_headline_verified", _base_receipt(bare_headline=True, status="verified_live")),
            ("missing_verified_source", _base_receipt(commit_sha="", receipt_source="")),
            ("negative_metric", _base_receipt(metric_value=-1.0)),
            ("nan_metric", _base_receipt(metric_value=float("nan"))),
            ("inf_metric", _base_receipt(metric_value=float("inf"))),
            ("bool_metric", _base_receipt(metric_value=True)),
            ("inverted_range", _base_receipt(metric_value=100.0, metric_range=[120.0, 90.0])),
            ("value_outside_range", _base_receipt(metric_value=200.0, metric_range=[90.0, 120.0])),
            ("bad_decimals_high", _base_receipt(display_decimals=5)),
            ("bad_decimals_bool", _base_receipt(display_decimals=True)),
            ("bad_slug_with_angle", _base_receipt(ctx_bucket="short_<=8k")),
            ("missing_quant", {k: v for k, v in _base_receipt().items() if k != "quant"}),
        ]
        for label, payload in bad_cases:
            with self.subTest(case=label):
                with self.assertRaises(cb.ReceiptValidationError):
                    cb.validate_and_parse_receipt(payload)

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.json"
            p2 = Path(tmp) / "b.json"
            p1.write_text(json.dumps({"receipts": [_base_receipt(id="dup")]}), encoding="utf-8")
            p2.write_text(json.dumps({"receipts": [_ext_receipt(id="dup")]}), encoding="utf-8")
            with self.assertRaises(cb.ReceiptValidationError):
                cb.load_receipts([p1, p2])


class TestSampleReceiptsAndZeroFabrication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipts, cls.tracked_skus, cls.meta = cb.load_receipts([SAMPLE_PATH])
        cls.md = cb.render_markdown(cls.receipts, cls.tracked_skus, cls.meta)
        cls.html = cb.render_html(cls.receipts, cls.tracked_skus, cls.meta)

    def test_untested_skus_strictly_na_for_arcane(self):
        cov = {row["hardware"]: row for row in cb.build_sku_coverage(self.receipts, self.tracked_skus)}
        for sku_key in (
            "1x_b580_linux_native",
            "1x_b50_linux_native",
            "1x_b60_linux_native",
            "1x_b65_super_linux_native",
            "1x_b65_linux_native",
        ):
            with self.subTest(sku=sku_key):
                self.assertEqual(cov[sku_key]["arcane_status"], "N/A")
                self.assertEqual(cov[sku_key]["arcane_summary"], "N/A")
        # B65 Super must also be N/A externally (Pro B65 != B65 Super!)
        self.assertEqual(cov["1x_b65_super_linux_native"]["external_summary"], "N/A")

    def test_cap_sim_excluded_from_native_coverage_and_buckets(self):
        cov = {row["hardware"]: row for row in cb.build_sku_coverage(self.receipts, self.tracked_skus)}
        for row in cov.values():
            self.assertNotIn("cap_sim", row["arcane_summary"])
            self.assertNotIn("cap_sim", row["external_summary"])
            self.assertIsNone(re.search(r"(?<![0-9.])123\.7\b", row["external_summary"]))
            self.assertIsNone(re.search(r"(?<![0-9.])54\.7\b", row["external_summary"]))
        non_sim = [r for r in self.receipts if not r.is_simulated_cap() and not r.bare_headline]
        self.assertTrue(all("cap_sim" not in r.hardware for r in non_sim))

    def test_external_receipts_always_tagged_reported_unverified(self):
        ext_count = sum(1 for r in self.receipts if r.is_external())
        self.assertGreater(ext_count, 0)
        for r in self.receipts:
            if r.is_external():
                self.assertEqual(r.status_badge(), "[REPORTED / UNVERIFIED]")
        self.assertIn("[REPORTED / UNVERIFIED]", self.md)
        self.assertIn("[REPORTED / UNVERIFIED]", self.html)

    def test_verified_live_arcane_numbers_present(self):
        expected_snippets = [
            "5.12 FPS",
            "5.10 FPS",
            "137.33 tok/s",
            "271.49 tok/s",
            "20 ms",
            "38.95 tok/s",
            "36.14 tok/s",
            "26.35 tok/s",
            "25.84 tok/s",
            "150.97 tok/s",
            "110.64 tok/s",
            "313.1 tok/s (207.6–376.4)",
            "250.7 tok/s",
        ]
        for snippet in expected_snippets:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, self.md)
                self.assertIn(snippet, self.html)

    def test_bare_484_quarantined_out_of_buckets(self):
        sec2 = self.md.split("## 2. Strict Bucket Scorecards", 1)[1].split(
            "## 3. Simulated", 1
        )[0]
        self.assertNotIn("484 tok/s", sec2)
        sec4 = self.md.split("## 4. Quarantined Bare", 1)[1].split(
            "## 5. Apples-to-Oranges", 1
        )[0]
        self.assertIn("arcane-strategy-bare-qwen4-484", sec4)


class TestXSSAccessibilityAndDeterminism(unittest.TestCase):
    def test_html_xss_escaping_and_markdown_table_safety(self):
        from html.parser import HTMLParser

        class TagAuditor(HTMLParser):
            def __init__(self):
                super().__init__()
                self.tags: list[tuple[str, list[tuple[str, str | None]]]] = []

            def handle_starttag(self, tag, attrs):
                self.tags.append((tag, attrs))

        xss = '<script>alert("xss")</script>'
        attr_xss = '"><img src=x onerror=\'evil()\'> & | pipe\nnewline'
        rec = cb.validate_and_parse_receipt(
            _ext_receipt(
                id="xss-test",
                engine_version=xss,
                model_display=f"Model {xss}",
                workload=attr_xss,
                verification='check "quoted" & \'single\'',
                notes=f"{xss} {attr_xss}",
                secondary_metrics={"k<1>": attr_xss},
            )
        )
        title = f"Title {xss}"
        meta = {"snapshot_date": "2027-01-02", "basis": attr_xss}
        html_out = cb.render_html([rec], cb.DEFAULT_TRACKED_SKUS, meta, title=title)
        md_out = cb.render_markdown([rec], cb.DEFAULT_TRACKED_SKUS, meta, title=title)

        # Parse real HTML DOM tokens and prove no injected tags or event attributes exist
        auditor = TagAuditor()
        auditor.feed(html_out)
        allowed_tags = {
            "html", "head", "meta", "title", "style", "body", "a", "header",
            "h1", "h2", "h3", "p", "strong", "code", "ul", "li", "span",
            "main", "section", "div", "table", "caption", "thead", "tbody",
            "tr", "th", "td", "article", "footer",
        }
        for tag, attrs in auditor.tags:
            self.assertIn(tag, allowed_tags, f"unexpected HTML tag: {tag}")
            for attr_name, attr_val in attrs:
                self.assertFalse(
                    attr_name.lower().startswith("on"),
                    f"unexpected event handler attribute {attr_name} on <{tag}>",
                )
                if attr_name.lower() in {"href", "src"} and attr_val:
                    self.assertFalse(
                        attr_val.lower().startswith(("http://", "https://", "javascript:")),
                        f"unexpected external/js URL {attr_val}",
                    )

        # Verify proper entity escaping inside rendered HTML
        self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", html_out)
        self.assertIn("&lt;img src=x onerror=&#x27;evil()&#x27;&gt;", html_out)
        self.assertIn("&#x27;single&#x27;", html_out)
        self.assertIn("&amp;", html_out)

        # Accessibility / zero-CDN / zero-JS invariants
        self.assertTrue(html_out.startswith("<!DOCTYPE html>"))
        self.assertIn('<html lang="en">', html_out)
        self.assertIn("color-scheme: light", html_out)
        self.assertIn("skip-link", html_out)
        self.assertIn('<main id="main-content">', html_out)
        self.assertIn("<caption>", html_out)
        self.assertIn('<th scope="col">', html_out)
        self.assertIn('<th scope="row">', html_out)
        self.assertIn('role="region"', html_out)
        self.assertIn('tabindex="0"', html_out)
        self.assertNotIn("innerhtml", html_out.lower())
        self.assertNotIn("http://", html_out.lower())
        self.assertNotIn("https://", html_out.lower())
        self.assertNotIn("@import", html_out.lower())
        self.assertNotIn("<link", html_out.lower())

        # Markdown safety: no raw <script, escaped pipes in cells, no literal newline break in row
        self.assertNotIn("<script", md_out.lower())
        self.assertNotIn("<img", md_out.lower())
        self.assertIn("&lt;script>", md_out)
        self.assertIn("\\| pipe", md_out)
        # Backticked key bullet must NOT contain escaped pipes
        key_lines = [ln for ln in md_out.splitlines() if ln.startswith("- **Key:**")]
        self.assertEqual(len(key_lines), 1)
        self.assertNotIn("\\|", key_lines[0])

    def test_determinism_under_repeated_runs_and_input_reordering(self):
        receipts, skus, meta = cb.load_receipts([SAMPLE_PATH])
        md1 = cb.render_markdown(receipts, skus, meta)
        md2 = cb.render_markdown(receipts, skus, meta)
        html1 = cb.render_html(receipts, skus, meta)
        html2 = cb.render_html(receipts, skus, meta)
        self.assertEqual(md1, md2)
        self.assertEqual(html1, html2)

        reversed_receipts = list(reversed(receipts))
        self.assertEqual(md1, cb.render_markdown(reversed_receipts, skus, meta))
        self.assertEqual(html1, cb.render_html(reversed_receipts, skus, meta))

    def test_cli_check_pair_and_multi_input_merge(self):
        # Incompatible pair returns exit 2
        buf_err = io.StringIO()
        with redirect_stderr(buf_err):
            rc = cb.main(
                [
                    "--input",
                    str(SAMPLE_PATH),
                    "--check-pair",
                    "arcane-v20-qwen4-udq4kxl-ll",
                    "ext-bline-qwen4-1xb70-df2",
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("T=0 (greedy) vs T>0 (sampled)", buf_err.getvalue())

        # Compatible pair across two separate --input files returns exit 0
        with tempfile.TemporaryDirectory() as tmp:
            p_arc = Path(tmp) / "arcane.json"
            p_ext = Path(tmp) / "ext.json"
            p_md = Path(tmp) / "out.md"
            p_html = Path(tmp) / "out.html"
            p_arc.write_text(json.dumps([_base_receipt(id="p-a")]), encoding="utf-8")
            p_ext.write_text(json.dumps([_ext_receipt(id="p-b", metric_value=245.0)]), encoding="utf-8")

            buf_out = io.StringIO()
            with redirect_stdout(buf_out):
                rc_ok = cb.main(
                    ["--input", str(p_arc), "--input", str(p_ext), "--check-pair", "p-a", "p-b"]
                )
            self.assertEqual(rc_ok, 0)
            self.assertIn("COMPARABLE", buf_out.getvalue())

            rc_gen = cb.main(
                [
                    "--input",
                    str(p_arc),
                    "--input",
                    str(p_ext),
                    "--out-md",
                    str(p_md),
                    "--out-html",
                    str(p_html),
                ]
            )
            self.assertEqual(rc_gen, 0)
            self.assertIn("MATCHED BUCKET", p_md.read_text(encoding="utf-8"))
            self.assertIn("MATCHED BUCKET", p_html.read_text(encoding="utf-8"))

            # Unknown ID exits 1
            buf_err2 = io.StringIO()
            with redirect_stderr(buf_err2):
                rc_missing = cb.main(
                    ["--input", str(p_arc), "--check-pair", "p-a", "does-not-exist"]
                )
            self.assertEqual(rc_missing, 1)


if __name__ == "__main__":
    unittest.main()
