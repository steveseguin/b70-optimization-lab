"""Receipt fidelity, CLI round trips and regression cases for Arcane site data."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import sync_arcane_site_data as sync
    from . import check_site_freshness as gate
else:
    import sync_arcane_site_data as sync
    import check_site_freshness as gate


ROOT = Path(__file__).resolve().parents[1]
NOTES = Path("docs/release-notes")
SYNC = ROOT / "tools/sync_arcane_site_data.py"
GATE = ROOT / "tools/check_site_freshness.py"
START = "<!-- ARCANE_LIVE_DATA:START"
END = "<!-- ARCANE_LIVE_DATA:END -->"


def cli(script, root, *args):
    return subprocess.run([sys.executable, "-B", str(script), "--root", str(root), *args],
                          cwd=root, capture_output=True, text=True, timeout=20)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(documents, source):
    file, pointer = source.split("#")
    row = documents[file]
    for key in pointer.lstrip("/").split("/"):
        row = row[int(key)] if isinstance(row, list) else row[key]
    return row


class RepositoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load(ROOT / sync.MANIFEST)
        cls.documents = {p.relative_to(ROOT).as_posix(): load(p)
                         for p in (ROOT / NOTES).glob("arcane-*-receipts.json")}

    def test_real_checkout_check_only(self):
        for script, args in [(SYNC, ["--check"]), (GATE, [])]:
            with self.subTest(script=script):
                result = cli(script, ROOT, *args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(self.manifest["version"], result.stdout)

    def test_receipt_index_and_identity(self):
        m = self.manifest
        self.assertEqual({s["path"] for s in m["sources"]}, set(self.documents))
        for source in m["sources"]:
            raw = (ROOT / source["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), source["sha256"])
        latest = self.documents[m["latest_receipt"]]
        if "wave" in latest:
            self.assertEqual(latest["wave"].split()[0], m["wave"])
            self.assertEqual(latest["timestamp_utc"][:10], m["date"])
        else:
            self.assertIsNone(m["wave"])
            self.assertEqual(m["version"], m["release"]["version"])
        if m["version"] == "v1.7a":
            self.assertEqual(m["wave"], "Wave-17A")
            self.assertIsNone(m["commit"])
            self.assertEqual(m["latest_recorded_commit"]["commit"], "ac6d3d9e0e")
            for key in ("6x", "128k"):
                self.assertEqual(m["coverage"][key], {"status": "pending receipt", "sources": []})

    def test_inventory_matches_dispatch(self):
        engine = (ROOT / "arcane/src/engine.hpp").read_text()
        host = (ROOT / "arcane/tools/b70_engine.cpp").read_text()
        keys = set(re.findall(r'cfg\.arch == "([^"]+)"', engine))
        keys.update(re.findall(r'\barch == "(inkling2\w*)"', host))
        # engine.hpp sends the rest of the Qwen3.5 family through these helpers in gguf.hpp.
        loader = (ROOT / "arcane/include/loaders/gguf.hpp").read_text()
        family = re.search(r"is_qwen35_family_arch\([^)]*\) noexcept \{(.*?)\}", loader, re.S)
        self.assertTrue("is_qwen35_family_arch(cfg.arch)" in engine)
        keys.update(re.findall(r'\barch == "([^"]+)"', family.group(1)))
        self.assertIn("muse-glimmer", keys)
        self.assertEqual(set(self.manifest["architectures"]["gguf"]), keys)

    def test_every_sweep_metric_resolves(self):
        release = self.manifest["release"]
        rows = release["profiles"]
        raw = self.documents[release["source"].split("#")[0]]
        self.assertEqual(len(rows), len(raw["receipts"]))
        for r in rows:
            with self.subTest(run=r["run_id"]):
                measured = resolve(self.documents, r["source"])
                self.assertEqual(measured["status"], "ok")
                for field in ("mean_tps", "lane", "expected", "mode", "run_id"):
                    self.assertEqual(r[field], measured[field])
                self.assertEqual(len(r["prompts"]), len(measured["prompts"]))
                for i, prompt in enumerate(r["prompts"]):
                    for key, value in prompt.items():
                        self.assertEqual(value, measured["prompts"][i][key])
        if release["version"] == "v1.6":
            self.assertEqual(len(rows), 33)
            self.assertEqual(sum(r["mode"] == "lossless" for r in rows), 13)
            self.assertNotIn("qwen4-bf16-4x", [r["lane"] for r in rows])
            self.assertIn("qwen4-bf16-4x", [r["lane"] for r in release["skipped"]])

    def test_lab_metrics_match_source_and_keep_scope(self):
        lab = self.manifest["lab"]
        for row in lab:
            raw = resolve(self.documents, row["source"])
            for key, value in row["metrics"].items():
                self.assertEqual(value, raw[key], row["source"])
        self.assertIsNone(next(r for r in lab if r["source"].endswith("/wide_w16_k18"))["cards"])
        tp2 = next(r for r in lab if "tp2_p512_tok_s" in r["metrics"])
        self.assertEqual((tp2["cards"], tp2["mode"]), ("2x", "lossless"))
        self.assertTrue(any(r["model"] == "Bonsai" and "mtp3_fast_tok_s" in r["metrics"] for r in lab))
        self.assertTrue(any("GLM-4.7" in r["model"] and r["mode"] == "lossless" for r in lab))
        self.assertNotIn("warm_cache", json.dumps(self.manifest["release"]))

    def test_lab_cards_use_explicit_scope_without_guessing(self):
        scope = "receipt.json#/track_reference_6x"
        fixture = {
            "ambiguous": {"rate_tok_s": 1},
            "selector_only": {"cards": "0,1", "rate_tok_s": 1},
            "local_tp2": {"rate_tok_s": 1},
            "declared": {
                "cards": "1x", "rate_tok_s": 1,
                "arm": {"cards": "5", "rate_tok_s": 1, "nested": {"rate_tok_s": 1}},
                "different_tp4": {"rate_tok_s": 1},
                "different_metric": {"tp4_rate_tok_s": 1},
                "different_declaration": {"cards": "4x", "rate_tok_s": 1},
                "different_selector": {"cards": "0,1", "nested": {"rate_tok_s": 1}},
            },
        }
        rows = {r["source"].removeprefix(scope): r["cards"]
                for r in sync.lab_profiles(fixture, scope)}
        self.assertEqual(rows, {
            "/ambiguous": None,
            "/selector_only": None,
            "/local_tp2": "2x",
            "/declared": "1x",
            "/declared/arm": "1x",
            "/declared/arm/nested": "1x",
            "/declared/different_tp4": None,
            "/declared/different_metric": None,
            "/declared/different_declaration": None,
            "/declared/different_selector/nested": None,
        })

    def test_lab_mode_does_not_label_mixed_metrics_as_one_mode(self):
        fixture = {
            "balanced_prefill": {
                "lossless_vs_balanced_abba": {
                    "p2048_lossless_tok_s": 87.61,
                    "p2048_balanced_tok_s": 116.77,
                    "lossless_parity": True,
                },
                "canon_smoke": {"lossless_code_tok_s": 51.16, "balanced_code_tok_s": 52.18},
                "pure_balanced": {"balanced_code_tok_s": 52.18},
            },
            "explicit_lossless": {"mode": "lossless", "decode_tok_s": 84.58,
                                  "balanced_code_tok_s": 92.88, "lossless_parity": True},
            "pure_lossless": {"mode": "lossless", "lossless_code_tok_s": 51.16,
                              "lossless_parity": True},
            "speed_with_reference": {"mode": "speed", "decode_tok_s": 12,
                                     "balanced_code_tok_s": 10},
            "roundtrip": {"mode": "lossless->balanced", "lossless_tok_s": 1, "balanced_tok_s": 2},
        }
        rows = {r["source"].split("#")[1]: r for r in sync.lab_profiles(fixture, "receipt.json#/track")}
        expected = {
            "/track/balanced_prefill/lossless_vs_balanced_abba": None,
            "/track/balanced_prefill/canon_smoke": None,
            "/track/balanced_prefill/pure_balanced": "balanced",
            "/track/explicit_lossless": None,
            "/track/pure_lossless": "lossless",
            "/track/speed_with_reference": None,
            "/track/roundtrip": "lossless->balanced",
        }
        self.assertEqual({k: v["mode"] for k, v in rows.items()}, expected)
        self.assertTrue(rows["/track/explicit_lossless"]["checks"]["lossless_parity"])
        self.assertEqual(rows["/track/explicit_lossless"]["metrics"]["balanced_code_tok_s"], 92.88)

    def test_manifest_mixed_mode_receipts_remain_unqualified(self):
        pointers = (
            "/track_a_bonsai_27b_xmx_t8/balanced_xmx_abba",
            "/track_b2_bonsai_ptq1_pair_budget_386",
            "/track_a1_deepseek41_balanced_prefill/lossless_vs_balanced_abba",
            "/track_a1_deepseek41_balanced_prefill/canon_256_smoke",
        )
        for pointer in pointers:
            row = next(r for r in self.manifest["lab"] if r["source"].endswith("#" + pointer))
            with self.subTest(pointer=pointer):
                self.assertIsNone(row["mode"])
                self.assertTrue(any("balanced_" in k or "lossless_" in k for k in row["metrics"]))

    def test_multimodal_latency_and_quality(self):
        media = self.manifest["multimodal"]
        for group in media.values():
            self.assertTrue(group)
            for row in group:
                raw = resolve(self.documents, row["source"])
                for key, value in row.items():
                    if key != "source":
                        self.assertEqual(value, raw[key] if key in raw else raw, row["source"])
        lfm = next(r for r in media["vision"] if "LFM2" in r["model_label"]
                   and "Q8" in r["model_label"] and r["resolution_id"] == "table_1024")
        self.assertIn("prefill_ttft_ms", lfm)
        self.assertTrue(any(r.get("temporal_order_ok") is False for r in media["video"]))
        self.assertIn("cold_e2e_ms", media["audio"][0])
        self.assertNotIn("warm_cached_e2e_ms", media["audio"][0])


class RecentSourceTests(unittest.TestCase):
    def test_public_benchmark_links_and_modes(self):
        manifest = load(ROOT / sync.MANIFEST)
        for run in manifest["native"]["rows"]:
            for field in ("suite", "quality", "identity"):
                self.assertNotIn("\\", run[field])
                self.assertTrue((ROOT / run[field]).is_file())
        recent = manifest["recent"]
        self.assertEqual(recent, sync.recent.build(ROOT))
        for row in recent.values():
            self.assertEqual((row["mode"], row["kv"]), ("lossless", "f16"))
        self.assertEqual(sum(map(len, recent["muse"]["series"].values())), 11)
        table = sync.recent.muse_table(recent["muse"])
        self.assertEqual(table.count("Not measured"), 1)
        self.assertIn("698.7", table)
        self.assertIn("29.1", table)

    def test_muse_rejects_failed_or_compressed_context(self):
        for key, value in (("kv", "q8_0"), ("mode", "balanced"), ("ctx", 1024),
                           ("niah_hit", False), ("status", "timeout"), ("prefill_tok_s", 0),
                           ("decode_tok_s", float("nan"))):
            with self.subTest(field=key):
                source = load(ROOT / sync.recent.MUSE)
                source["quants"]["UD-Q4_K_XL"]["longctx_f16"][1][key] = value
                with self.assertRaises(ValueError):
                    sync.recent.muse_results(source)

    def test_deepseek_uses_measured_medians_and_31_intervals(self):
        ds = sync.recent.deepseek_results(ROOT)
        catalog = load(ROOT / "data/inference-results/ep6/catalog.json")["rows"]
        for build, label in zip(ds["builds"], ("Reference", "49")):
            row, = [r for r in catalog if r["label"] == label and r["mode"] == "lossless"]
            self.assertEqual(Path(build["source"]).stem, row["record"])
            self.assertEqual((build["first_ms"], build["decode_ms"]), (row["firstMs"], row["decodeMs"]))
            self.assertIn(f'{31000 / row["decodeMs"]:.1f} tok/s', sync.recent.deepseek_table(ds))
        inputs = [load(ROOT / b["source"])["workload"] for b in ds["builds"]]
        for field in ("promptSha256", "expectedSha256", "weightsSha256", "context", "draft"):
            self.assertEqual(inputs[0][field], inputs[1][field])
        self.assertEqual((inputs[0]["inputTokens"], inputs[0]["outputTokens"]), (2048, 32))

    def test_xe1_capacity_note(self):
        record = load(ROOT / "data/2026-12-27-xe1-qwen4-32k.json")
        window, reference = record["window"], record["cpu_reference"]
        tokens, seconds = window["cumulative_prefill_seconds"][-1]
        self.assertTrue(window["lookup_correct"])
        self.assertEqual((tokens, round(seconds / 60)), (32760, 18))
        self.assertEqual((reference["serial_matches"], reference["checkpoints"]), (28, 29))


class NativeWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = sync.native
        cls.report = load(ROOT / sync.MANIFEST)["native"]
        cls.identity = load(ROOT / cls.report["rows"][0]["identity"])
        cls.tasks = load(ROOT / cls.native.SUITE)["prompts"]

    def test_table_matches_all_independent_pairs(self):
        section = self.native.build(ROOT)
        self.assertEqual(section, self.report)
        self.assertEqual([row["id"] for row in section["rows"]], list(self.native.LAYOUTS))
        self.assertEqual(section["identities"], list(dict.fromkeys(row["identity"] for row in section["rows"])))
        for path in section["identities"]:
            identity = load(ROOT / path)
            self.assertEqual(len(set(identity["classes"].values())), 6)
            files = {f for model in identity["models"].values() for f in model["files"]}
            self.assertEqual(set(identity["weights"]), files)
            self.assertEqual(sum(w["bytes"] for w in identity["weights"].values()), identity["unique_bytes"])
        for filename in ("README.md", "index.html"):
            text = (ROOT / filename).read_text()
            with self.subTest(filename=filename):
                for row in section["rows"]:
                    for name in ("suite", "quality"):
                        self.assertIn(row[name], text)
                        self.assertEqual(hashlib.sha256((ROOT / row[name]).read_bytes()).hexdigest(),
                                         row[name + "_sha256"])
                    if row["gain_pct"] is not None:
                        self.assertTrue(row["answers_pass"] and row["full_window"])
                        self.assertAlmostEqual(row["gain_pct"], 100 * (row["assisted_tok_s"] / row["serial_tok_s"] - 1))
                        self.assertIn(f'{row["assisted_tok_s"]:.2f}', text)
                    else:
                        self.assertFalse(row["answers_pass"] and row["full_window"])

    def test_reject_cached_missing_and_relabelled_responses(self):
        key = self.report["rows"][0]["id"]
        folder = self.native.SOURCES[key]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [folder / f"{key}_{name}.json" for name in ("suite", "quality")]
            (root / folder).mkdir(parents=True)
            for kind in ("cache", "draft", "quant", "sample", "stop", "order", "assignment", "input", "quality",
                         "answer", "schema", "latency"):
                suite, quality = [load(ROOT / p) for p in paths]
                run = suite["runs"][1]
                row = run["rows"][0]
                if kind == "cache":
                    row["cached_tokens"] = 1
                elif kind == "draft":
                    run["ready"] = run["ready"].replace("spec=dflash2", "spec=none")
                elif kind == "quant":
                    for r in (suite, quality):
                        r["weights"][suite["model"]]["sha256"] = "0" * 64
                elif kind == "sample":
                    row["token_arrival_ns"].pop()
                elif kind == "stop":
                    row["output_ids"][-1] += 1
                    row["output_sha256"] = self.native.ids_digest(row["output_ids"])
                elif kind == "order":
                    run["rows"].reverse()
                elif kind == "assignment":
                    row["prompt_class"] = "other"
                elif kind == "input":
                    suite["input_ids"][row["prompt_id"]][0] += 1
                elif kind == "quality":
                    quality["runs"][0]["rows"].pop()
                elif kind == "answer":
                    response = next(r for r in quality["runs"][0]["rows"] if r["test"] == "arithmetic")
                    response.update(passed=True, answer="392", answer_sha256=hashlib.sha256(b"392").hexdigest())
                elif kind == "schema":
                    response = next(r for r in quality["runs"][0]["rows"] if r["test"] == "json")
                    response.update(json_complete=True)
                elif kind == "latency":
                    quality["runs"][1]["rows"][0]["prefill_ms"] *= 0.5
                for p, obj in zip(paths, (suite, quality)):
                    (root / p).write_text(json.dumps(obj, ensure_ascii=False))
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    self.native.layout(root, key, self.identity, self.tasks, {}, {})

    def test_changed_draft_counters_require_new_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = self.native.SUITE
            (root / target).parent.mkdir(parents=True)
            (root / target).write_bytes((ROOT / target).read_bytes())
            for path in self.report["identities"]:
                data = Path(path).parent
                (root / data).mkdir(parents=True)
                for name in ("identity.json", *load(ROOT / path)["reports_sha256"]):
                    (root / data / name).write_bytes((ROOT / data / name).read_bytes())
            self.assertEqual(self.native.build(root), self.report)
            path = root / self.native.SOURCES["muse_4"] / "muse_4_suite.json"
            modified = load(path)
            modified["runs"][1]["draft_stats"] = []
            path.write_text(json.dumps(modified))
            with self.assertRaisesRegex(ValueError, "Changed native report muse_4_suite"):
                self.native.build(root)

    def test_hold_never_interpolates(self):
        row = dict(self.report["rows"][0], assisted_tok_s=None, full_reply_tok_s=None, serial_tok_s=None,
                   gain_pct=None, answers_pass=True, full_window=False)
        for is_html in (False, True):
            rendered = self.native.table({"rows": [row]}, is_html)
            self.assertEqual(rendered.count("—"), 4)
            self.assertNotIn("None", rendered)
            self.assertIn("before 100 tokens", rendered)
            held = self.native.table({"rows": [dict(row, answers_pass=False)]}, is_html)
            self.assertIn("Held", held)
            self.assertIn("answer check", held)
            self.assertNotIn(f'{row["prefill_tok_s"]:,.1f}', held)


class FixtureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.notes = self.root / NOTES
        self.notes.mkdir(parents=True)
        self.catalog = self.root / "cli/b70_cli/catalog.py"
        self.catalog.parent.mkdir(parents=True)
        self.catalog.write_text('B70_RUNTIME_RELEASE = {"version": "v1.6-universal"}\n')
        for version in ("v1.6-sweep", "v1.7a-7tu"):
            source = next((ROOT / NOTES).glob(f"arcane-{version}*-receipts.json"))
            shutil.copyfile(source, self.notes / source.name)
        (self.root / "arcane").mkdir()
        shutil.copyfile(ROOT / "arcane/README.md", self.root / "arcane/README.md")
        self.manifest = self.root / sync.MANIFEST
        self.page = self.root / "index.html"

    def run_cli(self, script, *args, code=0):
        result = cli(script, self.root, *args)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result

    def test_write_check_and_idempotency_all_surfaces(self):
        for name, selector in zip(sync.PAGES, ("", " release", " version", " version", " /release/version", " wave")):
            (self.root / name).write_bytes(f"α\r\n{START}{selector} -->\r\nstale\r\n{END}\r\nΩ".encode())
        self.run_cli(SYNC, "--check", code=1)
        self.assertFalse(self.manifest.exists())
        self.assertIn(b"stale", self.page.read_bytes())
        self.run_cli(SYNC, "--write")
        self.assertIn("Arcane v1.7a · Wave-17A", self.page.read_text())
        self.assertIn("1,285.5", (self.root / "downloads.html").read_text())
        self.assertIn("v1.6", (self.root / "README.md").read_text())
        self.assertIn("Wave-17A", (self.root / "llms.txt").read_text())
        targets = [self.manifest] + [self.root / name for name in sync.PAGES]
        baseline = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in targets}
        for path in targets[1:]:
            self.assertTrue(path.read_bytes().startswith("α\r\n".encode()))
            self.assertTrue(path.read_bytes().endswith("\r\nΩ".encode()))
            self.assertNotIn(b"stale", path.read_bytes())
        self.run_cli(SYNC, "--check")
        self.run_cli(GATE, "--strict")
        self.run_cli(SYNC, "--write")
        self.assertEqual(baseline, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in targets})

    def test_manifest_only_and_unmarked_text(self):
        self.page.write_text("untouched\n")
        readme = self.root / "README.md"
        readme.write_text(f"{START} release -->old{END}")
        self.run_cli(SYNC, "--write", "--manifest-only")
        self.assertIn("old", readme.read_text())
        self.run_cli(SYNC, "--check", "--manifest-only")
        self.assertIn("README.md", self.run_cli(GATE, code=1).stderr)
        self.run_cli(SYNC, "--write")
        self.assertEqual("untouched\n", self.page.read_text())
        self.assertIn("| Model | Cards | Prefill | Decode |", readme.read_text())

    def test_json_script_and_js_assignment_preserve_surroundings(self):
        prefix = """<script id='arcane-live-benchmarks' defer type="application/json">"""
        self.page.write_text(f"{START} json -->{prefix}{{}}</script>{END}\n"
                             '<script>window.ARCANE_LIVE_BENCHMARKS = {"old":[{"key":"};"}]};keep();</script>')
        self.run_cli(SYNC, "--write")
        text = self.page.read_text()
        embedded = text.split(prefix)[1].split("</script>")[0]
        assigned = text.split("window.ARCANE_LIVE_BENCHMARKS = ")[1].split(";keep();")[0]
        self.assertEqual(json.loads(embedded), load(self.manifest))
        self.assertEqual(embedded, assigned)
        self.assertTrue(text.endswith(";keep();</script>"))
        self.run_cli(SYNC, "--check")
        self.page.write_text(text.replace("v1.7a", "v1.5", 1))
        self.assertIn("index.html", self.run_cli(GATE, code=1).stderr)
        self.run_cli(SYNC, "--write")
        self.assertEqual(self.page.read_text(), text)

    def test_inline_safety_and_non_targets(self):
        m = {"label": "a</script> & β"}
        self.assertNotIn("</script>", sync.inline_json(m))
        self.assertEqual(m, json.loads(sync.inline_json(m)))
        for example in ('<script data-id="arcane-live-benchmarks" type="application/json">{}</script>',
                        'const example = "window.ARCANE_LIVE_BENCHMARKS = {};";',
                        'if (window.ARCANE_LIVE_BENCHMARKS === null) init();'):
            self.assertEqual(example, sync.render_page(example, "index.html", m))

    def test_fail_closed_on_damaged_or_ambiguous_markup(self):
        for bad in (END, f"{START} -->", f"{START} -->{START} -->{END}{END}",
                    f"{START} unknown -->{END}", "<script type='application/json' id='arcane-live-benchmarks'>",
                    "window.ARCANE_LIVE_BENCHMARKS = makeData();"):
            with self.subTest(bad=bad):
                self.page.write_text(bad)
                self.run_cli(SYNC, "--write", code=1)
                self.assertFalse(self.manifest.exists())
                self.assertEqual(self.page.read_text(), bad)

    def test_multiple_selectors_and_text_drift(self):
        template = f"{START} version -->old{END} / {START} /release/profiles/0/expected/tp -->old{END}"
        self.page.write_text(template)
        self.run_cli(SYNC, "--write")
        text = self.page.read_text()
        self.assertEqual(text, template.replace("old", "v1.7a", 1).replace("old", "1"))
        self.page.write_text(text.replace("v1.7a", "v1.6z"))
        self.run_cli(SYNC, "--check", code=1)
        self.run_cli(GATE, code=1)

    def test_new_wave_uses_version_order_and_reaches_site(self):
        self.page.write_text(f"{START} -->old{END}")
        self.run_cli(SYNC, "--write")
        source = self.notes / "arcane-v1.10b-test-receipts.json"
        record = {"wave": "Wave-110B", "timestamp_utc": "2026-12-12T03:25:46+00:00",
                  "commit": "abcdef12", "total_new_gpu_faults": 0,
                  "track_qwen4": {"6x": {"input_tokens": 128000, "decode_tok_s": 1.5, "exact": True}}}
        source.write_text(json.dumps(record, ensure_ascii=False))
        self.assertIn("Wave-110B", self.run_cli(GATE, code=1).stderr)
        self.run_cli(SYNC, "--write")
        m = load(self.manifest)
        self.assertEqual(m["version"], "v1.10b")
        self.assertEqual(m["commit"], record["commit"])
        self.assertIn("Wave-110B", self.page.read_text())
        self.assertEqual(m["coverage"]["6x"]["status"], "measured")
        self.assertEqual(m["coverage"]["128k"]["status"], "measured")
        self.run_cli(GATE, "--strict")

    def test_manifest_and_older_receipt_drift(self):
        self.run_cli(SYNC, "--write")
        original = self.manifest.read_bytes()
        m = load(self.manifest)
        m["release"]["profiles"][0]["mean_tps"] += 1
        self.manifest.write_text(json.dumps(m, ensure_ascii=False))
        self.run_cli(GATE, code=1)
        self.run_cli(SYNC, "--write")
        self.assertEqual(original, self.manifest.read_bytes())
        sweep = next(self.notes.glob("*sweep*"))
        sweep.write_bytes(sweep.read_bytes() + b"\n")
        self.run_cli(GATE, code=1)

    def test_invalid_receipts_do_not_replace_good_manifest(self):
        self.run_cli(SYNC, "--write")
        original = self.manifest.read_bytes()
        wave = next(self.notes.glob("*7tu*"))
        good = load(wave)
        for bad in ("{", '{"wave":"a","wave":"b"}', json.dumps(dict(good, total_new_gpu_faults=1)),
                    json.dumps(dict(good, wave="Wave-16Z")), json.dumps(dict(good, status="failed"))):
            with self.subTest(bad=bad[:40]):
                wave.write_text(bad)
                self.assertIn(wave.name, self.run_cli(SYNC, "--write", code=1).stderr)
                self.assertEqual(original, self.manifest.read_bytes())

    def test_reject_bad_sweep(self):
        source = next(self.notes.glob("*sweep*"))
        for field, value in (("mean_tps", 999), ("status", "failed"), ("cards", "1,2")):
            with self.subTest(field=field):
                data = load(source)
                data["receipts"][0][field] = value
                with self.assertRaises(ValueError):
                    sync.release_sweep(data, {"path": source.name, "version": "v1.6"})
        data = load(source)
        data["receipts"][0]["prompts"][0]["new_gpu_faults"] = ["fault"]
        source.write_text(json.dumps(data, ensure_ascii=False))
        self.run_cli(GATE, code=1)

    def test_no_receipts(self):
        for path in self.notes.glob("*.json"):
            path.unlink()
        self.assertIn("no Arcane receipts", self.run_cli(GATE, code=1).stderr)

    def test_unmarked_current_vs_archive_and_headlines(self):
        self.page.write_text("Download Arcane v1.6-universal\nEarlier Arcane v1.4\nLatest lab Wave-17A")
        self.run_cli(SYNC, "--write")
        self.run_cli(GATE, "--strict")
        self.page.write_text("Latest Arcane v1.6z (Wave-16Z)\nArcane v1.6 XeBit4 4× 9999 tok/s")
        result = self.run_cli(GATE)
        self.assertIn("WARNING", result.stderr)
        self.assertIn("Wave-16Z", result.stderr)
        self.assertIn("9999", result.stderr)
        self.run_cli(GATE, "--strict", code=1)

    def test_managed_bundle_version_is_independent_of_release_sweep(self):
        self.catalog.write_text(
            'B70_RUNTIME_RELEASE = {"version": "v1.8-universal", "asset_url": f"{undefined}"}\n'
        )
        self.page.write_text(
            "Download Arcane v1.8-universal\n"
            "Arcane v1.8 via b70 pull --engine-only\n"
            "Arcane v1.6-universal single-user benchmark\n"
            "Release · Arcane v1.6\n"
            "<title>Arcane v1.6 for Intel Arc Pro B70 — neural.download</title>\n"
            "Earlier Arcane v1.4-universal bundle\n"
            "Latest Arcane v1.7a · Wave-17A\n",
            encoding="utf-8",
        )
        self.run_cli(SYNC, "--write")
        self.run_cli(GATE, "--strict")
        text = self.page.read_text(encoding="utf-8")
        self.page.write_text(text + "Download Arcane v1.6-universal\n", encoding="utf-8")
        result = self.run_cli(GATE, "--strict", code=1)
        self.assertIn("check Arcane v1.6, expected v1.8", result.stderr)
        self.catalog.write_text('B70_RUNTIME_RELEASE = {"version": "v1.6-universal"}\n')
        self.page.write_text("Download Arcane v1.6-universal\n")
        self.run_cli(GATE, "--strict")

    def test_invalid_runtime_catalog_does_not_fall_back_to_sweep(self):
        self.run_cli(SYNC, "--write")
        for source in ('B70_RUNTIME_RELEASE = {"version": host_version}',
                       'B70_RUNTIME_RELEASE = {"version": "unversioned"}',
                       'B70_RUNTIME_RELEASE = {"version": "v1.8", "version": "v3.0"}'):
            with self.subTest(source=source):
                self.catalog.write_text(source)
                self.assertIn("expected one literal B70_RUNTIME_RELEASE version",
                              self.run_cli(GATE, code=1).stderr)

    def test_static_release_metrics(self):
        row = ('<tr data-release="xebit4-4"><td>4×</td><td>1,285.5</td>'
               '<td><strong>473.4</strong></td><td>510.2</td><td>592.3</td></tr>')
        self.page.write_text(row)
        self.run_cli(SYNC, "--write")
        self.run_cli(GATE, "--strict")
        for value in ("1,285.5", "473.4", "510.2", "592.3"):
            self.page.write_text(row.replace(value, "9999"))
            self.assertIn("xebit4-4", self.run_cli(GATE, code=1).stderr)

    def test_legacy_tables_and_hero(self):
        md = "| Model | Weights | Draft method | 1× B70 |\n| Qwen4 | XeBit4 | DF | **306.1** |"
        html = ('<tr><th><a href="#release-results">Qwen4</a> XeBit4 4×</th>\n'
                '<td>1,285.5<br>short</td><td>473.4 Lossless</td></tr>')
        rates = gate.release_rates(sync.build_manifest(self.root))
        self.assertFalse(list(gate.markdown_table(md, rates)))
        self.assertFalse(list(gate.headline_blocks(html, rates)))
        self.assertTrue(list(gate.markdown_table(md.replace("306.1", "900"), rates)))
        self.assertTrue(list(gate.headline_blocks(html.replace("473.4", "900"), rates)))


if __name__ == "__main__":
    unittest.main()
