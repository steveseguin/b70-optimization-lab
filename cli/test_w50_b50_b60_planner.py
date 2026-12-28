"""CPU-only Wave-50 Track B tests: B50/B60/B580/B-series selection, budgets, and release targets."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b70_cli import catalog, gpu_profiles, hardware, planner
import test_b70


REPO = Path(__file__).resolve().parents[1]
MAKE_RELEASE = REPO / "arcane/scripts/make-release.sh"
DS1214_ID = "deepseek-v4.1-flash-1214"


def gpu(idx: int, key: str, *, busy: bool = False) -> hardware.GpuInfo:
    profile = gpu_profiles.GPU_PROFILES[key]
    return hardware.GpuInfo(
        idx, f"0000:{idx + 1:02x}:00.0", "0x8086", f"0x{profile.pci_ids[0]:04x}",
        profile.name, profile.key == "b70", float(profile.assumed_vram_gib), busy=busy,
    )


def dummy_entry(tmp: Path, *, model_id: str = "fixture-model") -> catalog.ModelEntry:
    path = tmp / f"{model_id}.gguf"
    path.write_bytes(b"GGUF")
    return catalog.ModelEntry(
        id=model_id, name=model_id, tier=1, engine="b70-universal", architecture="qwen35",
        aliases=[], summary="", files=[], local_path=str(path),
    )


class SupportedArcTests(unittest.TestCase):
    def test_predicate_and_backward_compatible_is_b70(self):
        for key in ("b70", "b60", "b50", "b580", "b570"):
            with self.subTest(key=key):
                p = gpu_profiles.GPU_PROFILES[key]
                self.assertTrue(p.is_supported_arc)
                self.assertTrue(p.is_arc_b_series)
                self.assertTrue(gpu_profiles.is_supported_arc(p))
                self.assertTrue(gpu_profiles.is_supported_arc(key))
                self.assertTrue(gpu_profiles.is_arc_b_series(key))
                info = gpu(0, key)
                self.assertEqual(info.is_b70, key == "b70")
                self.assertTrue(info.is_supported_arc)
                self.assertTrue(info.is_arc_b_series)
        for key in ("a770", "lnl", "arl_h", "arl", "max1100", "max1550"):
            with self.subTest(key=key):
                p = gpu_profiles.GPU_PROFILES[key]
                self.assertFalse(p.is_supported_arc)
                self.assertFalse(gpu_profiles.is_supported_arc(p))
        self.assertFalse(gpu_profiles.is_supported_arc(gpu_profiles.UNKNOWN))
        self.assertFalse(gpu_profiles.is_supported_arc(None))

    def test_doctor_and_telemetry_report_arc_support(self):
        with mock.patch.object(hardware, "detect_intel_gpus", return_value=[gpu(0, "b50"), gpu(1, "b60", busy=True)]), \
                mock.patch.object(hardware, "_read_meminfo_gib",
                                  return_value={"MemTotal": 64.0, "MemAvailable": 40.0}):
            rep = hardware.run_doctor()
            data = hardware.report_to_dict(rep)
        self.assertEqual(rep.b70_count, 0)
        self.assertEqual(rep.supported_arc_count, 2)
        self.assertEqual(rep.free_supported_arc_cards, [0])
        self.assertTrue(all(g["is_supported_arc"] for g in data["gpus"]))
        self.assertEqual(data["supported_arc_count"], 2)
        self.assertEqual(data["free_supported_arc_cards"], [0])
        self.assertTrue(any("bmg_g21" in w for w in rep.warnings))

    def test_auto_selection_for_arc_b_series_and_mixed_cards(self):
        seen: list[list[int]] = []

        class StubAdapter:
            name = "b70-universal"

            def plan(self, entry, opts, free_cards):
                seen.append(list(free_cards))
                return planner.LaunchPlan(
                    model_id=entry.id, model_path=entry.local_path, backend="b70-universal", tier=1,
                    effective_quality="lossless", requested_quality="lossless", fidelity_badge="",
                    quality_warning=None, profile="single", cards=list(free_cards), topology_label="",
                    ctx=opts.ctx or 8192, concurrency=1, host="127.0.0.1", port=0, command=[], env={}, cwd="",
                )

        entry = dummy_entry(self._tmp())
        cases = [
            ("1xb50", [gpu(0, "b50")], [0]),
            ("2xb50", [gpu(0, "b50"), gpu(1, "b50")], [0, 1]),
            ("1xb60", [gpu(0, "b60")], [0]),
            ("2xb60", [gpu(0, "b60"), gpu(1, "b60")], [0, 1]),
            ("4xb60", [gpu(i, "b60") for i in range(4)], [0, 1, 2, 3]),
            ("1xb580", [gpu(0, "b580")], [0]),
            ("4xb70", [gpu(i, "b70") for i in range(4)], [0, 1, 2, 3]),
            ("b70+b50", [gpu(0, "b70"), gpu(1, "b50")], [0, 1]),
            ("b50+a770", [gpu(0, "b50"), gpu(1, "a770")], [0]),
            ("busy-b50-free-b60", [gpu(0, "b50", busy=True), gpu(1, "b60")], [1]),
        ]
        for name, devices, expected in cases:
            with self.subTest(name=name):
                seen.clear()
                with mock.patch.object(planner, "detect_intel_gpus", return_value=devices), \
                        mock.patch.object(planner, "_select_adapter", return_value=StubAdapter()), \
                        mock.patch.object(planner, "serving_flags", return_value=[]):
                    plan = planner.build_launch_plan(entry, planner.LaunchOptions(), free_cards=None)
                self.assertEqual(seen, [expected])
                self.assertEqual(plan.cards, expected)

    def _tmp(self) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        return Path(td.name)

    def test_non_b70_planning_and_asymmetric_budget_reporting(self):
        b50s = [gpu(0, "b50"), gpu(1, "b50")]
        entry = next(e for e in catalog.built_in_catalog() if e.id == "muse-glimmer-1.5-30b")
        with mock.patch.object(planner, "detect_intel_gpus", return_value=b50s), \
                mock.patch.object(planner, "read_mem_gib", return_value=(64.0, 40.0)):
            info = planner.estimate_model_info(entry, planner.LaunchOptions(cards=[0, 1], ctx=4096))
        self.assertEqual(info["rank_count"], 2)
        self.assertEqual(info["gpu_profile"], "b50")
        self.assertEqual(info["build_target"], "intel_gpu_bmg_g21")
        self.assertAlmostEqual(info["safe_budget_per_rank_gib"], 14.0)
        self.assertEqual(info["selected_gpu_safe_budgets_gib"], [14.0, 14.0])
        self.assertEqual(info["fit_status"], "fits")
        self.assertTrue(any("BMG-G21" in w or "bmg_g21" in w for w in info["warnings"]))

        # 1x B580 reports its own profile and safe budget (not B70's).
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[gpu(0, "b580")]), \
                mock.patch.object(planner, "read_mem_gib", return_value=(64.0, 40.0)):
            b580_info = planner.estimate_model_info(entry, planner.LaunchOptions(cards=[0], ctx=4096))
        self.assertEqual(b580_info["gpu_profile"], "b580")
        self.assertEqual(b580_info["capacity_per_rank_gib"], 12)
        self.assertAlmostEqual(b580_info["safe_budget_per_rank_gib"], 10.5)

        # 1x B60 (24 GiB, 21 GiB safe budget) fits Muse with full headroom -> fits, not tight.
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[gpu(0, "b60")]), \
                mock.patch.object(planner, "read_mem_gib", return_value=(64.0, 40.0)):
            b60_info = planner.estimate_model_info(entry, planner.LaunchOptions(cards=[0], ctx=4096))
        self.assertEqual(b60_info["gpu_profile"], "b60")
        self.assertEqual(b60_info["build_target"], "intel_gpu_bmg_g21")
        self.assertEqual(b60_info["fit_status"], "fits")
        self.assertTrue(b60_info["fits_vram"])

        # Asymmetric B70 + B50: smallest rank (B50, 14 GiB safe) governs and per-card budgets are explicit.
        asym = [gpu(0, "b70"), gpu(1, "b50")]
        with mock.patch.object(planner, "detect_intel_gpus", return_value=asym), \
                mock.patch.object(planner, "read_mem_gib", return_value=(64.0, 40.0)):
            mixed = planner.estimate_model_info(entry, planner.LaunchOptions(cards=[0, 1], ctx=2048))
        self.assertAlmostEqual(mixed["safe_budget_per_rank_gib"], 14.0)
        self.assertEqual(mixed["selected_gpu_safe_budgets_gib"], [28.0, 14.0])
        self.assertEqual(mixed["selected_gpu_hard_budgets_gib"], [31.5, 15.5])
        self.assertTrue(any("Asymmetric GPU budgets" in w for w in mixed["warnings"]))
        self.assertTrue(any("Intel Arc Pro B50" in w for w in mixed["warnings"]))


class HardReserveFitTests(unittest.TestCase):
    def test_b50_16gib_15gib_models_report_tight_not_impossible(self):
        self.assertAlmostEqual(gpu_profiles.GPU_PROFILES["b50"].safe_vram_gib(), 14.0)
        self.assertAlmostEqual(gpu_profiles.GPU_PROFILES["b50"].hard_vram_gib(), 15.5)
        catalog_entries = {e.id: e for e in catalog.built_in_catalog()}
        b50s = [gpu(0, "b50")]
        for model_id in ("muse-glimmer-1.5-30b", "inkling-2-mini"):
            for ctx in (2048, 4096):
                with self.subTest(model=model_id, ctx=ctx):
                    with mock.patch.object(planner, "detect_intel_gpus", return_value=b50s), \
                            mock.patch.object(planner, "read_mem_gib", return_value=(64.0, 40.0)):
                        info = planner.estimate_model_info(
                            catalog_entries[model_id], planner.LaunchOptions(cards=[0], ctx=ctx)
                        )
                    self.assertEqual(info["fit_status"], "tight")
                    self.assertTrue(info["fits_hard_vram"])
                    self.assertFalse(info["fits_vram"])
                    self.assertEqual(info["hard_vram_reserve_gib"], 0.5)
                    self.assertGreater(info["hard_headroom_per_rank_gib"], 0)
                    self.assertTrue(any("512 MiB" in w and "Tight fit" in w for w in info["warnings"]))
                    self.assertFalse(any("No supported card count covers" in w for w in info["warnings"]))

        # B580 12 GiB physical budget (11.5 GiB hard) cannot hold a ~15 GiB model: exceeds.
        with mock.patch.object(planner, "detect_intel_gpus", return_value=[gpu(0, "b580")]), \
                mock.patch.object(planner, "read_mem_gib", return_value=(64.0, 40.0)):
            too_big = planner.estimate_model_info(
                catalog_entries["muse-glimmer-1.5-30b"], planner.LaunchOptions(cards=[0], ctx=2048)
            )
        self.assertEqual(too_big["fit_status"], "exceeds")
        self.assertFalse(too_big["fits_hard_vram"])


class DeepSeekBudgetAndRamWarningTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.tree = test_b70._make_dsv41_tree(self.root / "models")
        self.eng = self.root / "arcane"
        for sub in ("bin", "serve", "scripts"):
            (self.eng / sub).mkdir(parents=True)
        (self.eng / "bin" / "b70_engine").write_bytes(test_b70._DSV41_ENGINE)
        (self.eng / "bin" / "tokhelper").write_bytes(b"")
        (self.eng / "scripts" / "on-card.sh").write_text("", encoding="utf-8")
        (self.eng / "serve" / "universal_server.py").write_text(
            test_b70._DSV41_STUB_SERVER, encoding="utf-8"
        )
        self.entry = catalog.resolve_model(str(self.tree["main"]))
        for p in (mock.patch.object(planner, "find_installed_universal_engine", return_value=self.eng),
                  mock.patch.object(catalog, "get_model_search_dirs", return_value=[])):
            p.start()
            self.addCleanup(p.stop)

    def plan(self, devices, mem_total=128.0, **kwargs):
        opts = planner.LaunchOptions(moe_host_gb="auto", **kwargs)
        with mock.patch.object(planner, "detect_intel_gpus", return_value=devices), \
                mock.patch.object(planner, "read_mem_gib", return_value=(mem_total, max(1.0, mem_total / 3))):
            return planner.build_launch_plan(self.entry, opts, free_cards=None)

    def test_dsv41_stream_budget_uses_selected_gpu_profiles(self):
        entry = catalog.ModelEntry(
            id=DS1214_ID, name="DeepSeek-V4.1-Flash-1214", tier=1, engine="b70-universal",
            architecture="deepseek41", aliases=[], summary="", files=[],
            local_path="/tmp/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf",
        )
        opts = planner.LaunchOptions()
        gib = 1024**3
        b60s = [gpu(i, "b60") for i in range(6)]
        b70s = [gpu(i, "b70") for i in range(6)]
        with mock.patch.dict(os.environ, {"B70_DSV41_TIER0_MAX_MIB": ""}, clear=False):
            # 6 x B60 safe budget = 126 GiB; 6 x B70 = 168 GiB. 150 GiB weights cross only the B60 budget.
            with mock.patch.object(planner, "detect_intel_gpus", return_value=b60s):
                self.assertTrue(planner._dsv41_may_stream_1214(entry, opts, 6, 150 * gib, cards=list(range(6))))
                self.assertEqual(planner._selected_rank_safe_budgets_gib(6, list(range(6))), [21.0] * 6)
            with mock.patch.object(planner, "detect_intel_gpus", return_value=b70s):
                self.assertFalse(planner._dsv41_may_stream_1214(entry, opts, 6, 150 * gib, cards=list(range(6))))
            # Asymmetric selection: card order maps to the actual card capacities.
            mixed = [gpu(0, "b50"), gpu(1, "b70")]
            with mock.patch.object(planner, "detect_intel_gpus", return_value=mixed):
                self.assertEqual(planner._selected_rank_safe_budgets_gib(2, [1, 0]), [28.0, 14.0])

    def test_memtotal_warning_on_4xb70_4xb60_2xb70_and_moe_host_auto(self):
        for label, devices, opts_kw in (
            ("4x B70", [gpu(i, "b70") for i in range(4)], {"gpus": 4}),
            ("4x B60", [gpu(i, "b60") for i in range(4)], {"gpus": 4}),
            ("2x B70", [gpu(i, "b70") for i in range(2)], {"gpus": 2}),
            ("explicit 4x B60 cards", [gpu(i, "b60") for i in range(6)], {"cards": [0, 1, 2, 3]}),
        ):
            with self.subTest(topology=label):
                plan = self.plan(devices, mem_total=15.5, **opts_kw)
                self.assertEqual(len(plan.cards), opts_kw.get("gpus") or len(opts_kw["cards"]))
                warn = plan.quality_warning or ""
                self.assertIn("MemTotal=15.5 GiB", warn)
                self.assertIn("--moe-host-gb auto", warn)
                self.assertIn("<= 2 GiB", warn)
                self.assertIn("bounce buffers", warn)
                self.assertIn("0 GiB", warn)
                self.assertIn("16 GiB", warn)
                self.assertIn("--moe-host-gb", plan.command)
                self.assertEqual(plan.command[plan.command.index("--moe-host-gb") + 1], "auto")
                self.assertIn("moe-host-gb", plan.quality_warning)
                if label == "4x B60":
                    self.assertEqual(plan.cards, [0, 1, 2, 3])

    def test_no_memtotal_warning_above_24gib_or_on_ep6(self):
        for mem_total, n in ((64.0, 4), (25.0, 2), (16.0, 6)):
            with self.subTest(mem_total=mem_total, n=n):
                devices = [gpu(i, "b60") for i in range(max(6, n))]
                plan = self.plan(devices, mem_total=mem_total, gpus=n)
                warn = plan.quality_warning or ""
                self.assertNotIn("Low host RAM for DeepSeek-V4.1", warn)
                self.assertEqual("--moe-host-gb" in warn, n < 6)

    def test_b60_only_auto_selection_reaches_deepseek_cards(self):
        devices = [gpu(i, "b60") for i in range(4)]
        with mock.patch.object(planner, "read_mem_gib", return_value=(64.0, 48.0)):
            plan = self.plan(devices, mem_total=64.0, gpus=4)
        self.assertEqual(plan.cards, [0, 1, 2, 3])


class ModelProfilesTests(unittest.TestCase):
    def test_additions_and_gemma_tp_sizes(self):
        by_id = {m.model_id: m for m in gpu_profiles.MODEL_PROFILES}
        self.assertEqual(len(by_id), len(gpu_profiles.MODEL_PROFILES))
        for mid in ("muse-glimmer-1.5-30b", "qwen4-35b-a3b-gsq-rco-iq3-s", "qwen4-35b-a3b-xebit4",
                    "qwen3.8-27b-q4km", "gemma-4-e4b", "lfm3-1.7b"):
            self.assertIn(mid, by_id)
        self.assertEqual((by_id["gemma-4-26b-a4b"].tp2_gib, by_id["gemma-4-26b-a4b"].tp4_gib), (16, 9))
        self.assertEqual((by_id["gemma-4-12b"].tp2_gib, by_id["gemma-4-12b"].tp4_gib), (8, 5))
        entries = {e.id: e for e in catalog.built_in_catalog()}
        for mid, m in by_id.items():
            with self.subTest(model=mid):
                e = entries[mid]
                main = next(f for f in e.files if f.role == "main")
                self.assertIn(m.quant, main.filename)
                # gemma4_graph.hpp rejects TP for Gemma-4 E4B (single-card only).
                tp = (mid != "gemma-4-e4b"
                      and (e.engine == "inkling2" or e.architecture in catalog.B70_UNIVERSAL_TP_ARCHS))
                self.assertEqual(m.tp2_gib is not None, tp)
                self.assertEqual(m.tp4_gib is not None, tp)
                self.assertIn(m, gpu_profiles.recommend_models([m.single_gib]))


class MakeReleaseGpuTargetTests(unittest.TestCase):
    def run_script(self, *args: str, check: bool = False):
        return subprocess.run(
            ["bash", str(MAKE_RELEASE), *args], capture_output=True, text=True,
            timeout=30, check=check,
        )

    def test_bash_syntax_and_gpu_target_rejection(self):
        subprocess.run(["bash", "-n", str(MAKE_RELEASE)], check=True, timeout=10)
        for bad in ("bogus", "bmg_g32", "B70", "../bmg_g21"):
            with self.subTest(bad=bad):
                res = self.run_script("--gpu-target", bad)
                self.assertEqual(res.returncode, 2, res.stderr)
                self.assertIn("unsupported --gpu-target", res.stderr)
                self.assertIn("Usage:", res.stderr)
                self.assertIn("bmg_g21", res.stderr)
        for extra in (["--gpu-target"], ["--gpu-target", ""], ["--gpu-target="]):
            with self.subTest(extra=extra):
                res = self.run_script(*extra)
                self.assertEqual(res.returncode, 2, res.stderr)

    def test_valid_gpu_targets_parse_past_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_engine = str(Path(tmp) / "does-not-exist-engine")
            for target in ("bmg_g31", "bmg_g21", "xe2_fat", "spir64"):
                with self.subTest(target=target):
                    res = self.run_script("--gpu-target", target, "--engine-bin", missing_engine)
                    self.assertEqual(res.returncode, 1, res.stderr)
                    self.assertIn("ERROR: missing", res.stderr)
                    self.assertNotIn("unsupported --gpu-target", res.stderr)
            res = self.run_script("--gpu-target=bmg_g21", "--engine-bin", missing_engine)
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertIn("ERROR: missing", res.stderr)
            # Default remains bmg_g31 (no error mentioning bmg_g31; fails only on missing binary).
            res = self.run_script("--engine-bin", missing_engine)
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertIn("ERROR: missing", res.stderr)

    def test_offline_tarball_uses_gpu_target_in_name_manifest_readme_notice(self):
        harness = (
            'cp() {\n'
            '  if [[ $1 == -L && $2 == /opt/intel/oneapi/* ]]; then\n'
            '    : > "$3"\n'
            '  else\n'
            '    command cp "$@"\n'
            '  fi\n'
            '}\n'
            'export PATH="$(dirname "$0"):$PATH"\n'
            'source "$0"\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "scripts/make-release.sh"
            script.parent.mkdir(parents=True)
            script.write_bytes(MAKE_RELEASE.read_bytes())
            (root / "scripts" / "ldd").symlink_to("/bin/true")
            (root / "serve").mkdir()
            for rel in ("serve/universal_server.py",):
                (root / rel).write_bytes((REPO / "arcane" / rel).read_bytes())
            engine = root / "b70_engine"
            engine.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            engine.chmod(0o755)

            for label, extra, target_flag, sycl_target in (
                ("default", [], "bmg_g31", "intel_gpu_bmg_g31"),
                ("g21", ["--gpu-target", "bmg_g21"], "bmg_g21", "intel_gpu_bmg_g21"),
            ):
                with self.subTest(case=label):
                    out = root / f"out-{label}"
                    subprocess.run(
                        ["bash", "-c", harness, str(script), "--engine-bin", str(engine),
                         "--out-dir", str(out), *extra],
                        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True, timeout=60,
                    )
                    archives = list(out.glob("*.tar.gz"))
                    self.assertEqual(len(archives), 1)
                    archive = archives[0]
                    self.assertIn(f"-{target_flag}-ubuntu2404-", archive.name)
                    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                    self.assertEqual(manifest["gpu_target"], sycl_target)
                    self.assertEqual(manifest["gpu_target_name"], target_flag)
                    with tarfile.open(archive) as tf:
                        names = [n for n in tf.getnames() if n.endswith("/README.md")]
                        self.assertEqual(len(names), 1)
                        prefix = names[0].rsplit("/", 1)[0]
                        readme = tf.extractfile(f"{prefix}/README.md").read().decode("utf-8")
                        notice = tf.extractfile(
                            f"{prefix}/lib/INTEL-RUNTIME-NOTICE.txt"
                        ).read().decode("utf-8")
                    self.assertIn(sycl_target, readme)
                    self.assertIn(f"gpu_target={target_flag}", readme)
                    self.assertIn(f"target {target_flag}", notice)
                    if target_flag == "bmg_g21":
                        self.assertIn("BMG-G21", readme)
                        self.assertIn("BMG-G21", notice)
                        self.assertNotIn("Arc Pro B70 execution", notice)
                    else:
                        self.assertIn("B70", readme)


if __name__ == "__main__":
    unittest.main()
