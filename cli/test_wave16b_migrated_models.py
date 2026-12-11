"""CLI routing and tensor-parallel launch plans for migrated GGUF models."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from b70_cli import catalog, planner
from test_b70 import _make_synthetic_gguf


class MigratedModelTests(unittest.TestCase):
    def test_curated_downloads(self):
        entries = {entry.id: entry for entry in catalog.built_in_catalog()}
        for model_id, arch, repo, filename, size_gb in (
            ("glm-4.7-flash-ud-q4-k-xl", "deepseek2", "unsloth/GLM-4.7-Flash-GGUF",
             "GLM-4.7-Flash-UD-Q4_K_XL.gguf", 17.5),
            ("deepseek-coder-v2-lite-q4-k-m", "deepseek2", "bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF",
             "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf", 10.4),
            ("ornith-1.5-35b-a3b-q4-k-m", "qwen35moe", "ornith-ai/Ornith-1.5-35B-A3B-GGUF",
             "Ornith-1.5-35B-Q4_K_M.gguf", 21.7),
        ):
            with self.subTest(model=model_id):
                entry = entries[model_id]
                self.assertEqual((entry.tier, entry.engine, entry.architecture), (1, "b70-universal", arch))
                self.assertEqual(entry.hf_repo, repo)
                spec, = entry.files
                self.assertEqual((spec.filename, spec.hf_repo, spec.role), (filename, repo, "main"))
                self.assertEqual(round(entry.size_bytes / 1e9, 1), size_gb)

    def test_moe_discovery_and_direct_path_routing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            native = ("qwen35moe", "deepseek2", "glm4moelite", "qwen4exp", "gemma4", "qwen3moe")
            for arch in (*native, "mixtral", "llama"):
                _make_synthetic_gguf(root / f"local-{arch}.gguf", arch, arch, expert_count=256)
            with mock.patch.object(catalog, "get_model_search_dirs", return_value=[root]):
                entries = {e.id: e for e in catalog.discover_models()}
            for arch in (*native, "mixtral", "llama"):
                with self.subTest(arch=arch):
                    model_id = f"local-{arch}"
                    path = root / f"{model_id}.gguf"
                    expected = (1, "b70-universal") if arch in native else (2, "llama-server")
                    for entry in (entries[model_id], catalog.resolve_model(str(path))):
                        self.assertEqual((entry.tier, entry.engine), expected)
                        self.assertEqual(entry.architecture, arch)

    def test_migrated_plans_on_one_two_and_four_cards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "serve").mkdir()
            (root / "serve" / "universal_server.py").write_text('ap.add_argument("--draft")\n')
            draft = root / "mtp-qwen.gguf"
            draft.touch()
            free_cards = [1, 2, 4, 5]
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=root):
                for arch in ("qwen35moe", "deepseek2", "glm4moelite", "qwen35"):
                    # Ornith 9B shares the existing dense qwen35 path.
                    count = 0 if arch == "qwen35" else 256
                    path = _make_synthetic_gguf(root / f"{arch}.gguf", arch, arch, expert_count=count)
                    entry = catalog.resolve_model(str(path))
                    for n in (1, 2, 4):
                        with self.subTest(arch=arch, n=n):
                            opts = planner.LaunchOptions(gpus=n, draft=str(draft) if arch == "qwen35moe" else None)
                            plan = planner.build_launch_plan(entry, opts, free_cards=free_cards)
                            selected = free_cards[:n]
                            self.assertEqual((plan.tier, plan.backend, plan.cards), (1, "b70-universal", selected))
                            self.assertEqual(plan.command[plan.command.index("--kv") + 1], "f16")
                            flag = "--cards" if n > 1 else "--card"
                            self.assertEqual(plan.command[plan.command.index(flag) + 1], ",".join(map(str, selected)))
                            if arch == "qwen35moe":
                                self.assertEqual(plan.command[plan.command.index("--draft") + 1], str(draft))


class Wave16cLfm2Tests(unittest.TestCase):
    """Wave-16C: LFM2.5 dense (lfm2) and MoE (lfm2moe) on the native LFM3 graph (one card, one slot)."""

    def test_lfm2_family_routes_native(self):
        self.assertIn("lfm2moe", catalog.B70_UNIVERSAL_MOE_ARCHS)
        self.assertTrue({"lfm2", "lfm2moe", "lfm3"} <= catalog.B70_UNIVERSAL_ARCHS)
        self.assertFalse({"lfm2", "lfm2moe", "lfm3"} & catalog.B70_UNIVERSAL_TP_ARCHS)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for arch, experts in (("lfm2", 0), ("lfm2moe", 64)):
                _make_synthetic_gguf(root / f"local-{arch}.gguf", arch, arch, expert_count=experts)
            with mock.patch.object(catalog, "get_model_search_dirs", return_value=[root]):
                entries = {e.id: e for e in catalog.discover_models()}
            for arch in ("lfm2", "lfm2moe"):
                with self.subTest(arch=arch):
                    path = root / f"local-{arch}.gguf"
                    for entry in (entries[f"local-{arch}"], catalog.resolve_model(str(path))):
                        self.assertEqual((entry.tier, entry.engine, entry.architecture), (1, "b70-universal", arch))
                        self.assertEqual(planner._select_adapter(entry).name, "b70-universal")

    def test_lfm2_plans_one_card_one_slot(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "serve").mkdir()
            (root / "serve" / "universal_server.py").write_text("# fake\n")
            free_cards = [1, 2, 4, 5]
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=root):
                for arch, experts in (("lfm2", 0), ("lfm2moe", 64)):
                    path = _make_synthetic_gguf(root / f"{arch}.gguf", arch, arch, expert_count=experts)
                    entry = catalog.resolve_model(str(path))
                    for opts in (planner.LaunchOptions(gpus=1), planner.LaunchOptions(gpus=2),
                                 planner.LaunchOptions(gpus=4), planner.LaunchOptions(profile="concurrent")):
                        with self.subTest(arch=arch, opts=opts):
                            plan = planner.build_launch_plan(entry, opts, free_cards=free_cards)
                            self.assertEqual((plan.tier, plan.backend, plan.cards), (1, "b70-universal", [1]))
                            self.assertEqual(plan.command[plan.command.index("--card") + 1], "1")
                            self.assertNotIn("--cards", plan.command)
                            self.assertNotIn("--slots", plan.command)
                            self.assertEqual(plan.concurrency, 1)
                    with self.subTest(arch=arch, replicas=2):
                        opts = planner.LaunchOptions(profile="concurrent", replicas=2)
                        plan = planner.build_launch_plan(entry, opts, free_cards=free_cards)
                        self.assertEqual((plan.cards, plan.concurrency), ([1, 2], 2))
                        self.assertNotIn("--slots", plan.command)
                    with self.subTest(arch=arch, replica_cards="1,2"), self.assertRaisesRegex(ValueError, "1 card"):
                        planner.build_launch_plan(entry, planner.LaunchOptions(profile="concurrent",
                                                                               replica_cards="1,2"),
                                                  free_cards=free_cards)

    def test_lfm_family_rejects_wide_slots_before_runtime_lookup(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for arch, experts in (("lfm3", 0), ("lfm2", 0), ("lfm2moe", 64)):
                model = _make_synthetic_gguf(root / f"{arch}.gguf", arch, arch, expert_count=experts)
                entry = catalog.resolve_model(str(model))
                for profile in ("single", "concurrent"):
                    for slots in (2, 32):
                        with (self.subTest(arch=arch, profile=profile, slots=slots),
                              mock.patch.object(planner, "find_installed_universal_engine", return_value=root) as find,
                              mock.patch.object(planner, "install_universal_release") as install):
                            opts = planner.LaunchOptions(profile=profile, gpus=1, slots=slots)
                            with self.assertRaisesRegex(ValueError, r"--slots 1.*--replicas"):
                                planner.build_launch_plan(entry, opts, free_cards=[0, 1])
                            find.assert_not_called()
                            install.assert_not_called()
