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
