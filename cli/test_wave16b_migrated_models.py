"""CLI routing and tensor-parallel launch plans for migrated GGUF models."""
from pathlib import Path
import struct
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
                spec, = [f for f in entry.files if f.role == "main"]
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
            (root / "bin").mkdir()
            (root / "bin/b70_engine").write_bytes(b"\x7fELF Architectures: deepseek2, glm4moelite")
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
            (root / "bin").mkdir()
            (root / "bin/b70_engine").write_bytes(b"\x7fELF Architectures: lfm2, lfm2moe")
            (root / "serve" / "universal_server.py").write_text('LFM_NATIVE_ARCHS = ("lfm2", "lfm2moe")\n')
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

    def test_lfm2moe_explicit_opt_in_dspark_draft_and_guards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "serve").mkdir()
            (root / "bin").mkdir()
            (root / "bin/b70_engine").write_bytes(b"\x7fELF Architectures: lfm2, lfm2moe, lfm3\0B70_LFM3_DSPARK_DRAFT")
            (root / "serve" / "universal_server.py").write_text(
                'LFM_NATIVE_ARCHS = ("lfm3", "lfm2", "lfm2moe")\n'
                'DRAFT_ARCHS = ("lfm2moe",)\n'
                'ap.add_argument("--draft")\n'
                'ap.add_argument("--spec")\n'
                'ap.add_argument("--mode")\n'
            )
            model = _make_synthetic_gguf(root / "LFM2.5-24B-A2B-Q8_0.gguf", "lfm2moe", "LFM2.5-24B-A2B", expert_count=64)
            dense = _make_synthetic_gguf(root / "LFM2.5-1.2B.gguf", "lfm2", "LFM2.5-1.2B", expert_count=0)
            drafter = root / "LFM2.5-24B-A2B-DSpark-F16.gguf"
            drafter.write_bytes(b"GGUF" + b"\x00" * 64)
            entry = catalog.resolve_model(str(model))
            dense_entry = catalog.resolve_model(str(dense))

            with mock.patch.object(planner, "find_installed_universal_engine", return_value=root):
                # Never auto-enable DSpark on lfm2moe even when a DSpark GGUF sits right beside the model.
                plain = planner.build_launch_plan(entry, planner.LaunchOptions(gpus=1), free_cards=[0, 1])
                self.assertNotIn("--draft", plain.command)
                self.assertNotIn("--spec", plain.command)

                # Explicit opt-in --draft (default engine k=7) and explicit --draft + --spec 5 succeed on 1 slot.
                opt_default = planner.build_launch_plan(
                    entry, planner.LaunchOptions(gpus=1, draft=str(drafter)), free_cards=[0, 1]
                )
                self.assertEqual(opt_default.command[opt_default.command.index("--draft") + 1], str(drafter.resolve()))
                self.assertNotIn("--spec", opt_default.command)
                self.assertIn("DSpark", opt_default.fidelity_badge)

                opt_k5 = planner.build_launch_plan(
                    entry, planner.LaunchOptions(gpus=1, draft=str(drafter), spec=5), free_cards=[0, 1]
                )
                self.assertEqual(opt_k5.command[opt_k5.command.index("--draft") + 1], str(drafter.resolve()))
                self.assertEqual(opt_k5.command[opt_k5.command.index("--spec") + 1], "5")
                self.assertIn("DSpark k=5", opt_k5.fidelity_badge)

                # Multi-replica (1 card / 1 slot per replica) also forwards --draft & --spec cleanly.
                opt_rep = planner.build_launch_plan(
                    entry, planner.LaunchOptions(replicas=2, draft=str(drafter), spec=5), free_cards=[0, 1]
                )
                self.assertEqual(opt_rep.cards, [0, 1])
                self.assertIn("--draft", opt_rep.command)
                self.assertEqual(opt_rep.command[opt_rep.command.index("--spec") + 1], "5")

                # Guards: --slots > 1, --spec without --draft, out-of-range --spec, --mtp > 0, --lookup, --vision, dense lfm2.
                with self.assertRaisesRegex(ValueError, r"--slots 1.*--replicas"):
                    planner.build_launch_plan(
                        entry, planner.LaunchOptions(gpus=1, slots=4, draft=str(drafter), spec=5), free_cards=[0]
                    )
                with self.assertRaisesRegex(ValueError, "--spec requires --draft"):
                    planner.build_launch_plan(entry, planner.LaunchOptions(gpus=1, spec=5), free_cards=[0])
                for bad_spec in (0, 8):
                    with self.subTest(bad_spec=bad_spec), self.assertRaisesRegex(ValueError, r"1\.\.7"):
                        planner.build_launch_plan(
                            entry, planner.LaunchOptions(gpus=1, draft=str(drafter), spec=bad_spec), free_cards=[0]
                        )
                with self.assertRaisesRegex(ValueError, "no MTP head"):
                    planner.build_launch_plan(
                        entry, planner.LaunchOptions(gpus=1, draft=str(drafter), mtp=2), free_cards=[0]
                    )
                with self.assertRaisesRegex(ValueError, "--lookup"):
                    planner.build_launch_plan(
                        entry, planner.LaunchOptions(gpus=1, draft=str(drafter), lookup=4), free_cards=[0]
                    )
                with self.assertRaisesRegex(ValueError, "--vision"):
                    planner.build_launch_plan(
                        entry, planner.LaunchOptions(gpus=1, draft=str(drafter), use_vision=True), free_cards=[0]
                    )
                with self.assertRaisesRegex(ValueError, "got arch='lfm2'"):
                    planner.build_launch_plan(
                        dense_entry, planner.LaunchOptions(gpus=1, draft=str(drafter)), free_cards=[0]
                    )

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

    def test_planner_autowires_arcane_tokenizer_sidecar_when_present(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bin").mkdir()
            (root / "serve").mkdir()
            (root / "bin" / "b70_engine").write_bytes(b"\x7fELF Architectures: lfm2")
            (root / "bin" / "b70_engine").chmod(0o755)
            sidecar = root / "bin" / "arcane_tokenizer"
            sidecar.write_bytes(b"#!/bin/sh\n")
            sidecar.chmod(0o755)
            (root / "serve" / "universal_server.py").write_text(
                "import argparse\nap = argparse.ArgumentParser()\n"
                "LFM_NATIVE_ARCHS = ('lfm2',)\n"
                "ap.add_argument('--native-tokenizer-helper')\n"
                "ap.add_argument('--mode')\n"
            )
            model = _make_synthetic_gguf(root / "lfm2.gguf", "lfm2", "lfm2")
            entry = catalog.resolve_model(str(model))
            with mock.patch.object(planner, "find_installed_universal_engine", return_value=root):
                plan = planner.build_launch_plan(entry, planner.LaunchOptions(gpus=1), free_cards=[0])
                self.assertIn("--native-tokenizer-helper", plan.command)
                idx = plan.command.index("--native-tokenizer-helper")
                self.assertEqual(plan.command[idx + 1], str(sidecar))
                # Missing executable bit or missing sidecar omits the flag cleanly
                sidecar.chmod(0o644)
                plan_noexec = planner.build_launch_plan(entry, planner.LaunchOptions(gpus=1), free_cards=[0])
                self.assertNotIn("--native-tokenizer-helper", plan_noexec.command)


def _write_qwen35_gguf(path: Path, arch: str, *, nextn: int | None, blocks: int = 41,
                       tensors: tuple[str, ...] = (), experts: int = 256) -> Path:
    """Header-only GGUF (no tensor data) with an optional <arch>.nextn_predict_layers key and named tensor infos."""
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, pack_str(arch)),
        ("general.name", 8, pack_str("Ornith-1.5-35B-A3B")),
        ("general.file_type", 4, struct.pack("<I", 15)),
        (f"{arch}.context_length", 4, struct.pack("<I", 262144)),
        (f"{arch}.block_count", 4, struct.pack("<I", blocks)),
    ]
    if experts:
        kvs.append((f"{arch}.expert_count", 4, struct.pack("<I", experts)))
    if nextn is not None:
        kvs.append((f"{arch}.nextn_predict_layers", 4, struct.pack("<I", nextn)))
    with path.open("wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for key, vtype, value in kvs:
            f.write(pack_str(key) + struct.pack("<I", vtype) + value)
        for name in tensors:
            f.write(pack_str(name) + struct.pack("<I", 2) + struct.pack("<QQ", 2048, 512) + struct.pack("<IQ", 0, 0))
    return path


class Wave16dOrnithEmbeddedMtpTests(unittest.TestCase):
    """Wave-16D: Ornith-1.5 (qwen35moe, embedded blk.40 nextn MTP) plans --mtp 2 by default on one-sequence launches."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        (self.root / "serve").mkdir()
        (self.root / "serve" / "universal_server.py").write_text('ap.add_argument("--draft")\n')
        patcher = mock.patch.object(planner, "find_installed_universal_engine", return_value=self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self._engine_binary(b"\x7fELF embedded-nextn")
        self.ornith = _write_qwen35_gguf(self.root / "Ornith-1.5-35B-Q4_K_M.gguf", "qwen35moe", nextn=1)

    @staticmethod
    def mtp_of(plan):
        return plan.command[plan.command.index("--mtp") + 1] if "--mtp" in plan.command else None

    def plan_cli(self, *argv, path=None):
        from b70_cli import main as cli_main
        args = cli_main.build_parser().parse_args([argv[0], str(path or self.ornith), *argv[1:]])
        entry = catalog.resolve_model(str(path or self.ornith))
        return planner.build_launch_plan(entry, cli_main._opts_from_args(args, port=8123), free_cards=[0, 1, 2, 3])

    def test_ornith_header_detection(self):
        entry = catalog.resolve_model(str(self.ornith))
        self.assertEqual((entry.engine, entry.architecture), ("b70-universal", "qwen35moe"))
        self.assertEqual(catalog.embedded_mtp_layers(entry), 1)
        plain = _write_qwen35_gguf(self.root / "plain.gguf", "qwen35moe", nextn=0, blocks=40)
        self.assertEqual(catalog.embedded_mtp_layers(catalog.resolve_model(str(plain))), 0)

    def test_run_and_serve_default_to_mtp_2_on_one_slot(self):
        for command in ("run", "serve"):
            for gpus in ("1", "2", "4"):
                with self.subTest(command=command, gpus=gpus):
                    plan = self.plan_cli(command, "--gpus", gpus)
                    self.assertEqual(plan.backend, "b70-universal")
                    self.assertEqual(self.mtp_of(plan), str(catalog.QWEN35_EMBEDDED_MTP_DEFAULT))
                    self.assertEqual(self.mtp_of(plan), "2")
                    self.assertNotIn("--draft", plan.command)
                    self.assertNotIn("--slots", plan.command)
                    self.assertEqual(plan.command[plan.command.index("--kv") + 1], "f16")

    def test_explicit_mtp_wins(self):
        for command in ("run", "serve"):
            for depth in ("0", "1", "4"):
                with self.subTest(command=command, mtp=depth):
                    self.assertEqual(self.mtp_of(self.plan_cli(command, "--mtp", depth)), depth)

    def test_no_default_without_embedded_block_or_on_opt_outs(self):
        no_mtp = _write_qwen35_gguf(self.root / "no-mtp.gguf", "qwen35moe", nextn=0, blocks=40)
        with self.subTest("nextn_predict_layers=0"):
            self.assertIsNone(self.mtp_of(self.plan_cli("run", path=no_mtp)))
        with self.subTest("--no-drafter"):
            self.assertIsNone(self.mtp_of(self.plan_cli("run", "--no-drafter")))
        with self.subTest("--draft"):
            draft = self.root / "mtp-qwen.gguf"
            draft.touch()
            plan = self.plan_cli("serve", "--draft", str(draft))
            self.assertIsNone(self.mtp_of(plan))
            self.assertEqual(plan.command[plan.command.index("--draft") + 1], str(draft))
        with self.subTest("wide slots"):
            plan = self.plan_cli("serve", "--slots", "4")
            self.assertIsNone(self.mtp_of(plan))
            self.assertEqual(plan.command[plan.command.index("--slots") + 1], "4")

    def test_41_block_file_without_nextn_key(self):
        # Mirrors gguf.hpp: blk.40 carries nextn.eh_proj but no attn_norm -> one embedded MTP layer.
        embedded = _write_qwen35_gguf(self.root / "ornith-nokey.gguf", "qwen35moe", nextn=None,
                                      tensors=("blk.39.attn_norm.weight", "blk.40.nextn.eh_proj.weight"))
        trunk = _write_qwen35_gguf(self.root / "trunk41.gguf", "qwen35moe", nextn=None,
                                   tensors=("blk.40.attn_norm.weight", "blk.40.nextn.eh_proj.weight"))
        self.assertEqual(catalog.embedded_mtp_layers(catalog.resolve_model(str(embedded))), 1)
        self.assertEqual(self.mtp_of(self.plan_cli("run", path=embedded)), "2")
        self.assertEqual(catalog.embedded_mtp_layers(catalog.resolve_model(str(trunk))), 0)
        self.assertIsNone(self.mtp_of(self.plan_cli("run", path=trunk)))

    def test_dense_qwen35_with_embedded_nextn(self):
        dense = _write_qwen35_gguf(self.root / "dense.gguf", "qwen35", nextn=1, blocks=65, experts=0)
        self.assertEqual(self.mtp_of(self.plan_cli("run", path=dense)), "2")

    def _engine_binary(self, contents):
        engine = self.root / "bin" / "b70_engine"
        engine.parent.mkdir(exist_ok=True)
        engine.write_bytes(contents)
        return engine

    def test_ineligible_plans_never_read_engine_bytes(self):
        engine = self._engine_binary(b"\x7fELF Architectures: lfm2\0embedded-nextn")
        (self.root / "serve/universal_server.py").write_text('LFM_NATIVE_ARCHS = ("lfm2",)\nap.add_argument("--draft")\n')
        plain = _write_qwen35_gguf(self.root / "plain-read.gguf", "qwen35moe", nextn=0, blocks=40)
        lfm = self.root / "lfm-read.gguf"
        _make_synthetic_gguf(lfm, "lfm2", "lfm2")
        draft = self.root / "draft-read.gguf"
        draft.touch()
        orig_open = Path.open

        def no_engine_open(path, *args, **kwargs):
            if path == engine:
                self.fail("a plan that cannot auto-enable MTP read the engine binary")
            return orig_open(path, *args, **kwargs)

        with mock.patch.object(Path, "open", no_engine_open):
            for path, args, depth in (
                (None, ("run", "--mtp", "0"), "0"),
                (None, ("run", "--no-drafter"), None),
                (None, ("serve", "--slots", "4"), None),
                (None, ("serve", "--draft", str(draft)), None),
                (plain, ("run",), None),
                (lfm, ("run",), None),
            ):
                with self.subTest(path=path, argv=args):
                    self.assertEqual(self.mtp_of(self.plan_cli(*args, path=path)), depth)

    def test_engine_marker_search_is_bounded_and_crosses_chunks(self):
        chunk_bytes = 1024 * 1024
        engine = self._engine_binary(b"x" * (chunk_bytes - 4) + b"embedded-nextn" + b"x" * (3 * chunk_bytes))
        reads = []
        orig_open = Path.open

        def instrument_open(path, *args, **kwargs):
            if path != engine:
                return orig_open(path, *args, **kwargs)
            handle = orig_open(path, *args, **kwargs)
            real_read = handle.read

            def bounded_read(size=-1):
                self.assertGreater(size, 0)
                self.assertLessEqual(size, chunk_bytes)
                reads.append(size)
                return real_read(size)

            handle.read = bounded_read
            return handle

        with mock.patch.object(Path, "open", instrument_open):
            self.assertEqual(self.mtp_of(self.plan_cli("run")), "2")
        self.assertEqual(len(reads), 2)

    def test_nonempty_engine_without_marker_keeps_plain_decode(self):
        self._engine_binary(b"x" * (1024 * 1024) + b"embedded-next")
        self.assertIsNone(self.mtp_of(self.plan_cli("run")))
