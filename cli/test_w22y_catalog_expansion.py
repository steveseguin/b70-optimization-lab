"""Wave-22Y catalog, download layout and launch tests without network or GPUs."""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b70_cli import catalog, daemon, downloader, main, planner
import test_b70
from test_b70 import _make_synthetic_gguf, _make_tensor_gguf
from test_w17x_qwen4_dflash_cli import arg, checkpoint

make_ple = test_b70.TestWave21QUnslothDsv41._make_valid_ple_gguf

XE = "qwen4-35b-a3b-xebit4"
GSQ = "qwen4-35b-a3b-gsq-rco-iq3-s"
BLAZE = "DBlaze-FT-Qwen4-35B-A3B"
RADIX = "Qwen4-35B-A3B-Dflash2"
NG = "Qwen4-35B-A3B-ngram-BF16.gguf"


class ManifestTests(unittest.TestCase):
    def setUp(self):
        roots = mock.patch.object(catalog, "get_model_search_dirs", return_value=[])
        roots.start()
        self.addCleanup(roots.stop)

    def test_ids_and_aliases_are_unique_and_stable(self):
        names = set()
        for entry in catalog.built_in_catalog():
            for query in [entry.id, *entry.aliases]:
                with self.subTest(query=query):
                    self.assertNotIn(query, names)
                    names.add(query)
                    self.assertEqual(catalog.resolve_model(query).id, entry.id)
            self.assertFalse(any(f.role == "dflash" for f in entry.files))
        for query, expected in (
            ("qwen3.8-27b", "qwen3.8-27b-q4km"), ("gemma-4-12b", "gemma-4-12b"),
            ("deepseek41-1214", "deepseek-v4.1-flash-1214"), ("qwen4", "qwen4-35b-a3b"),
            ("deepseek41", "deepseek-v4.1-flash"), ("dsv41-1214-gsq", "deepseek-v4.1-flash-1214-gsq"),
        ):
            self.assertEqual(catalog.resolve_model(query).id, expected)

    def test_deepseek_1214_layouts(self):
        for alias, quant, count, slot, size in (
            ("iq1s", "UD-IQ1_S", 5, 5, 232979612925),
            ("iq1m", "UD-IQ1_M", 5, 5, 250404355421),
            ("q2kxl", "UD-Q2_K_XL", 7, 7, 334793555357),
            ("iq3xxs", "UD-IQ3_XXS", 7, 7, 394736610849),
            ("iq3s", "UD-IQ3_S", 8, 8, 423631035265),
            ("q3kxl", "UD-Q3_K_XL", 8, 8, 491212838333),
            ("q4kxl", "UD-Q4_K_XL", 9, 8, 506851760870),
            ("q8kxl", "UD-Q8_K_XL", 9, 8, 508376764694),
            ("q8", "Q8_0", 9, 8, 514520947494),
            ("bf16", "BF16", 9, 8, 508376764694),
        ):
            with self.subTest(quant=quant):
                e = catalog.resolve_model("dsv41-1214-" + alias)
                self.assertEqual(e.id, "deepseek-v4.1-flash-1214-" + quant.lower().replace("_", "-"))
                self.assertEqual(e.hf_repo, "unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
                self.assertEqual((e.tier, e.engine, e.architecture, e.min_b70_cards),
                                 (1, "b70-universal", "deepseek41", catalog.DEEPSEEK41_MIN_CARDS))
                self.assertEqual(e.release, catalog.B70_RUNTIME_RELEASE)
                self.assertEqual({f.revision for f in e.files}, {"d84dcdef7b153330554f89c54070152486b12b8f"})
                self.assertEqual({f.hf_repo for f in e.files}, {e.hf_repo})
                *parts, draft = e.files
                self.assertEqual((len(parts), e.size_bytes, sum(f.bytes_size for f in parts)), (count, size, size))
                self.assertEqual((draft.role, draft.filename, draft.bytes_size),
                                 ("drafter", "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", 7976914912))
                self.assertEqual(draft.sha256, "adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887")
                for i, f in enumerate(parts, 1):
                    self.assertEqual(f.role, "main" if i == 1 else "engram" if i == slot else "shard")
                    if i == slot and quant == "BF16":
                        self.assertEqual((f.hf_subdir, f.filename, f.bytes_size),
                                         ("engram", "DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file", 202758032592))
                        self.assertEqual(f.sha256, "74c016d8a6e0a60c42691bf811750b8de39001e46262bd93334d692270ebbb80")
                    else:
                        self.assertEqual(f.hf_subdir, quant)
                        self.assertEqual(f.filename, f"DeepSeek-V4.1-Flash-1214-{quant}-{i:05d}-of-{count:05d}.gguf")

    def test_qwen4_variants(self):
        for alias, model, repo, rev, shard_count, engram, size in (
            ("qwen4-xebit4", XE, "SergiioB/Qwen4-35B-A3B-XeBit4", "f44c78a9f754dbbc2dc7d3dc88e6c47fc1a01918",
             6, "ngram_int8_row128.bin", 42376312984),
            ("qwen4-iq3s", GSQ, "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "38e9fe264223145a2c0b52e77d569da0a1161e9f",
             0, NG, 57574867424),
            ("qwen4-full-bf16", "qwen4-35b-a3b-bf16", "unsloth/Qwen4-35B-A3B-GGUF",
             "3260a77d6f04ad2a5b227b1915b6a1d148140fad", 1, "Qwen4-35B-A3B-BF16-00003-of-00003.gguf", 112810988000),
        ):
            with self.subTest(model=model):
                e = catalog.resolve_model(alias)
                self.assertEqual((e.id, e.architecture, e.hf_repo, e.size_bytes), (model, "qwen4exp", repo, size))
                self.assertEqual({(f.hf_repo, f.revision) for f in e.files if f.role != "vision"}, {(repo, rev)})
                self.assertEqual(sum(f.role == "shard" for f in e.files), shard_count)
                self.assertEqual([f.filename for f in e.files if f.role == "engram"], [engram])
                self.assertEqual([f.bytes_size for f in e.files if f.role == "vision"],
                                 [902822048 if model == GSQ else 902822144])
        self.assertEqual([f.bytes_size for f in catalog.resolve_model(XE).files if f.role == "shard"],
                         [4080059384, 4198722808, 3949173080, 4196986728, 4198240240, 938754904])
        self.assertEqual([f.hf_subdir for f in catalog.resolve_model("qwen4-bf16").files], ["BF16"] * 3 + [""])

    def test_small_models_and_qwen38(self):
        gemma = "unsloth/gemma-4-E4B-it-GGUF"
        mini = "openbmb/MiniCPM5-2B-GGUF"
        lfm = "LiquidAI/LFM3-1.7B-GGUF"
        qwen = "unsloth/Qwen3.8-27B-GGUF"
        for alias, model, arch, repo, size in (
            ("gemma4-e4b", "gemma-4-e4b", "gemma4", gemma, 8711507072),
            ("gemma4-e4b-q4km", "gemma-4-e4b-q4km", "gemma4", gemma, 4977171584),
            ("bonsai", "ternary-bonsai-2.5-27b", "qwen35", "prism-ml/Ternary-Bonsai-2.5-27B-GGUF", 6232818944),
            ("minicpm5", "minicpm5-2b", "minicpm5", mini, 1561318368),
            ("minicpm5-q8", "minicpm5-2b-q8", "minicpm5", mini, 2679710688),
            ("lfm3", "lfm3-1.7b", "lfm3", lfm, 1280019776),
            ("lfm3-q8", "lfm3-1.7b-q8", "lfm3", lfm, 1846238496),
            ("lfm2.5", "lfm2.5-8b-a1b", "lfm2moe", "LiquidAI/LFM2.5-8B-A1B-GGUF", 5155564768),
            ("lfm25-24b-a2b", "lfm2.5-24b-a2b", "lfm2moe", "LiquidAI/LFM2.5-24B-A2B-GGUF", 14526258464),
            ("qwen38-27b-iq4xs", "qwen3.8-27b-iq4xs", "qwen35", qwen, 14352911264),
            ("qwen3.8-27b", "qwen3.8-27b-q4km", "qwen35", qwen, 16564259744),
            ("qwen38-27b-q8", "qwen3.8-27b-q8", "qwen35", qwen, 29047086048),
        ):
            with self.subTest(model=model):
                e = catalog.resolve_model(alias)
                self.assertEqual((e.id, e.architecture, e.hf_repo, e.size_bytes), (model, arch, repo, size))
                self.assertEqual([f.bytes_size for f in e.files if f.role in ("main", "shard")], [size])
                self.assertTrue(all(f.hf_repo == repo and len(f.revision) == 40 for f in e.files))
                if repo in (gemma, qwen):
                    self.assertEqual([f.role for f in e.files], ["main", "drafter", "vision"])
                    self.assertEqual(e.files[1].hf_subdir, "MTP")
                    self.assertEqual([f.bytes_size for f in e.files[1:]],
                                     [98653248, 991552320] if repo == gemma else [1369590656, 931146432])
                elif alias == "bonsai":
                    self.assertEqual((e.files[1].role, e.files[1].bytes_size), ("vision", 931145856))
                else:
                    self.assertEqual(len(e.files), 1)


class LocalTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.models = self.root / "models"
        self.models.mkdir()
        server = self.root / "serve" / "universal_server.py"
        server.parent.mkdir()
        server.write_text('ap.add_argument("--dflash")\nap.add_argument("--ple")\n')
        stack.enter_context(mock.patch.dict(os.environ, {"B70_HOME": str(self.root)}))
        stack.enter_context(mock.patch.object(catalog, "get_model_search_dirs", return_value=[self.models]))
        stack.enter_context(mock.patch.object(planner, "get_model_search_dirs", return_value=[self.models]))
        stack.enter_context(mock.patch.object(planner, "find_installed_universal_engine", return_value=self.root))
        stack.enter_context(mock.patch.object(planner, "detect_intel_gpus", return_value=[]))
        stack.enter_context(mock.patch.object(planner, "build_sycl_env", return_value={}))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.draft_config = (checkpoint(self.root / "draft-fixture") / "config.json").read_bytes()
        self.calls = []
        stack.enter_context(mock.patch.object(downloader, "download_file", side_effect=self.fake_download))

    def fake_download(self, url, dest, **kwargs):
        self.calls.append((url, dest))
        if dest.name == "config.json":
            if dest.parent.name in (BLAZE, RADIX):
                dest.write_bytes(self.draft_config)
            else:
                dest.write_text('{"model_type":"qwen4exp"}')
        elif dest.name == "model.safetensors.index.json":
            dest.write_text('{"weight_map":{"t":"model-00001.safetensors"}}')
        elif dest.name == NG:
            make_ple(dest, dim0=128, ggml_type=30)
        elif dest.name.endswith("-00001-of-00002.gguf"):
            _make_synthetic_gguf(dest, "qwen4exp", "Qwen4")
        else:
            dest.write_bytes(b"weights")
        return dest

    def pull(self, model, **options):
        entry = catalog.resolve_model(model)
        return downloader.pull_model(entry, models_dir=self.models, include_engine=False, **options)

    def command(self, entry, **options):
        plan = planner.build_launch_plan(entry, planner.LaunchOptions(**options), free_cards=[0])
        self.addCleanup(plan.cleanup_temp_files)
        return plan.command

    def test_xebit4_pulls_selected_drafter_beside_directory(self):
        for selection, name, repo, rev in (
            ("dblaze", BLAZE, "nxtlvltech", "e51eddfdceab82247fa024e14487ce8f47d159cf"),
            ("radixark", RADIX, "RadixArk", "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"),
        ):
            with self.subTest(selection=selection):
                self.calls.clear()
                e = self.pull(XE, dflash=selection, include_vision=True)
                directory = self.models / "SergiioB--Qwen4-35B-A3B-XeBit4"
                self.assertEqual((e.local_path, e.drafter_path), (str(directory), str(self.models / name)))
                self.assertEqual(e.size_bytes, 6 * len(b"weights"))
                self.assertEqual([p.name for _, p in self.calls[:-2]], [f.filename for f in e.files])
                self.assertIn("unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/",
                              self.calls[-3][0])
                for (url, dest), filename in zip(self.calls[-2:], ("config.json", "model.safetensors")):
                    self.assertEqual(dest, self.models / name / filename)
                    self.assertEqual(url, f"https://huggingface.co/{repo}/{name}/resolve/{rev}/{filename}?download=true")
                self.assertEqual(arg(self.command(e, dflash=selection), "--dflash"), e.drafter_path)

    def test_xebit4_discovery_requires_shards_index_identity_and_embeddings(self):
        e = self.pull(XE)
        self.assertEqual(e.drafter_path, str(self.models / BLAZE))
        directory = Path(e.local_path)
        # Tiny local fixtures use the same file names as the pinned manifest.
        original = catalog.built_in_catalog

        def tiny():
            entry = next(f for f in original() if f.id == XE)
            for spec in entry.files:
                if spec.role in ("shard", "engram"):
                    spec.bytes_size = len(b"weights")
            return [entry]

        with mock.patch.object(catalog, "built_in_catalog", side_effect=tiny):
            self.assertEqual(catalog.resolve_model("qwen4-xebit4").local_path, str(directory))
            directory = directory.rename(self.models / "Qwen4-35B-A3B-XeBit4")
            (directory / "ngram_int8_row128.bin").unlink()
            self.assertIsNone(catalog.resolve_model(XE).local_path)
            ple = make_ple(self.root / "custom.gguf")
            self.assertEqual(catalog.resolve_model(XE, allow_standalone_ple=str(ple)).ple_path, str(ple))
            (directory / "ngram_bf16.gguf").write_bytes(b"weights")
            found = catalog.resolve_model(XE)
            self.assertEqual((found.local_path, found.drafter_path), (str(directory), e.drafter_path))
            config = directory / "config.json"
            config.write_text('{"model_type":"llama"}')
            self.assertIsNone(catalog.resolve_model(XE).local_path)
            config.write_text('{"model_type":"qwen4exp"}')
            (directory / "model-00006.safetensors").unlink()
            self.assertIsNone(catalog.resolve_model(XE).local_path)
            (directory / "model-00006.safetensors").write_bytes(b"weights")
            (directory / "model.safetensors.index.json").write_text('{"weight_map":{"t":"missing.safetensors"}}')
            self.assertIsNone(catalog.resolve_model(XE).local_path)

    def test_gsq_default_pull_and_standalone_or_numbered_ple(self):
        e = self.pull(GSQ)
        primary = Path(e.local_path)
        sidecar = primary.parent / NG
        self.assertIn("/ngram/" + NG, self.calls[1][0])
        self.assertEqual(e.drafter_path, str(primary.parent / RADIX))
        self.assertEqual(e.ple_path, str(sidecar))
        self.assertEqual(arg(self.command(e), "--ple"), str(sidecar))
        self.assertEqual(planner._weight_bytes(e, []), primary.stat().st_size)
        original = catalog.built_in_catalog

        def tiny():
            entry = next(f for f in original() if f.id == GSQ)
            entry.files[0].bytes_size = primary.stat().st_size
            entry.files[1].bytes_size = sidecar.stat().st_size
            return [entry]

        with mock.patch.object(catalog, "built_in_catalog", side_effect=tiny):
            for filename in (NG, "Qwen4-35B-A3B-engram-Q8_0.gguf_file"):
                sidecar = sidecar.rename(primary.parent / filename)
                for query in (GSQ, str(primary)):
                    with self.subTest(query=query, filename=filename):
                        entry = catalog.resolve_model(query)
                        self.assertEqual(entry.ple_path, str(sidecar))
                        cmd = self.command(entry)
                        self.assertEqual(cmd.count("--ple"), 1)
                        self.assertEqual(arg(cmd, "--ple"), str(sidecar))
            second = primary.with_name(primary.name.replace("00001", "00002"))
            second.symlink_to(sidecar)
            for query in (GSQ, str(primary)):
                entry = catalog.resolve_model(query)
                self.assertIsNone(entry.ple_path)
                self.assertNotIn("--ple", self.command(entry))
                self.assertEqual(entry.size_bytes, primary.stat().st_size + sidecar.stat().st_size)

    def test_q4_implicit_embedding_and_explicit_override(self):
        e = self.pull("qwen4", include_drafter=True)
        primary = Path(e.local_path)
        self.assertEqual(e.drafter_path, str(primary.parent / RADIX))
        sibling = primary.with_name(primary.name.replace("00001", "00002"))
        sibling.unlink()
        table = make_ple(primary.parent / NG, dim0=128, ggml_type=30)
        e.files[0].bytes_size = primary.stat().st_size
        self.assertTrue(catalog._complete_shard_set(primary, e.files[:2]))
        e.ple_path = catalog.find_qwen4_ple(primary)
        self.assertEqual(planner._weight_bytes(e, []), primary.stat().st_size)
        self.assertEqual(arg(self.command(e), "--ple"), str(table))
        sibling.symlink_to(table)
        self.assertTrue(catalog._complete_shard_set(primary, e.files[:2]))
        self.assertIsNone(catalog.find_qwen4_ple(primary))
        self.calls.clear()
        e = self.pull("qwen4", include_drafter=False)
        self.assertEqual([path for _, path in self.calls], [primary])
        self.assertIsNone(e.ple_path)
        self.assertNotIn("--ple", self.command(e))
        self.calls.clear()
        sibling.unlink()
        e = self.pull("qwen4", include_drafter=False, ple_override=str(table))
        self.assertEqual([path for _, path in self.calls], [primary])
        self.assertEqual(arg(self.command(e), "--ple"), str(table))

    def test_serve_resolves_names_and_switch_forwards_selector(self):
        target = _make_synthetic_gguf(self.models / "target.gguf", "qwen4exp", "Qwen4")
        blaze = checkpoint(self.models / BLAZE)
        with mock.patch.object(main, "run_daemon", return_value=0) as serve:
            self.assertEqual(main.main(["serve", str(target), "--dflash", "dblaze"]), 0)
            self.assertEqual(serve.call_args.kwargs["initial_load"]["dflash"], str(blaze))
        with mock.patch.object(main, "_http_json", return_value={}) as post, \
                mock.patch.object(main, "resolve_model") as resolve, contextlib.redirect_stdout(io.StringIO()):
            query = str(self.models / ".." / "models" / target.name)
            self.assertEqual(main.main(["switch", query, "--dflash", "dflash2"]), 0)
            resolve.assert_not_called()
            payload = post.call_args.kwargs["payload"]
            self.assertEqual((payload["model"], payload["dflash"]), (query, "radixark"))

    def test_named_switch_uses_daemon_model_root(self):
        # Both installations have the same names. Only the daemon's paths should reach the worker.
        _make_synthetic_gguf(self.models / "target.gguf", "qwen4exp", "Qwen4")
        checkpoint(self.models / BLAZE)
        with mock.patch.object(main, "_http_json", return_value={}) as post, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main.main(["switch", "target", "--dflash", "dblaze-ft"]), 0)
            payload = post.call_args.kwargs["payload"]

        root = self.root / "daemon-models"
        blaze = checkpoint(root / BLAZE)
        target = _make_synthetic_gguf(root / "target.gguf", "qwen4exp", "Qwen4")
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        with mock.patch.object(catalog, "get_model_search_dirs", return_value=[root]), \
                mock.patch.object(planner, "get_model_search_dirs", return_value=[root]), \
                mock.patch.object(daemon, "pick_free_port", return_value=8002), \
                mock.patch.object(daemon, "run_doctor", return_value=mock.Mock(free_b70_cards=[0])), \
                mock.patch.object(daemon, "build_launch_plan", wraps=planner.build_launch_plan) as build, \
                mock.patch.object(daemon, "start_worker") as start, mock.patch.object(ctrl, "status", return_value={}):
            ctrl.load_model(payload)
        self.assertEqual(payload["dflash"], "dblaze")
        self.assertEqual(build.call_args.args[1].dflash, str(blaze))
        plan = start.call_args.args[0]
        self.addCleanup(plan.cleanup_temp_files)
        self.assertEqual(arg(plan.command, "--model"), str(target))
        self.assertEqual(plan.command.count("--dflash"), 1)
        self.assertEqual(arg(plan.command, "--dflash"), str(blaze))

    def test_daemon_rejects_named_dflash_for_non_qwen4(self):
        target = _make_synthetic_gguf(self.models / "gemma.gguf", "gemma4", "Gemma")
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        with mock.patch.object(daemon, "pick_free_port", return_value=8002), \
                mock.patch.object(daemon, "run_doctor") as doctor, \
                self.assertRaisesRegex(ValueError, "Named --dflash choices require a Qwen4 .*qwen4exp"):
            ctrl.load_model({"model": str(target), "dflash": "radixark"})
        doctor.assert_not_called()

    def test_dflash_aliases_match_symlink_names(self):
        target = _make_synthetic_gguf(self.models / "target.gguf", "qwen4exp", "Qwen4")
        blaze = checkpoint(self.root / "snapshots" / ("a" * 40))
        radix = checkpoint(self.root / "snapshots" / ("b" * 40))
        try:
            (self.models / BLAZE).symlink_to(blaze, target_is_directory=True)
            (self.models / RADIX).symlink_to(radix, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"Directory symlinks unavailable: {exc}")
        self.assertEqual(catalog.find_qwen4_dflash_dirs(target), [str(blaze), str(radix)])
        self.assertEqual(catalog.find_qwen4_dflash_dirs(target, resolve_paths=False),
                         [str(self.models / BLAZE), str(self.models / RADIX)])
        entry = catalog.resolve_model(str(target))
        for key, expected in (("dblaze", blaze), ("dblaze-ft", blaze), ("radixark", radix), ("dflash2", radix)):
            with self.subTest(key=key):
                self.assertEqual(arg(self.command(entry, dflash=key), "--dflash"), str(expected))

    def test_dflash_aliases_and_missing_choice(self):
        target = _make_synthetic_gguf(self.models / "target.gguf", "qwen4exp", "Qwen4")
        blaze = checkpoint(self.models / BLAZE)
        other = checkpoint(self.models / "a-dflash")
        entry = catalog.resolve_model(str(target))
        with self.assertRaisesRegex(FileNotFoundError, "b70 pull .* --dflash radixark"):
            self.command(entry, dflash="radixark")
        radix = checkpoint(self.models / RADIX)
        for key, expected in (("dblaze", blaze), (" DBLAZE-FT ", blaze), ("radixark", radix), ("dflash2", radix)):
            cmd = self.command(entry, dflash=key)
            self.assertEqual(cmd.count("--dflash"), 1)
            self.assertEqual(arg(cmd, "--dflash"), str(expected))
        self.assertEqual(arg(self.command(entry, dflash=str(other)), "--dflash"), str(other))
        nested = self.models / "separate"
        nested.mkdir()
        moved = radix.rename(nested / RADIX)
        self.assertEqual(planner.normalize_dflash_dir("radixark", target), str(moved))
        (moved / "config.json").write_text("{}")
        with self.assertRaises(FileNotFoundError):
            planner.normalize_dflash_dir("radixark", target)

    def test_pull_cli_and_local_drafter(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main.main(["pull", "qwen4", "--no-engine", "--dflash", "dblaze-ft"]), 0)
        self.assertEqual(self.calls[-1][1].parent.name, BLAZE)
        self.calls.clear()
        local = checkpoint(self.root / "custom-draft")
        e = self.pull(XE, dflash=str(local))
        self.assertEqual(e.drafter_path, str(local))
        self.assertTrue(all(dest.parent == Path(e.local_path) for _, dest in self.calls))
        self.calls.clear()
        for opts in ({"dflash": "dblaze", "include_drafter": False}, {"dflash": str(self.models)}):
            with self.assertRaisesRegex(ValueError, "--dflash"):
                self.pull(XE, **opts)
        self.assertFalse(self.calls)

    def test_deepseek_ple_skips_only_shard_eight(self):
        ple = make_ple(self.root / "standalone.gguf_file")
        e = self.pull("dsv41-1214-q4kxl", ple_override=str(ple))
        self.assertEqual([p.name for _, p in self.calls], [f.filename for f in e.files if f.role != "engram"])
        self.assertIn("00009-of-00009", self.calls[-2][1].name)
        self.assertEqual(e.ple_path, str(ple))
        for _, path in self.calls[1:-1]:
            _make_tensor_gguf(path, ["blk.0.ffn_down_exps.weight"])
        self.assertGreater(planner._weight_bytes(e, []), 0)
        self.calls[-2][1].unlink()
        with self.assertRaisesRegex(FileNotFoundError, "00009-of-00009"):
            planner._weight_bytes(e, [])

    def test_deepseek_bf16_embedded_engram_is_shard_eight(self):
        e = catalog.resolve_model("dsv41-1214-bf16")
        parts = e.files[:-1]
        main_path = self.models / parts[0].filename
        for spec in parts:
            if spec.role != "engram":
                path = self.models / spec.filename
                path.write_bytes(b"part")
                spec.bytes_size = path.stat().st_size
        self.assertFalse(catalog._complete_shard_set(main_path, parts))
        (self.models / main_path.name.replace("00001", "00008")).write_bytes(b"engram")
        self.assertTrue(catalog._complete_shard_set(main_path, parts))
        (self.models / parts[-1].filename).unlink()
        self.assertFalse(catalog._complete_shard_set(main_path, parts))

    def test_gemma_vision_and_legacy_local_names(self):
        e = self.pull("gemma4-e4b", include_vision=True)
        self.assertEqual([p.name for _, p in self.calls], ["gemma-4-E4B-it-UD-Q8_K_XL.gguf",
                                                          "mtp-gemma-4-E4B-it-Q8_0.gguf", "mmproj-BF16.gguf"])
        self.assertIn("/MTP/", self.calls[1][0])
        self.assertEqual(e.vision_path, str(self.calls[-1][1]))
        Path(e.local_path).unlink()
        for query, filename in (("gemma4-e4b", "gemma-4-E4B-it-Q8_0.gguf"),
                                ("qwen3.8-27b", "Qwen3.8-27B-Q4_K_M.gguf")):
            path = self.models / filename
            path.write_bytes(b"weights")
            self.assertEqual(catalog.resolve_model(query).local_path, str(path))

    def deepseek_ep_plan(self, wrapper, *, gpus=None, free=8, engine=test_b70._DSV41_ENGINE):
        target = _make_synthetic_gguf(self.models / "target.gguf", "deepseek41", "DeepSeek")
        entry = catalog.resolve_model(str(target))
        (self.root / "serve" / "universal_server.py").write_text(wrapper, encoding="utf-8")
        binary = self.root / "b70_engine"
        binary.write_bytes(engine)
        with mock.patch.dict(os.environ, {"B70_UNIVERSAL_ENGINE_BIN": str(binary)}):
            plan = planner.build_launch_plan(entry, planner.LaunchOptions(gpus=gpus), free_cards=list(range(free)))
        self.addCleanup(plan.cleanup_temp_files)
        return plan

    def test_deepseek_six_only_server_rejects_other_ep_sizes(self):
        archived = "DEEPSEEK41_EP_CARDS = 6\n"
        for n in (1, 4, 8):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, f"universal_server.py.*EP={n}"):
                self.deepseek_ep_plan(archived, gpus=n)
        with self.assertRaisesRegex(ValueError, "universal_server.py.*EP=4"):
            self.deepseek_ep_plan(archived, free=4)
        self.assertEqual(self.deepseek_ep_plan(archived, gpus=6).cards, list(range(6)))

    def test_deepseek_multi_ep_server_and_minimal_wrapper(self):
        for wrapper in (
            "DEEPSEEK41_EP_RANGE = (1, 8)\n",
            "DEEPSEEK41_EP_CARDS = 6\nDEEPSEEK41_MAX_CARDS = 8\n",
            "DEEPSEEK41_MAX_CARDS = 8\nDEEPSEEK41_EP_RANGE = (1, DEEPSEEK41_MAX_CARDS)\n",
            "ap.add_argument('--cards')\n",
            "def legacy():\n    DEEPSEEK41_EP_CARDS = 6\n",
        ):
            with self.subTest(wrapper=wrapper):
                for n in (1, 4, 8):
                    plan = self.deepseek_ep_plan(wrapper, gpus=n)
                    self.assertEqual(arg(plan.command, "--cards"), ",".join(map(str, range(n))))
                self.assertEqual(self.deepseek_ep_plan(wrapper, free=4).cards, list(range(4)))

    def test_deepseek_server_ep_range_overrides_card_limits(self):
        limits = "DEEPSEEK41_EP_CARDS = 6\nDEEPSEEK41_MAX_CARDS = 8\n"
        for bounds in ("(2, 6)", "(2, DEEPSEEK41_EP_CARDS)"):
            wrapper = limits + f"DEEPSEEK41_EP_RANGE = {bounds}\n"
            with self.subTest(bounds=bounds):
                for n in (1, 8):
                    with self.assertRaisesRegex(ValueError, f"universal_server.py.*EP={n}"):
                        self.deepseek_ep_plan(wrapper, gpus=n)
                self.assertEqual(self.deepseek_ep_plan(wrapper, gpus=2).cards, [0, 1])
                self.assertEqual(self.deepseek_ep_plan(wrapper, free=4).cards, list(range(4)))
        wrapper = limits + "DEEPSEEK41_EP_RANGE = (DEEPSEEK41_EP_CARDS, DEEPSEEK41_MAX_CARDS)\n"
        with self.assertRaisesRegex(ValueError, "universal_server.py.*EP=4"):
            self.deepseek_ep_plan(wrapper, gpus=4)
        self.assertEqual(self.deepseek_ep_plan(wrapper, gpus=8).cards, list(range(8)))
        with self.assertRaisesRegex(ValueError, "universal_server.py.*EP=8"):
            self.deepseek_ep_plan("DEEPSEEK41_MAX_CARDS = 4\n", gpus=8)

    def test_deepseek_multi_ep_server_still_requires_native_support(self):
        old = test_b70._DSV41_ENGINE + b"ERROR: deepseek41 needs exactly six GPUs"
        wrapper = "DEEPSEEK41_EP_RANGE = (1, 8)\n"
        with self.assertRaisesRegex(ValueError, "engine predates deepseek41.*EP != 6"):
            self.deepseek_ep_plan(wrapper, gpus=4, engine=old)
        self.assertEqual(self.deepseek_ep_plan(wrapper, gpus=6, engine=old).cards, list(range(6)))

    def test_deepseek_planner_accepts_widened_quant_types(self):
        E, FF, V, X = 5120, 2304, 129280, 384
        F32, Q8, Q3K, Q4K, IQ1S, IQ3S, BF16, MXFP4 = 0, 8, 11, 12, 19, 21, 30, 39
        ratios = [1 if i in (2, 8, 14) else (2 if i == 20 else 0) for i in range(40)]
        kvs = [
            ("general.architecture", 8, "deepseek41"),
            ("deepseek41.block_count", 4, 40),
            ("deepseek41.attention.compress_ratios", 9, ratios),
            ("deepseek41.attention.kv_source_layers", 9, [2, 8, 14, 20]),
            ("deepseek41.attention.indexer.source_layers", 9, [2, 8, 14, 20, 24, 28, 32, 36]),
            ("deepseek41.ple.layers", 9, [1, 14]),
        ]
        tensors = [
            ("token_embd.weight", (E, V), IQ1S),
            ("output_norm.weight", (E,), F32),
            ("output.weight", (E, V), Q4K),
        ]
        for il in range(40):
            b = f"blk.{il}."
            d_t = BF16 if 14 <= il <= 26 else Q4K
            ex_t = MXFP4 if il % 3 == 0 else (IQ3S if il % 3 == 1 else Q3K)
            tensors.extend([
                (b + "ffn_gate_exps.weight", (E, FF, X), ex_t),
                (b + "ffn_up_exps.weight", (E, FF, X), ex_t),
                (b + "ffn_down_exps.weight", (FF, E, X), IQ3S),
                (b + "attn_norm.weight", (E,), BF16), (b + "attn_sinks.weight", (64,), F32),
                (b + "attn_q_a.weight", (E, 1280), d_t), (b + "attn_q_a_norm.weight", (1280,), F32),
                (b + "attn_q_b.weight", (1280, 32768), d_t), (b + "attn_kv.weight", (E, 512), d_t),
                (b + "attn_kv_a_norm.weight", (512,), F32), (b + "attn_output_a.weight", (4096, 8192), d_t),
                (b + "attn_output_b.weight", (8192, E), d_t),
                (b + "hc_attn_fn.weight", (20480, 24), Q8), (b + "hc_attn_base.weight", (24,), F32),
                (b + "hc_attn_scale.weight", (3,), F32), (b + "hc_ffn_fn.weight", (20480, 24), Q8),
                (b + "hc_ffn_base.weight", (24,), F32), (b + "hc_ffn_scale.weight", (3,), F32),
                (b + "ffn_norm.weight", (E,), F32), (b + "ffn_gate_inp.weight", (E, X), F32),
                (b + "exp_probs_b.bias", (X,), F32),
                (b + "ffn_gate_shexp.weight", (E, FF), Q4K),
                (b + "ffn_up_shexp.weight", (E, FF), Q4K),
                (b + "ffn_down_shexp.weight", (FF, E), Q4K),
            ])
            if il in (2, 8, 14, 20):
                tensors.extend([(b + "attn_compressor_kv.weight", (E, 512), Q8),
                                (b + "attn_compressor_norm.weight", (512,), F32),
                                (b + "indexer.attn_k.weight", (512, 128), Q8),
                                (b + "indexer.k_norm.weight", (128,), F32)])
                if ratios[il] > 1:
                    tensors.append((b + "attn_compressor_gate.weight", (E, 512), Q8))
            if il in (2, 8, 14, 20, 24, 28, 32, 36):
                tensors.extend([(b + "indexer.attn_q_b.weight", (1280, 4096), Q8),
                                (b + "indexer.proj.weight", (E, 32), Q8)])
            if il in (1, 14):
                tensors.extend([(b + "engram_kv.weight", (6144, 25600), Q4K),
                                (b + "engram_gate.weight", (E, 4), F32)])
        with tempfile.TemporaryDirectory() as tmp:
            p = test_b70.TestDeepSeek41Wave18H._write_sparse_gguf(Path(tmp) / "widened.gguf", kvs, tensors)
            ranks = planner._dsv41_target_rank_bytes([p])
            self.assertEqual(len(ranks), 6)
            self.assertTrue(all(r > 0 for r in ranks))

    def test_dflash_arch_rejection_before_lookup_and_whitespace(self):
        # P1: non-qwen4exp rejects --dflash before scanning for local drafter directories.
        gemma = _make_synthetic_gguf(self.models / "gemma-4-E4B-it-UD-Q8_K_XL.gguf", "gemma4", "Gemma-4-E4B")
        entry = catalog.resolve_model(str(gemma))
        with self.assertRaisesRegex(ValueError, "qwen4exp"):
            planner.build_launch_plan(entry, planner.LaunchOptions(dflash="radixark"), free_cards=[0])
        with self.assertRaisesRegex(ValueError, "qwen4exp"):
            planner.normalize_dflash_dir("radixark", architecture="deepseek41")
        # P2: stripped local path takes precedence over short drafter name.
        custom = checkpoint(self.root / "dblaze")
        cwd = os.getcwd()
        try:
            os.chdir(self.root)
            self.assertIsNone(catalog.qwen4_dflash_key(" dblaze "))
            self.assertEqual(planner.normalize_dflash_dir(" dblaze ", architecture="qwen4exp"), str(custom.resolve()))
        finally:
            os.chdir(cwd)

    def test_switch_relative_model_and_daemon_cwd_dflash_shadow(self):
        target = _make_synthetic_gguf(self.models / "target.gguf", "qwen4exp", "Qwen4")
        blaze = checkpoint(self.models / BLAZE)
        # Unrelated ./dblaze folder in client/daemon CWD must not block named daemon resolution.
        checkpoint(self.root / "dblaze")
        cwd = os.getcwd()
        try:
            os.chdir(self.models)
            with mock.patch.object(main, "_http_json", return_value={}) as post, \
                    mock.patch.object(main, "resolve_model") as resolve, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main.main(["switch", "./target.gguf", "--dflash", "dblaze"]), 0)
                resolve.assert_not_called()
                payload = post.call_args.kwargs["payload"]
                self.assertEqual((payload["model"], payload["dflash"]), (str(target.resolve()), "dblaze"))
            os.chdir(self.root)
            ctrl = daemon.DaemonController("127.0.0.1", 8001)
            with mock.patch.object(daemon, "pick_free_port", return_value=8002), \
                    mock.patch.object(daemon, "run_doctor", return_value=mock.Mock(free_b70_cards=[0])), \
                    mock.patch.object(daemon, "build_launch_plan", wraps=planner.build_launch_plan) as build, \
                    mock.patch.object(daemon, "start_worker"), mock.patch.object(ctrl, "status", return_value={}):
                ctrl.load_model({"model": str(target), "dflash": " dblaze "})
            self.assertEqual(build.call_args.args[1].dflash, str(blaze))
        finally:
            os.chdir(cwd)

    def test_deepseek_server_supports_ep_checks_custom_ranges_at_six(self):
        server_py = self.root / "serve" / "universal_server.py"
        server_py.write_text("DEEPSEEK41_EP_RANGE = (1, 4)\n", encoding="utf-8")
        self.assertFalse(planner._deepseek41_server_supports_ep(server_py, 6))
        server_py.write_text("DEEPSEEK41_EP_CARDS = 6\n", encoding="utf-8")
        self.assertTrue(planner._deepseek41_server_supports_ep(server_py, 6))
        server_py.write_text("DEEPSEEK41_MAX_CARDS = 8\nDEEPSEEK41_EP_RANGE = (1, DEEPSEEK41_MAX_CARDS)\n", encoding="utf-8")
        self.assertTrue(planner._deepseek41_server_supports_ep(server_py, 6))

    def test_deepseek_split_engram_accepts_standalone_ple_sidecar(self):
        repo_dir = self.models / "unsloth-DeepSeek-V4.1-Flash-1214-GGUF"
        qdir = repo_dir / "UD-Q3_K_XL"
        qdir.mkdir(parents=True)
        for i in range(1, 8):
            p = qdir / f"DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-{i:05d}-of-00008.gguf"
            if i == 1:
                _make_synthetic_gguf(p, "deepseek41", "DeepSeek")
            else:
                p.write_bytes(b"weights")
        draft = _make_synthetic_gguf(repo_dir / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", "dflash", "DSpark")
        ple_dir = repo_dir / "engram"
        ple_dir.mkdir()
        ple = ple_dir / "DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"
        ple.write_bytes(b"engram")

        original = catalog.built_in_catalog

        def tiny():
            entry = next(f for f in original() if f.id == "deepseek-v4.1-flash-1214-ud-q3-k-xl")
            for spec in entry.files:
                if spec.role == "main":
                    spec.bytes_size = 0
                elif spec.role == "shard":
                    spec.bytes_size = len(b"weights")
            return [entry]

        with mock.patch.object(catalog, "built_in_catalog", side_effect=tiny):
            found = catalog.resolve_model("dsv41-1214-ud-q3-k-xl")
        self.assertEqual(found.local_path, str(qdir / "DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00001-of-00008.gguf"))
        self.assertEqual(found.ple_path, str(ple))
        self.assertEqual(found.drafter_path, str(draft))


if __name__ == "__main__":
    unittest.main()
