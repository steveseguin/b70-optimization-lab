#!/usr/bin/env python3
"""Muse DFlash-2 host gate. No GPU, tokenizer or model download required."""
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

sys.dont_write_bytecode = True
from arcane_include import ARCANE, include_flags

DRAFT = Path(os.environ.get("B70_MUSE_DRAFT_GGUF", "/mnt/fast-ai/llm-models/"
                             "Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"))


def fixture(path):
    """Build only the GGUF header. No payload pages in the sparse file are touched."""
    def string(s):
        return struct.pack("<Q", len(s)) + s.encode()

    def i(n):
        return struct.pack("<II", 4, n)

    def f(x):
        return struct.pack("<If", 6, x)

    meta = {
        "general.architecture": struct.pack("<I", 8) + string("dflash"),
        "tokenizer.ggml.mask_token_id": i(201818), "tokenizer.ggml.eos_token_id": i(200001),
        "tokenizer.ggml.eot_token_id": i(200008), "dflash.rope.freq_base": f(500000),
        "dflash.attention.layer_norm_rms_epsilon": f(1.e-5), "dflash.attention.causal": struct.pack("<IB", 7, 0),
        "dflash.target_layers": struct.pack("<IIQ5I", 9, 4, 5, 2, 14, 26, 38, 50),
        "dflash.attention.sliding_window_pattern": struct.pack("<IIQ5B", 9, 7, 5, 1, 1, 1, 1, 1),
    }
    for key, n in dict(block_count=5, block_size=16, context_length=1048576, embedding_length=6656,
                       feed_forward_length=19968, conv_kernel_size=2, conv_group_size=16,
                       selector_rank=256, selector_top_k=16).items():
        meta["dflash." + key] = i(n)
    for key, n in dict(head_count=32, head_count_kv=8, key_length=128, value_length=128, sliding_window=2048).items():
        meta["dflash.attention." + key] = i(n)
    tensors = {
        "fc.weight": (12, 33280, 6656), "enc.output_norm.weight": (0, 6656), "output_norm.weight": (0, 6656),
        "selector_hidden.weight": (30, 6656, 256), "selector_predecessor.weight": (30, 256, 202048),
        "selector_successor.weight": (30, 256, 202048),
    }
    for layer in range(5):
        prefix = f"blk.{layer}."
        for sub in ("attn", "ffn"):
            tensors[prefix + sub + "_norm.weight"] = (0, 6656)
            tensors[prefix + sub + "_conv_base"] = (0, 6656, 2, 2)
            tensors[prefix + sub + "_conv_proj.weight"] = (30, 6656, 1664)
        for sub in ("attn_q", "attn_k"):
            tensors[prefix + sub + "_norm.weight"] = (0, 128)
        for sub, dim in dict(attn_q=4096, attn_k=1024, attn_v=1024, ffn_up=19968, ffn_gate=19968).items():
            tensors[prefix + sub + ".weight"] = (12, 6656, dim)
        tensors[prefix + "attn_output.weight"] = (12, 4096, 6656)
        tensors[prefix + "ffn_down.weight"] = (12, 19968, 6656)
    offset = 0
    with path.open("wb") as h:
        h.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
        for k, v in meta.items():
            h.write(string(k) + v)
        for k, (kind, *shape) in tensors.items():
            h.write(string(k) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, offset))
            count = math.prod(shape)
            offset += (count // 256 * 144) if kind == 12 else count * (2 if kind == 30 else 4)
        assert offset == 1870902272
        h.truncate((h.tell() + 31) // 32 * 32 + offset)


class MuseDFlash(unittest.TestCase):
    def test_prefill_reference(self):
        from copy import deepcopy
        from verify_muse_glimmer_prefill import FILES, serial_reference
        report = dict(input_sha256={str(n): "a" * 64 for n in FILES}, engine_sha256="b" * 64, model="target.gguf")
        reference = dict(**report, cards="0", depth=0, draft=None, new_gpu_faults=0, runs=[])
        for arm in ("A1", "B1", "B2", "A2"):
            prompts = {str(n): dict(n=128, prompt_tokens=n, match=True, eos=False, sha256="c" * 64) for n in FILES}
            reference["runs"].append(dict(arm=arm, uniform=arm.startswith("B"), prompts=prompts))
        self.assertEqual(serial_reference(reference, report), {str(n): "c" * 64 for n in FILES})
        for edit in [dict(cards="0,1"), dict(depth=3), dict(draft="draft"), dict(model="other.gguf"),
                     dict(engine_sha256="d" * 64), dict(new_gpu_faults=1), dict(runs=reference["runs"][:2])]:
            with self.subTest(change=list(edit)), self.assertRaises(ValueError):
                serial_reference(reference | edit, report)
        for idx in range(4):
            broken = deepcopy(reference)
            del broken["runs"][idx]["prompts"]["2048"]
            with self.assertRaises(ValueError):
                serial_reference(broken, report)
        for edit in [dict(n=127), dict(prompt_tokens=513), dict(match=False), dict(eos=True), dict(sha256="f" * 64)]:
            broken = deepcopy(reference)
            broken["runs"][2]["prompts"]["512"].update(edit)
            with self.assertRaises(ValueError):
                serial_reference(broken, report)

    def test_ready_fields(self):
        from muse_glimmer_probe import require_ready
        report = "@@READY arch=muse-glimmer ctx=12288 kv=f16 tp=1 slots=1 mtp=3 mtp_adaptive=0 spec=dflash2 mode=lossless"
        require_ready(report, 1, 3)
        adaptive = report.replace("mtp_adaptive=0", "mtp_adaptive=1")
        require_ready(adaptive, 1, 3, adaptive=True)
        with self.assertRaises(ValueError):
            require_ready(report, 1, 3, adaptive=True)
        for text in (report.replace("tp=1 ", ""), report.replace("tp=1 ", "tp=4 "), report + " tp=1",
                     adaptive, report.replace("mtp_adaptive=0 ", ""), report + " mtp_adaptive=1",
                     report.replace("f16", "q8_0"), report.replace("lossless", "losslessX")):
            with self.assertRaises(ValueError):
                require_ready(text, 1, 3)
        with self.assertRaises(ValueError):
            require_ready(report, 3, 3)

    def test_worker(self):
        with mock.patch.object(sys, "path", [str(ARCANE / "serve"), *sys.path]):
            import universal_server as server
        server.validate_draft_arch("draft.gguf", "muse-glimmer")
        args = dict(card_groups=["2", "3"], slots=1, dflash="", mtp=-1, mtp_adaptive=False,
                    draft="draft.gguf", spec=3)
        for change in ({}, {"spec": 7}, {"spec": server.MUSE_DFLASH_SPEC_MAX}, {"spec": None},
                       {"draft": "", "spec": None}, {"card_groups": ["2,3", "4,5"]},
                       {"card_groups": ["0,1,2,3"]}):
            server.validate_muse_args(**(args | change))
        for change in ({"spec": 0}, {"spec": server.MUSE_DFLASH_SPEC_MAX + 1}, {"spec": True},
                       {"draft": ""}, {"dflash": "dir"}, {"slots": 2}, {"mtp": 1}, {"mtp": -2},
                       {"mtp_adaptive": True}, {"mtp_tau": 0.6}, {"mtp_weights": "file"},
                       {"card_groups": ["2,3,4"]}, {"card_groups": []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                server.validate_muse_args(**(args | change))
        pipe = SimpleNamespace(arch="muse-glimmer", draft="draft.gguf", dflash_spec=3,
                               observed_spec_kind="dflash2", observed_spec_depth=3)
        pipe.requested_tp = pipe.observed_tp = 2
        server.EngineWorker._require_muse_support(pipe)
        for width in (1, 4, None):
            pipe.observed_tp = width
            with self.subTest(width=width), self.assertRaisesRegex(RuntimeError, "Muse card count"):
                server.EngineWorker._require_muse_support(pipe)
        pipe.observed_tp = 2
        for kind, depth in [("lookup", 3), ("dflash2", 4), ("dflash2", None), ("none", 0), (None, None)]:
            pipe.observed_spec_kind, pipe.observed_spec_depth = kind, depth
            with self.subTest(kind=kind, depth=depth), self.assertRaisesRegex(RuntimeError, "Muse DFlash-2"):
                server.EngineWorker._require_muse_support(pipe)

    def test_architecture_confirmed_by_every_replica(self):
        with mock.patch.object(sys, "path", [str(ARCANE / "serve"), *sys.path]):
            import universal_server as server
        for target, stale in (("muse-glimmer", "llama"), ("muse-glimmer", "deepseek41"),
                              ("deepseek41", "muse-glimmer")):
            # "llama" is the worker's initial value when @@READY has no arch.
            engines = [SimpleNamespace(arch=arch, slots=1, close=mock.Mock()) for arch in (target, stale)]
            with self.subTest(target=target, stale=stale), mock.patch.object(
                server, "EngineWorker", side_effect=lambda binary, wrapper, card, *a, **kw: engines[card]
            ), self.assertRaisesRegex(RuntimeError, f"Replica 1 .* arch={target}"):
                server._spawn_replicas(engine_bin="worker", on_card=None, card_groups=["0", "1"],
                                       gguf="model.gguf", ctx=8192, kv="f16", mtp=0, slots=1, ple="",
                                       mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None, expected_arch=target)
            for engine in engines:
                engine.close.assert_called_once_with()

    def test_drafter_download_is_separate_from_launch(self):
        with mock.patch.object(sys, "path", [str(ARCANE.parent / "cli"), *sys.path]):
            from b70_cli import catalog, downloader, main, planner

        def entry():
            return next(e for e in catalog.built_in_catalog() if e.architecture == "muse-glimmer")

        for skip in (False, True):
            model = entry()
            target, draft, _ = model.files
            downloads = []

            def fetch(url, dest, *, expected_sha256, headers):
                downloads.append((url, expected_sha256))
                dest.write_bytes(b"fixture")

            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(main, "resolve_model", return_value=model), \
                    mock.patch.object(downloader, "download_file", side_effect=fetch), mock.patch("builtins.print") as log:
                args = ["pull", "muse15", "--no-engine", "--models-dir", tmp]
                if skip:
                    args.append("--no-drafter")
                self.assertEqual(main.cmd_pull(main.build_parser().parse_args(args)), 0)
                expected = [target] if skip else [target, draft]
                self.assertEqual(downloads, [(downloader.hf_download_url(f), f.sha256) for f in expected])
                self.assertTrue(all(f.sha256 and len(f.sha256) == 64 for f in expected))
                self.assertEqual(any("--draft " in str(call) for call in log.call_args_list), not skip)
                sidecars = catalog._gguf_sidecars(Path(model.local_path), model.architecture, model.files)
                self.assertEqual(sidecars, (None, None))

        with mock.patch.object(main, "resolve_model", return_value=entry()), mock.patch.object(main, "pull_model") as pull:
            main._ensure_model_present("muse15", yes=True, opts=planner.LaunchOptions())
            self.assertIs(pull.call_args.kwargs["include_drafter"], False)

    def test_planner(self):
        with mock.patch.object(sys, "path", [str(ARCANE.parent / "cli"), *sys.path]):
            from b70_cli import catalog, downloader, planner
            from test_muse_glimmer_stage1_cpu import fixture as target_fixture
        entry = next(e for e in catalog.built_in_catalog() if e.architecture == "muse-glimmer")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, B70_HOME=tmp):
            os.environ.pop("B70_UNIVERSAL_ENGINE_BIN", None)
            root = Path(tmp)
            engine = downloader.universal_engine_binary(root)
            server = root / "serve/universal_server.py"
            engine.parent.mkdir()
            server.parent.mkdir()
            old = b"\x7fELF Architectures: muse-glimmer\nUsage: --lookup --draft"
            engine.write_bytes(old)
            server.write_text('ARCH = "muse-glimmer"\nap.add_argument("--mode")\n'
                              'ap.add_argument("--draft")\nap.add_argument("--spec")\n')
            target = root / entry.files[0].filename
            draft = root / entry.files[1].filename
            target_fixture(target)
            fixture(draft)
            entry.local_path = str(target)

            def plan(**kwargs):
                opts = planner.LaunchOptions(**({"draft": str(draft)} | kwargs))
                with mock.patch.object(planner, "find_installed_universal_engine", return_value=root):
                    return planner.B70UniversalAdapter().plan(entry, opts, [3, 5])

            with self.assertRaisesRegex(ValueError, "engine .* lacks Muse DFlash-2"):
                plan()
            engine.write_bytes(old + b" muse-glimmer-dflash2")
            with self.assertRaisesRegex(ValueError, "server .* lacks Muse DFlash-2"):
                plan()
            engine.write_bytes(b"#!/bin/sh\nexit 1\n")
            with self.assertRaisesRegex(ValueError, "server .* lacks Muse DFlash-2"):
                planner._preflight_universal_bundle(entry, engine, server, draft=True, vision=False, video_audio=False)
            engine.write_bytes(old + b" muse-glimmer-dflash2")
            server.write_text(server.read_text() + "def validate_muse_args(): pass\n")
            for k in (None, 1, 3, 7, 12, 15):
                result = plan(spec=k)
                self.assertEqual(result.cards, [3])
                self.assertIn(f"DFlash-2 k={k or 3}", result.fidelity_badge)
                for flag, want in (("--draft", str(draft)), ("--kv", "f16")):
                    self.assertEqual(result.command[result.command.index(flag) + 1], want)
                if k is None:
                    self.assertNotIn("--spec", result.command)
                else:
                    self.assertEqual(result.command[result.command.index("--spec") + 1], str(k))
                self.assertNotIn("--dflash", result.command)
            bal = plan(spec=None, quality="balanced")
            self.assertNotIn("--spec", bal.command)
            self.assertIn("DFlash-2 k=auto(6,3..7)", bal.fidelity_badge)
            for kwargs in ({"draft": None, "spec": 3}, {"spec": False}, {"spec": 0}, {"spec": 16},
                           {"slots": 2}, {"mtp": 1}, {"mtp_adaptive": True}, {"mtp_tau_cum": 0.25},
                           {"lookup": 1}, {"dflash_spec": 3}, {"use_drafter": False}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    plan(**kwargs)
            with self.assertRaisesRegex(ValueError, "engine .* lacks Muse tensor parallel"):
                plan(gpus=2)
            engine.write_bytes(engine.read_bytes() + b" muse-glimmer-tp")
            with self.assertRaisesRegex(ValueError, "server .* lacks Muse tensor parallel"):
                plan(cards=[5, 3])
            server.write_text(server.read_text() + "# Muse Glimmer needs 1, 2 or 4 cards per replica\n")
            for kwargs, expected in (({"gpus": 2}, [3, 5]), ({"cards": [5, 3]}, [5, 3]),
                                     ({"cards": [0, 1, 4, 5]}, [0, 1, 4, 5]),
                                     ({"replica_cards": "0,1;4,5"}, [0, 1, 4, 5])):
                with self.subTest(kwargs=kwargs):
                    self.assertEqual(plan(**kwargs).cards, expected)
            for n in (-1, 0, 3, 5, False, True):
                with self.subTest(gpus=n), self.assertRaises(ValueError):
                    plan(gpus=n)
                with self.subTest(info_gpus=n), self.assertRaises(ValueError):
                    planner.estimate_model_info(entry, planner.LaunchOptions(gpus=n))
            for cards in ([1, 2, 3], [0, 0], [0, 1, 2, 3, 4], [-1, 1]):
                with self.subTest(cards=cards), self.assertRaises(ValueError):
                    plan(cards=cards)
            with self.assertRaises(ValueError):
                plan(replica_cards="1,2,3;4")
            self.assertEqual(plan(cards=[1, 2, 4], replica_cards="1,2;4").cards, [1, 2, 4])
            for selection in ([2, 1, 4], [1, 2], [1, 2, 5]):
                with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "conflicts"):
                    plan(cards=selection, replica_cards="1,2;4")
            for opts in (dict(cards=[1, 2], gpus=1), dict(replica_cards="1,2;3", gpus=2),
                         dict(cards=[0, 1, 4, 5], replicas=2, gpus=4)):
                with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, "must match"):
                    plan(**opts)
            self.assertEqual(plan(cards=[0, 1, 4, 5], replicas=2, gpus=2).cards, [0, 1, 4, 5])
            with self.assertRaisesRegex(ValueError, "must match"):
                planner.estimate_model_info(entry, planner.LaunchOptions(cards=[1, 2], gpus=1))
            with mock.patch.object(planner, "detect_intel_gpus", return_value=[]):
                estimates = [planner.estimate_model_info(entry, planner.LaunchOptions(cards=list(range(n))))
                             for n in (1, 2, 4)]
                self.assertEqual([e["rank_count"] for e in estimates], [1, 2, 4])
                self.assertEqual([int(e["weights_per_rank_gib"] * (1 << 30)) for e in estimates],
                                 [15673149440, 8595851264, 5131962368])
                self.assertGreater(estimates[0]["kv_per_rank_gib"], estimates[1]["kv_per_rank_gib"])
                self.assertEqual(estimates[1]["kv_per_rank_gib"], estimates[2]["kv_per_rank_gib"])
                with self.assertRaises(ValueError):
                    planner.estimate_model_info(entry, planner.LaunchOptions(cards=[1, 2, 3]))
            plain = planner.estimate_model_info(entry, planner.LaunchOptions())
            with_draft = planner.estimate_model_info(entry, planner.LaunchOptions(draft=str(draft)))
            self.assertEqual(with_draft["drafter"], {"kind": "DFlash-2", "source": "external", "path": str(draft)})
            self.assertIsNone(plain["drafter"]["path"])
            self.assertGreater(with_draft["companions_gib"], plain["companions_gib"] + 1.8)

    def check_host(self, flags):
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / "df2"
            mock = Path(temp) / "test.gguf"
            fixture(mock)
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++20", "-Wall", "-Wextra", *flags,
                            "-DB70_SHARED_HOST_ONLY=1", f"-I{ARCANE / 'src/models'}", *include_flags(),
                            Path(__file__).with_suffix(".cpp"), "-o", exe], check=True, timeout=180)
            paths = [mock]
            if DRAFT.is_file():
                paths.append(DRAFT)
            elif "B70_MUSE_DRAFT_GGUF" in os.environ:
                self.fail(f"Missing requested assistant {DRAFT}")
            else:
                print("SKIPPED optional real GGUF, testing the full sparse schema")
            subprocess.run([exe, *paths], timeout=30, check=True, env=dict(os.environ, UBSAN_OPTIONS="halt_on_error=1"))

    def test_cpu(self):
        self.check_host(["-O2"])

    def test_sanitizers(self):
        self.check_host(["-O1", "-fno-omit-frame-pointer", "-fno-pie", "-no-pie", "-fsanitize=address,undefined"])


if __name__ == "__main__":
    unittest.main()
