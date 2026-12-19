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
    def test_ready_fields(self):
        from muse_glimmer_probe import require_ready
        report = "@@READY arch=muse-glimmer ctx=12288 kv=f16 tp=1 slots=1 mtp=3 spec=dflash2 mode=lossless"
        require_ready(report, 1, 3)
        for text in (report.replace("tp=1 ", ""), report.replace("tp=1 ", "tp=4 "), report + " tp=1",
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
        for change in ({}, {"spec": 7}, {"spec": None}, {"draft": "", "spec": None}):
            server.validate_muse_args(**(args | change))
        for change in ({"spec": 0}, {"spec": 8}, {"spec": True}, {"draft": ""}, {"dflash": "dir"},
                       {"slots": 2}, {"mtp": 1}, {"mtp": -2}, {"mtp_adaptive": True}, {"mtp_tau": 0.6},
                       {"mtp_weights": "file"}, {"card_groups": ["2,3"]}, {"card_groups": []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                server.validate_muse_args(**(args | change))
        pipe = SimpleNamespace(arch="muse-glimmer", draft="draft.gguf", dflash_spec=3,
                               observed_spec_kind="dflash2", observed_spec_depth=3)
        server.EngineWorker._require_muse_support(pipe)
        for kind, depth in [("lookup", 3), ("dflash2", 4), ("dflash2", None), ("none", 0), (None, None)]:
            pipe.observed_spec_kind, pipe.observed_spec_depth = kind, depth
            with self.subTest(kind=kind, depth=depth), self.assertRaisesRegex(RuntimeError, "Muse DFlash-2"):
                server.EngineWorker._require_muse_support(pipe)

    def test_planner(self):
        with mock.patch.object(sys, "path", [str(ARCANE.parent / "cli"), *sys.path]):
            from b70_cli import catalog, planner
            from test_muse_glimmer_stage1_cpu import fixture as target_fixture
        entry = next(e for e in catalog.built_in_catalog() if e.architecture == "muse-glimmer")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, B70_HOME=tmp):
            os.environ.pop("B70_UNIVERSAL_ENGINE_BIN", None)
            root = Path(tmp)
            engine = root / "bin/b70_engine"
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
            for k in (None, 1, 3, 7):
                result = plan(spec=k)
                self.assertEqual(result.cards, [3])
                self.assertIn(f"DFlash-2 k={k or 3}", result.fidelity_badge)
                for flag, want in (("--draft", str(draft)), ("--spec", str(k or 3)), ("--kv", "f16")):
                    self.assertEqual(result.command[result.command.index(flag) + 1], want)
                self.assertNotIn("--dflash", result.command)
            for kwargs in ({"draft": None, "spec": 3}, {"spec": False}, {"spec": 0}, {"spec": 8},
                           {"slots": 2}, {"mtp": 1}, {"mtp_adaptive": True}, {"mtp_tau_cum": 0.25},
                           {"lookup": 1}, {"dflash_spec": 3}, {"use_drafter": False}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    plan(**kwargs)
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
