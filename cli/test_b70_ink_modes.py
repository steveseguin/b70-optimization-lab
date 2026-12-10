#!/usr/bin/env python3
"""Wave-15L: `b70 run|serve --quality balanced|speed` forwarding for native Inkling-2-Mini (universal_server.py)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CLI_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CLI_ROOT))

from b70_cli import catalog, planner  # noqa: E402

TP_MARKER = b"... --mode non-lossless on TP 2/4 (INK_TP_EXACT=1 keeps exact sums) ..."   # Wave-15F build
DPAS_MARKER = b"... mode=%s tp_sums=%s nvfp4_dpas=%s p2p=%s ..."                          # Wave-15L build
SERVER_ARGS = ("--engine-bin", "--tokhelper", "--model", "--model-name", "--card", "--cards", "--ctx", "--kv",
               "--mode", "--p2p", "--draft", "--spec", "--slots", "--replicas", "--replica-cards", "--host", "--port")


def arg(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


class InklingNativeModeForwardingTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        root = Path(self._td.name)
        self.home = root / "b70home"
        self.eng = self.home / "engines" / "arcane-v1.4-universal-bmg_g31-ubuntu2404-x86_64"
        (self.eng / "bin").mkdir(parents=True)
        (self.eng / "serve").mkdir(parents=True)
        self.write_server(SERVER_ARGS)
        # The release script still writes the pre-Wave-15F Inkling qualities (balanced/speed unsupported).
        self.write_manifest({
            "format": "b70-runtime-release-v1",
            "inkling_native_serve": True,
            "version": "v1.4-universal",
            "qualities": {
                "lossless": {"supported": True, "default": True, "kv_cache": "FP16"},
                "balanced": {"supported": False, "fallback": "lossless"},
                "speed": {"supported": False, "fallback": "lossless"},
            },
        })
        self.write_engine(TP_MARKER + DPAS_MARKER)
        gguf = root / "Inkling-2-Mini-NVFP4.gguf"
        gguf.write_bytes(b"GGUF")
        self.entry = catalog.ModelEntry(id="inkling-2-mini", name="Inkling-2-Mini", tier=1, engine="inkling2",
                                        architecture="inkling2", local_path=str(gguf))
        patches = (
            mock.patch.dict(os.environ, {"B70_HOME": str(self.home), "B70_ENGINE_DIR": str(self.eng),
                                         "INK_TP_EXACT": "", "INK_TP_PLACE": "", "INK_TP_REPLICATED": "",
                                         "INK_NVFP4_DPAS_NONLOSSLESS": "", "B70_INKLING_NV_COMPACT": ""}),
            mock.patch.object(planner, "find_server_python", side_effect=AssertionError("legacy server.py only")),
        )
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self._td.cleanup()

    def write_server(self, flags) -> None:
        body = "INKLING2_ARCHS = ('inkling2',)\nimport argparse\nap = argparse.ArgumentParser()\n"
        body += "".join(f"ap.add_argument({flag!r})\n" for flag in flags)
        (self.eng / "serve" / "universal_server.py").write_text(body, encoding="utf-8")

    def write_manifest(self, manifest: dict) -> None:
        (self.eng / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def write_engine(self, payload: bytes) -> None:
        (self.eng / "bin" / "b70_engine").write_bytes(b"\x7fELF fake engine " + payload)

    def plan(self, free_cards=(0, 1, 2, 3), **kw):
        kw.setdefault("use_drafter", False)
        return planner.build_launch_plan(self.entry, planner.LaunchOptions(**kw), free_cards=list(free_cards))

    def assert_lossless(self, plan):
        self.assertEqual(plan.effective_quality, "lossless")
        self.assertEqual(arg(plan.command, "--mode"), "lossless")
        self.assertNotIn("--kv", plan.command)
        self.assertTrue(plan.fidelity_badge.startswith("LOSSLESS | FP16 KV"))

    def test_default_mode_stays_lossless_on_every_topology(self):
        for kw in ({"gpus": 1}, {"gpus": 2}, {"gpus": 4}, {"profile": "concurrent"}):
            with self.subTest(**kw):
                plan = self.plan(**kw)
                self.assert_lossless(plan)
                self.assertEqual(plan.requested_quality, "lossless")
                self.assertIsNone(plan.quality_warning)

    def test_balanced_and_speed_forwarded_with_fp16_kv(self):
        for quality in ("balanced", "speed"):
            for gpus, detail in ((1, "NVFP4 FP16 DPAS"), (2, "partial TP sums"), (4, "partial TP sums")):
                with self.subTest(quality=quality, gpus=gpus):
                    plan = self.plan(quality=quality, gpus=gpus)
                    self.assertEqual(plan.backend, "inkling2")
                    self.assertEqual(plan.command[1], str(self.eng / "serve" / "universal_server.py"))
                    self.assertEqual(plan.effective_quality, quality)
                    self.assertEqual(plan.requested_quality, quality)
                    self.assertEqual(arg(plan.command, "--mode"), quality)
                    self.assertEqual(arg(plan.command, "--kv"), "f16")
                    self.assertEqual(plan.command.count("--mode"), 1)
                    self.assertIsNone(plan.quality_warning)
                    self.assertTrue(plan.fidelity_badge.startswith(f"{quality.upper()} | FP16 KV | {detail}"))
                    self.assertNotIn("LOSSLESS", plan.fidelity_badge)
                    if gpus > 1:
                        self.assertEqual(arg(plan.command, "--cards"), ",".join(map(str, range(gpus))))
                    else:
                        self.assertNotIn("--cards", plan.command)

    def test_wave15f_engine_forwards_tp_but_falls_back_on_one_card(self):
        self.write_engine(TP_MARKER)  # no Wave-15L NVFP4 DPAS yet
        plan_tp = self.plan(quality="balanced", gpus=2)
        self.assertEqual(arg(plan_tp.command, "--mode"), "balanced")
        self.assertIsNone(plan_tp.quality_warning)
        plan_1 = self.plan(quality="balanced", gpus=1)
        self.assert_lossless(plan_1)
        self.assertEqual(plan_1.requested_quality, "balanced")
        self.assertIn("Wave-15L", plan_1.quality_warning)
        self.assertIn("falling back honestly to 'lossless'", plan_1.quality_warning)
        with self.assertRaisesRegex(ValueError, "strict-quality"):
            self.plan(quality="balanced", gpus=1, strict_quality=True)

    def test_engine_without_inkling_modes_falls_back_honestly(self):
        self.write_engine(b"pre-Wave-15F")
        for gpus in (1, 2):
            with self.subTest(gpus=gpus):
                plan = self.plan(quality="speed", gpus=gpus)
                self.assert_lossless(plan)
                self.assertIn("predates Inkling-2 --mode speed", plan.quality_warning)
                with self.assertRaisesRegex(ValueError, "strict-quality"):
                    self.plan(quality="speed", gpus=gpus, strict_quality=True)

    def test_wide_concurrent_profile_has_no_non_lossless_path(self):
        plan = self.plan(quality="balanced", profile="concurrent")
        self.assert_lossless(plan)
        self.assertIn("--slots", plan.command)
        self.assertIn("wide decoding", plan.quality_warning)
        with self.assertRaisesRegex(ValueError, "wide decoding"):
            self.plan(quality="balanced", profile="concurrent", strict_quality=True)

    def test_manifest_declaration_is_authoritative_yes(self):
        self.write_engine(b"no markers")
        self.write_manifest({"inkling_native_serve": True, "backends": {"inkling2": {"qualities": {
            "lossless": {"supported": True}, "balanced": {"supported": True}, "speed": {"supported": False}}}}})
        self.assertEqual(arg(self.plan(quality="balanced", gpus=1).command, "--mode"), "balanced")
        self.assert_lossless(self.plan(quality="speed", gpus=1))

    def test_nonlossless_path_disabled_by_native_overrides(self):
        for override, value, gpus in (("INK_TP_EXACT", "1", 2), ("INK_TP_EXACT", "1", 4),
                                      ("INK_TP_REPLICATED", "1", 2), ("INK_TP_REPLICATED", "1", 4),
                                      ("INK_TP_PLACE", "2", 2),
                                      ("B70_INKLING_NV_COMPACT", "0", 1)):
            for quality in ("balanced", "speed"):
                with self.subTest(override=override, quality=quality, gpus=gpus), \
                     mock.patch.dict(os.environ, {override: value}):
                    plan = self.plan(quality=quality, gpus=gpus)
                    self.assert_lossless(plan)
                    self.assertEqual(plan.requested_quality, quality)
                    self.assertIn(override, plan.quality_warning)
                    self.assertEqual(plan.env[override], value)
                    with self.assertRaisesRegex(ValueError, "strict-quality"):
                        self.plan(quality=quality, gpus=gpus, strict_quality=True)

    def test_tp_mode_does_not_require_dpas_and_exact_override_is_tp_only(self):
        with mock.patch.dict(os.environ, {"INK_TP_EXACT": "0", "INK_TP_PLACE": "1",
                                          "INK_NVFP4_DPAS_NONLOSSLESS": "0", "B70_INKLING_NV_COMPACT": "0"}):
            self.assertEqual(self.plan(quality="speed", gpus=2, strict_quality=True).effective_quality, "speed")
        with mock.patch.dict(os.environ, {"INK_TP_EXACT": "1"}):
            self.assertEqual(self.plan(quality="speed", gpus=1, strict_quality=True).effective_quality, "speed")

    def test_forced_dpas_cannot_be_carried_into_lossless_fallback(self):
        with mock.patch.dict(os.environ, {"INK_TP_EXACT": "1", "INK_NVFP4_DPAS_NONLOSSLESS": "1"}):
            with self.assertRaisesRegex(ValueError, "unset INK_NVFP4_DPAS_NONLOSSLESS"):
                self.plan(quality="speed", gpus=2)
            self.assertEqual(self.plan(quality="speed", gpus=1).effective_quality, "speed")

    def test_server_without_kv_flag_gets_mode_only(self):
        self.write_server(tuple(f for f in SERVER_ARGS if f != "--kv"))
        plan = self.plan(quality="balanced", gpus=2)
        self.assertEqual(arg(plan.command, "--mode"), "balanced")
        self.assertNotIn("--kv", plan.command)

    def test_engine_marker_scan_handles_missing_and_empty_binaries(self):
        empty = self.eng / "bin" / "empty"
        empty.write_bytes(b"")
        for path in (empty, self.eng / "bin" / "missing"):
            with self.subTest(path=path.name):
                self.assertEqual(planner.inkling_engine_mode_support(path), {"tp": False, "one_card": False})
        self.assertEqual(planner.inkling_engine_mode_support(self.eng / "bin" / "b70_engine"),
                         {"tp": True, "one_card": True})


if __name__ == "__main__":
    unittest.main()
