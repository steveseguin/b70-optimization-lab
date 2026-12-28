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
from test_b70 import _free_b70_report  # noqa: E402

TP_MARKER = b"... --mode non-lossless on TP 2/4 (INK_TP_EXACT=1 keeps exact sums) ..."   # Wave-15F build
DPAS_MARKER = b"... mode=%s tp_sums=%s nvfp4_dpas=%s p2p=%s ..."                          # Wave-15L build
WIDE_MARKER = b"... FP16 DPAS enabled for wide NVFP4 experts at 2..512 rows (can change tokens) ..."  # Wave-25F
WIDE_Q8_MARKER = b"... Q8_0 KV enabled for wide Inkling-2 (can change tokens) ..."  # Wave-25G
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
        # A bundle with only the legacy top-level qualities block (balanced/speed unsupported, as
        # make-b70-runtime-release.sh still writes for server.py) and no probed
        # backends.inkling2.qualities, as in pre-Wave-15M releases: the planner must then decide
        # from the engine binary's Wave-15F/15L markers.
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

    def test_legacy_wide_concurrent_profile_has_no_non_lossless_path(self):
        plan = self.plan(quality="balanced", profile="concurrent")
        self.assert_lossless(plan)
        self.assertIn("--slots", plan.command)
        self.assertIn("wide decoding", plan.quality_warning)
        with self.assertRaisesRegex(ValueError, "wide decoding"):
            self.plan(quality="balanced", profile="concurrent", strict_quality=True)

        # A general quality declaration from a single-sequence bundle cannot enable wide DPAS.
        self.write_manifest({"inkling_native_serve": True, "backends": {"inkling2": {"qualities": {
            "speed": {"supported": True}}}}})
        plan = self.plan(quality="speed", slots=2, gpus=1)
        self.assert_lossless(plan)
        self.assertIn("wide decoding", plan.quality_warning)
        with self.assertRaisesRegex(ValueError, "strict-quality"):
            self.plan(quality="speed", slots=2, gpus=1, strict_quality=True)

    def test_wave25f_wide_modes_keep_fp16_kv(self):
        self.write_engine(TP_MARKER + DPAS_MARKER + WIDE_MARKER)
        with self.assertRaisesRegex(ValueError, "Wave-25G"):
            self.plan(quality="balanced", slots=2, gpus=1, kv="q8_0")
        self.assert_lossless(self.plan(profile="concurrent", slots=2))
        for quality in ("balanced", "speed"):
            for opts in (dict(gpus=1, ctx=4096), dict(profile="concurrent", gpus=1)):
                with self.subTest(quality=quality, **opts):
                    plan = self.plan(quality=quality, slots=4, strict_quality=True, **opts)
                    self.assertEqual(plan.effective_quality, quality)
                    self.assertEqual(arg(plan.command, "--mode"), quality)
                    self.assertEqual(arg(plan.command, "--slots"), "4")
                    self.assertEqual(arg(plan.command, "--ctx"), str(opts.get("ctx", 8192)))
                    self.assertEqual(arg(plan.command, "--kv"), "f16")
                    self.assertIn("NVFP4 FP16 DPAS at 2..512 rows", plan.fidelity_badge)
                    self.assertIsNone(plan.quality_warning)
        with mock.patch.dict(os.environ, {"INK_NVFP4_DPAS_NONLOSSLESS": "1"}):
            plan = self.plan(quality="speed", profile="concurrent", slots=2, replicas=2)
            self.assertEqual(plan.effective_quality, "speed")
            self.assertIn("2xB70 DP (1xB70 each)", plan.fidelity_badge)
            with self.assertRaisesRegex(ValueError, "requires --quality balanced"):
                self.plan(profile="concurrent", slots=2)

    def test_wave25g_q8_defaults_only_on_nonlossless_wide_workers(self):
        self.write_engine(TP_MARKER + DPAS_MARKER + WIDE_MARKER + WIDE_Q8_MARKER)
        self.assert_lossless(self.plan(profile="concurrent", slots=4))
        with self.assertRaisesRegex(ValueError, "requires --quality balanced"):
            self.plan(profile="concurrent", slots=4, kv="q8_0")
        for quality in ("balanced", "speed"):
            for opts in (dict(gpus=1), dict(profile="concurrent", replicas=2)):
                for override, expected in ((None, "q8_0"), ("f16", "f16"), ("q8_0", "q8_0")):
                    with self.subTest(quality=quality, kv=override, **opts):
                        plan = self.plan(quality=quality, slots=4, kv=override, strict_quality=True, **opts)
                        self.assertEqual(arg(plan.command, "--mode"), quality)
                        self.assertEqual(plan.command.count("--kv"), 1)
                        self.assertEqual(arg(plan.command, "--kv"), expected)
                        self.assertIn("FP16 KV" if expected == "f16" else "Q8_0 KV", plan.fidelity_badge)
                        self.assertIn("NVFP4 FP16 DPAS", plan.fidelity_badge)
                        self.assertIsNone(plan.quality_warning)
            for opts in (dict(profile="concurrent", slots=1), dict(gpus=1), dict(gpus=2)):
                with self.subTest(quality=quality, **opts):
                    plan = self.plan(quality=quality, **opts)
                    self.assertEqual(arg(plan.command, "--kv"), "f16")
                    with self.assertRaisesRegex(ValueError, "wide worker"):
                        self.plan(quality=quality, kv="q8_0", **opts)

    def test_wave25g_cli_and_daemon_kv_override(self):
        from b70_cli import daemon, main

        self.write_engine(DPAS_MARKER + WIDE_MARKER + WIDE_Q8_MARKER)
        parser = main.build_parser()
        for kv in ("f16", "q8_0"):
            args = parser.parse_args(["serve", self.entry.id, "--quality", "speed", "--slots", "4", "--kv", kv])
            opts = main._opts_from_args(args)
            self.assertEqual(opts.kv, kv)
            ctrl = daemon.DaemonController("127.0.0.1", 8001)
            with mock.patch.object(daemon, "resolve_model", return_value=self.entry), \
                    mock.patch.object(daemon, "run_doctor", return_value=_free_b70_report([0])), \
                    mock.patch.object(daemon, "start_worker") as start, mock.patch.object(ctrl, "status"):
                ctrl.load_model({"model": self.entry.id, "quality": opts.quality, "slots": opts.slots, "kv": opts.kv})
                self.assertEqual(arg(start.call_args.args[0].command, "--kv"), kv)

    def test_wave25g_wide_q8_independent_of_dpas(self):
        for marker, env in ((b"", {}), (WIDE_MARKER, {"INK_NVFP4_DPAS_NONLOSSLESS": "0"}),
                            (WIDE_MARKER, {"B70_INKLING_NV_COMPACT": "0"})):
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                self.write_engine(marker + WIDE_Q8_MARKER)
                plan = self.plan(quality="speed", slots=4, gpus=1, strict_quality=True)
                self.assertEqual(arg(plan.command, "--mode"), "speed")
                self.assertEqual(arg(plan.command, "--kv"), "q8_0")
                self.assertNotIn("DPAS", plan.fidelity_badge)
                self.assertIn("Q8_0 KV (can change tokens)", plan.fidelity_badge)
                self.assert_lossless(self.plan(quality="speed", slots=4, gpus=1, kv="f16"))

    def test_wave25f_wide_dpas_disabled(self):
        self.write_engine(TP_MARKER + DPAS_MARKER + WIDE_MARKER)
        for override in ("INK_NVFP4_DPAS_NONLOSSLESS", "B70_INKLING_NV_COMPACT"):
            for quality in ("balanced", "speed"):
                with self.subTest(override=override, quality=quality), mock.patch.dict(os.environ, {override: "0"}):
                    plan = self.plan(quality=quality, profile="concurrent", slots=2)
                    self.assert_lossless(plan)
                    self.assertEqual(plan.env[override], "0")
                    self.assertIn(override, plan.quality_warning)
                    with self.assertRaisesRegex(ValueError, "strict-quality"):
                        self.plan(quality=quality, profile="concurrent", slots=2, strict_quality=True)
        self.assert_lossless(self.plan(quality="balanced", slots=2, ctx=1))
        self.assertEqual(self.plan(quality="balanced", slots=2, ctx=2).effective_quality, "balanced")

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

    def test_single_slot_concurrent_plan_keeps_one_card_dpas(self):
        # --slots 1 starts the one-sequence worker even under --profile concurrent: DPAS applies (audit P2).
        with mock.patch.dict(os.environ, {"INK_NVFP4_DPAS_NONLOSSLESS": "1"}):
            plan = self.plan(quality="speed", profile="concurrent", slots=1, free_cards=(0,), strict_quality=True)
        self.assertEqual((plan.effective_quality, arg(plan.command, "--mode"), arg(plan.command, "--slots")),
                         ("speed", "speed", "1"))
        self.assertTrue(plan.fidelity_badge.startswith("SPEED | FP16 KV | NVFP4 FP16 DPAS"))
        self.assertTrue(plan.fidelity_badge.endswith("| 1xB70"))
        self.assertIn("single-slot", plan.topology_label)
        # One-card replicas are not a TP group: no partial-sum badge, no TP environment checks.
        with mock.patch.dict(os.environ, {"INK_TP_EXACT": "1", "INK_TP_PLACE": "2"}):
            plan = self.plan(quality="balanced", profile="concurrent", slots=1, replicas=2, free_cards=(0, 1))
        self.assertEqual(plan.effective_quality, "balanced")
        self.assertIn("NVFP4 FP16 DPAS", plan.fidelity_badge)
        self.assertIn("2xB70 DP (1xB70 each)", plan.fidelity_badge)
        # This legacy binary has no wide marker, so a forced DPAS override cannot ride along.
        self.assert_lossless(self.plan(quality="speed", profile="concurrent", slots=2, free_cards=(0,)))
        with mock.patch.dict(os.environ, {"INK_NVFP4_DPAS_NONLOSSLESS": "1"}):
            with self.assertRaisesRegex(ValueError, "wide decoding"):
                self.plan(quality="speed", profile="concurrent", slots=2, free_cards=(0,))

    def test_ink_tp_exact_parsed_like_native_atoi(self):
        for raw, value in (("0", 0), ("1", 1), ("01", 1), ("00", 0), (" 1", 1), ("\t-2x", -2), ("+3", 3),
                           ("abc", 0), ("0x1", 0), ("", 0), ("-", 0), ("+", 0), (" ", 0)):
            with self.subTest(raw=raw):
                self.assertEqual(planner._c_atoi(raw), value)
        for raw in ("01", " 1", "2"):   # nonzero: exact sums, no partial-sum speed path
            with self.subTest(raw=raw), mock.patch.dict(os.environ, {"INK_TP_EXACT": raw}):
                plan = self.plan(quality="speed", gpus=2)
                self.assert_lossless(plan)
                self.assertIn(f"INK_TP_EXACT={raw} keeps exact", plan.quality_warning)
                with self.assertRaisesRegex(ValueError, "strict-quality"):
                    self.plan(quality="speed", gpus=2, strict_quality=True)
        for raw in ("00", "abc", "-0"):  # atoi == 0: explicit partial sums
            with self.subTest(raw=raw), mock.patch.dict(os.environ, {"INK_TP_EXACT": raw}):
                self.assertEqual(self.plan(quality="speed", gpus=2, strict_quality=True).effective_quality, "speed")
                with self.assertRaisesRegex(ValueError, "cannot run --mode lossless"):
                    self.plan(gpus=2)   # native refuses explicit partial sums under lossless

    def test_ink_tp_place_matches_native_placement(self):
        refused = (
            ({"INK_TP_EXACT": "0", "INK_TP_PLACE": "2"}, 2, "INK_TP_PLACE=2 needs exact sums"),
            ({"INK_TP_EXACT": "0", "INK_TP_PLACE": "2"}, 4, "INK_TP_PLACE=2 needs exact sums"),
            ({"INK_TP_EXACT": "0", "INK_TP_PLACE": "/x/table.txt"}, 2, "needs exact sums"),
        )
        for env, gpus, message in refused:
            for quality in ("lossless", "balanced", "speed"):
                expected = message
                if quality == "lossless" and env.get("INK_TP_EXACT") == "0":
                    expected = "cannot run --mode lossless"   # native checks the sum mode before the placement
                with self.subTest(env=env, gpus=gpus, quality=quality), mock.patch.dict(os.environ, env):
                    with self.assertRaisesRegex(ValueError, expected):
                        self.plan(quality=quality, gpus=gpus)
                    if quality == "speed":
                        with self.assertRaisesRegex(ValueError, expected):
                            self.plan(quality=quality, gpus=gpus, strict_quality=True)
        fallback = (({"INK_TP_PLACE": "2"}, 2, "INK_TP_PLACE"), ({"INK_TP_PLACE": "2"}, 4, "INK_TP_PLACE"),
                    ({"INK_TP_PLACE": "/x/table.txt"}, 2, "INK_TP_PLACE"),
                    ({"INK_TP_PLACE": "/x/table.txt"}, 4, "INK_TP_PLACE"),
                    ({"INK_TP_EXACT": "1", "INK_TP_PLACE": "2"}, 2, "INK_TP_EXACT=1"),
                    ({"INK_TP_EXACT": "1", "INK_TP_PLACE": "2"}, 4, "INK_TP_EXACT=1"),
                    ({"INK_TP_REPLICATED": "1", "INK_TP_PLACE": "2"}, 4, "INK_TP_REPLICATED"))
        for env, gpus, word in fallback:   # exact sums with a usable placement: honest lossless fallback
            with self.subTest(env=env, gpus=gpus), mock.patch.dict(os.environ, env):
                plan = self.plan(quality="speed", gpus=gpus)
                self.assert_lossless(plan)
                self.assertIn(word, plan.quality_warning)
                self.assert_lossless(self.plan(gpus=gpus))
        for place in ("0", "1"):           # placements partial sums admit
            with self.subTest(place=place), mock.patch.dict(os.environ, {"INK_TP_PLACE": place}):
                for gpus in (2, 4):
                    self.assertEqual(self.plan(quality="speed", gpus=gpus, strict_quality=True).effective_quality,
                                     "speed")

    def test_dpas_override_values_match_native(self):
        with mock.patch.dict(os.environ, {"INK_NVFP4_DPAS_NONLOSSLESS": "yes"}):
            with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                self.plan(quality="speed", gpus=1)
        with mock.patch.dict(os.environ, {"INK_NVFP4_DPAS_NONLOSSLESS": "1"}):
            with self.assertRaisesRegex(ValueError, "requires --quality balanced"):
                self.plan(gpus=1)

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
                self.assertEqual(planner.inkling_engine_mode_support(path),
                                 {"tp": False, "one_card": False, "wide": False, "wide_q8": False})
        engine = self.eng / "bin" / "b70_engine"
        self.assertEqual(planner.inkling_engine_mode_support(engine),
                         {"tp": True, "one_card": True, "wide": False, "wide_q8": False})
        self.write_engine(WIDE_MARKER)
        self.assertEqual(planner.inkling_engine_mode_support(engine),
                         {"tp": False, "one_card": False, "wide": True, "wide_q8": False})
        self.write_engine(WIDE_Q8_MARKER)
        self.assertEqual(planner.inkling_engine_mode_support(engine),
                         {"tp": False, "one_card": False, "wide": False, "wide_q8": True})


if __name__ == "__main__":
    unittest.main()
