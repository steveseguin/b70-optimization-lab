#!/usr/bin/env python3
"""End-to-end CLI -> daemon -> planner -> universal_server.py -> EngineWorker launch-contract tests.

Drives the real b70_cli parser, DaemonController.load_model, build_launch_plan, and
arcane/serve/universal_server.py's real ArgumentParser, validators, and EngineWorker argv
builder (zero parser mocks) across flagship catalog models to guarantee zero unrecognized
arguments, zero silent flag drops, and intact fail-closed refusals.
"""

from __future__ import annotations

import contextlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_DIR = REPO_ROOT / "cli"
SERVE_DIR = REPO_ROOT / "arcane" / "serve"
for _p in (str(CLI_DIR), str(SERVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import universal_server as us  # noqa: E402
from b70_cli import catalog, daemon, downloader, hardware, main, planner  # noqa: E402


def _write_gguf(path: Path, arch: str, name: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    kvs: list[tuple[bytes, bytes]] = [(b"general.architecture", arch.encode("utf-8"))]
    if name:
        kvs.append((b"general.name", name.encode("utf-8")))
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kvs))
    for k, v in kvs:
        buf += struct.pack("<Q", len(k)) + k
        buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
        buf += struct.pack("<Q", len(v)) + v
    buf += b"\x00" * 64
    path.write_bytes(bytes(buf))
    return path


def _free_b70_report(cards: list[int]) -> hardware.DoctorReport:
    return hardware.DoctorReport(
        os_name="Linux",
        glibc_version="2.35",
        glibc_ok=True,
        b70_count=len(cards),
        free_b70_cards=list(cards),
        supported_arc_count=len(cards),
        free_supported_arc_cards=list(cards),
    )


def _extract_us_argv(cmd: list[str]) -> list[str]:
    idx = next(i for i, tok in enumerate(cmd) if tok.endswith("universal_server.py"))
    return cmd[idx + 1 :]


def _flag_value(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else None


def _build_engine_cmd_from_us_args(args: Any, arch: str) -> list[str]:
    """Run universal_server.py's real validation + EngineWorker argv construction without spawning a child."""
    card_groups = us.parse_replica_card_groups(
        card=args.card, cards=args.cards, replicas=args.replicas, replica_cards=args.replica_cards,
    )
    us.validate_dflash_args(args.dflash, args.dflash_spec, args.mtp, args.slots, args.mtp_weights)
    us.validate_inkling_args(
        args.draft, args.vision, args.dflash, args.dflash_spec, args.mtp, args.slots,
        spec_max=us.MUSE_DFLASH_SPEC_MAX if arch == "muse-glimmer" else 7,
    )
    us.validate_lookup_args(args.lookup, args.slots, args.dflash, args.draft, args.mtp)
    us.validate_minicpmo_omni_args(
        args.audio, args.tts, args.token2wav,
        arch=arch, card_groups=card_groups, slots=args.slots,
        draft=args.draft, dflash=args.dflash, dflash_spec=args.dflash_spec,
        mtp=args.mtp, lookup=args.lookup,
    )
    model_is_minicpmo55 = us.is_minicpmo55_model(args.model, args.vision, args.model_name)
    eff_mode, eff_kv = us.resolve_mode_kv(args.mode, args.kv, arch, minicpmo55=model_is_minicpmo55)
    if arch == "muse-glimmer":
        us.validate_muse_args(
            card_groups, args.slots, args.dflash, args.mtp, args.mtp_adaptive,
            args.draft, args.dflash_spec, mtp_tau=args.mtp_tau, mtp_tau_cum=args.mtp_tau_cum,
            mtp_weights=args.mtp_weights,
        )
    if arch == "deepseek41":
        us.validate_deepseek41_args(
            card_groups, args.slots, args.dflash, args.mtp, args.lookup, args.draft,
            args.dflash_spec, xeh=args.xeh, prefill_borrow=args.prefill_borrow,
        )
    us.validate_decode_wire(args.decode_wire, eff_mode)
    us.validate_p2p_mode(args.p2p)

    # Instantiate EngineWorker up to subprocess.Popen to verify the real b70_engine argv!
    captured_cmd: list[str] = []

    class _StopAfterPopen(RuntimeError):
        pass

    def _fake_popen(cmd, *pargs, **pkwargs):
        captured_cmd.extend(cmd)
        raise _StopAfterPopen()

    first_group = card_groups[0]
    first_card = int(first_group.split(",")[0])
    with mock.patch.object(us.subprocess, "Popen", side_effect=_fake_popen):
        try:
            us.EngineWorker(
                args.engine_bin,
                args.on_card or None,
                first_card,
                first_group,
                args.model,
                args.ctx,
                eff_kv,
                mtp=args.mtp,
                slots=args.slots,
                ple=args.ple,
                mtp_weights=args.mtp_weights,
                mtp_adaptive=args.mtp_adaptive,
                mtp_tau=args.mtp_tau,
                mtp_tau_cum=args.mtp_tau_cum,
                dflash=args.dflash,
                dflash_spec=args.dflash_spec,
                mode=eff_mode,
                speed_topk=args.speed_topk,
                speed_delta=args.speed_delta,
                decode_wire=args.decode_wire,
                p2p=args.p2p,
                embed_host=args.embed_host,
                moe_host_gb=args.moe_host_gb,
                xeh=args.xeh,
                prefill_borrow=args.prefill_borrow,
                draft=args.draft,
                vision=args.vision,
                audio=args.audio,
                tts=args.tts,
                token2wav=args.token2wav,
                lookup=args.lookup,
                prefix_cache_dir=args.prefix_cache_dir,
                prefix_cache_max_bytes=args.prefix_cache_max_bytes,
            )
        except _StopAfterPopen:
            pass
    if not captured_cmd:
        raise AssertionError("EngineWorker did not construct a b70_engine command")
    return captured_cmd


class TestCliServerLaunchContract(unittest.TestCase):
    """Real end-to-end launch-contract verification across flagship catalog models."""

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory(prefix="b70_launch_contract_")
        cls.root = Path(cls._td.name)
        cls.b70_home = cls.root / "b70_home"
        cls.b70_home.mkdir()
        cls.eng_dir = cls.root / "engine"
        (cls.eng_dir / "bin").mkdir(parents=True)
        (cls.eng_dir / "serve").mkdir(parents=True)

        real_us_bytes = (SERVE_DIR / "universal_server.py").read_bytes()
        cls.server_py = cls.eng_dir / "serve" / "universal_server.py"
        cls.server_py.write_bytes(real_us_bytes)

        exe_name = "b70_engine.exe" if os.name == "nt" else "b70_engine"
        cls.engine_bin = cls.eng_dir / "bin" / exe_name
        markers = (
            b"b70_engine\x00deepseek41\x00deepseek41 --kv fp4\x00B70_DSV41_WIDE64\x00"
            b"DeepSeek41: --slots must be in 1..32 (B70_DSV41_WIDE64=0), 1..64\x00"
            b"muse-glimmer\x00muse-glimmer-dflash2\x00muse-glimmer-wide16\x00"
            b"Muse Glimmer: --slots must be in 1..16\x00"
            b"INK_WIDE_Q4_KV\x00--lookup\x00--prompt-lookup\x00"
            b"lfm3\x00lfm2\x00lfm2moe\x00gemma4\x00qwen35\x00qwen35moe\x00qwen4exp\x00"
            b"minicpm5\x00inkling2\x00--audio\x00--tts\x00--token2wav\x00"
            b"B70_MTP_WEIGHTS\x00--vision\x00"
        )
        cls.engine_bin.write_bytes(markers)
        cls.engine_bin.chmod(0o755)
        (cls.eng_dir / "manifest.json").write_text(
            json.dumps({
                "inkling_native_serve": True,
                "capabilities": {"muse_max_slots": 16, "deepseek41_max_slots": 64},
            }),
            encoding="utf-8",
        )

        cls.report = _free_b70_report(list(range(8)))
        cls.ap = us.build_arg_parser()
        cls.by_id = {e.id: e for e in catalog.built_in_catalog()}

        # Build synthetic GGUF checkpoints + sidecars for every flagship model.
        cls.models: dict[str, tuple[catalog.ModelEntry, str, list[int]]] = {}
        flagship_specs = [
            ("deepseek-v4.1-flash", "deepseek41", [0, 1, 2, 3, 4, 5]),
            ("muse-glimmer-1.5-30b", "muse-glimmer", [0]),
            ("minicpm-o-5.5", "qwen35moe", [0]),
            ("qwen3.5-9b", "qwen35", [0]),
            ("qwen3.8-27b-q4km", "qwen35", [0]),
            ("qwen4-35b-a3b", "qwen4exp", [0]),
            ("inkling-2-mini", "inkling2_loop", [0]),
            ("lfm2.5-8b-a1b", "lfm2moe", [0]),
            ("lfm2.5-24b-a2b", "lfm2moe", [0]),
            ("gemma-4-12b", "gemma4", [0]),
            ("gemma-4-26b-a4b", "gemma4", [0]),
        ]
        for mid, arch, cards in flagship_specs:
            base = cls.by_id[mid]
            mdir = cls.root / "models" / mid
            gguf = _write_gguf(mdir / f"{mid}.gguf", arch, name=base.name)
            vision_path = None
            if mid == "minicpm-o-5.5":
                vp = _write_gguf(mdir / "vision" / "MiniCPM-o-5_5-vision-F16.gguf", "clip")
                vision_path = str(vp)
                cls.minicpmo_audio = _write_gguf(mdir / "audio" / "MiniCPM-o-5_5-audio-F16.gguf", "clip")
                cls.minicpmo_tts = _write_gguf(mdir / "tts" / "MiniCPM-o-5_5-tts-F16.gguf", "tts")
                cls.minicpmo_tts_projector = _write_gguf(mdir / "tts" / "MiniCPM-o-5_5-projector-F16.gguf", "tts")
                cls.minicpmo_t2w_dir = mdir / "token2wav-gguf"
                for fname in ("encoder.gguf", "flow_matching.gguf", "flow_extra.gguf", "causal_hift.gguf", "prompt_cache.gguf"):
                    _write_gguf(cls.minicpmo_t2w_dir / fname, "t2w")
            entry = catalog.ModelEntry(**{**base.__dict__, "local_path": str(gguf), "vision_path": vision_path})
            cls.models[mid] = (entry, arch, cards)

        # Synthetic DFlash-2 directory for Qwen4 and DSpark/MTP drafters.
        cls.qwen4_dflash_dir = cls.root / "drafters" / "qwen4_dflash2"
        cls.qwen4_dflash_dir.mkdir(parents=True)
        (cls.qwen4_dflash_dir / "config.json").write_text(
            json.dumps({
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 5,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 248320,
                "sliding_window": 2048,
                "block_size": 16,
            }),
            encoding="utf-8",
        )
        (cls.qwen4_dflash_dir / "model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
        cls.muse_draft = _write_gguf(cls.root / "drafters" / "muse-dflash2.gguf", "muse-glimmer")
        cls.dspark_draft = _write_gguf(cls.root / "drafters" / "dspark-DeepSeek-V4.1.gguf", "deepseek41")
        cls.qwen38_draft = _write_gguf(cls.root / "drafters" / "mtp-Qwen3.8-27B-Q4_0.gguf", "qwen35")

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def _env_and_patches(self):
        fake_b70s = [
            hardware.GpuInfo(
                index=i,
                pci_slot=f"0000:{i + 1:02x}:00.0",
                vendor="0x8086",
                device="0xe220",
                name="Intel Arc Pro B70",
                is_b70=True,
                vram_gib=32.0,
                busy=False,
            )
            for i in range(8)
        ]
        return [
            mock.patch.dict(os.environ, {"B70_HOME": str(self.b70_home), "B70_ENGINE_DIR": str(self.eng_dir)}),
            mock.patch.object(downloader, "_advertises_arch", return_value=True),
            mock.patch.object(planner, "detect_intel_gpus", return_value=fake_b70s),
        ]

    def _plan_and_verify(self, entry: catalog.ModelEntry, arch: str, opts: planner.LaunchOptions):
        with contextlib.ExitStack() as stack:
            for p in self._env_and_patches():
                stack.enter_context(p)
            plan = planner.build_launch_plan(entry, opts, list(range(8)))
        us_argv = _extract_us_argv(plan.command)
        parsed = self.ap.parse_args(us_argv)
        engine_cmd = _build_engine_cmd_from_us_args(parsed, arch)
        return plan, us_argv, parsed, engine_cmd

    def test_flagship_matrix_real_parser_and_engine_argv(self):
        """Every flagship catalog model x quality x KV x slots passes universal_server.py's real parser & validators."""
        accepted = 0
        refused = 0
        for mid, (entry, arch, cards) in self.models.items():
            for qual in ("lossless", "balanced", "speed"):
                for kv in (None, "f16", "q8_0", "fp4"):
                    for slots in (1, 8, 32, 64):
                        extra: dict[str, Any] = {}
                        if mid == "minicpm-o-5.5" and slots == 1:
                            extra["use_vision"] = "auto"
                        opts = planner.LaunchOptions(quality=qual, kv=kv, slots=slots, cards=cards, **extra)
                        with contextlib.ExitStack() as stack:
                            for p in self._env_and_patches():
                                stack.enter_context(p)
                            try:
                                plan = planner.build_launch_plan(entry, opts, list(range(8)))
                            except ValueError:
                                refused += 1
                                continue
                        with self.subTest(model=mid, quality=qual, kv=kv, slots=slots):
                            us_argv = _extract_us_argv(plan.command)
                            parsed = self.ap.parse_args(us_argv)
                            engine_cmd = _build_engine_cmd_from_us_args(parsed, arch)
                            self.assertEqual(parsed.slots, slots)
                            if slots > 1:
                                self.assertEqual(_flag_value(engine_cmd, "--slots"), str(slots))
                            if kv is not None:
                                expected_eng_kv = "q8" if kv == "q8_0" else kv
                                self.assertEqual(_flag_value(engine_cmd, "--kv"), expected_eng_kv)
                            accepted += 1
        self.assertGreaterEqual(accepted, 90)
        self.assertGreater(refused, 0)

    def test_minicpmo55_vision_and_omni_end_to_end_plumbing(self):
        """MiniCPM-o 5.5 keeps FP16 KV default, --max-slice-nums 9 default, and plumbs all 4 --omni towers to b70_engine."""
        entry, arch, cards = self.models["minicpm-o-5.5"]

        # 1. Vision-only Balanced keeps --kv f16 and --max-slice-nums 9 (never silently drops to Q8 or <9 slices).
        plan_v, us_argv_v, parsed_v, eng_v = self._plan_and_verify(
            entry, arch, planner.LaunchOptions(quality="balanced", use_vision="auto", cards=cards),
        )
        self.assertEqual(parsed_v.mode, "balanced")
        self.assertEqual(parsed_v.kv, "f16")
        self.assertEqual(parsed_v.max_slice_nums, 9)
        self.assertEqual(_flag_value(eng_v, "--kv"), "f16")
        self.assertEqual(_flag_value(eng_v, "--vision"), str(Path(entry.vision_path).resolve()))
        for absent in ("--audio", "--tts", "--token2wav"):
            self.assertNotIn(absent, us_argv_v)
            self.assertNotIn(absent, eng_v)

        # 2. --omni plumbs --vision, --audio, --tts, --token2wav AND --max-slice-nums all the way to EngineWorker!
        plan_o, us_argv_o, parsed_o, eng_o = self._plan_and_verify(
            entry, arch, planner.LaunchOptions(
                quality="balanced", use_vision="auto", use_omni=True, max_slice_nums=4, cards=cards,
            ),
        )
        self.assertEqual(parsed_o.kv, "f16")
        self.assertEqual(parsed_o.max_slice_nums, 4)
        self.assertEqual(parsed_o.vision, str(Path(entry.vision_path).resolve()))
        self.assertEqual(parsed_o.audio, str(self.minicpmo_audio.resolve()))
        self.assertEqual(parsed_o.tts, str(self.minicpmo_tts.resolve()))
        self.assertEqual(parsed_o.token2wav, str(self.minicpmo_t2w_dir.resolve()))
        self.assertEqual(_flag_value(eng_o, "--vision"), str(Path(entry.vision_path).resolve()))
        self.assertEqual(_flag_value(eng_o, "--audio"), str(self.minicpmo_audio.resolve()))
        self.assertEqual(_flag_value(eng_o, "--tts"), str(self.minicpmo_tts.resolve()))
        self.assertEqual(_flag_value(eng_o, "--token2wav"), str(self.minicpmo_t2w_dir.resolve()))
        self.assertIn("omni", plan_o.topology_label)

        # 3. Verify parsed.max_slice_nums plumbs into universal_server.py request default handling.
        self.assertEqual(us._request_max_slice_nums({}, default=parsed_o.max_slice_nums), 4)
        self.assertEqual(us._request_max_slice_nums({"max_slice_nums": 7}, default=parsed_o.max_slice_nums), 7)

        # 4. Explicit --kv q8_0 opt-in in balanced reaches b70_engine as --kv q8; lossless + q8_0 refused.
        _, _, parsed_q8, eng_q8 = self._plan_and_verify(
            entry, arch, planner.LaunchOptions(quality="balanced", kv="q8_0", use_vision="auto", cards=cards),
        )
        self.assertEqual(parsed_q8.kv, "q8_0")
        self.assertEqual(_flag_value(eng_q8, "--kv"), "q8")

    def test_fail_closed_refusals_across_planner_and_server(self):
        """Lossless + lossy KV, missing --omni sidecars, --omni multi-card/multi-slot, and legacy server all fail closed."""
        dsv_entry, _, dsv_cards = self.models["deepseek-v4.1-flash"]
        muse_entry, _, muse_cards = self.models["muse-glimmer-1.5-30b"]
        mc_entry, _, mc_cards = self.models["minicpm-o-5.5"]

        with contextlib.ExitStack() as stack:
            for p in self._env_and_patches():
                stack.enter_context(p)
            # Lossless + fp4/q8_0 refused fail-closed.
            with self.assertRaises(ValueError):
                planner.build_launch_plan(dsv_entry, planner.LaunchOptions(quality="lossless", kv="fp4", cards=dsv_cards), list(range(8)))
            with self.assertRaises(ValueError):
                planner.build_launch_plan(dsv_entry, planner.LaunchOptions(quality="balanced", kv="q8_0", cards=dsv_cards), list(range(8)))
            with self.assertRaises(ValueError):
                planner.build_launch_plan(muse_entry, planner.LaunchOptions(quality="lossless", kv="q8_0", cards=muse_cards), list(range(8)))
            with self.assertRaises(ValueError):
                planner.build_launch_plan(mc_entry, planner.LaunchOptions(quality="lossless", kv="q8_0", use_vision="auto", cards=mc_cards), list(range(8)))

            # --omni with --no-vision, --slots > 1, or multi-card TP refused fail-closed.
            with self.assertRaises(ValueError):
                planner.build_launch_plan(mc_entry, planner.LaunchOptions(quality="balanced", use_vision=False, use_omni=True, cards=mc_cards), list(range(8)))
            with self.assertRaises(ValueError):
                planner.build_launch_plan(mc_entry, planner.LaunchOptions(quality="balanced", use_omni=True, slots=4, cards=mc_cards), list(range(8)))
            with self.assertRaises(ValueError):
                planner.build_launch_plan(mc_entry, planner.LaunchOptions(quality="balanced", use_omni=True, cards=[0, 1]), list(range(8)))

            # Missing --omni sidecars refused with actionable b70 pull hint.
            tmp_dir = self.root / "missing_omni"
            missing_gguf = _write_gguf(tmp_dir / "MiniCPM-o-5_5-Q4_K_M.gguf", "qwen35moe", name="MiniCPM-o 5.5")
            missing_vis = _write_gguf(tmp_dir / "vision" / "MiniCPM-o-5_5-vision-F16.gguf", "clip")
            missing_entry = catalog.ModelEntry(**{**mc_entry.__dict__, "local_path": str(missing_gguf), "vision_path": str(missing_vis)})
            with self.assertRaises(ValueError) as ctx:
                planner.build_launch_plan(
                    missing_entry,
                    planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, cards=[0]),
                    list(range(8)),
                )
            self.assertIn("b70 pull minicpm-o-5.5 --omni", str(ctx.exception))

            # Legacy universal_server.py missing --audio/--tts/--token2wav MUST fail closed (never silently drop!).
            legacy_eng = self.root / "legacy_engine"
            (legacy_eng / "bin").mkdir(parents=True, exist_ok=True)
            (legacy_eng / "serve").mkdir(parents=True, exist_ok=True)
            (legacy_eng / "bin" / self.engine_bin.name).write_bytes(self.engine_bin.read_bytes())
            (legacy_eng / "serve" / "universal_server.py").write_text(
                'import argparse\nap=argparse.ArgumentParser()\nap.add_argument("--mode")\nap.add_argument("--vision")\nap.add_argument("--max-slice-nums")\n',
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"B70_ENGINE_DIR": str(legacy_eng)}):
                with self.assertRaisesRegex(ValueError, "does not support --audio for --omni"):
                    planner.build_launch_plan(
                        mc_entry,
                        planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, cards=[0]),
                        list(range(8)),
                    )

        # universal_server.py validator itself refuses invalid --audio/--tts/--token2wav combinations.
        with self.assertRaises(ValueError):
            us.validate_minicpmo_omni_args("a.gguf", "", "", arch="gemma4", card_groups=["0"], slots=1)
        with self.assertRaises(ValueError):
            us.validate_minicpmo_omni_args("a.gguf", "", "", arch="qwen35moe", card_groups=["0"], slots=2)
        with self.assertRaises(ValueError):
            us.validate_minicpmo_omni_args("", "t.gguf", "", arch="qwen35moe", card_groups=["0,1"], slots=1)
        with self.assertRaises(ValueError):
            us.validate_minicpmo_omni_args("a.gguf", "", "", arch="qwen35moe", card_groups=["0"], slots=1, draft="d.gguf")
        with self.assertRaises(ValueError):
            us.validate_minicpmo_omni_args("--evil", "", "", arch="qwen35moe", card_groups=["0"], slots=1)

    def test_zero_silent_drops_cli_daemon_planner_server_engine(self):
        """Flags parsed by b70 CLI survive daemon.load_model -> planner -> universal_server -> EngineWorker intact."""
        cli_parser = main.build_parser()

        # Case A: MiniCPM-o 5.5 --omni + --max-slice-nums + --kv + --tool-dialect + --ctx through CLI -> daemon -> server -> engine
        mc_entry, mc_arch, _ = self.models["minicpm-o-5.5"]
        args = cli_parser.parse_args([
            "serve", "minicpm-o-5.5",
            "--quality", "balanced",
            "--kv", "f16",
            "--omni",
            "--max-slice-nums", "6",
            "--tool-dialect", "chatml_qwen",
            "--ctx", "16384",
            "--cards", "0",
        ])
        opts_cli = main._opts_from_args(args)
        payload = {
            "model": "minicpm-o-5.5",
            "quality": opts_cli.quality,
            "kv": opts_cli.kv,
            "use_vision": opts_cli.use_vision,
            "use_omni": opts_cli.use_omni,
            "max_slice_nums": opts_cli.max_slice_nums,
            "tool_dialect": opts_cli.tool_dialect,
            "ctx": opts_cli.ctx,
            "cards": opts_cli.cards,
        }

        built_plans: list[planner.LaunchPlan] = []
        real_build = planner.build_launch_plan

        def _capture_build(entry, opts, free_cards=None):
            plan = real_build(entry, opts, free_cards=list(range(8)) if free_cards is None else free_cards)
            built_plans.append(plan)
            return plan

        ctrl = daemon.DaemonController("127.0.0.1", 8001)

        def _fake_start(plan, **_kw):
            h = mock.Mock()
            h.plan = plan
            h.started_at = 0.0
            h.base_url.return_value = "http://127.0.0.1:18200"
            h.ctxkeeper_url.return_value = None
            h.process.pid = 4242
            h.log_path = self.b70_home / "worker.log"
            h.health_details = {}
            return h

        with contextlib.ExitStack() as stack:
            for p in self._env_and_patches():
                stack.enter_context(p)
            stack.enter_context(mock.patch.object(daemon, "run_doctor", return_value=self.report))
            stack.enter_context(mock.patch.object(daemon, "discover_models", return_value=[mc_entry]))
            stack.enter_context(mock.patch.object(daemon, "resolve_model", return_value=mc_entry))
            stack.enter_context(mock.patch.object(daemon, "pick_free_port", return_value=18200))
            stack.enter_context(mock.patch.object(daemon, "build_launch_plan", side_effect=_capture_build))
            stack.enter_context(mock.patch.object(daemon, "start_worker", side_effect=_fake_start))
            ctrl.load_model(payload)

        self.assertEqual(len(built_plans), 1)
        us_argv = _extract_us_argv(built_plans[0].command)
        parsed = self.ap.parse_args(us_argv)
        eng_cmd = _build_engine_cmd_from_us_args(parsed, mc_arch)
        self.assertEqual(parsed.mode, "balanced")
        self.assertEqual(parsed.kv, "f16")
        self.assertEqual(parsed.max_slice_nums, 6)
        self.assertEqual(parsed.tool_dialect, "chatml_qwen")
        self.assertEqual(parsed.ctx, 16384)
        self.assertEqual(parsed.audio, str(self.minicpmo_audio.resolve()))
        self.assertEqual(parsed.tts, str(self.minicpmo_tts.resolve()))
        self.assertEqual(parsed.token2wav, str(self.minicpmo_t2w_dir.resolve()))
        self.assertEqual(_flag_value(eng_cmd, "--ctx"), "16384")
        self.assertEqual(_flag_value(eng_cmd, "--kv"), "f16")
        self.assertEqual(_flag_value(eng_cmd, "--audio"), str(self.minicpmo_audio.resolve()))
        self.assertEqual(_flag_value(eng_cmd, "--tts"), str(self.minicpmo_tts.resolve()))
        self.assertEqual(_flag_value(eng_cmd, "--token2wav"), str(self.minicpmo_t2w_dir.resolve()))

        # Case B: DeepSeek-V4.1 balanced + --kv fp4 + --slots 64 + --tool-dialect deepseek_dsml through daemon
        dsv_entry_base, dsv_arch, dsv_cards = self.models["deepseek-v4.1-flash"]
        # Size a 6-card B70 Q4 checkpoint (~154 GiB total -> ~25.7 GiB/card) so 64-slot FP4 KV fits cleanly.
        dsv_entry = catalog.ModelEntry(**{**dsv_entry_base.__dict__, "size_bytes": 154 * 1024**3})
        built_plans.clear()
        with contextlib.ExitStack() as stack:
            for p in self._env_and_patches():
                stack.enter_context(p)
            stack.enter_context(mock.patch.object(daemon, "run_doctor", return_value=self.report))
            stack.enter_context(mock.patch.object(daemon, "discover_models", return_value=[dsv_entry]))
            stack.enter_context(mock.patch.object(daemon, "resolve_model", return_value=dsv_entry))
            stack.enter_context(mock.patch.object(daemon, "pick_free_port", return_value=18201))
            stack.enter_context(mock.patch.object(daemon, "build_launch_plan", side_effect=_capture_build))
            stack.enter_context(mock.patch.object(daemon, "start_worker", side_effect=_fake_start))
            ctrl.load_model({
                "model": "deepseek-v4.1-flash",
                "quality": "balanced",
                "kv": "fp4",
                "slots": 64,
                "ctx": 8192,
                "tool_dialect": "deepseek_dsml",
                "cards": dsv_cards,
            })
        us_argv_d = _extract_us_argv(built_plans[0].command)
        parsed_d = self.ap.parse_args(us_argv_d)
        eng_d = _build_engine_cmd_from_us_args(parsed_d, dsv_arch)
        self.assertEqual((parsed_d.mode, parsed_d.kv, parsed_d.slots, parsed_d.tool_dialect), ("balanced", "fp4", 64, "deepseek_dsml"))
        self.assertEqual((_flag_value(eng_d, "--kv"), _flag_value(eng_d, "--slots")), ("fp4", "64"))

        # Case C: Qwen4 --dflash + --dflash-spec + --slots 8, Muse --draft + --spec 5, DeepSeek --draft + --spec 4
        q4_entry, q4_arch, q4_cards = self.models["qwen4-35b-a3b"]
        _, _, parsed_q4, eng_q4 = self._plan_and_verify(
            q4_entry, q4_arch,
            planner.LaunchOptions(
                quality="speed", slots=8, cards=q4_cards,
                dflash=str(self.qwen4_dflash_dir), dflash_spec=6, tool_dialect="chatml_qwen",
            ),
        )
        self.assertEqual((parsed_q4.mode, parsed_q4.slots, parsed_q4.dflash_spec, parsed_q4.tool_dialect), ("speed", 8, 6, "chatml_qwen"))
        self.assertEqual(_flag_value(eng_q4, "--dflash"), str(self.qwen4_dflash_dir.resolve()))
        self.assertEqual(_flag_value(eng_q4, "--spec"), "6")

        muse_entry, muse_arch, muse_cards = self.models["muse-glimmer-1.5-30b"]
        _, _, parsed_m, eng_m = self._plan_and_verify(
            muse_entry, muse_arch,
            planner.LaunchOptions(
                quality="balanced", kv="q8_0", slots=1, cards=muse_cards,
                draft=str(self.muse_draft), spec=5, tool_dialect="muse_atem",
            ),
        )
        self.assertEqual((parsed_m.kv, parsed_m.dflash_spec, parsed_m.tool_dialect), ("q8_0", 5, "muse_atem"))
        self.assertEqual((_flag_value(eng_m, "--draft"), _flag_value(eng_m, "--spec"), _flag_value(eng_m, "--kv")),
                         (str(self.muse_draft.resolve()), "5", "q8"))

        _, _, parsed_ds, eng_ds = self._plan_and_verify(
            dsv_entry, dsv_arch,
            planner.LaunchOptions(
                quality="balanced", slots=1, cards=dsv_cards,
                draft=str(self.dspark_draft), spec=4, tool_dialect="deepseek_dsml",
            ),
        )
        self.assertEqual((parsed_ds.kv, parsed_ds.dflash_spec), ("f16", 4))
        self.assertEqual((_flag_value(eng_ds, "--draft"), _flag_value(eng_ds, "--spec")),
                         (str(self.dspark_draft.resolve()), "4"))

    def test_omni_pull_discover_plan_health_status_and_realtime_capabilities(self):
        """Full chain: b70 pull --omni -> discover_models -> cmd_list -> planner -> /health -> cmd_ps & /v1/realtime."""
        import io
        import threading
        import urllib.request
        from http.server import ThreadingHTTPServer

        pull_home = self.root / "pull_omni_home"
        pull_home.mkdir()

        def _fake_download(_url, dest: Path, **_kw):
            arch = "qwen35moe" if "Q4_K_M" in dest.name else "clip"
            name = "MiniCPM-o 5.5" if "Q4_K_M" in dest.name else None
            _write_gguf(dest, arch, name=name)

        base_entry = next(e for e in catalog.built_in_catalog() if e.id == "minicpm-o-5.5")
        with (
            mock.patch.dict(os.environ, {"B70_HOME": str(pull_home), "B70_ENGINE_DIR": str(self.eng_dir)}),
            mock.patch.object(downloader, "download_file", side_effect=_fake_download),
        ):
            pulled = downloader.pull_model(
                base_entry, include_vision=True, include_audio=True, include_tts=True,
            )
            self.assertTrue(pulled.local_path and Path(pulled.local_path).is_file())
            self.assertTrue(pulled.vision_path and Path(pulled.vision_path).is_file())

            # Discover from disk via real catalog.discover_models() and render b70 list.
            discovered = catalog.discover_models()
            mc = next(e for e in discovered if e.id == "minicpm-o-5.5")
            self.assertTrue(mc.local_path and Path(mc.local_path).is_file())
            self.assertTrue(mc.vision_path and Path(mc.vision_path).is_file())

            buf_list = io.StringIO()
            with contextlib.redirect_stdout(buf_list):
                rc = main.cmd_list(main.build_parser().parse_args(["list"]))
            self.assertEqual(rc, 0)
            list_out = buf_list.getvalue()
            self.assertIn("minicpm-o-5.5", list_out)
            self.assertIn("(vision, omni)", list_out)

            # Plan --omni --max-slice-nums 7 -> parse via real universal_server parser -> build EngineWorker argv.
            plan = planner.build_launch_plan(
                mc,
                planner.LaunchOptions(quality="balanced", use_vision="auto", use_omni=True, max_slice_nums=7, cards=[0]),
                list(range(8)),
            )
            us_argv = _extract_us_argv(plan.command)
            parsed = self.ap.parse_args(us_argv)
            eng_cmd = _build_engine_cmd_from_us_args(parsed, "qwen35moe")
            self.assertEqual(parsed.max_slice_nums, 7)
            self.assertEqual(Path(parsed.audio).name, "MiniCPM-o-5_5-audio-F16.gguf")
            self.assertEqual(Path(parsed.tts).name, "MiniCPM-o-5_5-tts-F16.gguf")
            self.assertEqual(Path(parsed.token2wav).name, "token2wav-gguf")
            self.assertEqual(_flag_value(eng_cmd, "--audio"), parsed.audio)
            self.assertEqual(_flag_value(eng_cmd, "--tts"), parsed.tts)
            self.assertEqual(_flag_value(eng_cmd, "--token2wav"), parsed.token2wav)

        # Spin up universal_server's real HTTP /health handler on ephemeral loopback port and verify omni fields.
        import types
        caps_dict = {"vision": "1", "vision_framing": "minicpmo5", "max_slice_nums": "1"}
        fake_eng = types.SimpleNamespace(
            arch="qwen35moe",
            mode=parsed.mode,
            kv="f16",
            requested_kv="f16",
            observed_kv="f16",
            observed_kv_layout="f16",
            observed_kv_scale=None,
            ctx=parsed.ctx,
            tp=1,
            p2p="auto",
            mtp=0,
            mtp_adaptive=False,
            mtp_tau=None,
            mtp_tau_cum=None,
            spec_kind="none",
            dflash_spec=None,
            draft="",
            model_path=parsed.model,
            vision=parsed.vision,
            audio=parsed.audio,
            tts=parsed.tts,
            token2wav=parsed.token2wav,
            vision_framing="minicpmo5",
            observed_spec_kind="none",
            observed_spec_depth=0,
            slots=1,
            eos_id=151645,
            eot_id=151645,
            supports_vision=True,
            supports_json_schema=False,
            supports_prefix_ckpt=False,
            supports_shm_ring=True,
            supports_max_slice_nums=True,
            capabilities=caps_dict,
            caps=caps_dict,
            omni_video_pipeline_factory=lambda sid: {
                "session_id": sid,
                "encode_frame": lambda *a, **k: None,
                "prefill_frame": lambda *a, **k: None,
            },
        )

        fake_replica = types.SimpleNamespace(engine=fake_eng, retired=False, scheduler=None)
        fake_pool = mock.Mock()
        fake_pool.primary = fake_replica
        fake_pool.replicas = [fake_replica]
        fake_pool.health_summary.return_value = {"replicas": 1, "ready_replicas": 1, "capabilities": {}}

        self.assertTrue(us.supports_omni_video(fake_eng))
        non_omni_eng = types.SimpleNamespace(arch="gemma4", vision="", model_path="gemma.gguf", capabilities={}, caps={})
        self.assertFalse(us.supports_omni_video(non_omni_eng))

        handler_cls = us.make_http_handler(
            pool=fake_pool,
            tok=mock.Mock(on_cpu_helper=False),
            tok_mode="native",
            model_name="minicpm-o-5.5",
            card_groups=["0"],
            default_card=0,
            max_slice_nums=parsed.max_slice_nums,
        )
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

        self.assertEqual(health["vision"], "MiniCPM-o-5_5-vision-F16.gguf")
        self.assertEqual(health["native_audio"], "MiniCPM-o-5_5-audio-F16.gguf")
        self.assertEqual(health["native_tts"], "MiniCPM-o-5_5-tts-F16.gguf")
        self.assertEqual(health["native_token2wav"], "token2wav-gguf")
        self.assertEqual(health["tts"], {"enabled": False})
        self.assertTrue(health["native_omni"])
        self.assertEqual(health["vision_max_slice_nums_default"], 7)
        self.assertEqual(health["vision_framing"], "minicpmo5")
        self.assertTrue(health["omni_video_streaming"])

        # Feed real /health JSON into planner._confirm_worker_health -> daemon._slot_dict -> main.cmd_ps!
        handle = planner.WorkerHandle(plan=plan, process=mock.Mock(pid=4242), log_path=self.root / "w.log", started_at=0.0)
        planner._confirm_worker_health(handle, health)
        ctrl = daemon.DaemonController("127.0.0.1", 8001)
        slot_omni = ctrl._slot_dict(daemon.ManagedSlot(name="minicpm-o-5.5", handle=handle))
        self.assertEqual(slot_omni["native_audio"], "MiniCPM-o-5_5-audio-F16.gguf")
        self.assertEqual(slot_omni["native_tts"], "MiniCPM-o-5_5-tts-F16.gguf")
        self.assertEqual(slot_omni["native_token2wav"], "token2wav-gguf")
        self.assertEqual(slot_omni["vision_max_slice_nums_default"], 7)
        self.assertTrue(slot_omni["native_omni"])
        self.assertTrue(slot_omni["omni_video_streaming"])

        # Also check vision-only and text-only slots render cleanly in cmd_ps with zero KeyError!
        handle_txt = planner.WorkerHandle(plan=plan, process=mock.Mock(pid=4243), log_path=self.root / "w2.log", started_at=0.0)
        planner._confirm_worker_health(handle_txt, {"status": "ready"})
        slot_txt = ctrl._slot_dict(daemon.ManagedSlot(name="qwen3.5-9b", handle=handle_txt))
        self.assertNotIn("native_audio", slot_txt)
        self.assertNotIn("native_omni", slot_txt)

        status_payload = {
            "daemon": {"pid": 100, "host": "127.0.0.1", "port": 8001, "uptime_s": 5.0, "auto_switch": False},
            "slots": [slot_omni, slot_txt],
        }
        buf_ps = io.StringIO()
        with mock.patch.object(main, "_http_json", return_value=status_payload), contextlib.redirect_stdout(buf_ps):
            rc_ps = main.cmd_ps(main.build_parser().parse_args(["ps"]))
        self.assertEqual(rc_ps, 0)
        ps_out = buf_ps.getvalue()
        self.assertIn("Omni     :", ps_out)
        self.assertIn("audio=MiniCPM-o-5_5-audio-F16.gguf", ps_out)
        self.assertIn("max_slice_nums=7", ps_out)
        self.assertIn("realtime_video=on", ps_out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
