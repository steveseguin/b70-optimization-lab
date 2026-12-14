#!/usr/bin/env python3
"""Schema-compatibility tests: bench_arcane_v16_chart_sweep.py -> render_arcane_v16_chart.py.

CPU only, no GPU, no real model files. Run:
  python3 scripts/test_arcane_v16_chart_tools.py
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sweep = _load("bench_arcane_v16_chart_sweep", HERE / "bench_arcane_v16_chart_sweep.py")
render = _load("render_arcane_v16_chart", HERE / "render_arcane_v16_chart.py")

# Shapes copied from the printf formats in b70-engine/tools/b70_engine.cpp.
MOCK_PLAIN = """loading model ...
PREFILL 57 tok in 41.20 ms (1383.5 tok/s)
DECODE  256 tok in 1700.00 ms (150.59 tok/s) [kv=f16, tp=1, slots=1, mtp=0, mode=lossless]
"""
MOCK_SPEC = """PREFILL 61 tok in 39.10 ms (1560.1 tok/s)
DECODE  256 tok in 640.00 ms (400.00 tok/s) [kv=f16, tp=1, slots=1, dflash2=7, steps=60, tok/step=4.27, accept=196/420 (46.7%), mode=lossless]
"""
MOCK_ADAPT = """PREFILL 2048 tok in 835.90 ms (2450.0 tok/s) restored=0 eval=2048 restore_ms=0.00 save_ms=0.00 keep_ms=0.00
DECODE  256 tok in 512.00 ms (500.00 tok/s) [kv=q8_0, tp=2, slots=1, mtp=3(adapt), steps=80, avg_nd=2.10, tok/step=3.20, accept=176/240 (73.3%), mode=balanced, wire=bf16]
"""


def _fake_models(root: Path) -> None:
    """Create placeholder files at every path the lanes require (except the BF16 lane)."""
    for lane in sweep.LANES:
        if lane.key == "qwen4-bf16-4x":
            continue
        for rel in (lane.model, *lane.require):
            p = root / rel
            if lane.model == rel and not rel.endswith((".gguf", ".safetensors")):
                p.mkdir(parents=True, exist_ok=True)   # XeBit4 is a directory checkpoint
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                if rel == "Qwen4-35B-A3B-XeBit4/config.json":
                    p.write_text(json.dumps({"quantization_config": {"format_version": "xebit_qwen4/1"}}))
                else:
                    p.write_bytes(b"x")


class ParseTests(unittest.TestCase):
    def test_plain_decode(self):
        r = sweep.parse_engine_output(MOCK_PLAIN)
        self.assertEqual(r["decode_tokens"], 256)
        self.assertAlmostEqual(r["decode_tps"], 150.59)
        self.assertAlmostEqual(r["prefill_tps"], 1383.5)
        self.assertEqual(r["prefill_tokens"], 57)
        self.assertIn("lossless", r["decode_tail"])

    def test_spec_and_adaptive_lines(self):
        self.assertAlmostEqual(sweep.parse_engine_output(MOCK_SPEC)["decode_tps"], 400.0)
        r = sweep.parse_engine_output(MOCK_ADAPT)
        self.assertAlmostEqual(r["decode_tps"], 500.0)
        self.assertAlmostEqual(r["prefill_tps"], 2450.0)
        self.assertAlmostEqual(r["prefill_ms"], 835.9)

    def test_last_line_wins_and_missing_is_none(self):
        r = sweep.parse_engine_output(MOCK_PLAIN + MOCK_SPEC)
        self.assertAlmostEqual(r["decode_tps"], 400.0)
        empty = sweep.parse_engine_output("ERROR: out of memory\n")
        self.assertIsNone(empty["decode_tps"])
        self.assertIsNone(empty["prefill_tps"])
        # WIDE_DECODE (multi-slot bench) must not be read as single-user decode
        self.assertIsNone(sweep.parse_engine_output("WIDE_DECODE  B=8 gen=256 (2048 tok) in 1.0 ms | 9.0 agg tok/s\n")["decode_tps"])

    def test_fault_signatures(self):
        lines = ["xe 0000:03:00.0: [drm] GT0: Fault response: Unsuccessful -22",
                 "xe 0000:83:00.0: [drm] *ERROR* CAT error on engine",
                 "usb 1-1: new high-speed device",
                 "audit: apparmor=DENIED operation=open",
                 "kernel: something about a hanging task"]
        self.assertEqual(len(sweep.count_faults(lines)), 2)

    def test_engine_metadata_matches_lane(self):
        mock_mtp3 = MOCK_PLAIN.replace("mtp=0", "mtp=3, steps=80")
        for key, mode, output in (
            ("gemma4-1x", "lossless", mock_mtp3),
            ("qwen4-xebit4-1x", "lossless", MOCK_SPEC),
            ("qwen38-2x", "balanced", MOCK_ADAPT),
        ):
            with self.subTest(lane=key):
                lane, = sweep.select_lanes(key)
                tail = sweep.parse_engine_output(output)["decode_tail"]
                self.assertEqual(sweep.validate_decode(lane, mode, tail), [])

    def test_invalid_dflash_metadata(self):
        lane, = sweep.select_lanes("qwen4-iq3s-1x")
        original = sweep.parse_engine_output(MOCK_SPEC)["decode_tail"]
        for before, after in (("mode=lossless", "mode=balanced"), ("kv=f16", "kv=q8_0"),
                              ("tp=1", "tp=2"), ("slots=1", "slots=2"), ("mode=lossless", ""),
                              ("dflash2=7", "mtp=0"), ("dflash2=7", "dflash2=3"),
                              ("dflash2=7", "dflash2=7(adapt)"), ("steps=60", "steps=0"),
                              ("steps=60", "steps=bogus"), ("steps=60", ""),
                              ("kv=f16", "kv=q8_0, kv=f16")):
            with self.subTest(before=before, after=after):
                self.assertTrue(sweep.validate_decode(lane, "lossless", original.replace(before, after)))

    def test_inkling_and_dsv41_balanced_have_fp16_kv(self):
        for key, tp, spec_tag in (("inkling-1x", 1, "mtp=7(adapt)"), ("inkling-2x", 2, "mtp=7(adapt)"),
                                  ("inkling-4x", 4, "mtp=7(adapt)"), ("deepseek41-6x", 6, "dspark=5")):
            lane, = sweep.select_lanes(key)
            tail = f"[kv=f16, tp={tp}, slots=1, {spec_tag}, steps=60, mode=balanced]"
            with self.subTest(lane=key):
                self.assertEqual(sweep.validate_decode(lane, "balanced", tail), [])
                self.assertTrue(sweep.validate_decode(lane, "balanced", tail.replace("f16", "q8_0")))
        bon, = sweep.select_lanes("bonsai-1x")
        self.assertEqual(sweep.validate_decode(bon, "lossless", "[kv=f16, tp=1, slots=1, mtp=3, steps=60, mode=lossless]"), [])
        self.assertEqual(sweep.validate_decode(bon, "balanced", "[kv=q8_0, tp=1, slots=1, mtp=3, steps=60, mode=balanced]"), [])

    def test_summarize_requires_all_prompts_ok(self):
        ok = [{"status": "ok", "decode_tps": v} for v in (100.0, 200.0, 300.0)]
        self.assertAlmostEqual(sweep.summarize_runs(ok), 200.0)
        bad = ok[:2] + [{"status": "timeout", "decode_tps": None}]
        self.assertIsNone(sweep.summarize_runs(bad))
        self.assertIsNone(sweep.summarize_runs([]))


class FaultWatchTests(unittest.TestCase):
    @staticmethod
    def journal(*records):
        stdout = "\n".join(json.dumps({"__CURSOR": c, "MESSAGE": msg}) for c, msg in records)
        return subprocess.CompletedProcess([], 0, stdout=stdout, stderr="")

    def test_cursor_does_not_recount_old_faults(self):
        old = ("a", "xe: CAT error")
        new = ("b", "xe: CAT error")
        replies = [self.journal(old), self.journal(old), self.journal(old, new), self.journal(new)]
        with patch.object(sweep, "_run_log_cmd", side_effect=replies) as read:
            watch = sweep.FaultWatch()
            self.assertEqual(watch.delta(), [])
            self.assertEqual(watch.delta(), [new[1]])
            self.assertEqual(watch.delta(), [])
        self.assertIn("--cursor=b", read.call_args.args[0])
        self.assertEqual(watch.total_new, 1)

    def test_cursor_must_remain_readable_and_present(self):
        for reply in (self.journal(("different", "clean")), self.journal(), None,
                      subprocess.CompletedProcess([], 1, stdout="", stderr="permission denied")):
            with self.subTest(reply=reply), patch.object(sweep, "_run_log_cmd", side_effect=[
                    self.journal(("old", "old")), reply]):
                watch = sweep.FaultWatch()
                with self.assertRaises(sweep.KernelLogLost):
                    watch.delta()

    def test_fallback_detects_rotation(self):
        baseline = subprocess.CompletedProcess([], 0, stdout="[  2.500000] CAT error", stderr="")
        rotated = subprocess.CompletedProcess([], 0, stdout="[  3.000000] CAT error", stderr="")
        with patch.object(sweep, "_run_log_cmd", side_effect=[None, baseline, rotated]):
            watch = sweep.FaultWatch()
            with self.assertRaises(sweep.KernelLogLost):
                watch.delta()

    def test_interrupts_running_engine_on_fault_or_lost_log(self):
        for event in (["xe: engine reset"], sweep.KernelLogLost("log unavailable")):
            with self.subTest(event=event), tempfile.TemporaryDirectory() as tmp:
                proc = Mock()
                proc.wait.side_effect = [subprocess.TimeoutExpired("engine", 1), 130]
                watch = Mock()
                watch.delta.side_effect = [[], event, []]
                with patch.object(sweep.subprocess, "Popen", return_value=proc):
                    rc, _, _, _, faults, lost = sweep.run_engine(["engine"], Path(tmp) / "test.log", watch, 1)
                proc.send_signal.assert_called_once_with(signal.SIGINT)
                self.assertEqual(rc, 130)
                if isinstance(event, Exception):
                    self.assertEqual(lost, str(event))
                else:
                    self.assertEqual(faults, event)


class WeightFormatTests(unittest.TestCase):
    def test_safetensors_weight_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "config.json").write_text('{"model_type":"qwen4exp"}')
            for dtype, ok in (("BF16", True), ("I16", False)):
                with self.subTest(dtype=dtype):
                    header = json.dumps({"layer.weight": {"dtype": dtype, "shape": [1, 1],
                                                         "data_offsets": [0, 2]}}).encode()
                    (model / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(2))
                    problems = sweep.check_bf16_checkpoint(model)
                    self.assertEqual(problems == [], ok, problems)

    def test_gguf_weight_metadata(self):
        def string(value):
            return struct.pack("<Q", len(value)) + value

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.gguf"
            for file_type, tensor_type, ok in ((32, 30, True), (15, 30, False), (32, 2, False)):
                with self.subTest(file_type=file_type, tensor_type=tensor_type):
                    header = (b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + string(b"general.file_type")
                              + struct.pack("<II", 4, file_type) + string(b"layer.weight")
                              + struct.pack("<IQQIQ", 2, 32, 1, tensor_type, 0))
                    model.write_bytes(header + bytes(-len(header) % 32) + bytes(64))
                    problems = sweep.check_bf16_checkpoint(model)
                    self.assertEqual(problems == [], ok, problems)


class SchemaTests(unittest.TestCase):
    def test_chart_spec_loads_in_renderer(self):
        lanes = sweep.LANES
        results = {}
        for lane in lanes:
            for mode in lane.modes:
                if lane.key.endswith("-2x") and mode == "speed":
                    continue  # leave some holes: renderer must show "not yet measured"
                results[(lane.key, mode)] = {"run_id": f"t/{lane.key}/{mode}", "mean_tps": 123.456}
        results[("gemma4-2x", "lossless")] = {"run_id": "t/failed", "mean_tps": None}
        spec = sweep.build_chart_spec(lanes, results, {"sweep_id": "t", "gen": 256, "ctx": 8192,
                                                        "total_new_gpu_faults": 0})
        spec["sweep"] = {"extra": "provenance"}
        spec["receipts"] = [{"anything": 1}]
        norm = render.load_spec(json.loads(json.dumps(spec)))
        titles = [s["title"] for s in norm["sections"]]
        self.assertEqual(titles, [sweep.SECTION_QWEN4, sweep.SECTION_STACK])
        self.assertEqual(sum(len(s["rows"]) for s in norm["sections"]), len(lanes))
        row = norm["sections"][0]["rows"][0]
        self.assertEqual(row["values"]["lossless"], 123.46)
        self.assertEqual(row["receipts"]["lossless"], "t/qwen4-xebit4-1x/lossless")
        gem2 = next(r for r in norm["sections"][1]["rows"] if "Gemma-4" in r["label"] and "2×" in r["label"])
        self.assertIsNone(gem2["values"]["lossless"])
        self.assertIsNone(gem2["values"]["speed"])
        self.assertEqual([s["key"] for s in norm["series"]], list(sweep.SERIES_KEYS))
        self.assertIn("Inkling FP16 KV", norm["series"][1]["label"])

    def test_lane_labels_and_modes(self):
        keys = [ln.key for ln in sweep.LANES]
        self.assertEqual(len(keys), len(set(keys)))
        for ln in sweep.LANES:
            self.assertTrue(set(ln.modes) <= set(sweep.SERIES_KEYS), ln.key)
            if ln.section == sweep.SECTION_STACK:
                self.assertNotIn("speed", ln.modes, ln.key)
        q4 = [ln for ln in sweep.LANES if ln.section == sweep.SECTION_QWEN4 and ln.key != "qwen4-bf16-4x"]
        for ln in q4:
            self.assertEqual(ln.modes, ("lossless", "balanced", "speed"))
            self.assertIn("--spec", ln.extra)
            self.assertEqual(ln.extra[ln.extra.index("--spec") + 1], "7")
        for ln in sweep.LANES:
            if ln.key.startswith("qwen38"):
                self.assertEqual(ln.extra[ln.extra.index("--spec") + 1], "3")

    def test_select_lanes(self):
        self.assertEqual(len(sweep.select_lanes("all")), len(sweep.LANES))
        self.assertTrue(all(ln.section == sweep.SECTION_STACK for ln in sweep.select_lanes("stack")))
        self.assertEqual([ln.key for ln in sweep.select_lanes("gemma4-1x,gemma4-1x")], ["gemma4-1x"])
        with self.assertRaises(ValueError):
            sweep.select_lanes("nope")

    def test_cli_rejects_empty_selection_and_conflicting_extra_args(self):
        cases = [["--lanes", spec] for spec in (",", "  ", "nope")]
        for extra in ("--kv q8_0", "--kv=q8_0", "--quality balanced", "--model other",
                      "--cards 0,1", "--spec 0", "--draft other", "--cache-load warm",
                      "--tokens 42", "--system 'use another prompt'", "--decode-wire bf16", '"'):
            cases.append([f"--extra-args={extra}"])
        for argv in cases:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as err:
                    sweep.parse_args(argv)
                self.assertEqual(err.exception.code, 2)


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models = self.root / "models"
        _fake_models(self.models)
        self.bin = self.root / "fake-arcane"
        # Fake engine: decode tok/s depends on mode so the means are checkable.
        self.bin.write_text("""#!/bin/sh
draft='mtp=0'
fp16_bal=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --mode) mode=$2 ;;
        --dflash) draft='dflash2=7, steps=60' ;;
        --draft)
            case "$2" in
                *dspark*) draft='dspark=5, steps=60'; fp16_bal=1 ;;
                *dflash*) draft='mtp=7(adapt), steps=60'; fp16_bal=1 ;;
                *) draft='mtp=3, steps=80' ;;
            esac
            ;;
        --spec)
            case "$draft" in
                mtp=0) [ "$2" = "3" ] && draft='mtp=3, steps=80' ;;
            esac
            ;;
    esac
    shift
done
case "$mode" in
    lossless) t=100.00; kv=f16 ;;
    balanced) t=110.00; kv=q8_0; [ "$fp16_bal" = "1" ] && kv=f16 ;;
    speed) t=120.00; kv=q8_0 ;;
esac
echo 'PREFILL 50 tok in 10.00 ms (5000.0 tok/s)'
echo "DECODE  256 tok in 2000.00 ms ($t tok/s) [kv=$kv, tp=1, slots=1, $draft, mode=$mode]"
""")
        self.bin.chmod(self.bin.stat().st_mode | stat.S_IXUSR)
        self.log_boundary = {"source": "mock journal", "kind": "cursor", "cursor": "start"}
        self.log = self._patch("read_kernel_log_since", return_value=(self.log_boundary, []))
        self._patch("gpu_render_holders", return_value=[])
        self.memory = self._patch("gpu_memory_at_start", side_effect=lambda cards: {c: 0.0 for c in cards})

    def _patch(self, name, **kwargs):
        patcher = patch.object(sweep, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def _main(self, *argv) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = sweep.main(["--bin", str(self.bin), "--models-root", str(self.models), *argv])
        return rc, buf.getvalue()

    def test_dry_run_prints_commands_and_skips_bf16(self):
        rc, out = self._main("--dry-run", "--cards", "0,1,2,3,4,5")
        self.assertEqual(rc, 0)
        self.assertIn("SKIPPED qwen4-bf16-4x", out)
        self.assertIn("DRY-RUN: nothing executed", out)
        n_cmds = sum(1 for ln in out.splitlines() if ln.startswith("["))
        n_modes = sum(len(ln.modes) for ln in sweep.LANES if ln.key != "qwen4-bf16-4x")
        self.assertEqual(n_cmds, n_modes * len(sweep.PROMPTS))
        # Default 4-card pool skips 6-card DeepSeek-V4.1 cleanly
        rc4, out4 = self._main("--dry-run")
        self.assertEqual(rc4, 0)
        self.assertIn("SKIPPED deepseek41-6x", out4)
        self.assertIn("--temp 0", out)
        self.assertIn("--gen 256 ", out)
        self.assertIn("--ctx 8192 ", out)
        self.assertIn("timeout --signal=INT --kill-after=30 180 ", out)
        self.memory.assert_not_called()

    def test_missing_model_is_explicit_skip(self):
        (self.models / "gemma4-26b-a4b-it-q8-gguf/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf").unlink()
        rc, out = self._main("--dry-run", "--lanes", "gemma4-1x,gemma4-2x")
        self.assertEqual(rc, 0)
        self.assertEqual(out.count("SKIPPED gemma4-"), 2)

    def test_empty_real_sweep_does_not_write_receipts_or_start_monitoring(self):
        run_engine = self._patch("run_engine")
        (self.models / "gemma4-26b-a4b-it-q8-gguf/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf").unlink()
        cases = (
            ("missing model", ("--lanes", "gemma4-1x"), "model files not on disk"),
            ("insufficient cards", ("--lanes", "gemma4-2x", "--cards", "0"), "needs 2 cards"),
            ("inapplicable mode", ("--lanes", "inkling-1x", "--modes", "speed"), "no requested mode applies"),
        )
        for reason, args, skipped in cases:
            with self.subTest(reason=reason):
                out_json = self.root / "receipts.json"
                out_chart = self.root / "chart.png"
                rc, out = self._main(*args, "--out-json", str(out_json), "--out-chart", str(out_chart))
                self.assertEqual(rc, 2, out)
                self.assertIn(skipped, out)
                self.assertIn("no runnable lane-modes", out)
                self.assertNotIn("TOTAL_NEW_GPU_FAULTS", out)
                self.assertFalse(out_json.exists())
                self.assertFalse(out_chart.exists())
        self.log.assert_not_called()
        self.memory.assert_not_called()
        run_engine.assert_not_called()

    def test_xebit4_requires_bf16_sidecar(self):
        (self.models / "Qwen4-35B-A3B-XeBit4/ngram_bf16.gguf").unlink()
        rc, out = self._main("--dry-run", "--lanes", "qwen4-xebit4-1x")
        self.assertEqual(rc, 0, out)
        self.assertIn("SKIPPED qwen4-xebit4-1x", out)
        self.assertIn("ngram_bf16.gguf", out)
        self.assertNotIn("[qwen4-xebit4-1x/", out)

    def test_bf16_override_rejects_xebit4(self):
        rc, out = self._main("--dry-run", "--lanes", "qwen4-bf16-4x",
                             "--bf16-model", str(self.models / "Qwen4-35B-A3B-XeBit4"))
        self.assertEqual(rc, 2, out)
        self.assertIn("not a bf16 checkpoint", out)
        self.assertNotIn("[qwen4-bf16-4x/", out)

    def test_missing_library_stops_before_launch(self):
        self.bin.write_bytes(b"\x7fELF")
        ldd = subprocess.CompletedProcess([], 0, stdout=" libsycl.so.9 => not found\n", stderr="")
        self._patch("_run_log_cmd", return_value=ldd)
        rc, out = self._main("--lanes", "gemma4-1x", "--out-json", str(self.root / "r.json"))
        self.assertEqual(rc, 2, out)
        self.assertIn("libsycl.so.9", out)
        self.log.assert_not_called()

    def test_busy_or_unreadable_device_stops_before_launch(self):
        engine = self._patch("run_engine")
        for sample in ({0: 4096}, ValueError("device unavailable")):
            with self.subTest(sample=sample):
                self.memory.side_effect = [sample]
                rc, out = self._main("--lanes", "gemma4-1x", "--out-json", str(self.root / "r.json"))
                self.assertEqual(rc, 2, out)
                engine.assert_not_called()

    def test_fake_sweep_feeds_renderer(self):
        out_json = self.root / "receipts.json"
        rc, out = self._main("--lanes", "gemma4-1x,qwen4-iq3s-1x,qwen4-bf16-4x", "--out-json", str(out_json))
        self.assertEqual(rc, 0, out)
        self.assertIn("TOTAL_NEW_GPU_FAULTS=0", out)
        data = json.loads(out_json.read_text())
        norm = render.load_spec(data)
        rows = {r["label"]: r for s in norm["sections"] for r in s["rows"]}
        iq3 = rows["1× B70 · GSQ-RCO-IQ3_S (16.8 GiB)"]["values"]
        self.assertEqual((iq3["lossless"], iq3["balanced"], iq3["speed"]), (100.0, 110.0, 120.0))
        self.assertIsNone(rows["4× B70 · Full BF16 (unquantized)"]["values"]["lossless"])
        self.assertEqual(rows["1× B70 · Gemma-4 26B-A4B + MTP"]["values"]["balanced"], 110.0)
        self.assertEqual(data["sweep"]["total_new_gpu_faults"], 0)
        self.assertEqual(data["sweep"]["device_used_vram_mib_at_start"], {"0": 0.0})
        self.assertEqual(len(data["sweep"]["prompts"]), 3)
        ok = [r for r in data["receipts"] if r.get("status") == "ok"]
        self.assertEqual(len(ok), 5)
        for r in ok:
            self.assertEqual([p["class"] for p in r["prompts"]], ["code", "math", "prose"])
            self.assertTrue(all(p["prefill_tps"] == 5000.0 for p in r["prompts"]))

    def test_relative_binary_runs_the_same_file_that_the_receipt_hashes(self):
        local = self.root / "arcane"
        local.symlink_to(self.bin)
        decoys = self.root / "path-bin"
        decoys.mkdir()
        decoy = decoys / "arcane"
        decoy.write_text(self.bin.read_text().replace("100.00", "999.00"))
        decoy.chmod(self.bin.stat().st_mode)
        out_json = self.root / "receipts.json"
        cwd = Path.cwd()
        try:
            os.chdir(self.root)
            with patch.dict(os.environ, {"PATH": str(decoys) + os.pathsep + os.environ["PATH"]}):
                rc, out = self._main("--bin", "./arcane", "--lanes", "gemma4-1x", "--modes", "lossless",
                                     "--out-json", str(out_json))
        finally:
            os.chdir(cwd)
        self.assertEqual(rc, 0, out)
        data = json.loads(out_json.read_text())
        self.assertEqual(data["sweep"]["bin_realpath"], str(self.bin.resolve()))
        self.assertEqual(data["sweep"]["bin_sha256"], hashlib.sha256(self.bin.read_bytes()).hexdigest())
        self.assertEqual(data["receipts"][0]["mean_tps"], 100.0)
        self.assertIn(str(local), Path(data["receipts"][0]["prompts"][0]["log"]).read_text().splitlines()[0])

    def test_fault_aborts_and_fails_closed(self):
        self.log.side_effect = [(self.log_boundary, []), (self.log_boundary, []),
                                (self.log_boundary, ["xe: GT0: Fault response: Unsuccessful"])]
        out_json = self.root / "r.json"
        rc, out = self._main("--lanes", "gemma4-1x,gemma4-2x", "--out-json", str(out_json))
        self.assertEqual(rc, 1)
        self.assertIn("TOTAL_NEW_GPU_FAULTS=1", out)
        self.assertIn("SKIPPED gemma4-", out)
        norm = render.load_spec(json.loads(out_json.read_text()))
        for s in norm["sections"]:
            for r in s["rows"]:
                self.assertIsNone(r["values"]["lossless"])  # the faulted lane-mode has no number

    def test_lost_log_aborts_without_claiming_zero_faults(self):
        self.log.side_effect = [(self.log_boundary, []), sweep.KernelLogLost("cursor disappeared")]
        out_json = self.root / "r.json"
        rc, out = self._main("--lanes", "gemma4-1x", "--out-json", str(out_json))
        self.assertEqual(rc, 1)
        self.assertIn("TOTAL_NEW_GPU_FAULTS=UNKNOWN", out)
        data = json.loads(out_json.read_text())
        self.assertIsNone(data["sweep"]["total_new_gpu_faults"])
        self.assertEqual(data["receipts"][0]["prompts"][0]["status"], "log-lost")
        self.assertEqual(data["receipts"][1]["status"], "skipped")

    def test_forced_timeout_stops_the_sweep(self):
        engine = self._patch("run_engine", return_value=(-9, MOCK_PLAIN, "", 1.0, [], None))
        out_json = self.root / "r.json"
        rc, out = self._main("--lanes", "gemma4-1x", "--out-json", str(out_json))
        self.assertEqual(rc, 1, out)
        engine.assert_called_once()
        first, second = json.loads(out_json.read_text())["receipts"]
        self.assertEqual(first["prompts"][0]["status"], "timeout")
        self.assertIsNone(first["mean_tps"])
        self.assertEqual(second["status"], "skipped")

    def test_dflash_row_rejects_plain_engine(self):
        self.bin.write_text("#!/bin/sh\ncat <<'EOF'\n" + MOCK_PLAIN + "EOF\n")
        out_json = self.root / "r.json"
        rc, out = self._main("--lanes", "qwen4-iq3s-1x", "--modes", "lossless", "--out-json", str(out_json))
        self.assertEqual(rc, 1, out)
        receipt, = json.loads(out_json.read_text())["receipts"]
        self.assertIsNone(receipt["mean_tps"])
        prompt, = receipt["prompts"]
        self.assertEqual(prompt["status"], "metadata-mismatch")
        self.assertTrue(any("dflash2" in p for p in prompt["metadata_problems"]))

    def test_failed_run_has_no_number(self):
        self.bin.write_text("#!/bin/sh\necho 'ERROR: boom' >&2\nexit 3\n")
        out_json = self.root / "r.json"
        rc, out = self._main("--lanes", "gemma4-1x", "--modes", "lossless", "--out-json", str(out_json))
        self.assertEqual(rc, 1)
        self.assertIn("status=error", out)
        self.assertIn("FAILED_LANE_MODES=1", out)
        norm = render.load_spec(json.loads(out_json.read_text()))
        self.assertIsNone(norm["sections"][0]["rows"][0]["values"]["lossless"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
