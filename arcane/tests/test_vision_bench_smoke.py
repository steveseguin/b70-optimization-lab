#!/usr/bin/env python3
"""CPU smoke & unit tests for Wave-16N bench_vision.py and render_arcane_vision_chart.py.

Run:
  python3 -m unittest arcane/tests/test_vision_bench_smoke.py
"""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_PATH = REPO_ROOT / "arcane" / "benchmarks" / "bench_vision.py"
CHART_PATH = REPO_ROOT / "scripts" / "render_arcane_vision_chart.py"
MPL_VENV_PY = Path("/tmp/arcane-mpl-venv/bin/python")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bench = _load_module("bench_vision", BENCH_PATH)
chart = _load_module("render_arcane_vision_chart", CHART_PATH)


MOCK_SERVE_PY = r"""
import os, sys

mode = os.environ.get("MOCK_ENGINE_MODE", "ok")
xmx = os.environ.get("B70_VIT_XMX", "1")
log_path = os.environ.get("MOCK_LOG_PATH", "")

print("@@CAP g2=1 sampling=1 host_cache=0 vision=1 wide_mask=0 slot_chunk=0 lookup=0", flush=True)
print("@@READY arch=qwen35 ctx=8192 kv=f16 vocab=151936 eos=151645 tp=1 slots=1 mtp=0 tok=1", flush=True)

seen = set()
cmds = []
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    parts = line.split()
    cmd = parts[0]
    cmds.append(cmd)
    if cmd == "Q":
        print("@@BYE", flush=True)
        break
    elif cmd == "I":
        if mode == "err_no_vision":
            print("@@ERR no_vision", flush=True)
            continue
        key, w, h, path = int(parts[1]), int(parts[2]), int(parts[3]), parts[4]
        data = open(path, "rb").read()
        assert len(data) == w * h * 3
        cached = key in seen
        seen.add(key)
        base_sec = 0.010 if xmx == "1" else 0.040
        sec = 0.001 if cached else base_sec * (1.0 if w <= 512 else (2.0 if w <= 1024 else 3.5))
        rows = max(4, (w * h) // (32 * 32))
        print(f"@@IMG {key} {rows} 160000 {sec:.4f}{' cached' if cached else ''}", flush=True)
    elif cmd in ("E", "E0"):
        hx = parts[1] if len(parts) > 1 else ""
        txt = bytes.fromhex(hx).decode("utf-8", errors="replace")
        if txt in ("<|vision_start|>", "<|vision_end|>"):
            print("@@IDS 151652", flush=True)
        else:
            print("@@IDS 21 22 23", flush=True)
    elif cmd == "D":
        out = 'INV-2026-8472 $1,391.50 compute_dpas_tile(M=64, K=4304) 473.4 592.3 4833.0 107.4 {"url":"https://neural.download/arcane","x":1340,"y":740} Deploy Model'
        print("@@TEXT " + out.encode("utf-8").hex(), flush=True)
    elif cmd == "R":
        print("@@OK", flush=True)
    elif cmd == "F":
        n = len(parts) - 1
        ms = 12.0 if xmx == "1" else 36.0
        print(f"@@FED {n} 100 {ms:.2f}", flush=True)
    elif cmd in ("G", "G2"):
        toks = (100, 101, 102, 103) if mode != "diverge_xmx" or xmx == "0" else (100, 999, 102, 103)
        for t in toks:
            print(f"@@TOK {t}", flush=True)
        print("@@DONE 4 8.00", flush=True)

if log_path:
    open(log_path, "w", encoding="utf-8").write("\n".join(cmds) + "\n")

print("[B70_PROF:qwen35_vision] preprocess bytes=6220800 gpu_us=800.000", file=sys.stderr)
print("[B70_PROF:qwen35_vision] vit_matmul bytes=0 gpu_us=4200.000", file=sys.stderr)
print("[B70_PROF:qwen35_vision] vit_attn bytes=0 gpu_us=1900.000", file=sys.stderr)
print("[B70_PROF:qwen35_vision] image_d2h bytes=1048576 gpu_us=1250.000", file=sys.stderr)
print("[B70_PROF:qwen35_prefill] bucket ms/step ms/tok %wall lnch/stp us/lnch GB/s", file=sys.stderr)
print("[B70_PROF:qwen35_prefill] mrope 1.750 0.010 4.50% 32.0 54.69 12.0", file=sys.stderr, flush=True)
"""


class VisionBenchImageAndScoringTests(unittest.TestCase):
    def test_generate_three_resolutions_pil_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "run1"
            d2 = Path(tmp) / "run2"
            cases1 = bench.generate_test_suite(workdir=d1)
            cases2 = bench.generate_test_suite(workdir=d2)
            self.assertEqual([(c.case_id, c.width, c.height) for c in cases1], [
                ("ocr_512", 512, 512),
                ("table_1024", 1024, 1024),
                ("browser_1080p", 1920, 1080),
            ])
            for c1, c2 in zip(cases1, cases2):
                self.assertEqual(c1.rgb_path.stat().st_size, c1.width * c1.height * 3)
                self.assertEqual(c1.sha256_rgb, c2.sha256_rgb)
                self.assertTrue(c1.image_path.exists())
                # Non-blank pixel variance check across the frame
                raw = c1.rgb_path.read_bytes()
                self.assertGreater(len(set(raw[::97])), 8)

            # Browser 1080p has 6 distinct buttons including Deploy Model
            b1080 = cases1[2]
            self.assertEqual(len(b1080.buttons), 6)
            labels = [b.label for b in b1080.buttons]
            self.assertIn("Deploy Model", labels)
            self.assertEqual(len(set(labels)), 6)

            # Nonce generates distinct SHA-256 without changing resolution
            alt = bench.generate_test_image("browser_1080p", workdir=d1, nonce=1, tag="alt")
            self.assertNotEqual(alt.sha256_rgb, b1080.sha256_rgb)
            self.assertEqual(alt.rgb_path.stat().st_size, 1920 * 1080 * 3)

    def test_pure_python_ppm_fallback_without_pillow(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules, {"PIL": None, "PIL.Image": None, "PIL.ImageDraw": None, "PIL.ImageFont": None}):
                cases = bench.generate_test_suite(workdir=Path(tmp))
                self.assertEqual(len(cases), 3)
                for c in cases:
                    self.assertEqual(c.image_path.suffix, ".ppm")
                    self.assertEqual(c.mime_type, "image/x-portable-pixmap")
                    data = c.image_path.read_bytes()
                    hdr = f"P6\n{c.width} {c.height}\n255\n".encode("ascii")
                    self.assertTrue(data.startswith(hdr))
                    self.assertEqual(len(data) - len(hdr), c.width * c.height * 3)

    def test_ocr_table_and_ui_scoring(self):
        ocr_case = bench._build_ocr_512_spec()
        s_ok = bench.score_ocr(
            "The invoice is INV-2026-8472, total $1,391.50, fn compute_dpas_tile(M=64, K=4304).",
            ocr_case["expected"],
            reference_text=ocr_case["reference"],
        )
        self.assertEqual(s_ok["ocr_recall"], 1.0)
        self.assertTrue(s_ok["exact_match"])
        self.assertEqual(s_ok["cer"], 0.0)

        s_partial = bench.score_ocr("INV-2026-8472 total $1,391.50", ocr_case["expected"])
        self.assertAlmostEqual(s_partial["ocr_recall"], 2 / 3, places=3)
        self.assertFalse(s_partial["exact_match"])
        self.assertGreater(s_partial["cer"], 0.0)

        tbl_case = bench._build_table_1024_spec()
        t_ok = bench.score_table_qa(
            "Qwen4-35B-A3B: 473.4, Inkling-2-Mini: 592.3, Qwen3.8-27B: 4833.0, Qwen3.5-4B: 107.4",
            tbl_case["expected"],
            table_cells=tbl_case["table_cells"],
        )
        self.assertEqual(t_ok["table_qa_accuracy"], 1.0)

        # Deploy Model bbox [1230, 710, 1450, 770], center (1340, 740), norm1000 (698, 685)
        box = [1230, 710, 1450, 770]
        self.assertTrue(bench.score_ui_grounding('{"x": 1340, "y": 740}', box)["hit"])
        self.assertTrue(bench.score_ui_grounding('{"x": 1350, "y": 745}', box)["hit"])
        self.assertFalse(bench.score_ui_grounding('{"x": 1370, "y": 740}', box)["hit"])
        self.assertTrue(bench.score_ui_grounding('normalized [0..1000]: [698, 685]', box)["hit"])
        self.assertTrue(bench.score_ui_grounding('{"bbox": [1230, 710, 1450, 770]}', box)["hit"])
        self.assertFalse(bench.score_ui_grounding("no coordinates here", box)["hit"])


class VisionBenchPipeAndHttpTests(unittest.TestCase):
    def test_pipe_wall_latency_includes_stages_before_generate(self):
        for emitted in (True, False):
            with self.subTest(emitted=emitted):
                client = object.__new__(bench.EnginePipeClient)
                client.has_g2 = True
                replies = ["@@OK", "@@FED 10 100 12.0"]
                replies += ["@@TOK 100"] if emitted else ["@@EOS 151645"]
                replies += ["@@DONE 1 8.0"]
                clock = [1.100, 1.125, 1.130]
                if emitted:
                    clock.append(1.140)
                clock.append(1.170)
                with patch.object(client, "_write_all"), patch.object(
                    client, "_readline_str", side_effect=replies
                ), patch.object(bench.time, "perf_counter", side_effect=clock):
                    turn = client.prefill_and_generate([1], image_start=1.0)
                self.assertEqual(turn["prefill_ttft_ms"], 22.0 if emitted else None)
                self.assertEqual(turn["cold_image_ttft_wall_ms"], 140.0 if emitted else None)
                self.assertEqual(turn["cold_image_turn_wall_ms"], 170.0)

    def test_mock_pipe_protocol_clean_shutdown_prof_and_xmx_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mock_py = tmp_dir / "mock_serve.py"
            mock_py.write_text(MOCK_SERVE_PY, encoding="utf-8")
            log_path = tmp_dir / "cmds.log"
            cases = bench.generate_test_suite(workdir=tmp_dir)
            cmd = [sys.executable, str(mock_py)]

            simt = bench.run_pipe_suite(
                cmd, "Qwen3.5-4B", cases,
                env={"B70_VIT_XMX": "0", "MOCK_LOG_PATH": str(log_path)},
                variant="simt", workdir=tmp_dir,
            )
            self.assertTrue(log_path.exists())
            cmds = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(cmds[-1], "Q")
            image_cmds = [i for i, cmd in enumerate(cmds) if cmd == "I"]
            self.assertIn("G2", cmds[image_cmds[0] + 1:image_cmds[1]])
            self.assertEqual(simt["prof_stages"]["preprocess_ms"], 0.8)
            self.assertEqual(simt["prof_stages"]["vit_matmul_ms"], 4.2)
            self.assertEqual(simt["prof_stages"]["vit_attn_ms"], 1.9)
            self.assertEqual(simt["prof_stages"]["image_d2h_ms"], 1.25)
            self.assertEqual(simt["prof_stages"]["mrope_ms"], 1.75)

            xmx = bench.run_pipe_suite(
                cmd, "Qwen3.5-4B", cases,
                env={"B70_VIT_XMX": "1"},
                variant="xmx", workdir=tmp_dir,
            )
            self.assertEqual(len(xmx["runs"]), 3)
            for r in xmx["runs"]:
                self.assertTrue(r["encode_warm_cached"])
                self.assertGreaterEqual(r["cold_image_ttft_wall_ms"], 0)
                self.assertGreaterEqual(r["cold_image_turn_wall_ms"], r["cold_image_ttft_wall_ms"])
                self.assertGreater(r["seq4_img_per_s"], 0.0)
                self.assertGreater(r["encode_img_per_s"], 0.0)

            comps = bench.compare_xmx_vs_simt(simt, xmx)
            self.assertEqual(len(comps), 3)
            for c in comps:
                self.assertTrue(c["token_parity"])
                self.assertGreater(c["vit_speedup"], 3.0)

            # Divergent XMX tokens must report token_parity=False cleanly
            xmx_bad = bench.run_pipe_suite(
                cmd, "Qwen3.5-4B", cases[:1],
                env={"B70_VIT_XMX": "1", "MOCK_ENGINE_MODE": "diverge_xmx"},
                variant="xmx", workdir=tmp_dir,
            )
            bad_comp = bench.compare_xmx_vs_simt(simt, xmx_bad)
            self.assertFalse(bad_comp[0]["token_parity"])
            self.assertEqual(bad_comp[0]["first_mismatch_idx"], 1)

            # @@ERR must fail fast without hanging
            with self.assertRaisesRegex(RuntimeError, "no_vision"):
                bench.run_pipe_suite(
                    cmd, "Bad", cases[:1],
                    env={"MOCK_ENGINE_MODE": "err_no_vision"},
                    workdir=tmp_dir,
                )

    def test_mock_http_parallel_and_helper_cache_and_chart_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cases = bench.generate_test_suite(workdir=tmp_dir)
            seen: set[str] = set()
            lock = threading.Lock()

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    return

                def do_POST(self):
                    ln = int(self.headers.get("Content-Length") or 0)
                    req = json.loads(self.rfile.read(ln).decode("utf-8"))
                    parts = req["messages"][0]["content"]
                    img = next(p["image_url"]["url"] for p in parts if p.get("type") == "image_url")
                    h = hashlib.sha256(img.encode("utf-8")).hexdigest()
                    with lock:
                        first = h not in seen
                        seen.add(h)
                    time.sleep(0.015 if first else 0.002)
                    txt = 'INV-2026-8472 $1,391.50 compute_dpas_tile(M=64, K=4304) 473.4 592.3 4833.0 107.4 {"url":"https://neural.download/arcane","x":1340,"y":740} Deploy Model'
                    body = json.dumps({
                        "choices": [{"message": {"content": txt}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                url = f"http://127.0.0.1:{srv.server_port}"
                http_res = bench.run_http_suite(
                    url, "Qwen4-35B-A3B + Qwen3.5-4B Helper", cases,
                    concurrency=2, helper_probe=True, workdir=tmp_dir,
                )
            finally:
                srv.shutdown()
                srv.server_close()

            self.assertEqual(len(http_res["runs"]), 3)
            for r in http_res["runs"]:
                self.assertGreater(r["parallel_img_per_s"], 0.0)
                self.assertGreater(r["helper_cold_ms"], r["helper_warm_ms"])
                self.assertGreater(r["helper_cache_speedup"], 1.5)

            # Verify bench_vision receipt converts cleanly into chart spec & renders if mpl is available
            mock_py = tmp_dir / "mock_serve.py"
            mock_py.write_text(MOCK_SERVE_PY, encoding="utf-8")
            simt = bench.run_pipe_suite([sys.executable, str(mock_py)], "Qwen3.5-4B", cases,
                                        env={"B70_VIT_XMX": "0"}, variant="simt", workdir=tmp_dir)
            xmx = bench.run_pipe_suite([sys.executable, str(mock_py)], "Qwen3.5-4B", cases,
                                       env={"B70_VIT_XMX": "1"}, variant="xmx", workdir=tmp_dir)
            receipt = {
                "schema_version": bench.SCHEMA_VERSION,
                "mode": "pipe+http",
                "host": "smoke-test",
                "runs": simt["runs"] + xmx["runs"] + http_res["runs"],
            }
            spec = chart.receipt_to_chart_spec(receipt)
            self.assertIn("panel1", spec)
            self.assertIn("panel2", spec)
            pipe_row = next(r for r in spec["panel2"]["sections"][0]["rows"] if r["label"] == "Qwen3.5-4B")
            self.assertIn("mean cold pipe wall", pipe_row["note"])
            legacy_runs = [{k: v for k, v in r.items() if not k.startswith("cold_image_")}
                           for r in xmx["runs"]]
            legacy_spec = chart.receipt_to_chart_spec({"runs": legacy_runs})
            self.assertIn("mean stage sum", legacy_spec["panel2"]["sections"][0]["rows"][0]["note"])
            md = bench.format_markdown_summary(receipt)
            self.assertIn("Qwen3.5-4B", md)
            self.assertIn("Qwen4-35B-A3B + Qwen3.5-4B Helper", md)

            # Run render_arcane_vision_chart.py --self-test with matplotlib venv if present
            py = str(MPL_VENV_PY) if MPL_VENV_PY.exists() else sys.executable
            proc = subprocess.run([py, str(CHART_PATH), "--self-test"], capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertIn("self-test PASS", proc.stdout)
            w, h = chart.check_png(chart.SELF_TEST_OUT, min_dpi=300)
            self.assertGreater(w, 2000)
            self.assertGreater(h, 2000)

            # Also test rendering the bench_vision receipt JSON directly
            rec_json = tmp_dir / "receipt.json"
            out_png = tmp_dir / "receipt_chart.png"
            rec_json.write_text(json.dumps(receipt), encoding="utf-8")
            proc2 = subprocess.run(
                [py, str(CHART_PATH), "--input", str(rec_json), "--output", str(out_png)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stderr + proc2.stdout)
            w2, h2 = chart.check_png(out_png, min_dpi=300)
            self.assertGreater(w2, 2000)
            self.assertGreater(h2, 1000)


class VisionBenchVideoTests(unittest.TestCase):
    """Wave-16Q Track B: --video-frames native V temporal block vs frame-by-frame I burst."""

    def test_synthetic_video_is_deterministic_and_concatenated(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = bench.generate_test_video(4, 512, 512, workdir=Path(tmp), tag="a")
            b = bench.generate_test_video(4, 512, 512, workdir=Path(tmp), tag="b")
            self.assertEqual(a.labels, ("STEP-1: INIT", "STEP-2: LOAD", "STEP-3: DPAS", "STEP-4: DONE"))
            self.assertEqual(a.concat_rgb_path.stat().st_size, 4 * 512 * 512 * 3)
            self.assertEqual(a.concat_rgb_path.read_bytes(), b.concat_rgb_path.read_bytes())
            frames = [p.read_bytes() for p in a.frame_rgb_paths]
            self.assertEqual(b"".join(frames), a.concat_rgb_path.read_bytes())
            self.assertEqual(len(set(frames)), 4, "every frame differs (label, counter, moving ball)")
            self.assertEqual(a.to_metadata()["concat_rgb_bytes"], 4 * 512 * 512 * 3)
        self.assertEqual(bench.video_step_label(5), "STEP-6: RUN")
        with self.assertRaises(ValueError):
            bench.generate_test_video(0)

    def test_temporal_scoring(self):
        labels = bench.VIDEO_STEP_LABELS
        good = bench.score_video_temporal("step-1: init then STEP-2:  LOAD, STEP-3: DPAS, STEP-4: DONE", labels)
        self.assertEqual((good["temporal_recall"], good["temporal_order_ok"]), (1.0, True))
        shuffled = bench.score_video_temporal("STEP-2: LOAD STEP-1: INIT STEP-3: DPAS", labels)
        self.assertEqual((shuffled["temporal_recall"], shuffled["temporal_order_ok"]), (0.75, False))

    def test_video_frames_4_mock_pipe_measures_V_against_I_burst(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mock_py = tmp_dir / "mock_engine.py"
            mock_py.write_text(bench._MOCK_ENGINE_CODE, encoding="utf-8")
            cases = bench.generate_test_suite(workdir=tmp_dir, cases=("ocr_512",))
            res = bench.run_pipe_suite([sys.executable, str(mock_py)], "Mock-Video", cases, workdir=tmp_dir,
                                       video_frames=4)
            self.assertEqual(len(res["runs"]), 1)
            (video,) = res["video_runs"]
            self.assertTrue(video["native_video"])
            self.assertEqual(video["n_frames"], 4)
            self.assertEqual(video["vision_row_reduction"], 2.0)
            self.assertGreaterEqual(video["kv_token_reduction"], 1.99)
            self.assertLess(video["video_vision_kv_tokens"], video["burst_vision_kv_tokens"])
            self.assertTrue(video["encode_warm_cached"])
            self.assertGreater(video["frames_per_s"], 0.0)
            self.assertGreater(video["decode_tok_s"], 0.0)
            self.assertGreater(video["prefill_ttft_ms"], 0.0)
            self.assertEqual(video["temporal_recall"], 1.0)
            self.assertTrue(video["temporal_order_ok"])
            self.assertEqual([p for p in tmp_dir.iterdir() if p.name.startswith("video_")], [],
                             "synthetic clip files are removed after the case")
            md = bench.format_markdown_summary({"mode": "pipe", "runs": res["runs"], "video_runs": res["video_runs"]})
            self.assertIn("Native V Video", md)
            self.assertIn("2.0x", md)

    def test_video_frames_default_off_and_video0_worker_is_an_explicit_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mock_py = tmp_dir / "mock_serve.py"
            mock_py.write_text(MOCK_SERVE_PY, encoding="utf-8")
            cases = bench.generate_test_suite(workdir=tmp_dir, cases=("ocr_512",))
            cmd = [sys.executable, str(mock_py)]
            default = bench.run_pipe_suite(cmd, "NoVideo", cases, workdir=tmp_dir)
            self.assertNotIn("video_runs", default, "default receipts keep their exact shape")
            self.assertNotIn("Native V Video", bench.format_markdown_summary({"runs": default["runs"]}))
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                res = bench.run_pipe_suite(cmd, "NoVideo", cases, workdir=tmp_dir, video_frames=4)
            (video,) = res["video_runs"]
            self.assertFalse(video["native_video"])
            self.assertEqual(video["skipped"], "worker lacks @@CAP video=1")
            self.assertGreater(video["burst_vision_kv_tokens"], 0)
            self.assertIn("SKIPPED native V video", stderr.getvalue())
            self.assertIn("SKIPPED", bench.format_markdown_summary({"runs": [], "video_runs": res["video_runs"]}))

    def test_parse_args_video_flags(self):
        self.assertEqual(bench.parse_args([]).video_frames, 0)
        args = bench.parse_args(["--video-frames", "4", "--video-size", "256"])
        self.assertEqual((args.video_frames, args.video_size), (4, 256))

    def test_register_video_wire_and_errors(self):
        client = bench.EnginePipeClient.__new__(bench.EnginePipeClient)
        sent = []
        replies = ["@@IMG 7 514 170000 0.0480", "@@IMG 9 1 0 0.001", "@@ERR video_not_supported"]
        client._write_all = sent.append
        client._readline_str = lambda timeout_s=None: replies.pop(0)
        reg = client.register_video(7, 4, 512, 512, Path("/dev/shm/clip.rgb"))
        self.assertEqual(sent[0], b"V 7 4 512 512 /dev/shm/clip.rgb\n")
        self.assertEqual((reg["rows"], reg["first_id"], reg["engine_encode_ms"]), (514, 170000, 48.0))
        with self.assertRaisesRegex(RuntimeError, "Mismatched"):
            client.register_video(8, 4, 512, 512, Path("/dev/shm/clip.rgb"))
        with self.assertRaisesRegex(RuntimeError, "V rejected"):
            client.register_video(9, 4, 512, 512, Path("/dev/shm/clip.rgb"))


if __name__ == "__main__":
    unittest.main()
