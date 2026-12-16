"""CPU-only video frame parity and Ollama timing checks (#291)."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest.mock import patch

import universal_server as server
import test_vision_routing as vision
import test_ollama_compat as ollama
import test_universal_server as serving
from test_wave15s_ollama_api import open_webui_rates

def digest(data):
    return hashlib.sha256(data).hexdigest()


def ff(*args):
    return subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *map(str, args)],
                          stdin=subprocess.DEVNULL, check=True, stdout=subprocess.PIPE, timeout=45).stdout


def seek_oracle(path, limit):
    # Use the legacy seek-per-frame path as the independent RGB reference.
    with patch.dict(os.environ, ARCANE_VIDEO_SINGLE_DECODE="0"):
        rows = server._extract_video_frames("", limit, (path.read_bytes(), path.suffix))
    return [(at, *server._read_image(server._ImageSource(url, "auto"))) for url, at in rows]


def receipts(rows):
    return [(at, w, h, digest(pixels)) for at, w, h, pixels in rows]


class ClipStaging(unittest.TestCase):
    def test_writer_is_closed_before_consumer_and_private_path_is_removed(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory:
                writers = []
                original_open = Path.open

                def remember_writer(path, mode="r", *args, **kwargs):
                    handle = original_open(path, mode, *args, **kwargs)
                    if mode == "wb":
                        writers.append(handle)
                    return handle

                def consume():
                    with server._staged_video_clip(b"clip bytes", ".mp4") as staged:
                        path = Path(staged)
                        self.assertEqual(path.suffix, ".mp4")
                        self.assertEqual(path.parent.parent, Path(directory))
                        self.assertEqual(len(writers), 1)
                        self.assertTrue(writers[0].closed)
                        self.assertEqual(path.read_bytes(), b"clip bytes")
                        if fail:
                            raise ValueError("consumer failed")

                with patch.object(server, "_rgb_staging_dir", return_value=directory), \
                        patch.object(Path, "open", remember_writer):
                    if fail:
                        with self.assertRaisesRegex(ValueError, "consumer failed"):
                            consume()
                    else:
                        consume()
                self.assertEqual(list(Path(directory).iterdir()), [])


class SingleDecode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="arcane-video-")
        cls.addClassCleanup(temp.cleanup)
        cls.root = root = Path(temp.name)
        for name, rate, duration, extra in (
                ("cfr", "30", "4", []),
                ("vfr", "30", "4", ["-vf", "select='not(mod(n,2))+not(mod(n,7))'", "-fps_mode", "vfr"]),
                ("boundary", "30", "59.2", []),
                ("sparse", "7", "1.25", []),
                ("ntsc", "30000/1001", "2", []),
                ("tenbit", "12", "1.5", ["-pix_fmt", "yuv420p10le"])):
            path = root / (name + ".mp4")
            ff("-f", "lavfi", "-i", f"testsrc2=size=160x112:rate={rate}:duration={duration}",
               *extra, "-c:v", "libx264", "-threads:v", "2", "-g", "240", "-keyint_min", "240",
               "-sc_threshold", "0", "-bf", "3", "-movflags", "+faststart", path)
        ff("-i", root/"vfr.mp4", "-c", "copy", "-output_ts_offset", "2", root/"offset.mp4")
        ff("-display_rotation:v:0", "90", "-i", root/"vfr.mp4", "-c", "copy", root/"rotated.mp4")
        rotation = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream_side_data=rotation",
                                            "-of", "csv=p=0", str(root/"rotated.mp4")],
                                           stdin=subprocess.DEVNULL, timeout=45)
        assert b"90" in rotation, rotation
        ff("-i", root/"vfr.mp4", "-i", root/"cfr.mp4", "-map", "0:v", "-map", "1:v",
           "-c", "copy", root/"multi.mp4")
        ff("-i", root/"vfr.mp4", "-f", "lavfi", "-i", "sine=duration=4.3", "-c:v", "copy",
           "-c:a", "aac", root/"audio.mp4")

    def setUp(self):
        self.enterContext(patch.dict(os.environ, ARCANE_VIDEO_SINGLE_DECODE="1", ARCANE_VIDEO_NATIVE="1",
                                     ARCANE_VIDEO_MAX_FRAMES="8"))

    def compare(self, name, limit, fast=True):
        path = self.root / (name + ".mp4")
        expected = seek_oracle(path, limit)
        starts = []
        popen = subprocess.Popen

        def launch(argv, *a, **kw):
            starts.append(argv)
            return popen(argv, *a, **kw)

        with patch.object(subprocess, "Popen", side_effect=launch):
            with patch.object(base64, "b64encode", side_effect=AssertionError("internal base64")) if fast else patch.dict(os.environ, {}):
                got = server._extract_video_frames("", limit, (path.read_bytes(), path.suffix))
        if fast:
            self.assertEqual([Path(cmd[0]).name for cmd in starts], ["ffprobe", "ffmpeg"])
            for cmd in starts:
                self.assertIn("-format_whitelist", cmd)
                self.assertEqual(cmd[cmd.index("-protocol_whitelist") + 1], "file,pipe")
                self.assertEqual(cmd[cmd.index("-format_whitelist") + 1], "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi")
            cmd = starts[-1]
            self.assertNotIn("-ss", cmd)
            self.assertNotIn("png", cmd)
            self.assertIn("rgb24", cmd)
            self.assertIn("rawvideo", cmd)
            self.assertTrue(all(isinstance(f, server._RGBFrame) for f, _ in got))
            actual = [(at, f.width, f.height, f.pixels) for f, at in got]
        else:
            self.assertTrue(all(isinstance(f, str) and f.startswith("data:image/png;") for f, _ in got))
            actual = [(at, *server._read_image(server._ImageSource(f))) for f, at in got]
        self.assertEqual(receipts(expected), receipts(actual))
        print(f"{name} requested={limit} matched={len(got)} distinct={len(set(r[-1] for r in receipts(actual)))}"
              f" ffmpeg={len(starts)-1} rgb={digest(b''.join(r[-1] for r in actual))}", flush=True)
        return got

    def test_long_gop_cfr_and_vfr(self):
        for name in ("cfr", "vfr"):
            with self.subTest(name=name):
                pkt = json.loads(subprocess.check_output([
                    "ffprobe", "-v", "error", "-show_entries", "packet=pts,flags",
                    "-of", "json", str(self.root/(name + ".mp4"))],
                    stdin=subprocess.DEVNULL, timeout=45))["packets"]
                self.assertEqual(sum("K" in p["flags"] for p in pkt), 1)
                pts = sorted(int(p["pts"]) for p in pkt)
                self.assertGreater(len(pts), 50)
                self.assertEqual(len({b-a for a, b in zip(pts, pts[1:])}) > 1, name == "vfr")
                self.assertEqual(len(self.compare(name, 8)), 8)

    def test_equal_pts_3700ms_is_111_not_112(self):
        got = self.compare("boundary", 8)
        path = self.root/"boundary.mp4"
        def rgb(expr):
            return ff("-i", path, "-vf", f"select='{expr}'", "-frames:v", "1",
                      "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
        self.assertEqual(got[0][1], 3.7)
        correct, following = rgb("eq(n,111)"), rgb("eq(n,112)")
        self.assertNotEqual(correct, following)
        self.assertEqual(digest(got[0][0].pixels), digest(correct))
        self.assertLess(56832 * (1/15360), 3.7)
        self.assertEqual(rgb("gte(t,3.7)"), following, "floating negative control")

    def test_repeated_frames_and_partial_tail(self):
        got = self.compare("sparse", 16)
        self.assertEqual(len(got), 14)
        self.assertEqual(len({id(f) for f, at in got}), 8)

    def test_all_64_thresholds_at_fractional_rate(self):
        got = self.compare("ntsc", 64)
        self.assertEqual(len(got), 63)

    def test_seek_is_noninteractive_and_cleans_up_staged_clip(self):
        clip = ((self.root / "ntsc.mp4").read_bytes(), ".mp4")
        for error in (None, subprocess.CalledProcessError(1, "ffmpeg"),
                      subprocess.TimeoutExpired("ffmpeg", server._VIDEO_TIMEOUT)):
            with self.subTest(error=error), patch.dict(os.environ, ARCANE_VIDEO_SINGLE_DECODE="0"), \
                    patch.object(subprocess, "run", wraps=subprocess.run, side_effect=error) as seek:
                if error is None:
                    self.assertEqual(len(server._extract_video_frames("", 2, clip)), 2)
                else:
                    with self.assertRaises(server.ChatRequestError) as raised:
                        server._extract_video_frames("", 2, clip)
                    self.assertIs(raised.exception.__cause__, error)
                self.assertEqual(seek.call_count, 2 if error is None else 1)
                for call in seek.call_args_list:
                    cmd = call.args[0]
                    self.assertIn("-ss", cmd)
                    self.assertIn("-nostdin", cmd)
                    self.assertEqual(call.kwargs["stdin"], subprocess.DEVNULL)
                    self.assertEqual(call.kwargs["timeout"], server._VIDEO_TIMEOUT)
                    directory = Path(cmd[cmd.index("-i") + 1]).parent
                    self.assertFalse(directory.exists(), directory)

    def test_untuned_streams_use_legacy_rgb(self):
        for name in ("tenbit", "offset", "rotated", "multi", "audio"):
            with self.subTest(name=name):
                self.compare(name, 4, fast=False)
        with patch.dict(os.environ, ARCANE_VIDEO_SINGLE_DECODE="0"):
            self.compare("cfr", 2, fast=False)

    def test_native_key_pixels_and_cleanup_including_rejection(self):
        path = self.root/"sparse.mp4"
        oracle = seek_oracle(path, 16)
        data = b"".join(row[-1] for row in oracle)
        key = int(digest(b"video:14:160x112:" + data)[:8], 16) & ((1 << 29)-1)
        part = {"type": "video", "video": "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()}
        for reject in (False, True):
            pipe = vision.VideoPipe({"vision": "1", "video": "1"}, reject=reject)
            with patch.dict(os.environ, ARCANE_VIDEO_MAX_FRAMES="16"), \
                    patch.object(pipe, "_write_all", wraps=pipe._write_all) as write, \
                    patch.object(server, "_read_image", side_effect=AssertionError("re-decoded RGB")), \
                    patch.object(base64, "b64encode", side_effect=AssertionError("internal base64")):
                status, body = vision.NativeVideoAudioTest().chat(pipe, [part])
            self.assertEqual(status, 400 if reject else 200, body)
            self.assertEqual(len(pipe.videos), 1)
            self.assertEqual(pipe.images, [])
            n, w, h, name, rgb = pipe.videos[0]
            self.assertEqual((n, w, h), (14, 160, 112))
            self.assertEqual(digest(rgb), digest(data))
            self.assertEqual(write.call_args_list[0].args[0], f"V {key} 14 160 112 {name}\n".encode())
            self.assertFalse(name.exists())
            self.assertEqual(bool(pipe.prompts), not reject)

    def test_image_burst_and_helper_labels(self):
        path = self.root/"vfr.mp4"
        oracle = seek_oracle(path, 8)
        part = {"type": "video", "video": "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()}
        pipe = vision.VideoPipe({"vision": "1", "video": "0"})
        case = vision.NativeVideoAudioTest()
        status, body = case.chat(pipe, [part])
        self.assertEqual(status, 200, body)
        self.assertFalse(pipe.videos)
        self.assertEqual([digest(row[3]) for row in pipe.images], [digest(row[3]) for row in oracle])
        for i, (at, *_) in enumerate(oracle, 1):
            self.assertIn(f"[Frame {i}/8 t={at:.2f}s]", case.text(pipe))
        messages, images = server._mark_chat_images([{"role":"user", "content":[part]}],
                                                    vision.VideoPipe({"vision":"0"}), vision_helper=object())
        decoded = server._decode_images(images)
        self.assertEqual([digest(pixels) for w,h,pixels in decoded.values()], [digest(row[3]) for row in oracle])
        self.assertIn("[Frame 1/8", messages[0]["content"][0]["text"])

    def test_corrupt_clip_has_no_partial_command(self):
        path = self.root/"cfr.mp4"
        part = {"type": "video", "video": "data:video/mp4;base64," +
                base64.b64encode(path.read_bytes()[:len(path.read_bytes())//2]).decode()}
        pipe = vision.VideoPipe({"vision":"1","video":"1"})
        code, _ = vision.NativeVideoAudioTest().chat(pipe, [part])
        self.assertEqual(code, 400)
        self.assertFalse(pipe.videos or pipe.images or pipe.prompts)

    def test_limits_apply_before_decode(self):
        path = self.root/"cfr.mp4"
        clip = (path.read_bytes(), ".mp4")
        for limit in (0, 65):
            with self.assertRaises(server.ChatRequestError):
                server._extract_video_frames("", limit, clip)
        with patch.object(server, "_IMAGE_BYTES", 5), self.assertRaises(server.ChatRequestError):
            server._extract_video_frames("", 1, clip)
        with patch.object(server, "_VIDEO_RGB_BYTES", 160*112*3*8-1), self.assertRaises(server.ChatRequestError):
            server._extract_video_frames("", 8, clip)

    def test_packet_receipts_fail_closed(self):
        good = b"0 1/10 1 3\n"
        for payload, records in [(b"",b""), (b"aa",good), (b"aaaa",good), (b"aaa",b""),
                                 (b"aaa",b"0 1/11 1 3\n"), (b"aaa",b"0 1/10 1 2\n"),
                                 (b"aaa",b"0 1/10 0 3\n"), (b"aaa",b"1 1/10 1 3\n"),
                                 (b"aaa",b"0 1/10 9007199254740992 3\n"),
                                 (b"aaaaaa",good + b"1 1/10 1 3\n")]:
            def emit(cmd, out, cap):
                out.write(payload)
                return records
            with self.subTest(records=records), patch.object(server,"_video_pipe",side_effect=emit), self.assertRaises(ValueError):
                server._sample_rgb("ffmpeg", [], "x", (1,1,Fraction(1,10)), [.1,.2])

    def test_drain_limits_timeout_and_child_failure(self):
        for code, error in [("print('123456')",ValueError), ("import sys; sys.stderr.write('a'*70000)",ValueError),
                            ("raise SystemExit(3)",ValueError), ("import time; time.sleep(5)",subprocess.TimeoutExpired)]:
            with self.subTest(code=code), patch.object(server,"_VIDEO_TIMEOUT",.5), self.assertRaises(error):
                server._video_pipe([sys.executable,"-c",code], io.BytesIO(), 5)


class NativePipe(server.EngineWorker):
    """Real Python worker protocol reader over scripted F/G and F/G2 lines."""
    arch, slots, ctx, card_spec, eos_id = "llama", 2, 8192, "0", -1
    supports_sampling = True

    def __init__(self):
        import threading
        from collections import deque
        self.lock = threading.Lock()
        self.lines = deque()
        self.has_g2 = True
        self.output = b"ABCDE"
        self.restored = 0
        self.done_count = None
        self.fed_ms = "12.34"
        self.done_ms = None
        self.first = None
        self.eos = False
        self.context = False
        self.pending = None
        self.commands = []
        self.prompt_size = -1
        self.legacy = False

    def _write_all(self, data):
        for line in data.decode().splitlines():
            self.commands.append(line)
            cmd, *args = line.split()
            if cmd in ("R", "S"):
                self.lines.append(b"@@OK")
            elif cmd == "F":
                self.prompt_size = p = len(args)
                first = self.pending if self.pending is not None else self.output[0] if self.output else 13
                fields = "" if self.legacy else (" restored=bad" if self.restored is None else
                         f" restored={self.restored} eval={p-self.restored} restore_ms=0.00")
                self.lines.append(f"@@FED {p} {first} {self.fed_ms}{fields}".encode())
            elif cmd in ("G", "G2"):
                assert cmd == ("G2" if self.has_g2 else "G")
                assert int(args[0]) >= len(self.output)
                self.lines.extend(f"@@TOK {t}".encode() for t in self.output)
                if self.eos:
                    self.lines.append(b"@@EOS 13")
                n = len(self.output) if self.done_count is None else self.done_count
                ms = self.done_ms if self.done_ms is not None else f"{max(0,n-1)*20:.2f}"
                suffix = " reason=context" if self.context else ""
                self.lines.append(f"@@DONE {n} {ms}{suffix}".encode())
            else:
                raise AssertionError(line)

    def _readline_bytes(self):
        return self.lines.popleft()

    def _read_lines_batch(self):
        # All verified IDs can arrive in a burst. Python callback spacing is irrelevant.
        lines = list(self.lines)
        self.lines.clear()
        return lines


ROUTES = ("/api/chat", "/api/generate")


def payload(path, stream, limit, **options):
    body = {"messages": [{"role": "user", "content": "Hello"}]} if path == ROUTES[0] else {"prompt": "Hello"}
    return {**body, "stream": stream, "options": {"num_predict": limit, **options}}


class NativeTimings(unittest.TestCase):
    start = ollama.OllamaCompatTests.start
    request = ollama.OllamaCompatTests.request

    def setUp(self):
        self.worker = self.start(NativePipe())
        self.enterContext(patch.dict(os.environ, ARCANE_OLLAMA_TIMING="usage"))

    def terminal(self, path, stream, limit=None, text=None, **options):
        if limit is None:
            limit = max(1, len(self.worker.output))
        # Wall duration includes request overhead. Give it room for the injected wire timings.
        with patch.object(server.time, "perf_counter_ns", side_effect=iter(range(0, 10**12, 25_000_000))):
            status, headers, raw = self.request("POST", path, payload(path, stream, limit, **options))
        self.assertEqual(status, 200, raw)
        rows = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(sum(r["done"] for r in rows), 1)
        self.assertTrue(rows[-1]["done"])
        if not stream:
            self.assertEqual(len(rows), 1)
        for row in rows[:-1]:
            self.assertFalse(set(row) & {"eval_count","eval_duration","prompt_eval_count","prompt_eval_duration",
                                         "x_arcane_timing","total_duration"})
        actual = "".join(row["message"]["content"] if path == ROUTES[0] else row["response"] for row in rows)
        self.assertEqual(actual, self.worker.output.decode() if text is None else text)
        final = rows[-1]
        if limit:
            self.assertEqual(final["prompt_eval_count"], self.worker.prompt_size)
        else:
            self.assertGreater(final["prompt_eval_count"], 0)
            self.assertFalse(self.worker.commands)
        for field in ("total_duration","prompt_eval_duration","eval_duration"):
            if field in final:
                self.assertIs(type(final[field]), int)
                self.assertGreater(final[field], 0)
        return final

    def test_g_and_g2_caps_preserve_full_counts_and_do_not_time_pending_id(self):
        for g2 in (True, False):
            self.worker.has_g2, self.worker.legacy = g2, not g2
            for n in (0, 1, 2, 5, 256):
                self.worker.output = b"A"*n
                self.worker.eos = n == 0
                for path in ROUTES:
                    for stream in (False, True):
                        with self.subTest(n=n, g2=g2, path=path, stream=stream):
                            event = self.terminal(path, stream)
                            self.assertEqual(event["prompt_eval_duration"], 12_340_000)
                            self.assertEqual(event["eval_count"], n)
                            self.assertNotIn("eval_duration", event)
                            self.assertEqual(open_webui_rates(event), ("N/A",round(self.worker.prompt_size/.01234,2)))
                            detail = event["x_arcane_timing"]
                            self.assertEqual(detail["completion_tokens"], n)
                            if n <= 1:
                                self.assertNotIn("post_first_tokens_per_second", detail)
                            else:
                                self.assertEqual(detail["post_first_tokens"], n-1)
                                self.assertEqual(detail["post_first_duration_ns"], (n-1)*20_000_000)
                                self.assertEqual(detail["post_first_tokens_per_second"], 50.0)

    def test_opt_in_webui_rate_uses_real_duration_and_only_timed_outputs(self):
        with patch.dict(os.environ, ARCANE_OLLAMA_TIMING="post_first"):
            for n in (0, 1, 2, 5, 256):
                self.worker.output = b"A"*n
                for path in ROUTES:
                    for stream in (True, False):
                        with self.subTest(n=n,path=path,stream=stream):
                            event = self.terminal(path, stream)
                            self.assertEqual(event["eval_count"], n-1 if n>1 else n)
                            self.assertEqual(event["x_arcane_timing"]["completion_tokens"], n)
                            self.assertEqual(open_webui_rates(event)[0], 50.0 if n>1 else "N/A")
                            if n > 1:
                                self.assertEqual(event["eval_duration"], (n-1)*20_000_000)
                                self.assertLessEqual(event["eval_duration"]+event["prompt_eval_duration"],
                                                     event["total_duration"])
                            else:
                                self.assertNotIn("eval_duration", event)

    def test_cached_or_invalid_prompt_never_gets_a_cold_rate(self):
        with patch.dict(os.environ, ARCANE_OLLAMA_TIMING="post_first"):
            for restored in (2, None, 10**6, -1):
                self.worker.restored = restored
                for path in ROUTES:
                    for stream in (True, False):
                        event = self.terminal(path, stream)
                        self.assertNotIn("prompt_eval_duration", event)
                        self.assertNotIn("prompt_tokens_per_second", event["x_arcane_timing"])
                        self.assertEqual(open_webui_rates(event), (50.0,"N/A"))

    def test_default_native_context_eos_and_bursts(self):
        with patch.dict(os.environ, ARCANE_OLLAMA_TIMING=""):
            for context in (True, False):
                self.worker.context, self.worker.eos = context, not context
                self.worker.done_ms = "88.01"
                event = self.terminal(ROUTES[0], True, limit=10)
                self.assertEqual(event["done_reason"], "length" if context else "stop")
                self.assertEqual(event["eval_count"], 5)
                self.assertNotIn("eval_duration", event)
                detail = event["x_arcane_timing"]
                self.assertEqual(detail["basis"], "worker_generation_wall_including_stdout")
                self.assertEqual(detail["post_first_duration_ns"], 88_010_000)
                self.assertAlmostEqual(detail["post_first_tokens_per_second"], 4/.08801)

    def test_clipped_or_unmatched_worker_times_do_not_generate_rates(self):
        with patch.dict(os.environ, ARCANE_OLLAMA_TIMING="post_first"):
            self.worker.output = b"abXYZextra"
            for path in ROUTES:
                for stream in (False,True):
                    event = self.terminal(path, stream, text="ab", stop=["XYZ"])
                    self.assertEqual(event["eval_count"], 5)
                    self.assertEqual(event["done_reason"], "stop")
                    self.assertNotIn("eval_duration", event)
                    self.assertNotIn("post_first_tokens_per_second", event["x_arcane_timing"])
            for field, bad in (("pending", 33), ("done_count",77), ("done_ms","nan"), ("done_ms","0.00"),
                               ("done_ms","-2.4"), ("done_ms","1.1234567"), ("done_ms","9"*5000)):
                with self.subTest(field=field, value=str(bad)[:10]), patch.object(self.worker,field,bad):
                    event = self.terminal(ROUTES[1], False)
                    self.assertEqual(event["eval_count"], 10)
                    self.assertNotIn("eval_duration", event)
                    self.assertNotIn("post_first_tokens_per_second", event["x_arcane_timing"])

    def test_no_work_no_rates_and_bad_fed_time(self):
        self.worker.output = b""
        for path in ROUTES:
            event = self.terminal(path, False, limit=0)
            self.assertEqual(event["eval_count"], 0)
            self.assertEqual(open_webui_rates(event), ("N/A","N/A"))
            self.assertNotIn("eval_duration", event)
        self.worker.output = b"AA"
        for bad in ("inf", "nan", "0.00", "-1", "1e10", "9"*5000):
            self.worker.fed_ms = bad
            self.assertNotIn("prompt_eval_duration", self.terminal(ROUTES[0], True))

    def test_exclusive_sampled_request_on_wide_scheduler_uses_native_receipt(self):
        sched = server.ContinuousBatchScheduler(self.worker)
        self.addCleanup(sched.close)
        self.pool.primary.scheduler = sched
        with patch.dict(os.environ, ARCANE_OLLAMA_TIMING="post_first"):
            for path in ROUTES:
                for stream in (False,True):
                    event = self.terminal(path, stream, temperature=0.5)
                    self.assertEqual(event["prompt_eval_duration"], 12_340_000)
                    self.assertEqual(event["eval_duration"], 80_000_000)
                    self.assertEqual(open_webui_rates(event)[0], 50.0)


class WideTimings(unittest.TestCase):
    setUp = serving.WideMtpServingTest.setUp
    http = serving.WideMtpServingTest.http

    def test_wide_modes_stream_and_buffered(self):
        self.worker.ctx = 8192
        for n in (1,2,5,64):
            for path in ROUTES:
                for stream in (True,False):
                    for mode in ("usage", "post_first"):
                        with self.subTest(n=n, path=path, stream=stream, mode=mode):
                            times = [0,1,2,*(51+i*20 for i in range(n)),51+n*20]
                            with patch.dict(os.environ, ARCANE_OLLAMA_TIMING=mode), \
                                    patch.object(server.time,"perf_counter_ns",side_effect=[t*1_000_000 for t in times]):
                                raw = self.http(path, payload(path, stream, n))
                            event = json.loads(raw.splitlines()[-1])
                            self.assertEqual(event["prompt_eval_duration"],50_000_000)
                            detail = event["x_arcane_timing"]
                            self.assertEqual(detail["completion_tokens"],n)
                            self.assertEqual(event["eval_count"], n-1 if mode=="post_first" and n>1 else n)
                            if n > 1:
                                self.assertEqual(detail["post_first_duration_ns"], (n-1)*20_000_000)
                                self.assertEqual(detail["post_first_tokens_per_second"],50.0)
                            if mode=="post_first" and n>1:
                                self.assertEqual(open_webui_rates(event)[0],50.0)
                            else:
                                self.assertNotIn("eval_duration",event)

    def test_native_single_pending_token_never_gets_an_ipc_rate(self):
        for delay in (20_000, 200_000):
            c = server._GenerationClock(0)
            with patch.object(server.time, "perf_counter_ns", side_effect=[1,5_000_000,5_000_000+delay,6_000_000]):
                c.start()
                c.prefill()
                c.token(True)
                c.finish()
            self.assertNotIn("eval_duration", c.fields(4,1,0,True))


class ProbeGuardTests(unittest.TestCase):
    def test_malformed_probe_metadata_never_crashes(self):
        for bad_probe in (
            {"streams": None, "format": {"start_time": "0.000000"}},
            {"streams": [{"tags": None, "codec_name": "h264", "pix_fmt": "yuv420p", "start_pts": 0}], "format": {"start_time": "0.000000"}},
            {"streams": [{"codec_name": "h264", "pix_fmt": "yuv420p", "start_pts": 0, "width": None, "height": 120}], "format": {"start_time": "0.000000"}},
            {"streams": [{"codec_name": "h264", "pix_fmt": "yuv420p", "start_pts": 0, "width": 160, "height": 120, "time_base": None}], "format": {"start_time": "0.000000"}},
        ):
            self.assertIsNone(server._video_rgb_stream(bad_probe))


if __name__ == "__main__":
    unittest.main()
