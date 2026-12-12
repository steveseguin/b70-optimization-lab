"""CPU-only tests for Arcane replica startup and wide serving."""
import concurrent.futures
import contextlib
import http.client
import io
import json
import os
import threading
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import universal_server as server
else:
    import universal_server as server


def spawn(groups, slots=1):
    return server._spawn_replicas(
        engine_bin="fake", on_card=None, card_groups=groups, gguf="fake.gguf",
        ctx=8192, kv="f16", mtp=0, slots=slots, ple="", mtp_adaptive=False,
        mtp_tau=None, mtp_tau_cum=None,
    )


class FakeEngine:
    def __init__(self, slots=1, fail_on_close=False):
        self.slots = slots
        self.close_count = 0
        self.fail_on_close = fail_on_close

    def close(self):
        self.close_count += 1
        if self.fail_on_close:
            raise RuntimeError("synthetic shutdown error")


class ReplicaStartupTest(unittest.TestCase):
    def test_closes_workers_that_finish_after_a_failure(self):
        early = FakeEngine(fail_on_close=True)
        late = FakeEngine()
        failure = RuntimeError("synthetic load error")
        allow_late_success = threading.Event()

        class Executor(concurrent.futures.ThreadPoolExecutor):
            def __exit__(self, *args):
                allow_late_success.set()
                return super().__exit__(*args)

        def engine(_bin, _on_card, _card, card_spec, *_args, **_kwargs):
            if card_spec == "0":
                return early
            if card_spec == "1":
                raise failure
            self.assertTrue(allow_late_success.wait(timeout=3))
            return late

        # Consume a success before the failure, with another worker still loading.
        def order(futures):
            return iter(futures)

        stderr = io.StringIO()
        with (patch.object(server, "EngineWorker", side_effect=engine),
              patch.object(server.concurrent.futures, "ThreadPoolExecutor", Executor),
              patch.object(server.concurrent.futures, "as_completed", side_effect=order),
              contextlib.redirect_stderr(stderr)):
            with self.assertRaises(RuntimeError) as received:
                spawn(["0", "1", "2"])
        self.assertIs(received.exception, failure)
        self.assertEqual((early.close_count, late.close_count), (1, 1))
        self.assertIn("synthetic shutdown error", stderr.getvalue())

    def test_closes_accepted_worker_if_a_later_submission_fails(self):
        first = FakeEngine()
        failure = RuntimeError("synthetic submit failure")

        class Executor(concurrent.futures.ThreadPoolExecutor):
            def submit(self, fn, idx, group):
                if idx == 1:
                    raise failure
                return super().submit(fn, idx, group)

        with (patch.object(server, "EngineWorker", return_value=first),
              patch.object(server.concurrent.futures, "ThreadPoolExecutor", Executor)):
            with self.assertRaises(RuntimeError) as received:
                spawn(["0", "1"])
        self.assertIs(received.exception, failure)
        self.assertEqual(first.close_count, 1)

    def test_successful_pool_keeps_configured_order(self):
        engines = {s: FakeEngine() for s in ("0,1", "2,3", "4,5")}

        def engine(_bin, _on_card, _card, card_spec, *_args, **_kwargs):
            return engines[card_spec]

        with (patch.object(server, "EngineWorker", side_effect=engine),
              patch.object(server.concurrent.futures, "as_completed", side_effect=lambda fs: reversed(list(fs)))):
            pool = spawn(["0,1", "2,3", "4,5"])
        self.assertEqual([r.card_spec for r in pool.replicas], ["0,1", "2,3", "4,5"])
        self.assertEqual([e.close_count for e in engines.values()], [0, 0, 0])
        pool.close()
        self.assertEqual([e.close_count for e in engines.values()], [1, 1, 1])

    def test_closes_engine_when_scheduler_construction_fails(self):
        for groups in (["0"], ["0", "1"]):
            with self.subTest(groups=groups):
                failed = FakeEngine(slots=2, fail_on_close=True)
                healthy = FakeEngine(slots=2)
                failure = RuntimeError("synthetic scheduler startup error")

                def engine(_bin, _on_card, _card, card_spec, *_args, **_kwargs):
                    return failed if card_spec == "0" else healthy

                def scheduler(eng):
                    if eng is failed:
                        raise failure
                    return healthy_scheduler

                stderr = io.StringIO()
                with (patch.object(server, "EngineWorker", side_effect=engine),
                      patch.object(server, "ContinuousBatchScheduler", side_effect=scheduler) as create_scheduler,
                      contextlib.redirect_stderr(stderr)):
                    healthy_scheduler = Mock()
                    with self.assertRaises(RuntimeError) as received:
                        spawn(groups, slots=2)
                self.assertIs(received.exception, failure)
                self.assertEqual(failed.close_count, 1)
                self.assertIn("synthetic shutdown error", stderr.getvalue())
                self.assertEqual(create_scheduler.call_count, len(groups))
                self.assertEqual(healthy.close_count, len(groups) - 1)
                self.assertEqual(healthy_scheduler.close.call_count, len(groups) - 1)

    def test_closes_engine_when_wide_thread_cannot_start(self):
        engine = FakeEngine(slots=2)
        engine.card_spec = "0"
        failure = RuntimeError("can't start new thread")
        with (patch.object(server, "EngineWorker", return_value=engine),
              patch.object(server.threading.Thread, "start", side_effect=failure)):
            with self.assertRaises(RuntimeError) as received:
                spawn(["0"], slots=2)
        self.assertIs(received.exception, failure)
        self.assertEqual(engine.close_count, 1)

    def test_single_replica_remains_synchronous(self):
        engine = FakeEngine()
        with (patch.object(server, "EngineWorker", return_value=engine),
              patch.object(server.concurrent.futures, "ThreadPoolExecutor", side_effect=AssertionError)):
            pool = spawn(["0"])
        self.assertIs(pool.primary.engine, engine)
        pool.close()
        self.assertEqual(engine.close_count, 1)


class P2pArgTest(unittest.TestCase):
    def test_health_p2p_policy_uses_native_integer_prefix(self):
        cases = (
            (None, "auto"),
            ("", "auto"),
            (" ", "off"),
            ("0", "off"),
            ("00", "off"),
            ("1", "auto"),
            (" -002tail", "auto"),
            ("+000tail", "off"),
            ("yes", "off"),
            ("off", "off"),
            ("1e2", "auto"),
            ("+ 1", "off"),
            ("٠١", "off"),
        )
        eng = server.EngineWorker.__new__(server.EngineWorker)
        eng.__dict__.update(
            ready=True, arch="qwen4exp", mode="lossless", kv="f16", ctx=4096,
            tp=2, p2p=None, mtp=0, mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None,
            spec_kind="none", dflash_spec=0, observed_spec_kind=None,
            observed_spec_depth=None, slots=1, card_spec="0,1",
        )
        replica = server.ReplicaWorker(index=0, engine=eng, scheduler=None, card_spec="0,1")
        handler = server.make_http_handler(server.ReplicaPool([replica]), None, "mock", "qwen4", ["0,1"], 0)

        def get_mode():
            with contextlib.closing(http.client.HTTPConnection(*httpd.server_address, timeout=2)) as conn:
                conn.request("GET", "/health")
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                return json.load(response)["p2p"]

        with server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as httpd:
            thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                for raw, expected in cases:
                    with self.subTest(raw=raw), patch.dict(os.environ):
                        if raw is None:
                            os.environ.pop("B70_TP_P2P", None)
                        else:
                            os.environ["B70_TP_P2P"] = raw
                        self.assertEqual(get_mode(), expected)
                for explicit, raw in (("auto", "0"), ("off", "1")):
                    with self.subTest(explicit=explicit), patch.dict(os.environ, {"B70_TP_P2P": raw}):
                        eng.p2p = explicit
                        self.assertEqual(get_mode(), explicit)
            finally:
                httpd.shutdown()
                thread.join()

    def test_validate_and_parse_p2p_flags(self):
        server.validate_p2p_mode(None)
        server.validate_p2p_mode("auto")
        server.validate_p2p_mode("off")
        with self.assertRaises(ValueError):
            server.validate_p2p_mode("bogus")

        ap = server.build_arg_parser()
        base = ["--engine-bin", "/bin/true", "--model", "/tmp/m.gguf"]
        self.assertIsNone(ap.parse_args(base).p2p)
        self.assertEqual(ap.parse_args(base + ["--no-p2p"]).p2p, "off")
        self.assertEqual(ap.parse_args(base + ["--p2p", "off"]).p2p, "off")
        self.assertEqual(ap.parse_args(base + ["--p2p", "auto"]).p2p, "auto")
        self.assertEqual(ap.parse_args(base + ["--no-p2p", "--p2p", "auto"]).p2p, "auto")

    def test_engine_worker_forwards_p2p_flag_and_env(self):
        captured = {}

        class FakeProc:
            def __init__(self, cmd, **kwargs):
                captured["cmd"] = list(cmd)
                captured["env"] = dict(kwargs.get("env") or {})
                self.stdin = Mock(fileno=lambda: 0)
                self.stdout = Mock(fileno=lambda: 1)

            def poll(self):
                return None

        with (patch.object(server.subprocess, "Popen", side_effect=FakeProc),
              patch.object(server.EngineWorker, "_wait_until_ready", return_value=None)):
            w = server.EngineWorker("/bin/b70_engine", None, 0, "0,1", "/tmp/m.gguf", 4096, "f16", p2p="off")
        self.assertIn("--p2p", captured["cmd"])
        self.assertEqual(captured["cmd"][captured["cmd"].index("--p2p") + 1], "off")
        self.assertEqual(captured["env"].get("B70_TP_P2P"), "0")
        self.assertEqual(w.p2p, "off")


class WidePipe(server.EngineWorker):
    """Exercise the real READY/command/reply parser with a deterministic greedy model."""

    def __init__(self, *, mtp=2, advertised=True, ctx=32, dflash_spec=0, prefill_window=0, caps=None):
        # caps: optional @@CAP tokens (e.g. "wide_mask=1 slot_chunk=1"); None = a legacy bundle without @@CAP.
        self._cap_line = f"@@CAP g2=1 {caps}\n".encode() if caps is not None else None
        self.on_wide = None
        flag = "" if advertised is None else f" wide_mtp={int(advertised)}"
        kind = "dflash2" if dflash_spec else "mtp"
        self.reply = (f"@@READY arch=qwen4exp ctx={ctx} eos=999 slots=2 "
                      f"mtp={mtp} spec={kind}{flag} wide_df2_prefill_window={prefill_window}\n").encode()
        self.commands = []
        self.on_wm = None
        self.accept_limit = {}
        self.cur_pos = 0
        with patch.object(server.subprocess, "Popen"):
            super().__init__("fake", None, 0, "0", "fake.gguf", ctx, "f16", mtp=0 if dflash_spec else 2,
                             slots=2, dflash="drafter" if dflash_spec else "", dflash_spec=dflash_spec)

    def _readline_bytes(self):
        if self._cap_line is not None:
            line, self._cap_line = self._cap_line, None
            return line
        reply, self.reply = self.reply, None
        return reply

    def _write_all(self, data):
        fields = data.decode("ascii").split()
        cmd = fields[0]
        if cmd in ("WN", "WC") and self.on_wide:
            override = self.on_wide(cmd)
            if override is not None:
                self.commands.append((cmd, fields[1:]))
                self.reply = override
                return
        if cmd == "WC":
            slot, pos0, need = int(fields[1]), int(fields[2]), int(fields[3])
            toks = [int(t) for t in fields[4].split(",")]
            self.commands.append((cmd, (slot, pos0, need, toks)))
            self.reply = f"@@WCOK {toks[-1] + 1 if need else -1} 0.50\n".encode()
            return
        if cmd == "S":
            self.commands.append((cmd, fields[1:]))
            self.reply = (b"@@ERR bad_sampling reset sequence before changing sampling\n"
                          if self.cur_pos else b"@@OK\n")
            return
        if cmd == "F":
            prefill, generate = data.decode("ascii").splitlines()
            prompt = prefill.split()[1:]
            self.commands.append(("F", prompt))
            self.commands.append((generate.split()[0], generate.split()[1:]))
            self.cur_pos += len(prompt)
            self.reply = f"@@FED {len(prompt)}\n".encode()
            self.next_token = int(prefill.split()[-1]) + 1
            return
        if cmd == "R":
            self.cur_pos = 0
            self.reply = b"@@OK\n"
            self.commands.append((cmd, []))
            return
        if cmd == "O":
            self.commands.append((cmd, fields[1:]))
            self.reply = b"@@OK\n"
            return
        rows = [tuple(map(int, field.split(":"))) for field in fields[2:]]
        if int(fields[1]) != len(rows):
            raise AssertionError(f"Wrong row count in {data!r}")
        self.commands.append((cmd, rows))
        if cmd == "W":
            tokens = [str(tok + 1) for _, _, tok in rows]
            label = "@@WTOK"
        elif cmd == "WN":
            # A real engine skips the head (all -1) only when no row needs logits.
            skip = not any(need for *_, need in rows)
            toks = ",".join("-1" if skip else str(tok + 1) for _, _, tok, _ in rows)
            self.reply = f"@@WOK {toks} 0.25\n".encode()
            return
        elif cmd == "WM":
            if self.on_wm:
                override = self.on_wm()
                if override is not None:
                    self.reply = override
                    return
            tokens = []
            for slot, _, tok, cap in rows:
                n = min((self.dflash_spec or self.mtp) + 1, cap, self.accept_limit.get(slot, cap))
                tokens.append(",".join(str(tok + i + 1) for i in range(n)))
            label = "@@WMTOK"
        else:
            raise AssertionError(f"Unexpected wire command {data!r}")
        self.reply = (" ".join([label, *tokens, "0.25"]) + "\n").encode()

    def _read_lines_batch(self):
        return [f"@@TOK {self.next_token}".encode(), b"@@DONE"]


class WideMtpServingTest(unittest.TestCase):
    def setUp(self):
        self.worker = WidePipe()
        with patch.dict(os.environ, {"B70_WIDE_PACK_SLOTS": "0"}):
            self.sched = server.ContinuousBatchScheduler(self.worker)
        self.addCleanup(self.sched.close)

    def result(self, req):
        tokens = []
        while True:
            kind, value = req.out_queue.get(timeout=2)
            if kind == "err":
                raise value
            if kind == "done":
                self.assertEqual(value[1], len(tokens))
                return tokens, value[0]
            self.assertEqual(kind, "tok")
            tokens.append(value)

    def http(self, path, body=None, *, pieces=None, tokenizer=None, status=200,
             strict_params=False, response_headers=None, chat_template=""):
        class Tokenizer:
            def encode(self, text, parse_special=True):
                return [999] if text.startswith("<|") else list(text.encode())

            def piece_bytes(self, tid):
                return (pieces or {}).get(tid, bytes([tid]))

        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", self.worker, self.sched)])
        handler = server.make_http_handler(pool, tokenizer or Tokenizer(), "mock", "fake-model", ["0"], 0,
                                           strict_params=strict_params, chat_template=chat_template)
        h = handler.__new__(handler)
        h.path = path
        h.wfile = io.BytesIO()
        h.send_response = Mock()
        h.send_header = Mock()
        h.end_headers = Mock()
        if body is None:
            h.do_GET()
        else:
            raw = json.dumps(body).encode()
            h.rfile = io.BytesIO(raw)
            h.headers = {"Content-Length": str(len(raw))}
            h.do_POST()
        h.send_response.assert_called_once_with(status)
        if response_headers is not None:
            response_headers.update(call.args for call in h.send_header.call_args_list)
        return h.wfile.getvalue()

    def test_image_chat_vision_delimiters(self):
        pic_ids = [9002, 9003]
        wrapped = [248053, *pic_ids, 248054]
        markers = {"<|vision_start|>": [248053], "<|vision_end|>": [248054]}
        tokenizer = Mock(spec=["encode", "piece_bytes"])
        tokenizer.encode.side_effect = lambda text, parse_special: (
            markers[text] if parse_special and text in markers else list(text.encode()))
        tokenizer.piece_bytes.side_effect = lambda tid: bytes([tid])
        self.worker.ctx = 8192
        self.worker.capabilities = {"vision": "1"}
        image = {"type": "image_url", "image_url": {"url": "test-picture"}}
        body = {"messages": [{"role": "user", "content": [image]}], "max_tokens": 1}
        for arch, native, expected in (("qwen35", False, wrapped), ("qwen35moe", True, wrapped),
                                       ("inkling2", False, pic_ids)):
            decoded = (2, 1, b"\x00" * 6)
            # Wave-16N: images are fetched/decoded before the image lock; I receives the decoded RGB.
            with (self.subTest(arch=arch, native=native),
                  patch.object(server, "_read_image", return_value=decoded) as read,
                  patch.object(server, "_register_image", return_value=pic_ids) as register,
                  patch.object(self.sched, "generate_with_reason", return_value=(0, "stop")) as generate):
                self.worker.arch = arch
                self.worker.native_text_chat = arch if native else ""
                self.worker.encode_native_text_chat = lambda messages, _: (
                    list(messages[0]["content"][0]["text"].encode()), [])
                self.http("/v1/chat/completions", body, tokenizer=tokenizer)
                read.assert_called_once_with("test-picture")
                register.assert_called_once_with(self.worker, decoded)
                prompt = generate.call_args.args[0]
                start = prompt.index(expected[0])
                self.assertEqual(prompt[start:start + len(expected)], expected)
                if arch == "inkling2":
                    self.assertNotIn(248053, prompt)
                    self.assertNotIn(248054, prompt)

    def test_lfm2_native_chat_follows_template_think(self):
        # Wave-16C: lfm2 / lfm2moe use the engine's native LFM chat encoder; the LFM2.5 template
        # always opens <think>, so the request starts inside the reasoning block either way.
        forced = '{{- "<|im_start|>assistant\\n<think>" -}}'
        plain = '{{- "<|im_start|>assistant\\n" -}}'
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
        for arch, template, req_extra, expected in (
            ("lfm2", forced, {}, True),
            ("lfm2moe", forced, {"chat_template_kwargs": {"enable_thinking": False}}, True),
            ("lfm2", plain, {}, False),
            ("lfm2moe", plain, {"chat_template_kwargs": {"enable_thinking": True}}, True),
        ):
            seen = []

            def encode(messages, thinking):
                seen.append(thinking)
                return [1, 2, 3], []

            with (self.subTest(arch=arch, template=template, req=req_extra),
                  patch.object(self.sched, "generate_with_reason", return_value=(0, "stop"))):
                self.worker.arch = arch
                self.worker.native_text_chat = "lfm2"
                self.worker.encode_native_text_chat = encode
                self.http("/v1/chat/completions", {**body, **req_extra}, chat_template=template)
                self.assertEqual(seen, [expected])

    def test_lfm2_chat_requires_native_encoder(self):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
        for arch, family in (("lfm2", b"LFM2"), ("lfm2moe", b"LFM2"), ("lfm3", b"LFM3")):
            with self.subTest(arch=arch):
                self.worker.arch = arch
                self.worker.native_text_chat = ""
                self.assertIn(b"native " + family + b" chat encoding",
                              self.http("/v1/chat/completions", body, status=400))

    def test_lfm2_template_detection_and_ready_family(self):
        self.assertTrue(server.lfm2_template_opens_think('"<|im_start|>assistant\\n<think>"'))
        self.assertTrue(server.lfm2_template_opens_think("<|im_start|>assistant\n<think>"))
        self.assertFalse(server.lfm2_template_opens_think('"<|im_start|>assistant\\n"'))
        self.assertIn("lfm2", server.NATIVE_TEXT_CHAT_FAMILIES)
        self.assertEqual(set(server.LFM_NATIVE_ARCHS), {"lfm3", "lfm2", "lfm2moe"})

    def test_gemma4_image_spans_openai_and_ollama(self):
        self.worker.arch = "gemma4"
        self.worker.ctx = 8192
        self.worker.capabilities = {"vision": "1"}
        # These are the delimiter IDs in the Gemma-4 12B IT GGUF. The chat
        # template's <|image|> placeholder (258880) is replaced in full.
        markers = {"<|image>": 255999, "<image|>": 258882, "<|image|>": 258880}
        tokenizer = Mock(spec=["encode", "piece_bytes"])
        tokenizer.encode.side_effect = lambda text, parse_special: (
            [markers[text]] if parse_special and text in markers else list(text.encode()))
        tokenizer.piece_bytes.side_effect = lambda tid: bytes([tid]) if tid < 256 else b""
        data = "data:image/png;base64,AQ=="
        image = {"type": "image_url", "image_url": {"url": data}}
        text = {"type": "text", "text": "X"}
        first, second = [300000, 300001], [300002]
        a, b = [255999, *first, 258882], [255999, *second, 258882]
        for path, body, expected in (
            ("/v1/chat/completions",
             {"messages": [{"role": "user", "content": [image, text, image]}], "max_tokens": 1},
             [*a, ord("X"), *b]),
            ("/api/chat",
             {"messages": [{"role": "user", "content": "X", "images": [data, data]}],
              "options": {"num_predict": 1}, "stream": False},
             [*a, *b, ord("X")]),
        ):
            pixels = [(1, 1, b"\x01\x02\x03")] * 2
            with (self.subTest(path=path),
                  patch.object(server, "_read_image", return_value=pixels[0]) as read,
                  patch.object(server, "_register_image", side_effect=[first, second]) as register,
                  patch.object(self.sched, "generate_with_reason", return_value=(0, "stop")) as generate):
                self.http(path, body, tokenizer=tokenizer)
                self.assertEqual([call.args for call in read.call_args_list], [(data,), (data,)])
                self.assertEqual([call.args for call in register.call_args_list],
                                 [(self.worker, pixels[0]), (self.worker, pixels[1])])
                prompt = generate.call_args.args[0]
                start = prompt.index(a[0])
                self.assertEqual(prompt[start:start + len(expected)], expected)
                self.assertEqual(prompt.count(255999), 2)
                self.assertEqual(prompt.count(258882), 2)
                self.assertNotIn(258880, prompt)

    def test_gemma4_image_delimiter_errors(self):
        self.worker.arch = "gemma4"
        self.worker.ctx = 3
        tokenizer = Mock(spec=["encode"])
        tokenizer.encode.side_effect = [[255999], [258882]]
        with self.assertRaisesRegex(server.ChatRequestError, "context"):
            server._wrap_vision_ids(tokenizer, self.worker, [300000, 300001])
        tokenizer.encode.side_effect = [[1, 2], [258882]]
        with self.assertRaisesRegex(server.ChatRequestError, "single-token"):
            server._wrap_vision_ids(tokenizer, self.worker, [300000])

    def test_partial_accepts_unequal_budgets_and_per_slot_stop(self):
        # Slot 0 gets two verified tokens including its stop. Slot 1 accepts only one
        # on the very same tick and must resume at its own position.
        self.worker.accept_limit[1] = 1
        with self.sched._cond:
            stopped = self.sched.submit([10], 3, [13])
            limited = self.sched.submit([50], 5, [])
        self.assertEqual(self.result(stopped), ([11, 12], "stop"))
        self.assertEqual(self.result(limited), ([51, 52, 53, 54, 55], "length"))
        self.assertEqual(self.worker.commands, [
            ("W", [(0, 0, 10), (1, 0, 50)]),
            ("WM", [(0, 1, 11, 2), (1, 1, 51, 3)]),
            ("WM", [(1, 2, 52, 3)]),
            ("WM", [(1, 3, 53, 2)]),
            ("W", [(1, 4, 54)]),
        ])
        self.sched.close()  # account for the last dispatch before inspecting /health
        health = json.loads(self.http("/health"))
        replica = health["replica_status"][0]
        self.assertTrue(health["wide_mtp"])
        self.assertTrue(replica["wide_mtp"])
        self.assertEqual(health["mtp"], 2)
        self.assertEqual(replica["wide_mtp_steps"], 3)
        self.assertEqual(replica["wide_mtp_rows"], 4)
        self.assertEqual(replica["wide_mtp_tokens"], 5)
        for counter in ("wide_mtp_steps", "wide_mtp_rows", "wide_mtp_tokens"):
            self.assertEqual(health[counter], replica[counter])
        self.assertEqual(replica["wide_prefill_positions"], 2)
        self.assertEqual(replica["wide_output_tokens"], 7)
        self.assertEqual(replica["max_batch_seen"], 2)
        self.assertFalse(replica["wide_slot_packing"])
        self.assertEqual(replica["max_wide_slot_id_seen"], 1)

    def test_dflash_slot_range_and_exclusions(self):
        for slots in (1, 2, 8):
            server.validate_dflash_args("drafter", 7, 0, slots)
        for slots in (0, 9):
            with self.subTest(slots=slots), self.assertRaisesRegex(ValueError, "--slots 1..8"):
                server.validate_dflash_args("drafter", 7, 0, slots)
        for mtp, weights in ((1, None), (0, "weights.gguf")):
            with self.subTest(mtp=mtp, weights=weights), self.assertRaisesRegex(ValueError, "mutually exclusive"):
                server.validate_dflash_args("drafter", 7, mtp, 2, weights)
        with self.assertRaisesRegex(ValueError, "--draft requires --slots 1"):
            server.validate_inkling_args("inkling.gguf", "", "", 7, 0, 2)

    def test_draft_mtp_depth_for_qwen35_and_gemma4(self):
        # Wave-13A: b70_engine takes --draft <mtp.gguf> with --mtp 0..4 or --spec 1..4 (gemma4 / qwen35).
        for mtp in (-1, 0, 1, 2, 3, 4):
            server.validate_inkling_args("mtp-Qwen3.8-27B-Q8_0.gguf", "", "", None, mtp, 1)
        for spec in (1, 2, 3, 4):
            server.validate_inkling_args("mtp-Qwen3.8-27B-Q8_0.gguf", "", "", spec, -1, 1)
            server.validate_inkling_args("mtp-Qwen3.8-27B-Q8_0.gguf", "", "", spec, 0, 1)
        with self.assertRaisesRegex(ValueError, "expected 0..4"):
            server.validate_inkling_args("mtp-Qwen3.8-27B-Q8_0.gguf", "", "", None, 5, 1)
        with self.assertRaisesRegex(ValueError, "pass only one"):
            server.validate_inkling_args("mtp-Qwen3.8-27B-Q8_0.gguf", "", "", 3, 2, 1)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            server.validate_inkling_args("mtp-Qwen3.8-27B-Q8_0.gguf", "", "Qwen4-DFlash2", None, 2, 1)
        with self.assertRaisesRegex(ValueError, "--draft requires --slots 1"):
            server.validate_inkling_args("mtp-Qwen3.8-27B-Q8_0.gguf", "", "", None, 2, 2)
        server.validate_draft_arch("mtp-Qwen3.8-27B-Q8_0.gguf", "qwen35")
        server.validate_draft_arch("dense-nextn.gguf", "qwen35moe")
        for arch in ("deepseek2", "glm4moelite"):
            with self.subTest(arch=arch), self.assertRaisesRegex(ValueError, "--draft"):
                server.validate_draft_arch("dense-nextn.gguf", arch)
        server.validate_draft_arch("gemma-4-26B-A4B-it-Q4_0-MTP.gguf", "gemma4")

    def test_draft_mtp_and_spec_reach_the_engine_command(self):
        # The spawn path forwards --draft with --mtp (or --spec) unchanged; b70_engine validates the arch range.
        for kwargs, flag, value in (({"mtp": 2, "dflash_spec": None}, "--mtp", "2"),
                                    ({"mtp": -1, "dflash_spec": 3}, "--spec", "3")):
            captured = {}

            def fake_popen(cmd, **_kw):
                captured["cmd"] = list(cmd)
                return Mock(stdin=Mock(fileno=lambda: 0), stdout=Mock(fileno=lambda: 1), poll=lambda: None)

            with (self.subTest(flag=flag),
                  patch.object(server.subprocess, "Popen", side_effect=fake_popen),
                  patch.object(server.EngineWorker, "_wait_until_ready", return_value=None)):
                server.EngineWorker("/bin/b70_engine", None, 0, "0,1", "/tmp/Qwen3.8-27B-Q4_K_M.gguf", 4096, "f16",
                                    draft="/tmp/mtp-Qwen3.8-27B-Q8_0.gguf", **kwargs)
                cmd = captured["cmd"]
                self.assertEqual(cmd[cmd.index("--draft") + 1], "/tmp/mtp-Qwen3.8-27B-Q8_0.gguf")
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
        with (patch.object(server.subprocess, "Popen") as popen,
              self.assertRaisesRegex(ValueError, "pass only one")):
            server.EngineWorker("/bin/b70_engine", None, 0, "0,1", "/tmp/m.gguf", 4096, "f16",
                                draft="/tmp/mtp.gguf", mtp=2, dflash_spec=3)
        popen.assert_not_called()

    def test_dflash_wm_uses_spec_depth_and_remaining_budget(self):
        # The WM capability and --spec suffice even if the engine reports zero blk.40 depth.
        worker = WidePipe(mtp=0, dflash_spec=5)
        sched = server.ContinuousBatchScheduler(worker)
        self.addCleanup(sched.close)
        with sched._cond:
            first = sched.submit([10], 8, [])
            second = sched.submit([50], 4, [])
        self.assertEqual(self.result(first), (list(range(11, 19)), "length"))
        self.assertEqual(self.result(second), ([51, 52, 53, 54], "length"))
        self.assertEqual(worker.commands, [
            ("W", [(0, 0, 10), (1, 0, 50)]),
            ("WM", [(0, 1, 11, 6), (1, 1, 51, 3)]),
            ("W", [(0, 7, 17)]),
        ])
        self.assertEqual(worker.spec_kind, "dflash2")
        self.assertFalse(WidePipe(mtp=5, dflash_spec=5, advertised=False).wide_mtp)

    def test_dflash_hints_only_long_prompts_before_first_w(self):
        worker = WidePipe(mtp=3, dflash_spec=3, prefill_window=2)
        sched = server.ContinuousBatchScheduler(worker)
        self.addCleanup(sched.close)
        with sched._cond:
            long = sched.submit([10, 11, 12], 1, [])
            short = sched.submit([50, 51], 1, [])
        self.assertEqual(self.result(long), ([13], "length"))
        self.assertEqual(self.result(short), ([52], "length"))
        self.assertEqual(worker.commands[0], ("O", ["wide_prefill_end_0", "3"]))
        self.assertEqual([cmd for cmd, _ in worker.commands], ["O", "W", "W", "W"])

    def test_strict_wide_dflash_rejects_sampling_before_tokenization(self):
        self.sched.close()
        self.worker = WidePipe(mtp=3, dflash_spec=3)
        self.sched = server.ContinuousBatchScheduler(self.worker)
        self.addCleanup(self.sched.close)
        tokenizer = Mock()
        for path, body in (
            ("/v1/completions", {"prompt": "Hi"}),
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "stream": True}),
        ):
            with self.subTest(path=path):
                raw = self.http(path, dict(body, temperature=0.7, top_p=0.95, seed=0),
                                tokenizer=tokenizer, status=400, strict_params=True)
                error = json.loads(raw)["error"]
                self.assertEqual(error["type"], "invalid_request_error")
                self.assertIn("temperature, top_p, seed", error["message"])
        tokenizer.encode.assert_not_called()
        self.assertEqual(self.worker.commands, [])
        headers = {}
        raw = self.http("/v1/completions", {"prompt": "@", "temperature": 0.7, "max_tokens": 3},
                        response_headers=headers)
        self.assertIn("X-Arcane-Warning", headers)
        self.assertEqual(json.loads(raw)["choices"][0]["text"], "ABC")

    def test_sampling_warnings_for_json_and_sse_on_both_endpoints(self):
        params = dict(temperature=0.7, top_p=0.95, top_k=40, min_p=0.1,
                      repetition_penalty=1.01, presence_penalty=-0.1, frequency_penalty=0.2, seed=0)
        warning = "non-greedy sampling parameters ignored (engine sampling=0): " + ", ".join(params)
        tokenizer = Mock(spec=["encode", "piece_bytes"])
        tokenizer.encode.return_value = [65]
        tokenizer.piece_bytes.return_value = b"B"
        for path, prompt in (
            ("/v1/completions", {"prompt": "A"}),
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "A"}]}),
        ):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    headers = {}
                    raw = self.http(path, dict(prompt, **params, stream=stream, max_tokens=1),
                                    response_headers=headers, tokenizer=tokenizer)
                    self.assertEqual(headers.get("X-Arcane-Warning"), warning)
                    if stream:
                        self.assertTrue(raw.endswith(b"data: [DONE]\n\n"))
                    else:
                        self.assertEqual(json.loads(raw)["usage"]["completion_tokens"], 1)

    def test_no_warning_for_neutral_params_or_sampling_capable_worker(self):
        neutral = dict(temperature=0, top_p=1, top_k=0, min_p=0, repetition_penalty=1,
                       presence_penalty=0, frequency_penalty=0, seed=17)
        for supports_sampling, params in ((False, neutral), (True, dict(temperature=0.7, seed=3))):
            with self.subTest(supports_sampling=supports_sampling):
                with patch.object(self.worker, "_readline_bytes", side_effect=[
                    f"@@CAP sampling={int(supports_sampling)}\n".encode(),
                    b"@@READY arch=qwen4exp wide_mtp=1\n",
                ]):
                    self.worker._wait_until_ready()
                headers = {}
                raw = self.http("/v1/completions", dict(prompt="@", max_tokens=1, **params),
                                strict_params=True, response_headers=headers)
                self.assertNotIn("X-Arcane-Warning", headers)
                self.assertEqual(json.loads(raw)["choices"][0]["text"], "A")

    def test_each_non_greedy_setting_triggers_independently(self):
        for name, value in (("temperature", 0.1), ("top_p", 0.5), ("top_k", 1),
                            ("min_p", 0.2), ("repetition_penalty", 0.9),
                            ("presence_penalty", -1), ("frequency_penalty", 1)):
            with self.subTest(name=name):
                self.assertEqual(server._non_greedy_params({name: value}), [name])
                self.assertEqual(server._non_greedy_params({name: value, "seed": 0}), [name, "seed"])
        self.assertEqual(server._non_greedy_params({"temperature": None, "seed": 0}), [])

    def test_strict_params_flag_is_opt_in(self):
        parser = server.build_arg_parser()
        required = ["--engine-bin", "engine", "--model", "model"]
        self.assertFalse(parser.parse_args(required).strict_params)
        self.assertTrue(parser.parse_args([*required, "--strict-params"]).strict_params)

    def test_stop_in_middle_of_verified_row_drops_suffix_and_reuses_slot(self):
        with self.sched._cond:
            first = self.sched.submit([10], 8, [13])
            peer = self.sched.submit([50], 4, [])
            next_req = self.sched.submit([70], 2, [])
        self.assertEqual(self.result(first), ([11, 12], "stop"))
        self.assertEqual(self.result(peer), ([51, 52, 53, 54], "length"))
        self.assertEqual(self.result(next_req), ([71, 72], "length"))
        self.assertEqual(next_req.slot, first.slot)
        self.assertIn(("W", [(first.slot, 0, 70)]), self.worker.commands)

    def test_prefill_and_context_boundary_use_plain_w(self):
        self.worker.ctx = 4
        with self.sched._cond:
            first = self.sched.submit([1, 2, 3], 20, [])
            peer = self.sched.submit([50], 20, [])
        self.assertEqual(self.result(first), ([4, 5], "length"))
        self.assertEqual(self.result(peer), ([51, 52, 53, 54], "length"))
        for cmd, rows in self.worker.commands:
            for slot, pos, _tok, *cap in rows:
                self.assertLess(pos, self.worker.ctx)
                if slot == first.slot:
                    self.assertEqual(cmd, "W")
                if cap:
                    self.assertLessEqual(cap[0], self.worker.ctx - pos)

    def test_cancel_in_flight_keeps_peer_and_reclaims_slot(self):
        cancelled = threading.Event()
        self.worker.on_wm = cancelled.set
        with self.sched._cond:
            interrupted = self.sched.submit([10], 7, [], cancel_event=cancelled)
            peer = self.sched.submit([50], 4, [])
            next_req = self.sched.submit([70], 1, [])
        self.assertEqual(self.result(peer), ([51, 52, 53, 54], "length"))
        self.assertEqual(self.result(next_req), ([71], "length"))
        self.assertTrue(cancelled.is_set())
        self.assertEqual(interrupted.out_queue.get(timeout=2), ("tok", 11))
        kind, error = interrupted.out_queue.get(timeout=2)
        self.assertEqual(kind, "err")
        self.assertIsInstance(error, concurrent.futures.CancelledError)
        self.assertTrue(interrupted.out_queue.empty())
        self.assertEqual(next_req.slot, interrupted.slot)

    def test_disabled_wide_mtp_uses_w(self):
        for options in ({"advertised": False}, {"mtp": 0}):
            with self.subTest(options=options):
                worker = WidePipe(**options)
                sched = server.ContinuousBatchScheduler(worker)
                try:
                    self.assertEqual(self.result(sched.submit([40], 4, [])), ([41, 42, 43, 44], "length"))
                    self.assertEqual([cmd for cmd, _ in worker.commands], ["W"] * 4)
                finally:
                    sched.close()

    def test_legacy_ready_reports_effective_depth(self):
        self.assertTrue(WidePipe(advertised=None, mtp=2).wide_mtp)
        self.assertFalse(WidePipe(advertised=None, mtp=0).wide_mtp)

    def test_explicit_unsupported_reply_falls_back_at_same_position(self):
        self.worker.on_wm = lambda: b"@@ERR no_wide_mtp\n"
        self.assertEqual(self.result(self.sched.submit([40], 4, [])), ([41, 42, 43, 44], "length"))
        self.assertEqual(self.worker.commands, [
            ("W", [(0, 0, 40)]),
            ("WM", [(0, 1, 41, 3)]),
            ("W", [(0, 1, 41)]), ("W", [(0, 2, 42)]), ("W", [(0, 3, 43)]),
        ])

    def test_rejects_bad_wm_responses(self):
        for reply in (b"@@WTOK 1 2 0.1", b"@@WMTOK 2 0.1", b"@@WMTOK 2, 5 0.1",
                      b"@@WMTOK 1,2,3 4 0.1", b"@@WMTOK -1 3 0.1",
                      b"@@WMTOK 1 2,3", b"@@ERR needs_reset"):
            with self.subTest(reply=reply):
                self.worker.on_wm = lambda: reply
                with self.assertRaises(RuntimeError):
                    self.worker.wide_mtp_step([(0, 1, 10, 2), (1, 2, 40, 2)])
                self.assertTrue(self.worker.wide_mtp)

    def test_failed_wm_fails_other_active_slots_before_reuse(self):
        self.worker.on_wm = lambda: b"@@ERR failed WM: synthetic error"
        with self.sched._cond:
            decode = self.sched.submit([10], 7, [])
            prefill = self.sched.submit([20, 21, 22], 4, [])
        for req in (decode, prefill):
            with self.assertRaisesRegex(RuntimeError, "synthetic error"):
                self.result(req)
        self.assertEqual(self.result(self.sched.submit([70], 1, [])), ([71], "length"))
        commands = [cmd for cmd, _ in self.worker.commands]
        self.assertEqual(commands[commands.index("WM"):], ["WM", "R", "W"])

    def test_streams_all_verified_tokens_and_stops_across_pieces(self):
        for stop, expected, reason in ((None, "ABCD", "length"), (["CD"], "AB", "stop")):
            with self.subTest(stop=stop):
                body = {"prompt": "@", "stream": True, "max_tokens": 4}
                if stop:
                    body["stop"] = stop
                raw = self.http("/v1/completions", body)
                frames = [line.removeprefix(b"data: ") for line in raw.splitlines() if line]
                self.assertEqual(frames.pop(), b"[DONE]")
                choices = [json.loads(frame)["choices"][0] for frame in frames]
                self.assertEqual("".join(c["text"] for c in choices), expected)
                if stop is None:
                    self.assertEqual([c["text"] for c in choices[:-1]], list(expected))
                self.assertEqual(choices[-1]["finish_reason"], reason)
        self.assertEqual(sum(cmd == "WM" for cmd, _ in self.worker.commands), 2)

    def test_nonstream_stop_inside_token_and_zero_budget(self):
        body = {"prompt": "@", "max_tokens": 8, "stop": "CD"}
        raw = self.http("/v1/completions", body, pieces={66: b"bC", 67: b"Dtail"})
        choice = json.loads(raw)["choices"][0]
        self.assertEqual((choice["text"], choice["finish_reason"]), ("Ab", "stop"))
        self.assertIn("WM", [cmd for cmd, _ in self.worker.commands])
        self.worker.commands.clear()
        raw = self.http("/v1/completions", {"prompt": "@", "max_tokens": 0})
        obj = json.loads(raw)
        self.assertEqual(obj["choices"][0]["text"], "")
        self.assertEqual(obj["choices"][0]["finish_reason"], "length")
        self.assertEqual(obj["usage"]["completion_tokens"], 0)
        self.assertEqual(self.worker.commands, [])

    def test_http_stop_token_ids_drop_verified_suffix(self):
        raw = self.http("/v1/completions", {"prompt": "@", "max_tokens": 4, "stop_token_ids": [67]})
        obj = json.loads(raw)
        self.assertEqual(obj["choices"][0]["text"], "AB")
        self.assertEqual(obj["choices"][0]["finish_reason"], "stop")
        self.assertEqual(obj["usage"]["completion_tokens"], 2)


class WideMaskAndChunkTest(unittest.TestCase):
    """Wave-14A (#128): WN zero-demand head skip, WC one-slot prompt chunks, legacy fallback."""

    def scheduler(self, worker, env=None):
        with patch.dict(os.environ, {"B70_WIDE_PACK_SLOTS": "0", **(env or {})}):
            sched = server.ContinuousBatchScheduler(worker)
        self.addCleanup(sched.close)
        return sched

    def result(self, req):
        return WideMtpServingTest.result(self, req)

    def test_sampled_sequence_resets_before_first_greedy_wide_command(self):
        sampling = server._sampling_command({"temperature": 0.7, "seed": 3})
        for chunk, budget, wide in ((0, 3, ["WN", "WN", "WM"]), (1, 1, ["WC"])):
            with self.subTest(chunk=chunk):
                worker = WidePipe(caps=f"sampling=1 wide_mask=1 slot_chunk={chunk}")
                sched = self.scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "64"})
                sampled = sched.submit([10], 1, [], sampling=sampling)
                self.assertEqual(sampled.out_queue.get(timeout=2)[0], "prefill")
                self.assertEqual(self.result(sampled), ([11], "length"))
                self.assertGreater(worker.cur_pos, 0)

                greedy = sched.submit([20, 21], budget, [])
                self.assertEqual(self.result(greedy), (list(range(22, 22 + budget)), "length"))
                sched.close()  # Wait for the final telemetry update.
                self.assertEqual([cmd for cmd, _ in worker.commands],
                                 ["R", "S", "F", "G2", "R", "S", *wide])
                self.assertEqual(worker.commands[5], ("S", ["reset"]))
                self.assertEqual(sched.stats()["max_batch_seen"], 1)

    def test_wn_marks_only_final_prompt_and_decode_rows(self):
        worker = WidePipe(mtp=0, caps="wide_mask=1 slot_chunk=0")
        sched = self.scheduler(worker)
        self.assertEqual(self.result(sched.submit([1, 2, 3], 2, [])), ([4, 5], "length"))
        self.assertEqual(worker.commands, [
            ("WN", [(0, 0, 1, 0)]), ("WN", [(0, 1, 2, 0)]), ("WN", [(0, 2, 3, 1)]), ("WN", [(0, 3, 4, 1)]),
        ])
        self.assertTrue(sched.stats()["wide_mask"])
        self.assertEqual(sched.stats()["wide_chunk_steps"], 0)

    def test_wn_mixed_rows_keep_decoder_tokens(self):
        worker = WidePipe(mtp=0, caps="wide_mask=1")
        sched = self.scheduler(worker)
        with sched._cond:
            decode = sched.submit([10], 4, [])
            prefill = sched.submit([20, 21, 22], 2, [])
        self.assertEqual(self.result(decode), ([11, 12, 13, 14], "length"))
        self.assertEqual(self.result(prefill), ([23, 24], "length"))
        mixed = [rows for cmd, rows in worker.commands if cmd == "WN" and len(rows) == 2]
        self.assertTrue(mixed)
        first = mixed[0]
        self.assertEqual(first[0][3], 1)                 # slot 0 prompt [10] is final -> need 1
        self.assertEqual(first[1], (prefill.slot, 0, 20, 0))
        self.assertEqual({cmd for cmd, _ in worker.commands}, {"WN"})

    def test_wc_chunks_interleave_with_live_decoder(self):
        worker = WidePipe(mtp=2, caps="wide_mask=1 slot_chunk=1")
        sched = self.scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "3"})
        long_prompt = list(range(100, 108))                # 8 prompt tokens
        with sched._cond:
            decode = sched.submit([50], 9, [])
            prefill = sched.submit(long_prompt, 2, [])
        self.assertEqual(self.result(decode), (list(range(51, 60)), "length"))
        self.assertEqual(self.result(prefill), ([108, 109], "length"))
        chunks = [rows for cmd, rows in worker.commands if cmd == "WC"]
        # 3 + 3 rows by WC, then fewer than two prompt tokens left: the last two go through WC final / WN.
        self.assertEqual([(s, p, len(t)) for s, p, _, t in chunks][:2], [(prefill.slot, 0, 3), (prefill.slot, 3, 3)])
        fed = [tok for _, _, _, toks in chunks for tok in toks]
        self.assertEqual(fed, long_prompt[:len(fed)])
        for slot, pos0, need, toks in chunks:
            self.assertEqual(need, int(pos0 + len(toks) == len(long_prompt)))
        # The decoder kept moving between the prompt chunks.
        order = [cmd for cmd, _ in worker.commands]
        first_wc, second_wc = [i for i, cmd in enumerate(order) if cmd == "WC"][:2]
        self.assertIn("WM", order[first_wc + 1:second_wc])
        stats = sched.stats()
        self.assertGreaterEqual(stats["wide_chunk_steps"], 2)
        self.assertEqual(stats["wide_prefill_positions"], len(long_prompt) + 1)

    def test_wc_final_chunk_emits_first_token_and_honours_stop(self):
        worker = WidePipe(mtp=0, caps="wide_mask=1 slot_chunk=1")
        sched = self.scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "64"})
        self.assertEqual(self.result(sched.submit([5, 6, 7, 8], 3, [])), ([9, 10, 11], "length"))
        self.assertEqual(worker.commands[0], ("WC", (0, 0, 1, [5, 6, 7, 8])))
        self.assertEqual([cmd for cmd, _ in worker.commands[1:]], ["WN", "WN"])
        stopped = sched.submit([5, 6, 7, 8], 3, [9])
        self.assertEqual(self.result(stopped), ([], "stop"))

    def test_chunk_disabled_or_unadvertised_falls_back(self):
        cases = (
            ({"caps": "wide_mask=1 slot_chunk=1"}, {"B70_WIDE_PREFILL_CHUNK": "0"}, {"WN"}),
            ({"caps": "wide_mask=1 slot_chunk=0"}, {}, {"WN"}),
            ({"caps": "sampling=0"}, {}, {"W"}),
            ({}, {}, {"W"}),
        )
        for options, env, expected in cases:
            with self.subTest(options=options, env=env):
                worker = WidePipe(mtp=0, **options)
                sched = self.scheduler(worker, env)
                self.assertEqual(self.result(sched.submit([1, 2, 3, 4], 2, [])), ([5, 6], "length"))
                self.assertEqual({cmd for cmd, _ in worker.commands}, expected)

    def test_rejects_bad_wn_and_wc_replies(self):
        worker = WidePipe(mtp=0, caps="wide_mask=1 slot_chunk=1")
        for reply in (b"@@WTOK 1 0.1", b"@@WOK 1,2 0.1", b"@@WOK -1 0.1", b"@@WOK 1", b"@@WOK x 0.1",
                      b"@@ERR needs_reset"):
            with self.subTest(reply=reply):
                worker.on_wide = lambda _cmd, r=reply: r
                with self.assertRaises(RuntimeError):
                    worker.wide_step_masked([(0, 3, 10, 1)])
        for reply in (b"@@WCOK -1 0.1", b"@@WCOK 5", b"@@WOK 5 0.1", b"@@WCOK -2 0.1", b"@@ERR no_slot_chunk"):
            with self.subTest(reply=reply):
                worker.on_wide = lambda _cmd, r=reply: r
                with self.assertRaises(RuntimeError):
                    worker.wide_chunk_step(0, 0, [1, 2], True)
        worker.on_wide = lambda _cmd: b"@@WCOK -1 0.1\n"
        self.assertEqual(worker.wide_chunk_step(0, 0, [1, 2], False), -1)
        worker.on_wide = lambda _cmd: b"@@WOK -1,7 0.1\n"
        self.assertEqual(worker.wide_step_masked([(0, 3, 10, 0), (1, 0, 6, 1)]), [-1, 7])

    def test_failed_chunk_fails_all_active_slots_and_resets(self):
        worker = WidePipe(mtp=0, caps="wide_mask=1 slot_chunk=1")
        worker.on_wide = lambda cmd: b"@@ERR failed WC: synthetic\n" if cmd == "WC" else None
        sched = self.scheduler(worker)
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            self.result(sched.submit([1, 2, 3], 2, []))
        self.assertIn(("R", []), worker.commands)
        worker.on_wide = None
        self.assertEqual(self.result(sched.submit([70], 1, [])), ([71], "length"))


class ToolRequestValidationTest(unittest.TestCase):
    def assert_rejected_before_routing(self, dialect, path, fields):
        pool = Mock()
        pool.primary.engine = FakeEngine()
        pool.primary.engine.arch = "qwen4exp"
        handler = server.make_http_handler(pool, Mock(), "mock", "mock", ["0"], 0, tool_dialect=dialect)
        h = handler.__new__(handler)
        body = json.dumps({"stream": True, **fields}).encode()
        h.path, h.rfile, h.wfile = path, io.BytesIO(body), io.BytesIO()
        h.headers = {"Content-Length": str(len(body)), "X-Request-Id": "tool-test"}
        h.send_response, h.send_header, h.end_headers = Mock(), Mock(), Mock()
        h.do_POST()
        h.send_response.assert_called_once_with(400)
        h.send_header.assert_any_call("Content-Type", "application/json")
        h.send_header.assert_any_call("X-Request-Id", "tool-test")
        error = json.loads(h.wfile.getvalue())["error"]
        if path == "/api/chat":
            self.assertIsInstance(error, str)
        else:
            self.assertEqual(error["type"], "invalid_request_error")
        pool.acquire.assert_not_called()
        pool.release.assert_not_called()

    def test_disabled_dialect_rejects_tool_history_without_tool_definitions(self):
        for dialect in ("auto", "off", None):
            for path in ("/v1/chat/completions", "/api/chat"):
                for message in ({"role": "tool", "content": "sunny"},
                                {"role": "assistant", "tool_calls": [
                                    {"type": "function", "function": {"name": "weather", "arguments": {}}}]}):
                    with self.subTest(dialect=dialect, path=path, message=message):
                        self.assert_rejected_before_routing(dialect, path, {"messages": [message]})

    def test_active_dialect_rejects_legacy_or_malformed_turns(self):
        for fields in ({"functions": [{"name": "weather"}]}, {"function_call": "auto"},
                       {"messages": [{"role": "function", "content": "sunny"}]},
                       {"messages": [{"role": "assistant", "function_call": {"name": "weather"}}]},
                       {"messages": [{"role": "assistant", "tool_calls": {}}]},
                       {"messages": [{"role": "user", "tool_call_id": "id", "content": "hello"}]},
                       {"messages": [{"role": "tool", "tool_call_id": [], "content": "sunny"}]},
                       {"messages": [{"role": "tool", "tool_call_id": "id"}]}):
            with self.subTest(fields=fields):
                self.assert_rejected_before_routing("chatml_qwen", "/v1/chat/completions", fields)
        self.assert_rejected_before_routing("chatml_qwen", "/api/chat", {
            "messages": [{"role": "tool", "tool_name": [], "content": "sunny"}]})

    def test_text_only_request_accepts_disabled_tool_options(self):
        messages = [{"role": "user", "content": "hello"}]
        req = {"tools": [], "tool_choice": "none", "functions": [], "function_call": "none"}
        self.assertEqual(server.ToolPrompt("off", "").prepare(req, messages, native=False, arch="qwen4exp"),
                         messages)


class HttpTokenizerLockTest(unittest.TestCase):
    def test_helper_prepares_both_endpoints_while_worker_lock_is_held(self):
        worker = server.EngineWorker.__new__(server.EngineWorker)
        worker.arch, worker.eos_id = "phi3", -1
        worker.lock = threading.Lock()
        replica = server.ReplicaWorker(0, "0", worker, None)
        pool = server.ReplicaPool([replica])
        helper = server.TokHelper.__new__(server.TokHelper)
        helper.lock = threading.Lock()
        helper.p = Mock()
        helper.p.stdout.readline.return_value = b"I 11\n"
        handler = server.make_http_handler(pool, helper, "tokhelper", "mock", ["0"], 0)
        ready_to_decode = threading.Event()

        def generate(prompt_ids, *_args, **_kwargs):
            ready_to_decode.set()
            with worker.lock:
                self.assertTrue(prompt_ids)
                return 0, "stop"

        worker.generate_with_reason = generate
        for path, body, expected_count in (
            ("/v1/completions", {"prompt": "hello"}, 1),
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hello"}]}, 4),
        ):
            with self.subTest(path=path):
                ready_to_decode.clear()
                helper.p.stdin.write.reset_mock()
                h = handler.__new__(handler)
                raw = json.dumps(body).encode()
                h.path, h.rfile, h.wfile = path, io.BytesIO(raw), io.BytesIO()
                h.headers = {"Content-Length": str(len(raw))}
                h.send_response = Mock()
                h.send_header = h.end_headers = Mock()
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    with worker.lock:
                        response = executor.submit(h.do_POST)
                        self.assertTrue(ready_to_decode.wait(2), "prompt preparation waited for decode")
                        helper.p.stdin.write.assert_any_call(b"T 68656c6c6f\n")
                    response.result(timeout=2)
                h.send_response.assert_called_once_with(200)
                self.assertEqual(json.loads(h.wfile.getvalue())["usage"]["prompt_tokens"], expected_count)

    def test_native_tokenizer_owns_pipe_only_until_reply_is_read(self):
        worker = server.EngineWorker.__new__(server.EngineWorker)
        worker.lock = threading.Lock()
        lock_states = []

        class Reply(bytes):
            def split(self):
                lock_states.append(("parse", worker.lock.locked()))
                return super().split()

        def write(command):
            self.assertEqual(command, b"E0 c3a9\n")
            lock_states.append(("write", worker.lock.locked()))

        def read():
            lock_states.append(("read", worker.lock.locked()))
            return Reply(b"@@IDS 8 9\n")

        worker._write_all, worker._readline_bytes = write, read
        self.assertEqual(worker.encode_text("é", parse_special=False), [8, 9])
        self.assertEqual(lock_states, [("write", True), ("read", True), ("parse", False)])



class HttpRequestFailureTraceTest(unittest.TestCase):
    def _post(self, *, stream=False, prefill=False, fail=True, encode_fail=False, invalid=False):
        worker = server.EngineWorker.__new__(server.EngineWorker)
        worker.arch, worker.eos_id = "phi3", -1
        replica = server.ReplicaWorker(0, "0", worker, None)
        pool = server.ReplicaPool([replica])
        helper = server.TokHelper.__new__(server.TokHelper)
        helper.lock = threading.Lock()
        helper.p = Mock()
        helper.p.stdout.readline.return_value = b"I 11\n"
        if encode_fail:
            helper.p.stdout.readline.side_effect = RuntimeError("private encoder detail")
        handler = server.make_http_handler(pool, helper, "tokhelper", "mock", ["0"], 0)

        def generate(prompt_ids, *_args, on_prefill, **_kwargs):
            self.assertEqual(prompt_ids, [11])
            if prefill:
                on_prefill(0)
            if fail:
                raise RuntimeError("private worker detail")
            return 0, "stop"

        worker.generate_with_reason = generate
        h = handler.__new__(handler)
        req = {"prompt": "private prompt", "max_tokens": 42, "stream": stream}
        if invalid:
            req["stop"] = [0]
        raw = json.dumps(req).encode()
        h.path, h.rfile, h.wfile = "/v1/completions", io.BytesIO(raw), io.BytesIO()
        h.headers = {"Content-Length": str(len(raw)), "X-Request-Id": "private header"}
        h.send_response = Mock()
        h.send_header, h.end_headers = Mock(), Mock()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            h.do_POST()
        self.assertEqual(replica.in_flight, 0)
        return h, stderr.getvalue()

    def _assert_trace(self, h, log, phase, prompt, output):
        headers = dict(call.args for call in h.send_header.call_args_list)
        trace_id = headers["X-Arcane-Trace-Id"]
        self.assertIn(f"id={trace_id} api=openai", log)
        self.assertIn(f"phase={phase} replica=0 prompt_tokens={prompt} max_tokens={output}", log)
        self.assertIn("error=RuntimeError", log)
        self.assertEqual(len(log.splitlines()), 1)
        self.assertEqual(headers["X-Request-Id"], "private header")
        self.assertNotIn("private", log)

    def test_nonstream_failure_before_prefill_marker_has_trace_and_keeps_body(self):
        h, log = self._post()
        h.send_response.assert_called_once_with(500)
        self.assertEqual(json.loads(h.wfile.getvalue()), {"error": {"message": "private worker detail"}})
        self._assert_trace(h, log, "generate-before-prefill-marker", 1, 42)

    def test_stream_failure_after_prefill_marker_keeps_single_http_response(self):
        h, log = self._post(stream=True, prefill=True)
        h.send_response.assert_called_once_with(200)
        self.assertIn(b'"type": "server_error"', h.wfile.getvalue())
        self.assertTrue(h.wfile.getvalue().endswith(b"data: [DONE]\n\n"))
        self._assert_trace(h, log, "generate-after-prefill-marker", 1, 42)

    def test_preparation_failure_has_trace_without_inventing_token_counts(self):
        h, log = self._post(encode_fail=True, stream=True)
        h.send_response.assert_called_once_with(500)
        self._assert_trace(h, log, "prepare", None, None)

    def test_success_and_invalid_request_are_not_logged_as_server_failures(self):
        for invalid, status in ((False, 200), (True, 400)):
            with self.subTest(status=status):
                h, log = self._post(fail=False, invalid=invalid)
                h.send_response.assert_called_once_with(status)
                self.assertEqual(log, "")


class PromptLookupWorkerTest(unittest.TestCase):
    """Wave-16K: --lookup K forwarding, validation and the older-binary fail-closed handshake."""

    def _worker(self, lines, **kwargs):
        with (patch.object(server.subprocess, "Popen") as popen,
              patch.object(server.EngineWorker, "_readline_bytes", side_effect=list(lines))):
            worker = server.EngineWorker("fake", None, 0, "", "fake.gguf", 4096, "f16", **kwargs)
        return worker, popen.call_args.args[0]

    def test_cap_lookup_confirms_and_forwards_depth(self):
        worker, cmd = self._worker([b"@@CAP lookup=1\n", b"@@READY arch=llama slots=1 mtp=4 spec=lookup\n"], lookup=4)
        self.assertEqual(cmd[cmd.index("--lookup") + 1], "4")
        self.assertEqual(worker.spec_kind, "lookup")
        self.assertEqual(worker.lookup, 4)
        self.assertTrue(worker.ready)
        self.assertIs(server._health_capabilities(worker.capabilities)["lookup"], True)

    def test_ready_spec_lookup_confirms_without_cap(self):
        worker, _ = self._worker([b"@@READY arch=deepseek2 slots=1 mtp=3 spec=lookup\n"], lookup=3)
        self.assertTrue(worker.ready)
        self.assertEqual(worker.observed_spec_kind, "lookup")
        self.assertEqual(worker.observed_spec_depth, 3)

    def test_older_binary_fails_closed_and_cleans_up(self):
        for lines in ([b"@@READY arch=llama slots=1\n"],
                      [b"@@CAP g2=1\n", b"@@READY arch=llama slots=1 mtp=0 spec=none\n"],
                      [b"@@READY arch=llama slots=1 mtp=2 spec=lookup\n"]):
            with self.subTest(lines=lines), patch.object(server.EngineWorker, "close") as close:
                with self.assertRaisesRegex(RuntimeError, "did not confirm --lookup 4"):
                    self._worker(lines, lookup=4)
                close.assert_called_once()

    def test_cap_lookup_does_not_mask_ready_mismatch(self):
        for ready in (b"@@READY arch=llama slots=1\n",
                      b"@@READY arch=llama slots=1 mtp=0 spec=none\n",
                      b"@@READY arch=llama slots=1 mtp=2 spec=lookup\n",
                      b"@@READY arch=llama slots=1 mtp=4 spec=mtp\n"):
            with self.subTest(ready=ready), patch.object(server.EngineWorker, "close") as close:
                with self.assertRaisesRegex(RuntimeError, "did not confirm --lookup 4"):
                    self._worker([b"@@CAP lookup=1\n", ready], lookup=4)
                close.assert_called_once()

    def test_lookup_zero_and_omitted(self):
        worker, cmd = self._worker([b"@@READY arch=llama slots=1\n"], lookup=0)
        self.assertEqual(cmd[cmd.index("--lookup") + 1], "0")
        self.assertEqual(worker.spec_kind, "none")
        self.assertTrue(worker.ready)
        worker, cmd = self._worker([b"@@READY arch=llama slots=1\n"])
        self.assertNotIn("--lookup", cmd)
        self.assertIsNone(worker.lookup)
        self.assertNotIn("lookup", server._health_capabilities(worker.capabilities))

    def test_validation(self):
        server.validate_lookup_args(None, 8, "dir", "d.gguf", 3)
        server.validate_lookup_args(0, 8, "dir", "", 3)
        server.validate_lookup_args(7, 1, "", "", 0)
        for args, msg in [((8, 1, "", "", 0), "0..7"), ((-1, 1, "", "", 0), "0..7"), ((True, 1, "", "", 0), "integer"),
                          (("2", 1, "", "", 0), "integer"), ((2, 2, "", "", 0), "--slots 1"),
                          ((2, 1, "dir", "", 0), "--dflash"), ((2, 1, "", "d.gguf", 0), "--draft"),
                          ((2, 1, "", "", 1), "--mtp 1")]:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, msg):
                server.validate_lookup_args(*args)
        with patch.object(server.subprocess, "Popen") as popen, self.assertRaisesRegex(ValueError, "--slots 1"):
            server.EngineWorker("fake", None, 0, "", "fake.gguf", 4096, "f16", slots=4, lookup=2)
        popen.assert_not_called()

    def test_argparser_aliases(self):
        ap = server.build_arg_parser()
        base = ["--engine-bin", "b", "--model", "m.gguf"]
        self.assertIsNone(ap.parse_args(base).lookup)
        self.assertEqual(ap.parse_args([*base, "--lookup", "0"]).lookup, 0)
        self.assertEqual(ap.parse_args([*base, "--prompt-lookup", "5"]).lookup, 5)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            server.main([*base, "--lookup", "3", "--slots", "2"])



class MultimodalServingTest(unittest.TestCase):
    """Wave-16N Track B: health advertisement, CLI flags and the wide-worker API shapes."""

    setUp = WideMtpServingTest.setUp
    http = WideMtpServingTest.http

    def test_health_reports_multimodal_apis_and_helper_state(self):
        health = json.loads(self.http("/health"))
        self.assertIs(health["vision_helper"], False)
        self.assertEqual(health["multimodal_apis"], ["openai", "anthropic", "ollama"])

    def test_anthropic_and_ollama_generate_on_wide_worker(self):
        self.worker.ctx = 8192
        body = {"model": "x", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]}
        with patch.object(self.sched, "generate_with_reason", return_value=(0, "stop")):
            reply = json.loads(self.http("/v1/messages", body))
            self.assertEqual((reply["type"], reply["stop_reason"]), ("message", "end_turn"))
            reply = json.loads(self.http("/api/generate", {"model": "fake-model", "prompt": "hi", "stream": False}))
            self.assertEqual((reply["response"], reply["done"], reply["done_reason"]), ("", True, "stop"))
        self.http("/api/generate", {"model": "other", "prompt": "hi"}, status=404)

    def test_helper_flags_parse_and_validate(self):
        ap = server.build_arg_parser()
        base = ["--engine-bin", "b", "--model", "m.gguf"]
        args = ap.parse_args([*base, "--vision-helper", "http://127.0.0.1:8012/v1", "--vision-helper-card", "5",
                              "--vision-helper-mode", "ocr", "--audio-helper", "http://127.0.0.1:9000"])
        self.assertEqual((args.vision_helper, args.vision_helper_card, args.vision_helper_mode, args.audio_helper),
                         ("http://127.0.0.1:8012/v1", 5, "ocr", "http://127.0.0.1:9000"))
        self.assertEqual(ap.parse_args(base).vision_helper_mode, "auto")
        for bad in (["--audio-helper", "whisper-cli"], ["--vision-helper", "missing.gguf::missing-mmproj.gguf"],
                    ["--vision-helper-card", "-1"], ["--vision-helper-mode", "fast"]):
            with (self.subTest(bad=bad), patch.object(server, "_spawn_replicas") as spawn,
                  contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
                server.main([*base, *bad])
            spawn.assert_not_called()
        with self.assertRaisesRegex(ValueError, "mode"):
            server.VisionHelper("http://127.0.0.1:1", mode="fast")
        with self.assertRaisesRegex(ValueError, "URL"):
            server.VisionHelper("ftp://127.0.0.1:1")


class BuiltinChatTemplateFallbackTest(unittest.TestCase):
    """Issue #327: a qwen4exp safetensors pack without a chat template keeps Qwen ChatML + tools."""

    MESSAGES = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": " 4 ", "reasoning_content": " add "},
        {"role": "tool", "content": "sunny"},
        {"role": "user", "content": [{"type": "text", "text": "And 3+3?"}]},
    ]

    def make_pack(self, root, *, template=None, config_template=None):
        pack = os.path.join(root, "xebit4-qwen4")
        os.makedirs(pack)
        with open(os.path.join(pack, "config.json"), "w", encoding="utf-8") as fh:
            json.dump({"architectures": ["Qwen4ForConditionalGeneration"], "model_type": "qwen4"}, fh)
        tokenizer_config = {"eos_token": "<|im_end|>"}
        if config_template is not None:
            tokenizer_config["chat_template"] = config_template
        with open(os.path.join(pack, "tokenizer_config.json"), "w", encoding="utf-8") as fh:
            json.dump(tokenizer_config, fh)
        with open(os.path.join(pack, "model.safetensors.index.json"), "w", encoding="utf-8") as fh:
            json.dump({"weight_map": {}}, fh)
        if template is not None:
            with open(os.path.join(pack, "chat_template.jinja"), "w", encoding="utf-8") as fh:
                fh.write(template)
        return pack

    def test_qwen4exp_safetensors_pack_without_template_uses_builtin_chatml(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            pack = self.make_pack(root)
            self.assertEqual(server.read_model_chat_template(pack), "")
            for model_path in (pack, os.path.join(pack, "model.safetensors.index.json")):
                template, source = server.resolve_chat_template(model_path, "qwen4exp")
                self.assertEqual(source, "builtin:Qwen4 ChatML")
                self.assertIs(template, server.BUILTIN_QWEN4_CHAT_TEMPLATE)
        for needle in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "enable_thinking",
                       "Reasoning effort is set to", "<tool_call>", "<function="):
            self.assertIn(needle, template)
        # Tools are no longer silently disabled: auto detection picks the Qwen XML tool grammar.
        self.assertEqual(server.detect_tool_dialect(template), "chatml_qwen")
        call = server.ToolPrompt("chatml_qwen", template).call("weather", {"city": "Paris"}, example=True)
        self.assertIn("<function=weather>", call)
        self.assertIn("<parameter=city>\nParis\n</parameter>", call)

    def test_qwen35_archs_get_builtin_and_model_template_wins(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            pack = self.make_pack(root)
            for arch in ("qwen35", "qwen35moe"):
                template, source = server.resolve_chat_template(pack, arch)
                self.assertEqual(source, "builtin:Qwen3.5 ChatML")
                self.assertEqual(server.detect_tool_dialect(template), "chatml_qwen")
            for arch in ("gemma4", "llama", "inkling2", "lfm2"):
                self.assertEqual(server.resolve_chat_template(pack, arch), ("", ""))
        with tempfile.TemporaryDirectory() as root:
            pack = self.make_pack(root, template="{{ messages }}custom-jinja")
            self.assertEqual(server.resolve_chat_template(pack, "qwen4exp"), ("{{ messages }}custom-jinja", "model"))
        with tempfile.TemporaryDirectory() as root:
            pack = self.make_pack(root, template="ignored", config_template="tokcfg-template")
            self.assertEqual(server.resolve_chat_template(pack, "qwen4exp"), ("tokcfg-template", "model"))

    def flat(self, arch, **kwargs):
        segs, _, _ = server.format_chat_segments(arch, self.MESSAGES, "xebit4-qwen4", **kwargs)
        return "".join(text for text, _ in segs)

    def test_builtin_templates_render_what_the_server_encodes(self):
        try:
            import jinja2
        except ImportError:
            self.skipTest("jinja2 not installed")
        env = jinja2.Environment()
        qwen4 = env.from_string(server.BUILTIN_QWEN4_CHAT_TEMPLATE)
        for kwargs, effort in (({"enable_thinking": False}, "off"),
                               ({"enable_thinking": True}, "high"),
                               ({"reasoning_effort": "low"}, "low"),
                               ({"enable_thinking": True, "reasoning_effort": "xhigh"}, "xhigh")):
            with self.subTest(arch="qwen4exp", **kwargs):
                rendered = qwen4.render(messages=self.MESSAGES, add_generation_prompt=True, **kwargs)
                expected = self.flat("qwen4exp", enable_thinking=effort != "off", reasoning_effort=effort)
                self.assertEqual(rendered, expected)
                self.assertTrue(rendered.startswith("<|im_start|>system\nReasoning effort is set to "))
                self.assertEqual(rendered.endswith("<think></think>"), effort == "off")
        qwen35 = env.from_string(server.BUILTIN_QWEN35_CHAT_TEMPLATE)
        msgs35 = [m for m in self.MESSAGES if m["role"] != "assistant"]
        for enable_thinking in (False, True):
            with self.subTest(arch="qwen35", enable_thinking=enable_thinking):
                rendered = qwen35.render(messages=msgs35, add_generation_prompt=True, enable_thinking=enable_thinking)
                segs, _, _ = server.format_chat_segments("qwen35", msgs35, "q", enable_thinking=enable_thinking)
                self.assertEqual(rendered, "".join(text for text, _ in segs))
        tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
        with_tools = qwen4.render(messages=self.MESSAGES[:2], tools=tools, add_generation_prompt=True)
        self.assertIn("<tools>\n{", with_tools)
        self.assertIn("<tool_call>\n<function={function-name}>", with_tools)


if __name__ == "__main__":
    unittest.main()
