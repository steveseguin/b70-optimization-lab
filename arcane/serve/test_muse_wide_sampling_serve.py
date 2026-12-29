"""Wave-P1B Muse wide prefix cache + per-slot wide sampling (WS) serving tests.

Pure CPU unittest: exercises the real EngineWorker WS/W/WR/WC/WR wire formatters and
ContinuousBatchScheduler against a scripted synthetic engine pipe. No GPU or model files needed.
"""
import concurrent.futures
import contextlib
import http.client
import io
import json
import os
import threading
import time
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import universal_server as server
else:
    import universal_server as server


SAMPLE_CMD = server._sampling_command({"temperature": 0.7, "top_p": 0.95, "top_k": 40, "seed": 1234})
SAMPLE_PARAMS = SAMPLE_CMD.decode("ascii")[2:].strip()  # key=value text after the leading "S "


class MuseWidePipe(server.EngineWorker):
    """Real EngineWorker wide/WS methods on a deterministic in-memory engine pipe."""

    def __init__(self, *, slots=4, ctx=4096, wide_sampling=True, wide_cache=True,
                 wide_mask=True, supports_cancel=False, json_schema=False, vision=False):
        caps = ["g2=1", "sampling=0", f"wide_mask={int(wide_mask)}", "slot_chunk=1"]
        if wide_cache:
            caps.append("wide_cache=1")
        if wide_sampling:
            caps.append("wide_sampling=1")
        if supports_cancel:
            caps.append("cancel=1")
        if json_schema:
            caps.append("json_schema=1")
        if vision:
            caps.append("vision=1")
        self._cap_line = ("@@CAP " + " ".join(caps) + "\n").encode()
        self._ready_line = f"@@READY arch=muse-glimmer ctx={ctx} eos=999 tp=1 slots={slots} mtp=0 spec=off\n".encode()
        self.cmd_lines = []        # command lines as received on engine stdin (without newline)
        self.raw_lines = []        # exact raw lines including trailing newline
        self.events = []           # chronological (cmd, slot, slot_sampling_at_step) tuples
        self.slot_sampling = {}    # engine ground truth: slot -> params string or None (greedy)
        self.ws_reject = None      # optional callable(slot, rest) -> bad_sampling message or None
        self.wc_hook = None        # optional callable(slot, pos0) run when WC arrives
        self.wr_result = (0, 0)    # (restored, lcp_target) for WR
        self.fail_once = set()     # command names to fail once with an internal @@ERR
        self.kp_live_tokens = []   # live single-sequence VRAM prefix for KP reuse
        self.kp_restored_values = []
        with patch.object(server.subprocess, "Popen"):
            super().__init__("fake", None, 0, "0", "fake.gguf", ctx, "f16", mtp=0, slots=slots)

    def _readline_bytes(self):
        if self._cap_line is not None:
            line, self._cap_line = self._cap_line, None
            return line
        if self._ready_line is not None:
            line, self._ready_line = self._ready_line, None
            return line
        # Handshake finished: serve lines queued by _write_all out of _rx_buf.
        return super()._readline_bytes()

    def _write_all_guarded(self, data):
        self._write_all(data)

    def _write_all(self, data):
        text = data.decode("ascii")
        for raw in text.splitlines(keepends=True):
            line = raw.rstrip("\n")
            self.raw_lines.append(raw)
            self.cmd_lines.append(line)
            fields = line.split()
            cmd = fields[0]
            if cmd == "R":
                self.slot_sampling.clear()
                self.kp_live_tokens.clear()
                self.events.append(("R", -1, None))
                reply = "@@OK\n"
            elif cmd == "WS":
                slot = int(fields[1])
                rest = line.split(" ", 2)[2]
                assert line == f"WS {slot} {rest}", f"Malformed WS line: {line!r}"
                err = self.ws_reject(slot, rest) if self.ws_reject is not None else None
                if err is not None:
                    # Engine contract: a refused WS leaves the slot's previous parameters untouched.
                    self.events.append(("WS_ERR", slot, rest))
                    reply = f"@@ERR bad_sampling {err}\n"
                else:
                    self.slot_sampling[slot] = None if rest == "reset" else rest
                    self.events.append(("WS", slot, self.slot_sampling[slot]))
                    reply = "@@OK\n"
            elif cmd in self.fail_once:
                self.fail_once.remove(cmd)
                slot = int(fields[1]) if len(fields) > 1 and fields[1].lstrip("-").isdigit() else -1
                self.events.append(("FAIL", slot, None))
                reply = "@@ERR engine_fault injected failure\n"
            elif cmd == "WR":
                slot = int(fields[1])
                self.events.append(("WR", slot, self.slot_sampling.get(slot)))
                reply = f"@@WROK {self.wr_result[0]} {self.wr_result[1]} 0.25\n"
            elif cmd == "WC":
                slot, pos0, need = int(fields[1]), int(fields[2]), int(fields[3])
                if self.wc_hook is not None:
                    self.wc_hook(slot, pos0)
                self.events.append(("WC", slot, self.slot_sampling.get(slot)))
                nxt = 65 + (pos0 + slot) % 20 if need else -1
                reply = f"@@WCOK {nxt} 0.50\n"
            elif cmd == "W":
                rows = [tuple(map(int, f.split(":"))) for f in fields[2:2 + int(fields[1])]]
                for s, p, _t in rows:
                    self.events.append(("W", s, self.slot_sampling.get(s)))
                reply = "@@WTOK " + " ".join(str(65 + (s + p) % 20) for s, p, _t in rows) + " 0.10\n"
            elif cmd == "WN":
                rows = [tuple(map(int, f.split(":"))) for f in fields[2:2 + int(fields[1])]]
                for s, _p, _t, _need in rows:
                    self.events.append(("WN", s, self.slot_sampling.get(s)))
                reply = "@@WOK " + ",".join(str(65 + (s + p) % 20) for s, p, _t, _n in rows) + " 0.25\n"
            elif cmd == "KP":
                ids = [int(x) for x in fields[1:]]
                restored = 0
                for a, b in zip(ids, self.kp_live_tokens):
                    if a != b:
                        break
                    restored += 1
                restored = min(restored, max(0, len(ids) - 1))
                self.kp_restored_values.append(restored)
                self.kp_live_tokens = list(ids)
                reply = f"@@FED {len(ids)} 65 1.00 restored={restored} eval={len(ids) - restored}\n"
            elif cmd == "F":
                ids = [int(x) for x in fields[1:]]
                self.kp_live_tokens = list(ids)
                reply = f"@@FED {len(ids)} 65 1.00 restored=0 eval={len(ids)}\n"
            elif cmd in ("G", "G2"):
                max_tokens = int(fields[1])
                reply = "".join(f"@@TOK {65 + (i % 20)}\n" for i in range(max_tokens))
                reply += f"@@DONE {max_tokens} 1.00\n"
            elif cmd == "I":
                reply = f"@@IMG {fields[1]} 4 1000\n"
            elif cmd in ("S", "J", "O", "X"):
                self.events.append((cmd, -1, None))
                reply = "@@OK\n"
            else:
                raise AssertionError(f"Unexpected command on wide pipe: {line!r}")
            self._rx_buf.extend(reply.encode("ascii"))


class TinyTokenizer:
    """ASCII byte tokenizer: generated tokens 65..84 decode to printable letters."""

    def __init__(self):
        self.special = {}
        self.piece_json_bytes = [json.dumps(chr(i)).encode() for i in range(256)]

    def encode(self, text, parse_special=True):
        if text == "<|image_start|>":
            return [900001]
        if text == "<|image_end|>":
            return [900002]
        return list(text.encode("utf-8"))

    def piece_bytes(self, tid):
        return bytes([tid]) if 0 <= tid < 256 else b""


class WideSamplingWireTest(unittest.TestCase):
    def test_capability_and_supports_sampling_flags(self):
        worker = MuseWidePipe(slots=4, wide_sampling=True)
        self.assertEqual(worker.capabilities.get("wide_sampling"), "1")
        self.assertEqual(worker.capabilities.get("wide_cache"), "1")
        self.assertIs(worker.supports_wide_sampling, True)
        # Muse multi-slot graphs do not advertise native single-sequence sampling.
        self.assertIs(worker.supports_sampling, False)

        legacy = MuseWidePipe(slots=4, wide_sampling=False)
        self.assertNotEqual(legacy.capabilities.get("wide_sampling"), "1")
        self.assertIs(legacy.supports_wide_sampling, False)
        self.assertIs(legacy.supports_sampling, False)

    def test_wide_set_sampling_wire_formatting(self):
        worker = MuseWidePipe(wide_sampling=True)
        self.assertIs(worker.supports_sampling, False)  # WS must not be gated on native sampling support

        worker.wide_set_sampling(2, SAMPLE_CMD)
        self.assertEqual(worker.raw_lines[-1], f"WS 2 {SAMPLE_PARAMS}\n")
        self.assertEqual(worker.slot_sampling[2], SAMPLE_PARAMS)

        worker.wide_set_sampling(2, None)
        self.assertEqual(worker.raw_lines[-1], "WS 2 reset\n")
        self.assertIsNone(worker.slot_sampling[2])

        # Non-S command bytes are rejected request-locally (ChatRequestError, also a ValueError).
        before = list(worker.raw_lines)
        with self.assertRaises(server.ChatRequestError):
            worker.wide_set_sampling(1, b"temp=0.5\n")
        self.assertEqual(worker.raw_lines, before)

    def test_wide_set_sampling_wire_safety_rejects_bad_lines_without_pipe_writes(self):
        worker = MuseWidePipe(wide_sampling=True)
        invalid = [
            b"S temp=0.8",               # missing trailing newline
            b"S temp=0.8\nR\n",         # extra command / multiline injection
            b"S temp=0.8\n\n",          # extra blank line
            b"S \n",                     # empty payload after "S "
            b"S   \n",                   # whitespace-only payload
            b"S temp=0.8\r\n",          # CR/LF framing
            b"S te\rmp=0.8\n",          # embedded carriage return
            "S temp=0.8\n",             # str instead of exact S bytes
        ]
        for payload in invalid:
            with self.subTest(payload=payload):
                raw_before = list(worker.raw_lines)
                cmd_before = list(worker.cmd_lines)
                rx_before = bytes(worker._rx_buf)
                with self.assertRaises(server.ChatRequestError):
                    worker.wide_set_sampling(0, payload)
                self.assertEqual(worker.raw_lines, raw_before)
                self.assertEqual(worker.cmd_lines, cmd_before)
                self.assertEqual(bytes(worker._rx_buf), rx_before)

        # Boundary-valid single line still goes through.
        worker.wide_set_sampling(0, b"S temp=0.8\n")
        self.assertEqual(worker.raw_lines[-1], "WS 0 temp=0.8\n")


class WideSamplingSchedulerTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        for key in ("B70_WIDE_PREFILL_CHUNK", "B70_WIDE_PREFILL_BURST_CHUNK", "B70_WIDE_MAX_LEADER_STREAK"):
            os.environ.pop(key, None)

    def make_scheduler(self, worker, env=None):
        env = {"B70_WIDE_PACK_SLOTS": "0", "B70_WIDE_BURST_COALESCE_MS": "0", **(env or {})}
        with patch.dict(os.environ, env):
            sched = server.ContinuousBatchScheduler(worker)
        self.addCleanup(sched.close)
        return sched

    def drain(self, req, timeout=5.0):
        toks, prefills = [], []
        deadline = time.monotonic() + timeout
        while True:
            try:
                kind, payload = req.out_queue.get(timeout=max(0.05, deadline - time.monotonic()))
            except Exception as exc:
                raise AssertionError(f"Timed out waiting for wide request {req.slot} completion") from exc
            if kind == "tok":
                toks.append(payload)
            elif kind == "prefill":
                prefills.append(payload)
            elif kind == "done":
                return toks, payload[0], prefills
            elif kind == "err":
                raise payload

    def fake_single(self, worker):
        """Record F/G fallback calls on worker.generate_with_reason without hanging a buggy run."""
        calls = []

        def generate(ids, max_tokens, stop_ids, on_token, **kw):
            calls.append({"prompt_len": len(ids), "max_tokens": max_tokens, "sampling": kw.get("sampling")})
            for i in range(max_tokens):
                on_token(65 + i)
            return max_tokens, "length"

        worker.generate_with_reason = generate
        return calls

    def submit_batch_gated(self, worker, sched, submissions, while_queued=None):
        """Queue every (prompt_ids, max_tokens, kwargs) together while the scheduler is parked in one blocker WC.

        Holding the single scheduler thread inside a pipe hook runs outside sched._cond, so all submissions
        deterministically enter _waiting with slot == -1 before the scheduler can admit any of them.
        """
        parked = threading.Event()
        release = threading.Event()

        def hold_first_wc(_slot, pos0):
            if pos0 == 0 and not parked.is_set():
                parked.set()
                release.wait(timeout=5.0)

        worker.wc_hook = hold_first_wc
        try:
            blocker = sched.submit(list(range(1000, 1128)), 2, [])
            self.assertTrue(parked.wait(timeout=5.0), "blocker never reached its first WC")
            reqs = [sched.submit(prompt, max_tokens, [], **kw) for prompt, max_tokens, kw in submissions]
            self.assertTrue(all(req.slot == -1 for req in reqs), "requests admitted before batch was queued")
            if while_queued is not None:
                while_queued(reqs)
        finally:
            release.set()
        self.drain(blocker)
        return reqs

    def post_http(self, payload, *, strict=False, path="/v1/chat/completions"):
        with patch.dict(os.environ, {"B70_WIDE_PACK_SLOTS": "0", "B70_WIDE_BURST_COALESCE_MS": "0"}):
            worker = MuseWidePipe(slots=2, wide_sampling=True, wide_cache=True,
                                  json_schema=True, vision=True)
            sched = server.ContinuousBatchScheduler(worker)
        self.addCleanup(sched.close)
        submit_calls = []
        orig_submit = sched.submit

        def tracked_submit(*args, **kwargs):
            submit_calls.append(kwargs)
            return orig_submit(*args, **kwargs)

        sched.submit = tracked_submit
        sched.submit_calls = submit_calls
        replica = server.ReplicaWorker(0, "0", worker, sched)
        pool = server.ReplicaPool([replica])
        handler_cls = server.make_http_handler(
            pool, TinyTokenizer(), "test", "fixture", ["0"], 0,
            strict_params=strict, tool_dialect="off", chat_template="")

        req = handler_cls.__new__(handler_cls)
        body = json.dumps(payload).encode("utf-8")
        req.path = path
        req.rfile, req.wfile = io.BytesIO(body), io.BytesIO()
        req.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
        req.send_response, req.send_header, req.end_headers = Mock(), Mock(), Mock()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            req.do_POST()
        status = req.send_response.call_args.args[0]
        headers = {call.args[0]: call.args[1] for call in req.send_header.call_args_list}
        raw = req.wfile.getvalue()
        parsed = json.loads(raw) if raw else None
        return status, headers, parsed, worker, sched

    @staticmethod
    def slot_events(events, slot, kinds=None):
        return [(i, kind, detail) for i, (kind, s, detail) in enumerate(events)
                if s == slot and (kinds is None or kind in kinds)]

    def test_sampled_admitted_with_peers_without_requires_f_and_syncs_ws_first(self):
        worker = MuseWidePipe(slots=3, wide_sampling=True)
        self.assertIs(worker.supports_sampling, False)
        single_calls = self.fake_single(worker)
        sched = self.make_scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "64"})
        self.assertTrue(sched.wide_sampling_enabled)

        greedy, sampled = self.submit_batch_gated(worker, sched, [
            (list(range(65, 185)), 60, {}),
            (list(range(65, 153)), 20, {"sampling": SAMPLE_CMD}),
        ])
        self.assertNotEqual(greedy.slot, sampled.slot)
        self.assertIs(sampled.requires_f, False)
        self.assertIs(greedy.requires_f, False)

        g_toks, g_reason, _ = self.drain(greedy)
        s_toks, s_reason, _ = self.drain(sampled)
        self.assertEqual((len(g_toks), g_reason), (60, "length"))
        self.assertEqual((len(s_toks), s_reason), (20, "length"))

        # Never fell back to exclusive single-sequence F/G, so greedy peers were not drained for S.
        self.assertEqual(single_calls, [])
        self.assertFalse(any(line.startswith("F ") for line in worker.cmd_lines))
        # Both peers stepped together in at least one shared W/WN batch (concurrent peers survived admission).
        self.assertTrue(sched.stats()["max_batch_seen"] >= 2, sched.stats())

        # Sampled slot ran with WS state present on every step, after an initial WS before its first WR/WC/W/WN.
        s_steps = self.slot_events(worker.events, sampled.slot, ("WR", "WC", "W", "WN"))
        self.assertTrue(s_steps)
        ws_on_slot = [(i, detail) for i, kind, detail in self.slot_events(worker.events, sampled.slot, ("WS",))
                      if detail is not None]
        self.assertTrue(ws_on_slot, "expected WS params on sampled slot")
        first_ws_idx, first_ws_params = ws_on_slot[0]
        first_step_idx = s_steps[0][0]
        self.assertLess(first_ws_idx, first_step_idx, "WS must precede first WR/WC/W/WN on sampled slot")
        self.assertEqual(first_ws_params, SAMPLE_PARAMS)
        self.assertTrue(all(detail is not None for _i, _k, detail in s_steps),
                        "sampled slot stepped with greedy/unset sampling state")

        # Greedy slot 0 ran greedy throughout.
        self.assertTrue(all(detail is None for _i, _k, detail
                            in self.slot_events(worker.events, greedy.slot, ("WC", "W", "WN"))))

    def test_slot_switch_sampled_back_to_greedy_resets_ws(self):
        # Two slots (minimum real WS scheduler configuration); pin free-slot order to reuse s1's slot.
        worker = MuseWidePipe(slots=2, wide_sampling=True)
        single_calls = self.fake_single(worker)
        sched = self.make_scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "64"})

        s1 = sched.submit(list(range(65, 85)), 3, [], sampling=SAMPLE_CMD)
        self.drain(s1)
        mid = len(worker.events)
        slot = s1.slot
        self.assertIs(s1.requires_f, False)
        self.assertEqual(sched.slot_last_ws.get(slot), SAMPLE_CMD)
        deadline = time.monotonic() + 5.0
        with sched._cond:
            while slot not in sched._free_slots:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.fail(f"slot {slot} was not released back to _free_slots")
                sched._cond.wait(timeout=remaining)
            sched._free_slots.remove(slot)
            sched._free_slots.appendleft(slot)

        g2 = sched.submit(list(range(65, 89)), 3, [], sampling=None)
        self.drain(g2)
        self.assertEqual(g2.slot, slot)
        self.assertEqual(single_calls, [])

        # Between s1's last slot step and g2's first slot step, WS reset (or R) restored greedy state.
        s1_events, g2_events = worker.events[:mid], worker.events[mid:]
        s1_steps = self.slot_events(s1_events, slot, ("WC", "W", "WN"))
        g2_steps = self.slot_events(g2_events, slot, ("WC", "W", "WN"))
        self.assertTrue(s1_steps and g2_steps)
        last_s1_idx = s1_steps[-1][0]
        first_g2_idx = g2_steps[0][0]
        # Chronological window after s1's last step and before g2's first step on this slot.
        tail_between = s1_events[last_s1_idx + 1:] + g2_events[:first_g2_idx]
        self.assertTrue(any(kind == "WS" and s == slot and detail is None
                            or kind == "R" for kind, s, detail in tail_between),
                        f"expected WS reset (or R) between sampled and greedy runs, got {tail_between!r}")
        self.assertTrue(all(detail is None for _i, _k, detail in g2_steps))
        self.assertNotIn(slot, sched.slot_last_ws)

    def test_without_wide_sampling_falls_back_to_requires_f(self):
        worker = MuseWidePipe(slots=2, wide_sampling=False)
        single_calls = self.fake_single(worker)
        sched = self.make_scheduler(worker)
        self.assertFalse(sched.wide_sampling_enabled)

        req = sched.submit([72, 101, 108, 108, 111], 2, [], sampling=SAMPLE_CMD)
        self.assertIs(req.requires_f, True)
        toks, reason, _ = self.drain(req)
        self.assertEqual((toks, reason), ([65, 66], "length"))
        self.assertEqual(len(single_calls), 1)
        self.assertEqual(single_calls[0]["sampling"], SAMPLE_CMD)
        self.assertFalse(any(kind == "WS" for kind, _s, _d in worker.events))

    def test_http_ollama_ws_request_keeps_native_prefill_false(self):
        with patch.dict(os.environ):
            os.environ.pop("ARCANE_OLLAMA_TIMING", None)
            worker = MuseWidePipe(slots=2, wide_sampling=True)
            sched = self.make_scheduler(worker)
            replica = server.ReplicaWorker(0, "0", worker, sched)
            pool = server.ReplicaPool([replica])
            handler = server.make_http_handler(pool, TinyTokenizer(), "test", "fixture", ["0"], 0,
                                               tool_dialect="off", chat_template="")
            httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            self.addCleanup(httpd.server_close)
            self.addCleanup(thread.join, 2)
            self.addCleanup(httpd.shutdown)

            payload = {
                "model": "fixture",
                "prompt": "Hello",
                "stream": False,
                "options": {"temperature": 0.7, "top_p": 0.95, "seed": 1234, "num_predict": 4},
            }
            with contextlib.closing(http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)) as conn:
                conn.request("POST", "/api/generate", json.dumps(payload), {"Content-Type": "application/json"})
                with conn.getresponse() as resp:
                    status = resp.status
                    raw = resp.read()

            self.assertEqual(status, 200, raw)
            final = json.loads(raw)
            self.assertTrue(final["done"])
            # Wide path ran WS + wide steps, never single-sequence F.
            self.assertTrue(any(line.startswith("WS ") for line in worker.cmd_lines), worker.cmd_lines)
            self.assertFalse(any(line.startswith("F ") for line in worker.cmd_lines), worker.cmd_lines)
            # native_prefill=False reports the post-first interval with count-1 and basis first_to_last_callback_wall.
            detail = final.get("x_arcane_timing")
            self.assertIsNotNone(detail, final)
            self.assertEqual(detail["completion_tokens"], 4, detail)
            self.assertEqual(detail.get("post_first_tokens"), 3, detail)
            self.assertEqual(final["eval_count"], 3, final)

    def test_ws_bad_sampling_refusal_isolates_request_and_preserves_mirror(self):
        worker = MuseWidePipe(slots=3, wide_sampling=True, wide_cache=True)
        sched = self.make_scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "64"})

        # Populate prior acknowledged WS state on two slots.
        for seed in (11, 12):
            cmd = server._sampling_command({"temperature": 0.6, "seed": seed})
            req = sched.submit(list(range(65, 105)), 3, [], sampling=cmd)
            self.drain(req)
        self.assertEqual(len(sched.slot_last_ws), 2)

        bad_cmd = server._sampling_command({"temperature": 1.3, "top_k": 999, "seed": 77})
        bad_params = bad_cmd.decode()[2:].strip()

        peer_cmd = server._sampling_command({"temperature": 0.5, "top_p": 0.9, "seed": 5})
        peer_params = peer_cmd.decode()[2:].strip()

        refs = {}
        snap = {}

        def snapshot_and_hook(reqs):
            refs["bad"] = reqs[1]
            # bad.slot is assigned only at admission; reject_bad reads it lazily on WS, after admission.
            def reject_bad(slot, rest):
                return "top_k out of range" if slot == refs["bad"].slot and rest == bad_params else None
            worker.ws_reject = reject_bad
            snap["engine"] = dict(worker.slot_sampling)
            snap["mirror"] = dict(sched.slot_last_ws)

        mid_cmds = len(worker.cmd_lines)
        mark_events = len(worker.events)
        resets_before = sched.recovery_resets

        peer, bad = self.submit_batch_gated(worker, sched, [
            (list(range(65, 133)), 30, {"sampling": peer_cmd}),
            (list(range(65, 121)), 10, {"sampling": bad_cmd}),
        ], while_queued=snapshot_and_hook)
        self.assertNotEqual(peer.slot, bad.slot)

        peer_toks, peer_reason, _ = self.drain(peer)
        self.assertEqual(len(peer_toks), 30)
        self.assertEqual(peer_reason, "length")
        # bad was assigned a distinct slot by admission, then refused in _sync_slot_sampling before any step.
        self.assertGreaterEqual(bad.slot, 0)
        self.assertEqual((bad.pos, bad.gen_count), (0, 0))
        self.assertIsNot(sched._active.get(bad.slot), bad)
        self.assertFalse(any(k in ("WR", "WC", "W", "WN") and s == bad.slot
                            for k, s, _d in worker.events[mark_events:]))

        with self.assertRaises(server.ChatRequestError):
            self.drain(bad)

        # Only the bad WS failed; peer completed on wide steps with its own sampling and no engine-wide R/recovery.
        new_cmds = worker.cmd_lines[mid_cmds:]
        self.assertNotIn("R", new_cmds)
        self.assertEqual(sched.recovery_resets, resets_before)
        self.assertFalse(worker.broken)
        self.assertTrue(any(kind == "WS_ERR" and s == bad.slot and rest == bad_params
                            for kind, s, rest in worker.events))
        peer_ws_idx = max(i for i, (k, s, d) in enumerate(worker.events)
                          if k == "WS" and s == peer.slot and d == peer_params)
        peer_tail = [d for k, s, d in worker.events[peer_ws_idx:] if k in ("WC", "W", "WN") and s == peer.slot]
        self.assertTrue(peer_tail and all(d == peer_params for d in peer_tail), peer_tail)

        # Refused slot's engine parameters and scheduler mirror both stayed at their prior values.
        self.assertEqual(worker.slot_sampling.get(bad.slot), snap["engine"].get(bad.slot))
        self.assertEqual(sched.slot_last_ws.get(bad.slot), snap["mirror"].get(bad.slot))

    def test_wr_positive_cache_hit_runs_after_ws_and_prefills_suffix(self):
        worker = MuseWidePipe(slots=2, wide_sampling=True, wide_cache=True)
        worker.wr_result = (48, 96)   # restored=48 of 120 tokens, LCP checkpoint target=96
        sched = self.make_scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "32"})

        prompt = list(range(40, 160))
        req = sched.submit(prompt, 5, [], sampling=SAMPLE_CMD)
        toks, reason, prefills = self.drain(req)
        self.assertEqual((len(toks), reason), (5, "length"))
        self.assertEqual(req.restored_tokens, 48)
        self.assertEqual(prefills[0], 48)
        self.assertIn(48, prefills)
        self.assertGreaterEqual(sched.total_wide_cache_restored_tokens, 48)

        slot = req.slot
        ws_indices = [i for i, (k, s, d) in enumerate(worker.events) if k == "WS" and s == slot and d == SAMPLE_PARAMS]
        wr_indices = [i for i, (k, s, d) in enumerate(worker.events) if k == "WR" and s == slot]
        self.assertTrue(ws_indices and wr_indices)
        self.assertLess(ws_indices[0], wr_indices[0], "WS must be installed before WR restores the prefix")
        wr_pos = wr_indices[0]
        self.assertEqual(worker.events[wr_pos][2], SAMPLE_PARAMS, "WR must observe slot WS already set")

        wc_lines = [line for line in worker.cmd_lines if line.startswith(f"WC {slot} ")]
        self.assertTrue(wc_lines[0].startswith(f"WC {slot} 48 "), wc_lines[:2])
        wc_details = [d for k, s, d in worker.events if k in ("WC", "W", "WN") and s == slot]
        self.assertTrue(wc_details and all(d == SAMPLE_PARAMS for d in wc_details))

    def test_cancelled_sampled_request_slot_reused_greedily(self):
        worker = MuseWidePipe(slots=2, wide_sampling=True, wide_cache=False)
        sched = self.make_scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "16"})
        cancel_ev = threading.Event()
        worker.wc_hook = lambda _slot, pos0: cancel_ev.set() if pos0 >= 32 else None

        sampled = sched.submit(list(range(100, 356)), 40, [], sampling=SAMPLE_CMD, cancel_event=cancel_ev)
        with self.assertRaises(concurrent.futures.CancelledError):
            self.drain(sampled)

        slot = sampled.slot
        deadline = time.monotonic() + 3.0
        with sched._cond:
            while sched._active.get(slot) is sampled and time.monotonic() < deadline:
                sched._cond.wait(timeout=0.02)
            self.assertIsNot(sched._active.get(slot), sampled)
            # Force deterministic reuse of the exact slot that held cancelled sampling state.
            if slot in sched._free_slots:
                sched._free_slots.remove(slot)
                sched._free_slots.appendleft(slot)
        self.assertEqual(worker.slot_sampling.get(slot), SAMPLE_PARAMS)

        mid = len(worker.events)
        greedy = sched.submit(list(range(100, 156)), 6, [], sampling=None)
        self.drain(greedy)
        self.assertEqual(greedy.slot, slot)
        g_steps = [d for _i, _k, d in self.slot_events(worker.events[mid:], slot, ("WC", "W", "WN"))]
        self.assertTrue(g_steps)
        self.assertTrue(all(d is None for d in g_steps), f"greedy request inherited sampling: {g_steps}")
        self.assertNotIn(slot, sched.slot_last_ws)
        self.assertIsNone(worker.slot_sampling.get(slot))

    def test_worker_fault_recovery_clears_slot_last_ws(self):
        worker = MuseWidePipe(slots=2, wide_sampling=True, wide_cache=True)
        sched = self.make_scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "32"})
        worker.fail_once.add("WC")
        recovered = threading.Event()
        orig_recover = sched._recover_worker

        def recover_and_signal():
            try:
                orig_recover()
            finally:
                recovered.set()

        sched._recover_worker = recover_and_signal

        failing = sched.submit(list(range(65, 145)), 10, [], sampling=SAMPLE_CMD)
        with self.assertRaises(server.WorkerError):
            self.drain(failing)
        # The error is queued before _recover_worker runs; await recovery completion explicitly.
        self.assertTrue(recovered.wait(timeout=5.0), "worker recovery did not finish in time")
        self.assertEqual(sched.slot_last_ws, {})
        self.assertEqual(worker.slot_sampling, {})
        self.assertGreaterEqual(sched.recovery_resets, 1)
        self.assertFalse(worker.broken)

        greedy = sched.submit(list(range(65, 105)), 4, [])
        toks, reason, _ = self.drain(greedy)
        self.assertEqual((len(toks), reason), (4, "length"))
        self.assertTrue(all(d is None for _i, _k, d in self.slot_events(worker.events, greedy.slot, ("WC", "W", "WN"))[-4:]))

    def test_exclusive_kp_reuse_resets_ws_before_clearing_mirror(self):
        # Astra P1 #2: cache disabled + supports_cancel -> exclusive generate_with_reason takes KP
        # (no R when configure=False). Mirror clear without WS reset used to leak sampling to the next greedy run.
        worker = MuseWidePipe(slots=2, wide_sampling=True, wide_cache=False, supports_cancel=True)
        sched = self.make_scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "64"})

        prompt1 = list(range(100, 180))
        s1 = sched.submit(prompt1, 4, [], sampling=SAMPLE_CMD)
        self.drain(s1)
        self.assertEqual(s1.slot, 0)
        self.assertEqual(sched.slot_last_ws.get(0), SAMPLE_CMD)
        self.assertEqual(worker.slot_sampling.get(0), SAMPLE_PARAMS)

        # Live single-sequence VRAM prefix shared with the upcoming exclusive KP prompt.
        excl_prompt = list(range(100, 160))
        worker.kp_live_tokens = list(range(100, 140))   # 40-token live prefix; KP restores it without R
        mark_cmds = len(worker.cmd_lines)

        excl = sched.submit(excl_prompt, 3, [], requires_f=True)
        self.assertIs(excl.requires_f, True)
        excl_toks, excl_reason, excl_prefills = self.drain(excl)
        self.assertEqual((len(excl_toks), excl_reason), (3, "length"))
        self.assertIn(40, excl_prefills, "KP should report the reused live prefix")
        self.assertEqual(worker.kp_restored_values[-1], 40)

        excl_cmds = worker.cmd_lines[mark_cmds:]
        kp_indices = [i for i, line in enumerate(excl_cmds) if line.startswith("KP ")]
        self.assertTrue(kp_indices, excl_cmds)
        self.assertNotIn("R", excl_cmds, "KP prefix-reuse path must not send R (regression repro precondition)")
        self.assertIn("WS 0 reset", excl_cmds, "exclusive transition must emit acknowledged WS 0 reset")
        self.assertLess(excl_cmds.index("WS 0 reset"), kp_indices[0], "WS reset must be acked before KP is written")
        self.assertIsNone(worker.slot_sampling.get(0))
        self.assertEqual(sched.slot_last_ws, {})

        # Next greedy wide request on slot 0 steps greedily, never inheriting SAMPLE_PARAMS.
        with sched._cond:
            sched._free_slots.remove(0)
            sched._free_slots.appendleft(0)
        mark2 = len(worker.events)
        greedy = sched.submit(list(range(200, 240)), 6, [], sampling=None)
        self.drain(greedy)
        self.assertEqual(greedy.slot, 0)
        g_steps = [d for k, s, d in worker.events[mark2:] if k in ("WR", "WC", "W", "WN") and s == 0]
        self.assertTrue(g_steps)
        self.assertTrue(all(d is None for d in g_steps), f"greedy request leaked prior WS params: {g_steps}")
        self.assertEqual(sched.slot_last_ws, {})

    def test_exclusive_requires_f_and_json_reject_sampling_on_ws_only_worker(self):
        worker = MuseWidePipe(slots=2, wide_sampling=True, wide_cache=True)
        worker.supports_json_schema = True
        sched = self.make_scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "64"})

        reqs = [
            sched.submit(list(range(65, 100)), 4, [], sampling=SAMPLE_CMD, requires_f=True),
            sched.submit(list(range(65, 100)), 4, [], sampling=SAMPLE_CMD, json_cmd=b'J {"type":"object"}'),
        ]
        for req in reqs:
            with self.assertRaises(server.ChatRequestError):
                self.drain(req)
            self.assertEqual(req.slot, -1, "rejected exclusive sampled request must never be admitted")

        # Never silently executed greedy F/G or wide steps with dropped sampling.
        self.assertFalse(any(line.startswith(("F ", "KP ", "G ", "G2 ")) for line in worker.cmd_lines), worker.cmd_lines)
        self.assertFalse(any(k in ("WC", "W", "WN") for k, _s, _d in worker.events))
        self.assertEqual(worker.slot_sampling, {})

        # Scheduler stays healthy and serves non-exclusive sampled wide work afterwards.
        ok = sched.submit(list(range(65, 100)), 4, [], sampling=SAMPLE_CMD)
        toks, reason, _ = self.drain(ok)
        self.assertEqual((len(toks), reason), (4, "length"))
        self.assertEqual(ok.slot, 0)

    def test_http_json_and_images_sampling_reject_or_warn_never_silently_greedy(self):
        base = {"model": "fixture", "stream": False, "max_tokens": 3,
                "temperature": 0.8, "top_p": 0.9, "seed": 42}
        json_payload = {**base, "messages": [{"role": "user", "content": "Give JSON"}],
                        "response_format": {"type": "json_object"}}
        image_payload = {**base, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]}]}

        with patch.object(server, "_decode_images",
                          side_effect=lambda imgs: {k: (2, 2, b"\x00\x11\x22\xff" * 4) for k in imgs}):
            for name, payload in (("json", json_payload), ("images", image_payload)):
                with self.subTest(case=name, mode="strict"):
                    status, headers, body, worker, sched = self.post_http(payload, strict=True)
                    self.assertEqual(status, 400, body)
                    self.assertIn("sampling", json.dumps(body).lower())
                    self.assertEqual(sched.submit_calls, [], "strict rejection must happen before scheduler submit")
                    self.assertFalse(any(l.startswith(("F ", "KP ", "G ", "G2 ", "I ", "WS ")) for l in worker.cmd_lines),
                                     worker.cmd_lines)

                with self.subTest(case=name, mode="warn"):
                    status, headers, body, worker, sched = self.post_http(payload, strict=False)
                    self.assertEqual(status, 200, body)
                    self.assertTrue(sched.submit_calls)
                    self.assertTrue(all(kw.get("sampling") is None for kw in sched.submit_calls),
                                    f"HTTP must clear sampling before scheduler submit: {sched.submit_calls}")
                    warning = headers.get("X-Arcane-Warning", "")
                    self.assertIn("F/G", warning, headers)
                    # Exclusive F/G ran greedily: JSON constraint installed, never a per-slot WS sampling payload.
                    self.assertTrue(any(l.startswith("F ") for l in worker.cmd_lines), worker.cmd_lines)
                    self.assertFalse(any(l.startswith("WS ") and not l.endswith(" reset") for l in worker.cmd_lines),
                                     worker.cmd_lines)
                    self.assertFalse(any(l.startswith("S temp") for l in worker.cmd_lines), worker.cmd_lines)
                    if name == "json":
                        self.assertTrue(any(l.startswith("J ") and l != "J reset" for l in worker.cmd_lines),
                                        worker.cmd_lines)

    def test_unmasked_w_batches_sampled_and_greedy_slots(self):
        worker = MuseWidePipe(slots=3, wide_sampling=True, wide_cache=False, wide_mask=False)
        self.assertEqual(worker.capabilities.get("wide_mask"), "0")
        sched = self.make_scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "64"})

        greedy, sampled = self.submit_batch_gated(worker, sched, [
            (list(range(65, 97)), 20, {}),
            (list(range(65, 89)), 20, {"sampling": SAMPLE_CMD}),
        ])
        g_toks, _, _ = self.drain(greedy)
        s_toks, _, _ = self.drain(sampled)
        self.assertEqual((len(g_toks), len(s_toks)), (20, 20))
        self.assertFalse(any(line.startswith("WN ") for line in worker.cmd_lines), worker.cmd_lines)
        w_lines = [line for line in worker.cmd_lines if line.startswith("W ")]
        self.assertTrue(w_lines, worker.cmd_lines)
        pair_w_lines = [line for line in w_lines
                        if int(line.split()[1]) >= 2
                        and {int(f.split(":")[0]) for f in line.split()[2:]} >= {greedy.slot, sampled.slot}]
        self.assertTrue(pair_w_lines, f"expected shared W batch for both slots: {w_lines[:8]}")

        self.assertTrue(all(d is None for _i, _k, d in self.slot_events(worker.events, greedy.slot, ("W",))))
        self.assertTrue(all(d == SAMPLE_PARAMS for _i, _k, d in self.slot_events(worker.events, sampled.slot, ("W",))))

    def test_malformed_local_sampling_bytes_fail_request_locally_without_engine_reset(self):
        worker = MuseWidePipe(slots=3, wide_sampling=True)
        sched = self.make_scheduler(worker, {"B70_WIDE_PREFILL_CHUNK": "64"})
        resets_before = sched.recovery_resets

        peer, bad = self.submit_batch_gated(worker, sched, [
            (list(range(65, 133)), 20, {"sampling": SAMPLE_CMD}),
            (list(range(65, 125)), 10, {"sampling": b"S temp=0.8\nR\n"}),
        ])
        p_toks, p_reason, _ = self.drain(peer)
        self.assertEqual((len(p_toks), p_reason), (20, "length"))
        with self.assertRaises(server.ChatRequestError):
            self.drain(bad)
        self.assertEqual((bad.pos, bad.gen_count), (0, 0))
        self.assertIsNot(sched._active.get(bad.slot), bad)

        # Malformed bytes were rejected locally, never written as a WS command, and never forced an engine R.
        self.assertFalse(any(k in ("WR", "WC", "W", "WN") and s == bad.slot for k, s, _d in worker.events))
        self.assertNotIn("R", worker.cmd_lines)
        self.assertFalse(any(l.startswith(f"WS {bad.slot} temp=0.8") for l in worker.cmd_lines), worker.cmd_lines)
        self.assertEqual(sched.recovery_resets, resets_before)
        self.assertFalse(worker.broken)

        # Scheduler and peer slot remain healthy for subsequent valid work.
        bad2 = sched.submit([72, 101, 108, 108, 111], 4, [], sampling=b"not-an-S-command\n")
        with self.assertRaises(server.ChatRequestError):
            self.drain(bad2)
        mark_ok = len(worker.events)
        ok = sched.submit([72, 105], 4, [], sampling=SAMPLE_CMD)
        toks, reason, _ = self.drain(ok)
        self.assertEqual((len(toks), reason), (4, "length"))
        self.assertTrue(all(d == SAMPLE_PARAMS
                            for _i, _k, d in self.slot_events(worker.events[mark_ok:], ok.slot, ("WC", "W", "WN"))))
        self.assertNotIn("R", worker.cmd_lines)
        self.assertEqual(sched.recovery_resets, resets_before)

    def _get_health_body(self, pool):
        handler_cls = server.make_http_handler(
            pool, TinyTokenizer(), "test", "fixture", ["0"], 0,
            tool_dialect="off", chat_template="")
        req = handler_cls.__new__(handler_cls)
        req.path = "/health"
        req.headers = {}
        req.rfile, req.wfile = io.BytesIO(), io.BytesIO()
        req.send_response, req.send_header, req.end_headers = Mock(), Mock(), Mock()
        req.do_GET()
        self.assertEqual(req.send_response.call_args.args[0], 200)
        return json.loads(req.wfile.getvalue())

    def test_health_sampling_requires_scheduler_for_wide_only_replica(self):
        # WS-only worker with no scheduler: HTTP requests reject strict sampling, so /health must not advertise it.
        no_sched_worker = MuseWidePipe(slots=2, wide_sampling=True)
        no_sched_pool = server.ReplicaPool([server.ReplicaWorker(0, "0", no_sched_worker, None)])
        self.assertIs(no_sched_worker.supports_sampling, False)
        self.assertIs(no_sched_worker.supports_wide_sampling, True)
        self.assertIs(self._get_health_body(no_sched_pool)["client_capabilities"]["sampling"], False)

        # Same WS-only worker WITH an enabled wide scheduler advertises sampling.
        sched_worker = MuseWidePipe(slots=2, wide_sampling=True)
        sched = self.make_scheduler(sched_worker)
        sched_pool = server.ReplicaPool([server.ReplicaWorker(0, "0", sched_worker, sched)])
        self.assertIs(self._get_health_body(sched_pool)["client_capabilities"]["sampling"], True)

        # Native single-sequence sampling still works without a scheduler.
        native_worker = MuseWidePipe(slots=2, wide_sampling=False)
        native_worker.supports_sampling = True
        native_pool = server.ReplicaPool([server.ReplicaWorker(0, "0", native_worker, None)])
        self.assertIs(self._get_health_body(native_pool)["client_capabilities"]["sampling"], True)

    def test_prefix_affinity_sampling_revalidated_on_destination_replica(self):
        prompt = "affinity shared prefix block " * 5
        # Muse completions insert BOS 200000 at index 0 before affinity lookup (universal_server.py).
        prompt_ids = [200000] + list(prompt.encode("utf-8"))
        base_payload = {"model": "fixture", "prompt": prompt, "stream": False, "max_tokens": 4,
                        "temperature": 0.8, "top_p": 0.9, "seed": 42}

        for kind in ("ws_only_no_scheduler", "ws_only_scheduler_json", "sampling_disabled"):
            expected_warn = "sampling=0" if kind == "sampling_disabled" else "exclusive F/G"
            extra = {"response_format": {"type": "json_object"}} if kind == "ws_only_scheduler_json" else {}
            for strict in (True, False):
                with self.subTest(destination=kind, strict=strict):
                    if kind == "ws_only_scheduler_json":
                        worker1 = MuseWidePipe(slots=2, wide_sampling=True, json_schema=True)
                        sched1 = self.make_scheduler(worker1)
                    elif kind == "ws_only_no_scheduler":
                        worker1 = MuseWidePipe(slots=2, wide_sampling=True, json_schema=True)
                        sched1 = None
                    else:
                        worker1 = MuseWidePipe(slots=2, wide_sampling=False, json_schema=True)
                        sched1 = None
                    worker0 = MuseWidePipe(slots=2, wide_sampling=False, json_schema=True)
                    worker0.supports_sampling = True
                    replica0 = server.ReplicaWorker(0, "0", worker0, None)
                    replica1 = server.ReplicaWorker(1, "1", worker1, sched1)
                    pool = server.ReplicaPool([replica0, replica1])
                    # Warm replica 1's prefix index so prefix affinity moves the request from replica 0 to 1.
                    pool.remember_prompt(replica1, prompt_ids)

                    calls1 = []
                    orig_gen1 = replica1.generate_with_reason

                    def tracked_gen1(*args, _orig=orig_gen1, **kwargs):
                        calls1.append(kwargs.get("sampling"))
                        return _orig(*args, **kwargs)

                    replica1.generate_with_reason = tracked_gen1
                    handler_cls = server.make_http_handler(
                        pool, TinyTokenizer(), "test", "fixture", ["0", "1"], 0,
                        strict_params=strict, tool_dialect="off", chat_template="")
                    req = handler_cls.__new__(handler_cls)
                    body = json.dumps({**base_payload, **extra}).encode("utf-8")
                    req.path = "/v1/completions"
                    req.rfile, req.wfile = io.BytesIO(body), io.BytesIO()
                    req.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
                    req.send_response, req.send_header, req.end_headers = Mock(), Mock(), Mock()
                    with contextlib.redirect_stderr(io.StringIO()):
                        req.do_POST()
                    status = req.send_response.call_args.args[0]
                    headers = {c.args[0]: c.args[1] for c in req.send_header.call_args_list}
                    raw = req.wfile.getvalue()
                    parsed = json.loads(raw) if raw else None

                    # Initial acquire landed on replica 0, then prefix affinity moved the reservation to replica 1.
                    self.assertEqual((replica0.requests_total, replica1.requests_total), (0, 1))
                    if strict:
                        self.assertEqual(status, 400, parsed)
                        self.assertEqual(req.send_response.call_count, 1, "headers committed before strict 400")
                        self.assertIn("sampling", json.dumps(parsed).lower())
                        self.assertEqual(calls1, [], "strict rejection must happen before destination generate")
                        self.assertFalse(any(l.startswith(("F ", "G ", "G2 ", "S ", "WS "))
                                            for l in worker1.cmd_lines), worker1.cmd_lines)
                    else:
                        self.assertEqual(status, 200, parsed)
                        self.assertEqual(headers.get("X-Arcane-Replica"), "1", "prefix affinity did not reassign")
                        self.assertTrue(calls1, "destination replica never ran the non-strict request")
                        self.assertTrue(all(s is None for s in calls1), f"sampling not cleared: {calls1}")
                        self.assertIn(expected_warn, headers.get("X-Arcane-Warning", ""))
                        self.assertTrue(any(l.startswith("F ") for l in worker1.cmd_lines), worker1.cmd_lines)
                        self.assertFalse(any(l.startswith("S ") for l in worker1.cmd_lines), worker1.cmd_lines)
                    self.assertEqual(replica1.in_flight, 0)

        # Non-strict keeps earlier warning headers from initial-replica validation too.
        worker1 = MuseWidePipe(slots=2, wide_sampling=False)
        worker0 = MuseWidePipe(slots=2, wide_sampling=False)
        worker0.supports_sampling = True
        replica0 = server.ReplicaWorker(0, "0", worker0, None)
        replica1 = server.ReplicaWorker(1, "1", worker1, None)
        pool = server.ReplicaPool([replica0, replica1])
        pool.remember_prompt(replica1, prompt_ids)
        handler_cls = server.make_http_handler(
            pool, TinyTokenizer(), "test", "fixture", ["0", "1"], 0,
            strict_params=False, tool_dialect="off", chat_template="")
        payload = {**base_payload, "presence_penalty": 0.5}
        req = handler_cls.__new__(handler_cls)
        body = json.dumps(payload).encode("utf-8")
        req.path = "/v1/completions"
        req.rfile, req.wfile = io.BytesIO(body), io.BytesIO()
        req.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
        req.send_response, req.send_header, req.end_headers = Mock(), Mock(), Mock()
        with contextlib.redirect_stderr(io.StringIO()):
            req.do_POST()
        headers = {c.args[0]: c.args[1] for c in req.send_header.call_args_list}
        self.assertEqual(req.send_response.call_args.args[0], 200)
        warning = headers.get("X-Arcane-Warning", "")
        self.assertIn("unsupported sampling parameters: presence_penalty", warning)
        self.assertIn("sampling=0", warning)


if __name__ == "__main__":
    unittest.main()
