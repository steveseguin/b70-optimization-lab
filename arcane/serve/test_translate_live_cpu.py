"""Wave-P2C CPU-only tests for EngineWorker FK, fork fan-out scheduler barrier and /v1/translate/live.

Pure stdlib unittest: zero GPU, zero native builds, zero time.sleep polling.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import http.client
import json
import queue
import socket
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import residency as res
    from . import universal_server as server
else:
    import residency as res
    import universal_server as server


class ForkWireWorker(server.EngineWorker):
    """Real EngineWorker handshake + fork_slot_kv wire over an in-memory pipe."""

    def __init__(self, *, slots=8, ctx=8192, fork_kv=True, reply=None):
        caps = ["g2=1", "sampling=0", "wide_mask=1", "slot_chunk=1"]
        if fork_kv:
            caps.append("fork_kv=1")
        self._cap_line = ("@@CAP " + " ".join(caps) + "\n").encode("ascii")
        self._ready_line = (
            f"@@READY arch=gemma4 ctx={ctx} eos=2 eot=106 tp=1 slots={slots} mtp=0 spec=off\n"
        ).encode("ascii")
        self.fk_writes = []
        self._fk_reply = reply if reply is not None else b"@@FKOK 1 8 0.75\n"
        with patch.object(server.subprocess, "Popen"):
            super().__init__("fake", None, 0, "0", "fake.gguf", ctx, "f16", mtp=0, slots=slots)

    def _readline_bytes(self):
        if self._cap_line is not None:
            line, self._cap_line = self._cap_line, None
            return line
        if self._ready_line is not None:
            line, self._ready_line = self._ready_line, None
            return line
        return super()._readline_bytes()

    def _write_all(self, data):
        if data.startswith(b"FK "):
            self.fk_writes.append(data)
            reply = self._fk_reply() if callable(self._fk_reply) else self._fk_reply
            self._rx_buf.extend(reply)


class ByteTok:
    """Byte-level tokenizer: token IDs 0..255 map to their raw UTF-8 byte."""

    def __init__(self):
        self.piece_json_bytes = None
        self.encode_many_calls = []

    def encode(self, text, parse_special=True, worker=None):
        return list(text.encode("utf-8"))

    def encode_many(self, items, worker=None):
        self.encode_many_calls.append(list(items))
        return [self.encode(t, parse_special=ps, worker=worker) for t, ps in items]

    def piece_bytes(self, tid):
        return bytes([tid]) if 0 <= tid <= 255 else b""


class ScriptedWideWorker:
    """Deterministic wide worker recording WC / FK / WN calls and answering WN from scripts."""

    def __init__(self, slots=8, ctx=8192, fork_kv=True, wide_sampling=False):
        self.slots = slots
        self.ctx = ctx
        self.arch = "gemma4"
        self.card_spec = "0"
        self.eos_id = 2
        self.eot_id = 106
        self.wide_mtp = False
        self.supports_fork_kv = fork_kv
        self.supports_sampling = False
        self.supports_wide_sampling = wide_sampling
        self._sampling_active = False
        self._json_active = False
        self.ready = True
        self.broken = False
        self.capabilities = {
            "wide_mask": "1",
            "slot_chunk": "1",
            "fork_kv": "1" if fork_kv else "0",
        }
        if wide_sampling:
            self.capabilities["wide_sampling"] = "1"
        self.lock = threading.Lock()
        self.reset_calls = 0
        self.op_log = []
        self.ws_calls = []
        self.wc_calls = []
        self.fk_calls = []
        self.wn_calls = []
        self.wn_responder = None  # callable(entries) -> list[int]
        self.on_wc = None         # callable(slot, pos0, tokens, need)
        self.on_fk = None         # callable(src, n_pos, dst)
        self.seen_wc = False
        # Barrier-test gates for pre-existing normal wide work:
        self.normal_wn_gate = None
        self.normal_wn_entered = threading.Event()

    def wide_chunk_step(self, slot, pos0, tokens, need, future_tokens=0):
        self.op_log.append("wc")
        self.seen_wc = True
        self.wc_calls.append((slot, pos0, list(tokens), need))
        if self.on_wc is not None:
            self.on_wc(slot, pos0, list(tokens), need)
        return -1

    def fork_slot_kv(self, src_slot, n_pos, dst_slots):
        self.op_log.append("fk")
        self.fk_calls.append((src_slot, n_pos, list(dst_slots)))
        if self.on_fk is not None:
            self.on_fk(src_slot, n_pos, list(dst_slots))
        return 0.5

    def wide_step_masked(self, entries):
        self.op_log.append("wn")
        entries = list(entries)
        self.wn_calls.append(entries)
        if not self.seen_wc and self.normal_wn_gate is not None:
            self.normal_wn_entered.set()
            self.normal_wn_gate.wait(timeout=5.0)
            return [2 if e[3] else -1 for e in entries]
        if self.wn_responder is not None:
            return self.wn_responder(entries)
        return [2 if e[3] else -1 for e in entries]

    def wide_step(self, rows):
        return [2 for _ in rows]

    def wide_set_sampling(self, slot, sampling):
        self.ws_calls.append((slot, sampling))

    def reset(self):
        self.op_log.append("reset")
        self.reset_calls += 1
        self._sampling_active = False
        self._json_active = False

    def generate_with_reason(self, *args, **kwargs):
        raise AssertionError("unexpected F/G generate_with_reason on fork worker")


def per_slot_scripts(scripts):
    """Build a WN responder that pops need=1 tokens from each slot's script (-1 for need=0)."""
    remaining = {slot: list(toks) for slot, toks in scripts.items()}

    def respond(entries):
        out = []
        for slot, _pos, _tok, need in entries:
            if not need:
                out.append(-1)
                continue
            toks = remaining.get(slot) or []
            out.append(toks.pop(0) if toks else 2)
        return out

    return respond, remaining


def drain_job(job, timeout=5.0):
    events = []
    while True:
        item = job.out_queue.get(timeout=timeout)
        if item is None:
            break
        events.append(item)
    assert job.done.wait(timeout=timeout), "job.done must be set once terminal sentinel is queued"
    return events


def collect_job(sched, job, timeout=5.0):
    sched.submit_fork_fanout(job)
    return drain_job(job, timeout=timeout)


def group_by_lang(events):
    out = {}
    for ev in events:
        if ev.get("error") is not None or ev.get("lang") is None:
            continue
        lang = ev["lang"]
        entry = out.setdefault(lang, {"text": "", "finish": None, "deltas_after_done": 0})
        if entry["finish"] is not None:
            entry["deltas_after_done"] += 1
        entry["text"] += ev.get("delta") or ""
        if ev.get("done"):
            entry["finish"] = ev.get("finish_reason")
    return out


class ForkSlotKvWireTest(unittest.TestCase):
    def test_capability_flag_and_valid_wire_command(self):
        worker = ForkWireWorker(slots=8, fork_kv=True, reply=b"@@FKOK 2 12 1.25\n")
        self.assertIs(worker.supports_fork_kv, True)
        self.assertIn("fork_kv", server._OPTIONAL_BOOLEAN_CAPABILITIES)
        self.assertEqual(server._health_capabilities(worker.capabilities)["fork_kv"], True)

        ms = worker.fork_slot_kv(0, 12, [1, 3])
        self.assertEqual(ms, 1.25)
        self.assertIsInstance(ms, float)
        self.assertEqual(worker.fk_writes[-1], b"FK 0 12 1,3\n")

        legacy = ForkWireWorker(slots=8, fork_kv=False)
        self.assertIs(legacy.supports_fork_kv, False)
        self.assertNotIn("fork_kv", server._health_capabilities(legacy.capabilities))

    def test_invalid_arguments_rejected_without_pipe_io(self):
        worker = ForkWireWorker(slots=8, fork_kv=True)
        bad_calls = [
            (-1, 5, [1]),                # src_slot < 0
            (True, 5, [1]),              # bool src_slot
            (0, 0, [1]),                 # n_pos == 0
            (0, -3, [1]),                # n_pos < 0
            (0, 5, []),                  # empty dst
            (0, 5, list(range(1, 18))),  # 17 destinations (> 16)
            (1, 5, [1]),                 # dst == src_slot
            (0, 5, [1, 1]),              # duplicate dst
            (0, 5, [-1]),                # negative dst
            (0, 5, "1"),                 # non-list dst
            (8, 5, [1]),                 # src_slot >= slots
            (0, 5, [8]),                 # dst >= slots
            (0, 8193, [1]),              # n_pos > ctx
        ]
        for src, n_pos, dst in bad_calls:
            with self.subTest(src=src, n_pos=n_pos, dst=dst):
                with self.assertRaises(ValueError):
                    worker.fork_slot_kv(src, n_pos, dst)
        self.assertEqual(worker.fk_writes, [])

    def test_malformed_and_error_replies_raise_runtime_error(self):
        worker = ForkWireWorker(slots=8, fork_kv=True)
        bad_replies = [
            b"@@FKOK 2 10\n",               # missing ms field
            b"@@FKOK 3 10 1.0\n",           # wrong n_dst
            b"@@FKOK 2 11 1.0\n",           # wrong n_pos
            b"@@FKOK 2 10 -0.1\n",          # negative ms
            b"@@FKOK 2 10 nan\n",           # NaN ms
            b"@@FKOK 2 10 inf\n",           # inf ms
            b"@@FKOK 2 10 abc\n",           # non-numeric ms
            b"@@SOMETHING 2 10 1.0\n",      # wrong tag
            b"@@ERR fork_failed engine error\n",
            b"@@ERR bad_request invalid dst slots\n",
        ]
        for raw in bad_replies + [
            b"@@FKOK +2 10 1.0\n", b"@@FKOK 2_0 10 1.0\n", b"@@FKOK 2 +10 1.0\n",
        ]:
            with self.subTest(reply=raw):
                worker._fk_reply = raw
                with self.assertRaises(RuntimeError):
                    worker.fork_slot_kv(0, 10, [1, 2])


class ForkFanoutSchedulerTest(unittest.TestCase):
    def make_scheduler(self, worker):
        with patch.dict("os.environ", {"B70_WIDE_PACK_SLOTS": "0", "B70_WIDE_BURST_COALESCE_MS": "0"}):
            sched = server.ContinuousBatchScheduler(worker)
        self.addCleanup(sched.close)
        return sched

    def make_job(self, langs, prefix_ids, suffixes, **kw):
        return server._ForkFanoutJob(
            prefix_ids=list(prefix_ids),
            suffix_ids=[list(s) for s in suffixes],
            langs=list(langs),
            max_tokens=kw.get("max_tokens", 32),
            stop_ids=set(kw.get("stop_ids", {2})),
            stop_strings=list(kw.get("stop_strings", [])),
            piece_bytes=kw.get("piece_bytes", ByteTok().piece_bytes),
            cancel_event=kw.get("cancel_event", threading.Event()),
            max_ctx=kw.get("max_ctx", 0),
        )

    def test_barrier_drains_active_slot_before_wc_fk_wn(self):
        worker = ScriptedWideWorker(slots=4)
        sched = self.make_scheduler(worker)
        worker.normal_wn_gate = threading.Event()

        normal_req = sched.submit([42], 5, [2])
        self.assertTrue(worker.normal_wn_entered.wait(timeout=5.0), "normal request never reached WN")
        self.assertGreaterEqual(len(sched._active), 1)

        active_at_first_wc = []
        worker.on_wc = lambda *a: active_at_first_wc.append(len(sched._active))

        job = self.make_job(["fr", "de"], [10, 11, 12], [[50], [60]])
        sched.submit_fork_fanout(job)

        # While the normal request is still mid-step, fan-out must not have touched WC/FK/WN.
        self.assertEqual(worker.wc_calls, [])
        self.assertEqual(worker.fk_calls, [])
        self.assertEqual(len(worker.wn_calls), 1)  # only the blocked normal WN tick

        worker.normal_wn_gate.set()
        events = []
        while True:
            item = job.out_queue.get(timeout=5.0)
            if item is None:
                break
            events.append(item)

        self.assertEqual(active_at_first_wc[0], 0, "fan-out WC ran before _active drained")
        # Normal request completed before fan-out's first WC (its slot released first).
        deadline_item = normal_req.out_queue.get(timeout=5.0)
        self.assertEqual(deadline_item[0], "done")
        self.assertEqual(worker.fk_calls, [(0, 3, [1])])
        self.assertTrue(events)


    def test_prefix_wc_chunking_is_at_most_256_tokens_need0(self):
        worker = ScriptedWideWorker(slots=4)
        sched = self.make_scheduler(worker)
        prefix = list(range(500, 500 + 600))  # 600 tokens -> 256 + 256 + 88
        job = self.make_job(["fr", "de"], prefix, [[10, 11], [20]])  # multi-token suffix so need=0 observable
        events = collect_job(sched, job)

        self.assertEqual(len(worker.wc_calls), 3)
        self.assertEqual([c[1] for c in worker.wc_calls], [0, 256, 512])
        self.assertEqual([len(c[2]) for c in worker.wc_calls], [256, 256, 88])
        self.assertTrue(all(len(c[2]) <= 256 and not c[3] and c[0] == 0 for c in worker.wc_calls))
        flat = [t for c in worker.wc_calls for t in c[2]]
        self.assertEqual(flat, prefix)
        # Prefix fed only once even for 2 languages; FK happened after all 3 WC slices.
        self.assertEqual(worker.fk_calls, [(0, 600, [1])])
        self.assertEqual(len(group_by_lang(events)), 2)

    def test_fk_multi_batch_slicing_above_17_langs(self):
        worker = ScriptedWideWorker(slots=32)
        sched = self.make_scheduler(worker)
        langs = [f"L{i}" for i in range(18)]
        suffixes = [[100 + i] for i in range(18)]
        job = self.make_job(langs, list(range(1, 21)), suffixes)
        collect_job(sched, job)
        self.assertEqual(worker.fk_calls, [(0, 20, list(range(1, 17))), (0, 20, [17])])

        # Also verify N == 1 skips FK entirely.
        worker2 = ScriptedWideWorker(slots=32)
        sched2 = self.make_scheduler(worker2)
        collect_job(sched2, self.make_job(["L0"], [1, 2], [[50]]))
        self.assertEqual(worker2.fk_calls, [])

    def test_lockstep_wn_suffix_feed_and_decode_unequal_lengths(self):
        worker = ScriptedWideWorker(slots=4)
        sched = self.make_scheduler(worker)
        # Slot 0 suffix len 3, slot 1 suffix len 1, slot 2 suffix len 2. Prefix len 2.
        # Tick 1: s0 pos2 suf[0] need0, s1 pos2 suf[0] need1 -> emits 900, s2 pos2 suf[0] need0
        # Tick 2: s0 pos3 suf[1] need0, s1 pos3 pending 900 need1 -> emits 901 (decode!), s2 pos3 suf[1] need1 -> emits 902
        # Tick 3: s0 pos4 suf[2] need1 -> emits 77, s1 pos4 pending 901 -> EOS(2), s2 pos4 pending 902 -> EOS(2)
        # Tick 4: only s0 alive: pos5 pending 77 -> EOS(2)
        tick_replies = iter([
            [-1, 900, -1],
            [-1, 901, 902],
            [77, 2, 2],
            [2],
        ])
        worker.wn_responder = lambda entries: next(tick_replies)
        job = self.make_job(["fr", "de", "es"], [10, 11], [[101, 102, 103], [201], [301, 302]])
        events = collect_job(sched, job)

        self.assertEqual(len(worker.wn_calls), 4)
        self.assertEqual(worker.wn_calls[0], [(0, 2, 101, 0), (1, 2, 201, 1), (2, 2, 301, 0)])
        self.assertEqual(worker.wn_calls[1], [(0, 3, 102, 0), (1, 3, 900, 1), (2, 3, 302, 1)])
        self.assertEqual(worker.wn_calls[2], [(0, 4, 103, 1), (1, 4, 901, 1), (2, 4, 902, 1)])
        self.assertEqual(worker.wn_calls[3], [(0, 5, 77, 1)])

        grouped = group_by_lang(events)
        self.assertEqual(grouped["de"]["finish"], "stop")
        self.assertEqual(grouped["es"]["finish"], "stop")
        self.assertEqual(grouped["fr"]["finish"], "stop")
        self.assertEqual(grouped["fr"]["text"], chr(77))

    def test_lockstep_emits_expected_ascii_text_and_transitions_cleanly(self):
        worker = ScriptedWideWorker(slots=2)
        sched = self.make_scheduler(worker)
        # Use ASCII token IDs so piece_bytes produces readable text.
        # s0 suffix [11, 12] (2 tokens), s1 suffix [21] (1 token)
        # Tick1: s0 (0,2,11,0) -> -1; s1 (1,2,21,1) -> 65 ('A' after de suffix)
        # Tick2: s0 (0,3,12,1) -> 66 ('B' after fr suffix); s1 (1,3,65,1) -> 67 ('C' decode)
        # Tick3: s0 (0,4,66,1) -> 2 (EOS); s1 (1,4,67,1) -> 2 (EOS)
        replies = iter([
            [-1, 65],
            [66, 67],
            [2, 2],
        ])
        worker.wn_responder = lambda entries: next(replies)
        job = self.make_job(["fr", "de"], [5, 6], [[11, 12], [21]])
        events = collect_job(sched, job)

        self.assertEqual(worker.wn_calls[0], [(0, 2, 11, 0), (1, 2, 21, 1)])
        self.assertEqual(worker.wn_calls[1], [(0, 3, 12, 1), (1, 3, 65, 1)])
        self.assertEqual(worker.wn_calls[2], [(0, 4, 66, 1), (1, 4, 67, 1)])
        grouped = group_by_lang(events)
        self.assertEqual(grouped["fr"]["text"], "B")
        self.assertEqual(grouped["fr"]["finish"], "stop")
        self.assertEqual(grouped["de"]["text"], "AC")
        self.assertEqual(grouped["de"]["finish"], "stop")
        self.assertTrue(all(g["deltas_after_done"] == 0 for g in grouped.values()))
        self.assertEqual(job.total_gen, 3)

    def test_per_slot_eos_stop_strings_max_tokens_and_utf8(self):
        worker = ScriptedWideWorker(slots=4)
        sched = self.make_scheduler(worker)
        # Slot 0: UTF-8 "é" C3 A9 (2 tokens) then EOS(2) before max_tokens=3
        # Slot 1: "Hello" (65->b"Hello", 66->b"ST" partial stop held, 67->b"OP trailing" completes STOP)
        # Slot 2: max_tokens=3 via repeated 'x' (120)
        # Slot 3: immediate EOS(2)
        piece_map = {65: b"Hello", 66: b"ST", 67: b"OP trailing", 120: b"x", 2: b""}
        for b in (0xC3, 0xA9):
            piece_map[b] = bytes([b])

        scripts = {
            0: [0xC3, 0xA9, 2],
            1: [65, 66, 67, 65],
            2: [120, 120, 120, 120],
            3: [2],
        }
        responder, _ = per_slot_scripts(scripts)
        worker.wn_responder = responder
        job = self.make_job(
            ["utf8", "stopstr", "maxtok", "eos"], [9, 9],
            [[50], [50], [50], [50]],
            max_tokens=3, stop_ids={2}, stop_strings=["STOP"],
            piece_bytes=lambda tid: piece_map.get(tid, b""),
        )
        events = collect_job(sched, job)
        grouped = group_by_lang(events)
        self.assertEqual(grouped["utf8"], {"text": "é", "finish": "stop", "deltas_after_done": 0})
        self.assertEqual(grouped["stopstr"], {"text": "Hello", "finish": "stop", "deltas_after_done": 0})
        self.assertEqual(grouped["maxtok"], {"text": "xxx", "finish": "length", "deltas_after_done": 0})
        self.assertEqual(grouped["eos"], {"text": "", "finish": "stop", "deltas_after_done": 0})

    def test_ctx_limit_finishes_with_length(self):
        worker = ScriptedWideWorker(slots=2, ctx=10)
        sched = self.make_scheduler(worker)
        # Prefix 5 + suffix 1 = 6 prompt tokens; _generation_room(ctx=7, prompt=6) = 1 output token.
        worker.wn_responder = lambda entries: [65 if e[3] else -1 for e in entries]
        job = self.make_job(["fr"], [1, 2, 3, 4, 5], [[50]], max_tokens=100, max_ctx=7)
        events = collect_job(sched, job)
        grouped = group_by_lang(events)
        self.assertEqual(grouped["fr"]["finish"], "length")
        self.assertEqual(grouped["fr"]["text"], "A")
        self.assertEqual(job.total_gen, 1)

    def test_cancel_mid_stream_stops_before_next_wn_without_recovery(self):
        worker = ScriptedWideWorker(slots=4)
        sched = self.make_scheduler(worker)
        cancel_ev = threading.Event()

        def respond(entries):
            cancel_ev.set()  # cancel arrives while first WN tick is in flight
            return [65 if e[3] else -1 for e in entries]

        worker.wn_responder = respond
        job = self.make_job(["fr", "de", "es"], [1, 2, 3], [[10], [20], [30]], cancel_event=cancel_ev)
        events = collect_job(sched, job)

        self.assertTrue(job.cancelled)
        self.assertEqual(len(worker.wn_calls), 1, "cancel must stop fan-out before next WN tick")
        self.assertEqual(worker.reset_calls, 0, "clean cancel must not trigger worker recovery")
        grouped = group_by_lang(events)
        self.assertEqual(grouped, {}, "tokens from a cancelled WN step must not be consumed")

    def test_exception_mid_fanout_recovers_worker_and_reports_error(self):
        worker = ScriptedWideWorker(slots=4, wide_sampling=True)
        sched = self.make_scheduler(worker)
        sched.slot_last_ws[0] = b"S temp=0.7\n"

        def boom(entries):
            raise RuntimeError("synthetic WN failure")

        worker.wn_responder = boom
        job = self.make_job(["fr", "de"], [1, 2, 3], [[10], [20]])
        events = collect_job(sched, job)

        self.assertEqual(worker.reset_calls, 1, "fan-out exception must call _recover_worker -> worker.reset()")
        self.assertEqual(sched.recovery_resets, 1)
        self.assertEqual(sched.slot_last_ws, {}, "slot_last_ws mirror must be cleared")
        errors = [e for e in events if e.get("error") is not None]
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0]["error"], RuntimeError)
        self.assertIn("synthetic WN failure", str(errors[0]["error"]))

    def test_partial_stop_prefix_flushed_before_eos(self):
        worker = ScriptedWideWorker(slots=2)
        sched = self.make_scheduler(worker)
        worker.wn_responder, _ = per_slot_scripts({0: [66, 2]})
        job = self.make_job(
            ["fr"], [9], [[50]], stop_strings=["STOP"], stop_ids={2},
            piece_bytes=lambda tid: {66: b"ST"}.get(tid, b""),
        )
        events = collect_job(sched, job)
        self.assertEqual(group_by_lang(events)["fr"], {"text": "ST", "finish": "stop", "deltas_after_done": 0})
        self.assertEqual(len(worker.wn_calls), 2)

    def test_ctx_uses_min_of_job_and_worker_context(self):
        worker = ScriptedWideWorker(slots=2, ctx=8)
        sched = self.make_scheduler(worker)
        worker.wn_responder = lambda entries: [65 if e[3] else -1 for e in entries]
        job = self.make_job(["fr"], [1, 2, 3, 4, 5], [[50]], max_tokens=100, max_ctx=20)
        grouped = group_by_lang(collect_job(sched, job))
        self.assertEqual(grouped["fr"], {"text": "AA", "finish": "length", "deltas_after_done": 0})

    def test_stale_engine_json_and_sampling_reset_before_fanout(self):
        worker = ScriptedWideWorker(slots=4, wide_sampling=True)
        sched = self.make_scheduler(worker)
        worker._json_active = True
        worker._sampling_active = True
        sched.slot_last_ws[1] = b"S temp=0.7 top_p=1 top_k=0 min_p=0 rep=1 rep_n=64 seed=1\n"
        seen_flags_at_wc = []
        worker.on_wc = lambda *a: seen_flags_at_wc.append(
            (worker._json_active, worker._sampling_active, dict(sched.slot_last_ws)))

        events = collect_job(sched, self.make_job(["fr", "de"], [1, 2], [[50], [60]]))
        self.assertFalse(any(e.get("error") is not None for e in events), events)
        self.assertIn("reset", worker.op_log[:worker.op_log.index("wc")])
        self.assertEqual(seen_flags_at_wc[0], (False, False, {}))
        self.assertEqual(sched.slot_last_ws, {})

        # Per-slot WS mirror also resets without an engine-wide S/J flag.
        worker.ws_calls.clear()
        worker.wc_calls.clear()
        sched.slot_last_ws[1] = b"S temp=0.7 top_p=1 top_k=0 min_p=0 rep=1 rep_n=64 seed=1\n"
        collect_job(sched, self.make_job(["fr", "de"], [1, 2], [[50], [60]]))
        self.assertIn((1, None), worker.ws_calls)
        self.assertEqual(sched.slot_last_ws, {})

    def test_running_fanout_stops_on_scheduler_shutdown(self):
        worker = ScriptedWideWorker(slots=4)
        sched = self.make_scheduler(worker)
        closers = []

        def respond(entries):
            if not closers:
                closer = threading.Thread(target=sched.close, daemon=True)
                closers.append(closer)
                closer.start()
            # Deterministically observe _stopped before releasing this WN reply.
            with sched._cond:
                for _ in range(500):
                    if sched._stopped:
                        break
                    sched._cond.wait(timeout=0.01)
            assert sched._stopped
            return [65 if e[3] else -1 for e in entries]

        worker.wn_responder = respond
        job = self.make_job(["fr", "de"], [1, 2, 3], [[10], [20]])
        events = collect_job(sched, job, timeout=5.0)
        self.assertTrue(closers)
        closers[0].join(timeout=3.0)
        self.assertFalse(closers[0].is_alive(), "scheduler.close() must join an active fan-out promptly")
        self.assertTrue(job.cancelled)
        self.assertEqual(len(worker.wn_calls), 1)
        grouped = group_by_lang(events)
        self.assertEqual(grouped, {}, "tokens from a shutdown-interrupted WN step must not be consumed")

    def test_fork_jobs_do_not_starve_waiting_normal_requests(self):
        worker = ScriptedWideWorker(slots=4)
        worker.capabilities["slot_chunk"] = "0"
        worker.capabilities["wide_mask"] = "0"
        order = []
        first_wc_entered = threading.Event()
        release_first = threading.Event()
        wc_calls = [0]

        def on_wc(slot, pos0, tokens, need):
            wc_calls[0] += 1
            if wc_calls[0] == 1:
                order.append("fork1_wc")
                first_wc_entered.set()
                release_first.wait(timeout=5.0)
            else:
                order.append("fork2_wc")

        def normal_w(rows):
            order.append("normal_w")
            return [2 if row[1] == 1 else -1 for row in rows]

        worker.on_wc = on_wc
        worker.wide_step = normal_w
        sched = self.make_scheduler(worker)
        fork1 = self.make_job(["f1"], [1, 2], [[50]])
        fork2 = self.make_job(["f2"], [7, 8], [[60]])
        sched.submit_fork_fanout(fork1)
        self.assertTrue(first_wc_entered.wait(timeout=5.0))
        normal = sched.submit([42, 43], 5, [2])
        sched.submit_fork_fanout(fork2)
        release_first.set()

        normal_kinds = []
        while True:
            kind, _ = normal.out_queue.get(timeout=5.0)
            normal_kinds.append(kind)
            if kind in ("done", "err"):
                break
        drain_job(fork1)
        drain_job(fork2)
        self.assertIn("done", normal_kinds)
        self.assertNotIn("err", normal_kinds)
        self.assertIn("normal_w", order)
        self.assertLess(order.index("normal_w"), order.index("fork2_wc"), order)

    def test_malformed_short_reply_and_throwing_queue_still_set_done(self):
        worker = ScriptedWideWorker(slots=4)
        sched = self.make_scheduler(worker)
        malformed = self.make_job(["fr"], [1], [[2]])  # mismatch below via attribute
        malformed.suffix_ids = [[2], [3]]
        malformed.langs = ["only-one"]
        events = collect_job(sched, malformed)
        self.assertTrue(any(isinstance(e.get("error"), ValueError) for e in events))
        self.assertTrue(sched._thread.is_alive())

        worker.wn_responder = lambda entries: []
        short_events = collect_job(sched, self.make_job(["fr", "de"], [1], [[10], [20]]))
        self.assertTrue(any(isinstance(e.get("error"), RuntimeError) for e in short_events))
        self.assertTrue(sched._thread.is_alive())
        worker.wn_responder = None

        class ThrowingQueue:
            def put(self, item):
                raise RuntimeError("queue is closed")

        bad_queue_job = self.make_job(["fr"], [1], [[10]])
        bad_queue_job.out_queue = ThrowingQueue()
        sched.submit_fork_fanout(bad_queue_job)
        self.assertTrue(bad_queue_job.done.wait(timeout=5.0))
        self.assertTrue(sched._thread.is_alive())

    def test_cancelled_fanout_preserves_unreset_slot_last_ws_entries(self):
        worker = ScriptedWideWorker(slots=4, wide_sampling=True)
        sched = self.make_scheduler(worker)
        mirror = {0: b"S temp=0.6\n", 1: b"S temp=0.7\n", 2: b"S temp=0.8\n"}
        sched.slot_last_ws.update(mirror)
        cancel_ev = threading.Event()
        orig_ws = worker.wide_set_sampling

        def ws(slot, sampling):
            orig_ws(slot, sampling)
            if slot == 0:
                cancel_ev.set()

        worker.wide_set_sampling = ws
        job = self.make_job(["fr", "de", "es"], [9, 9], [[50], [60], [70]], cancel_event=cancel_ev)
        events = collect_job(sched, job)

        self.assertTrue(job.cancelled)
        self.assertEqual(worker.ws_calls, [(0, None)])
        self.assertEqual(sched.slot_last_ws, {1: mirror[1], 2: mirror[2]})
        self.assertEqual(worker.wc_calls, [])
        self.assertEqual(events, [])

    def test_worker_cancelled_error_marks_job_cancelled_without_recovery(self):
        worker = ScriptedWideWorker(slots=4, wide_sampling=True)
        sched = self.make_scheduler(worker)
        sched.slot_last_ws[3] = b"S temp=0.9\n"

        def raise_cancel(entries):
            raise concurrent.futures.CancelledError()

        worker.wn_responder = raise_cancel
        job = self.make_job(["fr", "de"], [1, 2], [[50], [60]])
        events = collect_job(sched, job)
        self.assertTrue(job.cancelled)
        self.assertEqual(worker.reset_calls, 0)
        self.assertEqual(events, [])

    def test_not_ready_worker_refuses_wide_fanout_commands(self):
        worker = ScriptedWideWorker(slots=4, wide_sampling=True)
        worker.ready = False
        sched = self.make_scheduler(worker)
        sched.slot_last_ws[0] = b"S temp=0.7\n"
        job = self.make_job(["fr"], [1, 2], [[50]])
        events = collect_job(sched, job)
        self.assertEqual(worker.reset_calls, 0)
        self.assertEqual(worker.ws_calls, [])
        self.assertEqual(worker.wc_calls, [])
        self.assertEqual(worker.fk_calls, [])
        self.assertEqual(worker.wn_calls, [])
        self.assertEqual(sched.slot_last_ws, {0: b"S temp=0.7\n"})
        self.assertTrue(any(isinstance(e.get("error"), server.WorkerUnavailable) for e in events))

    def test_broken_worker_and_pre_command_context_error_preserve_worker_and_ws(self):
        worker = ScriptedWideWorker(slots=4, wide_sampling=True)
        worker.broken = True
        sched = self.make_scheduler(worker)
        mirror = {0: b"S temp=0.6\n", 1: b"S temp=0.8\n"}
        sched.slot_last_ws.update(mirror)
        events = collect_job(sched, self.make_job(["fr", "de"], [1, 2], [[50], [60]]))
        self.assertEqual(worker.reset_calls, 0)
        self.assertEqual(worker.ws_calls, [])
        self.assertEqual(worker.wc_calls, [])
        self.assertEqual(worker.fk_calls, [])
        self.assertEqual(worker.wn_calls, [])
        self.assertEqual(sched.slot_last_ws, mirror)
        self.assertTrue(any(isinstance(e.get("error"), server.WorkerUnavailable) for e in events))

        # Pre-command context-length refusal on a healthy worker must also leave state alone.
        worker.broken = False
        worker.ctx = 6  # prefix 5 + suffix 1 reaches ctx before any WC/WS command
        events = collect_job(sched, self.make_job(["fr"], [1, 2, 3, 4, 5], [[50]]))
        self.assertEqual(worker.reset_calls, 0)
        self.assertEqual(sched.recovery_resets, 0)
        self.assertEqual(worker.ws_calls, [])
        self.assertEqual(worker.wc_calls, [])
        self.assertEqual(worker.fk_calls, [])
        self.assertEqual(worker.wn_calls, [])
        self.assertEqual(sched.slot_last_ws, mirror)
        self.assertTrue(any(isinstance(e.get("error"), server.ContextLengthExceeded) for e in events))

    def test_linked_cancel_non_owner_thread_does_not_poll_or_advance_next_poll(self):
        parent = server._StreamCancel(None)
        polls = []
        parent.poll_client = lambda: polls.append(threading.get_ident())
        linked = server._LinkedCancel(threading.Event(), parent)
        linked._next_poll = 0.0
        non_owner_next = []

        def non_owner_check():
            self.assertFalse(linked.is_set())
            non_owner_next.append(linked._next_poll)

        t = threading.Thread(target=non_owner_check)
        t.start()
        t.join(timeout=5.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(polls, [])
        self.assertEqual(non_owner_next, [0.0])
        self.assertEqual(linked._next_poll, 0.0)

        # The owner's first check must still poll immediately (not be throttled by non-owner).
        self.assertFalse(linked.is_set())
        self.assertEqual(polls, [threading.get_ident()])
        self.assertGreater(linked._next_poll, 0.0)
        owner_next = linked._next_poll

        t2 = threading.Thread(target=lambda: linked.is_set())
        t2.start()
        t2.join(timeout=5.0)
        self.assertEqual(linked._next_poll, owner_next)
        self.assertEqual(len(polls), 1)

    def test_fail_fork_job_locked_throwing_queues_still_set_done_for_all_queued_jobs(self):
        worker = ScriptedWideWorker(slots=4)
        worker.normal_wn_gate = threading.Event()
        sched = self.make_scheduler(worker)
        normal = sched.submit([42], 5, [2])
        self.assertTrue(worker.normal_wn_entered.wait(timeout=5.0))

        class ThrowingQueue:
            def put(self, item):
                raise RuntimeError("queue is closed")

        jobs = []
        for i in range(3):
            job = self.make_job([f"L{i}"], [1, 2], [[50]])
            job.out_queue = ThrowingQueue()
            jobs.append(job)
            sched.submit_fork_fanout(job)

        closer = threading.Thread(target=sched.close, daemon=True)
        closer.start()
        with sched._cond:
            for _ in range(500):
                if sched._stopped:
                    break
                sched._cond.wait(timeout=0.01)
        self.assertTrue(sched._stopped)
        worker.normal_wn_gate.set()
        closer.join(timeout=5.0)

        self.assertFalse(closer.is_alive())
        self.assertFalse(sched._thread.is_alive())
        self.assertTrue(all(j.done.is_set() for j in jobs))
        self.assertTrue(all(j.cancelled for j in jobs))
        while True:
            kind, _ = normal.out_queue.get(timeout=5.0)
            if kind in ("done", "err"):
                break

    def test_fork_fanout_wide_health_counters_exact_accounting(self):
        worker = ScriptedWideWorker(slots=4)
        sched = self.make_scheduler(worker)
        replica = server.ReplicaWorker(index=0, card_spec="0", engine=worker, scheduler=sched)
        pool = server.ReplicaPool([replica])

        # 2 prefix tokens, 1 suffix token per 2 targets, 2 generated non-EOS IDs per target.
        # Expected: 1 WC (2 pos), 1 FK (1 dest, NOT prefill), 2 WN (4 pos: 2 prefill + 2 decode).
        responder, _ = per_slot_scripts({0: [65, 66], 1: [67, 68]})
        worker.wn_responder = responder
        job = self.make_job(["fr", "de"], [10, 11], [[50], [60]], max_tokens=2, stop_ids={2})
        events = collect_job(sched, job)

        self.assertEqual(len(worker.wc_calls), 1)
        self.assertEqual(len(worker.fk_calls), 1)
        self.assertEqual(worker.fk_calls, [(0, 2, [1])])
        self.assertEqual(len(worker.wn_calls), 2)
        grouped = group_by_lang(events)
        self.assertEqual(grouped["fr"]["text"], "AB")
        self.assertEqual(grouped["de"]["text"], "CD")

        expected = {
            "wide_steps": 3,
            "wide_tokens": 6,
            "wide_prefill_positions": 4,
            "wide_decode_positions": 2,
            "wide_output_tokens": 4,
            "wide_chunk_steps": 1,
            "wide_chunk_tokens": 2,
            "max_batch_seen": 2,
            "max_wide_slot_id_seen": 1,
            "waiting_requests": 0,
        }
        st = sched.stats()
        hs = pool.health_summary()["replica_status"][0]
        for key, val in expected.items():
            self.assertEqual(st[key], val, f"stats[{key!r}]")
            self.assertEqual(hs[key], val, f"health_summary[{key!r}]")

        # Verify EOS stop token on decode counts its decode position but NOT wide_output_tokens.
        responder2, _ = per_slot_scripts({0: [65, 2], 1: [2]})
        worker.wn_responder = responder2
        collect_job(sched, self.make_job(["fr", "de"], [10, 11], [[50], [60]], max_tokens=4, stop_ids={2}))
        # Delta from second job: 1 WC (2 prefill), WN#1 (2 prefill, 1 non-EOS output on s0, EOS on s1),
        # WN#2 (1 decode on s0 -> EOS, 0 non-EOS outputs) -> +3 steps, +5 tokens, +4 prefill, +1 decode, +1 output.
        st2 = sched.stats()
        self.assertEqual(st2["wide_steps"], 6)
        self.assertEqual(st2["wide_tokens"], 11)
        self.assertEqual(st2["wide_prefill_positions"], 8)
        self.assertEqual(st2["wide_decode_positions"], 3)
        self.assertEqual(st2["wide_output_tokens"], 5)
        self.assertEqual(st2["wide_chunk_steps"], 2)
        self.assertEqual(st2["wide_chunk_tokens"], 4)

    def test_fork_fanout_counters_normal_failed_and_cancelled_semantics(self):
        # 1. Normal W/WC accounting remains unchanged (1 WC of 3 prefill pos + 1 WN of 1 decode pos).
        worker = ScriptedWideWorker(slots=4)
        sched = self.make_scheduler(worker)
        worker.wn_responder = lambda entries: [65 if e[3] else -1 for e in entries]
        normal = sched.submit([10, 11, 12], 2, [2])
        while True:
            kind, _ = normal.out_queue.get(timeout=5.0)
            if kind in ("done", "err"):
                break
        st_normal = sched.stats()
        self.assertEqual(st_normal["wide_steps"], 2)
        self.assertEqual(st_normal["wide_tokens"], 4)
        self.assertEqual(st_normal["wide_chunk_steps"], 1)
        self.assertEqual(st_normal["wide_chunk_tokens"], 3)
        self.assertEqual(st_normal["wide_prefill_positions"], 3)
        self.assertEqual(st_normal["wide_decode_positions"], 1)
        self.assertEqual(st_normal["wide_output_tokens"], 2)
        self.assertEqual(st_normal["max_batch_seen"], 1)
        self.assertEqual(st_normal["max_wide_slot_id_seen"], 0)

        # 2. Failed/unacknowledged WC does not increment any counter.
        w_fail_wc = ScriptedWideWorker(slots=4)
        s_fail_wc = self.make_scheduler(w_fail_wc)

        def boom_wc(*args):
            raise RuntimeError("synthetic WC failure")

        w_fail_wc.on_wc = boom_wc
        events = collect_job(s_fail_wc, self.make_job(["fr", "de"], [1, 2], [[50], [60]]))
        self.assertTrue(any(isinstance(e.get("error"), RuntimeError) for e in events))
        st_fail_wc = s_fail_wc.stats()
        self.assertEqual(st_fail_wc["wide_steps"], 0)
        self.assertEqual(st_fail_wc["wide_tokens"], 0)
        self.assertEqual(st_fail_wc["wide_prefill_positions"], 0)
        self.assertEqual(st_fail_wc["wide_output_tokens"], 0)
        self.assertEqual(st_fail_wc["wide_chunk_steps"], 0)
        self.assertEqual(st_fail_wc["wide_chunk_tokens"], 0)
        self.assertEqual(st_fail_wc["max_batch_seen"], 0)
        self.assertEqual(st_fail_wc["max_wide_slot_id_seen"], -1)

        # 3. Failed/unacknowledged WN (exception or short reply) does not increment WN counters.
        w_fail_wn = ScriptedWideWorker(slots=4)
        s_fail_wn = self.make_scheduler(w_fail_wn)

        def boom_wn(entries):
            raise RuntimeError("synthetic WN failure")

        w_fail_wn.wn_responder = boom_wn
        collect_job(s_fail_wn, self.make_job(["fr", "de"], [1, 2], [[50], [60]]))
        st_fail_wn = s_fail_wn.stats()
        # Only the acknowledged WC (2 tokens on slot 0) was counted.
        self.assertEqual(st_fail_wn["wide_steps"], 1)
        self.assertEqual(st_fail_wn["wide_tokens"], 2)
        self.assertEqual(st_fail_wn["wide_prefill_positions"], 2)
        self.assertEqual(st_fail_wn["wide_decode_positions"], 0)
        self.assertEqual(st_fail_wn["wide_output_tokens"], 0)
        self.assertEqual(st_fail_wn["wide_chunk_steps"], 1)
        self.assertEqual(st_fail_wn["wide_chunk_tokens"], 2)
        self.assertEqual(st_fail_wn["max_batch_seen"], 1)
        self.assertEqual(st_fail_wn["max_wide_slot_id_seen"], 0)

        w_fail_wn.wn_responder = lambda entries: []  # short/malformed reply
        collect_job(s_fail_wn, self.make_job(["fr", "de"], [1, 2], [[50], [60]]))
        st_short_wn = s_fail_wn.stats()
        self.assertEqual(st_short_wn["wide_steps"], 2)
        self.assertEqual(st_short_wn["wide_tokens"], 4)
        self.assertEqual(st_short_wn["wide_chunk_steps"], 2)
        self.assertEqual(st_short_wn["wide_chunk_tokens"], 4)

        # 4. Cancellation after acknowledged WN still counts the acked WN positions (and 0 delivered outputs).
        w_cancel = ScriptedWideWorker(slots=4)
        s_cancel = self.make_scheduler(w_cancel)
        cancel_ev = threading.Event()

        def cancel_after_wn(entries):
            cancel_ev.set()
            return [65 if e[3] else -1 for e in entries]

        w_cancel.wn_responder = cancel_after_wn
        job_c = self.make_job(["fr", "de"], [1, 2], [[50], [60]], cancel_event=cancel_ev)
        events_c = collect_job(s_cancel, job_c)
        self.assertTrue(job_c.cancelled)
        self.assertEqual(events_c, [])
        st_c = s_cancel.stats()
        self.assertEqual(st_c["wide_steps"], 2)               # 1 WC + 1 acked WN
        self.assertEqual(st_c["wide_tokens"], 4)              # 2 WC + 2 WN
        self.assertEqual(st_c["wide_prefill_positions"], 4)   # 2 WC + 2 WN suffix prefill
        self.assertEqual(st_c["wide_decode_positions"], 0)
        self.assertEqual(st_c["wide_output_tokens"], 0)       # cancelled before output delivery
        self.assertEqual(st_c["wide_chunk_steps"], 1)
        self.assertEqual(st_c["wide_chunk_tokens"], 2)
        self.assertEqual(st_c["max_batch_seen"], 2)
        self.assertEqual(st_c["max_wide_slot_id_seen"], 1)

    def test_fork_fanout_waiting_requests_counts_one_per_job_and_resets(self):
        # 1. Queued behind held active normal request -> waiting_requests += 1 (not N), then 0 after pop.
        worker = ScriptedWideWorker(slots=4)
        worker.normal_wn_gate = threading.Event()
        sched = self.make_scheduler(worker)
        replica = server.ReplicaWorker(index=0, card_spec="0", engine=worker, scheduler=sched)
        pool = server.ReplicaPool([replica])

        normal = sched.submit([42], 5, [2])
        self.assertTrue(worker.normal_wn_entered.wait(timeout=5.0))

        seen_at_wc = []
        worker.on_wc = lambda *a: seen_at_wc.append(sched.stats())

        job = self.make_job(["fr", "de", "es"], [1, 2], [[50], [60], [70]])
        sched.submit_fork_fanout(job)
        self.assertEqual(sched.stats()["waiting_requests"], 1)
        self.assertEqual(pool.health_summary()["replica_status"][0]["waiting_requests"], 1)
        self.assertEqual(sched.stats()["active_slots"], 1)

        worker.normal_wn_gate.set()
        drain_job(job)
        while True:
            kind, _ = normal.out_queue.get(timeout=5.0)
            if kind in ("done", "err"):
                break
        self.assertEqual(seen_at_wc[0]["waiting_requests"], 0)
        self.assertEqual(seen_at_wc[0]["active_slots"], 1)  # legacy active_count convention preserved
        self.assertEqual(sched.stats()["waiting_requests"], 0)

        # 2. Queued fork cancelled before pop -> waiting_requests returns to 0 and WC never runs.
        w2 = ScriptedWideWorker(slots=4)
        w2.normal_wn_gate = threading.Event()
        s2 = self.make_scheduler(w2)
        n2 = s2.submit([42], 5, [2])
        self.assertTrue(w2.normal_wn_entered.wait(timeout=5.0))
        cancel_ev = threading.Event()
        j2 = self.make_job(["fr", "de", "es"], [1, 2], [[50], [60], [70]], cancel_event=cancel_ev)
        s2.submit_fork_fanout(j2)
        self.assertEqual(s2.stats()["waiting_requests"], 1)
        cancel_ev.set()
        w2.normal_wn_gate.set()
        self.assertTrue(j2.done.wait(timeout=5.0))
        while True:
            kind, _ = n2.out_queue.get(timeout=5.0)
            if kind in ("done", "err"):
                break
        self.assertTrue(j2.cancelled)
        self.assertEqual(w2.wc_calls, [])
        self.assertEqual(s2.stats()["waiting_requests"], 0)

        # 3. Queued forks on scheduler shutdown -> waiting_requests returns to 0.
        w3 = ScriptedWideWorker(slots=4)
        w3.normal_wn_gate = threading.Event()
        s3 = self.make_scheduler(w3)
        n3 = s3.submit([42], 5, [2])
        self.assertTrue(w3.normal_wn_entered.wait(timeout=5.0))
        j3a = self.make_job(["fr", "de"], [1, 2], [[50], [60]])
        j3b = self.make_job(["es", "it", "pt"], [3, 4], [[50], [60], [70]])
        s3.submit_fork_fanout(j3a)
        s3.submit_fork_fanout(j3b)
        self.assertEqual(s3.stats()["waiting_requests"], 2)  # 1 per fork job, not 5
        closer = threading.Thread(target=s3.close, daemon=True)
        closer.start()
        with s3._cond:
            for _ in range(500):
                if s3._stopped:
                    break
                s3._cond.wait(timeout=0.01)
        w3.normal_wn_gate.set()
        closer.join(timeout=5.0)
        self.assertTrue(j3a.done.is_set() and j3b.done.is_set())
        self.assertTrue(j3a.cancelled and j3b.cancelled)
        self.assertEqual(s3.stats()["waiting_requests"], 0)
        self.assertEqual(s3.stats()["active_slots"], 0)
        while True:
            kind, _ = n3.out_queue.get(timeout=5.0)
            if kind in ("done", "err"):
                break


class FakeFanoutPool:
    """Minimal pool for ModelRegistry spawn_fn returning a scripted wide replica."""

    def __init__(self, worker, replica):
        self.worker = worker
        self.primary = replica
        self.replicas = [replica]
        self.released = []
        self.closed = False

    def acquire(self, *args, **kwargs):
        return self.primary

    def release(self, replica, gen_tokens=0):
        self.released.append((replica, gen_tokens))

    def all_retired(self):
        return False

    def close(self):
        self.closed = True
        sched = getattr(self.primary, "scheduler", None)
        if sched is not None:
            sched.close()


class FanoutReplica:
    def __init__(self, engine, scheduler=None):
        self.engine = engine
        self.scheduler = scheduler
        self.index = 0
        self.card_spec = "0"
        self.in_flight = 0
        self.fallback_calls = []
        self.fallback_script = b"fallback text"

    def generate_with_reason(self, prompt_ids, max_tokens, stop_ids, on_token, cancel_event=None, **kwargs):
        self.fallback_calls.append((list(prompt_ids), max_tokens, list(stop_ids)))
        n = 0
        for b in self.fallback_script:
            if cancel_event is not None and cancel_event.is_set():
                break
            on_token(b)
            n += 1
        return n, "stop"


class StudioTranslateFixture:
    """Real ModelRegistry + make_http_handler over scripted fanout/fallback workers."""

    def __init__(self, testcase, *, slots=4, fork_kv=True, with_scheduler=True,
                 strict_params=False, token="translate-test-token-123",
                 cors_origins=("https://studio.example",), allow_pna=True,
                 scheduler_setup=None, fallback_replica=False, max_in_flight=0,
                 real_replica=False, kind="llm"):
        self.worker = ScriptedWideWorker(slots=slots, fork_kv=fork_kv)
        self.scheduler = None
        if with_scheduler and (not fallback_replica or real_replica):
            with patch.dict("os.environ", {"B70_WIDE_PACK_SLOTS": "0", "B70_WIDE_BURST_COALESCE_MS": "0"}):
                self.scheduler = server.ContinuousBatchScheduler(self.worker)
            testcase.addCleanup(self.scheduler.close)
            if scheduler_setup is not None:
                scheduler_setup(self.worker, self.scheduler)
        if real_replica:
            self.replica = server.ReplicaWorker(0, "0", self.worker, self.scheduler)
        else:
            self.replica = FanoutReplica(self.worker, self.scheduler)
        self.tok = ByteTok()
        self.pool = FakeFanoutPool(self.worker, self.replica)

        spec = res.ModelSpec(
            id="translator-x", roles=(), kind=kind, model_path="/nonexistent/translator.gguf",
            card="0", ctx=8192, slots=slots, vram_est_mib=1000, host_ram_est_mib=256,
        )
        cfg = res.StudioConfig(
            version=1, host="127.0.0.1", port=0,
            auth=res.AuthConfig(token=token, exempt_paths=("/health", "/api/version")),
            cors=res.CorsConfig(origins=tuple(cors_origins), allow_private_network=allow_pna),
            budget=res.BudgetConfig(), lanes=res.LanePolicy(), models=(spec,),
        )

        def spawn(_spec):
            return {
                "pool": self.pool, "tok": self.tok, "chat_template": "",
                "active_dialect": "none", "active_framing": "",
                "measured_vram_mib": 1000, "tag_details": {}, "native_ctx_len": 8192,
            }

        self.reg = res.ModelRegistry(cfg, spawn, mem_available_mib_fn=lambda: 100_000)
        testcase.addCleanup(self.reg.close)
        self.httpd = None
        self.thread = None
        handler_cls = server.make_http_handler(
            self.reg, None, "native", "translator-x", ["0"], 0,
            strict_params=strict_params, tool_dialect="off", registry=self.reg,
            cors_config=cfg.cors, allow_private_network=allow_pna,
            auth_token=token, auth_exempt_paths=cfg.auth.exempt_paths,
            max_in_flight=max_in_flight,
        )
        self.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.thread = threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True)
        self.thread.start()

        def cleanup():
            self.httpd.shutdown()
            self.thread.join(timeout=3.0)
            self.httpd.server_close()

        testcase.addCleanup(cleanup)
        self.token = token

    @property
    def address(self):
        return self.httpd.server_address

    def request(self, body, *, headers=None, method="POST", path="/v1/translate/live", raw_body=None, auth=True):
        hdrs = dict(headers or {})
        payload = raw_body if raw_body is not None else json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
        if auth and self.token:
            hdrs.setdefault("Authorization", f"Bearer {self.token}")
        with contextlib.closing(http.client.HTTPConnection(*self.address, timeout=5.0)) as conn:
            conn.request(method, path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw


def parse_sse(raw):
    text = raw.decode("utf-8")
    events = []
    saw_done = False
    for block in text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data:"):
            continue
        payload = block[len("data:"):].strip()
        if payload == "[DONE]":
            saw_done = True
        else:
            events.append(json.loads(payload))
    return events, saw_done


def raw_exchange(address, wire, *, shutdown=False):
    with contextlib.closing(socket.create_connection(address, timeout=5.0)) as sock:
        sock.settimeout(5.0)
        sock.sendall(wire)
        if shutdown:
            sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            try:
                chunk = sock.recv(65536)
            except ConnectionResetError:
                break
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)


def translate_wire(payload: bytes, cl_values=("1",), extra_headers=(), omit_length=False):
    lines = [
        "POST /v1/translate/live HTTP/1.1",
        "Host: 127.0.0.1",
        "Content-Type: application/json",
        "Authorization: Bearer translate-test-token-123",
        "Connection: close",
    ]
    if not omit_length:
        lines.extend(f"Content-Length: {v}" for v in cl_values)
    lines.extend(extra_headers)
    return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + payload


class TranslateLiveHttpTest(unittest.TestCase):
    def base_payload(self, **overrides):
        p = {"source_text": "Hello world", "target_langs": ["French", "German"], "max_tokens": 16}
        p.update(overrides)
        return p

    def request_with_release_wait(self, fx, body):
        released = threading.Event()
        orig_release = fx.reg.release

        def tracked_release(*args, **kwargs):
            try:
                return orig_release(*args, **kwargs)
            finally:
                released.set()

        with patch.object(fx.reg, "release", tracked_release):
            result = fx.request(body)
            self.assertTrue(released.wait(timeout=5.0))
        return result

    def test_validation_rejects_bad_requests_before_acquire_or_evict(self):
        fx = StudioTranslateFixture(self)
        # Preload the model so we can prove a bad request neither acquires nor evicts/reloads it.
        entry = fx.reg.resolve("translator-x")
        fx.reg.ensure_loaded(entry)
        self.assertEqual(entry.state, "ready")

        bad_bodies = [
            {},  # missing source_text & target_langs
            self.base_payload(source_text=""),
            self.base_payload(source_text=123),
            self.base_payload(source_text=None),
            self.base_payload(target_langs=[]),
            self.base_payload(target_langs=["French", "French"]),
            self.base_payload(target_langs=[f"L{i}" for i in range(33)]),
            self.base_payload(target_langs=[""]),
            self.base_payload(target_langs=["French", 3]),
            self.base_payload(target_langs="French"),
            self.base_payload(source_lang=7),
            self.base_payload(instructions=["not", "str"]),
            self.base_payload(prev_lines="line"),
            self.base_payload(prev_lines=[1]),
            self.base_payload(max_tokens=0),
            self.base_payload(max_tokens=4097),
            self.base_payload(max_tokens=True),
            self.base_payload(max_tokens="12"),
            self.base_payload(stream="false"),
            self.base_payload(stream=1),
            self.base_payload(stream=None),
            self.base_payload(model=42),
            self.base_payload(stop=""),
        ]
        with patch.object(fx.reg, "acquire", wraps=fx.reg.acquire) as acq_spy, \
                patch.object(fx.reg, "ensure_loaded", wraps=fx.reg.ensure_loaded) as load_spy, \
                patch.object(fx.reg, "_make_room", wraps=fx.reg._make_room) as room_spy:
            for body in bad_bodies:
                with self.subTest(body=body):
                    status, hdrs, raw = fx.request(body)
                    self.assertEqual(status, 400, raw)
                    self.assertIn("application/json", hdrs.get("content-type", ""))
            # Truncated body (early EOF after 19 of 25 declared bytes, SHUT_WR): rejected 400 pre-acquire.
            raw_sock = socket.create_connection(fx.address, timeout=5.0)
            try:
                payload = b'{"source_text": "hi"'
                raw_sock.sendall(
                    b"POST /v1/translate/live HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\n"
                    + f"Content-Length: 25\r\nAuthorization: Bearer {fx.token}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + payload
                )
                raw_sock.shutdown(socket.SHUT_WR)
                resp_bytes = b""
                while True:
                    chunk = raw_sock.recv(4096)
                    if not chunk:
                        break
                    resp_bytes += chunk
            finally:
                raw_sock.close()
            self.assertTrue(resp_bytes.startswith(b"HTTP/1.1 400"), resp_bytes)
            # Malformed JSON body -> 400.
            status, _, _ = fx.request(None, raw_body=b"not json")
            self.assertEqual(status, 400)
            self.assertEqual(acq_spy.call_count, 0, "registry.acquire must not run on invalid requests")
            self.assertEqual(load_spy.call_count, 0)
            self.assertEqual(room_spy.call_count, 0)
        self.assertEqual(entry.state, "ready")

        # Bad model name on valid body resolves to 404 without calling acquire.
        with patch.object(fx.reg, "acquire", wraps=fx.reg.acquire) as acq_spy:
            status, _, _ = fx.request(self.base_payload(model="no-such-model"))
            self.assertEqual(status, 404)
            self.assertEqual(acq_spy.call_count, 0)

    def test_strict_params_rejects_temperature_and_non_strict_warns(self):
        fx_strict = StudioTranslateFixture(self, strict_params=True)
        status, _, raw = fx_strict.request(self.base_payload(temperature=0.7))
        self.assertEqual(status, 400, raw)

        fx_warn = StudioTranslateFixture(self, strict_params=False)
        fx_warn.worker.wn_responder, _ = per_slot_scripts({0: [65, 2], 1: [66, 2]})
        status, hdrs, raw = fx_warn.request(self.base_payload(temperature=0.7))
        self.assertEqual(status, 200, raw)
        self.assertIn("x-arcane-warning", hdrs)
        self.assertIn("temperature", hdrs["x-arcane-warning"])

    def test_sse_streaming_fork_kv_schema_lane_and_completion(self):
        seen_scripts = {}

        def setup(worker, sched):
            # Slot 0 -> "A" then EOS, Slot 1 -> "B" then EOS. Slot IDs may repeat across chunks; use generic responder.
            def respond(entries):
                out = []
                for slot, pos, tok, need in entries:
                    if not need:
                        out.append(-1)
                    else:
                        # Emit token for this slot based on how many positions past suffix start we are:
                        # track per-kv_pos count via a dict keyed by slot
                        state = seen_scripts.setdefault(slot, 0)
                        seen_scripts[slot] = state + 1
                        out.append((65 + slot) if state == 0 else 2)
                return out

            worker.wn_responder = respond

        fx = StudioTranslateFixture(self, slots=4, fork_kv=True, scheduler_setup=setup)
        with patch.object(fx.reg, "acquire", wraps=fx.reg.acquire) as acq_spy:
            status, hdrs, raw = fx.request(self.base_payload())
            self.assertEqual(status, 200, raw)
            self.assertEqual(acq_spy.call_count, 1)
            self.assertEqual(acq_spy.call_args.kwargs.get("lane"), "translation")

        self.assertEqual(hdrs.get("content-type"), "text/event-stream")
        self.assertEqual(hdrs.get("x-arcane-lane"), "translation")
        events, saw_done = parse_sse(raw)
        self.assertTrue(saw_done, raw)
        self.assertGreaterEqual(len(fx.worker.fk_calls), 1)
        self.assertGreaterEqual(len(events), 4)

        for ev in events:
            self.assertEqual(set(ev.keys()), {"lang", "delta", "done", "finish_reason"})
        grouped = {}
        for ev in events:
            lang = ev["lang"]
            if lang in grouped:
                self.assertIsNone(grouped[lang]["finish"], "no SSE events may follow finish")
            row = grouped.setdefault(lang, {"text": "", "finish": None})
            row["text"] += ev["delta"]
            if ev["done"]:
                self.assertEqual(ev["delta"], "")
                row["finish"] = ev["finish_reason"]
        self.assertEqual(set(grouped.keys()), {"French", "German"})
        for lang in ("French", "German"):
            self.assertTrue(grouped[lang]["text"])
            self.assertEqual(grouped[lang]["finish"], "stop")
        # Lease fully released (in_flight back to 0, gate slot free).
        self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)
        self.assertTrue(fx.tok.encode_many_calls, "expected batch tokenization via encode_many")
        self.assertEqual(len(fx.tok.encode_many_calls[0]), 3)  # 1 prefix + 2 suffixes

    def test_stream_false_json_shape(self):
        fx = StudioTranslateFixture(self)
        fx.worker.wn_responder, _ = per_slot_scripts({0: [72, 105, 2], 1: [72, 111, 2]})
        status, hdrs, raw = fx.request(self.base_payload(stream=False, source_lang="English",
                                                        instructions="Translate faithfully",
                                                        prev_lines=["prev line"]))
        self.assertEqual(status, 200, raw)
        self.assertIn("application/json", hdrs.get("content-type", ""))
        data = json.loads(raw)
        self.assertEqual(set(data.keys()), {"model", "translations", "mode", "usage"})
        self.assertEqual(data["model"], "translator-x")
        self.assertEqual(data["mode"], "fork_kv")
        self.assertEqual(set(data["usage"].keys()), {"prompt_tokens", "completion_tokens"})
        self.assertGreater(data["usage"]["prompt_tokens"], 0)
        self.assertGreater(data["usage"]["completion_tokens"], 0)
        self.assertEqual(data["translations"]["French"], {"text": "Hi", "finish_reason": "stop"})
        self.assertEqual(data["translations"]["German"], {"text": "Ho", "finish_reason": "stop"})

    def test_chunking_when_target_langs_exceed_slots(self):
        # slots = 3, 5 languages -> chunks [3 langs, 2 langs] over one SSE stream.
        def setup(worker, sched):
            # Each slot emits 'X' once then EOS on its next decode step. Reset per-slot state per chunk
            # by tracking how many times each slot has emitted since last non-decode suffix position.
            seen_pos = {}

            def respond(entries):
                out = []
                for slot, pos, tok, need in entries:
                    if not need:
                        out.append(-1)
                        continue
                    last_pos = seen_pos.get(slot)
                    if last_pos is None or pos <= last_pos:
                        seen_pos[slot] = pos
                        out.append(88)  # 'X'
                    else:
                        out.append(2)
                return out

            worker.wn_responder = respond

        fx = StudioTranslateFixture(self, slots=3, fork_kv=True, scheduler_setup=setup)
        langs = ["L1", "L2", "L3", "L4", "L5"]
        status, hdrs, raw = fx.request(self.base_payload(target_langs=langs))
        self.assertEqual(status, 200, raw)
        events, saw_done = parse_sse(raw)
        self.assertTrue(saw_done)
        self.assertEqual(raw.count(b"data: [DONE]"), 1)
        grouped = {}
        for ev in events:
            grouped.setdefault(ev["lang"], []).append(ev)
        self.assertEqual(set(grouped.keys()), set(langs))
        # Chunk 1 of 3 langs: FK dst [1,2]; chunk 2 of 2 langs: FK dst [1].
        self.assertEqual([fk[2] for fk in fx.worker.fk_calls], [[1, 2], [1]])

    def test_fallback_when_fork_kv_disabled_matches_schema(self):
        fx = StudioTranslateFixture(self, slots=1, fork_kv=False, fallback_replica=True)
        fx.replica.fallback_script = b"ok!"
        body = self.base_payload(target_langs=["French", "German"])
        status, hdrs, raw = fx.request(body)
        self.assertEqual(status, 200, raw)
        events, saw_done = parse_sse(raw)
        self.assertTrue(saw_done)
        self.assertTrue(events)
        for ev in events:
            self.assertEqual(set(ev.keys()), {"lang", "delta", "done", "finish_reason"})
        grouped = group_by_lang(events)
        self.assertEqual(grouped["French"], {"text": "ok!", "finish": "stop", "deltas_after_done": 0})
        self.assertEqual(grouped["German"]["text"], "ok!")
        self.assertEqual(fx.worker.fk_calls, [])
        self.assertEqual(len(fx.replica.fallback_calls), 2)

        # Non-streaming fallback JSON shape + pool.release not needed (studio lease release).
        status, _, raw = self.request_with_release_wait(fx, dict(body, stream=False))
        self.assertEqual(status, 200, raw)
        data = json.loads(raw)
        self.assertEqual(data["mode"], "fallback")
        self.assertEqual(data["translations"]["French"], {"text": "ok!", "finish_reason": "stop"})
        self.assertEqual(set(data["usage"].keys()), {"prompt_tokens", "completion_tokens"})
        self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)

    def test_non_registry_standalone_pool_path(self):
        worker = ScriptedWideWorker(slots=4, fork_kv=True)
        with patch.dict("os.environ", {"B70_WIDE_PACK_SLOTS": "0", "B70_WIDE_BURST_COALESCE_MS": "0"}):
            sched = server.ContinuousBatchScheduler(worker)
        self.addCleanup(sched.close)
        worker.wn_responder, _ = per_slot_scripts({0: [65, 2], 1: [66, 2], 2: [67, 2]})
        replica = server.ReplicaWorker(0, "0", worker, sched)
        pool = server.ReplicaPool([replica])
        handler = server.make_http_handler(pool, ByteTok(), "native", "default-model", ["0"], 0,
                                           tool_dialect="off", chat_template="")
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
        thread.start()

        def cleanup():
            httpd.shutdown()
            thread.join(timeout=3.0)
            httpd.server_close()

        self.addCleanup(cleanup)
        with contextlib.closing(http.client.HTTPConnection(*httpd.server_address, timeout=5.0)) as conn:
            body = json.dumps(self.base_payload(stream=False))
            conn.request("POST", "/v1/translate/live", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            self.assertEqual(resp.status, 200, raw)
            data = json.loads(raw)
            self.assertEqual(data["mode"], "fork_kv")
            self.assertEqual(data["model"], "default-model")
            self.assertIn("French", data["translations"])

    def test_auth_and_exact_origin_pna_headers(self):
        fx = StudioTranslateFixture(
            self, slots=4, fork_kv=True,
            token="secret-token-abcdef",
            cors_origins=("https://app.example.com",), allow_pna=True,
        )
        fx.worker.wn_responder, _ = per_slot_scripts({0: [65, 2], 1: [66, 2]})
        body = self.base_payload(stream=False)

        # Missing auth -> 401 before any model acquire.
        status, hdrs, raw = fx.request(body, auth=False)
        self.assertEqual(status, 401, raw)
        self.assertEqual(hdrs.get("www-authenticate"), "Bearer")

        # Wrong token -> 401.
        status, _, _ = fx.request(body, headers={"Authorization": "Bearer wrong"})
        self.assertEqual(status, 401)

        # Exact allowed origin + PNA on POST response.
        origin = "https://app.example.com"
        status, hdrs, _ = fx.request(body, headers={
            "Origin": origin,
            "Access-Control-Request-Private-Network": "true",
        })
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("access-control-allow-origin"), origin)
        self.assertEqual(hdrs.get("access-control-allow-private-network"), "true")
        exposed = hdrs.get("access-control-expose-headers", "")
        for name in ("X-Arcane-Warning", "X-Arcane-Lane", "X-Arcane-Model"):
            self.assertIn(name, exposed)

        # OPTIONS preflight with exact origin + PNA.
        status, hdrs, _ = fx.request(None, method="OPTIONS", path="/v1/translate/live",
                                     headers={"Origin": origin, "Access-Control-Request-Private-Network": "true"},
                                     auth=False, raw_body=b"")
        self.assertEqual(status, 204)
        self.assertEqual(hdrs.get("access-control-allow-origin"), origin)
        self.assertEqual(hdrs.get("access-control-allow-private-network"), "true")
        self.assertIn("POST", hdrs.get("access-control-allow-methods", ""))

        # Foreign origin gets no CORS allow-origin.
        status, hdrs, _ = fx.request(body, headers={"Origin": "https://evil.example.com"})
        self.assertEqual(status, 200)
        self.assertNotEqual(hdrs.get("access-control-allow-origin"), "https://evil.example.com")

    def test_admission_limiter_covers_translate_route(self):
        self.assertIn("/v1/translate/live", server._GENERATION_PATHS)
        fx = StudioTranslateFixture(self, max_in_flight=1)

        @contextlib.contextmanager
        def reject_permit(self_limiter):
            yield False

        with patch.object(server.AdmissionLimiter, "admit", reject_permit):
            status, hdrs, raw = fx.request(self.base_payload())
        self.assertEqual(status, 503, raw)
        self.assertEqual(hdrs.get("x-arcane-admission"), "rejected")

    def test_fallback_real_scheduler_cancel_event_not_poisoned_across_languages(self):
        def setup(worker, sched):
            sched._prefill_chunk = 0
            sched._prefill_burst_chunk = 0
            sched._chunk_only_prefill = False
            seq = iter([65, 2, 67, 2])  # lang0 -> 'A' + EOS; lang1 -> 'C' + EOS

            def respond(entries):
                return [next(seq) if e[3] else -1 for e in entries]

            worker.wn_responder = respond

        fx = StudioTranslateFixture(
            self, slots=2, fork_kv=False, real_replica=True, scheduler_setup=setup)
        status, _, raw = self.request_with_release_wait(fx, self.base_payload(stream=False))
        self.assertEqual(status, 200, raw)
        data = json.loads(raw)
        self.assertEqual(data["mode"], "fallback")
        self.assertEqual(data["translations"]["French"], {"text": "A", "finish_reason": "stop"})
        self.assertEqual(data["translations"]["German"], {"text": "C", "finish_reason": "stop"})
        self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)

    def test_fallback_stop_string_cuts_tail_and_later_languages_still_run(self):
        fx = StudioTranslateFixture(self, slots=1, fork_kv=False, fallback_replica=True)
        fx.replica.fallback_script = b"HiSTOP TAIL"
        status, _, raw = fx.request(self.base_payload(stop=["STOP"], stream=False))
        self.assertEqual(status, 200, raw)
        data = json.loads(raw)
        for lang in ("French", "German"):
            self.assertEqual(data["translations"][lang], {"text": "Hi", "finish_reason": "stop"})
        self.assertEqual(len(fx.replica.fallback_calls), 2)

    def test_half_close_non_stream_post_returns_200(self):
        fx = StudioTranslateFixture(self)
        fx.worker.wn_responder, _ = per_slot_scripts({0: [72, 105, 2], 1: [72, 111, 2]})
        payload = json.dumps(self.base_payload(stream=False)).encode("utf-8")
        wire = translate_wire(payload, (str(len(payload)),))
        resp = raw_exchange(fx.address, wire, shutdown=True)
        self.assertTrue(resp.startswith(b"HTTP/1.1 200"), resp[:200])
        data = json.loads(resp.split(b"\r\n\r\n", 1)[1])
        self.assertEqual(data["translations"]["French"]["text"], "Hi")

    def test_cancelled_non_stream_does_not_emit_200_ok(self):
        fx = StudioTranslateFixture(self)
        trigger = threading.Event()
        real_stream_cancel = server._StreamCancel

        class TriggerCancel(real_stream_cancel):
            def is_set(self):
                return trigger.is_set() or super().is_set()

        def respond(entries):
            trigger.set()
            return [65 if e[3] else -1 for e in entries]

        fx.worker.wn_responder = respond
        with patch.object(server, "_StreamCancel", TriggerCancel):
            with self.assertRaises((http.client.RemoteDisconnected, ConnectionResetError)):
                fx.request(self.base_payload(stream=False))
        self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)

    def test_bad_duplicate_and_oversized_content_length_return_400_pre_acquire(self):
        fx = StudioTranslateFixture(self)
        entry = fx.reg.resolve("translator-x")
        fx.reg.ensure_loaded(entry)
        cap = server._TRANSLATE_BODY_MAX_BYTES
        cases = [
            translate_wire(b"", ("abc",)),
            translate_wire(b"", ("-1",)),
            translate_wire(b"", ("+12",)),
            translate_wire(b"", ("1_0",)),
            translate_wire(b"", ("10", "10")),
            translate_wire(b"", ("2", "4")),
            translate_wire(b"", (str(cap + 1),)),
            translate_wire(b"", omit_length=True),
            translate_wire(b"", ("4",), ("Transfer-Encoding: chunked",)),
        ]
        with patch.object(fx.reg, "acquire", wraps=fx.reg.acquire) as acq_spy:
            for wire in cases:
                with self.subTest(wire=wire[:120]):
                    resp = raw_exchange(fx.address, wire)
                    self.assertTrue(resp.startswith(b"HTTP/1.1 400"), resp[:200])
            self.assertEqual(acq_spy.call_count, 0)
        self.assertEqual(entry.state, "ready")

    def test_lone_surrogates_rejected_400_before_acquire(self):
        fx = StudioTranslateFixture(self)
        fx.reg.ensure_loaded(fx.reg.resolve("translator-x"))
        bad = [
            self.base_payload(source_text="bad\ud800"),
            self.base_payload(source_lang="\udc00"),
            self.base_payload(instructions="x\udfff"),
            self.base_payload(prev_lines=["\ud800"]),
            self.base_payload(target_langs=["French", "Ger\ud800man"]),
            self.base_payload(stop=["STOP\ud800"]),
        ]
        with patch.object(fx.reg, "acquire", wraps=fx.reg.acquire) as acq_spy:
            for body in bad:
                with self.subTest(body=repr(body)):
                    status, _, _ = fx.request(body)
                    self.assertEqual(status, 400)
            self.assertEqual(acq_spy.call_count, 0)

    def test_invalid_sampling_domains_rejected_400_strict_pre_acquire(self):
        fx = StudioTranslateFixture(self, strict_params=True)
        fx.reg.ensure_loaded(fx.reg.resolve("translator-x"))
        with patch.object(fx.reg, "acquire", wraps=fx.reg.acquire) as acq_spy:
            for overrides in (
                {"temperature": -0.1}, {"temperature": float("nan")}, {"temperature": float("inf")},
                {"top_p": 2}, {"top_p": 0}, {"min_p": -1}, {"repetition_penalty": 0},
                {"presence_penalty": float("nan")},
            ):
                with self.subTest(overrides=overrides):
                    status, _, _ = fx.request(self.base_payload(**overrides))
                    self.assertEqual(status, 400)
            self.assertEqual(acq_spy.call_count, 0)

    def test_mid_sse_error_is_structured_and_counts_finished_job_tokens(self):
        fx = StudioTranslateFixture(self)
        decode_calls = [0]

        def respond(entries):
            if not any(e[3] for e in entries):
                return [-1 for _ in entries]
            decode_calls[0] += 1
            if decode_calls[0] == 1:
                return [65 if e[3] else -1 for e in entries]
            raise RuntimeError("mid-stream boom")

        fx.worker.wn_responder = respond
        release_tokens = []
        orig_release = fx.reg.release

        def spy_release(*args, **kwargs):
            release_tokens.append(kwargs.get("gen_tokens"))
            return orig_release(*args, **kwargs)

        with patch.object(fx.reg, "release", spy_release):
            status, _, raw = fx.request(self.base_payload(stream=True))
        self.assertEqual(status, 200, raw)
        events, saw_done = parse_sse(raw)
        self.assertTrue(saw_done)
        error_events = [e for e in events if "error" in e]
        self.assertEqual(len(error_events), 1, events)
        self.assertEqual(error_events[0], {
            "error": {"message": "mid-stream boom", "type": "server_error"},
        })
        self.assertEqual(release_tokens, [2])
        self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)

    def test_disconnect_waits_for_job_done_before_release(self):
        fx = StudioTranslateFixture(self)
        jobs = []
        second_wn = threading.Event()
        decode_calls = [0]
        probe = threading.Event()

        def respond(entries):
            if not any(e[3] for e in entries):
                return [-1 for _ in entries]
            decode_calls[0] += 1
            if decode_calls[0] == 1:
                return [65 if e[3] else -1 for e in entries]
            second_wn.set()
            for _ in range(500):
                if jobs and jobs[0].cancel_event.is_set():
                    break
                probe.wait(0.01)
            return [2 for _ in entries]

        fx.worker.wn_responder = respond
        orig_submit = fx.scheduler.submit_fork_fanout

        def tracking_submit(job):
            jobs.append(job)
            return orig_submit(job)

        release_event = threading.Event()
        done_at_release = []
        orig_release = fx.reg.release

        def checked_release(*args, **kwargs):
            done_at_release.append(bool(jobs and jobs[0].done.is_set()))
            try:
                return orig_release(*args, **kwargs)
            finally:
                release_event.set()

        sock = socket.create_connection(fx.address, timeout=5.0)
        sock.settimeout(5.0)
        try:
            with patch.object(fx.scheduler, "submit_fork_fanout", tracking_submit), \
                    patch.object(fx.reg, "release", checked_release):
                payload = json.dumps(self.base_payload(stream=True)).encode("utf-8")
                sock.sendall(translate_wire(payload, (str(len(payload)),)))
                received = b""
                while b"data: {" not in received:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    received += chunk
                self.assertTrue(second_wn.wait(timeout=5.0))
                # First SSE delta has been flushed, so half-close is now disabled: FIN is a disconnect.
                sock.close()
                self.assertTrue(release_event.wait(timeout=5.0))
        finally:
            sock.close()
        self.assertEqual(done_at_release, [True])
        self.assertTrue(jobs[0].done.is_set())
        self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)

    def test_non_llm_model_kind_returns_501_and_prompt_usage_and_parse_special(self):
        non_llm = StudioTranslateFixture(self, kind="embedding")
        with patch.object(non_llm.reg, "acquire", wraps=non_llm.reg.acquire) as acq_spy:
            status, _, raw = non_llm.request(self.base_payload())
        self.assertEqual(status, 501, raw)
        self.assertEqual(json.loads(raw)["error"]["code"], "unsupported_model_kind")
        self.assertEqual(acq_spy.call_count, 0)

        fx = StudioTranslateFixture(self, slots=2, fork_kv=True)
        submitted = []
        orig_submit = fx.scheduler.submit_fork_fanout

        def tracking(job):
            submitted.append(job)
            return orig_submit(job)

        with patch.object(fx.scheduler, "submit_fork_fanout", tracking):
            status, _, raw = fx.request(self.base_payload(target_langs=["L1", "L2", "L3"], stream=False))
        self.assertEqual(status, 200, raw)
        data = json.loads(raw)
        expected = sum(len(j.prefix_ids) + sum(len(s) for s in j.suffix_ids) for j in submitted)
        self.assertEqual(len(submitted), 2)
        self.assertEqual(data["usage"]["prompt_tokens"], expected)
        self.assertTrue(all(ps is False for call in fx.tok.encode_many_calls for _, ps in call))

        fb = StudioTranslateFixture(self, slots=1, fork_kv=False, fallback_replica=True)
        status, _, raw = fb.request(self.base_payload(stream=False))
        self.assertEqual(status, 200, raw)
        fb_expected = sum(len(call[0]) for call in fb.replica.fallback_calls)
        self.assertEqual(json.loads(raw)["usage"]["prompt_tokens"], fb_expected)

    def test_cancelled_shutdown_or_server_closing_fanout_never_returns_fake_200(self):
        for mode in ("server_closing", "scheduler_shutdown", "worker_cancelled_error"):
            with self.subTest(mode=mode):
                fx = StudioTranslateFixture(self, slots=2, fork_kv=True)
                jobs = []
                orig_submit = fx.scheduler.submit_fork_fanout
                closers = []

                def track(job):
                    jobs.append(job)
                    return orig_submit(job)

                def respond(entries):
                    if mode == "worker_cancelled_error":
                        raise concurrent.futures.CancelledError()
                    if mode == "server_closing":
                        fx.httpd.closing_clients = True
                        return [65 if e[3] else -1 for e in entries]
                    if not closers:
                        closer = threading.Thread(target=fx.scheduler.close, daemon=True)
                        closers.append(closer)
                        closer.start()
                    with fx.scheduler._cond:
                        for _ in range(500):
                            if fx.scheduler._stopped:
                                break
                            fx.scheduler._cond.wait(timeout=0.01)
                    return [65 if e[3] else -1 for e in entries]

                fx.worker.wn_responder = respond
                released = threading.Event()
                orig_release = fx.reg.release

                def tracked_release(*args, **kwargs):
                    try:
                        return orig_release(*args, **kwargs)
                    finally:
                        released.set()

                payload = json.dumps(self.base_payload(stream=False)).encode("utf-8")
                wire = translate_wire(payload, (str(len(payload)),))
                with patch.object(fx.scheduler, "submit_fork_fanout", track), \
                        patch.object(fx.reg, "release", tracked_release):
                    resp = raw_exchange(fx.address, wire)

                self.assertFalse(resp.startswith(b"HTTP/1.1 200"), (mode, resp[:200]))
                self.assertTrue(jobs and jobs[0].cancelled, mode)
                self.assertTrue(jobs[0].done.is_set(), mode)
                self.assertEqual(len(fx.worker.wn_calls), 1, mode)
                self.assertEqual(fx.worker.reset_calls, 0, mode)
                self.assertTrue(released.wait(timeout=5.0))
                self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)

    def test_fallback_generation_room_matches_fork_at_44_prompt_ctx_45(self):
        # 43 prefix tokens + 1 suffix token = 44-token prompt with ctx=45 -> 1-token output budget.
        fork_fx = StudioTranslateFixture(self, slots=2, fork_kv=True)
        fork_fx.worker.ctx = 45
        fork_fx.tok.encode_many = lambda items, worker=None: [
            list(range(1, 44)), [50], [60],
        ]
        fork_fx.worker.wn_responder = lambda entries: [65 if e[3] else -1 for e in entries]
        status, _, raw = fork_fx.request(self.base_payload(stream=False, max_tokens=16))
        self.assertEqual(status, 200, raw)
        fork_data = json.loads(raw)
        for lang in ("French", "German"):
            self.assertEqual(fork_data["translations"][lang],
                             {"text": "A", "finish_reason": "length"})

        fb = StudioTranslateFixture(self, slots=1, fork_kv=False, fallback_replica=True)
        fb.worker.ctx = 45
        fb.tok.encode_many = lambda items, worker=None: [
            list(range(1, 44)), [50], [60],
        ]
        budgets = []

        def gen(prompt_ids, max_tokens, stop_ids, on_token, cancel_event=None, **kwargs):
            budgets.append(max_tokens)
            n = 0
            for b in b"AB":
                if n >= max_tokens:
                    break
                on_token(b)
                n += 1
            return n, ("length" if n >= max_tokens else "stop")

        fb.replica.generate_with_reason = gen
        status, _, raw = fb.request(self.base_payload(stream=False, max_tokens=16))
        self.assertEqual(status, 200, raw)
        fb_data = json.loads(raw)
        self.assertEqual(budgets, [1, 1])
        for lang in ("French", "German"):
            self.assertEqual(fb_data["translations"][lang], fork_data["translations"][lang])
        self.assertEqual(fb_data["usage"]["completion_tokens"], 2)

    def test_content_length_nbsp_and_vertical_tab_return_400(self):
        fx = StudioTranslateFixture(self)
        fx.reg.ensure_loaded(fx.reg.resolve("translator-x"))
        payload = json.dumps(self.base_payload()).encode("utf-8")
        num = str(len(payload)).encode("ascii")
        cases = [b"\xa0" + num, num + b"\xa0", b"\v" + num, num + b"\v"]
        with patch.object(fx.reg, "acquire", wraps=fx.reg.acquire) as acq_spy:
            for cl in cases:
                with self.subTest(cl=cl):
                    wire = (
                        b"POST /v1/translate/live HTTP/1.1\r\n"
                        b"Host: 127.0.0.1\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Authorization: Bearer " + fx.token.encode("ascii") + b"\r\n"
                        b"Connection: close\r\nContent-Length: " + cl + b"\r\n\r\n" + payload
                    )
                    resp = raw_exchange(fx.address, wire)
                    self.assertTrue(resp.startswith(b"HTTP/1.1 400"), resp[:200])
            # Standard HTTP OWS (SP / HTAB) remains valid.
            ok_cl = b" \t" + num + b"\t "
            ok_wire = (
                b"POST /v1/translate/live HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Authorization: Bearer " + fx.token.encode("ascii") + b"\r\n"
                b"Connection: close\r\nContent-Length: " + ok_cl + b"\r\n\r\n" + payload
            )
            ok_resp = raw_exchange(fx.address, ok_wire)
            self.assertTrue(ok_resp.startswith(b"HTTP/1.1 200"), ok_resp[:200])
            self.assertEqual(acq_spy.call_count, 1)

    def test_401_digit_sampling_penalty_returns_400_not_500(self):
        fx = StudioTranslateFixture(self)
        fx.reg.ensure_loaded(fx.reg.resolve("translator-x"))
        huge = int("9" * 401)
        with patch.object(fx.reg, "acquire", wraps=fx.reg.acquire) as acq_spy:
            for field in ("presence_penalty", "temperature", "top_p"):
                with self.subTest(field=field):
                    status, _, raw = fx.request(self.base_payload(**{field: huge}))
                    self.assertEqual(status, 400, raw)
            self.assertEqual(acq_spy.call_count, 0)

    def test_lone_surrogate_model_returns_400_before_resolve(self):
        fx = StudioTranslateFixture(self)
        fx.reg.ensure_loaded(fx.reg.resolve("translator-x"))
        with patch.object(fx.reg, "resolve", wraps=fx.reg.resolve) as resolve_spy, \
                patch.object(fx.reg, "acquire", wraps=fx.reg.acquire) as acq_spy:
            status, _, raw = fx.request(self.base_payload(model="bad\ud800model"))
        self.assertEqual(status, 400, raw)
        self.assertEqual(resolve_spy.call_count, 0)
        self.assertEqual(acq_spy.call_count, 0)

    def test_backend_oserror_emits_structured_sse_error_and_done(self):
        fx = StudioTranslateFixture(self)
        decode_calls = [0]

        def respond(entries):
            if not any(e[3] for e in entries):
                return [-1 for _ in entries]
            decode_calls[0] += 1
            if decode_calls[0] == 1:
                return [65 if e[3] else -1 for e in entries]
            raise OSError("backend pipe lost")

        fx.worker.wn_responder = respond
        released = threading.Event()
        orig_release = fx.reg.release

        def tracked_release(*args, **kwargs):
            try:
                return orig_release(*args, **kwargs)
            finally:
                released.set()

        with patch.object(fx.reg, "release", tracked_release):
            status, _, raw = fx.request(self.base_payload(stream=True))
        self.assertEqual(status, 200, raw)
        events, saw_done = parse_sse(raw)
        self.assertTrue(saw_done, raw)
        self.assertEqual([e for e in events if "error" in e], [{
            "error": {"message": "backend pipe lost", "type": "server_error"},
        }])
        self.assertTrue(released.wait(timeout=5.0))
        self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)

    def test_fallback_error_preserves_delivered_total_gen_at_release(self):
        fx = StudioTranslateFixture(self, slots=1, fork_kv=False, fallback_replica=True)

        def failing_gen(prompt_ids, max_tokens, stop_ids, on_token, cancel_event=None, **kwargs):
            for b in b"abc":
                on_token(b)
            raise RuntimeError("fallback backend failed")

        fx.replica.generate_with_reason = failing_gen
        release_tokens = []
        orig_release = fx.reg.release

        def spy_release(*args, **kwargs):
            release_tokens.append(kwargs.get("gen_tokens"))
            return orig_release(*args, **kwargs)

        with patch.object(fx.reg, "release", spy_release):
            status, _, raw = fx.request(self.base_payload(stream=True))
        self.assertEqual(status, 200, raw)
        events, saw_done = parse_sse(raw)
        self.assertTrue(saw_done)
        self.assertIn({"error": {"message": "fallback backend failed", "type": "server_error"}}, events)
        self.assertEqual(release_tokens, [3])
        self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)

    def test_fallback_stream_done_after_stop_cancelled_error_counts_only_to_match(self):
        fx = StudioTranslateFixture(self, slots=1, fork_kv=False, fallback_replica=True)

        def stop_gen(prompt_ids, max_tokens, stop_ids, on_token, cancel_event=None, **kwargs):
            tokens = iter(b"HiSTOPXX")
            for b in tokens:
                on_token(b)
                if cancel_event is not None and cancel_event.is_set():
                    # In-flight tokens arriving after the stop match must not be counted.
                    on_token(next(tokens, 89))
                    on_token(next(tokens, 89))
                    raise concurrent.futures.CancelledError()
            raise concurrent.futures.CancelledError()

        fx.replica.generate_with_reason = stop_gen
        release_tokens = []
        orig_release = fx.reg.release

        def spy_release(*args, **kwargs):
            release_tokens.append(kwargs.get("gen_tokens"))
            return orig_release(*args, **kwargs)

        with patch.object(fx.reg, "release", spy_release):
            status, _, raw = fx.request(self.base_payload(stop=["STOP"], stream=True))
        self.assertEqual(status, 200, raw)
        events, saw_done = parse_sse(raw)
        self.assertTrue(saw_done, raw)
        grouped = group_by_lang(events)
        for lang in ("French", "German"):
            self.assertEqual(grouped[lang], {"text": "Hi", "finish": "stop", "deltas_after_done": 0})
        # H, i, S, T, O, P = 6 engine tokens per language up to and including the match.
        self.assertEqual(release_tokens, [12])
        self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)


    def test_fork_queue_empty_done_race_drains_final_deltas_and_errors(self):
        def fake_submit_with_events(events):
            def fake_submit(job):
                real_q = job.out_queue
                for ev in events:
                    real_q.put(ev)
                real_q.put(None)
                job.done.set()

                class RaceQueue:
                    def __init__(self):
                        self.timed_out_once = False

                    def get(self, timeout=None):
                        if not self.timed_out_once:
                            self.timed_out_once = True
                            raise queue.Empty
                        return real_q.get(timeout=timeout)

                    def get_nowait(self):
                        return real_q.get_nowait()

                    def put(self, item):
                        return real_q.put(item)

                job.out_queue = RaceQueue()
            return fake_submit

        delta_events = [
            {"lang": "French", "delta": "Bon", "done": False, "finish_reason": None},
            {"lang": "French", "delta": "jour", "done": False, "finish_reason": None},
            {"lang": "French", "delta": "", "done": True, "finish_reason": "stop"},
        ]
        for stream in (False, True):
            with self.subTest(case="final_deltas", stream=stream):
                fx = StudioTranslateFixture(self)
                with patch.object(fx.scheduler, "submit_fork_fanout",
                                  fake_submit_with_events(delta_events)):
                    status, hdrs, raw = fx.request(self.base_payload(
                        target_langs=["French"], stream=stream))
                self.assertEqual(status, 200, raw)
                if stream:
                    self.assertEqual(hdrs.get("content-type"), "text/event-stream")
                    events, saw_done = parse_sse(raw)
                    self.assertTrue(saw_done, raw)
                    self.assertEqual(group_by_lang(events)["French"], {
                        "text": "Bonjour", "finish": "stop", "deltas_after_done": 0,
                    })
                else:
                    data = json.loads(raw)
                    self.assertEqual(data["translations"]["French"], {
                        "text": "Bonjour", "finish_reason": "stop",
                    })

        boom = server.WorkerError("drained backend boom")
        error_events = [
            {"lang": "French", "delta": "Bon", "done": False, "finish_reason": None},
            {"lang": None, "delta": "", "done": True, "finish_reason": "error", "error": boom},
        ]
        with self.subTest(case="queued_error_non_stream_no_fake_200"):
            fx = StudioTranslateFixture(self)
            with patch.object(fx.scheduler, "submit_fork_fanout",
                              fake_submit_with_events(error_events)):
                status, _, raw = fx.request(self.base_payload(
                    target_langs=["French"], stream=False))
            self.assertEqual(status, 502, raw)
            self.assertEqual(json.loads(raw)["error"]["message"], "drained backend boom")

        with self.subTest(case="queued_error_sse_not_dropped"):
            fx = StudioTranslateFixture(self)
            with patch.object(fx.scheduler, "submit_fork_fanout",
                              fake_submit_with_events(error_events)):
                status, hdrs, raw = fx.request(self.base_payload(
                    target_langs=["French"], stream=True))
            self.assertEqual(status, 200, raw)
            self.assertEqual(hdrs.get("content-type"), "text/event-stream")
            events, saw_done = parse_sse(raw)
            self.assertTrue(saw_done, raw)
            self.assertIn({"lang": "French", "delta": "Bon", "done": False,
                           "finish_reason": None}, events)
            self.assertIn({"error": {"message": "drained backend boom",
                                     "type": "server_error"}}, events)

    def test_end_headers_broken_pipe_triggers_client_write_error_without_second_write(self):
        fx = StudioTranslateFixture(self)
        writes = []
        handler_cls = fx.httpd.RequestHandlerClass
        real_end_headers = handler_cls.end_headers

        class BrokenHeaderWfile:
            closed = False

            def write(self, data):
                writes.append(bytes(data))
                if len(writes) == 1:
                    raise BrokenPipeError("simulated header flush BrokenPipe")
                return len(data)

            def flush(self):
                return None

            def close(self):
                return None

        def broken_end_headers(handler):
            handler.wfile = BrokenHeaderWfile()
            return real_end_headers(handler)

        released = threading.Event()
        orig_release = fx.reg.release

        def tracked_release(*args, **kwargs):
            try:
                return orig_release(*args, **kwargs)
            finally:
                released.set()

        payload = json.dumps(self.base_payload(stream=True)).encode("utf-8")
        wire = translate_wire(payload, (str(len(payload)),))
        with patch.object(handler_cls, "end_headers", broken_end_headers), \
                patch.object(fx.reg, "release", tracked_release):
            resp = raw_exchange(fx.address, wire)
            self.assertTrue(released.wait(timeout=5.0))

        self.assertEqual(resp, b"")
        self.assertEqual(len(writes), 1, writes)
        self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)

    def test_fallback_split_utf8_emits_no_empty_deltas(self):
        fx = StudioTranslateFixture(self, slots=1, fork_kv=False, fallback_replica=True)
        fx.replica.fallback_script = "é€".encode("utf-8")
        status, _, raw = fx.request(self.base_payload(target_langs=["French"], stream=True))
        self.assertEqual(status, 200, raw)
        events, saw_done = parse_sse(raw)
        self.assertTrue(saw_done, raw)
        delta_events = [e for e in events if not e["done"]]
        self.assertTrue(delta_events, events)
        self.assertTrue(all(e["delta"] for e in delta_events), events)
        self.assertEqual("".join(e["delta"] for e in delta_events), "é€")

    def test_shutdown_during_final_single_token_wn_cancels_without_200(self):
        fx = StudioTranslateFixture(self, slots=2, fork_kv=True)
        jobs = []
        closers = []
        orig_submit = fx.scheduler.submit_fork_fanout

        def track(job):
            jobs.append(job)
            return orig_submit(job)

        def respond(entries):
            if not closers:
                closer = threading.Thread(target=fx.scheduler.close, daemon=True)
                closers.append(closer)
                closer.start()
            with fx.scheduler._cond:
                for _ in range(500):
                    if fx.scheduler._stopped:
                        break
                    fx.scheduler._cond.wait(timeout=0.01)
            assert fx.scheduler._stopped
            return [65 if e[3] else -1 for e in entries]

        fx.worker.wn_responder = respond
        released = threading.Event()
        orig_release = fx.reg.release

        def tracked_release(*args, **kwargs):
            try:
                return orig_release(*args, **kwargs)
            finally:
                released.set()

        payload = json.dumps(self.base_payload(
            target_langs=["French"], max_tokens=1, stream=False)).encode("utf-8")
        wire = translate_wire(payload, (str(len(payload)),))
        with patch.object(fx.scheduler, "submit_fork_fanout", track), \
                patch.object(fx.reg, "release", tracked_release):
            resp = raw_exchange(fx.address, wire)
            self.assertTrue(released.wait(timeout=5.0))

        self.assertTrue(closers)
        closers[0].join(timeout=3.0)
        self.assertFalse(closers[0].is_alive())
        self.assertTrue(jobs and jobs[0].cancelled)
        self.assertTrue(jobs[0].done.is_set())
        self.assertEqual(len(fx.worker.wn_calls), 1)
        self.assertFalse(resp.startswith(b"HTTP/1.1 200"), resp[:200])
        self.assertEqual(fx.reg.resolve("translator-x").in_flight, 0)


if __name__ == "__main__":
    unittest.main()
