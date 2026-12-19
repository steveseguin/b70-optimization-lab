"""Check request-owned prefill snapshots against the real wide scheduler."""

import concurrent.futures
import os
import queue
import threading
import unittest
from unittest.mock import patch

from universal_server import ContinuousBatchScheduler


class _ScriptedWorker:
    card_spec = "mock"
    slots = 2
    ctx = 128
    wide_mtp = False

    def __init__(self, chunk=False):
        self.capabilities = {"slot_chunk": "1"} if chunk else {}
        self.steps = queue.Queue()
        self.replies = queue.Queue()
        self.resets = 0

    def _step(self, kind, args):
        self.steps.put((kind, args))
        reply = self.replies.get(timeout=3.0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def wide_step(self, rows):
        return self._step("W", rows)

    def wide_chunk_step(self, slot, pos, tokens, final):
        return self._step("WC", (slot, pos, tokens, final))

    def reset(self):
        self.resets += 1

    def generate_with_reason(self, prompt, maximum, stop, token, **kwargs):
        kwargs["on_prefill"](0)
        result = self._step("F", prompt)
        token(result)
        return 1, "length"


class WidePrefillProgressTest(unittest.TestCase):
    def boot(self, *, chunk=False, slots=2):
        worker = _ScriptedWorker(chunk=chunk)
        worker.slots = slots
        with patch.dict(os.environ, {"B70_WIDE_PREFILL_CHUNK": "2"}):
            scheduler = ContinuousBatchScheduler(worker)
        self.addCleanup(scheduler.close)
        return worker, scheduler

    def next_step(self, worker, kind, args):
        self.assertEqual(worker.steps.get(timeout=2), (kind, args))

    def expect_output(self, req, *items):
        self.assertEqual([req.out_queue.get(timeout=2) for _ in items], list(items))
        self.assertTrue(req.out_queue.empty())

    def test_interleaved_rows_are_request_local_and_stalled_reader_does_not_queue(self):
        w, s = self.boot()
        long = s.submit([11, 12, 13, 14], 2, [], track_wide_prefill=True)
        self.next_step(w, "W", [(0, 0, 11)])
        short = s.submit([21], 1, [], track_wide_prefill=True)
        self.assertEqual(long.wide_prefill_progress(), (0, 4))
        self.assertEqual(short.wide_prefill_progress(), (0, 1))
        w.replies.put([91])
        self.next_step(w, "W", [(0, 1, 12), (1, 0, 21)])
        self.assertEqual(long.wide_prefill_progress(), (1, 4))
        w.replies.put([92, 99])
        self.expect_output(short, ("tok", 99), ("done", ("length", 1)))
        self.assertIsNone(short.wide_prefill_progress())
        self.next_step(w, "W", [(0, 2, 13)])
        w.replies.put([93])
        self.next_step(w, "W", [(0, 3, 14)])
        self.assertEqual(long.wide_prefill_progress(), (3, 4))
        self.assertTrue(long.out_queue.empty())
        w.replies.put([94])
        self.next_step(w, "W", [(0, 4, 94)])
        self.assertEqual(long.wide_prefill_progress(), (4, 4))
        w.replies.put([95])
        self.expect_output(long, ("tok", 94), ("tok", 95), ("done", ("length", 2)))
        self.assertIsNone(long.wide_prefill_progress())
        self.assertEqual(w.resets, 0)

    def test_cancelled_final_chunk_does_not_credit_next_slot_occupant(self):
        w, s = self.boot(chunk=True, slots=1)
        cancel = threading.Event()
        first = s.submit([11, 12, 13, 14], 2, [], cancel_event=cancel, track_wide_prefill=True)
        self.next_step(w, "WC", (0, 0, [11, 12], False))
        w.replies.put(-1)
        self.next_step(w, "WC", (0, 2, [13, 14], True))
        self.assertEqual(first.wide_prefill_progress(), (2, 4))
        nxt = s.submit([21], 1, [], track_wide_prefill=True)
        cancel.set()
        self.assertIsNone(first.wide_prefill_progress())
        w.replies.put(99)
        kind, error = first.out_queue.get(timeout=2)
        self.assertEqual(kind, "err")
        self.assertIsInstance(error, concurrent.futures.CancelledError)
        self.next_step(w, "W", [(0, 0, 21)])
        self.assertEqual(nxt.wide_prefill_progress(), (0, 1))
        self.assertIsNone(first.wide_prefill_progress())
        w.replies.put([98])
        self.expect_output(nxt, ("tok", 98), ("done", ("length", 1)))

    def test_failed_chunk_does_not_publish_counts_or_change_terminal_error(self):
        w, s = self.boot(chunk=True, slots=1)
        first = s.submit([11, 12, 13, 14], 2, [], track_wide_prefill=True)
        self.next_step(w, "WC", (0, 0, [11, 12], False))
        w.replies.put(-1)
        self.next_step(w, "WC", (0, 2, [13, 14], True))
        self.assertEqual(first.wide_prefill_progress(), (2, 4))
        failure = RuntimeError("mock chunk failed")
        w.replies.put(failure)
        self.expect_output(first, ("err", failure))
        self.assertIsNone(first.wide_prefill_progress())

    def test_native_and_default_paths_do_not_publish_wide_counts(self):
        w, s = self.boot(slots=1)
        native = s.submit([11], 1, [], requires_f=True, track_wide_prefill=True)
        self.next_step(w, "F", [11])
        self.assertIsNone(native.wide_prefill_progress())
        w.replies.put(91)
        self.expect_output(native, ("prefill", 0), ("tok", 91), ("done", ("length", 1)))
        normal = s.submit([11], 1, [])
        self.next_step(w, "W", [(0, 0, 11)])
        self.assertIsNone(normal.wide_prefill_progress())
        w.replies.put([91])
        self.expect_output(normal, ("tok", 91), ("done", ("length", 1)))

    def test_zero_output_and_scheduler_close_retire_snapshots(self):
        w, s = self.boot(slots=1)
        no_op = s.submit([11], 0, [], track_wide_prefill=True)
        self.assertIsNone(no_op.wide_prefill_progress())
        self.expect_output(no_op, ("done", ("length", 0)))
        s.close()
        abandoned = s.submit([11], 1, [], track_wide_prefill=True)
        self.assertEqual(abandoned.out_queue.get(timeout=2)[0], "err")
        self.assertIsNone(abandoned.wide_prefill_progress())


if __name__ == "__main__":
    unittest.main()
