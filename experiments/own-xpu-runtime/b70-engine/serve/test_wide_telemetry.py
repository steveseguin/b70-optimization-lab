"""CPU scheduler tests; no engine process, model, or accelerator required."""
import concurrent.futures
import os
import queue
import threading
import time
import unittest
from unittest.mock import patch

from universal_server import ContinuousBatchScheduler


class FakeWorker:
    slots = 2
    ctx = 16
    card_spec = "mock"

    def wide_step(self, entries):
        return [tok + 1 for _, _, tok in entries]


class WideTelemetryTests(unittest.TestCase):
    def scheduler(self, worker=None):
        scheduler = ContinuousBatchScheduler(worker or FakeWorker())
        self.addCleanup(scheduler.close)
        return scheduler

    def assert_counts(self, scheduler, *, steps, prefill, decode, output):
        deadline = time.monotonic() + 2
        while True:
            stats = scheduler.stats()
            if stats["wide_steps"] >= steps or time.monotonic() >= deadline:
                break
            time.sleep(0.001)
        self.assertEqual(stats["wide_steps"], steps)
        self.assertEqual(stats["wide_tokens"], prefill + decode)
        self.assertEqual(stats["wide_prefill_positions"], prefill)
        self.assertEqual(stats["wide_decode_positions"], decode)
        self.assertEqual(stats["wide_output_tokens"], output)

    def test_mixed_phases_first_token_eos_and_length(self):
        sched = self.scheduler()
        with sched._cond:
            longer = sched.submit([1, 4, 8], 2, [])
            shorter = sched.submit([50], 8, [52])
        self.assertEqual(shorter.out_queue.get(timeout=2), ("tok", 51))
        self.assertEqual(shorter.out_queue.get(timeout=2), ("done", ("stop", 1)))
        self.assertEqual(longer.out_queue.get(timeout=2), ("tok", 9))
        self.assertEqual(longer.out_queue.get(timeout=2), ("tok", 10))
        self.assertEqual(longer.out_queue.get(timeout=2), ("done", ("length", 2)))
        self.assert_counts(sched, steps=4, prefill=4, decode=2, output=3)
        self.assertEqual(sched.stats()["max_batch_seen"], 2)

    def test_sequential_requests_reuse_lowest_slot_without_reducing_capacity(self):
        calls = []

        class RecordingWorker(FakeWorker):
            slots = 16
            arch = "qwen4exp"

            def wide_step(self, entries):
                calls.append(entries)
                return super().wide_step(entries)

        with patch.dict(os.environ, {"B70_WIDE_PACK_SLOTS": "1"}):
            sched = self.scheduler(RecordingWorker())
        self.assertTrue(sched.stats()["wide_slot_packing"])
        self.assertEqual(sched.stats()["max_wide_slot_id_seen"], -1)
        for tok in range(32):
            req = sched.submit([tok], 1, [])
            self.assertEqual(req.out_queue.get(timeout=2), ("tok", tok + 1))
            self.assertEqual(req.out_queue.get(timeout=2), ("done", ("length", 1)))
        self.assertEqual(calls, [[(0, 0, tok)] for tok in range(32)])
        self.assert_counts(sched, steps=32, prefill=32, decode=0, output=32)
        self.assertEqual(sched.stats()["max_wide_slot_id_seen"], 0)

        with sched._cond:
            burst = [sched.submit([tok], 1, []) for tok in range(16)]
        for tok, req in enumerate(burst):
            self.assertEqual(req.out_queue.get(timeout=2), ("tok", tok + 1))
            self.assertEqual(req.out_queue.get(timeout=2), ("done", ("length", 1)))
        self.assertEqual(calls[-1], [(tok, 0, tok) for tok in range(16)])
        self.assert_counts(sched, steps=33, prefill=48, decode=0, output=48)
        self.assertEqual(sched.stats()["max_wide_slot_id_seen"], 15)

    def test_slot_packing_defaults_off_and_is_limited_to_qwen4(self):
        for arch, flag in (("qwen4exp", ""), ("inkling2", "1"), ("gemma4", "1")):
            with self.subTest(arch=arch, flag=flag):
                worker = FakeWorker()
                worker.arch = arch
                with patch.dict(os.environ, {"B70_WIDE_PACK_SLOTS": flag}):
                    sched = self.scheduler(worker)
                slots = []
                for tok in range(4):
                    req = sched.submit([tok], 1, [])
                    self.assertEqual(req.out_queue.get(timeout=2), ("tok", tok + 1))
                    self.assertEqual(req.out_queue.get(timeout=2), ("done", ("length", 1)))
                    slots.append(req.slot)
                self.assertEqual(slots, [0, 1, 0, 1])
                self.assert_counts(sched, steps=4, prefill=4, decode=0, output=4)
                self.assertFalse(sched.stats()["wide_slot_packing"])
                self.assertEqual(sched.stats()["max_wide_slot_id_seen"], 1)

    def test_context_exhausted_during_prefill(self):
        worker = FakeWorker()
        worker.ctx = 2
        sched = self.scheduler(worker)
        req = sched.submit([1, 4, 8], 2, [])
        self.assertEqual(req.out_queue.get(timeout=2), ("done", ("length", 0)))
        self.assert_counts(sched, steps=2, prefill=2, decode=0, output=0)

    def test_failed_batch_is_not_counted(self):
        class BrokenWorker(FakeWorker):
            def wide_step(self, entries):
                raise RuntimeError("mock wide failure")
        sched = self.scheduler(BrokenWorker())
        kind, error = sched.submit([1], 2, []).out_queue.get(timeout=2)
        self.assertEqual(kind, "err")
        self.assertEqual(str(error), "mock wide failure")
        self.assert_counts(sched, steps=0, prefill=0, decode=0, output=0)

    def test_cancel_during_engine_step_counts_position_not_output(self):
        started = threading.Event()
        proceed = threading.Event()

        class BlockedWorker(FakeWorker):
            def wide_step(self, entries):
                started.set()
                if not proceed.wait(timeout=2):
                    raise RuntimeError("test failed to release worker")
                return super().wide_step(entries)

        sched = self.scheduler(BlockedWorker())
        self.addCleanup(proceed.set)
        req = sched.submit([5], 1, [])
        self.assertTrue(started.wait(timeout=2))
        req.cancel_event.set()
        proceed.set()
        self.assert_counts(sched, steps=1, prefill=1, decode=0, output=0)
        kind, status = req.out_queue.get(timeout=1)
        self.assertEqual(kind, "err")
        self.assertIsInstance(status, concurrent.futures.CancelledError)
        self.assertTrue(req.out_queue.empty())

    def test_queued_cancel_unblocks_generation_without_a_native_step(self):
        seen = []

        class RecordingWorker(FakeWorker):
            def wide_step(self, entries):
                seen.extend(entries)
                return super().wide_step(entries)

        sched = self.scheduler(RecordingWorker())
        cancelled = threading.Event()
        cancelled.set()
        result = queue.Queue()

        def consume():
            try:
                outcome = sched.generate_with_reason([5], 1, [], lambda tok: None, cancel_event=cancelled)
            except Exception as err:
                outcome = err
            result.put(outcome)

        threading.Thread(target=consume, daemon=True).start()
        self.assertIsInstance(result.get(timeout=1), concurrent.futures.CancelledError)
        self.assertEqual(seen, [])
        followup = sched.submit([8], 1, [])
        self.assertEqual(followup.out_queue.get(timeout=1), ("tok", 9))
        self.assertEqual(followup.out_queue.get(timeout=1), ("done", ("length", 1)))
        self.assertEqual(len(seen), 1)

    def test_cancelled_consumer_does_not_emit_an_already_queued_token(self):
        sched = self.scheduler()
        req = sched.submit([3], 1, [])
        deadline = time.monotonic() + 1
        while req.out_queue.qsize() < 2 and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertEqual(req.out_queue.qsize(), 2)
        req.cancel_event.set()
        sched.submit = lambda *args, **kwargs: req
        emitted = []
        with self.assertRaises(concurrent.futures.CancelledError):
            sched.generate_with_reason([3], 1, [], emitted.append, cancel_event=req.cancel_event)
        self.assertEqual(emitted, [])

    def test_cancel_wakes_consumer_blocked_without_polling(self):
        in_prefill = threading.Event()
        resume = threading.Event()
        reading = threading.Event()
        timeouts = []

        class BlockedWorker(FakeWorker):
            def wide_step(self, entries):
                in_prefill.set()
                if not resume.wait(timeout=2):
                    raise RuntimeError("test failed to release prefill")
                return super().wide_step(entries)

        class ObservedQueue(queue.Queue):
            def get(self, block=True, timeout=None):
                timeouts.append(timeout)
                reading.set()
                return super().get(block, timeout)

        sched = self.scheduler(BlockedWorker())
        self.addCleanup(resume.set)
        submitted = queue.Queue()
        original_submit = sched.submit

        def submit(*args, **kwargs):
            with sched._cond:
                req = original_submit(*args, **kwargs)
                req.out_queue = ObservedQueue()
                submitted.put(req)
                return req

        sched.submit = submit
        outcome = queue.Queue()
        emitted = []

        def consume():
            try:
                result = sched.generate_with_reason([7, 8], 1, [], emitted.append)
            except Exception as exc:
                result = exc
            outcome.put(result)

        threading.Thread(target=consume, daemon=True).start()
        req = submitted.get(timeout=2)
        self.assertTrue(in_prefill.wait(timeout=2))
        self.assertTrue(reading.wait(timeout=2))
        req.cancel_event.set()
        resume.set()
        self.assertIsInstance(outcome.get(timeout=2), concurrent.futures.CancelledError)
        self.assertEqual(timeouts, [None])
        self.assertEqual(emitted, [])

    def test_admission_prefers_short_prompts_and_bounds_oldest_wait(self):
        admissions = []

        class AdmissionWorker(FakeWorker):
            ctx = 512

            def wide_step(self, entries):
                admissions.append((oldest.slot >= 0, sum(req.slot >= 0 for req in short)))
                return super().wide_step(entries)

        sched = self.scheduler(AdmissionWorker())
        with sched._cond:
            oldest = sched.submit([900] * 257, 1, [])
            short_ids = list(range(16))
            short = [sched.submit([tok], 1, []) for tok in short_ids]
        for tok, req in zip([900, *short_ids], [oldest, *short]):
            self.assertEqual(req.out_queue.get(timeout=2), ("tok", tok + 1))
            self.assertEqual(req.out_queue.get(timeout=2), ("done", ("length", 1)))
        # Check admission itself, since its first W row may also be preempted.
        self.assertEqual(admissions[0], (False, 2))
        self.assertLessEqual(next(n for has_oldest, n in admissions if has_oldest), 8)

    def check_mixed_prefill(self, wide_mtp):
        long_started = threading.Event()
        resume = threading.Event()
        calls = []

        class MixedWorker(FakeWorker):
            slots = 4
            ctx = 512
            mtp = 2

            def wide_step(self, entries):
                calls.append(("W", entries))
                if any(pos == 3 and tok == 700 for _, pos, tok in entries):
                    long_started.set()
                    if not resume.wait(timeout=2):
                        raise RuntimeError("test failed to submit short prompt")
                return super().wide_step(entries)

            def wide_mtp_step(self, entries):
                calls.append(("WM", entries))
                return [list(range(tok + 1, tok + cap + 1)) for _, _, tok, cap in entries]

        worker = MixedWorker()
        worker.wide_mtp = wide_mtp
        sched = self.scheduler(worker)
        self.addCleanup(resume.set)
        with sched._cond:
            long = sched.submit([700] * 257, 1, [])
            decoders = [sched.submit([tok], 160, []) for tok in (10, 20)]
        self.assertTrue(long_started.wait(timeout=2))
        arrival = len(calls)
        short = sched.submit([800] * 16, 1, [])
        resume.set()
        for req, first, count in ((short, 801, 1), (long, 701, 1),
                                  (decoders[0], 11, 160), (decoders[1], 21, 160)):
            for tok in range(first, first + count):
                self.assertEqual(req.out_queue.get(timeout=2), ("tok", tok))
            self.assertEqual(req.out_queue.get(timeout=2), ("done", ("length", count)))
        sched.close()  # Finish recording stats for the final dispatch.

        short_ticks = [i for i, (_, rows) in enumerate(calls)
                       if any(row[0] == short.slot for row in rows)]
        self.assertEqual(len(short_ticks), 16)
        self.assertLessEqual(short_ticks[0] - arrival, 1)
        mixed = calls[short_ticks[0]:short_ticks[-1] + 1]
        prefill = [rows for cmd, rows in mixed if cmd == "W"]
        self.assertEqual(len(prefill), 16)  # short prompt advances on every W
        includes_long = [any(row[0] == long.slot for row in rows) for rows in prefill]
        self.assertGreater(includes_long.count(False), includes_long.count(True))
        for i in range(len(prefill) - 3):
            self.assertTrue(any(includes_long[i:i + 4]), "long prefill starved")

        # Both live decoders must continue across the entire short turn.
        decode_cmd = "WM" if wide_mtp else "W"
        decode_slots = {req.slot for req in decoders}
        decode_ticks = [i for i, (cmd, rows) in enumerate(mixed)
                        if cmd == decode_cmd and decode_slots <= {row[0] for row in rows}]
        self.assertTrue(decode_ticks)
        self.assertLessEqual(decode_ticks[0], 1)
        self.assertLessEqual(len(mixed) - 1 - decode_ticks[-1], 1)
        self.assertTrue(all(b - a <= 2 for a, b in zip(decode_ticks, decode_ticks[1:])))

        # Plain W decoders also get lighter ticks when only a long prefill competes.
        if not wide_mtp:
            before_short = [rows for _, rows in calls[:short_ticks[0]]
                            if decode_slots <= {row[0] for row in rows if row[1] > 0}]
            self.assertTrue(any(all(row[0] != long.slot for row in rows) for rows in before_short))
            self.assertTrue(any(any(row[0] == long.slot for row in rows) for rows in before_short))

        self.assert_counts(sched, steps=len(calls), prefill=257 + 16 + 2, decode=318, output=322)
        wm = [rows for cmd, rows in calls if cmd == "WM"]
        stats = sched.stats()
        self.assertEqual(stats["wide_mtp_steps"], len(wm))
        self.assertEqual(stats["wide_mtp_rows"], sum(len(rows) for rows in wm))
        self.assertEqual(stats["wide_mtp_tokens"], sum(row[3] for rows in wm for row in rows))

    def test_short_prefill_preempts_long_while_plain_decoders_progress(self):
        self.check_mixed_prefill(wide_mtp=False)

    def test_short_prefill_preempts_long_while_batched_mtp_decoders_progress(self):
        self.check_mixed_prefill(wide_mtp=True)


if __name__ == "__main__":
    unittest.main()
