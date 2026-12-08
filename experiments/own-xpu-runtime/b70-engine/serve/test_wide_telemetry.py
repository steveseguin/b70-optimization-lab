"""CPU scheduler tests; no engine process, model, or accelerator required."""
import concurrent.futures
import queue
import threading
import time
import unittest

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


if __name__ == "__main__":
    unittest.main()
