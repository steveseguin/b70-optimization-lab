"""Real anonymous subprocess pipes, with no model, GPU, or FFmpeg dependency."""
import subprocess
import sys
import threading
import time
import unittest

from universal_server import EngineWorker, _StartupCancelled


class EnginePipeWaitTests(unittest.TestCase):
    def worker(self, script):
        child = subprocess.Popen([sys.executable, "-u", "-c", script],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.addCleanup(child.__exit__, None, None, None)
        self.addCleanup(child.kill)
        worker = EngineWorker.__new__(EngineWorker)
        worker._out_fd = child.stdout.fileno()
        worker._rx_buf = bytearray()
        worker._startup_cancel = threading.Event()
        worker._drain_deadline = None
        worker.ready = False
        return worker, child

    def test_startup_keeps_fragmented_ready_and_next_line(self):
        worker, child = self.worker(
            "import sys, time; "
            "sys.stdout.buffer.write(b'@@REA'); time.sleep(0.08); "
            "sys.stdout.buffer.write(b'DY\\n@@NEXT\\n')")
        # Also bound this positive test so a regression does not hang the suite.
        timer = threading.Timer(3, worker._startup_cancel.set)
        timer.start()
        self.addCleanup(timer.join)
        self.addCleanup(timer.cancel)
        self.assertEqual(worker._readline_bytes(), b"@@READY\n")
        worker._startup_cancel = None
        self.assertEqual(worker._readline_bytes(), b"@@NEXT\n")
        self.assertEqual(child.wait(timeout=3), 0)
        self.assertEqual(worker._readline_bytes(), b"")

    def test_startup_cancel_wakes_while_child_keeps_pipe_open(self):
        worker, child = self.worker("import sys; sys.stdin.buffer.read(1)")
        timer = threading.Timer(0.05, worker._startup_cancel.set)
        timer.start()
        self.addCleanup(timer.join)
        self.addCleanup(timer.cancel)
        with self.assertRaises(_StartupCancelled):
            worker._readline_bytes()
        self.assertIsNone(child.poll())

    def test_partial_line_does_not_extend_recovery_deadline(self):
        worker, child = self.worker(
            "import sys; sys.stdout.buffer.write(b'@@DO'); sys.stdin.buffer.read(1)")
        self.assertEqual(worker._read_pipe(32), b"@@DO")
        worker._rx_buf.extend(b"@@DO")
        worker._startup_cancel = None
        worker._drain_deadline = time.monotonic() + 0.08
        with self.assertRaisesRegex(TimeoutError, "Engine drain timed out"):
            worker._readline_bytes()
        self.assertEqual(worker._rx_buf, b"@@DO")
        self.assertIsNone(child.poll())

    def test_recovery_drains_final_data_before_classifying_eof(self):
        worker, child = self.worker("import sys; sys.stdout.buffer.write(b'@@DONE\\n')")
        worker._startup_cancel = None
        worker._drain_deadline = time.monotonic() + 3
        self.assertEqual(worker._readline_bytes(), b"@@DONE\n")
        self.assertEqual(child.wait(timeout=3), 0)
        with self.assertRaisesRegex(EOFError, "Engine terminated during drain"):
            worker._readline_bytes()


if __name__ == "__main__":
    unittest.main()
