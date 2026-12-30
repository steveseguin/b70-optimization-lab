"""Exercise the native Windows pipe path with real Python children on any host."""
import concurrent.futures
import contextlib
import io
import os
import subprocess
import sys
import textwrap
import threading
import time
import unittest
from unittest.mock import patch

import universal_server as server


_ENGINE = r"""
    import sys, time

    def send(data):
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()

    for part in (b"@@C", b"AP g2=1\n@@RE", b"ADY ctx=128 slots=1\n"):
        time.sleep(0.02)
        send(part)
    for line in sys.stdin:
        command = line.strip()
        if command == "R":
            send(b"@@OK\n")
        elif command == "F 7":
            send(b"@@FED 1\n")
        elif command == "G2 2":
            send(b"@@TOK 11\n@@TO")
            time.sleep(0.05)
            send(b"K 12\n@@DONE 2 0\n")
        elif command == "Q":
            sys.exit(0)
        else:
            sys.exit(2)
"""


class WindowsPipeServingTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(server, "_FORCE_NON_SELECT_PIPES", True))
        self.selector = self.enterContext(patch.object(
            server.selectors, "DefaultSelector", side_effect=OSError(10038, "not a socket")))
        self.enterContext(patch.object(server.os, "set_blocking", side_effect=AssertionError("blocking pipe"),
                                       create=True))
        self.children = []
        self.readers = []
        popen = subprocess.Popen
        readers = server._PipeReaders

        def launch(command, **kwargs):
            if command[0] == "fixture-engine":
                command = self.command(self.script)
            child = popen(command, **kwargs)
            self.children.append(child)
            self.addCleanup(self.cleanup_child, child)
            return child

        def track_readers():
            group = readers()
            self.readers.append(group)
            return group

        self.enterContext(patch.object(server.subprocess, "Popen", side_effect=launch))
        self.enterContext(patch.object(server, "_PipeReaders", side_effect=track_readers))

    @staticmethod
    def command(script):
        return [sys.executable, "-B", "-u", "-c", textwrap.dedent(script)]

    @staticmethod
    def cleanup_child(child):
        if child.poll() is None:
            child.kill()
        child.wait()
        for pipe in (child.stdin, child.stdout, child.stderr):
            if pipe is not None:
                pipe.close()

    def assert_reaped(self, reader_count):
        self.selector.assert_not_called()
        self.assertEqual(len(self.children), 1)
        child = self.children[0]
        self.assertIsNotNone(child.returncode)  # poll() alone could reap the child.
        self.assertIsNotNone(child.poll())
        for pipe in (child.stdin, child.stdout, child.stderr):
            if pipe is not None:
                self.assertTrue(pipe.closed)
        self.assertEqual(len(self.readers), 1)
        self.assertEqual(len(self.readers[0].threads), reader_count)
        for thread in self.readers[0].threads:
            self.assertTrue(thread.daemon)
            self.assertFalse(thread.is_alive())

    def worker(self, script=_ENGINE, cancel=None):
        self.script = script
        worker = server.EngineWorker("fixture-engine", None, 0, "", "fixture.gguf", 256, "f16",
                                     startup_cancel=cancel)
        self.addCleanup(worker.close)
        return worker

    def assert_generation(self, worker):
        tokens = []
        self.assertEqual(worker.generate_with_reason([7], 2, [], tokens.append), (2, "length"))
        self.assertEqual(tokens, [11, 12])

    def test_fragmented_startup_generation_and_quit(self):
        worker = self.worker(cancel=threading.Event())
        self.assertTrue(worker.ready)
        self.assertTrue(worker.has_g2)
        self.assertEqual(worker.ctx, 128)
        self.assert_generation(worker)
        worker.close()
        self.assert_reaped(1)
        self.assertEqual(worker.proc.returncode, 0)

    def test_cancel_generation_then_generate_again_on_same_child(self):
        worker = self.worker(r"""
            import sys
            print("@@CAP g2=1 cancel=1\n@@READY ctx=128 slots=1", flush=True)
            def expect(line):
                if sys.stdin.readline().strip() != line:
                    sys.exit(3)
            expect("KP 7")
            print("@@FED 1 10 0.1", flush=True)
            expect("G2 8")
            print("@@TOK 10", flush=True)
            expect("X")
            # A late token already in flight must not reach the next request.
            print("@@TOK 13\n@@DONE 2 1 reason=cancelled", flush=True)
            expect("KP 7")
            print("@@FED 1 11 0.1", flush=True)
            expect("G2 2")
            print("@@TOK 11\n@@TOK 12\n@@DONE 2 1", flush=True)
            expect("Q")
        """)
        if os.name != "nt":  # force the Windows writer as well as the reader
            worker._pipe_writer = server._PipeWriter(worker._in_fd)
        worker._stall_timeout = worker._drain_timeout = 2
        cancel, seen = threading.Event(), []

        def interrupt(tid):
            seen.append(tid)
            cancel.set()

        with self.assertRaises(concurrent.futures.CancelledError):
            worker.generate_with_reason([7], 8, [], interrupt, cancel_event=cancel)
        self.assertEqual(seen, [10])
        self.assert_generation(worker)
        worker.close()
        self.assert_reaped(1)
        self.assertFalse(worker._pipe_writer._thread.is_alive())
        self.assertEqual(worker.proc.returncode, 0)

    def test_cancel_silent_startup(self):
        cancel = threading.Event()
        timer = threading.Timer(0.1, cancel.set)
        self.addCleanup(timer.cancel)
        start = time.monotonic()
        timer.start()
        with self.assertRaises(server._StartupCancelled):
            self.worker("import time; time.sleep(10)", cancel)
        self.assertLess(time.monotonic() - start, 1.5)
        self.assert_reaped(1)

    def test_failed_callback_drains_then_resets_before_next_request(self):
        worker = self.worker()
        worker._drain_timeout = 2

        def disconnect(token):
            raise BrokenPipeError("client left")

        with self.assertRaisesRegex(BrokenPipeError, "client left"):
            worker.generate_with_reason([7], 2, [], disconnect)
        self.assertEqual(worker.recovery_resets, 1)
        self.assertFalse(worker.broken)
        self.assertIsNone(worker._drain_deadline)
        self.assert_generation(worker)
        worker.close()
        self.assert_reaped(1)

    def test_stalled_drain_retires_worker(self):
        worker = self.worker(r"""
            import sys, time
            sys.stdout.buffer.write(b"@@READY\n@@DO")
            time.sleep(10)
        """)
        worker._drain_timeout = 0.1
        start = time.monotonic()
        with worker.lock:
            worker._recover_request(g_pending=True)
        self.assertLess(time.monotonic() - start, 1.5)
        self.assertTrue(worker.broken)
        self.assertFalse(worker.ready)
        self.assertIsNone(worker._drain_deadline)
        self.assert_reaped(1)

    def test_stalled_drain_after_f_rejection_preserves_request_error(self):
        worker = self.worker(r"""
            import sys, time
            print("@@READY", flush=True)
            while True:
                line = sys.stdin.readline()
                if not line:
                    break
                if line.strip() == "R":
                    sys.stdout.buffer.write(b"@@OK\n")
                    sys.stdout.buffer.flush()
                elif line.startswith("F "):
                    sys.stdout.buffer.write(b"@@ERR Context limit exceeded (pos=512 >= n_ctx=512)\n")
                    sys.stdout.buffer.flush()
                    time.sleep(10)
        """)
        worker._drain_timeout = 0.1
        start = time.monotonic()
        with self.assertRaisesRegex(server.ContextLengthExceeded, "effective context length"):
            worker.generate_with_reason([7], 2, [], lambda _tok: None)
        self.assertLess(time.monotonic() - start, 1.5)
        self.assertTrue(worker.broken)
        self.assertFalse(worker.ready)
        self.assertIsNone(worker._drain_deadline)
        self.assert_reaped(1)

    def test_expired_deadline_applies_to_read_ahead(self):
        worker = self.worker(r"""
            import sys
            print("@@READY")
            sys.stdin.readline()
            sys.stdout.buffer.write(b"@@OK\n")
            sys.stdin.readline()
        """)
        worker._write_all(b"R\n")
        self.assertEqual(worker._read_pipe(1), b"@")
        worker._drain_deadline = time.monotonic() - 1
        with self.assertRaisesRegex(TimeoutError, "^Engine drain timed out$"):
            worker._read_pipe(1)
        worker._drain_deadline = None
        self.assertEqual(worker._readline_bytes(), b"@OK\n")
        worker.close()
        self.assert_reaped(1)

    def test_eof_before_ready_with_partial_line(self):
        with self.assertRaisesRegex(RuntimeError, "exited before @@READY"):
            self.worker("import sys; sys.stdout.write('@@CA')")
        self.assert_reaped(1)

    def test_eof_after_ready(self):
        worker = self.worker("print('@@READY')")
        with self.assertRaisesRegex(server.WorkerPipeError, "b70_engine stdout closed"):
            worker._read_pipe(4096)
        self.assertTrue(worker.broken)
        worker.close()
        self.assert_reaped(1)

    def test_eof_during_drain(self):
        worker = self.worker("print('@@READY')")
        worker._drain_deadline = time.monotonic() + 2
        with self.assertRaisesRegex(EOFError, "Engine terminated during drain"):
            worker._read_pipe(4096)
        worker.close()
        self.assert_reaped(1)

    def test_video_drains_both_streams(self):
        command = self.command("""
            import sys
            for _ in range(16):
                sys.stdout.buffer.write(b"x" * 32768)
                sys.stderr.buffer.write(b"m" * 4096)
        """)
        spool = io.BytesIO()
        with patch.object(server, "_VIDEO_TIMEOUT", 3):
            metadata = server._video_pipe(command, spool, 524288)
        self.assertEqual(metadata, b"m" * 65536)
        self.assertEqual(spool.getvalue(), b"x" * 524288)
        self.assert_reaped(2)

    def test_video_metadata_overflow(self):
        command = self.command("import sys, time; sys.stderr.buffer.write(b'm' * 65537); time.sleep(10)")
        with self.assertRaisesRegex(ValueError, "^Excess video metadata$"):
            server._video_pipe(command, io.BytesIO(), 10)
        self.assert_reaped(2)

    def test_video_data_overflow(self):
        command = self.command("import sys, time; sys.stdout.buffer.write(b'x' * 11); time.sleep(10)")
        spool = io.BytesIO()
        with self.assertRaisesRegex(ValueError, "^Excess video data$"):
            server._video_pipe(command, spool, 10)
        self.assertLessEqual(len(spool.getvalue()), 10)
        self.assert_reaped(2)

    def test_video_timeout(self):
        with patch.object(server, "_VIDEO_TIMEOUT", 0.1), self.assertRaises(subprocess.TimeoutExpired):
            server._video_pipe(self.command("import time; time.sleep(10)"), io.BytesIO(), 10)
        self.assert_reaped(2)

    def test_video_timeout_waiting_after_both_pipes_close(self):
        command = self.command("import os, time; os.close(1); os.close(2); time.sleep(10)")
        with patch.object(server, "_VIDEO_TIMEOUT", 0.3), self.assertRaises(subprocess.TimeoutExpired):
            server._video_pipe(command, io.BytesIO(), 10)
        self.assert_reaped(2)

    def test_video_spool_failure(self):
        command = self.command("import time; print('data'); time.sleep(10)")
        spool = io.BytesIO()
        spool.close()
        with self.assertRaisesRegex(ValueError, "closed file"):
            server._video_pipe(command, spool, 10)
        self.assert_reaped(2)

    def test_video_nonzero_exit(self):
        with self.assertRaisesRegex(ValueError, "Video decoder failed"):
            server._video_pipe(self.command("raise SystemExit(3)"), io.BytesIO(), 10)
        self.assert_reaped(2)

    def test_worker_close_is_bounded_when_descendant_inherits_stdout(self):
        # The direct child can exit successfully while a descendant still
        # owns the write end. Reaping the engine does not imply pipe EOF.
        worker = self.worker(r"""
            import subprocess, sys
            subprocess.Popen([sys.executable, "-c", "import time; time.sleep(4)"],
                             stdin=subprocess.DEVNULL, stdout=sys.stdout,
                             stderr=subprocess.DEVNULL)
            print("@@READY", flush=True)
            sys.stdin.readline()
        """)
        started = time.monotonic()
        try:
            with contextlib.redirect_stderr(io.StringIO()) as log:
                worker.close()
            elapsed = time.monotonic() - started
            print(f"inherited engine stdout retirement: {elapsed:.3f}s")
            self.assertLess(elapsed, 1.5)
            self.assertIn("retaining private pipe descriptor", log.getvalue())
            self.assertIsNotNone(worker.proc.returncode)
            self.assertTrue(worker.proc.stdout.closed)
            self.assertFalse(worker.lock.locked())
        finally:
            # The harmless fixture descendant exits on its own; do not leave
            # even this synthetic reader running when the test ends.
            for group in self.readers:
                for thread in group.threads:
                    thread.join(timeout=6)
        self.assert_reaped(1)

    def test_video_timeout_is_bounded_when_descendant_inherits_both_pipes(self):
        command = self.command(r"""
            import subprocess, sys
            subprocess.Popen([sys.executable, "-c", "import time; time.sleep(4)"],
                             stdin=subprocess.DEVNULL, stdout=sys.stdout, stderr=sys.stderr)
        """)
        started = time.monotonic()
        try:
            with patch.object(server, "_VIDEO_TIMEOUT", 1.0), \
                    contextlib.redirect_stderr(io.StringIO()) as log, \
                    self.assertRaises(subprocess.TimeoutExpired):
                server._video_pipe(command, io.BytesIO(), 10)
            elapsed = time.monotonic() - started
            print(f"inherited video stdout/stderr timeout: {elapsed:.3f}s")
            self.assertLess(elapsed, 2.4)
            self.assertIn("retaining private pipe descriptor", log.getvalue())
        finally:
            for group in self.readers:
                for thread in group.threads:
                    thread.join(timeout=6)
        self.assert_reaped(2)


class PipeReaderOwnershipTest(unittest.TestCase):
    def test_abandoned_reader_owns_its_descriptor_until_read_returns(self):
        # Keep the writer open, like an inherited stdout handle. Prove close
        # returns while the OS read remains blocked, not just after EOF.
        rd, wr = os.pipe()
        readers = server._PipeReaders()
        entered, closed = threading.Event(), threading.Event()
        observed = []
        real_read = os.read

        def observe(fd, size):
            observed.append(fd)
            entered.set()
            return real_read(fd, size)

        def close():
            readers.close()
            closed.set()

        closer = threading.Thread(target=close, daemon=True)
        try:
            with patch.object(server.os, "read", side_effect=observe):
                readers.start(rd)
                self.assertTrue(entered.wait(2))
                with contextlib.redirect_stderr(io.StringIO()) as log:
                    closer.start()
                    self.assertTrue(closed.wait(1.5), "retirement waited for unrelated writer")
                self.assertIn("retaining private pipe descriptor", log.getvalue())
                self.assertTrue(readers.threads[0].is_alive())
                owned = observed[0]
                self.assertNotEqual(owned, rd)
                os.close(rd)
                rd = None
                os.fstat(owned)
                fresh_rd, fresh_wr = os.pipe()
                try:
                    os.write(fresh_wr, b"safe")
                    self.assertEqual(real_read(fresh_rd, 4), b"safe")
                finally:
                    os.close(fresh_rd)
                    os.close(fresh_wr)
        finally:
            os.close(wr)
            if rd is not None:
                os.close(rd)
            for thread in readers.threads:
                thread.join(timeout=3)
            if closer.ident is not None:
                closer.join(timeout=3)
        self.assertFalse(readers.threads[0].is_alive())
        self.assertTrue(readers.chunks.empty())
        with self.assertRaises(OSError):
            os.fstat(owned)


class PipeWriterFinalDeadlineTest(unittest.TestCase):
    """Deterministic synthetic-clock tests for #571 final-write deadline race."""

    def test_blocked_final_write_past_deadline_poisons_and_times_out_even_when_caller_wakes_late(self):
        rd, wr = os.pipe()
        now = [0.05]
        write_finished = threading.Event()
        real_write = os.write

        writer = server._PipeWriter(wr, clock=lambda: now[0])

        def delayed_final_write(fd, buf):
            if fd == writer._fd:
                # Writer entered os.write before deadline (0.10 <= 0.15), then blocked until 0.16 > 0.15.
                n = real_write(fd, buf)
                now[0] = 0.16
                return n
            return real_write(fd, buf)

        orig_future = server.concurrent.futures.Future

        class LateWakeFuture(orig_future):
            def set_exception(self, exception):
                super().set_exception(exception)
                write_finished.set()

            def set_result(self, result):
                super().set_result(result)
                write_finished.set()

            def result(self, timeout=None):
                # Force caller to resume at t=0.17 AFTER writer already completed and resolved the future.
                assert write_finished.wait(2.0), "writer did not finish"
                now[0] = 0.17
                return super().result(timeout=0.0)

        try:
            with patch.object(server.os, "write", side_effect=delayed_final_write), \
                    patch.object(server.concurrent.futures, "Future", LateWakeFuture):
                with self.assertRaisesRegex(TimeoutError, "stdin write timed out"):
                    writer.write(b"R\n", deadline=0.15)
            self.assertTrue(writer._poisoned)
            self.assertEqual(writer._last_write_finish_ts, 0.16)
            # Poisoned writer must reject any subsequent command.
            with self.assertRaises(BrokenPipeError):
                writer.write(b"R\n", deadline=1.0)
        finally:
            os.close(wr)
            writer.close()
            os.close(rd)
        self.assertFalse(writer._thread.is_alive())

    def test_on_time_final_write_succeeds_even_when_caller_wakes_after_deadline(self):
        rd, wr = os.pipe()
        now = [0.05]
        write_finished = threading.Event()
        real_write = os.write

        writer = server._PipeWriter(wr, clock=lambda: now[0])

        def on_time_final_write(fd, buf):
            if fd == writer._fd:
                # Final os.write completes at 0.14 <= deadline 0.15.
                n = real_write(fd, buf)
                now[0] = 0.14
                return n
            return real_write(fd, buf)

        orig_future = server.concurrent.futures.Future

        class LateWakeFuture(orig_future):
            def set_result(self, result):
                super().set_result(result)
                write_finished.set()

            def set_exception(self, exception):
                super().set_exception(exception)
                write_finished.set()

            def result(self, timeout=None):
                # Caller wakes late at 0.17 > 0.15 after writer already finished on time at 0.14.
                assert write_finished.wait(2.0), "writer did not finish"
                now[0] = 0.17
                return super().result(timeout=0.0)

        try:
            with patch.object(server.os, "write", side_effect=on_time_final_write), \
                    patch.object(server.concurrent.futures, "Future", LateWakeFuture):
                writer.write(b"R\n", deadline=0.15)
            self.assertFalse(writer._poisoned)
            self.assertEqual(writer._last_write_finish_ts, 0.14)
            # Healthy writer remains reusable for subsequent writes.
            now[0] = 0.20
            writer.write(b"Q\n", deadline=1.0)
            self.assertEqual(os.read(rd, 16), b"R\nQ\n")
        finally:
            os.close(wr)
            writer.close()
            os.close(rd)
        self.assertFalse(writer._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
