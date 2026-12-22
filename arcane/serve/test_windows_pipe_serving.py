"""Exercise the native Windows pipe path with real Python children on any host."""
import io
import contextlib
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



class EngineReadIdleTimeoutTest(unittest.TestCase):
    """Real children, no model or GPU; drive both direct and threaded readers."""

    @staticmethod
    def modes():
        return [True] if os.name == "nt" else [False, True]

    def worker(self, script, threaded, timeout=0.0):
        popen = subprocess.Popen
        def launch(_command, **kwargs):
            return popen([sys.executable, "-B", "-u", "-c", textwrap.dedent(script)], **kwargs)
        with patch.object(server.subprocess, "Popen", side_effect=launch):
            worker = server.EngineWorker("fixture-engine", None, 0, "", "fixture.gguf", 256, "f16",
                                         engine_read_idle_timeout=timeout)
        def cleanup():
            if worker.proc.poll() is None:
                worker.proc.kill()
                worker.proc.wait(timeout=3)
            worker.close()
        self.addCleanup(cleanup)
        return worker

    def test_idle_config_default_env_override_and_invalid_values(self):
        args = ["--engine-bin", "fake", "--model", "fake.gguf"]
        key = "B70_SERVER_ENGINE_READ_IDLE_TIMEOUT"
        with patch.dict(os.environ):
            os.environ.pop(key, None)
            self.assertEqual(server.build_arg_parser().parse_args(args).engine_read_idle_timeout, 0.0)
            os.environ[key] = "120.5"
            self.assertEqual(server.build_arg_parser().parse_args(args).engine_read_idle_timeout, 120.5)
            self.assertEqual(server.build_arg_parser().parse_args(
                args + ["--engine-read-idle-timeout", "0"]).engine_read_idle_timeout, 0.0)
            for bad in ("", "-1", "nan", "inf", "bad"):
                with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        server.build_arg_parser().parse_args(args + ["--engine-read-idle-timeout=" + bad])
                    os.environ[key] = bad
                    with self.assertRaises(SystemExit):
                        server.build_arg_parser().parse_args(args)

    def test_silent_prefill_retires_live_child_without_client_abort(self):
        script = """
            import sys, time
            print("@@READY slots=1", flush=True)
            assert sys.stdin.readline().strip() == "R"
            print("@@OK", flush=True)
            assert sys.stdin.readline().startswith("F ")
            time.sleep(10)
        """
        for threaded in self.modes():
            with self.subTest(threaded=threaded), patch.object(server, "_FORCE_NON_SELECT_PIPES", threaded):
                worker = self.worker(script, threaded, timeout=0.3)
                pool = server.ReplicaPool([server.ReplicaWorker(0, "0", worker, None)])
                start = time.monotonic()
                with self.assertRaisesRegex(server.WorkerPipeError, "Engine read idle timeout"):
                    worker.generate_with_reason([7], 2, [], lambda _: None)
                self.assertLess(time.monotonic() - start, 3.0)
                self.assertTrue(worker.broken)
                self.assertFalse(worker.ready)
                self.assertIsNotNone(worker.proc.returncode)
                self.assertTrue(pool.all_retired())
                with self.assertRaises(server.WorkerPipeError):
                    worker.encode_text("later request")

    def test_silent_decode_releases_queued_request_and_does_not_drain(self):
        script = """
            import sys, time
            print("@@READY slots=1", flush=True)
            assert sys.stdin.readline().strip() == "R"
            print("@@OK", flush=True)
            assert sys.stdin.readline().startswith("F ")
            print("@@FED 1", flush=True)
            assert sys.stdin.readline().startswith("G ")
            print("@@TOK 11", flush=True)
            time.sleep(10)
        """
        for threaded in self.modes():
            with self.subTest(threaded=threaded), patch.object(server, "_FORCE_NON_SELECT_PIPES", threaded):
                worker = self.worker(script, threaded, timeout=0.3)
                worker._drain_timeout = 5.0
                token = threading.Event()
                failures = {}
                def run_generation():
                    try:
                        worker.generate_with_reason([7], 2, [], lambda _: token.set())
                    except BaseException as error:
                        failures["generation"] = error
                def run_encode():
                    try:
                        worker.encode_text("queued")
                    except BaseException as error:
                        failures["queued"] = error
                a = threading.Thread(target=run_generation, daemon=True)
                b = threading.Thread(target=run_encode, daemon=True)
                a.start()
                try:
                    self.assertTrue(token.wait(2))
                    b.start()
                    a.join(3)
                    b.join(3)
                    self.assertFalse(a.is_alive())
                    self.assertFalse(b.is_alive())
                    self.assertIsInstance(failures.get("generation"), server.WorkerPipeError)
                    self.assertIn("Engine read idle timeout", str(failures["generation"]))
                    self.assertIsInstance(failures.get("queued"), server.WorkerPipeError)
                    self.assertIsNotNone(worker.proc.returncode)
                    self.assertIsNone(worker._drain_deadline)
                    self.assertEqual(worker.recovery_resets, 0)
                finally:
                    if worker.proc.poll() is None:
                        worker.proc.kill()
                        worker.proc.wait(timeout=3)
                    a.join(3)
                    if b.ident is not None:
                        b.join(3)

    def test_startup_exempt_and_each_read_has_a_fresh_idle_budget(self):
        script = """
            import sys, time
            time.sleep(0.65)
            print("@@READY slots=1", flush=True)
            assert sys.stdin.readline().strip() == "R"
            print("@@OK", flush=True)
            assert sys.stdin.readline().startswith("F ")
            print("@@FED 1", flush=True)
            assert sys.stdin.readline().startswith("G ")
            for i in range(6):
                time.sleep(0.12)
                print(f"@@TOK {10+i}", flush=True)
            print("@@DONE 6 0", flush=True)
            assert sys.stdin.readline().strip() == "Q"
        """
        for threaded in self.modes():
            for timeout in (0.0, 0.5):
                with self.subTest(threaded=threaded, timeout=timeout), patch.object(
                        server, "_FORCE_NON_SELECT_PIPES", threaded):
                    worker = self.worker(script, threaded, timeout=timeout)
                    worker._drain_timeout = 0.01
                    tokens = []
                    self.assertEqual(worker.generate_with_reason([7], 6, [], tokens.append), (6, "length"))
                    self.assertEqual(tokens, list(range(10, 16)))
                    self.assertFalse(worker.broken)
                    worker.close()
                    self.assertEqual(worker.proc.returncode, 0)

    def test_recovery_uses_its_own_deadline_not_normal_read_limit(self):
        script = """
            import sys, time
            print("@@READY slots=1", flush=True)
            time.sleep(0.55)
            print("@@DONE 1 0", flush=True)
            assert sys.stdin.readline().strip() == "R"
            print("@@OK", flush=True)
            assert sys.stdin.readline().strip() == "Q"
        """
        for threaded in self.modes():
            with self.subTest(threaded=threaded), patch.object(server, "_FORCE_NON_SELECT_PIPES", threaded):
                worker = self.worker(script, threaded, timeout=0.2)
                worker._drain_timeout = 3.0
                with worker.lock:
                    worker._recover_request(g_pending=True)
                self.assertEqual(worker.recovery_resets, 1)
                self.assertFalse(worker.broken)
                self.assertIsNone(worker._drain_deadline)
                worker.close()
                self.assertEqual(worker.proc.returncode, 0)

if __name__ == "__main__":
    unittest.main()
