"""Single-slot queue regressions for #565. No GPU or weights required."""
import concurrent.futures
import contextlib
import hashlib
import io
import json
import os
import select
import socket
import struct
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

import test_universal_server as fixtures
import universal_server as server


class SingleSlotProgressTest(unittest.TestCase):
    def setUp(self):
        self.fake = fixtures.SingleSlotServerTest()
        self.fake.setUp()
        self.engine = self.fake.engine
        self.engine._drain_timeout = 15

    def test_abort_can_drain_longer_than_timeout_while_tokens_arrive(self):
        now = [0]
        self.fake.overrides[b"G2"] = b"@@TOK 65"

        def next_batch(size):
            now[0] += 1
            return b"@@TOK 65\n" if now[0] < 16 else b"@@DONE 16 16000\n"

        with patch.object(server.time, "monotonic", lambda: now[0]), \
                patch.object(self.engine, "_read_pipe", next_batch):
            with self.assertRaises(BrokenPipeError):
                self.engine.generate_with_reason([65], 16, [], Mock(side_effect=BrokenPipeError))
        self.assertEqual(now[0], 16)
        self.assertFalse(self.fake.pool.all_retired())
        self.assertEqual(self.engine.recovery_resets, 1)
        self.fake.overrides.clear()
        output = []
        self.engine.generate([66], 1, [], output.append)
        self.assertEqual(output, [66])

    def test_malformed_or_excess_tokens_cannot_extend_drain_forever(self):
        for token, expected_reads in ((b"@@TOK bad", 2), (b"@@TOK 1", 3)):
            with self.subTest(token=token):
                self.engine.ready, self.engine.broken = True, False
                now = [0]

                def read():
                    now[0] += 10
                    if now[0] > 30:
                        return [b"@@DONE 4 0"]
                    return [token]

                with self.engine.lock, patch.object(server.time, "monotonic", lambda: now[0]), \
                        patch.object(self.engine, "_read_lines_batch", read), \
                        contextlib.redirect_stderr(io.StringIO()) as log:
                    self.engine._recover_request(g_pending=True, remaining_tokens=1)
                self.assertEqual(now[0], expected_reads * 10)
                self.assertIn("TimeoutError", log.getvalue())
                self.assertTrue(self.engine.broken)
                self.assertIsNone(self.engine._drain_deadline)

    def test_disconnected_http_waiter_skips_generation(self):
        handler = server.make_http_handler(self.fake.pool, self.fake.tok, "native", "mock", ["0"], 0)
        for stream in (False, True):
            # socketpair() is TCP on Windows. A graceful FIN is indistinguishable
            # from SHUT_WR there; #609 deliberately tolerates that EOF. Exercise
            # a real abortive TCP close on both platforms instead.
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                peer = socket.create_connection(listener.getsockname(), timeout=2)
                client, _ = listener.accept()
            with self.subTest(stream=stream), client, peer, concurrent.futures.ThreadPoolExecutor(1) as executor:
                h = handler.__new__(handler)
                raw = json.dumps({"prompt": "A", "stream": stream}).encode()
                h.path, h.connection = "/v1/completions", client
                h.rfile, h.wfile = io.BytesIO(raw), io.BytesIO()
                h.headers = {"Content-Length": str(len(raw))}
                h.send_response = h.send_header = h.end_headers = Mock()
                reserved = threading.Event()
                acquire = self.fake.pool.acquire

                def reserve(*args, **kwargs):
                    replica = acquire(*args, **kwargs)
                    reserved.set()
                    return replica

                with patch.object(self.fake.pool, "acquire", reserve), self.engine.lock:
                    pending = executor.submit(h.do_POST)
                    self.assertTrue(reserved.wait(2))
                    peer.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                                    struct.pack("HH" if os.name == "nt" else "ii", 1, 0))
                    peer.close()
                    # Wait for the RST to become observable without consuming it.
                    readable, _, exceptional = select.select([client], [], [client], 2)
                    self.assertTrue(readable or exceptional)
                pending.result(timeout=2)
                h.send_response.assert_not_called()
                self.assertEqual(self.fake.replica.in_flight, 0)
                self.assertNotIn(b"R", self.fake.commands)
                self.assertTrue(self.engine.ready)

    def test_listener_shutdown_does_not_cancel_waiting_response(self):
        client, peer = socket.socketpair()
        with client, peer:
            listener = Mock(closing_clients=True)
            cancel = server._StreamCancel(client, listener)
            client.shutdown(socket.SHUT_RD)
            output = []
            self.engine.generate_with_reason([65], 1, [], output.append, cancel_event=cancel)
            self.assertEqual(output, [65])
            self.assertFalse(cancel.disconnected)

    def test_reply_timeout_renews_only_at_frame_boundary(self):
        self.engine._stall_timeout = 10
        # Neither a short read nor a partial line grants another interval.
        with patch.object(server.time, "monotonic", side_effect=[1, 20]), \
                patch.object(self.engine, "_read_direct_pipe", side_effect=[b"@@F", b"ED", b" 1\n", b"@@D"]):
            for deadline in (11, 11, None, 30):
                self.engine._read_pipe(8)
                self.assertEqual(self.engine._reply_deadline, deadline)


class SingleSlotStallTest(unittest.TestCase):
    def test_stall_timeout_configuration(self):
        args = ["--engine-bin", "fake", "--model", "fake.gguf"]
        with patch.dict(os.environ, B70_SERVER_STALL_TIMEOUT="75"):
            parser = server.build_arg_parser()
            parsed = parser.parse_args(args)
            self.assertEqual(parsed.stall_timeout, 75)
            self.assertIsNone(parsed.prefill_stall_timeout)
            self.assertEqual(parser.parse_args(args + ["--stall-timeout", "90"]).stall_timeout, 90)
            self.assertEqual(parser.parse_args(args + ["--prefill-stall-timeout", "900"]).prefill_stall_timeout, 900)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(args + ["--stall-timeout", "nan"])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(args + ["--prefill-stall-timeout", "0"])
        with patch.dict(os.environ, B70_PREFILL_STALL_TIMEOUT="600"):
            parser = server.build_arg_parser()
            self.assertEqual(parser.parse_args(args).prefill_stall_timeout, 600)
            self.assertEqual(parser.parse_args(args + ["--prefill-stall-timeout", "420"]).prefill_stall_timeout, 420)

    def test_separate_prefill_stall_budget_allows_long_prefill_while_catching_decode_stall(self):
        """#568: healthy prefill exceeding decode stall budget completes & next request succeeds,
        while a decode stall still trips promptly at the shorter decode budget."""
        for cancel_cap in (False, True):
            with self.subTest(cancel_cap=cancel_cap):
                child = subprocess.Popen([sys.executable, "-u", "-c", """
import sys, time
cancel = sys.argv[1] == "1"
print("@@CAP g2=1" + (" cancel=1" if cancel else ""), flush=True)
print("@@READY ctx=65536 slots=1", flush=True)
req = 0
for raw in sys.stdin:
    line = raw.strip()
    if line == "Q":
        break
    if line == "R":
        print("@@OK", flush=True)
    elif line.startswith("F ") or line.startswith("KP "):
        req += 1
        if req == 1:
            time.sleep(0.42)  # exceeds 0.18s decode stall_timeout, within 1.5s prefill_stall_timeout
        print("@@FED 2 101 10.0", flush=True)
    elif line.startswith("G2 ") or line.startswith("G "):
        if req <= 2:
            print(f"@@TOK {100 + req}", flush=True)
            print(f"@@TOK {200 + req}", flush=True)
            print("@@DONE 2 5.0", flush=True)
        else:
            print("@@TOK 301", flush=True)
            time.sleep(5)  # stall during decode
""", "1" if cancel_cap else "0"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
                with child, patch.object(server.subprocess, "Popen", return_value=child):
                    pool = fixtures.spawn(["0"], stall_timeout=0.18, prefill_stall_timeout=1.5)
                    engine = pool.primary.engine
                    self.assertEqual(engine._stall_timeout, 0.18)
                    self.assertEqual(engine._prefill_stall_timeout, 1.5)
                    with contextlib.closing(pool), contextlib.redirect_stderr(io.StringIO()) as log:
                        out1 = []
                        engine.generate([11, 12], 4, [], out1.append)
                        self.assertEqual(out1, [101, 201])
                        self.assertFalse(pool.all_retired())

                        out2 = []
                        engine.generate([13, 14], 4, [], out2.append)
                        self.assertEqual(out2, [102, 202])
                        self.assertFalse(pool.all_retired())

                        started = time.monotonic()
                        out3 = []
                        with self.assertRaisesRegex(server.WorkerPipeError, "timed out"):
                            engine.generate([15, 16], 4, [], out3.append)
                        elapsed = time.monotonic() - started
                        self.assertEqual(out3, [301])
                        # Must trip near the 0.18s decode budget, well below the 1.5s prefill budget.
                        self.assertLess(elapsed, 0.9)
                        self.assertTrue(pool.all_retired())
                        err_log = log.getvalue()
                        self.assertIn("stalled for 0.18s", err_log)
                        self.assertIn("phase=decode", err_log)
                        self.assertIn("cmd=G2", err_log)

    def test_truly_stalled_prefill_retires_and_queued_caller_never_consumes_late_reply(self):
        """#568: prefill exceeding prefill_stall_timeout retires cleanly with phase/cmd/timeout log,
        and a queued caller gets WorkerPipeError rather than consuming any late @@FED/@@TOK."""
        for cancel_cap in (False, True):
            with self.subTest(cancel_cap=cancel_cap):
                child = subprocess.Popen([sys.executable, "-u", "-c", """
import sys, time
cancel = sys.argv[1] == "1"
print("@@CAP g2=1" + (" cancel=1" if cancel else ""), flush=True)
print("@@READY ctx=65536 slots=1", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if line == "Q":
        break
    if line == "R":
        print("@@OK", flush=True)
    elif line.startswith("F ") or line.startswith("KP "):
        time.sleep(0.9)  # exceeds 0.35s prefill_stall_timeout, then attempts a late reply
        try:
            print("@@FED 2 999 900.0", flush=True)
            print("@@TOK 999", flush=True)
            print("@@DONE 1 1.0", flush=True)
        except BrokenPipeError:
            pass
        time.sleep(5)
""", "1" if cancel_cap else "0"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
                with child, patch.object(server.subprocess, "Popen", return_value=child):
                    pool = fixtures.spawn(["0"], stall_timeout=0.15, prefill_stall_timeout=0.35)
                    engine = pool.primary.engine
                    entered = threading.Event()
                    queued = threading.Event()

                    def queued_peer():
                        self.assertTrue(entered.wait(2))
                        queued.set()
                        return engine.encode_text("SECRET_USER_PROMPT")

                    with contextlib.closing(pool), concurrent.futures.ThreadPoolExecutor(1) as executor, \
                            contextlib.redirect_stderr(io.StringIO()) as log:
                        orig_write = engine._write_all_guarded if cancel_cap else engine._write_all

                        def notify_write(*args, **kwargs):
                            if engine.lock.locked():
                                entered.set()
                                self.assertTrue(queued.wait(2))
                            return orig_write(*args, **kwargs)

                        target_attr = "_write_all_guarded" if cancel_cap else "_write_all"
                        with patch.object(engine, target_attr, notify_write):
                            started = time.monotonic()
                            peer = executor.submit(queued_peer)
                            with self.assertRaisesRegex(server.WorkerPipeError, "timed out"):
                                engine.generate([42, 43], 4, [], lambda _: None)
                            with self.assertRaises(server.WorkerPipeError):
                                peer.result(timeout=2)
                        elapsed = time.monotonic() - started
                        self.assertGreaterEqual(elapsed, 0.30)
                        self.assertLess(elapsed, 1.5)
                        self.assertTrue(pool.all_retired())
                        self.assertFalse(engine.lock.locked())
                        self.assertIsNotNone(child.returncode)
                        err_log = log.getvalue()
                        self.assertIn("stalled for 0.35s", err_log)
                        self.assertIn("phase=prefill", err_log)
                        self.assertIn("cmd=KP" if cancel_cap else "cmd=F", err_log)
                        self.assertNotIn("SECRET_USER_PROMPT", err_log)

    def test_unresponsive_worker_releases_queued_tokenizer(self):
        for phase, threaded in (("prefill", False), ("decode", True), ("write", False)):
            with self.subTest(phase=phase), patch.object(server, "_FORCE_NON_SELECT_PIPES", threaded):
                self.check_stall(phase)

    def check_stall(self, phase):
        # A real child keeps both ends open. The sleep bounds a broken test.
        child = subprocess.Popen([sys.executable, "-u", "-c", """
import sys, time
print("@@CAP g2=1")
print("@@READY ctx=65536 slots=1")
if sys.argv[1] != "write":
    sys.stdin.readline()
    print("@@OK")
    sys.stdin.readline()
    print("@@FE" if sys.argv[1] == "prefill" else "@@FED 1\\n@@TOK 1\\n@@DO", end="", flush=True)
time.sleep(5)
""", phase], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        with child, patch.object(server.subprocess, "Popen", return_value=child):
            pool = fixtures.spawn(["0"], stall_timeout=0.15)
            engine = pool.primary.engine
            sending = threading.Event()
            queued = threading.Event()

            def waiter():
                self.assertTrue(sending.wait(2))
                queued.set()
                return engine.encode_text("B")

            with contextlib.closing(pool), concurrent.futures.ThreadPoolExecutor(1) as executor, \
                    contextlib.redirect_stderr(io.StringIO()) as log:
                write = engine._write_all

                def send(data):
                    self.assertTrue(engine.lock.locked())
                    sending.set()
                    self.assertTrue(queued.wait(2))
                    write(data)

                with patch.object(engine, "_write_all", send):
                    started = time.monotonic()
                    peer = executor.submit(waiter)
                    with self.assertRaisesRegex(server.WorkerPipeError, "timed out"):
                        engine.generate([12345] * 50000 if phase == "write" else [65], 2, [], lambda _: None)
                    with self.assertRaises(server.WorkerPipeError):
                        peer.result(timeout=2)
                elapsed = time.monotonic() - started
                print(f"stall phase={phase} budget=0.15s elapsed={elapsed:.3f}s")
                self.assertLess(elapsed, 3.0)
                self.assertTrue(pool.all_retired())
                self.assertFalse(engine.lock.locked())
                self.assertIsNotNone(child.returncode)
                expected = "stdin write" if phase == "write" else "stdout reply"
                self.assertIn(f"engine {expected} stalled", log.getvalue())


class CloseQuitTimeoutTest(unittest.TestCase):
    def test_close_quit_write_timeout_does_not_recurse(self):
        fake = fixtures.SingleSlotServerTest()
        fake.setUp()
        self.addCleanup(fake.doCleanups)
        engine = fake.engine
        engine._stall_timeout = 300.0
        proc = Mock()
        proc.poll.return_value = None
        proc.returncode = 0
        proc.pid = 4242
        engine.proc = proc
        engine._in_fd = 99
        engine._pipe_readers = None
        calls = []
        with patch.object(server.os, "write", side_effect=BlockingIOError), \
                patch.object(server.selectors, "DefaultSelector") as sel_cls, \
                patch.object(engine, "_stalled", side_effect=AssertionError("must not recurse into _stalled")), \
                patch.object(engine, "_close_locked", wraps=engine._close_locked) as spy_close, \
                patch.object(server.time, "monotonic", side_effect=lambda: (calls.append(1) or len(calls) * 100.0)):
            sel = sel_cls.return_value.__enter__.return_value
            sel.select.return_value = []
            engine._close_locked(abort=False)
        self.assertEqual(spy_close.call_count, 1)
        proc.terminate.assert_called_once()


@unittest.skipUnless(os.name == "nt", "real Windows anonymous pipes")
class WindowsStdinDeadlineTest(unittest.TestCase):
    def spawn_child(self, program, timeout):
        child = subprocess.Popen([sys.executable, "-u", "-c", program],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.addCleanup(self.reap_child, child)
        with patch.object(server.subprocess, "Popen", return_value=child):
            pool = fixtures.spawn(["0"], stall_timeout=timeout)
        self.addCleanup(pool.close)
        return child, pool

    @staticmethod
    def reap_child(child):
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3)
        child.stdin.close()
        child.stdout.close()

    def test_large_fragmented_commands_and_repeated_small_writes(self):
        child, pool = self.spawn_child("""
import hashlib, sys, time
print("@@READY ctx=65536 slots=1")
pending = bytearray()
while True:
    part = sys.stdin.buffer.read1(4096)
    if not part:
        break
    pending.extend(part)
    while b"\\n" in pending:
        line, _, tail = pending.partition(b"\\n")
        pending = bytearray(tail)
        if line == b"Q":
            sys.exit(0)
        print("@@HASH " + hashlib.sha256(line).hexdigest(), flush=True)
    if pending:
        time.sleep(.001)
""", 3)
        engine = pool.primary.engine
        writer = engine._pipe_writer
        self.assertIsNotNone(writer)
        with engine.lock:
            commands = [b"F " + b"12345 " * 50000 + b"\n"] + [
                f"E {i}\n".encode("ascii") for i in range(100)
            ]
            for wire in commands:
                engine._write_all(wire)
                self.assertEqual(engine._readline_bytes().strip(),
                                 b"@@HASH " + hashlib.sha256(wire[:-1]).hexdigest().encode())
                self.assertIs(engine._pipe_writer, writer)
        pool.close()
        self.assertEqual(child.returncode, 0)
        self.assertFalse(writer._thread.is_alive())

    def test_slow_partial_progress_cannot_renew_write_deadline(self):
        child, pool = self.spawn_child("""
import sys, time
print("@@READY ctx=65536 slots=1")
while sys.stdin.buffer.read1(512):
    time.sleep(.05)
""", .15)
        engine = pool.primary.engine
        writer = engine._pipe_writer
        started = time.monotonic()
        with contextlib.redirect_stderr(io.StringIO()) as log, engine.lock:
            with self.assertRaisesRegex(server.WorkerPipeError, "stdin write timed out"):
                engine._write_all(b"F " + b"12345 " * 50000 + b"\n")
        elapsed = time.monotonic() - started
        print(f"slow reader budget=0.15s elapsed={elapsed:.3f}s")
        self.assertLess(elapsed, 3.0)
        self.assertIn("stdin write stalled", log.getvalue())
        self.assertTrue(pool.all_retired())
        self.assertIsNotNone(child.returncode)
        self.assertFalse(writer._thread.is_alive())

    def test_quit_write_timeout_does_not_recurse(self):
        child, pool = self.spawn_child("""
import time
print("@@READY ctx=65536 slots=1")
time.sleep(5)
""", .15)
        engine = pool.primary.engine
        writer = engine._pipe_writer
        # Simulate the exact same timed-out writer result on the Q path; the
        # other tests exercise a real full pipe and real clean Q delivery.
        with patch.object(writer, "write", side_effect=TimeoutError), \
                patch.object(engine, "_close_locked", wraps=engine._close_locked) as close, \
                patch.object(engine, "_stalled", side_effect=AssertionError("recursive close")):
            pool.close()
        self.assertEqual(close.call_count, 1)
        self.assertIsNotNone(child.returncode)
        self.assertFalse(writer._thread.is_alive())


    def test_concurrent_close_waits_for_failed_transaction_then_reaps(self):
        child, pool = self.spawn_child("""
import time
print("@@READY ctx=65536 slots=1")
time.sleep(5)
""", .15)
        engine = pool.primary.engine
        writer = engine._pipe_writer
        writing = threading.Event()

        def blocked():
            with engine.lock:
                writing.set()
                engine._write_all(b"F " + b"12345 " * 50000 + b"\n")

        with concurrent.futures.ThreadPoolExecutor(2) as executor:
            request = executor.submit(blocked)
            self.assertTrue(writing.wait(2))
            close = executor.submit(engine.close)
            with self.assertRaisesRegex(server.WorkerPipeError, "stdin write timed out"):
                request.result(timeout=2)
            close.result(timeout=2)
        self.assertFalse(engine.lock.locked())
        self.assertTrue(engine.broken)
        self.assertIsNotNone(child.returncode)
        self.assertFalse(writer._thread.is_alive())

    def test_partial_write_error_and_repeated_new_workers(self):
        for attempt in range(3):
            with self.subTest(attempt=attempt):
                child, pool = self.spawn_child("""
import sys
print("@@READY ctx=65536 slots=1")
sys.stdin.buffer.read(128)
sys.exit(0)
""", 3)
                engine = pool.primary.engine
                writer = engine._pipe_writer
                self.assertTrue(writer._thread.is_alive())
                with engine.lock:
                    with self.assertRaisesRegex(server.WorkerPipeError, "stdin write failed"):
                        engine._write_all(b"F " + b"12345 " * 50000 + b"\n")
                    self.assertTrue(engine.broken)
                    self.assertFalse(engine.ready)
                    with self.assertRaisesRegex(server.WorkerPipeError, "lost synchronization"):
                        engine._write_all(b"R\n")
                pool.close()
                self.assertIsNotNone(child.returncode)
                self.assertFalse(writer._thread.is_alive())

    def test_slow_write_within_budget_succeeds_and_keeps_writer(self):
        # Slow reader pauses 35ms per 4 KiB chunk across a ~48 KiB command (>0.3s total),
        # crossing _PipeWriter.write()'s 0.2s poll interval while still succeeding well
        # within the 3.0s stall_timeout budget.
        child, pool = self.spawn_child("""
import hashlib, sys, time
print("@@READY ctx=65536 slots=1")
pending = bytearray()
while True:
    part = sys.stdin.buffer.read1(4096)
    if not part:
        break
    pending.extend(part)
    while b"\\n" in pending:
        line, _, tail = pending.partition(b"\\n")
        pending = bytearray(tail)
        if line == b"Q":
            sys.exit(0)
        print("@@HASH " + hashlib.sha256(line).hexdigest(), flush=True)
    if pending:
        time.sleep(0.035)
""", 3.0)
        engine = pool.primary.engine
        writer = engine._pipe_writer
        self.assertIsNotNone(writer)
        wire = b"F " + b"12345 " * 8000 + b"\n"  # ~48 KiB
        started = time.monotonic()
        with engine.lock:
            engine._write_all(wire)
            self.assertEqual(engine._readline_bytes().strip(),
                             b"@@HASH " + hashlib.sha256(wire[:-1]).hexdigest().encode())
            # Follow-up small command reuses the exact same writer thread cleanly.
            engine._write_all(b"R\n")
            self.assertEqual(engine._readline_bytes().strip(),
                             b"@@HASH " + hashlib.sha256(b"R").hexdigest().encode())
        elapsed = time.monotonic() - started
        self.assertGreater(elapsed, 0.2, "expected slow write to cross 0.2s poll interval")
        self.assertLess(elapsed, 2.5)
        self.assertIs(engine._pipe_writer, writer)
        self.assertFalse(engine.broken)
        pool.close()
        self.assertEqual(child.returncode, 0)
        self.assertFalse(writer._thread.is_alive())

    def test_repeated_stalled_write_restarts_leak_no_threads_or_children(self):
        def stdin_threads():
            return [t for t in threading.enumerate() if t.name == "arcane-engine-stdin" and t.is_alive()]

        base_threads = len(stdin_threads())
        for attempt in range(4):
            with self.subTest(attempt=attempt):
                child, pool = self.spawn_child("""
import time
print("@@READY ctx=65536 slots=1")
time.sleep(5)
""", 0.15)
                engine = pool.primary.engine
                writer = engine._pipe_writer
                started = time.monotonic()
                with contextlib.redirect_stderr(io.StringIO()), engine.lock:
                    with self.assertRaisesRegex(server.WorkerPipeError, "stdin write timed out"):
                        engine._write_all(b"F " + b"12345 " * 50000 + b"\n")
                self.assertLess(time.monotonic() - started, 2.0)
                pool.close()
                self.assertIsNotNone(child.returncode)
                self.assertFalse(writer._thread.is_alive())
        self.assertEqual(len(stdin_threads()), base_threads)


class PipeWriterOwnershipTest(unittest.TestCase):
    def test_pending_write_does_not_hold_close_or_reuse_parent_descriptor(self):
        # Keep the read end open without consuming it, like a descendant that
        # inherited stdin. The parent must be able to retire without waiting
        # for that unrelated reader or closing the writer's private descriptor.
        rd, fd = os.pipe()
        writer = server._PipeWriter(fd)
        try:
            with self.assertRaises(TimeoutError):
                writer.write(b"x" * (1024 * 1024), time.monotonic() + .15)
            started = time.monotonic()
            with contextlib.redirect_stderr(io.StringIO()) as log:
                writer.close()
            self.assertLess(time.monotonic() - started, 1.5)
            self.assertTrue(writer._thread.is_alive())
            self.assertIn("retaining its private pipe descriptor", log.getvalue())
            os.close(fd)
            fd = None
            os.fstat(writer._fd)  # Still owned exclusively by the blocked writer.
            new_rd, new_fd = os.pipe()
            try:
                os.write(new_fd, b"safe")
                self.assertEqual(os.read(new_rd, 4), b"safe")
            finally:
                os.close(new_fd)
                os.close(new_rd)
        finally:
            if fd is not None:
                os.close(fd)
            os.close(rd)
            writer._thread.join(timeout=2)
            writer.close()
        self.assertFalse(writer._thread.is_alive())
        with self.assertRaises(OSError):
            os.fstat(writer._fd)

    def test_no_command_reuse_after_partial_write_timeout(self):
        rd, fd = os.pipe()
        writer = server._PipeWriter(fd)
        drainer = None
        try:
            with self.assertRaises(TimeoutError):
                writer.write(b"x" * (1024 * 1024), time.monotonic() + 0.1)
            # Even before close(), a second command cannot reuse a timed-out writer.
            with self.assertRaises(BrokenPipeError):
                writer.write(b"R\n", time.monotonic() + 1.0)
            # Even if the reader drains and unblocks the first write, the poisoned
            # writer must still refuse any subsequent command.
            drained = bytearray()

            def drain():
                while True:
                    chunk = os.read(rd, 65536)
                    if not chunk:
                        break
                    drained.extend(chunk)

            drainer = threading.Thread(target=drain, daemon=True)
            drainer.start()
            # Give the writer thread a moment to observe the drained pipe and finish its failed call.
            time.sleep(0.05)
            with self.assertRaises(BrokenPipeError):
                writer.write(b"R\n", time.monotonic() + 1.0)
        finally:
            os.close(fd)
            writer.close()
            if drainer is not None:
                drainer.join(timeout=2)
            os.close(rd)
        self.assertFalse(writer._thread.is_alive())

    def test_single_writer_thread_hot_path_overhead_bounded(self):
        rd, fd = os.pipe()
        writer = server._PipeWriter(fd)
        total_bytes = 500 * len(b"G2 1\n")
        received = bytearray()

        def consume():
            while len(received) < total_bytes:
                chunk = os.read(rd, 65536)
                if not chunk:
                    break
                received.extend(chunk)

        reader = threading.Thread(target=consume, daemon=True)
        reader.start()
        try:
            thread_ident = writer._thread.ident
            before_threads = len([t for t in threading.enumerate() if t.name == "arcane-engine-stdin"])
            started = time.perf_counter()
            deadline = time.monotonic() + 5.0
            for _ in range(500):
                writer.write(b"G2 1\n", deadline)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            after_threads = len([t for t in threading.enumerate() if t.name == "arcane-engine-stdin"])
            self.assertEqual(writer._thread.ident, thread_ident)
            self.assertEqual(after_threads, before_threads)
            self.assertLess(elapsed_ms / 500.0, 5.0, f"hot-path write too slow: {elapsed_ms / 500.0:.3f} ms/cmd")
            print(f"pipe_writer hot-path: 500 small writes in {elapsed_ms:.2f} ms ({elapsed_ms * 2.0:.1f} us/cmd)")
        finally:
            os.close(fd)
            writer.close()
            reader.join(timeout=2)
            os.close(rd)
        self.assertEqual(len(received), total_bytes)
        self.assertFalse(writer._thread.is_alive())
