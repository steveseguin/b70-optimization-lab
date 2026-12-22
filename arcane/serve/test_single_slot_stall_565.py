"""Single-slot queue regressions for #565. No GPU or weights required."""
import concurrent.futures
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import threading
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
            client, peer = socket.socketpair()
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
                    peer.close()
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
            self.assertEqual(parser.parse_args(args).stall_timeout, 75)
            self.assertEqual(parser.parse_args(args + ["--stall-timeout", "90"]).stall_timeout, 90)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(args + ["--stall-timeout", "nan"])

    def test_unresponsive_worker_releases_queued_tokenizer(self):
        for phase, threaded in (("prefill", False), ("decode", True), ("write", False)):
            if phase == "write" and os.name == "nt":
                continue  # Windows anonymous pipes do not support selectors.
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
                    peer = executor.submit(waiter)
                    with self.assertRaisesRegex(server.WorkerPipeError, "timed out"):
                        engine.generate([12345] * 50000 if phase == "write" else [65], 2, [], lambda _: None)
                    with self.assertRaises(server.WorkerPipeError):
                        peer.result(timeout=2)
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
