"""Phase-3B CPU-only tests: --voice-server, /v1/realtime and /v1/audio/transcriptions/stream in universal_server.

Pure stdlib over real loopback sockets, with a mock arcane-voice and a real EngineWorker on a simulated engine pipe.
No GPU, no engine, no sleeping or polling. Every test also checks that it leaves no thread behind.
"""
from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import functools
import http.client
import io
import json
import os
import re
import signal
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

if __package__:
    from . import residency as res
    from . import test_residency_cpu as studio_tests
    from . import test_ws_realtime_cpu as ws_tests
    from . import universal_server as server
    from . import ws_stdlib as ws
    # The engine simulator imports the server as a standalone script.
    with patch.dict(sys.modules, universal_server=server):
        from . import test_cancel_prefix_cpu as engine_tests
else:
    import residency as res
    import test_cancel_prefix_cpu as engine_tests
    import test_residency_cpu as studio_tests
    import test_ws_realtime_cpu as ws_tests
    import universal_server as server
    import ws_stdlib as ws

WAIT = ws_tests.WAIT
TOKEN = "s3cret-pair-token_42"
ORIGIN = "https://caption.ninja"
REALTIME, STREAM = "/v1/realtime", "/v1/audio/transcriptions/stream"
WS_PATHS = (REALTIME, "/realtime", STREAM, "/audio/transcriptions/stream")
UPGRADE = {"Upgrade": "websocket", "Connection": "Upgrade", "Sec-WebSocket-Version": "13",
           "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="}
SENTENCE = "This is a spoken sentence. "
EXAMPLE = Path(__file__).resolve().parent / "examples" / "arcane-studio.phase3.example.json"


class ByteTok:
    """Bytes in; every token that the simulated engine generates (100 and up) is a whole sentence."""

    def encode(self, text, parse_special=True):
        return list(text.encode("utf-8"))

    def piece_bytes(self, tid):
        return SENTENCE.encode()


class MockVoice:
    """What arcane-voice --serve does, as far as the server sees it."""

    def __init__(self, case, token=TOKEN, *, wait_first_chunk=False):
        self.token, self.requests, self.audio = token, [], bytearray()
        self.first_chunk_seen, self.dropped = threading.Event(), threading.Event()
        if not wait_first_chunk:
            self.first_chunk_seen.set()
        self.busy, self.answer = threading.Event(), threading.Event()
        self.url = "http://" + case.http_server(self.get, self.post)

    def record(self, handler, body=b""):
        self.requests.append(SimpleNamespace(method=handler.command, path=handler.path, headers=handler.headers,
                                             body=body))
        return self.token is None or handler.headers.get("Authorization") == f"Bearer {self.token}"

    @staticmethod
    def reply(handler, status, body, content_type="application/json", **headers):
        handler.send_response(status)
        for name, value in {"Content-Type": content_type, "Content-Length": str(len(body)), **headers}.items():
            handler.send_header(name, value)
        handler.close_connection = True
        with contextlib.suppress(OSError):  # a cancelled turn hangs up
            handler.end_headers()
            handler.wfile.write(body)

    def get(self, handler):
        authorized = self.record(handler)
        if handler.path == "/v1/audio/voices":
            self.reply(handler, 200 if authorized else 401, b'{"voices":["af_heart"]}')
            return
        conn = ws.ws_upgrade(handler, authorize=lambda _token: authorized)
        if conn is None:
            return
        with contextlib.suppress(ws.WsClosed), conn:
            while True:
                message = conn.recv(WAIT)
                if isinstance(message, bytes):
                    self.audio += message
                    continue
                event = json.loads(message)
                if event["type"] == "reset":
                    conn.send(json.dumps({"type": "reset_ack", "seq": event["seq"]}))
                elif event["type"] == "commit":
                    conn.send(json.dumps({"type": "final", "text": "Tell me", "t0_ms": 0, "t1_ms": 100}))

    def wait_for_hangup(self, handler):
        self.busy.set()
        handler.connection.settimeout(WAIT)
        if handler.connection.recv(1) == b"":
            self.dropped.set()

    def post(self, handler):
        length = int(handler.headers["Content-Length"])
        body = handler.rfile.read(length)
        if len(body) < length:  # a cancelled turn hung up in the middle of its request
            handler.close_connection = True
            return None
        if not self.record(handler, body):
            return self.reply(handler, 401, b"{}")
        if handler.path.startswith("/v1/audio/transcriptions"):
            return self.reply(handler, 200, b"spoken words", "text/plain; charset=utf-8")
        request = json.loads(body)
        audio = {"X-Arcane-Audio-Sample-Rate": "24000", "X-Arcane-Audio-Synth-Ms": "12"}
        if request["input"] in ("silent before the headers", "silent in the body"):
            handler.close_connection = True
            if request["input"] == "silent in the body":
                handler.send_response(200)
                handler.send_header("Content-Length", "4")
                handler.end_headers()
                handler.wfile.write(b"\1\0")
            return self.wait_for_hangup(handler)
        if request["input"] == "slow":
            self.busy.set()
            ws_tests.wait_for(self.answer)
        if request["input"] == "bad voice":
            return self.reply(handler, 400, b'{"error":{"message":"unknown voice"}}')
        if not request.get("stream"):
            return self.reply(handler, 200, b"\1\0" * 2400, "application/octet-stream",
                              **audio, **{"X-Arcane-Audio-Duration-Ms": "100"})
        handler.send_response(200)
        for name, value in {"Content-Type": "application/octet-stream", "Transfer-Encoding": "chunked",
                            "Connection": "close", "Access-Control-Allow-Origin": "https://voice", **audio}.items():
            handler.send_header(name, value)
        handler.end_headers()
        handler.wfile.write(b"4\r\n\1\0\2\0\r\n")
        if request["input"] == "until the client leaves":
            self.wait_for_hangup(handler)
        elif request["input"] == "cut":
            handler.connection.shutdown(socket.SHUT_RDWR)
        else:
            ws_tests.wait_for(self.first_chunk_seen)  # so the first chunk was relayed before the second one exists
            handler.wfile.write(b"2\r\n\3\0\r\n0\r\n\r\n")


class WireCase(ws_tests.ThreadCheckedCase):
    def engine(self, **options):
        harness = engine_tests._WorkerHarness(self, **options)
        vars(harness.engine).update(
            eos_id=-1, mode="lossless", kv="f16", tp=1, mtp=0, mtp_adaptive=False, mtp_tau=None, mtp_tau_cum=None,
            spec_kind="off", dflash_spec=None, observed_spec_kind=None, observed_spec_depth=None)
        return harness

    def serve(self, *, voice=None, token="", origins="*", pool=None, **options):
        """Start the server. Returns its host:port; self.stop() shuts it down and joins every handler."""
        if pool is None and "registry" not in options:
            self.sim = self.engine()
            pool = server.ReplicaPool([server.ReplicaWorker(0, "0", self.sim.engine, None)])
        self.pool = pool
        self.handler = server.make_http_handler(
            pool, ByteTok(), "native", "one-model", ["0"], 0, cors_origins=origins, auth_token=token,
            voice_server=voice.url if isinstance(voice, MockVoice) else voice or "", **options)
        listener = server.ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        thread = threading.Thread(target=listener.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()

        def stop():
            listener.shutdown()
            thread.join()
            listener.server_close()
        self.stop = stop
        self.addCleanup(stop)
        return f"127.0.0.1:{listener.server_address[1]}"

    def request(self, host, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection(host, timeout=WAIT)
        self.addCleanup(conn.close)
        conn.request(method, path, body, headers or {})
        return conn.getresponse()

    def handshake(self, host, path, headers=None):
        """(status, response head, connection) of a WebSocket handshake. The client then vanishes."""
        response = self.request(host, "GET", path, headers={**UPGRADE, **(headers or {})})
        return response.status, str(response.headers), response

    def connect(self, host, path=REALTIME, **options):
        client = ws.ws_connect(f"ws://{host}{path}", **options)
        self.addCleanup(client.close, timeout=0.05)
        return client

    def until(self, client, kind):
        while True:
            event = json.loads(client.recv(WAIT))
            self.assertNotEqual(event["type"], "error", event)
            if event["type"] == kind:
                return event

    def ask(self, client, **session):
        for event in ({"type": "session.update", "session": {"turn_detection": None, **session}},
                      {"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\7\0" * 4800).decode()},
                      {"type": "input_audio_buffer.commit"}, {"type": "response.create"}):
            client.send(json.dumps(event))


class TransactionIdTests(WireCase):
    def generate(self, sim, **options):
        return sim.engine.generate_with_reason([1, 2, 3], 2, [], lambda _tid: None, **options)

    def test_each_transaction_reports_its_own_id(self):
        sim, seen = self.engine(), []
        for _ in range(2):
            self.generate(sim, on_tx_id=lambda tx: seen.append((tx, sim.engine._active_tx)))
        self.generate(sim)
        self.assertEqual(seen, [(1, 1), (2, 2)])
        self.assertEqual(sim.engine._tx_seq, 3)

    def test_callback_runs_without_the_tx_lock_and_its_id_cancels_exactly_that_request(self):
        sim, sent = self.engine(), []

        def on_tx_id(tx_id):
            # From another thread, as a barge-in is. It would time out if this thread held _tx_lock.
            call = engine_tests._Call(sim.engine.send_cancel, timeout=WAIT, tx_id=tx_id).join(self, WAIT)
            sent.append((tx_id, call.result))
        with self.assertRaises(concurrent.futures.CancelledError):
            self.generate(sim, on_tx_id=on_tx_id)
        self.assertEqual(sent, [(1, True)])
        self.assertFalse(sim.engine.send_cancel(timeout=0.05, tx_id=1))  # too late: it must not hit a later request
        self.assertEqual(self.generate(sim), (2, "length"))
        self.assertEqual([c.split()[0] for c in sim.sim.snapshot()["commands"]], ["X", "KP", "G2"])
        sim.assert_healthy()

    def test_callback_error_leaves_the_engine_healthy(self):
        sim = self.engine()
        with self.assertRaisesRegex(LookupError, "mine"):
            self.generate(sim, on_tx_id=Mock(side_effect=LookupError("mine")))
        self.assertIsNone(sim.engine._active_tx)
        sim.assert_healthy()
        self.assertEqual(self.generate(sim), (2, "length"))

    def test_replica_passes_it_on_and_an_engine_without_cancel_ignores_it(self):
        for supports_cancel, calls in ((True, 1), (False, 0)):
            sim, seen = self.engine(supports_cancel=supports_cancel), Mock()
            replica = server.ReplicaWorker(0, "0", sim.engine, None)
            replica.generate_with_reason([1, 2], 2, [], lambda _tid: None, on_tx_id=seen)
            self.assertEqual(seen.call_count, calls)


@unittest.skipIf(os.name == "nt", "POSIX pipes and signals")
class RetirementTests(WireCase):
    """Real child processes behind a real, multi-slot EngineWorker, except where the simulator will do."""

    # Its grandchild keeps both pipes open, so that the end of the engine is neither an EOF nor an EPIPE.
    SILENT = """#!%s -BSE
import subprocess, sys, time
grandchild = subprocess.Popen(["sleep", "60"])
print(f"@@CAP grandchild={grandchild.pid}")
print("@@READY ctx=256 slots=4", flush=True)
%s
time.sleep(60)
"""
    PARTIAL = "sys.stdin.readline(); print('@@WTOK 1', end='', flush=True)"  # part of a reply, then silence

    def worker(self, body="", **options):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(directory) / "engine"
        path.write_text(self.SILENT % (sys.executable, body), encoding="utf-8")
        path.chmod(0o700)
        worker = server.EngineWorker(str(path), None, 0, "", "fixture.gguf", 256, "f16", slots=4, **options)
        self.addCleanup(self.reap, worker)
        self.assertEqual((worker.slots, worker._stall_timeout), (4, None))
        return worker

    @staticmethod
    def reap(worker):
        with contextlib.suppress(ProcessLookupError):
            os.kill(int(worker.capabilities["grandchild"]), signal.SIGKILL)
        worker.close()
        for reader in worker._pipe_readers.threads if worker._pipe_readers else ():
            reader.join(WAIT)  # it had the pipe that the grandchild held open

    def descriptors(self, worker):
        """What each of the worker's descriptors is, to tell a closed one from one that was reused since."""
        fds = [fd for fd in (worker._in_fd, worker._out_fd, worker._abort_r, worker._abort_w) if fd is not None]
        return {fd: os.readlink(f"/proc/self/fd/{fd}") for fd in fds} if os.path.isdir("/proc/self/fd") else {}

    def assert_retired(self, worker, before):
        self.assertTrue(worker._retired and worker.broken and worker._stdin_closed)
        self.assertFalse(worker.ready)
        self.assertIsNotNone(worker.proc.returncode)
        self.assertTrue(worker.proc.stdin.closed and worker.proc.stdout.closed)
        self.assertEqual((worker._abort_r, worker._abort_w), (None, None))
        for fd, target in before.items():
            with contextlib.suppress(FileNotFoundError):
                self.assertNotEqual(os.readlink(f"/proc/self/fd/{fd}"), target)

    def fill_stdin(self, worker):
        self.assertFalse(os.get_blocking(worker._in_fd))
        with self.assertRaises(BlockingIOError):
            while True:
                os.write(worker._in_fd, b" " * 65536)

    def test_a_grandchild_that_holds_the_pipes_does_not_keep_the_reader(self):
        for threaded in (False, True):
            with (self.subTest(threaded=threaded), patch.object(server, "_FORCE_NON_SELECT_PIPES", threaded)):
                worker, waiting = self.worker(self.PARTIAL), threading.Event()
                before, read = self.descriptors(worker), worker._read_pipe

                def read_pipe(size, worker=worker, waiting=waiting, read=read):
                    if worker._rx_buf:  # it has the first part, and now waits for the rest
                        waiting.set()
                    return read(size)
                worker._read_pipe = read_pipe
                call = engine_tests._Call(server._exchange_line, worker, b"W 1 0:0:1\n")
                ws_tests.wait_for(waiting)
                with contextlib.redirect_stderr(io.StringIO()):
                    started = time.monotonic()
                    worker._retire_unresponsive()
                self.assertLess(time.monotonic() - started, 2.5)  # less than one wait for the lock
                error = call.join(self, WAIT).error
                self.assertIsInstance(error, server.WorkerPipeError)
                self.assertRegex(str(error), "retired")
                self.assertFalse(worker.sigkill_sent)
                os.kill(int(worker.capabilities["grandchild"]), 0)  # it is still there
                self.assert_retired(worker, before)

    def assert_descriptors(self, worker, before, **is_open):
        """Which descriptors are still the worker's own, so that nobody else can have been given their numbers."""
        self.assertEqual((not worker.proc.stdin.closed, not worker.proc.stdout.closed),
                         (is_open["stdin"], is_open["stdout"]))
        kept = ([worker._in_fd] * is_open["stdin"]
                + [worker._out_fd, worker._abort_r, worker._abort_w] * is_open["stdout"])
        self.assertNotIn(None, kept)
        for fd in kept if before else ():
            self.assertEqual(os.readlink(f"/proc/self/fd/{fd}"), before[fd])

    def test_the_owner_of_the_lock_can_be_stuck_outside_the_pipe(self):
        for ends_with_close in (False, True):
            with self.subTest(ends_with_close=ends_with_close):
                worker = self.worker()
                worker._retire_lock_wait = 0.05
                before = self.descriptors(worker)
                with worker.lock:
                    worker._retire_unresponsive()
                    self.assertTrue(worker._retired and worker._aborted and worker._stdin_closed and worker.broken)
                    self.assertFalse(worker.ready)
                    self.assert_descriptors(worker, before, stdin=False, stdout=True)  # nobody had _tx_lock
                    with patch.object(server.os, "read", side_effect=AssertionError("read after retirement")), \
                            self.assertRaisesRegex(server.WorkerPipeError, "retired"):
                        worker._readline_bytes()
                    with self.assertRaises(server.WorkerPipeError):
                        worker._write_all(b"R\n")
                    self.assert_descriptors(worker, before, stdin=False, stdout=True)
                    if not ends_with_close:
                        worker._retire_locked()  # as the owner does after such an error
                        self.assert_retired(worker, before)
                worker.close()
                self.assert_retired(worker, before)
                worker._retire_unresponsive()  # nothing is closed twice
                worker.close()

    def test_a_stuck_writer_keeps_stdin_until_it_lets_go_of_it(self):
        for in_write in (True, False):  # the owner of _tx_lock is in _write_all(), or in send_cancel()
            with self.subTest(in_write=in_write):
                worker = self.worker()
                worker._retire_lock_wait, worker.supports_cancel = 0.05, True
                before, stuck, gate = self.descriptors(worker), threading.Event(), threading.Event()
                self.addCleanup(gate.set)

                def hold(*_args, stuck=stuck, gate=gate):
                    stuck.set()
                    ws_tests.wait_for(gate)
                    return False
                worker._write_all_guarded = worker._write_cancel_bytes_locked = hold
                with contextlib.nullcontext() if in_write else worker.lock:
                    owner = (engine_tests._Call(server._exchange_line, worker, b"R\n") if in_write
                             else engine_tests._Call(worker.send_cancel, timeout=WAIT))
                    ws_tests.wait_for(stuck)
                    worker._retire_unresponsive()
                    self.assertTrue(worker._retired and worker._aborted and worker._stdin_closed)
                    self.assert_descriptors(worker, before, stdin=True, stdout=True)
                    gate.set()
                    owner.join(self, WAIT)
                    self.assert_descriptors(worker, before, stdin=False, stdout=True)
                worker.close()
                self.assert_retired(worker, before)

    def test_reset_is_bounded_while_another_thread_has_the_tx_lock(self):
        sim = self.engine(drain_timeout=0.1)
        engine, engine._stall_timeout = sim.engine, None
        with engine._tx_lock:
            started = time.monotonic()
            reset = engine_tests._Call(engine.reset).join(self, WAIT)
            self.assertLess(time.monotonic() - started, 0.6)
            self.assertIsInstance(reset.error, server.WorkerPipeError)
            self.assertRegex(str(reset.error), "TimeoutError")
            self.assertTrue(engine._retired and engine._stdin_closed)
            self.assertFalse(sim.proc.stdin.closed)
        self.assertFalse(engine.send_cancel())  # the next owner of _tx_lock closes stdin
        self.assertEqual(sim.sim.commands, [])
        sim.assert_retired()

    def test_reset_that_gets_the_tx_lock_too_late_sends_nothing(self):
        sim = self.engine(drain_timeout=0.1)
        engine, engine._stall_timeout, lock = sim.engine, None, sim.engine._tx_lock

        def acquire(**options):
            threading.Event().wait(0.15)
            return lock.acquire(**options)
        engine._tx_lock = SimpleNamespace(acquire=acquire, release=lock.release)
        with patch.object(server.os, "write", side_effect=AssertionError("wrote after the deadline")), \
                self.assertRaisesRegex(server.WorkerPipeError, "TimeoutError"):
            engine.reset()
        self.assertEqual(sim.sim.commands, [])
        sim.assert_retired()

    def test_a_timed_write_of_the_windows_writer_ends_when_it_is_stopped(self):
        rd, fd = os.pipe()
        writer = server._PipeWriter(fd)
        try:
            write = engine_tests._Call(writer.write, b"x" * (1 << 20), time.monotonic() + WAIT)
            os.read(rd, 1)  # it has begun, and nobody reads the rest
            started = time.monotonic()
            writer._stopping.set()
            self.assertIsInstance(write.join(self, WAIT).error, BrokenPipeError)
            self.assertLess(time.monotonic() - started, 0.6)
        finally:
            os.close(rd)
            os.close(fd)
            writer._thread.join(WAIT)

    def test_windows_writer_drops_expired_command_before_writing(self):
        rd, fd = os.pipe()
        writer = server._PipeWriter(fd)
        try:
            # Delay the writer thread just past the deadline before calling os.write.
            ready, release = threading.Event(), threading.Event()
            orig_write = server.os.write
            def delayed_write(target, buf):
                if target == writer._fd:
                    ready.set()
                    release.wait(WAIT)
                return orig_write(target, buf)
            with patch.object(server.os, "write", side_effect=delayed_write):
                # Hold the queue item briefly via a preceding write.
                first = engine_tests._Call(writer.write, b"A", time.monotonic() + WAIT)
                self.assertTrue(ready.wait(WAIT))
                # Enqueue directly with an already-expired deadline; writer must not write b"R\n".
                expired = concurrent.futures.Future()
                writer._requests.put_nowait((b"R\n", expired, time.monotonic() - 0.05))
                release.set()
                first.join(self, WAIT)
                with self.assertRaises(TimeoutError):
                    expired.result(timeout=WAIT)
            writer.close()
            writer._thread.join(WAIT)
            os.set_blocking(rd, False)
            self.assertEqual(os.read(rd, 16), b"A")
        finally:
            writer._stopping.set()
            os.close(rd)
            os.close(fd)
            writer._thread.join(WAIT)

    def test_reset_gives_up_on_a_full_stdin_within_its_budget(self):
        worker = self.worker(drain_timeout=0.3)
        self.fill_stdin(worker)
        started = time.monotonic()
        reset = engine_tests._Call(worker.reset).join(self, WAIT)
        self.assertIsInstance(reset.error, server.WorkerPipeError)
        self.assertRegex(str(reset.error), "TimeoutError")
        self.assertGreaterEqual(time.monotonic() - started, 0.3)
        self.assertLess(time.monotonic() - started, 2.5)
        self.assert_retired(worker, {})

    def test_an_untimed_write_waits_for_a_slow_engine_and_ends_with_the_worker(self):
        worker = self.worker("time.sleep(0.2); print(len(sys.stdin.readline()), flush=True)")
        self.assertEqual(server._exchange_line(worker, b"W " + b"1" * 1_000_000 + b"\n"), b"1000003\n")
        waiting, wait = threading.Event(), worker._wait_pipe

        def wait_pipe(*args):
            waiting.set()
            return wait(*args)
        worker._wait_pipe = wait_pipe
        call = engine_tests._Call(server._exchange_line, worker, b"W " + b"1" * 1_000_000 + b"\n")
        ws_tests.wait_for(waiting)
        worker._retire_unresponsive()
        self.assertRegex(str(call.join(self, WAIT).error), "retired")
        self.assertFalse(worker.sigkill_sent)
        self.assert_retired(worker, {})

    def test_reset_has_one_budget_for_the_lock_and_the_reply(self):
        sim, budget = self.engine(drain_timeout=0.6), 0.6
        sim.engine._stall_timeout, sim.sim.stall_reset = None, True
        deadlines, write = [], sim.engine._write_all

        def write_all(data):
            deadlines.append(sim.engine._drain_deadline)
            write(data)
        sim.engine._write_all = write_all
        sim.engine.lock.acquire()
        started = time.monotonic()
        reset = engine_tests._Call(sim.engine.reset)
        reset.thread.join(0.4)  # most of the budget goes to the lock
        sim.engine.lock.release()
        self.assertIsInstance(reset.join(self, WAIT).error, server.WorkerPipeError)
        self.assertLess(time.monotonic() - started, 2 * budget)
        self.assertEqual(sim.sim.commands, ["R"])
        self.assertEqual(len(deadlines), 1)
        self.assertLess(deadlines[0] - started, budget + 0.2)  # it would be 1.0 with a budget of its own
        sim.assert_retired()

    def test_reset_that_gets_the_lock_too_late_sends_nothing(self):
        sim = self.engine(drain_timeout=0.2)
        sim.engine._stall_timeout, lock = None, sim.engine.lock

        def acquire(timeout):
            self.assertLessEqual(timeout, 0.2)
            threading.Event().wait(0.25)
            return lock.acquire()
        sim.engine.lock = SimpleNamespace(acquire=acquire, release=lock.release, locked=lock.locked)
        with self.assertRaisesRegex(server.WorkerPipeError, "timed out"):
            sim.engine.reset()
        self.assertEqual(sim.sim.commands, [])
        sim.assert_retired()

    def test_a_reply_that_is_cut_off_during_retirement_is_an_error(self):
        sim = self.engine()

        def send(*_lines):  # the engine ends in the middle of its reply, after a health check has cleared `ready`
            os.write(sim.sim.out_w, b"@@CHAT - 1 2")
            sim.engine.ready, sim.engine.broken = False, True
            sim.sim.inject_eof()
        sim.sim._send, sim.engine.native_text_chat = send, "chatml"
        with self.assertRaisesRegex(server.WorkerPipeError, "stdout closed"):
            sim.engine.encode_native_text_chat([{"role": "user", "content": "Hi"}], False)


class OptionTests(ws_tests.ThreadCheckedCase):
    BAD = ("https://127.0.0.1:8002", "ws://127.0.0.1:8002", "127.0.0.1:8002", "http://127.0.0.1", "http://127.0.0.1:0",
           "http://192.168.1.5:8002", "http://0.0.0.0:8002", "http://example.com:8002", "http://127.0.0.1:99999",
           "http://127.0.0.1:x", "http://127.0.0.1:8002/v1", "http://[::1", "http://127.0.0.1.evil.com:8002",
           f"http://u:{TOKEN}@127.0.0.1:8002", f"http://127.0.0.1:8002/?token={TOKEN}",
           f"http://127.0.0.1:8002#{TOKEN}", f"http://127.0.0.1:{TOKEN}")

    def run_main(self, *argv, env=None):
        """main() up to the point where it would touch a model: (make_http_handler's access options, stderr)."""
        stderr, started = io.StringIO(), Mock(side_effect=ValueError("reached the model"))
        serve_studio = Mock(return_value=0)
        with (patch.dict(server.os.environ, {"ARCANE_STUDIO_TOKEN": TOKEN, "ARCANE_VOICE_SERVER": "", **(env or {})}),
              patch.object(server, "gguf_architecture", started), patch.object(server, "_serve_studio", serve_studio),
              contextlib.redirect_stderr(stderr)):
            try:
                server.main(["--engine-bin", "none", *argv])
            except SystemExit as exc:
                self.assertEqual(exc.code, 2)
            except ValueError:
                pass
        self.assertNotIn(TOKEN, stderr.getvalue())
        return (serve_studio.call_args.args[3] if serve_studio.called else None), started.called, stderr.getvalue()

    def test_url_is_normalized(self):
        for given, expected in (("http://127.0.0.1:8002", "http://127.0.0.1:8002"),
                                (" http://localhost:8002/ ", "http://localhost:8002"),
                                ("HTTP://LOCALHOST:8002", "http://localhost:8002"),
                                ("http://[::1]:8002/", "http://[::1]:8002"),
                                ("http://[0:0:0:0:0:0:0:1]:8002", "http://[::1]:8002"),
                                ("http://[0000::0001]:8002", "http://[::1]:8002"),
                                ("http://127.0.0.2:8002", "http://127.0.0.2:8002")):
            self.assertEqual(server._voice_server_url(given), expected)

    def test_bad_urls_are_refused_without_quoting_them(self):
        for url in self.BAD:
            with self.subTest(url):
                with self.assertRaisesRegex(ValueError, "loopback URL") as caught:
                    server._voice_server_url(url)
                self.assertNotIn(TOKEN, str(caught.exception))
                _, started, stderr = self.run_main("--model", "m.gguf", "--voice-server", url)
                self.assertFalse(started)
                self.assertIn("--voice-server: the voice server must be a loopback URL", stderr)

    def test_flag_beats_environment_beats_studio_config(self):
        config = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "studio.json"

            def voice(value, *argv, env=None):
                path.write_text(json.dumps({**config, "voice_server": value}), encoding="utf-8")
                return self.run_main("--studio-config", str(path), *argv, env=env)
            env = {"ARCANE_VOICE_SERVER": "http://127.0.0.1:2"}
            flag = ("--voice-server", "http://127.0.0.1:3")
            self.assertEqual(voice("http://127.0.0.1:1/")[0]["voice_server"], "http://127.0.0.1:1")
            self.assertEqual(voice("http://127.0.0.1:1", env=env)[0]["voice_server"], "http://127.0.0.1:2")
            self.assertEqual(voice("http://127.0.0.1:1", *flag, env=env)[0]["voice_server"], "http://127.0.0.1:3")
            self.assertNotIn("voice_server", voice("http://127.0.0.1:1", "--voice-server=")[0])
            self.assertNotIn("voice_server", voice(None)[0])
            self.assertNotIn("voice_server", voice("")[0])
            for bad in (8002, ["http://127.0.0.1:1"], "http://10.0.0.1:1", 0, False, [], {}):
                access, _, stderr = voice(bad)
                self.assertIsNone(access)
                self.assertIn("voice_server in the studio config", stderr)

    def test_a_token_that_cannot_be_a_header_is_refused_unquoted(self):
        engine = SimpleNamespace(arch="", model_path="")
        pool = SimpleNamespace(primary=SimpleNamespace(engine=engine))
        with self.assertRaisesRegex(ValueError, "printable ASCII") as caught:
            server.make_http_handler(pool, None, "native", "m", ["0"], 0, auth_token=TOKEN + "\n",
                                     voice_server="http://127.0.0.1:1")
        self.assertNotIn(TOKEN, str(caught.exception))

    def test_phase3_example_config(self):
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            config = res.load_studio_config(EXAMPLE)
        # voice_server is a known gateway top-level setting; example config must load with zero warnings.
        self.assertEqual(stderr.getvalue().strip(), "")
        raw = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        self.assertEqual(server._voice_server_url(raw["voice_server"]), "http://127.0.0.1:8002")
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "unknown.json"
            bad.write_text(json.dumps({**raw, "unknown_top_key": 1}), encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()) as warn_err:
                res.load_studio_config(bad)
            self.assertEqual(warn_err.getvalue().strip(),
                             "[residency] WARNING ignoring unknown top-level settings: unknown_top_key")
        self.assertEqual([(m.id, m.roles, m.slots) for m in config.models],
                         [("muse-gsq-iq3xxs", ("main",), 4), ("qwen3.5-4b-q4km", ("fast",), 1),
                          ("qwen3-4b-q4km", ("translator",), 8)])
        self.assertEqual({m.kv for m in config.models}, {"f16"})  # full 16-bit KV
        self.assertEqual(config.cors.origins, ("https://socialstream.ninja", "https://tts.rocks", ORIGIN))
        self.assertTrue(config.cors.allow_private_network)
        budget = config.budget
        self.assertLessEqual(sum(m.vram_est_mib for m in config.models) + budget.vram_reserve_mib
                             + budget.second_process_margin_mib, budget.card_total_mib)  # all three fit at once


class HealthTests(WireCase):
    def test_single_model(self):
        for voice, on in ((None, False), ("http://127.0.0.1:1", True)):
            host = self.serve(voice=voice)
            health = json.load(self.request(host, "GET", "/health"))
            for name in ("realtime", "stt_stream_ws"):
                self.assertIs(health["client_capabilities"][name], on)
                self.assertIs(health["capabilities"].get(name, False), on)
            self.assertIs(health["capabilities"]["g2"], True)
            self.assertIs(health["client_capabilities"]["tts"], on)
            self.assertIs(health["client_capabilities"]["audio_transcriptions"], on)
            self.assertIs(health["tts"]["enabled"], on)

    def test_studio(self):
        for voice in (None, "http://127.0.0.1:1"):
            registry = res.ModelRegistry(studio_tests.make_config([studio_tests.make_spec("a")]),
                                         studio_tests.SpawnRecorder(), mem_available_mib_fn=lambda: 200_000)
            self.addCleanup(registry.close)
            health = json.load(self.request(self.serve(voice=voice, registry=registry), "GET", "/health"))
            self.assertEqual({k: health["capabilities"][k] for k in ("realtime", "stt_stream_ws")},
                             {"realtime": bool(voice), "stt_stream_ws": bool(voice)})

    def test_cors_exposes_the_audio_timing_headers(self):
        exposed = self.request(self.serve(origins=ORIGIN), "OPTIONS", "/v1/audio/speech", headers={
            "Origin": ORIGIN}).headers["Access-Control-Expose-Headers"].split(", ")
        for name in ("X-Arcane-Audio-Duration-Ms", "X-Arcane-Audio-Synth-Ms", "X-Arcane-Audio-Backend"):
            self.assertEqual(exposed.count(name), 1)

    def test_cors_allows_the_headers_that_are_forwarded(self):
        names = {"X-Sample-Rate", "X-Response-Format", "X-Arcane-Request-Id"}
        for voice, path, expected in (("http://127.0.0.1:1", "/v1/audio/speech", names),
                                      ("http://127.0.0.1:1", "/audio/transcriptions", names),
                                      ("http://127.0.0.1:1", "/v1/chat/completions", set()),
                                      (None, "/v1/audio/speech", set())):
            headers = self.request(self.serve(voice=voice, origins=ORIGIN), "OPTIONS", path,
                                   headers={"Origin": ORIGIN}).headers
            self.assertEqual(names & set(headers["Access-Control-Allow-Headers"].split(", ")), expected)


class HandshakeTests(WireCase):
    def check(self, host, path, status, headers=None, code=None):
        got, head, response = self.handshake(host, path, headers)
        self.assertEqual(got, status, (path, headers))
        self.assertNotIn(TOKEN, head)
        if status != 101:
            body = response.read().decode()
            self.assertNotIn(TOKEN, body)
            self.assertEqual(response.headers["Connection"], "close")
            self.assertEqual(json.loads(body)["error"]["code"], code)
        return response

    def test_501_without_a_voice_server(self):
        for token in ("", TOKEN):
            host = self.serve(token=token)
            for path in WS_PATHS:
                self.check(host, path, 501, code="voice_server_required")

    def test_426_and_400(self):
        host = self.serve(voice=MockVoice(self), token=TOKEN)
        for path in WS_PATHS:
            response = self.request(host, "GET", path, headers={"Authorization": f"Bearer {TOKEN}"})
            self.assertEqual((response.status, response.headers["Upgrade"], response.headers["Sec-WebSocket-Version"]),
                             (426, "websocket", "13"))
            self.assertEqual(json.load(response)["error"]["code"], "websocket_upgrade_required")
            self.check(host, path, 426, {"Sec-WebSocket-Version": "8"}, "websocket_upgrade_required")
            self.check(host, path, 400, {"Sec-WebSocket-Key": "short"}, "bad_handshake")

    def test_origins(self):
        voice, good = MockVoice(self), {"Authorization": f"Bearer {TOKEN}"}
        exact = self.serve(voice=voice, token=TOKEN, origins=f"{ORIGIN},https://tts.rocks", allow_private_network=True)
        wildcard = self.serve(voice=voice, token=TOKEN)
        for path in (REALTIME, STREAM):
            self.check(exact, path, 101, {**good, "Origin": ORIGIN})
            self.check(exact, path, 101, good)  # not a browser
            # Exact means exact. Its own origin is not on the list either: DNS rebinding would look like that.
            for origin in ("https://evil.example", "null", "", "http://caption.ninja", ORIGIN + ":8443",
                           ORIGIN + ".evil.example", f"http://{exact}"):
                self.check(exact, path, 403, {**good, "Origin": origin}, "origin_not_allowed")
            self.check(wildcard, path, 403, {**good, "Origin": ORIGIN}, "origin_not_allowed")  # "*" plus a token
            self.check(exact, path, 403, {"Origin": "https://evil.example"}, "origin_not_allowed")  # before the 401
        with self.assertRaises(ValueError):
            self.serve(voice=voice, allow_private_network=True)  # "*" plus private-network access
        self.check(self.serve(voice=MockVoice(self, None)), STREAM, 101, {"Origin": "https://any.example"})

    def test_tokens(self):
        voice = MockVoice(self)
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            host = self.serve(voice=voice, token=TOKEN, origins=ORIGIN)
            for path in WS_PATHS:
                for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": f"Basic {TOKEN}"},
                                {"X-Arcane-Pair-Token": "wrong"}, {"Sec-WebSocket-Protocol": "realtime"},
                                {"Sec-WebSocket-Protocol": f"realtime, {TOKEN}"},
                                {"Sec-WebSocket-Protocol": "realtime, arcane-token."},
                                {"Sec-WebSocket-Protocol": "arcane-token.\xff"}, {"Authorization": "Bearer \xff"}):
                    self.check(host, path, 401, headers, "unauthorized")
                for query in ("?token=wrong", "?token=", "?tok=" + TOKEN, "?token=%FF%C3%B6"):
                    self.check(host, path + query, 401, None, "unauthorized")
                for headers in ({"Authorization": f"Bearer {TOKEN}"}, {"authorization": f"bearer {TOKEN}"},
                                {"X-Arcane-Pair-Token": TOKEN}):
                    self.check(host, path, 101, headers)
                for prefix in ("openai-insecure-api-key.", "arcane-token."):
                    head = self.check(host, path, 101, {"Sec-WebSocket-Protocol": f"realtime, {prefix}{TOKEN}"}).headers
                    self.assertEqual(head["Sec-WebSocket-Protocol"], "realtime")
                self.check(host, f"{path}?token={TOKEN}", 101)
            # The URL is for WebSockets only.
            self.assertEqual(self.request(host, "GET", f"/v1/audio/voices?token={TOKEN}").status, 401)
            self.stop()
        self.assertNotIn(TOKEN, stderr.getvalue())
        for request in voice.requests:
            self.assertEqual((request.path, request.headers["Authorization"]), (STREAM, f"Bearer {TOKEN}"))
            self.assertNotIn(TOKEN, str([v for k, v in request.headers.items() if k != "Authorization"]))


class RealtimeTests(WireCase):
    def commands(self):
        return [c.split()[0] for c in self.sim.sim.snapshot()["commands"]]

    def test_turns_keep_the_live_prefix_and_the_lease_is_per_turn(self):
        voice = MockVoice(self)
        client = self.connect(self.serve(voice=voice, token=TOKEN, origins=ORIGIN), headers={"Origin": ORIGIN},
                              protocols=("realtime", "openai-insecure-api-key." + TOKEN))
        self.assertEqual(self.until(client, "session.created")["session"]["model"], "one-model")
        for turn in range(2):
            self.assertEqual(self.pool.replicas[0].in_flight, 0)
            self.ask(client, max_response_output_tokens=3)
            done = self.until(client, "response.done")["response"]
            self.assertEqual(done["status"], "completed")
            self.assertEqual(done["output"][0]["content"][0]["transcript"], SENTENCE * 3)
        self.assertEqual(self.commands(), ["KP", "G2"] * 2)  # greedy sends no R and no S, which would drop the prefix
        self.assertEqual(bytes(self.pool.replicas[0].engine._rx_buf), b"")
        prompt = bytes(map(int, self.sim.sim.commands[-2].split()[1:])).decode()
        self.assertEqual(prompt.count("Tell me"), 2)
        self.assertIn(SENTENCE.strip(), prompt)
        self.stop()
        self.assertEqual((self.pool.replicas[0].in_flight, self.pool.replicas[0].tokens_generated), (0, 6))
        self.assertEqual({r.headers["Authorization"] for r in voice.requests}, {f"Bearer {TOKEN}"})
        self.assertFalse([r for r in voice.requests if "Origin" in r.headers or "?" in r.path])

    def test_what_the_engine_restores_on_the_second_turn(self):
        """KP keeps the live rows only if all of them are a prefix of the new prompt.

        ChatML without thinking: they are. Qwen3.5: the generation prompt ends with an empty think block that the chat
        format leaves out of the history, so the prompts part right there and the whole second one is prefilled.
        """
        # Unlike ByteTok, this one encodes a generated sentence to the ID that it came from.
        self.enterContext(patch.object(ByteTok, "piece_bytes", lambda _self, tid: b"This is sentence %d. " % tid))
        self.enterContext(patch.object(ByteTok, "encode", lambda _self, text, parse_special=True: [
            i for n, part in enumerate(re.split(r"This is sentence (\d+)\. ", text))
            for i in ([int(part)] if n % 2 else part.encode())]))
        for arch, think in (("qwen3", b""), ("qwen35", b"<think>\n\n</think>\n\n")):
            with self.subTest(arch):
                host = self.serve(voice=MockVoice(self, None))
                self.sim.engine.arch = arch
                client = self.connect(host)
                for _ in range(2):
                    self.ask(client, max_response_output_tokens=3)
                    self.assertEqual(self.until(client, "response.done")["response"]["status"], "completed")
                self.stop()
                done = self.sim.sim.snapshot()
                self.assertEqual([c.split()[0] for c in done["commands"]], ["KP", "G2"] * 2)
                first, second = ([int(i) for i in c.split()[1:]] for c in done["commands"][::2])
                tokens = [int(r.split()[1]) for r in done["replies"] if r.startswith(b"@@TOK")][:3]
                restored = [int(re.search(rb"restored=(\d+)", r)[1]) for r in done["replies"] if r.startswith(b"@@FED")]
                same = engine_tests._lcp(first, second)
                self.assertTrue(bytes(first[:same]).endswith(b"<|im_start|>assistant\n"))
                self.assertEqual(bytes(first[same:]), think)
                self.assertEqual(second[same:same + 3], tokens)
                # The last token of an answer has not been fed when the answer ends.
                self.assertEqual(restored, [0, 0 if think else len(first) + 2])

    def test_strict_params_refuses_a_temperature_that_the_engine_cannot_honour(self):
        for strict in (True, False):
            with self.subTest(strict=strict):
                host = self.serve(voice=MockVoice(self, None), strict_params=strict)
                self.sim.engine.supports_sampling = False
                client = self.connect(host)
                self.ask(client, temperature=0.7, max_response_output_tokens=1)
                if strict:
                    with self.assertRaisesRegex(AssertionError, "does not support non-greedy sampling.*temperature"):
                        self.until(client, "response.done")
                    self.assertEqual(self.until(client, "response.done")["response"]["status"], "failed")
                    self.assertEqual(self.commands(), [])
                    self.ask(client, temperature=0)  # the session goes on
                self.assertEqual(self.until(client, "response.done")["response"]["status"], "completed")
                self.assertEqual(self.commands(), ["KP", "G2"])
                self.stop()
                self.assertEqual(self.pool.replicas[0].in_flight, 0)

    def test_cancel_sends_one_x_for_the_exact_transaction(self):
        client = self.connect(self.serve(voice=MockVoice(self, None)))
        engine, calls, called = self.sim.engine, [], threading.Event()
        real = engine.send_cancel

        def send_cancel(timeout, tx_id):
            calls.append((timeout, tx_id))
            try:
                return real(timeout=timeout, tx_id=tx_id)
            finally:
                called.set()
        engine.send_cancel = send_cancel
        self.sim.sim.hold_gen_after = 2
        self.ask(client)
        self.until(client, "response.audio.delta")
        client.send(json.dumps({"type": "response.cancel"}))
        self.assertEqual(self.until(client, "response.done")["response"]["status"], "cancelled")
        self.assertTrue(self.sim.sim.wait_for(lambda sim: sim.gen_cancels == 1, WAIT))
        ws_tests.wait_for(called)  # the client has its response.done before the session calls send_cancel
        self.assertEqual(calls, [(0.05, 1)])
        self.sim.sim.hold_gen_after = None
        self.ask(client, max_response_output_tokens=1)
        self.assertEqual(self.until(client, "response.done")["response"]["status"], "completed")
        self.assertEqual(self.commands(), ["KP", "G2", "X", "KP", "G2"])
        self.sim.assert_healthy()

    def wide_pool(self, capabilities=None, **options):
        """An 8-slot worker that samples only in exclusive F/G requests (sampling=1, wide_sampling=0)."""
        self.sim = self.engine(**options)
        self.sim.engine.slots = 8
        self.sim.engine._stall_timeout = None  # as the constructor leaves both of these for more than one slot
        self.sim.engine.capabilities.update(capabilities or {})
        scheduler = server.ContinuousBatchScheduler(self.sim.engine)
        self.addCleanup(scheduler.close)
        return server.ReplicaPool([server.ReplicaWorker(0, "0", self.sim.engine, scheduler)])

    def test_cancel_of_a_sampled_turn_on_a_multi_slot_worker(self):
        pool, released = self.wide_pool(), threading.Event()
        engine, sim, calls, at_release, release = self.sim.engine, self.sim.sim, [], [], pool.release
        real = engine.send_cancel

        def send_cancel(timeout, tx_id):
            calls.append(tx_id)
            return real(timeout=timeout, tx_id=tx_id)

        def record(replica, **options):
            at_release.append((engine._active_tx, engine.lock.locked(), sim.gen_cancels))
            release(replica, **options)
            released.set()
        engine.send_cancel, pool.release = send_cancel, record
        client = self.connect(self.serve(voice=MockVoice(self, None), pool=pool))
        sim.hold_gen_after = 2
        sim.cancel_ack.clear()  # the engine gets the X but goes on for a while
        self.ask(client, temperature=0.8)
        self.until(client, "response.audio.delta")
        self.assertEqual(engine._active_tx, 1)
        client.send(json.dumps({"type": "response.cancel"}))
        self.assertEqual(self.until(client, "response.done")["response"]["status"], "cancelled")
        self.assertTrue(sim.wait_for(lambda s: s.x_seen == 1, WAIT))
        # The turn looks at its cancel event every 0.1 s. Give it time to let go of the lease too early.
        self.assertFalse(released.wait(0.3))
        self.assertEqual((pool.replicas[0].in_flight, engine._active_tx), (1, 1))
        sim.cancel_ack.set()
        ws_tests.wait_for(released)
        self.assertEqual(at_release, [(None, False, 1)])
        self.assertEqual(self.commands()[:5], ["R", "S", "KP", "G2", "X"])
        sim.hold_gen_after = None
        self.ask(client, max_response_output_tokens=1, temperature=0.8)
        self.assertEqual(self.until(client, "response.done")["response"]["status"], "completed")
        self.stop()
        self.assertEqual(calls, [1])
        self.assertEqual((self.commands().count("X"), pool.replicas[0].in_flight), (1, 0))
        self.sim.assert_healthy()

    def test_cancel_of_a_queued_exclusive_request_does_not_wait_for_the_running_one(self):
        replica, sim = self.wide_pool().replicas[0], self.sim.sim
        sim.hold_gen_after = 1
        cancels, calls = [threading.Event(), threading.Event()], []
        for n, cancel in enumerate(cancels):
            calls.append(engine_tests._Call(replica.generate_with_reason, [1, 2, 3], 4, [], lambda _tid: None,
                                            cancel_event=cancel, sampling=b"S temp=1\n"))
            if n == 0:
                self.assertTrue(sim.wait_for(lambda s: s.toks_sent == 1, WAIT))
        scheduler = replica.scheduler
        with scheduler._cond:
            self.assertTrue(scheduler._cond.wait_for(lambda: scheduler._waiting, WAIT))
        cancels[1].set()
        self.assertIsInstance(calls[1].join(self, WAIT).error, concurrent.futures.CancelledError)
        self.assertTrue(calls[0].thread.is_alive())
        self.assertEqual((len(scheduler._waiting), sim.x_seen), (0, 0))
        cancels[0].set()
        self.assertIsInstance(calls[0].join(self, WAIT).error, concurrent.futures.CancelledError)
        self.assertIsNone(self.sim.engine._active_tx)
        self.assertEqual((sim.x_seen, sim.gens_started), (1, 1))

    def test_server_close_waits_for_a_generation_that_cannot_be_cancelled(self):
        self.impatient_sessions()
        self.sim = self.engine(supports_cancel=False)
        pool = server.ReplicaPool([server.ReplicaWorker(0, "0", self.sim.engine, None)])
        client = self.connect(self.serve(voice=MockVoice(self, None), pool=pool))
        self.sim.sim.hold_gen_after = 1
        self.ask(client, max_response_output_tokens=3)
        self.until(client, "response.audio.delta")
        closing = self.close_until_joining()  # every handler has returned, and the engine still generates
        self.assertEqual(len(self.handler.realtime_sessions), 0)
        self.assertEqual(pool.replicas[0].in_flight, 1)
        self.assertIn("realtime-llm", [t.name for t in threading.enumerate()])
        self.assertTrue(closing.thread.is_alive())
        self.sim.sim.hold_gen_after = None
        self.assertIsNone(closing.join(self, WAIT).error)
        self.assertEqual(pool.replicas[0].in_flight, 0)
        self.assertNotIn("realtime-llm", [t.name for t in threading.enumerate()])
        self.sim.assert_healthy()

    def impatient_sessions(self):
        """Sessions that give up on their LLM thread at once, so that only server_close() can wait for it."""
        _, bridge = server._voice_bridge()
        self.enterContext(patch.object(bridge, "RealtimeSession", functools.partial(
            bridge.RealtimeSession, join_timeout_s=0.01)))

    def close_until_joining(self):
        """Call server_close() on a thread. Returns when every handler has ended and it is about to join the LLMs."""
        sessions, joining = self.handler.realtime_sessions, threading.Event()
        join = sessions.join_generators

        def join_generators():
            joining.set()
            join()
        sessions.join_generators = join_generators
        closing = engine_tests._Call(self.stop)
        ws_tests.wait_for(joining)
        return closing

    def assert_held(self, closing, seconds=0.3):
        """server_close() does not return, and the turn keeps its lease. Callers look at their events every 0.1 s."""
        closing.thread.join(seconds)
        self.assertTrue(closing.thread.is_alive())
        self.assertEqual(self.pool.replicas[0].in_flight, 1)

    def paused_generator(self, after_tracking):
        """A turn whose LLM thread stops right before, or right after, track_generator()."""
        self.impatient_sessions()
        host = self.serve(voice=MockVoice(self, None), max_in_flight=1)
        sessions, self.tracked = self.handler.realtime_sessions, []
        paused, resume = threading.Event(), threading.Event()
        self.addCleanup(resume.set)
        track, self.pool.acquire = sessions.track_generator, Mock(side_effect=self.pool.acquire)

        def pause():
            paused.set()
            ws_tests.wait_for(resume)

        def track_generator():
            if not after_tracking:
                pause()
            self.tracked.append(track())
            if after_tracking:
                pause()
            return self.tracked[-1]
        sessions.track_generator = track_generator
        self.ask(self.connect(host))
        ws_tests.wait_for(paused)
        return resume, next(t for t in threading.enumerate() if t.name == "realtime-llm")

    def test_no_lease_is_taken_after_server_close_has_returned(self):
        resume, thread = self.paused_generator(after_tracking=False)
        self.stop()
        self.assertTrue(thread.is_alive())
        resume.set()
        thread.join(WAIT)
        self.assertFalse(thread.is_alive())
        self.pool.acquire.assert_not_called()
        self.assertEqual(self.tracked, [False])
        self.assertEqual((self.pool.replicas[0].in_flight, self.pool.replicas[0].requests_total), (0, 0))
        self.assertEqual(self.commands(), [])

    def test_server_close_waits_for_a_thread_that_is_about_to_take_its_lease(self):
        resume, thread = self.paused_generator(after_tracking=True)
        closing = self.close_until_joining()
        closing.thread.join(0.1)
        self.assertTrue(closing.thread.is_alive())
        resume.set()
        self.assertIsNone(closing.join(self, WAIT).error)
        self.assertFalse(thread.is_alive())
        self.assertEqual(self.tracked, [True])
        self.pool.acquire.assert_not_called()  # its turn was cancelled meanwhile
        self.assertEqual((self.pool.replicas[0].in_flight, self.commands()), (0, []))

    def test_a_multi_slot_worker_that_does_not_answer_the_reset_after_x_is_retired(self):
        self.impatient_sessions()
        pool = self.wide_pool(drain_timeout=0.3)
        engine, sim, at_release, release = self.sim.engine, self.sim.sim, [], pool.release

        def record(replica, **options):
            at_release.append((engine.broken, engine._stdin_closed, replica.in_flight))
            release(replica, **options)
        pool.release = record
        client = self.connect(self.serve(voice=MockVoice(self, None), pool=pool))
        sim.hold_gen_after = 1
        self.ask(client, temperature=0.8)
        self.until(client, "response.audio.delta")
        sim.stall_reset = True
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            closing = self.close_until_joining()
            self.assertIsNone(closing.join(self, WAIT).error)
        self.assertEqual(self.commands(), ["R", "S", "KP", "G2", "X", "R"])
        self.assertEqual((sim.gen_cancels, engine._stall_timeout), (1, None))
        self.assertEqual(at_release, [(True, True, 1)])  # the lease lasted until the worker was retired
        self.assertEqual(pool.replicas[0].in_flight, 0)
        self.assertTrue(pool.all_retired())
        self.sim.assert_retired()
        self.assertIn("wide worker reset failed (WorkerPipeError)", stderr.getvalue())

    def check_silent_step(self, command, **session):
        """The engine says nothing to `command`. server_close() must end within the short drain limit all the same."""
        self.impatient_sessions()
        pool = self.wide_pool(drain_timeout=0.15)
        sim = self.sim.sim
        sim._send = lambda *_lines: None
        client = self.connect(self.serve(voice=MockVoice(self, None), pool=pool))
        self.ask(client, **session)
        self.assertTrue(sim.wait_for(lambda s: s.commands, WAIT))
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertLess(self.timed(self.stop), 0.5)
        self.assertEqual([c for c in self.commands() if c != "X"], [command])  # an exclusive request also gets an X
        self.assertTrue(self.sim.engine._retired)
        self.assertEqual(pool.replicas[0].in_flight, 0)
        self.assertTrue(pool.all_retired())
        self.assertEqual(pool.replicas[0].scheduler._active, {})
        self.sim.assert_retired()
        self.assertIn("wide worker reset failed (WorkerPipeError)", stderr.getvalue())

    def test_server_close_retires_a_multi_slot_worker_that_is_silent_in_a_wide_step(self):
        self.check_silent_step("W")

    def test_server_close_retires_a_multi_slot_worker_that_is_silent_in_the_first_reset(self):
        self.check_silent_step("R", temperature=0.8)

    def test_a_long_generation_that_cannot_be_cancelled_is_not_silent(self):
        replica = self.wide_pool(drain_timeout=0.3, supports_cancel=False, tok_s=0.05).replicas[0]
        cancel = threading.Event()
        started = time.monotonic()
        call = engine_tests._Call(replica.generate_with_reason, [1, 2, 3], 20, [], lambda _tid: cancel.set(),
                                  cancel_event=cancel, sampling=b"S temp=1\n")
        self.assertIsInstance(call.join(self, WAIT).error, concurrent.futures.CancelledError)
        self.assertGreater(time.monotonic() - started, 0.6)  # more than twice the drain limit
        self.assertEqual(self.sim.sim.toks_sent, 20)
        self.sim.assert_healthy()

    def test_part_of_a_line_buys_no_time(self):
        replica = self.wide_pool(drain_timeout=0.2).replicas[0]
        engine, sim, cancel = self.sim.engine, self.sim.sim, threading.Event()

        def send(*_lines):  # a byte now and then, but never the end of the reply
            deadline = time.monotonic() + 3
            while not engine._aborted and time.monotonic() < deadline:
                os.write(sim.out_w, b"@")
                threading.Event().wait(0.02)
        sim._send = send
        call = engine_tests._Call(replica.generate_with_reason, [1, 2, 3], 4, [], lambda _tid: None,
                                  cancel_event=cancel)
        self.assertTrue(sim.wait_for(lambda s: s.commands, WAIT))
        with contextlib.redirect_stderr(io.StringIO()):
            started = time.monotonic()
            cancel.set()
            self.assertIsInstance(call.join(self, WAIT).error, concurrent.futures.CancelledError)
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertTrue(engine._retired)

    def test_a_reset_behind_a_command_without_a_reply_is_bounded_too(self):
        self.wide_pool(drain_timeout=0.2)
        engine, sim = self.sim.engine, self.sim.sim
        sim.stall_reset = True
        other = engine_tests._Call(server._exchange_line, engine, b"R\n")  # as another client's E would, for one
        self.assertTrue(sim.wait_for(lambda s: s.commands == ["R"], WAIT))
        reset = engine_tests._Call(engine.reset).join(self, WAIT)
        self.assertIsInstance(reset.error, server.WorkerPipeError)
        self.assertIsInstance(other.join(self, WAIT).error, server.WorkerPipeError)
        self.assertEqual(self.commands(), ["R"])
        self.sim.assert_retired()

    def blocked_step(self):
        """Replace the engine's wide step by one that owns the pipe until the gate opens, as a long native step does."""
        engine, started, gate = self.sim.engine, threading.Event(), threading.Event()
        self.addCleanup(gate.set)

        def wide_step(rows):
            with engine.lock:
                started.set()
                ws_tests.wait_for(gate)
            return [100] * len(rows)
        engine.wide_step = wide_step
        return started, gate

    def test_server_close_waits_for_the_wide_step_of_a_cancelled_turn(self):
        self.impatient_sessions()
        pool = self.wide_pool()
        scheduler, (started, gate) = pool.replicas[0].scheduler, self.blocked_step()
        self.ask(self.connect(self.serve(voice=MockVoice(self, None), pool=pool)))  # greedy: an ordinary wide request
        ws_tests.wait_for(started)
        closing = self.close_until_joining()
        self.assert_held(closing)
        self.assertEqual((list(scheduler._active), scheduler._active[0].phase), ([0], "prefill"))
        self.assertTrue(self.sim.engine.lock.locked())
        gate.set()
        self.assertIsNone(closing.join(self, WAIT).error)
        self.assertEqual((scheduler._active, sorted(scheduler._free_slots)), ({}, list(range(8))))
        self.assertEqual((pool.replicas[0].in_flight, self.commands()), (0, []))
        self.sim.assert_healthy()

    def test_a_cancelled_wide_request_returns_with_its_slot_and_a_queued_one_at_once(self):
        replica = self.wide_pool().replicas[0]
        scheduler, (started, gate) = replica.scheduler, self.blocked_step()
        cancels, calls = [threading.Event(), threading.Event()], []
        for cancel in cancels:
            calls.append(engine_tests._Call(replica.generate_with_reason, [1, 2, 3], 4, [], lambda _tid: None,
                                            cancel_event=cancel))
            ws_tests.wait_for(started)
        with scheduler._cond:
            self.assertTrue(scheduler._cond.wait_for(lambda: scheduler._waiting, WAIT))
        cancels[1].set()
        self.assertIsInstance(calls[1].join(self, WAIT).error, concurrent.futures.CancelledError)
        self.assertEqual((len(scheduler._waiting), list(scheduler._active)), (0, [0]))
        cancels[0].set()
        calls[0].thread.join(0.3)
        self.assertTrue(calls[0].thread.is_alive())
        self.assertEqual(list(scheduler._active), [0])
        gate.set()
        self.assertIsInstance(calls[0].join(self, WAIT).error, concurrent.futures.CancelledError)
        self.assertEqual(scheduler._active, {})

    def test_a_failed_wide_step_keeps_its_lease_until_the_reset_is_acknowledged(self):
        replica, sim = self.wide_pool().replicas[0], self.sim.sim
        self.sim.engine.wide_step = Mock(side_effect=server.WorkerError("bad step"))
        sim.stall_reset = True
        call = engine_tests._Call(replica.generate_with_reason, [1, 2, 3], 4, [], lambda _tid: None)
        self.assertTrue(sim.wait_for(lambda s: s.commands == ["R"], WAIT))
        call.thread.join(0.3)
        self.assertTrue(call.thread.is_alive())
        sim._send(b"@@OK")
        self.assertRegex(str(call.join(self, WAIT).error), "bad step")
        self.assertEqual((replica.scheduler._active, replica.scheduler.recovery_resets), ({}, 1))
        self.sim.assert_healthy()

    def test_a_completed_exclusive_turn_keeps_its_lease_until_the_reset_is_acknowledged(self):
        self.impatient_sessions()
        pool, sim = self.wide_pool({"wide_cache": "1", "slot_chunk": "1"}), self.sim.sim
        client = self.connect(self.serve(voice=MockVoice(self, None), pool=pool))
        sim.hold_gen_after = 1
        self.ask(client, max_response_output_tokens=2, temperature=0.8)
        self.until(client, "response.audio.delta")
        sim.stall_reset, sim.hold_gen_after = True, None
        self.assertTrue(sim.wait_for(lambda s: s.commands.count("R") == 2, WAIT))
        self.assertTrue(sim.snapshot()["replies"][-1].startswith(b"@@DONE 2 "))  # not cancelled
        closing = self.close_until_joining()
        self.assert_held(closing)
        sim._send(b"@@OK")
        self.assertIsNone(closing.join(self, WAIT).error)
        self.assertEqual((pool.replicas[0].in_flight, pool.replicas[0].tokens_generated), (0, 2))
        self.assertEqual(self.commands(), ["R", "S", "KP", "G2", "R", "S"])
        self.sim.assert_healthy()

    def test_a_stop_string_ends_the_turn_and_is_not_spoken(self):
        host = self.serve(voice=MockVoice(self, None))
        pieces = iter([b"First answer. <|im", b"_end|> never spoken"])
        with patch.object(ByteTok, "piece_bytes", lambda _self, _tid: next(pieces)):
            client = self.connect(host)
            self.ask(client)
            done = self.until(client, "response.done")["response"]
            self.stop()
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["output"][0]["content"][0]["transcript"].strip(), "First answer.")

    def test_prompts_and_stops_equal_those_of_chat_completions_without_thinking(self):
        messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi <|im_end|>"},
                    {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Go on"}]
        for arch, effort in (("qwen35", "off"), ("qwen4exp", "off"), ("gemma4", None), ("llama", None), ("phi3", None),
                             ("inkling2", "none"), ("deepseek41", "none"), ("muse-glimmer", "low")):
            calls = []

            def generate(ids, _n, stops, _on_token, calls=calls, **_options):
                calls.append((ids, stops))
                return 0, "stop"
            engine = SimpleNamespace(arch=arch, eos_id=2, ctx=8192, slots=2)
            replica = server.ReplicaWorker(0, "0", engine, SimpleNamespace(generate_with_reason=generate, stats=dict))
            pool = server.ReplicaPool([replica])
            handler = server.make_http_handler(pool, ByteTok(), "native", "m", ["0"], 0)
            request, body = handler.__new__(handler), json.dumps({
                "messages": messages, **({"reasoning_effort": effort} if effort else {})}).encode()
            request.command, request.path, request._json = "POST", "/v1/chat/completions", Mock()
            request.rfile, request.headers = io.BytesIO(body), {"Content-Length": str(len(body))}
            request.do_POST()
            framing = server._active_qwen35_framing(engine, "m", "preserve")
            turn = server._RealtimeTurn(replica, (pool, engine, ByteTok(), "m", ["0"], "", framing, "none", -1))
            turn.generate(messages, on_text=Mock(), on_tx_id=Mock(), cancel_event=threading.Event(), sampling=None,
                          max_tokens=9)
            with self.subTest(arch):
                self.assertEqual(request._json.call_args.args[0], 200)
                self.assertEqual(bytes(calls[1][0]).decode(), bytes(calls[0][0]).decode())
                self.assertEqual(calls[1], calls[0])

    def test_admission_limit_counts_turns(self):
        host = self.serve(voice=MockVoice(self, None), max_in_flight=1)
        first, second = self.connect(host), self.connect(host)
        self.sim.sim.hold_gen_after = 1
        self.ask(first)
        self.until(first, "response.audio.delta")
        self.ask(second)
        with self.assertRaisesRegex(AssertionError, "Generation capacity is full"):
            self.until(second, "response.done")

    def test_studio_routing(self):
        specs = [studio_tests.make_spec("big", ["main"]), studio_tests.make_spec("small", ["fast"]),
                 studio_tests.make_spec("ears", kind="stt")]
        spawn = studio_tests.SpawnRecorder()
        registry = res.ModelRegistry(studio_tests.make_config(specs), spawn, mem_available_mib_fn=lambda: 200_000)
        self.addCleanup(registry.close)
        lanes, acquire = [], registry.acquire

        def record(model, **options):
            lanes.append((model, options["lane"]))
            return acquire(model, **options)
        registry.acquire = record
        host = self.serve(voice=MockVoice(self), token=TOKEN, registry=registry,
                          cors_config=res.CorsConfig((ORIGIN,), True))
        good = {"Authorization": f"Bearer {TOKEN}"}
        for query, status, code in (("?model=gpt-4o-realtime", 404, "model_not_found"),
                                    ("?model=ears", 501, "unsupported_model_kind")):
            got, _, response = self.handshake(host, REALTIME + query, good)
            self.assertEqual((got, json.load(response)["error"]["code"]), (status, code))
        for query, model in (("", "small"), ("?model=main", "big"), ("?model=small", "small")):
            client = self.connect(host, REALTIME + query, headers=good)
            self.assertEqual(self.until(client, "session.created")["session"]["model"], model)
            self.ask(client)
            self.assertEqual(self.until(client, "response.done")["response"]["status"], "completed")
            client.close()
        self.stop()
        self.assertEqual(lanes, [("small", "interactive"), ("big", "interactive"), ("small", "interactive")])
        self.assertEqual(sorted(spawn.specs), ["big", "small"])  # loaded by the first turn, and only once
        self.assertEqual([(len(p.released), p._in_flight) for p in spawn.pools], [(2, 0), (1, 0)])

    def test_studio_releases_the_replica_that_the_turn_ended_on(self):
        registry = res.ModelRegistry(studio_tests.make_config([studio_tests.make_spec("a")]),
                                     studio_tests.SpawnRecorder(), mem_available_mib_fn=lambda: 200_000)
        self.addCleanup(registry.close)
        used, released, release = [], [], registry.release

        def generate(turn, *_args, **_options):  # as affinity does when another replica has the conversation
            used.append(turn.replica)
            turn.replica = SimpleNamespace(engine=turn.replica.engine)
            used.append(turn.replica)
            return "stop"

        def record(leased, replica, **options):
            released.append(replica)
            release(leased, used[0], **options)
        registry.release = record
        self.enterContext(patch.object(server._RealtimeTurn, "generate", generate))
        client = self.connect(self.serve(voice=MockVoice(self, None), registry=registry))
        self.ask(client)
        self.until(client, "response.done")
        self.stop()
        self.assertEqual(len(released), 1)
        self.assertIs(released[0], used[1])

    def test_studio_load_failure_does_not_tell_the_client_why(self):
        registry = res.ModelRegistry(studio_tests.make_config([studio_tests.make_spec("a")]),
                                     Mock(side_effect=RuntimeError("no /home/someone/a.gguf")),
                                     mem_available_mib_fn=lambda: 200_000)
        self.addCleanup(registry.close)
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            client = self.connect(self.serve(voice=MockVoice(self, None), registry=registry))
            self.ask(client)
            with self.assertRaisesRegex(AssertionError, "see the server log") as caught:
                self.until(client, "response.done")
            self.stop()
        self.assertNotIn("someone", str(caught.exception))
        self.assertIn("someone", stderr.getvalue())

    def test_a_wide_replica_is_cancelled_through_its_scheduler(self):
        started = threading.Event()

        def generate(_ids, _n, _stops, on_token, cancel_event, sampling, **_options):
            self.assertIsNone(sampling)
            on_token(100)
            started.set()
            ws_tests.wait_for(cancel_event)
            raise concurrent.futures.CancelledError
        sim = self.engine()
        pool = server.ReplicaPool([server.ReplicaWorker(
            0, "0", sim.engine, SimpleNamespace(generate_with_reason=generate, stats=dict))])
        client = self.connect(self.serve(voice=MockVoice(self, None), pool=pool))
        self.ask(client)
        self.assertTrue(started.wait(WAIT))
        client.send(json.dumps({"type": "response.cancel"}))
        self.assertEqual(self.until(client, "response.done")["response"]["status"], "cancelled")
        self.stop()
        self.assertEqual((pool.replicas[0].in_flight, pool.replicas[0].tokens_generated), (0, 1))
        self.assertEqual(sim.sim.snapshot()["commands"], [])

    def test_server_close_ends_every_session(self):
        host = self.serve(voice=MockVoice(self, None))
        talking, idle, stream = self.connect(host), self.connect(host), self.connect(host, STREAM)
        self.until(idle, "session.created")
        self.sim.sim.hold_gen_after = 1
        self.ask(talking)
        self.until(talking, "response.audio.delta")
        stream.send(json.dumps({"type": "reset", "seq": 1}))
        self.assertEqual(json.loads(stream.recv(WAIT))["seq"], 1)
        self.assertEqual(len(self.handler.realtime_sessions), 3)
        self.assertLess(self.timed(self.stop), 4.0)  # a client that does not answer the Close costs 1 s
        self.assertEqual(len(self.handler.realtime_sessions), 0)
        for client in (talking, idle, stream):
            with self.assertRaises(ws.WsClosed) as caught:
                while True:
                    client.recv(WAIT)
            self.assertEqual(caught.exception.code, 1001)
        self.assertEqual(self.commands(), ["KP", "G2", "X"])
        self.sim.assert_healthy()
        with self.handler.realtime_sessions.register(ws.StopEvent()) as late:
            self.assertTrue(late.is_set())  # one that was still in its handshake

    @staticmethod
    def timed(action):
        started = ws_tests.time.monotonic()
        action()
        return ws_tests.time.monotonic() - started


class StreamTests(WireCase):
    def test_messages_both_ways(self):
        voice = MockVoice(self)
        client = self.connect(self.serve(voice=voice, token=TOKEN), f"{STREAM}?token={TOKEN}")
        client.send(b"\1\0" * 1600)
        client.send(json.dumps({"type": "commit"}))
        self.assertEqual(json.loads(client.recv(WAIT))["text"], "Tell me")
        self.assertEqual(bytes(voice.audio), b"\1\0" * 1600)
        client.close(4000, "bye")
        self.stop()
        self.assertEqual(len(self.handler.realtime_sessions), 0)
        self.assertEqual([(r.path, r.headers["Authorization"]) for r in voice.requests], [(STREAM, f"Bearer {TOKEN}")])

    def test_voice_server_that_is_down_or_refuses_us(self):
        with socket.create_server(("127.0.0.1", 0)) as unused:
            down = f"http://127.0.0.1:{unused.getsockname()[1]}"
        for voice in (down, MockVoice(self, "another token")):
            client = self.connect(self.serve(voice=voice, token=TOKEN), headers={"X-Arcane-Pair-Token": TOKEN},
                                  path=STREAM)
            with self.assertRaises(ws.WsClosed) as caught:
                client.recv(WAIT)
            self.assertEqual((caught.exception.code, caught.exception.reason), (1011, "upstream unavailable"))


class ProxyTests(WireCase):
    AUTH = {"Authorization": f"Bearer {TOKEN}"}

    def speak(self, host, headers=None, path="/v1/audio/speech", **body):
        return self.request(host, "POST", path, json.dumps({"input": "hi", **body}),
                            {"Content-Type": "application/json", **self.AUTH, **(headers or {})})

    def test_speech_voices_and_transcriptions(self):
        voice = MockVoice(self)
        host = self.serve(voice=voice, token=TOKEN, origins=ORIGIN)
        for prefix in ("/v1", ""):
            response = self.speak(host, {"Origin": ORIGIN, "Cookie": "private", "X-Arcane-Request-Id": "r1"},
                                  prefix + "/audio/speech", voice="af_heart")
            self.assertEqual((response.status, response.read()), (200, b"\1\0" * 2400))
            for name, value in (("X-Arcane-Audio-Sample-Rate", "24000"), ("X-Arcane-Audio-Duration-Ms", "100"),
                                ("X-Arcane-Audio-Synth-Ms", "12"), ("Content-Type", "application/octet-stream"),
                                ("Access-Control-Allow-Origin", ORIGIN)):
                self.assertEqual(response.headers.get_all(name), [value])
            response = self.request(host, "GET", prefix + "/audio/voices", headers={"X-Arcane-Pair-Token": TOKEN})
            self.assertEqual((response.status, json.load(response)), (200, {"voices": ["af_heart"]}))
            response = self.request(host, "POST", prefix + f"/audio/transcriptions?sample_rate=16000&token={TOKEN}",
                                    b"\0\1" * 9, {"Content-Type": "audio/pcm", "X-Sample-Rate": "16000",
                                                   "X-Response-Format": "text", **self.AUTH})
            self.assertEqual((response.status, response.read(), response.headers["Content-Type"]),
                             (200, b"spoken words", "text/plain; charset=utf-8"))
        self.assertEqual([(r.method, r.path) for r in voice.requests], [
            ("POST", "/v1/audio/speech"), ("GET", "/v1/audio/voices"),
            ("POST", "/v1/audio/transcriptions?sample_rate=16000")] * 2)
        speech, _, transcription = voice.requests[:3]
        self.assertEqual(json.loads(speech.body), {"input": "hi", "voice": "af_heart"})
        self.assertEqual(speech.headers["X-Arcane-Request-Id"], "r1")
        self.assertEqual(transcription.headers["X-Response-Format"], "text")
        self.assertEqual((transcription.body, transcription.headers["Content-Type"],
                          transcription.headers["X-Sample-Rate"]), (b"\0\1" * 9, "audio/pcm", "16000"))
        for request in voice.requests:
            self.assertEqual(request.headers["Authorization"], f"Bearer {TOKEN}")
            for name in ("Origin", "Cookie", "X-Arcane-Pair-Token"):
                self.assertNotIn(name, request.headers)

    def test_chunks_are_relayed_as_they_come(self):
        voice = MockVoice(self, wait_first_chunk=True)
        host = self.serve(voice=voice, token=TOKEN, origins=ORIGIN)
        response = self.speak(host, {"Origin": ORIGIN}, stream=True, response_format="pcm")
        self.assertEqual(response.headers["Transfer-Encoding"], "chunked")
        self.assertEqual(response.headers["X-Arcane-Audio-Synth-Ms"], "12")
        self.assertEqual(response.headers.get_all("Access-Control-Allow-Origin"), [ORIGIN])
        self.assertEqual(response.read1(100), b"\1\0\2\0")
        voice.first_chunk_seen.set()
        self.assertEqual(response.read(), b"\3\0")

    def test_a_client_that_leaves_ends_the_synthesis(self):
        for stream, text in ((True, "until the client leaves"), (True, "silent before the headers"),
                             (False, "silent before the headers"), (False, "silent in the body")):
            with self.subTest(text, stream=stream), contextlib.redirect_stderr(io.StringIO()) as stderr:
                voice = MockVoice(self)
                conn = http.client.HTTPConnection(self.serve(voice=voice, token=TOKEN), timeout=WAIT)
                self.addCleanup(conn.close)
                conn.request("POST", "/v1/audio/speech", json.dumps({"input": text, "stream": stream}), self.AUTH)
                ws_tests.wait_for(voice.busy)
                conn.close()
                ws_tests.wait_for(voice.dropped)
                self.stop()
                self.assertEqual(stderr.getvalue(), "")

    def test_server_close_lets_a_silent_voice_server_finish(self):
        voice, polled = MockVoice(self), threading.Event()
        host, poll = self.serve(voice=voice, token=TOKEN), server._StreamCancel.poll_client

        def poll_client(cancel):
            closing = cancel.is_closing()
            poll(cancel)
            if closing:
                polled.set()
        self.enterContext(patch.object(server._StreamCancel, "poll_client", poll_client))
        answer = engine_tests._Call(lambda: self.speak(host, input="slow").read())
        ws_tests.wait_for(voice.busy)
        closing = engine_tests._Call(self.stop)
        ws_tests.wait_for(polled)  # the server's own SHUT_RD looks like a client that left
        voice.answer.set()
        self.assertEqual(answer.join(self, WAIT).result, b"\1\0" * 2400)
        self.assertIsNone(closing.join(self, WAIT).error)
        self.assertFalse(voice.dropped.is_set())

    def test_http_1_0_gets_plain_pcm(self):
        voice = MockVoice(self)
        voice.first_chunk_seen.set()
        host, port = self.serve(voice=voice, token=TOKEN).split(":")
        body = json.dumps({"input": "hi", "stream": True})
        with socket.create_connection((host, int(port)), timeout=WAIT) as client:
            client.sendall(f"POST /v1/audio/speech HTTP/1.0\r\nAuthorization: Bearer {TOKEN}\r\n"
                           f"Content-Length: {len(body)}\r\n\r\n{body}".encode())
            head, _, pcm = b"".join(iter(lambda: client.recv(4096), b"")).partition(b"\r\n\r\n")
        self.assertIn(b" 200 ", head)
        self.assertNotIn(b"transfer-encoding", head.lower())
        self.assertIn(b"Connection: close", head)
        self.assertEqual(pcm, b"\1\0\2\0\3\0")

    def test_no_last_chunk_for_a_client_that_left(self):
        self.serve(voice=MockVoice(self))
        for left in (False, True):
            relay = self.handler.__new__(self.handler)
            relay.request_version, relay.wfile = "HTTP/1.1", io.BytesIO()
            relay.send_response = relay.send_header = relay.end_headers = Mock()
            relay._relay_chunks(Mock(status=200, read1=Mock(side_effect=[b"\1\0", b""])), Mock(disconnected=left),
                                "application/octet-stream", {})
            self.assertEqual(relay.wfile.getvalue(), b"2\r\n\1\0\r\n" + (b"" if left else b"0\r\n\r\n"))

    def test_request_framing_and_size(self):
        voice, cap = MockVoice(self), 32 * 1024 * 1024 + 64 * 1024  # voice_server.hpp: kMaxTranscribeBodyBytes
        self.assertEqual(server._TRANSCRIPTION_BODY_BYTES, 64 * 1024 * 1024)  # of --audio-helper, as before
        host = self.serve(voice=voice, token=TOKEN)
        for status, *headers in ((400, ("Content-Length", "2"), ("Content-Length", "2")),
                                 (400, ("Content-Length", "2"), ("content-length", "3")),
                                 (400, ("Content-Length", "2, 2")),
                                 (400, ("Content-Length", "2"), ("X-Sample-Rate", "1"), ("X-Sample-Rate", "2")),
                                 (501, ("Transfer-Encoding", "chunked")),
                                 (501, ("Transfer-Encoding", "chunked"), ("Content-Length", "2")),
                                 (411,), (413, ("Content-Length", str(cap + 1))),
                                 (413, ("Content-Length", "0" * 5000 + str(cap + 1)))):
            with self.subTest(headers):
                conn = http.client.HTTPConnection(host, timeout=WAIT)
                self.addCleanup(conn.close)
                conn.putrequest("POST", "/v1/audio/transcriptions")
                for name, value in (*self.AUTH.items(), *headers):
                    conn.putheader(name, value)
                conn.endheaders()
                self.assertEqual(conn.getresponse().status, status)
        self.assertEqual(voice.requests, [])
        response = self.request(host, "POST", "/v1/audio/transcriptions", bytes(cap), self.AUTH)
        self.assertEqual((response.status, len(voice.requests[0].body)), (200, cap))
        response = self.request(host, "POST", "/v1/audio/transcriptions", b"ab",
                                {**self.AUTH, "Content-Length": "0" * 5000 + "2"})
        self.assertEqual((response.status, voice.requests[1].body), (200, b"ab"))

    def test_failures(self):
        host = self.serve(voice=MockVoice(self), token=TOKEN)
        self.assertEqual(self.speak(host, {"Authorization": "Bearer wrong"}).status, 401)
        response = self.speak(host, input="bad voice")
        self.assertEqual((response.status, json.load(response)["error"]["message"]), (400, "unknown voice"))
        response = self.speak(host, stream=True, input="cut")
        self.assertEqual(response.status, 200)
        with self.assertRaises(http.client.IncompleteRead):
            response.read()
        self.assertEqual(self.speak(host, input="x" * server._TTS_BODY_BYTES).status, 413)
        for length, status in ((None, 411), ("-1", 400), ("9" * 40, 413)):
            conn = http.client.HTTPConnection(host, timeout=WAIT)
            self.addCleanup(conn.close)
            conn.putrequest("POST", "/v1/audio/speech")
            for name, value in {**self.AUTH, **({"Content-Length": length} if length else {})}.items():
                conn.putheader(name, value)
            conn.endheaders()
            self.assertEqual(conn.getresponse().status, status)
        with socket.create_server(("127.0.0.1", 0)) as unused:
            down = f"http://127.0.0.1:{unused.getsockname()[1]}"
        for voice, message in ((down, "unavailable (ConnectionRefusedError)"),
                               (MockVoice(self, "another token"), "the same pairing token")):
            response = self.speak(self.serve(voice=voice, token=TOKEN))
            body = response.read().decode()
            self.assertEqual(response.status, 502)  # not 401: the client's own token is fine
            self.assertIn(message, body)
            self.assertNotIn(TOKEN, body)

    def test_helpers_come_first(self):
        voice = MockVoice(self)
        tts, ears = Mock(kind="cmd"), Mock(kind="cmd", supports_live_input=False)
        tts.voices.return_value, tts.synthesize.return_value = {"voices": ["helper"]}, b"RIFF"
        host = self.serve(voice=voice, tts_helper=tts, audio_helper=ears)
        self.assertEqual(json.load(self.request(host, "GET", "/v1/audio/voices")), {"voices": ["helper"]})
        self.assertEqual(self.speak(host).read(), b"RIFF")
        self.request(host, "POST", "/v1/audio/transcriptions", b"junk", {"Content-Type": "audio/wav"}).read()
        self.assertEqual(voice.requests, [])
        # One helper does not hide the voice server's other half.
        host = self.serve(voice=MockVoice(self, None), tts_helper=tts)
        self.assertEqual(self.request(host, "POST", "/v1/audio/transcriptions", b"x").read(), b"spoken words")

    def test_without_a_voice_server_nothing_changes(self):
        host = self.serve()
        for response, hint in ((self.request(host, "GET", "/v1/audio/voices"), "--tts-helper"),
                               (self.speak(host), "--tts-helper"),
                               (self.request(host, "POST", "/v1/audio/transcriptions", b"x"), "--audio-helper")):
            self.assertEqual(response.status, 400)
            self.assertIn(hint, json.load(response)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
