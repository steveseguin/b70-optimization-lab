#!/usr/bin/env python3
"""CPU-only pipe tests for Wave-P0 Track 0A X cancellation + KP prefix retention.

Uses real OS pipes and a scripted ``b70_engine --serve`` protocol simulator thread so the
tests exercise EngineWorker's real _write_all/_tx_lock/_read_pipe/_drain_deadline code paths.
Pure Python stdlib only; no GPU or model weights are touched.

Phases are reached through simulator holds and waits on what the simulator has *received*, never by
assuming that a returned pipe write was already consumed.
"""
from __future__ import annotations

import concurrent.futures
import errno
import io
import json
import os
import select
import selectors
import subprocess
import sys
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import universal_server as server  # noqa: E402


# How far a bounded wait may overrun its budget here: one 20 ms simulator poll, the reap and scheduling.
_SLACK_S = 0.12


def _lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class _HostPipe(io.FileIO):
    """The parent's end of a real pipe, as Popen(bufsize=0) hands it out, with hooks around close()."""

    before_close = None
    after_close = None

    def close(self):
        if self.closed:
            return
        fd = self.fileno()
        if self.before_close is not None:
            self.before_close()
        super().close()
        if self.after_close is not None:
            self.after_close(fd)


class _PipeEngineSim:
    """Single-slot engine speaking R/F/KP/G/G2/X/S/J/PC/E/Q over OS pipes.

    Follows b70_engine.cpp and serve_stdin_reader.hpp:
    - X cancels every command received before it, running or queued, and nothing after it. No idle reply.
    - KP keeps the live rows only when all of them are a prefix of the prompt. An exact match also needs
      pending_tok >= 0. Anything else resets and starts at row 0; there is no rewind to a common prefix.
    - G/G2 feeds each token after emitting it, so the last emitted token of a finished request is not in
      the KV. After a cancel it may or may not be (`cancel_commits_last`). pending_tok is -1 either way.
    - Any F/KP consumes or drops a staged PC load, and so does R. `needs_reset` refuses F/G2, not KP.
    """

    def __init__(self, *, chunk_tokens: int = 128, chunk_s: float = 0.02, tok_s: float = 0.004):
        self.in_r, self.host_in = os.pipe()    # the host ends belong to _StubProc's file objects
        self.host_out, self.out_w = os.pipe()
        self.chunk_tokens = max(1, chunk_tokens)
        self.chunk_s = chunk_s
        self.tok_s = tok_s

        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.commands: list[str] = []       # in the order received, X included
        self.replies: list[bytes] = []
        self.kv: list[int] = []
        self.pending_tok = -1
        self.needs_reset = False
        self.staged_pc: str | None = None
        self.pc_miss_ids: set[str] = set()
        self.mode = "idle"

        # Progress counters for wait_for()
        self.x_seen = 0
        self.idle_x = 0
        self.prefills_started = 0
        self.gens_started = 0
        self.chunks_done = 0
        self.toks_sent = 0
        self.errs_sent = 0
        self.prefill_cancels = 0
        self.gen_cancels = 0

        # Test controls
        self.hold_prefill_after: int | None = None   # stop after this many chunks until cleared or cancelled
        self.hold_gen_after: int | None = None       # the same for the tokens of one G/G2
        self.cancel_ack = threading.Event()          # cleared: X is received but its terminal line waits
        self.cancel_ack.set()
        self.cancel_commits_last = True
        self.gen_burst = 1                           # @@TOK lines (and a final @@DONE) per write, like MTP
        self.err_on_cancel: bytes | None = None      # answer a cancelled KP/G2 with this line
        self.err_delay_s = 0.0
        self.next_prefill_err: bytes | None = None
        self.stall_reset = False                     # R gets no reply
        self.ignore_gen_x = False
        self.line_override: dict[bytes, bytes] = {}  # b"@@FED"/b"@@TOK"/b"@@DONE" -> replacement, once each

        self.clean_exit = False
        self.stopped = threading.Event()
        self._running = True
        self._inbuf = bytearray()
        self._queue: list[tuple[int, str]] = []
        self._rx_seq = 0
        self._cancel_target = 0
        self._active_seq = 0
        self._next_t = 0.0
        self._start_t = 0.0
        self._prompt: list[int] = []
        self._restored = 0
        self._evaluated = 0
        self._chunks = 0
        self._cur = -1
        self._gen_max = 0
        self._gen_n = 0
        self._g2 = True

        self.thread = threading.Thread(target=self._run, name="fake-cancel-engine", daemon=True)
        self.thread.start()

    # ---- used by the tests
    def wait_for(self, predicate, timeout: float = 3.0) -> bool:
        with self.cond:
            return self.cond.wait_for(lambda: predicate(self), timeout)

    def snapshot(self) -> dict:
        with self.lock:
            return {name: (list(value) if isinstance(value, list) else value) for name, value in (
                (n, getattr(self, n)) for n in (
                    "commands", "replies", "prefill_cancels", "gen_cancels", "idle_x", "x_seen",
                    "staged_pc", "kv"))}

    def inject_eof(self) -> None:
        """Close engine stdout immediately so the worker observes EOF; the thread exits shortly after."""
        with self.cond:
            self._running = False
            self._close_out()
            self.cond.notify_all()

    # ---- engine
    def _close_out(self) -> None:
        fd, self.out_w = self.out_w, None
        if fd is not None:
            os.close(fd)

    def _send(self, *lines: bytes) -> None:
        with self.cond:
            if self.out_w is None or not self._running:
                return
            wire = []
            for line in lines:
                key = line.split()[0]
                wire.append(self.line_override.pop(key, line))
            self.replies.extend(wire)
            view = memoryview(b"".join(line + b"\n" for line in wire))
            try:
                while view:
                    view = view[os.write(self.out_w, view):]
            except OSError:
                self._running = False
            self.cond.notify_all()

    def _on_line(self, text: str) -> None:
        with self.cond:
            self.commands.append(text)
            if text == "X":
                self.x_seen += 1
                self._cancel_target = self._rx_seq
                if not self._active_seq and not self._queue:
                    self.idle_x += 1
            else:
                self._rx_seq += 1
                self._queue.append((self._rx_seq, text))
            self.cond.notify_all()

    def _pump_stdin(self, timeout: float) -> None:
        if os.name == "nt":
            # The real worker uses a blocking reader thread. Keep this single
            # simulator thread responsive to both the pipe and its step timer.
            import _winapi
            import msvcrt
            handle = msvcrt.get_osfhandle(self.in_r)
            until = time.monotonic() + timeout
            try:
                while not _winapi.PeekNamedPipe(handle, 0)[0]:
                    left = until - time.monotonic()
                    if left <= 0 or not self._running:
                        return
                    time.sleep(min(0.002, left))
            except BrokenPipeError:
                self._running = False
                return
        elif not select.select([self.in_r], [], [], max(0.0, timeout))[0]:
            return
        data = os.read(self.in_r, 65536)
        if not data:
            self._running = False
            return
        self._inbuf.extend(data)
        while (nl := self._inbuf.find(b"\n")) >= 0:
            line = bytes(self._inbuf[:nl]).decode("ascii").strip()
            del self._inbuf[: nl + 1]
            if line:
                self._on_line(line)

    def _cancelled(self) -> bool:
        return 0 < self._active_seq <= self._cancel_target

    def _done(self) -> None:
        with self.cond:
            self.mode = "idle"
            self._active_seq = 0
            self.cond.notify_all()

    def _count(self, name: str, n: int = 1) -> None:
        with self.cond:
            setattr(self, name, getattr(self, name) + n)
            self.cond.notify_all()

    def _ms(self) -> float:
        return max(0.01, (time.monotonic() - self._start_t) * 1000.0)

    def _fail(self, line: bytes) -> None:
        if server._reply_needs_reset(line):
            self.needs_reset = True
            self.kv = []
        self.pending_tok = -1
        if self.err_delay_s:
            time.sleep(self.err_delay_s)
        self._send(line)
        self._count("errs_sent")
        self._done()

    def _reset(self) -> None:
        self.kv = []
        self.pending_tok = -1
        self.needs_reset = False
        self.staged_pc = None

    def _begin(self, seq: int, text: str) -> None:
        self._active_seq = seq
        self._start_t = self._next_t = time.monotonic()
        cmd, *args = text.split()
        if cmd == "Q":
            self._send(b"@@BYE")
            self._running = False
        elif cmd == "R":
            self._reset()
            if not self.stall_reset:
                self._send(b"@@OK")
        elif cmd in ("F", "KP"):
            self._begin_prefill(cmd, [int(x) for x in args])
            return
        elif cmd in ("G", "G2"):
            if self.needs_reset:
                self.pending_tok = -1
                self._send(b"@@ERR needs_reset")
            else:
                self._gen_max, self._gen_n, self._g2 = int(args[0]), 0, cmd == "G2"
                self._cur, self.pending_tok = self.pending_tok, -1
                self.mode = "gen"
                self._count("gens_started")
                return
        elif cmd in ("S", "J"):
            self._send(b"@@OK")
        elif cmd == "PC":
            self._pc(*args)
        elif cmd in ("E", "E0"):
            self._send(b" ".join([b"@@IDS", *(b"%d" % b for b in bytes.fromhex("".join(args)))]))
        else:
            self._send(b"@@ERR unknown_cmd")
        self._done()

    def _pc(self, verb: str, session: str = "") -> None:
        if verb == "load":
            if self.kv or self.pending_tok >= 0:
                self._send(b"@@ERR bad_request PC: load needs an empty sequence (send R first)")
                return
            if session in self.pc_miss_ids:
                self.staged_pc = None
                self._send(b"@@PCMISS not_found 0.10")
                return
            self.staged_pc = session
            self._send(f"@@PCOK load {session} positions=1 bytes=8 ms=0.10".encode("ascii"))
        else:
            self._send(f"@@PCOK {verb} {session} positions=1 bytes=8 ms=0.10 evicted=0".encode("ascii"))

    def _begin_prefill(self, cmd: str, ids: list[int]) -> None:
        self.staged_pc = None   # consumed or dropped whatever happens next (it restores no rows here)
        self._prompt, self._restored, self._evaluated, self._chunks = ids, 0, 0, 0
        self.mode = "prefill"
        self._count("prefills_started")
        if self.next_prefill_err is not None:
            line, self.next_prefill_err = self.next_prefill_err, None
            self._fail(line)
            return
        if self.needs_reset and cmd == "F":
            self.pending_tok = -1
            self._send(b"@@ERR needs_reset")
            self._done()
            return
        if self._cancelled():   # cancelled while queued: the sequence is untouched
            self.pending_tok = -1
            self._count("prefill_cancels")
            self._send(b"@@FED %d -1 0.00 restored=0 eval=0 restore_ms=0.00 cancelled=1" % len(ids))
            self._done()
            return
        if cmd == "F":          # appends at the current position
            self.pending_tok = -1
            return
        whole = bool(self.kv) and not self.needs_reset and _lcp(self.kv, ids) == len(self.kv)
        if whole and (len(self.kv) < len(ids) or self.pending_tok >= 0):
            self._restored = len(self.kv)
            if len(self.kv) == len(ids):
                return          # the pending prediction already answers this prompt
        else:
            self._reset()
        self.pending_tok = -1

    def _step_prefill(self) -> float:
        """Advance the prefill. Returns how long to wait for input before the next step."""
        left = len(self._prompt) - self._restored - self._evaluated
        if self._cancelled():
            if not self.cancel_ack.is_set():
                return 0.002
            self._count("prefill_cancels")
            if self.err_on_cancel is not None:
                self._fail(self.err_on_cancel)
                return 0.0
            self.pending_tok = -1
        elif left:
            if self.hold_prefill_after is not None and self._chunks >= self.hold_prefill_after:
                return 0.002
            wait = self._next_t - time.monotonic()
            if wait > 0:
                return wait
            step = min(self.chunk_tokens, left)
            at = self._restored + self._evaluated
            with self.lock:
                self.kv.extend(self._prompt[at:at + step])
            self._evaluated += step
            self._chunks += 1
            self._next_t = time.monotonic() + self.chunk_s
            self._count("chunks_done")
            return 0.0
        elif self.pending_tok < 0:
            self.pending_tok = 100 + sum(self._prompt) * 7 % 800
        self._send(b"@@FED %d %d %.2f restored=%d eval=%d restore_ms=0.00%s" % (
            len(self._prompt), self.pending_tok, self._ms(), self._restored, self._evaluated,
            b" cancelled=1" if self._cancelled() else b""))
        self._done()
        return 0.0

    def _step_gen(self) -> float:
        cancelled = self._cancelled() and not self.ignore_gen_x
        if cancelled and not self.cancel_ack.is_set():
            return 0.002
        if cancelled:
            self._count("gen_cancels")
            if self._gen_n and self.cancel_commits_last:
                with self.lock:
                    self.kv.append(self._cur)
            if self.err_on_cancel is not None:
                self._fail(self.err_on_cancel)
                return 0.0
        elif self._gen_n < self._gen_max and self._cur >= 0:
            if self.hold_gen_after is not None and self._gen_n >= self.hold_gen_after:
                return 0.002
            wait = self._next_t - time.monotonic()
            if wait > 0:
                return wait
            lines = []
            for _ in range(min(self.gen_burst, self._gen_max - self._gen_n)):
                if self._gen_n:
                    with self.lock:
                        self.kv.append(self._cur)   # fed to compute the token below
                    self._cur = 100 + (self._cur * 13 + self._gen_n * 17) % 800
                lines.append(b"@@TOK %d" % self._cur)
                self._gen_n += 1
            finished = self._gen_n >= self._gen_max and self.gen_burst > 1
            self._next_t = time.monotonic() + self.tok_s
            if not finished:
                self._send(*lines)
                self._count("toks_sent", len(lines))
                return 0.0
            self._send(*lines, b"@@DONE %d %.2f" % (self._gen_n, self._ms()))
            self._count("toks_sent", len(lines))
            self._done()
            return 0.0
        self._send(b"@@DONE %d %.2f%s" % (self._gen_n, self._ms(),
                                         b" reason=cancelled" if cancelled and self._g2 else b""))
        self._done()
        return 0.0

    def _run(self) -> None:
        try:
            wait = 0.0
            while self._running:
                self._pump_stdin(wait)
                if not self._running:
                    break
                if self.mode == "prefill":
                    wait = self._step_prefill()
                elif self.mode == "gen":
                    wait = self._step_gen()
                elif self._queue:
                    with self.lock:
                        seq, text = self._queue.pop(0)
                    self._begin(seq, text)
                    wait = 0.0
                else:
                    wait = 0.02
            self.clean_exit = True
        finally:
            with self.cond:
                self._running = False
                self._close_out()
                os.close(self.in_r)
                self.stopped.set()
                self.cond.notify_all()


class _StubProc:
    """Popen stand-in whose stdin/stdout are real pipe descriptors."""

    def __init__(self, sim: _PipeEngineSim):
        self.sim = sim
        self.pid = 43210
        self.returncode: int | None = None
        self.stdin = _HostPipe(sim.host_in, "wb")
        self.stdout = _HostPipe(sim.host_out, "rb")
        self.on_poll = None

    def poll(self):
        if self.on_poll is not None:
            self.on_poll()
        if self.returncode is None and self.sim.stopped.is_set():
            self.returncode = 0 if self.sim.clean_exit else -15
        return self.returncode

    def terminate(self):
        self.sim.inject_eof()

    kill = terminate

    def wait(self, timeout=None):
        self.sim.thread.join(timeout=5.0 if timeout is None else timeout)
        if self.sim.thread.is_alive():
            raise subprocess.TimeoutExpired("fake-engine", timeout)
        if self.returncode is None:
            self.returncode = 0 if self.sim.clean_exit else -15
        return self.returncode


class _WorkerHarness:
    def __init__(self, case: unittest.TestCase, *, supports_cancel: bool = True,
                 chunk_s: float = 0.02, tok_s: float = 0.004, chunk_tokens: int = 128,
                 drain_timeout: float = 30.0):
        self.case = case
        self.sim = _PipeEngineSim(chunk_tokens=chunk_tokens, chunk_s=chunk_s, tok_s=tok_s)
        self.proc = _StubProc(self.sim)
        w = server.EngineWorker.__new__(server.EngineWorker)
        self.engine = w
        w.lock = threading.Lock()
        w._tx_lock = threading.RLock()
        w._rx_buf = bytearray()
        w._in_fd = self.proc.stdin.fileno()
        w._out_fd = self.proc.stdout.fileno()
        if os.name == "nt":
            w._pipe_writer = server._PipeWriter(w._in_fd)
        else:
            os.set_blocking(w._in_fd, False)   # as the constructor does for one slot
        w._drain_timeout = drain_timeout
        w._stall_timeout = 10.0
        w.supports_cancel = supports_cancel
        w.has_g2 = w.supports_g2 = True
        w.supports_sampling = True
        w.ready = True
        w.ctx = 65536
        w.has_native_ctx = True
        w.slots = 1
        w.card_spec = "0"
        w.arch = "qwen35"
        w.capabilities = {"cancel": "1" if supports_cancel else "0", "g2": "1"}
        w.proc = self.proc
        case.addCleanup(self.close)

    def close(self) -> None:
        self.sim.cancel_ack.set()
        self.proc.on_poll = None
        self.sim.inject_eof()
        self.sim.thread.join(timeout=3.0)
        if os.name == "nt":
            self.engine._close_pipes(reaped=True)
        self.proc.stdin.close()
        self.proc.stdout.close()

    def assert_healthy(self) -> None:
        case, w = self.case, self.engine
        case.assertFalse(w.broken)
        case.assertTrue(w.ready)
        case.assertFalse(w._stdin_closed)
        case.assertIsNone(self.proc.poll())
        case.assertIsNone(w._drain_deadline)
        case.assertFalse(w.lock.locked())

    def assert_retired(self) -> None:
        """Broken alone is not enough: the process is reaped and every descriptor is closed."""
        case, w = self.case, self.engine
        case.assertTrue(w.broken)
        case.assertFalse(w.ready)
        case.assertTrue(w._stdin_closed, "retire must close stdin through _close_locked")
        case.assertTrue(self.proc.stdin.closed)
        case.assertTrue(self.proc.stdout.closed)
        case.assertIsNotNone(self.proc.returncode, "the engine process was not reaped")
        case.assertFalse(self.sim.thread.is_alive())
        case.assertIsNone(w._drain_deadline)
        case.assertFalse(w.lock.locked())


class _Call:
    """Run a function in a thread and keep its outcome."""

    def __init__(self, fn, *args, **kwargs):
        self.result = None
        self.error: BaseException | None = None

        def run():
            try:
                self.result = fn(*args, **kwargs)
            except BaseException as exc:
                self.error = exc

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def join(self, case: unittest.TestCase, timeout: float = 5.0) -> "_Call":
        self.thread.join(timeout)
        case.assertFalse(self.thread.is_alive(), "thread did not finish")
        return self


@contextmanager
def _record_writes(w: server.EngineWorker):
    """Every os.write() to the engine's stdin. A pipe read cannot show this: it may merge or split writes."""
    writes: list[bytes] = []
    real_write = os.write

    def write(fd, data):
        written = real_write(fd, data)
        if fd == (w._pipe_writer._fd if w._pipe_writer is not None else w._in_fd):
            writes.append(bytes(data[:written]))
        return written

    with patch.object(server.os, "write", write):
        yield writes


def _gen_with_reason(w: server.EngineWorker, ids, n, tokens, cancel=None, **kw):
    return w.generate_with_reason(ids, n, [], tokens.append, cancel_event=cancel, **kw)


class CancelPrefixCapabilityTest(unittest.TestCase):
    def test_cap_cancel_parsed_into_supports_cancel(self):
        def make(*caps):
            with (patch.object(server.subprocess, "Popen"),
                  patch.object(server.EngineWorker, "_readline_bytes",
                               side_effect=[*caps, b"@@READY arch=qwen35 ctx=8192 kv=f16 slots=1\n"])):
                return server.EngineWorker("fake", None, 0, "0", "fake.gguf", 8192, "f16")

        w = make(b"@@CAP g2=1 cancel=1\n")
        self.assertTrue(w.supports_cancel)
        self.assertIs(server._health_capabilities(w.capabilities)["cancel"], True)
        self.assertFalse(make(b"@@CAP g2=1 cancel=0\n").supports_cancel)
        self.assertFalse(make(b"@@CAP g2=1\n").supports_cancel)

    def test_send_cancel_guards(self):
        h = _WorkerHarness(self, supports_cancel=False)
        self.assertFalse(h.engine.send_cancel())
        self.assertEqual(h.sim.snapshot()["commands"], [])

        h2 = _WorkerHarness(self, supports_cancel=True)
        h2.engine.broken = True
        self.assertFalse(h2.engine.send_cancel())
        h2.engine.broken = False
        self.assertTrue(h2.engine.send_cancel())


class CancelPrefixTransactionTests(unittest.TestCase):
    def test_a_x_during_g2_no_post_cancel_tokens_no_r_next_kp_clean(self):
        h = _WorkerHarness(self, supports_cancel=True, tok_s=0.005)
        cancel = threading.Event()
        tokens: list[int] = []

        def on_token(tid):
            tokens.append(tid)
            if len(tokens) == 3:
                cancel.set()

        with self.assertRaises(concurrent.futures.CancelledError):
            h.engine.generate_with_reason([10, 11, 12, 13], 200, [], on_token, cancel_event=cancel)

        snap = h.sim.snapshot()
        cmds = snap["commands"]
        self.assertFalse(any(c == "R" for c in cmds), f"no R allowed on cancel: {cmds}")
        self.assertEqual(sum(1 for c in cmds if c == "X"), 1, "X sent exactly once")
        self.assertTrue(any(c.startswith("KP ") for c in cmds))
        self.assertTrue(any(c.startswith("G2 ") for c in cmds))
        self.assertEqual(snap["gen_cancels"], 1)
        self.assertTrue(any(r.startswith(b"@@DONE") and b"reason=cancelled" in r for r in snap["replies"]))
        self.assertEqual(len(tokens), 3, "zero post-cancel on_token callbacks")
        self.assertFalse(h.engine.broken)
        self.assertFalse(h.engine._stdin_closed)
        self.assertIsNone(h.engine._drain_deadline)

        tokens2: list[int] = []
        n2, reason2 = _gen_with_reason(h.engine, [10, 11, 12, 13, 14], 8, tokens2)
        self.assertEqual((n2, reason2), (8, "length"))
        self.assertEqual(len(tokens2), 8)
        cmds_after = h.sim.snapshot()["commands"]
        self.assertFalse(any(c == "R" for c in cmds_after), f"still zero R after follow-up: {cmds_after}")
        self.assertIsNone(h.engine._drain_deadline)

    def test_b_x_during_kp_prefill_cancelled_fed_no_g2_no_r_next_kp_succeeds(self):
        h = _WorkerHarness(self, chunk_s=0.001, chunk_tokens=128)
        h.sim.hold_prefill_after = 3
        prompt = [1000 + (i % 500) for i in range(4096)]
        cancel = threading.Event()
        tokens: list[int] = []
        prefill_calls: list[int | None] = []
        call = _Call(h.engine.generate_with_reason, prompt, 16, [], tokens.append,
                     on_prefill=prefill_calls.append, cancel_event=cancel)
        self.assertTrue(h.sim.wait_for(lambda s: s.chunks_done == 3))
        cancel.set()
        self.assertIsInstance(call.join(self).error, concurrent.futures.CancelledError)
        snap = h.sim.snapshot()
        cmds = snap["commands"]
        self.assertEqual(cmds.count("X"), 1)
        self.assertFalse(any(c.startswith("G2") for c in cmds), "G2 must never be sent")
        self.assertNotIn("R", cmds)
        self.assertEqual((tokens, prefill_calls), ([], []))
        self.assertEqual(snap["prefill_cancels"], 1)
        self.assertIn(b"eval=384", snap["replies"][-1])
        self.assertTrue(snap["replies"][-1].endswith(b"cancelled=1"))
        self.assertEqual(snap["kv"], prompt[:384], "the committed chunks stay live")
        h.assert_healthy()

        # The same prompt again appends to the committed rows.
        h.sim.hold_prefill_after = None
        restored: list[int | None] = []
        self.assertEqual(_gen_with_reason(h.engine, prompt, 5, tokens, on_prefill=restored.append), (5, "length"))
        self.assertEqual((len(tokens), restored), (5, [384]))
        self.assertNotIn("R", h.sim.snapshot()["commands"])

    def test_c_late_idle_x_race_does_not_cancel_next_request(self):
        for max_tok in (1, 2, 4, 7):
            for _trial in range(3):
                h = _WorkerHarness(self, supports_cancel=True, tok_s=0.002)
                cancel = threading.Event()
                seen: list[int] = []

                def on_token(tid, n=max_tok, seen=seen):
                    seen.append(tid)
                    if len(seen) == n:
                        cancel.set()

                try:
                    h.engine.generate_with_reason([5, 6, 7], max_tok, [], on_token, cancel_event=cancel)
                except concurrent.futures.CancelledError:
                    pass
                follow: list[int] = []
                n, _ = _gen_with_reason(h.engine, [5, 6, 7, 8], 6, follow)
                self.assertEqual(n, 6)
                self.assertEqual(len(follow), 6)
                self.assertFalse(h.engine.broken)
                self.assertIsNone(h.engine._drain_deadline)
                h.close()

        h = _WorkerHarness(self, supports_cancel=True)
        first: list[int] = []
        _gen_with_reason(h.engine, [20, 21, 22], 4, first)
        self.assertTrue(h.engine.send_cancel())
        self.assertTrue(h.sim.wait_for(lambda s: s.idle_x == 1))
        second: list[int] = []
        n, _ = _gen_with_reason(h.engine, [20, 21, 22, 23], 5, second)
        self.assertEqual((n, len(second)), (5, 5))
        self.assertFalse(h.engine.broken)
        self.assertIsNone(h.engine._drain_deadline)

    def test_d_eof_during_kp_and_g2_retires_cleanly_without_deadlock(self):
        for stage in ("KP", "G2"):
            with self.subTest(stage=stage):
                h = _WorkerHarness(self, supports_cancel=True, tok_s=0.01)
                h.sim.hold_prefill_after = 0 if stage == "KP" else None
                h.sim.hold_gen_after = 1
                call = _Call(_gen_with_reason, h.engine, [30, 31, 32], 50, [])
                self.assertTrue(h.sim.wait_for(
                    (lambda s: s.prefills_started) if stage == "KP" else (lambda s: s.toks_sent)))
                t0 = time.monotonic()
                h.sim.inject_eof()
                self.assertIsInstance(call.join(self).error, server.WorkerPipeError)
                self.assertLess(time.monotonic() - t0, 3.0, "EOF retirement must not block")
                h.assert_retired()

                with self.assertRaises(server.WorkerPipeError):
                    _gen_with_reason(h.engine, [30], 5, [])
                self.assertIsNone(_Call(h.engine.close).join(self).error)

    def test_e_cancel0_preserves_legacy_pipelined_r_f_g2_and_recovery_reset(self):
        h = _WorkerHarness(self, supports_cancel=False, tok_s=0.01)
        self.assertFalse(h.engine.send_cancel())
        cancel = threading.Event()
        tokens: list[int] = []

        def on_token(tid):
            tokens.append(tid)
            if len(tokens) == 2:
                cancel.set()

        with _record_writes(h.engine) as writes, self.assertRaises(concurrent.futures.CancelledError):
            h.engine.generate_with_reason([40, 41, 42], 30, [], on_token, cancel_event=cancel)

        snap = h.sim.snapshot()
        self.assertFalse(any(c == "X" for c in snap["commands"]), "legacy path never sends X")
        self.assertEqual(sum(w.count(b"\n") for w in writes), 4, writes)
        request_writes = [w for w in writes if w != b"R\n"]   # the other write is the recovery reset
        self.assertEqual(len(request_writes), 1, f"legacy R/F/G2 must be pipelined in one write: {writes}")
        self.assertEqual(writes, [b"R\nF 40 41 42\nG2 30\n", b"R\n"])
        self.assertEqual(h.engine.recovery_resets, 1)
        r_indices = [i for i, c in enumerate(snap["commands"]) if c == "R"]
        self.assertGreaterEqual(len(r_indices), 2, f"legacy recovery sent R after drain: {snap['commands']}")
        self.assertTrue(h.engine.ready and not h.engine.broken)
        self.assertIsNone(h.engine._drain_deadline)

        toks2: list[int] = []
        n, reason = h.engine.generate_with_reason([40, 41], 4, [], toks2.append, session_id="sess1")
        self.assertEqual((n, reason), (4, "length"))
        self.assertIn("PC save sess1", h.sim.snapshot()["commands"])

    def test_f_concurrent_send_cancel_from_second_thread_while_lock_held(self):
        for stage in ("G2", "KP"):
            with self.subTest(stage=stage):
                h = _WorkerHarness(self, chunk_s=0.001)
                h.sim.hold_prefill_after = 1 if stage == "KP" else None
                h.sim.hold_gen_after = 1
                h.sim.cancel_ack.clear()
                call = _Call(_gen_with_reason, h.engine, [50 + i for i in range(512)], 300, [])
                self.assertTrue(h.sim.wait_for(
                    (lambda s: s.chunks_done) if stage == "KP" else (lambda s: s.toks_sent)))
                self.assertTrue(h.engine.lock.locked(), "generate_with_reason must hold self.lock")
                t0 = time.monotonic()
                self.assertTrue(h.engine.send_cancel())
                self.assertLess(time.monotonic() - t0, 0.5, "send_cancel blocked on self.lock")
                self.assertTrue(h.engine.lock.locked(), "the terminal line is still held back")
                self.assertTrue(h.sim.wait_for(lambda s: s.x_seen == 1))
                h.sim.cancel_ack.set()
                self.assertIsInstance(call.join(self).error, concurrent.futures.CancelledError)

                snap = h.sim.snapshot()
                self.assertNotIn("R", snap["commands"])
                self.assertEqual(snap["commands"].count("X"), 1)
                self.assertEqual(any(c.startswith("G2") for c in snap["commands"]), stage == "G2")
                self.assertIn(b"cancelled=1" if stage == "KP" else b"reason=cancelled", snap["replies"][-1])
                h.assert_healthy()
                h.sim.hold_prefill_after = h.sim.hold_gen_after = None
                follow: list[int] = []
                _gen_with_reason(h.engine, [50, 51, 52, 53], 4, follow)
                self.assertEqual(len(follow), 4)

    def test_g_kp_after_cancel_reuses_only_what_the_engine_can_append_to(self):
        for commits_last in (True, False):
            with self.subTest(commits_last=commits_last):
                h = _WorkerHarness(self)
                h.sim.cancel_commits_last = commits_last
                h.sim.hold_gen_after = 3
                prompt, tokens = [1, 2, 3, 4], []
                call = _Call(_gen_with_reason, h.engine, prompt, 50, tokens)
                self.assertTrue(h.sim.wait_for(lambda s: s.toks_sent == 3))
                self.assertTrue(h.engine.send_cancel())
                self.assertIsInstance(call.join(self).error, concurrent.futures.CancelledError)
                live = len(prompt) + (3 if commits_last else 2)
                sent = [int(r[6:]) for r in h.sim.snapshot()["replies"] if r.startswith(b"@@TOK ")]
                self.assertEqual(h.sim.snapshot()["kv"], (prompt + sent)[:live])

                h.sim.hold_gen_after = None
                restored: list[int | None] = []
                for ids in (prompt + sent + [9], prompt + [9]):   # an extension, then a divergent prompt
                    _gen_with_reason(h.engine, ids, 1, [], on_prefill=restored.append)
                self.assertEqual(restored, [live, 0], "a divergent prompt never rewinds to a common prefix")
                # The rows match exactly, but the prediction was already spent by the request above.
                _gen_with_reason(h.engine, prompt + [9], 1, [], on_prefill=restored.append)
                self.assertEqual(restored[-1], 0, "an exact match needs a pending prediction")
                # It is still pending when a client leaves between KP and G2.
                cancel = threading.Event()
                with self.assertRaises(concurrent.futures.CancelledError):
                    _gen_with_reason(h.engine, [7, 8, 9], 1, [], cancel, on_prefill=lambda _n: cancel.set())
                _gen_with_reason(h.engine, [7, 8, 9], 1, [], on_prefill=restored.append)
                self.assertEqual(restored[-1], 3)
                self.assertNotIn("R", h.sim.snapshot()["commands"])
                h.assert_healthy()


class CancelPrefixRegressionTests(unittest.TestCase):
    def test_err_after_x_is_terminal_and_resets_when_required(self):
        cases = [
            (b"@@ERR failed KP: injected boom", True),
            (b"@@ERR json_dead_end", True),
            (b"@@ERR needs_reset", True),
            (b"@@ERR bad_request prompt rejected", False),
        ]
        for err_line, expect_reset in cases:
            for source in ("cancel_event", "send_cancel"):
                with self.subTest(err=err_line, source=source):
                    h = _WorkerHarness(self, chunk_s=0.001, chunk_tokens=16)
                    h.sim.err_on_cancel = err_line
                    h.sim.hold_prefill_after = 1
                    cancel = threading.Event()
                    call = _Call(_gen_with_reason, h.engine, [100 + (i % 50) for i in range(2048)], 16, [], cancel)
                    self.assertTrue(h.sim.wait_for(lambda s: s.chunks_done == 1))
                    if source == "cancel_event":
                        cancel.set()
                    else:
                        self.assertTrue(h.engine.send_cancel())
                    self.assertIsInstance(call.join(self).error, concurrent.futures.CancelledError)
                    cmds = h.sim.snapshot()["commands"]
                    self.assertEqual(cmds.count("X"), 1)
                    self.assertFalse(any(c.startswith("G2") for c in cmds))
                    self.assertEqual("R" in cmds, expect_reset, f"cmds={cmds[1:]}")
                    h.assert_healthy()
                    # Follow-up proves pipe framing has no leftover error/prefill reply.
                    h.sim.hold_prefill_after = None
                    follow: list[int] = []
                    self.assertEqual(_gen_with_reason(h.engine, [1, 2, 3, 4], 4, follow), (4, "length"))
                    self.assertEqual(len(follow), 4)

    def test_err_without_x_during_kp_returns_appropriate_error_and_clean_pipe(self):
        h = _WorkerHarness(self, chunk_s=0.02)
        h.sim.next_prefill_err = b"@@ERR failed KP: graph error"
        with self.assertRaises(server.WorkerError):
            _gen_with_reason(h.engine, [1, 2, 3], 4, [])
        self.assertFalse(h.engine.broken)
        self.assertIn("R", h.sim.snapshot()["commands"])
        self.assertIsNone(h.engine._drain_deadline)
        out: list[int] = []
        self.assertEqual(_gen_with_reason(h.engine, [1, 2, 3], 3, out)[1], "length")
        self.assertEqual(len(out), 3)

    def test_send_cancel_ignores_15ms_drain_deadline_and_bounds_full_pipe(self):
        r_fd, w_fd = os.pipe()
        try:
            os.set_blocking(w_fd, False)
            # Fill pipe completely so X write must wait for reader progress.
            filler = b"z" * 65536
            try:
                while True:
                    os.write(w_fd, filler)
            except BlockingIOError:
                pass

            w = server.EngineWorker.__new__(server.EngineWorker)
            w._tx_lock = threading.RLock()
            w.lock = threading.Lock()
            w._stdin_closed = False
            w._cancel_sent = False
            w._cancel_write_failed = False
            w._pipe_writer = None
            w.broken = False
            w.ready = True
            w.supports_cancel = True
            w._in_fd = w_fd
            expired_deadline = time.monotonic() + 0.015
            w._drain_deadline = expired_deadline

            class _Proc:
                def poll(self):
                    return None

            w.proc = _Proc()
            result: list[bool] = []
            th = threading.Thread(target=lambda: result.append(w.send_cancel()))
            th.start()
            time.sleep(0.05)  # 15ms _drain_deadline has expired by now; X must still wait on its own 1s budget
            self.assertTrue(th.is_alive(), "send_cancel aborted on _drain_deadline instead of its own timeout")

            drained = bytearray()
            deadline = time.monotonic() + 1.0
            while b"X\n" not in drained and time.monotonic() < deadline:
                r, _, _ = select.select([r_fd], [], [], 0.05)
                if not r:
                    continue
                chunk = os.read(r_fd, 65536)
                drained.extend(chunk)
            th.join(timeout=1.0)
            self.assertFalse(th.is_alive())
            self.assertEqual(result, [True])
            self.assertIn(b"X\n", drained)
            self.assertFalse(w.broken)
            self.assertFalse(w._cancel_write_failed)

            # Full pipe again: bounded cancel write times out on its own budget and flags failure only.
            try:
                while True:
                    os.write(w_fd, filler)
            except BlockingIOError:
                pass
            with w._get_tx_lock():
                w._cancel_sent = False
            t0 = time.monotonic()
            ok = w._send_cancel_tx(timeout=0.06)
            elapsed = time.monotonic() - t0
            self.assertFalse(ok)
            self.assertLess(elapsed, 0.4)
            self.assertTrue(w._cancel_write_failed)
            self.assertFalse(w.broken, "cancel helper must not call _pipe_error/_retire_locked")
            self.assertFalse(w._stdin_closed)

            # Write error (closed read end -> EPIPE): returns False, sets flag, does not close stdin.
            os.close(r_fd)
            r_fd = -1
            with w._get_tx_lock():
                w._cancel_sent = False
                w._cancel_write_failed = False
            self.assertFalse(w._send_cancel_tx(timeout=0.1))
            self.assertTrue(w._cancel_write_failed)
            self.assertFalse(w.broken)
            self.assertFalse(w._stdin_closed)
        finally:
            if r_fd >= 0:
                os.close(r_fd)
            os.close(w_fd)

    def test_cancel_write_failure_during_generation_retires_under_lock(self):
        h = _WorkerHarness(self, tok_s=0.01)
        with patch.object(h.engine, "_write_cancel_bytes_locked", return_value=False):
            cancel = threading.Event()

            def on_t(_tid):
                cancel.set()

            with self.assertRaises(concurrent.futures.CancelledError):
                h.engine.generate_with_reason([1, 2, 3], 8, [], on_t, cancel_event=cancel)
        self.assertTrue(h.engine.broken)
        self.assertFalse(h.engine.lock.locked())
        self.assertIsNone(h.engine._drain_deadline)

    @contextmanager
    def _reused_stdin(self, h):
        """Hand the worker's stdin descriptor number to an unrelated pipe the instant it is closed."""
        canary_r, canary_w = os.pipe()
        os.set_blocking(canary_r, False)
        state = {"closing": [], "fd": None}

        def before_close():
            other: list[bool] = []

            def probe():   # an RLock would let the closing thread itself through
                got = h.engine._tx_lock.acquire(blocking=False)
                if got:
                    h.engine._tx_lock.release()
                other.append(got)

            t = threading.Thread(target=probe)
            t.start()
            t.join()
            state["closing"].append((h.engine._stdin_closed, h.engine._tx_lock._is_owned(), other[0]))

        def after_close(fd):
            os.dup2(canary_w, fd)
            state["fd"] = fd

        h.proc.stdin.before_close, h.proc.stdin.after_close = before_close, after_close

        def leaked() -> bytes:
            try:
                return os.read(canary_r, 4096)
            except BlockingIOError:
                return b""

        state["leaked"] = leaked
        try:
            yield state
        finally:
            for fd in (canary_r, canary_w, state["fd"]):
                if fd is not None:
                    os.close(fd)

    def test_send_cancel_racing_with_close_never_writes_to_a_reused_descriptor(self):
        for _trial in range(5):
            h = _WorkerHarness(self, chunk_s=0.001, chunk_tokens=16)
            h.sim.hold_prefill_after = 1
            with self._reused_stdin(h) as reuse:
                in_fd = h.engine._in_fd
                gen = _Call(_gen_with_reason, h.engine, list(range(512)), 32, [])
                self.assertTrue(h.sim.wait_for(lambda s: s.chunks_done == 1))
                stop = threading.Event()
                calls = [0, 0, 0]

                def cancel_loop(i):
                    while not stop.is_set():
                        h.engine.send_cancel()
                        calls[i] += 1
                        time.sleep(0.0005)

                loops = [_Call(cancel_loop, i) for i in range(3)]
                self.assertIsNone(_Call(h.engine.close).join(self).error)
                self.assertIsInstance(gen.join(self).error, concurrent.futures.CancelledError)
                # Every loop calls again now that the number belongs to the other pipe.
                before = list(calls)
                deadline = time.monotonic() + 3.0
                while any(calls[i] < before[i] + 3 for i in range(3)) and time.monotonic() < deadline:
                    time.sleep(0.001)
                stop.set()
                for loop in loops:
                    self.assertIsNone(loop.join(self).error)
                self.assertTrue(all(calls[i] >= before[i] + 3 for i in range(3)))
                self.assertEqual(reuse["fd"], in_fd)
                self.assertEqual(reuse["closing"], [(True, True, False)],
                                 "stdin closes once, flagged closed, with _tx_lock held by the closing thread")
                self.assertFalse(h.engine.send_cancel())
                self.assertEqual(reuse["leaked"](), b"", "X reached a reused descriptor")
                self.assertFalse(h.sim.thread.is_alive())

    def test_send_cancel_suspended_across_close_does_not_write_to_a_reused_descriptor(self):
        h = _WorkerHarness(self)
        with self._reused_stdin(h) as reuse:
            with _suspend_send_cancel(self, h) as (sender, resume):
                h.proc.on_poll, hook = None, h.proc.on_poll
                h.engine.close()
                h.proc.on_poll = hook
                resume()
                self.assertIs(sender.join(self).result, False)
            self.assertEqual(reuse["closing"], [(True, True, False)])
            self.assertEqual(reuse["leaked"](), b"")

    def test_client_callback_errors_keep_healthy_engine_and_drain_cleanly(self):
        for cb_kind, exc_type in (
            ("on_token", BrokenPipeError),
            ("on_token", ConnectionResetError),
            ("on_flush", BrokenPipeError),
            ("on_prefill", BrokenPipeError),
            ("on_prefill", ConnectionResetError),
        ):
            with self.subTest(cb=cb_kind, exc=exc_type.__name__):
                h = _WorkerHarness(self, tok_s=0.003)
                marker = f"client-{cb_kind}-{exc_type.__name__}"
                fired = [False]

                def raise_once(*_args):
                    if not fired[0]:
                        fired[0] = True
                        raise exc_type(marker)

                prefill_cb = raise_once if cb_kind == "on_prefill" else None
                flush_cb = raise_once if cb_kind == "on_flush" else None
                tok_cb = raise_once if cb_kind == "on_token" else (lambda _t: None)
                with self.assertRaises(exc_type) as ctx:
                    h.engine.generate_with_reason([10, 11, 12, 13], 40, [], tok_cb,
                                                  on_flush=flush_cb, on_prefill=prefill_cb)
                self.assertEqual(str(ctx.exception), marker)
                # Callback error must NOT retire/kill the healthy child process.
                self.assertFalse(h.engine.broken)
                self.assertTrue(h.engine.ready)
                self.assertIsNone(h.engine.proc.poll(), "healthy engine process was retired on callback error")
                self.assertIsNone(h.engine._drain_deadline)
                self.assertFalse(h.engine.lock.locked())

                # Follow-up consumes only its own fresh KP/G2 replies, proving @@DONE was drained cleanly.
                clean: list[int] = []
                n, _ = _gen_with_reason(h.engine, [21, 22, 23], 5, clean)
                self.assertEqual((n, len(clean)), (5, 5))
                self.assertFalse(h.engine.broken)

    def test_malformed_tok_bad_retires_cleanly_under_lock(self):
        h = _WorkerHarness(self, tok_s=0.005)
        h.sim.line_override[b"@@TOK"] = b"@@TOK bad"
        t0 = time.monotonic()
        with self.assertRaises(server.WorkerPipeError):
            _gen_with_reason(h.engine, [7, 8, 9], 50, [])
        self.assertLess(time.monotonic() - t0, 3.0)
        h.assert_retired()
        # Next caller fails fast instead of reading leftover post-bad @@TOK/@@DONE replies.
        with self.assertRaises(server.WorkerPipeError):
            _gen_with_reason(h.engine, [7, 8], 4, [])
        self.assertLess(time.monotonic() - t0, 4.0)

    def test_double_x_prevented_by_transaction_latch(self):
        for stage in ("G2", "KP"):
            for trial in range(4):
                with self.subTest(stage=stage, trial=trial):
                    h = _WorkerHarness(self, chunk_s=0.001, chunk_tokens=32)
                    h.sim.hold_prefill_after = 1 if stage == "KP" else None
                    h.sim.hold_gen_after = 1
                    # The request stays active until both cancels have been issued.
                    h.sim.cancel_ack.clear()
                    cancel = threading.Event()
                    call = _Call(_gen_with_reason, h.engine, list(range(600)), 100, [], cancel)
                    self.assertTrue(h.sim.wait_for(
                        (lambda s: s.chunks_done) if stage == "KP" else (lambda s: s.toks_sent)))
                    barrier = threading.Barrier(2)

                    def ext_cancel():
                        barrier.wait(timeout=2.0)
                        return h.engine.send_cancel()

                    def ev_cancel():
                        barrier.wait(timeout=2.0)
                        cancel.set()

                    ext, ev = _Call(ext_cancel), _Call(ev_cancel)
                    ev.join(self)
                    self.assertIs(ext.join(self).result, True)
                    h.sim.cancel_ack.set()
                    self.assertIsInstance(call.join(self).error, concurrent.futures.CancelledError)
                    h.assert_healthy()
                    # A second X would sit in the pipe ahead of this request, so its KP proves there is none.
                    h.sim.hold_prefill_after = h.sim.hold_gen_after = None
                    follow: list[int] = []
                    _gen_with_reason(h.engine, [1, 2, 3], 3, follow)
                    self.assertEqual(len(follow), 3)
                    self.assertEqual(h.sim.snapshot()["commands"].count("X"), 1)

    def test_external_x_between_fed_and_g2_immediately_cancels_without_g2(self):
        h = _WorkerHarness(self)
        ext: list[bool] = []

        def on_prefill(_restored):
            # The generator thread waits here, between @@FED and G2, until the engine has read the X.
            ext.append(_Call(h.engine.send_cancel).join(self).result)
            self.assertTrue(h.sim.wait_for(lambda s: s.x_seen == 1))

        with self.assertRaises(concurrent.futures.CancelledError):
            h.engine.generate_with_reason([11, 12, 13, 14], 20, [], lambda _: None, on_prefill=on_prefill)
        self.assertEqual(ext, [True])
        snap = h.sim.snapshot()
        self.assertEqual(snap["commands"], ["KP 11 12 13 14", "X"])
        self.assertEqual(snap["idle_x"], 1)
        h.assert_healthy()
        # Idle X produced no reply: next request must read only its own FED/tokens.
        follow: list[int] = []
        self.assertEqual(_gen_with_reason(h.engine, [11, 12, 13, 14, 15], 5, follow), (5, "length"))
        self.assertEqual(len(follow), 5)

    def test_absolute_cancel_deadline_expires_despite_continuous_output(self):
        h = _WorkerHarness(self, tok_s=0.004, chunk_s=0.002, drain_timeout=0.09)
        h.sim.ignore_gen_x = True
        x_times: list[float] = []
        orig_send_cancel = h.engine._send_cancel_tx

        def timed_send_cancel(timeout: float = 1.0) -> bool:
            ok = orig_send_cancel(timeout)
            if ok and not x_times:
                x_times.append(time.monotonic())
            return ok

        cancel = threading.Event()
        toks: list[int] = []

        def on_token(tid):
            toks.append(tid)
            if len(toks) == 2:
                cancel.set()

        with patch.object(h.engine, "_send_cancel_tx", side_effect=timed_send_cancel):
            t0 = time.monotonic()
            with self.assertRaises(concurrent.futures.CancelledError):
                h.engine.generate_with_reason([1, 2, 3, 4], 500, [], on_token, cancel_event=cancel)
            wall = time.monotonic() - t0
        self.assertTrue(x_times, "cancel X was never sent")
        after_x = time.monotonic() - x_times[0]
        self.assertGreaterEqual(after_x, 0.06, "cancel drain ended suspiciously early")
        self.assertLess(after_x, 0.6, "cancel deadline was reset by continuous token output")
        self.assertLess(wall, 1.0)
        self.assertTrue(h.engine.broken, "worker must retire when cancel drain deadline expires")
        self.assertIsNone(h.engine._drain_deadline)
        self.assertEqual(h.sim.snapshot()["commands"].count("X"), 1)
        tok_lines = sum(1 for r in h.sim.snapshot()["replies"] if r.startswith(b"@@TOK"))
        self.assertGreater(tok_lines, 5, "simulator should have kept emitting tokens after cancel")

    def test_session_cancel_skips_pc_save_and_after_pc_load_resets(self):
        # Normal session completion does PC save (baseline sanity).
        h0 = _WorkerHarness(self, tok_s=0.003)
        out0: list[int] = []
        h0.engine.generate_with_reason([1, 2, 3], 4, [], out0.append, session_id="sess_ok")
        self.assertIn("PC load sess_ok", h0.sim.snapshot()["commands"])
        self.assertIn("PC save sess_ok", h0.sim.snapshot()["commands"])

        # Cancel during G2 with session_id: no PC save, no R, KV stays live.
        h = _WorkerHarness(self, tok_s=0.005)
        cancel = threading.Event()
        cnt = [0]

        def on_t(_t):
            cnt[0] += 1
            if cnt[0] == 2:
                cancel.set()

        with self.assertRaises(concurrent.futures.CancelledError):
            h.engine.generate_with_reason([5, 6, 7], 30, [], on_t, cancel_event=cancel, session_id="sess_c")
        cmds = h.sim.snapshot()["commands"]
        self.assertIn("PC load sess_c", cmds)
        self.assertNotIn("PC save sess_c", cmds)
        self.assertEqual(cmds.count("R"), 1, f"session configure R only; no post-cancel R: {cmds}")
        self.assertFalse(h.engine.broken)
        _gen_with_reason(h.engine, [5, 6, 7, 8], 4, [])

        # Cancel right after PC load returns (before KP is sent): R must disarm staged checkpoint.
        for trigger_kind in ("cancel_event", "external_send_cancel"):
            with self.subTest(trigger=trigger_kind):
                hp = _WorkerHarness(self)
                cev = threading.Event()
                orig_pc = hp.engine.pc_command

                def pc_and_cancel(verb, sid=""):
                    res = orig_pc(verb, sid)
                    if verb == "load" and sid == "pc_armed":
                        if trigger_kind == "cancel_event":
                            cev.set()
                        else:
                            hp.engine.send_cancel()
                    return res

                hp.engine.pc_command = pc_and_cancel  # type: ignore[method-assign]
                with self.assertRaises(concurrent.futures.CancelledError):
                    hp.engine.generate_with_reason([9, 10, 11], 10, [], lambda _: None,
                                                   cancel_event=cev, session_id="pc_armed")
                snap = hp.sim.snapshot()
                cmds = snap["commands"]
                self.assertIn("PC load pc_armed", cmds)
                self.assertIn("R", cmds[cmds.index("PC load pc_armed") + 1:],
                              f"R after staged PC load missing: {cmds}")
                load_idx = cmds.index("PC load pc_armed")
                self.assertFalse(any(c.startswith("KP ") for c in cmds[load_idx:]),
                                 f"KP must not be sent after cancel following PC load: {cmds}")
                self.assertFalse(any(c.startswith("G2") for c in cmds))
                self.assertNotIn("PC save pc_armed", cmds)
                self.assertIsNone(snap["staged_pc"], "staged checkpoint was not disarmed by R")
                self.assertFalse(hp.engine.broken)
                # Subsequent non-session KP works cleanly.
                _gen_with_reason(hp.engine, [9, 10, 11, 12], 4, [])

    def test_cancel_after_pc_miss_has_nothing_to_disarm(self):
        h = _WorkerHarness(self)
        h.sim.pc_miss_ids.add("gone")
        cancel = threading.Event()
        orig_pc = h.engine.pc_command

        def load_then_cancel(verb, sid=""):
            result = orig_pc(verb, sid)
            self.assertEqual((result["ok"], result["miss"]), (False, "not_found"))
            cancel.set()
            return result

        with patch.object(h.engine, "pc_command", load_then_cancel):
            with self.assertRaises(concurrent.futures.CancelledError):
                _gen_with_reason(h.engine, [1, 2, 3], 4, [], cancel, session_id="gone")
        self.assertEqual(h.sim.snapshot()["commands"], ["R", "PC load gone"])
        h.assert_healthy()


@contextmanager
def _suspend_send_cancel(case, h, at: str = "poll"):
    """Start send_cancel() in a thread and stop it in proc.poll(), or just before it first asks for _tx_lock."""
    entered, release = threading.Event(), threading.Event()
    sender: list[_Call] = []
    real_lock = h.engine._tx_lock

    def suspend():
        entered.set()
        release.wait(5.0)

    class GatedLock:
        def acquire(self, *args, **kwargs):
            if threading.current_thread().name == "sender" and not entered.is_set():
                suspend()
            return real_lock.acquire(*args, **kwargs)

        release = staticmethod(real_lock.release)
        __enter__ = acquire

        def __exit__(self, *_exc):
            real_lock.release()

    def on_poll():
        if threading.current_thread().name == "sender":
            suspend()

    def send():
        threading.current_thread().name = "sender"
        return h.engine.send_cancel(timeout=5.0)

    if at == "poll":
        h.proc.on_poll = on_poll
    else:
        h.engine._tx_lock = GatedLock()
    sender.append(_Call(send))
    case.assertTrue(entered.wait(2.0))
    try:
        yield sender[0], release.set
    finally:
        release.set()
        h.proc.on_poll = None
        sender[0].join(case)
        h.engine._tx_lock = real_lock


class CancelRaceP1Tests(unittest.TestCase):
    """P1-1 and P1-2: an X belongs to one request, and nothing reaches the client after it."""

    def test_delayed_send_cancel_never_reaches_a_later_request(self):
        for at in ("lock", "poll"):
            for started_during in ("request_a", "idle"):
                with self.subTest(at=at, started_during=started_during):
                    h = _WorkerHarness(self)
                    h.sim.hold_gen_after = 1
                    if started_during == "request_a":
                        a = _Call(_gen_with_reason, h.engine, [1, 2, 3], 3, [])
                        self.assertTrue(h.sim.wait_for(lambda s: s.toks_sent == 1))
                    with _suspend_send_cancel(self, h, at) as (sender, resume):
                        if started_during == "request_a":
                            h.sim.hold_gen_after = None
                            self.assertEqual(a.join(self).result, (3, "length"))
                            h.sim.hold_gen_after = 1
                        sent = h.sim.toks_sent
                        tokens: list[int] = []
                        b = _Call(_gen_with_reason, h.engine, [4, 5, 6], 6, tokens)
                        self.assertTrue(h.sim.wait_for(lambda s: s.toks_sent == sent + 1))
                        resume()
                        self.assertIs(sender.join(self).result, False)
                        self.assertFalse(h.engine._cancel_sent_flag())
                    h.sim.hold_gen_after = None
                    self.assertEqual(b.join(self).result, (6, "length"))
                    self.assertEqual(len(tokens), 6)
                    _gen_with_reason(h.engine, [7], 1, [])   # anything written late would precede this KP
                    self.assertNotIn("X", h.sim.snapshot()["commands"])
                    h.assert_healthy()

    def test_suspended_send_cancel_still_cancels_its_own_request(self):
        for at in ("lock", "poll"):
            with self.subTest(at=at):
                h = _WorkerHarness(self)
                h.sim.hold_gen_after = 1
                a = _Call(_gen_with_reason, h.engine, [1, 2, 3], 30, [])
                self.assertTrue(h.sim.wait_for(lambda s: s.toks_sent == 1))
                with _suspend_send_cancel(self, h, at) as (sender, resume):
                    resume()
                    self.assertIs(sender.join(self).result, True)
                self.assertIsInstance(a.join(self).error, concurrent.futures.CancelledError)
                h.assert_healthy()

    def test_explicit_tx_id_cancels_only_that_request(self):
        h = _WorkerHarness(self)
        _gen_with_reason(h.engine, [1, 2], 1, [])
        finished = h.engine._tx_seq
        self.assertIs(h.engine.send_cancel(tx_id=finished), False)
        h.sim.hold_gen_after = 1
        sent = h.sim.toks_sent
        b = _Call(_gen_with_reason, h.engine, [3, 4], 20, [])
        self.assertTrue(h.sim.wait_for(lambda s: s.toks_sent == sent + 1))
        self.assertIs(h.engine.send_cancel(tx_id=finished), False)
        self.assertEqual(h.sim.snapshot()["x_seen"], 0)
        self.assertIs(h.engine.send_cancel(tx_id=h.engine._active_tx), True)
        self.assertIsInstance(b.join(self).error, concurrent.futures.CancelledError)
        h.assert_healthy()

    def test_no_callback_starts_once_a_cancel_or_failed_x_is_visible(self):
        # The cancel lands after the reply was read and before the callback it leads to.
        for callback in ("on_prefill", "on_token"):
            for source in ("cancel_event", "send_cancel", "failed_x"):
                with self.subTest(callback=callback, source=source):
                    h = _WorkerHarness(self)
                    h.sim.hold_gen_after = 1
                    engine, cancel = h.engine, threading.Event()
                    prefills: list[int | None] = []
                    tokens: list[int] = []
                    flushes: list[int] = []
                    name = "_readline_bytes" if callback == "on_prefill" else "_read_lines_batch"
                    orig = getattr(engine, name)
                    fired: list[str] = []

                    def read():
                        reply = orig()
                        if not fired:
                            fired.append(source)
                            if source == "cancel_event":
                                cancel.set()
                            else:
                                self.assertIs(_Call(engine.send_cancel).join(self).result, source == "send_cancel")
                        return reply

                    with patch.object(engine, name, read), patch.object(
                            engine, "_write_cancel_bytes_locked",
                            **({"return_value": False} if source == "failed_x"
                               else {"side_effect": engine._write_cancel_bytes_locked})):
                        call = _Call(engine.generate_with_reason, [1, 2, 3], 20, [], tokens.append,
                                     on_flush=lambda: flushes.append(1), on_prefill=prefills.append,
                                     cancel_event=cancel).join(self)
                    self.assertIsInstance(call.error, concurrent.futures.CancelledError)
                    self.assertEqual(fired, [source])
                    self.assertEqual((len(prefills), tokens, flushes), (int(callback == "on_token"), [], []))
                    h.assert_retired() if source == "failed_x" else h.assert_healthy()

    def test_external_cancel_in_first_callback_suppresses_the_rest_of_the_batch(self):
        # Nine @@TOK lines arrive in one write: once mid-generation, once with @@DONE right behind them.
        for max_tokens in (40, 9):
            with self.subTest(max_tokens=max_tokens):
                h = _WorkerHarness(self)
                h.sim.gen_burst = h.sim.hold_gen_after = 9
                tokens: list[int] = []
                flushes: list[int] = []

                def on_token(tid):
                    tokens.append(tid)
                    if len(tokens) == 1:
                        self.assertIs(_Call(h.engine.send_cancel).join(self).result, True)

                with self.assertRaises(concurrent.futures.CancelledError):
                    h.engine.generate_with_reason([1, 2, 3], max_tokens, [], on_token,
                                                  on_flush=lambda: flushes.append(1))
                self.assertEqual(h.sim.toks_sent, 9)
                self.assertEqual((len(tokens), flushes), (1, []))
                h.assert_healthy()
                h.sim.gen_burst, h.sim.hold_gen_after = 1, None
                self.assertEqual(_gen_with_reason(h.engine, [4, 5], 3, []), (3, "length"))
                # With @@DONE in the same batch nothing waits for the X, so count it once this request is through.
                self.assertEqual(h.sim.snapshot()["commands"].count("X"), 1)

    def test_external_cancel_in_last_callback_of_a_batch_suppresses_flush(self):
        h = _WorkerHarness(self)
        h.sim.gen_burst = h.sim.hold_gen_after = 9
        tokens: list[int] = []
        flushes: list[int] = []

        def on_token(tid):
            tokens.append(tid)
            if len(tokens) == 9:
                h.engine.send_cancel()

        with self.assertRaises(concurrent.futures.CancelledError):
            h.engine.generate_with_reason([1, 2, 3], 40, [], on_token, on_flush=lambda: flushes.append(1))
        self.assertEqual((len(tokens), flushes), (9, []))
        h.assert_healthy()

    def test_cancel_latched_as_fed_arrives_skips_on_prefill(self):
        h = _WorkerHarness(self)
        orig = h.engine._readline_bytes

        def readline():
            line = orig()
            if line.startswith(b"@@FED"):
                self.assertNotIn(b"cancelled=1", line)
                self.assertIs(_Call(h.engine.send_cancel).join(self).result, True)
            return line

        prefills: list[int | None] = []
        with patch.object(h.engine, "_readline_bytes", readline):
            with self.assertRaises(concurrent.futures.CancelledError):
                _gen_with_reason(h.engine, [1, 2, 3], 5, [], on_prefill=prefills.append)
        self.assertEqual(prefills, [])
        self.assertTrue(h.sim.wait_for(lambda s: s.idle_x == 1))
        self.assertEqual(h.sim.snapshot()["commands"], ["KP 1 2 3", "X"])
        h.assert_healthy()


class CancelRetireP1Tests(unittest.TestCase):
    """P1-3, P1-4, P1-5 and P2-6: a pipe in an unknown state is always closed, in bounded time."""

    def test_selector_error_closes_and_reaps_the_worker(self):
        for stage in ("KP", "G2"):
            with self.subTest(stage=stage):
                h = _WorkerHarness(self, chunk_s=0.001)
                h.sim.hold_prefill_after = 0 if stage == "KP" else None
                h.sim.hold_gen_after = 1
                armed = threading.Event()
                out_fd = h.engine._out_fd

                class FaultySelector(selectors.DefaultSelector):
                    def register(self, fileobj, events, data=None):
                        if armed.is_set() and fileobj == out_fd:
                            raise OSError(errno.EIO, "injected selector failure")
                        return super().register(fileobj, events, data)

                with patch.object(server.selectors, "DefaultSelector", FaultySelector):
                    call = _Call(_gen_with_reason, h.engine, [1, 2, 3], 20, [])
                    self.assertTrue(h.sim.wait_for(
                        (lambda s: s.prefills_started) if stage == "KP" else (lambda s: s.toks_sent)))
                    armed.set()
                    self.assertIsInstance(call.join(self).error, server.WorkerPipeError)
                h.assert_retired()

    def test_retire_is_idempotent_and_runs_on_an_already_broken_worker(self):
        h = _WorkerHarness(self)
        h.engine._pipe_error("only marks the worker")
        self.assertIsNone(h.proc.poll())
        with patch.object(h.engine, "_close_locked", wraps=h.engine._close_locked) as close:
            with h.engine.lock:
                h.engine._retire_locked()
                h.engine._retire_locked()
            self.assertEqual(close.call_count, 1)
        h.assert_retired()
        h.engine.close()

    def test_send_cancel_timeout_covers_every_lock_wait(self):
        for wait in ("first", "second"):
            with self.subTest(wait=wait):
                h = _WorkerHarness(self)
                held, release = threading.Event(), threading.Event()

                def holder():
                    with h.engine._tx_lock:
                        held.set()
                        release.wait(3.0)

                holders: list[_Call] = []
                if wait == "first":
                    holders.append(_Call(holder))
                    self.assertTrue(held.wait(2.0))
                else:
                    def take_lock_between():
                        h.proc.on_poll = None
                        holders.append(_Call(holder))
                        held.wait(2.0)
                    h.proc.on_poll = take_lock_between
                try:
                    t0 = time.monotonic()
                    self.assertIs(h.engine.send_cancel(timeout=0.1), False)
                    elapsed = time.monotonic() - t0
                finally:
                    release.set()
                holders[0].join(self)
                self.assertGreaterEqual(elapsed, 0.09)
                self.assertLess(elapsed, 0.35)
                self.assertFalse(h.engine._cancel_write_failed_flag(), "nothing was written, so nothing failed")
                self.assertEqual(_gen_with_reason(h.engine, [1, 2], 2, []), (2, "length"))
                self.assertNotIn("X", h.sim.snapshot()["commands"])
                h.assert_healthy()

    def test_external_cancel_write_failure_retires_under_the_lock(self):
        # point -> the last command the engine may see
        points = {"before_kp": "PC load s", "during_kp": "KP 1 2 3", "on_prefill": "KP 1 2 3",
                  "on_token": "G2 20", "last_token": "G2 1", "callback_error": "G2 20"}
        for point, last in points.items():
            with self.subTest(point=point):
                h = _WorkerHarness(self, chunk_s=0.001)
                if point == "during_kp":
                    h.sim.hold_prefill_after = 0
                h.sim.hold_gen_after = 1
                engine = h.engine
                retired_with_lock: list[bool] = []
                tokens: list[int] = []
                orig_retire, orig_pc = engine._retire_locked, engine.pc_command

                def retire():
                    retired_with_lock.append(engine.lock.locked())
                    orig_retire()

                def fail_x():
                    self.assertIs(_Call(engine.send_cancel).join(self).result, False)
                    self.assertFalse(engine.broken, "the external thread must not retire the worker")

                def pc(verb, sid=""):
                    result = orig_pc(verb, sid)
                    fail_x()
                    return result

                def on_token(tid):
                    tokens.append(tid)
                    if point in ("on_token", "last_token", "callback_error"):
                        fail_x()
                    if point == "callback_error":
                        raise BrokenPipeError("client left")

                with (patch.object(engine, "_write_cancel_bytes_locked", return_value=False),
                      patch.object(engine, "_retire_locked", retire), patch.object(engine, "pc_command", pc)):
                    call = _Call(engine.generate_with_reason, [1, 2, 3], 1 if point == "last_token" else 20, [],
                                 on_token, on_prefill=(lambda _n: fail_x()) if point == "on_prefill" else None,
                                 session_id="s" if point == "before_kp" else "")
                    if point == "during_kp":
                        self.assertTrue(h.sim.wait_for(lambda s: s.prefills_started))
                        fail_x()
                    call.join(self)
                self.assertIsInstance(call.error, BrokenPipeError if point == "callback_error"
                                      else concurrent.futures.CancelledError)
                self.assertTrue(retired_with_lock and all(retired_with_lock))
                h.assert_retired()
                self.assertEqual(h.sim.snapshot()["commands"][-1], last)
                self.assertEqual(len(tokens), int(point in ("on_token", "last_token", "callback_error")))

    def test_failed_cancel_write_is_not_repeated(self):
        h = _WorkerHarness(self)
        with patch.object(h.engine, "_write_cancel_bytes_locked", return_value=False) as write:
            self.assertFalse(h.engine._send_cancel_tx())
            self.assertFalse(h.engine._send_cancel_tx())
        self.assertEqual(write.call_count, 1)

    def test_reset_after_cancelled_error_stays_inside_the_cancel_deadline(self):
        for stage in ("KP", "G2"):
            for source in ("cancel_event", "send_cancel"):
                with self.subTest(stage=stage, source=source):
                    h = _WorkerHarness(self, chunk_s=0.001)   # drain_timeout=30: a fresh budget would show
                    h.sim.hold_prefill_after = 0 if stage == "KP" else None
                    h.sim.hold_gen_after = 1
                    h.sim.err_on_cancel = f"@@ERR failed {stage}: injected".encode("ascii")
                    # The error uses up most of the budget. A budget restarted for the reset would end at 0.65 s.
                    budget, h.sim.err_delay_s = 0.4, 0.25
                    h.sim.stall_reset = True
                    cancel = threading.Event()
                    with patch.object(server, "_CANCEL_DRAIN_CAP_S", budget):
                        call = _Call(_gen_with_reason, h.engine, [1, 2, 3], 20, [], cancel)
                        self.assertTrue(h.sim.wait_for(
                            (lambda s: s.prefills_started) if stage == "KP" else (lambda s: s.toks_sent)))
                        t0 = time.monotonic()
                        if source == "cancel_event":
                            cancel.set()
                        else:
                            self.assertTrue(h.engine.send_cancel())
                        call.join(self)
                        elapsed = time.monotonic() - t0
                    self.assertIsInstance(call.error, concurrent.futures.CancelledError)
                    self.assertEqual(h.sim.snapshot()["commands"][-2:], ["X", "R"])
                    self.assertGreaterEqual(elapsed, budget - 0.01, "the reset gets the rest of the budget")
                    self.assertLess(elapsed, budget + _SLACK_S, "the reset got a fresh budget")
                    h.assert_retired()

    def test_reset_after_cancel_behind_pc_load_obeys_the_cancel_deadline(self):
        # before_kp_write: X lands between the last cancel check and the KP write.
        for source in ("cancel_event", "send_cancel", "before_kp_write"):
            with self.subTest(source=source):
                h = _WorkerHarness(self)   # drain_timeout=30, stall_timeout=10
                engine, cancel, budget = h.engine, threading.Event(), 0.3
                orig_pc, orig_flag = engine.pc_command, engine._cancel_sent_flag
                started: list[float] = []

                def fire():
                    h.sim.stall_reset = True
                    started.append(time.monotonic())
                    if source == "cancel_event":
                        cancel.set()
                    else:
                        self.assertIs(_Call(engine.send_cancel).join(self).result, True)

                def pc(verb, sid=""):
                    result = orig_pc(verb, sid)
                    if source != "before_kp_write":
                        fire()
                    return result

                def sent_flag():
                    sent = orig_flag()
                    if source == "before_kp_write" and not started:
                        fire()
                    return sent

                with (patch.object(server, "_CANCEL_DRAIN_CAP_S", budget), patch.object(engine, "pc_command", pc),
                      patch.object(engine, "_cancel_sent_flag", sent_flag),
                      patch.object(engine, "_reset_locked", wraps=engine._reset_locked) as reset):
                    call = _Call(_gen_with_reason, engine, [1, 2, 3], 4, [], cancel, session_id="s").join(self)
                    elapsed = time.monotonic() - started[0]
                self.assertIsInstance(call.error, concurrent.futures.CancelledError)
                self.assertEqual(reset.call_count, 1)
                self.assertAlmostEqual(reset.call_args.kwargs["deadline"], started[0] + budget, delta=0.05)
                self.assertGreaterEqual(elapsed, budget - 0.01)
                self.assertLess(elapsed, budget + _SLACK_S)
                self.assertEqual(h.sim.snapshot()["commands"],
                                 ["R", "PC load s", *([] if source == "cancel_event" else ["X"]), "R"])
                h.assert_retired()

    def test_reset_deadline_only_shortens_the_current_one(self):
        h = _WorkerHarness(self)
        now = time.monotonic()
        for current, given, effective in ((None, now + 5, now + 5), (now + 5, now + 9, now + 5),
                                          (now + 9, now + 5, now + 5), (now + 9, None, now + 9), (None, None, None)):
            with self.subTest(current=current and current - now, given=given and given - now):
                h.engine._drain_deadline = current
                seen: list[float | None] = []
                orig = h.engine._readline_bytes

                def readline():
                    seen.append(h.engine._drain_deadline)
                    return orig()

                with patch.object(h.engine, "_readline_bytes", readline):
                    h.engine._reset_locked(deadline=given)
                self.assertEqual(seen, [effective])
                self.assertEqual(h.engine._drain_deadline, current, "the caller's deadline is restored")
        h.engine._drain_deadline = None

    def test_expired_send_cancel_writes_nothing(self):
        h = _WorkerHarness(self)
        engine, real_lock = h.engine, h.engine._tx_lock

        class SlowLock:
            """Free, but the caller is descheduled for longer than its budget once it has the lock."""

            def __init__(self, slow_call: int):
                self.calls_left = slow_call

            def acquire(self, *args, **kwargs):
                got = real_lock.acquire(*args, **kwargs)
                self.calls_left -= 1
                if not self.calls_left:
                    time.sleep(0.03)
                return got

            release = staticmethod(real_lock.release)

        with patch.object(engine, "_write_cancel_bytes_locked", return_value=True) as write:
            for send in (engine.send_cancel, engine._send_cancel_tx):
                for timeout in (0.0, -1.0):
                    with self.subTest(send=send.__name__, timeout=timeout):
                        t0 = time.monotonic()
                        self.assertIs(send(timeout), False)
                        self.assertLess(time.monotonic() - t0, 0.009, "no 10 ms floor")
            with self.subTest(expires_in="poll"):
                h.proc.on_poll = lambda: time.sleep(0.03)
                self.assertIs(engine.send_cancel(0.02), False)
                h.proc.on_poll = None
            for send, slow_call in ((engine.send_cancel, 1), (engine.send_cancel, 2), (engine._send_cancel_tx, 1)):
                with (self.subTest(expires_in="lock", send=send.__name__, slow_call=slow_call),
                      patch.object(engine, "_tx_lock", SlowLock(slow_call))):
                    self.assertIs(send(0.02), False)
            write.assert_not_called()
            # Otherwise the write gets what is left, never more.
            self.assertIs(engine._send_cancel_tx(0.008), True)
            self.assertLessEqual(write.call_args.args[1], 0.008)
        self.assertFalse(engine._cancel_write_failed_flag(), "nothing was written, so nothing failed")
        engine._cancel_sent = False
        self.assertEqual(_gen_with_reason(engine, [1, 2], 2, []), (2, "length"))
        self.assertNotIn("X", h.sim.snapshot()["commands"])
        h.assert_healthy()

    def test_failed_idle_cancel_retires_the_worker_at_the_next_request(self):
        h = _WorkerHarness(self)
        self.assertEqual(_gen_with_reason(h.engine, [1, 2], 2, []), (2, "length"))
        with patch.object(h.engine, "_write_cancel_bytes_locked", return_value=False):
            self.assertIs(h.engine.send_cancel(), False)
        self.assertFalse(h.engine.broken, "the external thread must not retire the worker")
        before = h.sim.snapshot()["commands"]
        tokens: list[int] = []
        for _attempt in range(2):
            with self.assertRaisesRegex(server.WorkerPipeError, "prior idle cancel write failed; worker retired"):
                _gen_with_reason(h.engine, [1, 2, 3], 2, tokens)
            h.assert_retired()
        self.assertEqual((h.sim.snapshot()["commands"], tokens), (before, []))

    def test_unreaped_child_keeps_its_stdout_and_records_signals(self):
        h = _WorkerHarness(self)
        engine, proc = h.engine, h.proc
        engine._pipe_readers = readers = Mock()
        signals: list[str] = []
        with (patch.object(proc, "terminate", lambda: signals.append("TERM")),
              patch.object(proc, "kill", lambda: signals.append("KILL")),
              patch.object(proc, "wait", side_effect=subprocess.TimeoutExpired("fake-engine", 3))):
            with engine.lock:
                engine._retire_locked()
        self.assertEqual(signals, ["TERM", "KILL"])
        self.assertTrue(engine.sigterm_sent and engine.sigkill_sent and proc.sigterm_sent and proc.sigkill_sent)
        self.assertIsNone(proc.poll())
        self.assertFalse(proc.stdout.closed, "stdout was closed under a live child")
        readers.close.assert_not_called()
        self.assertTrue(engine._stdin_closed and proc.stdin.closed)
        engine.close()   # the child can be reaped now
        readers.close.assert_called_once_with()
        h.assert_retired()

    def test_signals_are_recorded_only_when_sent(self):
        for how in ("quit", "retire"):
            with self.subTest(how=how):
                h = _WorkerHarness(self)
                if how == "quit":
                    h.engine.close()
                else:
                    with h.engine.lock:
                        h.engine._retire_locked()
                self.assertIs(h.engine.sigterm_sent, how == "retire")
                self.assertIs(getattr(h.proc, "sigterm_sent", False), how == "retire")
                self.assertFalse(h.engine.sigkill_sent or getattr(h.proc, "sigkill_sent", False))
                h.assert_retired()

    def test_token_progress_cannot_extend_a_callers_recovery_deadline(self):
        h = _WorkerHarness(self, tok_s=0.005)
        h.engine._write_all(b"KP 1 2 3\n")
        self.assertTrue(h.engine._readline_bytes().startswith(b"@@FED "))
        h.engine._write_all(b"G2 5000\n")
        t0 = time.monotonic()
        with h.engine.lock:
            h.engine._recover_request(g_pending=True, remaining_tokens=5000, deadline=t0 + 0.2)
        self.assertLess(time.monotonic() - t0, 0.8)
        h.assert_retired()

    def test_malformed_protocol_lines_retire_the_worker(self):
        for key, bad in ((b"@@FED", b"@@FEDbogus"), (b"@@FED", b"@@FEDbogus 3 101 0.10"),
                         (b"@@FED", b"@@FED"), (b"@@FED", b"@@FED junk"), (b"@@FED", b"@@FED 3 101"),
                         (b"@@FED", b"@@FED x 101 0.10"), (b"@@FED", b"@@FED 3 x 0.10"), (b"@@FED", b"@@FED 3 101 x"),
                         (b"@@TOK", b"@@TOK 9999999999"), (b"@@TOK", b"@@TOK 2147483648"),
                         (b"@@DONE", b"@@DONE junk"), (b"@@DONE", b"@@DONE 2 junk"),
                         (b"@@DONE", b"@@DONE 2 0.10 junk"), (b"@@DONE", b"@@DONE =cancelled"),
                         (b"@@TOK", b"@@TOK"), (b"@@TOK", b"@@TOK "), (b"@@TOK", b"@@TOK -1"),
                         (b"@@TOK", b"@@TOK +1"), (b"@@TOK", b"@@TOKbogus 1"), (b"@@TOK", b"@@TOK " + b"9" * 5000),
                         (b"@@DONE", b"@@DONEbogus"), (b"@@DONE", b"@@DONEbogus 2 0.10")):
            with self.subTest(line=bad[:24]):
                h = _WorkerHarness(self)
                h.sim.line_override[key] = bad
                tokens: list[int] = []
                prefills: list[int | None] = []
                with self.assertRaises(server.WorkerPipeError):
                    _run_bounded(self, _gen_with_reason, h.engine, [1, 2, 3], 2, tokens, on_prefill=prefills.append)
                h.assert_retired()
                self.assertEqual(len(prefills), int(key != b"@@FED"))
                self.assertEqual(len(tokens), 2 if key == b"@@DONE" else 0)

    def test_every_valid_frame_form_is_accepted(self):
        for key, good in ((b"@@FED", b"@@FED 3 101 0.10"), (b"@@FED", b"@@FED 3 -1 1 restored=0 eval=3"),
                          (b"@@TOK", b"@@TOK 0"), (b"@@TOK", b"@@TOK 2147483647"),
                          (b"@@DONE", b"@@DONE"), (b"@@DONE", b"@@DONE 2 0.10"), (b"@@DONE", b"@@DONE 2 0"),
                          (b"@@DONE", b"@@DONE json_complete=1"),
                          (b"@@DONE", b"@@DONE 2 0.10 reason=other json_complete=1")):
            with self.subTest(line=good):
                h = _WorkerHarness(self)
                h.sim.line_override[key] = good
                tokens: list[int] = []
                self.assertEqual(_gen_with_reason(h.engine, [1, 2, 3], 2, tokens), (2, "length"))
                self.assertIn(good, h.sim.snapshot()["replies"])
                if key == b"@@TOK":
                    self.assertEqual(tokens[0], int(good[6:]))
                h.assert_healthy()


def _run_bounded(case, fn, *args, **kwargs):
    """Run with a time limit, then raise what the function raised."""
    call = _Call(fn, *args, **kwargs).join(case)
    if call.error is not None:
        raise call.error
    return call.result


class _ScriptedHttpSim(_PipeEngineSim):
    """_PipeEngineSim with deterministic per-request token scripts and JSON/sampling state tracking."""

    def __init__(self, *, scripts: list[list[int]] | None = None, **kwargs):
        self.scripts: list[list[int]] = [list(s) for s in (scripts or [])]
        self.last_prompt_ids: list[int] = []
        self.last_restored: int = 0
        self.last_eval: int = 0
        self.json_cmds: list[str] = []
        self.sampling_cmds: list[str] = []
        self.json_active = False
        self.sampling_active = False
        self._active_script: list[int] | None = None
        self._stop_ids: set[int] = set()
        super().__init__(**kwargs)

    def _begin(self, seq: int, text: str) -> None:
        cmd, *args = text.split()
        if cmd == "J":
            self.json_cmds.append(text)
            self.json_active = args[:1] != ["reset"]
            self._send(b"@@OK")
            self._done()
            return
        if cmd == "S":
            self.sampling_cmds.append(text)
            self.sampling_active = args[:1] != ["reset"]
            self._send(b"@@OK")
            self._done()
            return
        if cmd in ("G", "G2"):
            self._stop_ids = {int(x) for x in args[1:]}
            self._active_script = self.scripts.pop(0) if self.scripts else None
        super()._begin(seq, text)

    def _step_prefill(self) -> float:
        was_mode = self.mode
        wait = super()._step_prefill()
        if was_mode == "prefill" and self.mode == "idle":
            self.last_prompt_ids = list(self._prompt)
            self.last_restored = self._restored
            self.last_eval = self._evaluated
        return wait

    def _step_gen(self) -> float:
        if self._active_script is None:
            return super()._step_gen()
        cancelled = self._cancelled() and not self.ignore_gen_x
        if cancelled and not self.cancel_ack.is_set():
            return 0.002
        if cancelled:
            self._count("gen_cancels")
            if self._gen_n and self.cancel_commits_last:
                with self.lock:
                    self.kv.append(self._cur)
            if self.err_on_cancel is not None:
                self._fail(self.err_on_cancel)
                return 0.0
            self._send(b"@@DONE %d %.2f%s" % (self._gen_n, self._ms(),
                                             b" reason=cancelled" if self._g2 else b""))
            self._done()
            return 0.0
        if self._gen_n < self._gen_max and self._gen_n < len(self._active_script):
            if self.hold_gen_after is not None and self._gen_n >= self.hold_gen_after:
                return 0.002
            wait = self._next_t - time.monotonic()
            if wait > 0:
                return wait
            lines: list[bytes] = []
            saw_stop_id = False
            burst = min(self.gen_burst, self._gen_max - self._gen_n, len(self._active_script) - self._gen_n)
            for _ in range(burst):
                tok = self._active_script[self._gen_n]
                if self._gen_n:
                    with self.lock:
                        self.kv.append(self._cur)
                self._cur = tok
                if tok in self._stop_ids:
                    saw_stop_id = True
                    lines.append(b"@@EOS")
                    break
                lines.append(b"@@TOK %d" % tok)
                self._gen_n += 1
            finished = saw_stop_id or ((self._gen_n >= self._gen_max or self._gen_n >= len(self._active_script))
                                       and self.gen_burst > 1)
            self._next_t = time.monotonic() + self.tok_s
            if not finished:
                self._send(*lines)
                self._count("toks_sent", sum(1 for ln in lines if ln.startswith(b"@@TOK ")))
                return 0.0
            self._send(*lines, b"@@DONE %d %.2f" % (self._gen_n, self._ms()))
            self._count("toks_sent", sum(1 for ln in lines if ln.startswith(b"@@TOK ")))
            self._done()
            return 0.0
        self._send(b"@@DONE %d %.2f" % (self._gen_n, self._ms()))
        self._done()
        return 0.0


class _HttpStopHarness(_WorkerHarness):
    """Single-slot EngineWorker over real OS pipes driven through make_http_handler()."""

    def __init__(self, case: unittest.TestCase, *, scripts: list[list[int]], pieces: dict[int, bytes] | None = None,
                 supports_cancel: bool = True, supports_json_schema: bool = True, supports_sampling: bool = True,
                 tok_s: float = 0.004, gen_burst: int = 1):
        self.case = case
        self.sim = _ScriptedHttpSim(scripts=scripts, chunk_tokens=128, chunk_s=0.001, tok_s=tok_s)
        self.sim.gen_burst = gen_burst
        self.proc = _StubProc(self.sim)
        w = server.EngineWorker.__new__(server.EngineWorker)
        self.engine = w
        w.lock = threading.Lock()
        w._tx_lock = threading.RLock()
        w._rx_buf = bytearray()
        w._in_fd = self.proc.stdin.fileno()
        w._out_fd = self.proc.stdout.fileno()
        if os.name == "nt":
            w._pipe_writer = server._PipeWriter(w._in_fd)
        else:
            os.set_blocking(w._in_fd, False)
        w._drain_timeout = 30.0
        w._stall_timeout = 10.0
        w.supports_cancel = supports_cancel
        w.has_g2 = w.supports_g2 = True
        w.supports_sampling = supports_sampling
        w.supports_json_schema = supports_json_schema
        w.ready = True
        w.ctx = 65536
        w.has_native_ctx = True
        w.slots = 1
        w.card_spec = "0"
        w.arch = "llama"
        w.eos_id = -1
        w.eot_id = -1
        w.capabilities = {
            "cancel": "1" if supports_cancel else "0",
            "g2": "1",
            "sampling": "1" if supports_sampling else "0",
            "json_schema": "1" if supports_json_schema else "0",
        }
        w.proc = self.proc
        self.pieces = dict(pieces or {})
        self.pool = server.ReplicaPool([server.ReplicaWorker(0, "0", self.engine, None)])
        case.addCleanup(self.close)

    def make_tokenizer(self, extra_pieces: dict[int, bytes] | None = None, on_piece=None):
        table = {**self.pieces, **(extra_pieces or {})}

        class _Tok:
            def encode(self, text: str, parse_special: bool = True) -> list[int]:
                return [ord(ch) for ch in text] or [64]

            def piece_bytes(self, tid: int) -> bytes:
                if on_piece is not None:
                    on_piece(tid)
                return table.get(tid, bytes([tid]) if 0 <= tid < 256 else b"?")

        return _Tok()

    def http(self, path: str, body: dict, *, status: int | None = 200, pieces: dict[int, bytes] | None = None,
             wfile=None, on_piece=None, connection=None) -> tuple[int, bytes, dict[str, str]]:
        tok = self.make_tokenizer(pieces, on_piece=on_piece)
        handler_cls = server.make_http_handler(self.pool, tok, "mock", "fake-model", ["0"], 0)
        h = handler_cls.__new__(handler_cls)
        h.path = path
        h.command = "POST"
        h.close_connection = False
        if connection is not None:
            h.connection = connection
        buf = io.BytesIO() if wfile is None else wfile
        h.wfile = buf
        sent_status: list[int] = []
        sent_headers: dict[str, str] = {}
        h.send_response = lambda code, *_a: sent_status.append(code)
        h.send_header = lambda k, v: sent_headers.__setitem__(k, v)
        h.end_headers = lambda: None
        raw = json.dumps(body).encode("utf-8")
        h.rfile = io.BytesIO(raw)
        h.headers = {"Content-Length": str(len(raw))}
        h.do_POST()
        actual_status = sent_status[0] if sent_status else 0
        if status is not None:
            self.case.assertEqual(actual_status, status)
        out = buf.getvalue() if isinstance(buf, io.BytesIO) else b""
        return actual_status, out, sent_headers


def _parse_openai_sse(raw: bytes) -> tuple[str, str | None, dict | None]:
    frames = [line.removeprefix(b"data: ") for line in raw.splitlines() if line.startswith(b"data: ")]
    assert frames and frames[-1] == b"[DONE]", f"missing [DONE]: {frames!r}"
    text = []
    finish_reason = None
    usage = None
    for frame in frames[:-1]:
        obj = json.loads(frame)
        if obj.get("usage") is not None:
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices:
            ch = choices[0]
            if "delta" in ch:
                text.append(ch["delta"].get("content") or "")
            else:
                text.append(ch.get("text") or "")
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]
    return "".join(text), finish_reason, usage


def _parse_anthropic_sse(raw: bytes) -> tuple[str, str | None, str | None, dict | None]:
    events: list[tuple[str, dict]] = []
    cur_event = ""
    for line in raw.splitlines():
        if line.startswith(b"event: "):
            cur_event = line[7:].decode("utf-8")
        elif line.startswith(b"data: "):
            events.append((cur_event, json.loads(line[6:])))
    text = []
    stop_reason = None
    stop_sequence = None
    usage = None
    for ev, data in events:
        if ev == "content_block_delta" and data.get("delta", {}).get("type") == "text_delta":
            text.append(data["delta"]["text"])
        elif ev == "message_delta":
            stop_reason = data.get("delta", {}).get("stop_reason")
            stop_sequence = data.get("delta", {}).get("stop_sequence")
            usage = data.get("usage")
    return "".join(text), stop_reason, stop_sequence, usage


class HttpStopCancelTests(unittest.TestCase):
    """Issue #743: single-slot native cancel=1 interrupts decode when the HTTP byte stop matcher completes."""

    def test_cross_piece_and_inside_token_stop_sends_single_x_and_drains_for_next_request(self):
        # Cross-piece ("C" + "D") and inside-single-token ("bCDtail") stops early in a 200-token budget.
        cases = (
            ("cross_piece", [65, 66, 67, 68, *([69] * 196)], {}, "AB", 4),
            ("inside_token", [65, 200, *([69] * 198)], {200: b"bCDtail"}, "Ab", 2),
        )
        for kind, seq1, pieces, expected_text, expected_toks in cases:
            for stream in (False, True):
                with self.subTest(kind=kind, stream=stream):
                    seq2 = [88, 89, 90]  # "XYZ"
                    h = _HttpStopHarness(self, scripts=[seq1, seq2], pieces=pieces, tok_s=0.005)
                    body = {"prompt": "@", "max_tokens": 200, "stop": ["CD"], "stream": stream}
                    if stream:
                        body["stream_options"] = {"include_usage": True}
                    _, raw1, _ = h.http("/v1/completions", body)
                    if stream:
                        text1, reason1, usage1 = _parse_openai_sse(raw1)
                    else:
                        obj1 = json.loads(raw1)
                        text1 = obj1["choices"][0]["text"]
                        reason1 = obj1["choices"][0]["finish_reason"]
                        usage1 = obj1["usage"]
                    self.assertEqual((text1, reason1), (expected_text, "stop"))
                    self.assertEqual(usage1["completion_tokens"], expected_toks)

                    snap1 = h.sim.snapshot()
                    self.assertEqual(snap1["commands"].count("X"), 1, f"expected exactly one X: {snap1['commands']}")
                    self.assertNotIn("R", snap1["commands"])
                    self.assertEqual(snap1["gen_cancels"], 1)
                    self.assertTrue(any(r.startswith(b"@@DONE") and b"reason=cancelled" in r for r in snap1["replies"]))
                    self.assertLess(h.sim.toks_sent, 50, "decode must stop well before max_tokens=200")
                    h.assert_healthy()

                    # Immediate follow-up request succeeds cleanly on the drained pipe.
                    _, raw2, _ = h.http("/v1/completions", {"prompt": "!", "max_tokens": 3, "stream": False})
                    obj2 = json.loads(raw2)
                    self.assertEqual(obj2["choices"][0]["text"], "XYZ")
                    self.assertEqual(obj2["choices"][0]["finish_reason"], "length")
                    self.assertEqual(obj2["usage"]["completion_tokens"], 3)
                    self.assertEqual(h.sim.snapshot()["commands"].count("X"), 1)
                    h.assert_healthy()

    def test_partial_absent_stop_and_legacy_cancel0_and_native_stop_ids_send_no_x(self):
        # Partial stop prefix ("C" followed by "X", and trailing "C" flushed from matcher.pending) -> no X.
        for label, seq, max_toks, stop, exp_text in (
            ("partial_mismatch", [65, 67, 88, 67, 89], 5, ["CD"], "ACXCY"),
            ("trailing_partial", [65, 66, 67], 3, ["CD"], "ABC"),
            ("absent", [65, 66, 69, 70], 4, ["CD"], "ABEF"),
        ):
            for stream in (False, True):
                with self.subTest(label=label, stream=stream):
                    h = _HttpStopHarness(self, scripts=[seq], tok_s=0.002)
                    _, raw, _ = h.http("/v1/completions",
                                       {"prompt": "@", "max_tokens": max_toks, "stop": stop, "stream": stream})
                    if stream:
                        text, reason, _ = _parse_openai_sse(raw)
                    else:
                        obj = json.loads(raw)
                        text, reason = obj["choices"][0]["text"], obj["choices"][0]["finish_reason"]
                    self.assertEqual((text, reason), (exp_text, "length"))
                    self.assertEqual(h.sim.snapshot()["commands"].count("X"), 0)
                    h.assert_healthy()

        # Legacy cancel=0 worker: never sends X, preserves pipelined R/F/G2, zero recovery resets.
        for stream in (False, True):
            with self.subTest(legacy_cancel0=True, stream=stream):
                h = _HttpStopHarness(self, scripts=[[65, 66, 67, 68, 69, 70, 71, 72], [88, 89]],
                                     supports_cancel=False, tok_s=0.002)
                _, raw, _ = h.http("/v1/completions",
                                   {"prompt": "@", "max_tokens": 8, "stop": ["CD"], "stream": stream})
                if stream:
                    text, reason, _ = _parse_openai_sse(raw)
                else:
                    obj = json.loads(raw)
                    text, reason = obj["choices"][0]["text"], obj["choices"][0]["finish_reason"]
                self.assertEqual((text, reason), ("AB", "stop"))
                snap = h.sim.snapshot()
                self.assertEqual(snap["commands"].count("X"), 0)
                self.assertEqual(h.engine.recovery_resets, 0)
                self.assertEqual(h.sim.toks_sent, 8)
                _, raw2, _ = h.http("/v1/completions", {"prompt": "!", "max_tokens": 2, "stream": False})
                self.assertEqual(json.loads(raw2)["choices"][0]["text"], "XY")
                h.assert_healthy()

        # Native stop_token_ids (no text stop strings): G2 handles it natively, zero X.
        h = _HttpStopHarness(self, scripts=[[65, 66, 67, 68, 69]], tok_s=0.002)
        _, raw, _ = h.http("/v1/completions", {"prompt": "@", "max_tokens": 10, "stop_token_ids": [67]})
        obj = json.loads(raw)
        self.assertEqual((obj["choices"][0]["text"], obj["choices"][0]["finish_reason"]), ("AB", "stop"))
        self.assertEqual(obj["usage"]["completion_tokens"], 2)
        self.assertEqual(h.sim.snapshot()["commands"].count("X"), 0)
        h.assert_healthy()

    def test_anthropic_stop_sequence_streaming_and_nonstreaming(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                seq = [72, 105, 200, 201, *([69] * 100)]
                pieces = {200: b"EN", 201: b"Dtail"}
                h = _HttpStopHarness(self, scripts=[seq, [79, 75]], pieces=pieces, tok_s=0.005)
                body = {
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 100,
                    "stop_sequences": ["END"],
                    "stream": stream,
                }
                _, raw, _ = h.http("/v1/messages", body)
                if stream:
                    text, stop_reason, stop_seq, usage = _parse_anthropic_sse(raw)
                    out_tokens = usage["output_tokens"]
                else:
                    obj = json.loads(raw)
                    text = "".join(b["text"] for b in obj["content"] if b["type"] == "text")
                    stop_reason = obj["stop_reason"]
                    stop_seq = obj["stop_sequence"]
                    out_tokens = obj["usage"]["output_tokens"]
                self.assertEqual((text, stop_reason, stop_seq, out_tokens), ("Hi", "stop_sequence", "END", 4))
                self.assertEqual(h.sim.snapshot()["commands"].count("X"), 1)
                self.assertEqual(h.sim.snapshot()["gen_cancels"], 1)
                h.assert_healthy()

                _, raw2, _ = h.http("/v1/messages", {
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "next"}],
                    "max_tokens": 2,
                    "stream": False,
                })
                obj2 = json.loads(raw2)
                self.assertEqual(obj2["content"][0]["text"], "OK")
                h.assert_healthy()

    def test_utf8_multibyte_and_overlapping_delimiters_and_burst_usage_accuracy(self):
        # 1. Split UTF-8 before stop ("ok" + "\xe2\x82" + "\xacSTOP") and split UTF-8 stop ("€!") after a false partial.
        pieces = {
            200: b"ok\xe2\x82",
            201: b"\xac?",
            202: b"\xe2\x82",
            203: b"\xac!tail",
        }
        for stream in (False, True):
            with self.subTest(utf8_stop=True, stream=stream):
                h = _HttpStopHarness(self, scripts=[[200, 201, 202, 203, *([65] * 80)]], pieces=pieces, tok_s=0.004)
                body = {
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "u"}],
                    "max_tokens": 80,
                    "stop_sequences": ["\u20ac!"],
                    "stream": stream,
                }
                _, raw, _ = h.http("/v1/messages", body)
                if stream:
                    text, stop_reason, stop_seq, usage = _parse_anthropic_sse(raw)
                    out_tokens = usage["output_tokens"]
                else:
                    obj = json.loads(raw)
                    text = "".join(b["text"] for b in obj["content"] if b["type"] == "text")
                    stop_reason, stop_seq = obj["stop_reason"], obj["stop_sequence"]
                    out_tokens = obj["usage"]["output_tokens"]
                self.assertEqual((text, stop_reason, stop_seq, out_tokens), ("ok\u20ac?", "stop_sequence", "\u20ac!", 4))
                self.assertEqual(h.sim.snapshot()["commands"].count("X"), 1)
                h.assert_healthy()

        # 2. Overlapping delimiters ("aaab" across "a","a","a","a","b") and earliest-match ("ab" vs "bc").
        h_ov = _HttpStopHarness(self, scripts=[[97, 97, 97, 97, 98, *([99] * 60)]], tok_s=0.004)
        _, raw_ov, _ = h_ov.http("/v1/completions", {"prompt": "@", "max_tokens": 60, "stop": ["aaab"], "stream": True})
        text_ov, reason_ov, _ = _parse_openai_sse(raw_ov)
        self.assertEqual((text_ov, reason_ov), ("a", "stop"))
        self.assertEqual(h_ov.sim.snapshot()["commands"].count("X"), 1)
        h_ov.assert_healthy()

        # 3. MTP burst: stop completes on token 2 of a 4-token burst; suppressed tail tokens must NOT inflate usage.
        h_burst = _HttpStopHarness(self, scripts=[[65, 200, 69, 70, *([71] * 80)]],
                                   pieces={200: b"STOPtail"}, tok_s=0.005, gen_burst=4)
        _, raw_b, _ = h_burst.http("/v1/completions",
                                   {"prompt": "@", "max_tokens": 80, "stop": ["STOP"], "stream": False})
        obj_b = json.loads(raw_b)
        self.assertEqual((obj_b["choices"][0]["text"], obj_b["choices"][0]["finish_reason"]), ("A", "stop"))
        self.assertEqual(obj_b["usage"]["completion_tokens"], 2, "suppressed burst tail must not count")
        self.assertEqual(h_burst.sim.snapshot()["commands"].count("X"), 1)
        h_burst.assert_healthy()

    def test_callback_failure_and_cancelled_pipe_recovery(self):
        # 1. Streaming flush callback raises BrokenPipeError before stop completes: X sent, DONE drained, worker healthy.
        class _FailingWriter:
            def __init__(self):
                self.writes = 0

            def write(self, data: bytes) -> int:
                self.writes += 1
                if self.writes >= 2:
                    raise BrokenPipeError("client disconnected")
                return len(data)

            def flush(self) -> None:
                pass

        h_cb = _HttpStopHarness(self, scripts=[[65, 66, 67, 68, *([69] * 80)], [79, 75]], tok_s=0.004)
        h_cb.http("/v1/completions", {"prompt": "@", "max_tokens": 80, "stop": ["ZZ"], "stream": True},
                  status=200, wfile=_FailingWriter())
        self.assertEqual(h_cb.sim.snapshot()["commands"].count("X"), 1)
        h_cb.assert_healthy()
        _, raw_next, _ = h_cb.http("/v1/completions", {"prompt": "!", "max_tokens": 2, "stream": False})
        self.assertEqual(json.loads(raw_next)["choices"][0]["text"], "OK")
        h_cb.assert_healthy()

        # 2. Token callback error during stop-enabled request is NOT swallowed as "stop" and leaves worker healthy.
        calls = {"n": 0}

        def fail_on_second(tid: int) -> None:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("boom in piece_bytes")

        h_tok = _HttpStopHarness(self, scripts=[[65, 66, *([69] * 50)], [79, 75]], tok_s=0.004)
        st, raw_err, _ = h_tok.http("/v1/completions",
                                    {"prompt": "@", "max_tokens": 50, "stop": ["CD"], "stream": False},
                                    status=500, on_piece=fail_on_second)
        self.assertEqual(st, 500)
        self.assertIn("boom in piece_bytes", raw_err.decode("utf-8"))
        self.assertEqual(h_tok.sim.snapshot()["commands"].count("X"), 1)
        h_tok.assert_healthy()
        _, raw_ok, _ = h_tok.http("/v1/completions", {"prompt": "!", "max_tokens": 2, "stream": False})
        self.assertEqual(json.loads(raw_ok)["choices"][0]["text"], "OK")

        # 3. Cancelled pipe recovery: engine answers cancelled G2 with @@ERR failed G2 (needs_reset) -> R recovers pipe.
        h_rec = _HttpStopHarness(self, scripts=[[65, 66, 67, 68, *([69] * 80)], [80, 81]], tok_s=0.004)
        h_rec.sim.err_on_cancel = b"@@ERR failed G2: synthetic cancel fault"
        _, raw_r1, _ = h_rec.http("/v1/completions",
                                  {"prompt": "@", "max_tokens": 80, "stop": ["CD"], "stream": False})
        obj_r1 = json.loads(raw_r1)
        self.assertEqual((obj_r1["choices"][0]["text"], obj_r1["choices"][0]["finish_reason"]), ("AB", "stop"))
        self.assertEqual(h_rec.engine.recovery_resets, 1)
        self.assertEqual(h_rec.sim.snapshot()["commands"].count("X"), 1)
        self.assertIn("R", h_rec.sim.snapshot()["commands"])
        h_rec.assert_healthy()
        h_rec.sim.err_on_cancel = None
        _, raw_r2, _ = h_rec.http("/v1/completions", {"prompt": "!", "max_tokens": 2, "stream": False})
        self.assertEqual(json.loads(raw_r2)["choices"][0]["text"], "PQ")
        h_rec.assert_healthy()

    def test_same_batch_done_and_already_buffered_done_send_no_x(self):
        # 1. Same-batch DONE: burst delivers C, D, and @@DONE in one read -> zero X sent.
        h_same = _HttpStopHarness(self, scripts=[[67, 68], [88, 89]], tok_s=0.001, gen_burst=4)
        _, raw_s, _ = h_same.http("/v1/completions",
                                  {"prompt": "@", "max_tokens": 2, "stop": ["CD"], "stream": False})
        obj_s = json.loads(raw_s)
        self.assertEqual((obj_s["choices"][0]["text"], obj_s["choices"][0]["finish_reason"]), ("", "stop"))
        self.assertEqual(obj_s["usage"]["completion_tokens"], 2)
        self.assertEqual(h_same.sim.snapshot()["commands"].count("X"), 0)
        h_same.assert_healthy()
        _, raw_s2, _ = h_same.http("/v1/completions", {"prompt": "!", "max_tokens": 2, "stream": False})
        self.assertEqual(json.loads(raw_s2)["choices"][0]["text"], "XY")

        # 2. Already-buffered @@DONE: first pipe read ends mid-@@DONE line (leaving b"@@DONE" in _rx_buf);
        # second read supplies b"\n". Next loop iteration must drain local tail with zero X sent.
        h_buf = _HttpStopHarness(self, scripts=[[67, 68], [88, 89]], tok_s=0.001, gen_burst=4)
        real_read_pipe = h_buf.engine._read_pipe
        split_pending = {"active": True, "tail": b""}

        def split_read_pipe(n: int) -> bytes:
            if split_pending["tail"]:
                out, split_pending["tail"] = split_pending["tail"], b""
                return out
            chunk = real_read_pipe(n)
            if split_pending["active"] and b"@@DONE" in chunk and chunk.endswith(b"\n"):
                split_pending["active"] = False
                split_pending["tail"] = b"\n"
                return chunk[:-1]
            return chunk

        with patch.object(h_buf.engine, "_read_pipe", split_read_pipe):
            _, raw_b, _ = h_buf.http("/v1/completions",
                                     {"prompt": "@", "max_tokens": 2, "stop": ["CD"], "stream": True})
        text_b, reason_b, _ = _parse_openai_sse(raw_b)
        self.assertEqual((text_b, reason_b), ("", "stop"))
        self.assertEqual(h_buf.sim.snapshot()["commands"].count("X"), 0, "buffered @@DONE must suppress idle X")
        h_buf.assert_healthy()
        _, raw_b2, _ = h_buf.http("/v1/completions", {"prompt": "!", "max_tokens": 2, "stream": False})
        self.assertEqual(json.loads(raw_b2)["choices"][0]["text"], "XY")

    def test_next_request_exact_token_position_json_sampling_and_hot_prefix_mismatch(self):
        # 1. Hot prefix mismatch after stop-cancel: req1 leaves live KV [65,66,67,...], req2 has different prompt
        # [80,81,82] -> KP resets internally (restored=0, eval=3) and req3 extends req2's prefix cleanly.
        h_kp = _HttpStopHarness(
            self,
            scripts=[
                [65, 66, 67, 68, *([69] * 60)],  # req1: stops on "CD" -> "AB"
                [77, 78],                         # req2: different prompt -> "MN"
                [79, 80],                         # req3: extends req2's prompt -> "OP"
            ],
            tok_s=0.004,
        )
        _, raw1, _ = h_kp.http("/v1/completions", {"prompt": "ABC", "max_tokens": 60, "stop": ["CD"]})
        self.assertEqual(json.loads(raw1)["choices"][0]["text"], "AB")
        self.assertEqual(h_kp.sim.snapshot()["commands"].count("X"), 1)
        self.assertNotIn("R", h_kp.sim.snapshot()["commands"])

        _, raw2, _ = h_kp.http("/v1/completions", {"prompt": "PQR", "max_tokens": 2})
        self.assertEqual(json.loads(raw2)["choices"][0]["text"], "MN")
        self.assertEqual(h_kp.sim.last_prompt_ids, [80, 81, 82])
        self.assertEqual((h_kp.sim.last_restored, h_kp.sim.last_eval), (0, 3))
        self.assertEqual(h_kp.sim.snapshot()["kv"][:3], [80, 81, 82])

        # Exact prefix extension of req2 (prompt + first fed token 'M'=77, since last token 'N' wasn't fed):
        _, raw3, _ = h_kp.http("/v1/completions", {"prompt": "PQRMZ", "max_tokens": 2})
        self.assertEqual(json.loads(raw3)["choices"][0]["text"], "OP")
        self.assertEqual((h_kp.sim.last_restored, h_kp.sim.last_eval), (4, 1))
        h_kp.assert_healthy()

        # 2. JSON constrained decoding + non-greedy sampling cancelled by byte stop: next plain greedy request
        # MUST reset both J and S before running.
        h_js = _HttpStopHarness(
            self,
            scripts=[
                [123, 34, 97, 34, 58, 49, 125, 67, 68, *([69] * 60)],  # '{"a":1}CD...'
                [79, 75],                                              # 'OK'
            ],
            tok_s=0.004,
        )
        _, raw_j1, _ = h_js.http("/v1/completions", {
            "prompt": "@",
            "max_tokens": 60,
            "stop": ["CD"],
            "temperature": 0.7,
            "seed": 42,
            "response_format": {"type": "json_object"},
        })
        obj_j1 = json.loads(raw_j1)
        self.assertEqual((obj_j1["choices"][0]["text"], obj_j1["choices"][0]["finish_reason"]), ('{"a":1}', "stop"))
        self.assertEqual(h_js.sim.snapshot()["commands"].count("X"), 1)
        self.assertTrue(h_js.sim.json_active and h_js.sim.sampling_active)
        h_js.assert_healthy()

        _, raw_j2, _ = h_js.http("/v1/completions", {"prompt": "!", "max_tokens": 2})
        obj_j2 = json.loads(raw_j2)
        self.assertEqual((obj_j2["choices"][0]["text"], obj_j2["choices"][0]["finish_reason"]), ("OK", "length"))
        self.assertFalse(h_js.sim.json_active, "next unconstrained request must send J reset")
        self.assertFalse(h_js.sim.sampling_active, "next greedy request must send S reset")
        self.assertIn("J reset", h_js.sim.json_cmds)
        self.assertIn("S reset", h_js.sim.sampling_cmds)
        h_js.assert_healthy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
