#!/usr/bin/env python3
"""Issue #784: Inert receiver-playout cutoff & late-truncate ordering qualification.

Pure Python stdlib, 100% offline, deterministic virtual sample/ms playout clock:
  - ZERO real audio devices
  - ZERO GPU
  - ZERO ``time.sleep`` calls
  - Zero leaked threads checked on every test

Covers:
  1. Paced PCM input + deterministic receiver playout buffer with distinct rendered prefix marker A
     vs queued-but-never-rendered tail marker B, explicit original-PCM sample-time cutoff
     (``played_samples * 1000 // sample_rate``), captured next-turn LLM prompt assertions,
     ``old_rendered_after_clear == 0``, and causal timestamp coherence
     (``first_receive``, ``first_rendered``, ``last_old_rendered``, ``played_cutoff``, ``next_render``).
  2. Matched no-interrupt control using the exact same fixture & clock proving interruption/cutoff
     actually exercised (both A and B render and appear in next-turn history in control; only A in cut run).
  3. Separate VAD auto-response vs late-truncate race tests:
     - Race A: late ``conversation.item.truncate`` arriving while the auto-created next turn is queued
       waiting on the interrupted turn's LLM drain (refreshed in-place with zero stale tail B).
     - Race B: late ``conversation.item.truncate`` arriving after VAD auto-response already entered
       LLM thinking (pre-audio), superseding the stale pre-audio turn cleanly so the rendered follow-up
       prompt contains A and never B.
  4. Static AST hygiene: pure stdlib imports and zero ``.sleep`` calls.
"""
from __future__ import annotations

import ast
import base64
import concurrent.futures
import json
from pathlib import Path
import socket
import struct
import sys
import threading
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVE_DIR = REPO_ROOT / "arcane" / "serve"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

from arcane.serve import realtime_bridge as rt
from arcane.serve import ws_stdlib as ws

WAIT_S = 5.0
SAMPLE_RATE = rt.TTS_RATE  # 24000 Hz s16le mono
FRAME_MS = 20
SAMPLES_PER_FRAME = SAMPLE_RATE * FRAME_MS // 1000  # 480 samples = 960 bytes

# Distinct markers: ClauseSplitter emits Clause 1 at strong boundary (<= 60 chars) and Clause 2
# at strong boundary (>= 80 chars) so BOTH clauses stream immediately even before HOLD/flush!
PREFIX_MARKER_A = "ALPHA_RENDERED_PREFIX_784 confirmed clearly. "
TAIL_MARKER_B = (
    "BETA_UNRENDERED_TAIL_784 secret continuation that spans a full second spoken clause cleanly. "
)
FOLLOWUP_TEXT = "GAMMA_FOLLOWUP_784 acknowledged."

CLAUSE_A_MS = 1000  # 24000 samples
CLAUSE_B_MS = 1500  # 36000 samples
FOLLOWUP_MS = 600   # 14400 samples

HOLD = object()


def _make_pcm_tone(duration_ms: int, amplitude: int = 8000, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Deterministic non-silent s16le mono PCM of exact sample duration."""
    n_samples = (duration_ms * sample_rate) // 1000
    # Alternating square-ish pattern: fast, exact byte length, high RMS above VAD threshold.
    pattern = struct.pack("<hh", amplitude, -amplitude)
    pairs, rem = divmod(n_samples, 2)
    return pattern * pairs + (struct.pack("<h", amplitude) if rem else b"")


def _make_pcm_silence(duration_ms: int, sample_rate: int = SAMPLE_RATE) -> bytes:
    n_samples = (duration_ms * sample_rate) // 1000
    return b"\x00\x00" * n_samples


class VirtualPlayoutClock:
    """Deterministic virtual millisecond clock advanced explicitly by paced I/O & playout steps."""

    def __init__(self, start_ms: int = 0) -> None:
        self._now_ms = int(start_ms)

    @property
    def now_ms(self) -> int:
        return self._now_ms

    def advance_ms(self, delta_ms: int) -> int:
        if delta_ms < 0:
            raise ValueError(f"VirtualPlayoutClock cannot go backwards: {delta_ms}")
        self._now_ms += int(delta_ms)
        return self._now_ms


class DeterministicReceiverPlayout:
    """Inert client receiver & audio playout buffer driven solely by VirtualPlayoutClock.

    Tracks exact original PCM samples received vs rendered per response, drops any late audio
    for cleared/barge-in responses, and records causal timestamps without touching wall-clock sleep.
    """

    def __init__(self, clock: VirtualPlayoutClock, sample_rate: int = SAMPLE_RATE) -> None:
        self.clock = clock
        self.sample_rate = sample_rate
        self._queue: list[tuple[str, str, int]] = []  # (response_id, item_id, remaining_samples)
        self.received_samples: dict[str, int] = {}
        self.rendered_samples: dict[str, int] = {}
        self.first_receive_ms: dict[str, int] = {}
        self.first_rendered_ms: dict[str, int] = {}
        self.last_rendered_ms: dict[str, int] = {}
        self.cleared_responses: set[str] = set()
        self.dropped_after_clear_samples: dict[str, int] = {}
        self.old_rendered_after_clear: int = 0
        self.render_log: list[tuple[str, str, int, int, int]] = []  # (resp, item, start_s, end_s, clock_ms)

    def enqueue_audio_delta(self, response_id: str, item_id: str, pcm_bytes: bytes) -> None:
        if len(pcm_bytes) % 2 != 0:
            raise AssertionError("PCM delta must be whole 16-bit samples")
        n_samples = len(pcm_bytes) // 2
        if response_id in self.cleared_responses:
            # Cleared response audio MUST NEVER enter the playout queue or render.
            self.dropped_after_clear_samples[response_id] = (
                self.dropped_after_clear_samples.get(response_id, 0) + n_samples
            )
            return
        self.received_samples[response_id] = self.received_samples.get(response_id, 0) + n_samples
        if response_id not in self.first_receive_ms:
            self.first_receive_ms[response_id] = self.clock.now_ms
        if n_samples > 0:
            self._queue.append((response_id, item_id, n_samples))

    def queued_samples(self, response_id: str | None = None) -> int:
        return sum(n for r, _i, n in self._queue if response_id is None or r == response_id)

    def render_ms(self, duration_ms: int) -> int:
        """Advance virtual playout clock by ``duration_ms`` in 20 ms hardware-like frames."""
        remaining_ms = int(duration_ms)
        total_rendered = 0
        while remaining_ms > 0:
            step_ms = min(FRAME_MS, remaining_ms)
            need_samples = (step_ms * self.sample_rate) // 1000
            self.clock.advance_ms(step_ms)
            left = need_samples
            while left > 0 and self._queue:
                resp_id, item_id, avail = self._queue[0]
                take = min(left, avail)
                if avail == take:
                    self._queue.pop(0)
                else:
                    self._queue[0] = (resp_id, item_id, avail - take)
                if resp_id in self.cleared_responses:
                    self.old_rendered_after_clear += take
                    continue
                prev = self.rendered_samples.get(resp_id, 0)
                nxt = prev + take
                self.rendered_samples[resp_id] = nxt
                if resp_id not in self.first_rendered_ms:
                    self.first_rendered_ms[resp_id] = self.clock.now_ms - step_ms
                self.last_rendered_ms[resp_id] = self.clock.now_ms
                self.render_log.append((resp_id, item_id, prev, nxt, self.clock.now_ms))
                total_rendered += take
                left -= take
            remaining_ms -= step_ms
        return total_rendered

    def clear_response(self, response_id: str) -> int:
        """Flush all unrendered queued audio for ``response_id`` and return exact PCM sample-time cutoff ms."""
        self.cleared_responses.add(response_id)
        self._queue = [(r, i, n) for (r, i, n) in self._queue if r != response_id]
        played = self.rendered_samples.get(response_id, 0)
        return (played * 1000) // self.sample_rate


class PacedPcmStt:
    """In-memory deterministic STT driven strictly by paced PCM16LE bytes appended via WS."""

    def __init__(self, on_event, transcripts: list[str]) -> None:
        self.on_event = on_event
        self._transcripts = list(transcripts)
        self.sample_rate = SAMPLE_RATE
        self.vad_enabled = True
        self.silence_duration_ms = 352
        self._stream_ms = 0
        self._in_speech = False
        self._speech_start_ms = 0
        self._silence_run_ms = 0
        self.closed = False
        self.calls: list[Any] = []

    def configure(self, **cfg: Any) -> None:
        self.calls.append(("config", dict(cfg)))
        self.sample_rate = int(cfg.get("sample_rate", SAMPLE_RATE))
        self.vad_enabled = cfg.get("vad", "silero") != "off"
        if "overhang_ms" in cfg:
            self.silence_duration_ms = int(cfg["overhang_ms"])

    def append(self, pcm: bytes) -> None:
        if not pcm:
            return
        n_samples = len(pcm) // 2
        dur_ms = (n_samples * 1000) // self.sample_rate
        peak = max((abs(s) for (s,) in struct.iter_unpack("<h", pcm)), default=0)
        self._stream_ms += dur_ms
        if not self.vad_enabled:
            return
        if peak >= 2000:
            self._silence_run_ms = 0
            if not self._in_speech:
                self._in_speech = True
                self._speech_start_ms = max(0, self._stream_ms - dur_ms)
                self.on_event({"type": "vad", "state": "speech_start", "t_ms": self._speech_start_ms, "prob": 0.95})
        elif self._in_speech:
            self._silence_run_ms += dur_ms
            if self._silence_run_ms >= self.silence_duration_ms:
                self._in_speech = False
                end_ms = self._stream_ms
                self.on_event({"type": "vad", "state": "speech_end", "t_ms": end_ms, "prob": 0.05})
                text = self._transcripts.pop(0) if self._transcripts else ""
                if text:
                    self.on_event({
                        "type": "final",
                        "text": text,
                        "t0_ms": self._speech_start_ms,
                        "t1_ms": end_ms,
                        "reason": "vad",
                    })

    def commit(self) -> None:
        self.calls.append("commit")
        text = self._transcripts.pop(0) if self._transcripts else ""
        self.on_event({"type": "final", "text": text, "t0_ms": 0, "t1_ms": max(1, self._stream_ms), "reason": "commit"})

    def reset(self, seq: int) -> None:
        self.calls.append(("reset", seq))
        self._stream_ms = 0
        self._in_speech = False
        self._silence_run_ms = 0
        self.on_event({"type": "reset_ack", "seq": seq})

    def cancel(self) -> None:
        self.calls.append("cancel")

    def close(self) -> None:
        self.closed = True


class DeterministicTts:
    """Synthesizes exact sample-count PCM per clause text so sample-time cutoffs are exact."""

    def __init__(self, duration_map: dict[str, int]) -> None:
        self._duration_map = dict(duration_map)
        self.calls: list[str] = []

    def open(self, text: str, voice: str, *, speed: float | None = None) -> Any:
        self.calls.append(text)
        dur_ms = 500
        for marker, ms in self._duration_map.items():
            if marker in text:
                dur_ms = ms
                break
        pcm = _make_pcm_tone(dur_ms, amplitude=6000, sample_rate=SAMPLE_RATE)

        class _Call:
            def __init__(self, data: bytes) -> None:
                self._data = data
                self._aborted = False

            def read(self) -> bytes:
                return b"" if self._aborted else self._data

            def abort(self) -> None:
                self._aborted = True

        return _Call(pcm)


class ScriptedCaptureLlm:
    """Captures exact prompts passed to run_turn and supports deterministic gating/hold without sleep."""

    def __init__(self, scripts: list[list[Any]]) -> None:
        self._scripts = [list(s) for s in scripts]
        self.calls: list[dict[str, Any]] = []
        self.holding = threading.Event()
        self.drain = threading.Event()
        self.drain.set()
        self.turn_entered: list[threading.Event] = [threading.Event() for _ in scripts]
        self.turn_release: list[threading.Event] = [threading.Event() for _ in scripts]
        for ev in self.turn_release:
            ev.set()
        self._tx = 0
        self._lock = threading.Lock()

    def run_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        on_text,
        on_tx_id,
        cancel_event: threading.Event,
        sampling: dict | None,
        max_tokens: int,
    ) -> str:
        with self._lock:
            idx = len(self.calls)
            self._tx += 1
            tx_id = self._tx
            self.calls.append({
                "index": idx,
                "messages": [dict(m) for m in messages],
                "sampling": sampling,
                "max_tokens": max_tokens,
            })
            script = self._scripts[idx] if idx < len(self._scripts) else [FOLLOWUP_TEXT]
        on_tx_id(tx_id, lambda _tid: cancel_event.set())
        if idx < len(self.turn_entered):
            self.turn_entered[idx].set()
        if idx < len(self.turn_release):
            while not self.turn_release[idx].is_set() and not cancel_event.is_set():
                self.turn_release[idx].wait(timeout=0.05)
            if cancel_event.is_set():
                raise concurrent.futures.CancelledError()
        for step in script:
            if step is HOLD:
                self.holding.set()
                if not cancel_event.wait(WAIT_S):
                    raise AssertionError("timed out waiting for cancel_event")
                if not self.drain.wait(WAIT_S):
                    raise AssertionError("timed out waiting for drain release")
                raise concurrent.futures.CancelledError()
            if cancel_event.is_set():
                raise concurrent.futures.CancelledError()
            on_text(step)
        return "stop"


class RealtimePlayoutCutoff784Tests(unittest.TestCase):
    """Deterministic receiver-playout cutoff & late-truncate ordering qualification (#784)."""

    def setUp(self) -> None:
        self._threads_before = set(threading.enumerate())
        self.addCleanup(self._check_no_leaked_threads)

    def _check_no_leaked_threads(self) -> None:
        leaked = [t.name for t in threading.enumerate() if t not in self._threads_before]
        self.assertEqual(leaked, [], f"leaked threads: {leaked}")

    def _start_session(
        self,
        *,
        transcripts: list[str],
        scripts: list[list[Any]],
        duration_map: dict[str, int] | None = None,
    ) -> tuple[rt.RealtimeSession, ws.WebSocket, PacedPcmStt, ScriptedCaptureLlm, threading.Thread]:
        a, b = socket.socketpair()
        a.settimeout(WAIT_S)
        b.settimeout(WAIT_S)
        srv_ws, cli_ws = ws.WebSocket(a, client=False), ws.WebSocket(b, client=True)
        stt_box: list[PacedPcmStt] = []

        def stt_factory(on_event):
            s = PacedPcmStt(on_event, transcripts)
            stt_box.append(s)
            return s

        llm = ScriptedCaptureLlm(scripts)
        tts = DeterministicTts(duration_map or {
            "ALPHA_RENDERED_PREFIX_784": CLAUSE_A_MS,
            "BETA_UNRENDERED_TAIL_784": CLAUSE_B_MS,
            "GAMMA_FOLLOWUP_784": FOLLOWUP_MS,
        })
        sess = rt.RealtimeSession(srv_ws, stt_factory=stt_factory, llm=llm, tts=tts)
        thread = threading.Thread(target=sess.run, name="test-rt-784", daemon=True)
        thread.start()

        def cleanup() -> None:
            cli_ws.close(timeout=0.5)
            thread.join(timeout=WAIT_S)
            self.assertFalse(thread.is_alive())
            srv_ws.close(timeout=0.5)

        self.addCleanup(cleanup)
        created = json.loads(cli_ws.recv(WAIT_S))
        self.assertEqual(created["type"], "session.created")
        return sess, cli_ws, stt_box[0], llm, thread

    @staticmethod
    def _send_paced_pcm(
        cli_ws: ws.WebSocket,
        clock: VirtualPlayoutClock,
        pcm: bytes,
        *,
        frame_ms: int = FRAME_MS,
    ) -> None:
        step_bytes = (frame_ms * SAMPLE_RATE // 1000) * 2
        for pos in range(0, len(pcm), step_bytes):
            chunk = pcm[pos:pos + step_bytes]
            cli_ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(chunk).decode("ascii"),
            }))
            clock.advance_ms(frame_ms)

    @staticmethod
    def _recv_until(
        cli_ws: ws.WebSocket,
        stop_types: set[str],
        receiver: DeterministicReceiverPlayout,
        *,
        max_events: int = 80,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        seen: list[dict[str, Any]] = []
        for _ in range(max_events):
            ev = json.loads(cli_ws.recv(WAIT_S))
            seen.append(ev)
            if ev["type"] in ("response.audio.delta", "response.output_audio.delta"):
                receiver.enqueue_audio_delta(
                    ev["response_id"],
                    ev["item_id"],
                    base64.b64decode(ev["delta"]),
                )
            if ev["type"] in stop_types:
                return ev, seen
        raise AssertionError(f"Did not receive any of {stop_types}; saw {[e['type'] for e in seen]}")

    def _run_playout_scenario(self, *, interrupt: bool) -> dict[str, Any]:
        """Run identical paced-PCM Turn 1 -> Turn 2 scenario with or without receiver barge-in cutoff."""
        clock = VirtualPlayoutClock(start_ms=0)
        receiver = DeterministicReceiverPlayout(clock, sample_rate=SAMPLE_RATE)
        _sess, cli_ws, _stt, llm, _th = self._start_session(
            transcripts=["Give me the report.", "Stop and summarize."],
            scripts=[[PREFIX_MARKER_A + TAIL_MARKER_B], [FOLLOWUP_TEXT]],
        )

        # Turn 1: paced voiced speech (200 ms) + trailing silence (400 ms >= 352 ms VAD overhang).
        self._send_paced_pcm(cli_ws, clock, _make_pcm_tone(200) + _make_pcm_silence(400))

        # Receive ALL synthesized Turn 1 audio deltas (Clause A = 1000 ms, Clause B = 1500 ms -> 2500 ms total)
        # into the client's receiver playout buffer before advancing playout clock!
        done1, evs1 = self._recv_until(cli_ws, {"response.done"}, receiver)
        resp1_id = done1["response"]["id"]
        item1_id = done1["response"]["output"][0]["id"]
        self.assertEqual(done1["response"]["status"], "completed")
        self.assertEqual(receiver.received_samples[resp1_id], (CLAUSE_A_MS + CLAUSE_B_MS) * SAMPLE_RATE // 1000)
        self.assertIn(resp1_id, receiver.first_receive_ms)

        if interrupt:
            # Render ONLY Clause 1 (1000 ms = Marker A); Clause 2 (1500 ms = Marker B) stays queued unrendered!
            rendered_a = receiver.render_ms(CLAUSE_A_MS)
            self.assertEqual(rendered_a, CLAUSE_A_MS * SAMPLE_RATE // 1000)
            self.assertEqual(receiver.queued_samples(resp1_id), CLAUSE_B_MS * SAMPLE_RATE // 1000)

            first_receive = receiver.first_receive_ms[resp1_id]
            first_rendered = receiver.first_rendered_ms[resp1_id]
            last_old_rendered = receiver.last_rendered_ms[resp1_id]

            # Client barge-in: clear playout buffer immediately (zero old audio rendered after clear!),
            # compute original PCM sample-time cutoff, and send conversation.item.truncate!
            played_cutoff = receiver.clear_response(resp1_id)
            self.assertEqual(played_cutoff, CLAUSE_A_MS)
            self.assertEqual(receiver.queued_samples(resp1_id), 0)

            # Even if a stray late old-response audio delta arrived after clear, it must NEVER render.
            receiver.enqueue_audio_delta(resp1_id, item1_id, _make_pcm_tone(40))
            receiver.render_ms(40)
            self.assertEqual(receiver.old_rendered_after_clear, 0)

            cli_ws.send(json.dumps({
                "type": "conversation.item.truncate",
                "item_id": item1_id,
                "content_index": 0,
                "audio_end_ms": played_cutoff,
            }))
            trunc_ev, _ = self._recv_until(cli_ws, {"conversation.item.truncated"}, receiver)
            self.assertEqual(trunc_ev["item_id"], item1_id)
            self.assertEqual(trunc_ev["audio_end_ms"], played_cutoff)
        else:
            # Matched no-interrupt control: render full 2500 ms (both Marker A and Marker B) cleanly!
            rendered_all = receiver.render_ms(CLAUSE_A_MS + CLAUSE_B_MS)
            self.assertEqual(rendered_all, (CLAUSE_A_MS + CLAUSE_B_MS) * SAMPLE_RATE // 1000)
            self.assertEqual(receiver.queued_samples(resp1_id), 0)
            first_receive = receiver.first_receive_ms[resp1_id]
            first_rendered = receiver.first_rendered_ms[resp1_id]
            last_old_rendered = receiver.last_rendered_ms[resp1_id]
            played_cutoff = (rendered_all * 1000) // SAMPLE_RATE

        # Turn 2: paced user follow-up speech (200 ms) + trailing silence (400 ms).
        self._send_paced_pcm(cli_ws, clock, _make_pcm_tone(200) + _make_pcm_silence(400))
        done2, _evs2 = self._recv_until(cli_ws, {"response.done"}, receiver)
        resp2_id = done2["response"]["id"]
        self.assertEqual(done2["response"]["status"], "completed")
        self.assertEqual(receiver.render_ms(FOLLOWUP_MS), FOLLOWUP_MS * SAMPLE_RATE // 1000)
        next_render = receiver.first_rendered_ms[resp2_id]

        self.assertEqual(len(llm.calls), 2)
        return {
            "next_prompt": llm.calls[1]["messages"],
            "old_rendered_after_clear": receiver.old_rendered_after_clear,
            "first_receive": first_receive,
            "first_rendered": first_rendered,
            "last_old_rendered": last_old_rendered,
            "played_cutoff": played_cutoff,
            "next_render": next_render,
            "total_received_ms": (receiver.received_samples[resp1_id] * 1000) // SAMPLE_RATE,
        }

    def test_barge_in_receiver_playout_cutoff_vs_matched_no_interrupt_control(self) -> None:
        interrupted = self._run_playout_scenario(interrupt=True)
        control = self._run_playout_scenario(interrupt=False)

        # 1. Interrupted run: next LLM prompt contains A and MUST NOT contain unrendered tail B!
        int_assistant = [m["content"] for m in interrupted["next_prompt"] if m["role"] == "assistant"]
        self.assertEqual(len(int_assistant), 1)
        self.assertIn("ALPHA_RENDERED_PREFIX_784", int_assistant[0])
        self.assertNotIn("BETA_UNRENDERED_TAIL_784", int_assistant[0])
        self.assertEqual(interrupted["old_rendered_after_clear"], 0)
        self.assertEqual(interrupted["played_cutoff"], CLAUSE_A_MS)
        self.assertLess(interrupted["played_cutoff"], interrupted["total_received_ms"])

        # Causal timestamp ordering on deterministic virtual clock:
        self.assertLessEqual(interrupted["first_receive"], interrupted["first_rendered"])
        self.assertLess(interrupted["first_rendered"], interrupted["last_old_rendered"])
        self.assertLessEqual(interrupted["last_old_rendered"], interrupted["next_render"])

        # 2. Matched no-interrupt control: BOTH A and B render to completion and appear in next prompt!
        ctrl_assistant = [m["content"] for m in control["next_prompt"] if m["role"] == "assistant"]
        self.assertEqual(len(ctrl_assistant), 1)
        self.assertIn("ALPHA_RENDERED_PREFIX_784", ctrl_assistant[0])
        self.assertIn("BETA_UNRENDERED_TAIL_784", ctrl_assistant[0])
        self.assertEqual(control["played_cutoff"], CLAUSE_A_MS + CLAUSE_B_MS)
        self.assertEqual(control["old_rendered_after_clear"], 0)
        self.assertLessEqual(control["first_receive"], control["first_rendered"])
        self.assertLess(control["first_rendered"], control["last_old_rendered"])
        self.assertLessEqual(control["last_old_rendered"], control["next_render"])

    def test_mid_clause_pcm_sample_cutoff_accuracy(self) -> None:
        """Exact original-PCM sample-time cutoff mid-way through Clause 1 trims at word boundary."""
        clock = VirtualPlayoutClock(start_ms=0)
        receiver = DeterministicReceiverPlayout(clock, sample_rate=SAMPLE_RATE)
        _sess, cli_ws, _stt, llm, _th = self._start_session(
            transcripts=["Begin.", "Next."],
            scripts=[[PREFIX_MARKER_A + TAIL_MARKER_B], [FOLLOWUP_TEXT]],
        )
        self._send_paced_pcm(cli_ws, clock, _make_pcm_tone(200) + _make_pcm_silence(400))
        done1, _ = self._recv_until(cli_ws, {"response.done"}, receiver)
        resp1_id = done1["response"]["id"]
        item1_id = done1["response"]["output"][0]["id"]

        # Render 760 ms (18240 / 24000 samples of Clause 1 -> keeps "ALPHA_RENDERED_PREFIX_784 confirmed", drops "clearly." + B).
        self.assertEqual(receiver.render_ms(760), (760 * SAMPLE_RATE) // 1000)
        cutoff_ms = receiver.clear_response(resp1_id)
        self.assertEqual(cutoff_ms, 760)
        self.assertEqual(receiver.old_rendered_after_clear, 0)

        cli_ws.send(json.dumps({
            "type": "conversation.item.truncate",
            "item_id": item1_id,
            "content_index": 0,
            "audio_end_ms": cutoff_ms,
        }))
        self._recv_until(cli_ws, {"conversation.item.truncated"}, receiver)

        self._send_paced_pcm(cli_ws, clock, _make_pcm_tone(200) + _make_pcm_silence(400))
        self._recv_until(cli_ws, {"response.done"}, receiver)
        assistant_hist = [m["content"] for m in llm.calls[1]["messages"] if m["role"] == "assistant"][0]
        self.assertIn("ALPHA_RENDERED_PREFIX_784", assistant_hist)
        self.assertNotIn("clearly.", assistant_hist)
        self.assertNotIn("BETA_UNRENDERED_TAIL_784", assistant_hist)

    def test_vad_auto_response_vs_late_truncate_queued_turn_race(self) -> None:
        """Race A (#784): VAD auto-response queues Turn 2 while Turn 1 drains, then late truncate arrives.

        Before the #784 fix in realtime_bridge.py, Turn 2 kept its stale snapshotted messages containing
        unrendered tail B even though Turn 2 had not yet entered llm.run_turn(). With the fix, Turn 2's
        queued prompt is refreshed in-place so llm.calls[1] receives ONLY A and NEVER B.
        """
        clock = VirtualPlayoutClock(start_ms=0)
        receiver = DeterministicReceiverPlayout(clock, sample_rate=SAMPLE_RATE)
        _sess, cli_ws, _stt, llm, _th = self._start_session(
            transcripts=["Start long report.", "Wait clarify alpha."],
            scripts=[[PREFIX_MARKER_A + TAIL_MARKER_B, HOLD], [FOLLOWUP_TEXT]],
        )
        # Hold Turn 1 drain so Turn 2 queues behind Turn 1 in _llm_q when VAD auto-response fires!
        llm.drain.clear()

        self._send_paced_pcm(cli_ws, clock, _make_pcm_tone(200) + _make_pcm_silence(400))
        # Wait until BOTH Clause A (1000 ms) and Clause B (1500 ms) have arrived on client AND LLM is holding.
        resp1_id = item1_id = ""
        while True:
            ev = json.loads(cli_ws.recv(WAIT_S))
            if ev["type"] == "response.audio.delta":
                resp1_id, item1_id = ev["response_id"], ev["item_id"]
                receiver.enqueue_audio_delta(resp1_id, item1_id, base64.b64decode(ev["delta"]))
                if receiver.received_samples.get(resp1_id, 0) >= (CLAUSE_A_MS + CLAUSE_B_MS) * SAMPLE_RATE // 1000:
                    break
        self.assertTrue(llm.holding.wait(WAIT_S))

        # Receiver renders ONLY Clause A (1000 ms); Clause B (1500 ms) remains queued unrendered.
        receiver.render_ms(CLAUSE_A_MS)
        first_receive = receiver.first_receive_ms[resp1_id]
        first_rendered = receiver.first_rendered_ms[resp1_id]
        last_old_rendered = receiver.last_rendered_ms[resp1_id]

        # User barges in with short speech -> VAD speech_start cancels Turn 1 (which stays draining!),
        # then speech_end + final fires VAD auto-response -> response.created(resp2) arrives BEFORE truncate!
        self._send_paced_pcm(cli_ws, clock, _make_pcm_tone(120) + _make_pcm_silence(400))
        created2, evs_barge = self._recv_until(cli_ws, {"response.created"}, receiver)
        resp2_id = created2["response"]["id"]
        self.assertNotEqual(resp2_id, resp1_id)
        self.assertTrue(any(e["type"] == "response.done" and e["response"]["status"] == "cancelled" for e in evs_barge))

        # Client now clears playout buffer and sends LATE conversation.item.truncate(item1, played_cutoff)
        # AFTER response.created(resp2) already happened!
        played_cutoff = receiver.clear_response(resp1_id)
        self.assertEqual(played_cutoff, CLAUSE_A_MS)
        cli_ws.send(json.dumps({
            "type": "conversation.item.truncate",
            "item_id": item1_id,
            "content_index": 0,
            "audio_end_ms": played_cutoff,
        }))
        self._recv_until(cli_ws, {"conversation.item.truncated"}, receiver)

        # Release Turn 1 drain so Turn 2 executes in LLM and renders!
        llm.drain.set()
        done2, _ = self._recv_until(cli_ws, {"response.done"}, receiver)
        self.assertEqual(done2["response"]["id"], resp2_id)
        self.assertEqual(done2["response"]["status"], "completed")
        receiver.render_ms(FOLLOWUP_MS)
        next_render = receiver.first_rendered_ms[resp2_id]

        # Exactly 2 LLM calls (zero wasted restart!), and Turn 2 prompt has A and ZERO B!
        self.assertEqual(len(llm.calls), 2)
        t2_assistant = [m["content"] for m in llm.calls[1]["messages"] if m["role"] == "assistant"]
        self.assertEqual(len(t2_assistant), 1)
        self.assertIn("ALPHA_RENDERED_PREFIX_784", t2_assistant[0])
        self.assertNotIn("BETA_UNRENDERED_TAIL_784", t2_assistant[0])
        self.assertEqual(receiver.old_rendered_after_clear, 0)
        self.assertLessEqual(first_receive, first_rendered)
        self.assertLess(first_rendered, last_old_rendered)
        self.assertLessEqual(last_old_rendered, next_render)

    def test_vad_auto_response_vs_late_truncate_in_flight_pre_audio_race(self) -> None:
        """Race B (#784): VAD auto-response ALREADY entered LLM thinking before late truncate arrives.

        With the #784 fix in realtime_bridge.py, the late truncate supersedes the silent pre-audio
        stale turn (``reason="item_truncated"``, zero audio rendered from stale turn) and immediately
        starts a replacement response whose LLM prompt contains A and NEVER B.
        """
        clock = VirtualPlayoutClock(start_ms=0)
        receiver = DeterministicReceiverPlayout(clock, sample_rate=SAMPLE_RATE)
        _sess, cli_ws, _stt, llm, _th = self._start_session(
            transcripts=["Give report.", "Stop clarify."],
            scripts=[[PREFIX_MARKER_A + TAIL_MARKER_B], ["STALE_SHOULD_NOT_SPEAK."], [FOLLOWUP_TEXT]],
        )
        # Gate Turn 2 (index 1) inside llm.run_turn BEFORE it emits any text/audio so we can land
        # the client's late truncate deterministically while Turn 2 is in-flight THINKING!
        llm.turn_release[1].clear()

        self._send_paced_pcm(cli_ws, clock, _make_pcm_tone(200) + _make_pcm_silence(400))
        done1, _ = self._recv_until(cli_ws, {"response.done"}, receiver)
        resp1_id = done1["response"]["id"]
        item1_id = done1["response"]["output"][0]["id"]

        # Render ONLY Clause A (1000 ms); Clause B (1500 ms) remains queued unrendered.
        receiver.render_ms(CLAUSE_A_MS)
        first_receive = receiver.first_receive_ms[resp1_id]
        first_rendered = receiver.first_rendered_ms[resp1_id]
        last_old_rendered = receiver.last_rendered_ms[resp1_id]

        # Short VAD barge-in fires auto-response -> Turn 2 enters llm.run_turn() with stale un-truncated history!
        self._send_paced_pcm(cli_ws, clock, _make_pcm_tone(120) + _make_pcm_silence(400))
        created2, _ = self._recv_until(cli_ws, {"response.created"}, receiver)
        resp2_id = created2["response"]["id"]
        self.assertTrue(llm.turn_entered[1].wait(WAIT_S))

        # Client clears playout buffer and sends LATE truncate(item1, 1000) while Turn 2 is THINKING!
        played_cutoff = receiver.clear_response(resp1_id)
        self.assertEqual(played_cutoff, CLAUSE_A_MS)
        cli_ws.send(json.dumps({
            "type": "conversation.item.truncate",
            "item_id": item1_id,
            "content_index": 0,
            "audio_end_ms": played_cutoff,
        }))

        # Expect: truncated -> stale resp2 cancelled (reason="item_truncated", empty output) ->
        # fresh resp3 created and completed with truncated prompt!
        seen_after_trunc: list[dict[str, Any]] = []
        resp3_id = ""
        while True:
            ev, chunk = self._recv_until(cli_ws, {"response.done"}, receiver)
            seen_after_trunc.extend(chunk)
            if ev["response"]["id"] == resp2_id:
                self.assertEqual(ev["response"]["status"], "cancelled")
                self.assertEqual(ev["response"]["status_details"], {"type": "cancelled", "reason": "item_truncated"})
                self.assertEqual(ev["response"]["output"], [])
            else:
                resp3_id = ev["response"]["id"]
                self.assertEqual(ev["response"]["status"], "completed")
                break

        self.assertTrue(any(e["type"] == "conversation.item.truncated" and e["audio_end_ms"] == CLAUSE_A_MS
                            for e in seen_after_trunc))
        # Stale Turn 2 emitted ZERO audio!
        self.assertEqual(receiver.received_samples.get(resp2_id, 0), 0)
        self.assertEqual(receiver.rendered_samples.get(resp2_id, 0), 0)

        # Fresh Turn 3 renders cleanly and its captured LLM prompt contains A and NEVER B!
        self.assertEqual(receiver.render_ms(FOLLOWUP_MS), FOLLOWUP_MS * SAMPLE_RATE // 1000)
        next_render = receiver.first_rendered_ms[resp3_id]

        self.assertEqual(len(llm.calls), 3)
        t3_assistant = [m["content"] for m in llm.calls[2]["messages"] if m["role"] == "assistant"]
        self.assertEqual(len(t3_assistant), 1)
        self.assertIn("ALPHA_RENDERED_PREFIX_784", t3_assistant[0])
        self.assertNotIn("BETA_UNRENDERED_TAIL_784", t3_assistant[0])
        self.assertEqual(receiver.old_rendered_after_clear, 0)
        self.assertLessEqual(first_receive, first_rendered)
        self.assertLess(first_rendered, last_old_rendered)
        self.assertLessEqual(last_old_rendered, next_render)


class StaticHygiene784Tests(unittest.TestCase):
    """AST hygiene gate: pure stdlib imports and zero ``.sleep`` calls in #784 test and realtime_bridge."""

    def test_stdlib_only_and_zero_sleep(self) -> None:
        allowed_local = {"ws_stdlib", "realtime_bridge", ""}
        for path in (Path(__file__).resolve(), SERVE_DIR / "realtime_bridge.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        if path.name == Path(__file__).name and root == "arcane":
                            continue
                        self.assertTrue(
                            root in sys.stdlib_module_names or root in allowed_local,
                            f"{path.name}: non-stdlib import {alias.name!r}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        root = node.module.split(".")[0]
                        if path.name == Path(__file__).name and root == "arcane":
                            continue
                        self.assertTrue(
                            root in sys.stdlib_module_names or root in allowed_local,
                            f"{path.name}: non-stdlib from-import {node.module!r}",
                        )
                elif isinstance(node, ast.Attribute) and node.attr == "sleep":
                    self.fail(f"{path.name}: forbidden .sleep attribute at line {node.lineno}")


if __name__ == "__main__":
    unittest.main()
