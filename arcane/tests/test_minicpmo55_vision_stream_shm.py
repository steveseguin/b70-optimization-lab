#!/usr/bin/env python3
"""Wave CL (W75M5I-Py + W75M5M-A): Offline tests for Bounded SHM Raw-RGB Ring,
Lazy FfmpegRawVideoReader, Native MiniCPM-o 5.5 Omni Video Streaming Session,
Exact Lossless Temporal Slice Cache, and Opt-In Adaptive/Overview Video Policies.

100% offline, pure Python stdlib, zero GPU, zero real ffmpeg subprocesses, zero time.sleep.
"""
from __future__ import annotations

import ast
import base64
from collections import OrderedDict
import http.client
import http.server
import io
import json
import os
from pathlib import Path
import socket
import sys
import threading
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVE_DIR = REPO_ROOT / "arcane" / "serve"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

from arcane.serve import omni_vision_policy as ovp
from arcane.serve import realtime_bridge as rt
from arcane.serve import universal_server as us
from arcane.serve import vision_shm_ring as vshm
from arcane.serve import ws_stdlib as ws


def _make_rgb(width: int, height: int, seed: int = 0) -> bytes:
    """Deterministic raw RGB24 frame bytes."""
    n = width * height * 3
    return bytes((seed + i * 17) & 0xFF for i in range(n))


def _ws_pair() -> tuple[ws.WebSocket, ws.WebSocket]:
    """Create a loopback connected (server_ws, client_ws) pair."""
    a, b = socket.socketpair()
    a.settimeout(5.0)
    b.settimeout(5.0)
    return ws.WebSocket(a, client=False), ws.WebSocket(b, client=True)


class _FakeSessionVideoPipeline:
    """Inert offline session-bound fake encoder + prefill pipeline returning exact receipts (#796)."""

    def __init__(
        self,
        session_id: str,
        *,
        frame_id_prefix: str = "mco_frame",
        fail_encode: bool = False,
        fail_prefill: bool = False,
        encode_started: threading.Event | None = None,
        encode_release: threading.Event | None = None,
    ) -> None:
        self.session_id = session_id
        self.frame_id_prefix = frame_id_prefix
        self.fail_encode = fail_encode
        self.fail_prefill = fail_prefill
        self.encode_started = encode_started
        self.encode_release = encode_release
        self.encode_calls: list[dict] = []
        self.prefill_calls: list[dict] = []
        self.reset_calls: list[str] = []
        self.close_calls: list[str] = []
        self._lock = threading.Lock()

    def encode_slices(self, batch_slices: list[ovp.VideoSlice], decision: ovp.FrameScheduleDecision) -> list[dict]:
        if self.encode_started is not None:
            self.encode_started.set()
        if self.encode_release is not None:
            self.encode_release.wait(timeout=3.0)
        with self._lock:
            self.encode_calls.append({
                "session_id": self.session_id,
                "frame_seq": decision.frame_seq,
                "slice_indices": [s.slice_index for s in batch_slices],
                "max_slice_nums": decision.max_slice_nums,
            })
        if self.fail_encode:
            raise RuntimeError("simulated native ViT encode failure")
        return [
            {
                "session_id": self.session_id,
                "slice_id": f"{self.session_id}:f{decision.frame_seq}:s{sl.slice_index}",
                "pixel_sha256": sl.pixel_sha256,
                "width": sl.width,
                "height": sl.height,
            }
            for sl in batch_slices
        ]

    def prefill_chunk(
        self,
        chunk_idx: int,
        chunk_tokens: int,
        embeddings: list,
        decision: ovp.FrameScheduleDecision,
    ) -> dict:
        with self._lock:
            self.prefill_calls.append({
                "session_id": self.session_id,
                "frame_seq": decision.frame_seq,
                "chunk_idx": chunk_idx,
                "chunk_tokens": chunk_tokens,
                "embedding_count": len(embeddings),
            })
        if self.fail_prefill:
            raise RuntimeError("simulated native prefill failure")
        frame_id = f"{self.frame_id_prefix}_{self.session_id}_{decision.frame_seq}"
        image_id = f"img_{self.session_id}_{decision.frame_seq}"
        slice_ids = [
            e["slice_id"] for e in embeddings if isinstance(e, dict) and isinstance(e.get("slice_id"), str)
        ]
        return {
            "session_id": self.session_id,
            "frame_id": frame_id,
            "image_id": image_id,
            "committed_tokens": chunk_tokens,
            "slice_ids": slice_ids,
            "metadata": {"chunk_idx": chunk_idx},
        }

    def on_reset(self, sid: str) -> None:
        with self._lock:
            self.reset_calls.append(sid)

    def on_close(self, sid: str) -> None:
        with self._lock:
            self.close_calls.append(sid)

    def as_callbacks(self) -> ovp.OmniVideoCallbacks:
        return ovp.OmniVideoCallbacks(
            encode_slices=self.encode_slices,
            prefill_chunk=self.prefill_chunk,
            session_id=self.session_id,
            on_reset=self.on_reset,
            on_close=self.on_close,
        )


class _DummyStt:
    """In-memory STT stub for loopback RealtimeSession tests."""

    def __init__(self, on_event):
        self.on_event = on_event
        self.configured: list[dict] = []
        self.closed = False
        self.cancelled = False

    def configure(self, **cfg):
        self.configured.append(dict(cfg))

    def append(self, pcm: bytes):
        pass

    def commit(self):
        pass

    def reset(self, seq: int):
        self.on_event({"type": "reset_ack", "seq": seq})

    def cancel(self):
        self.cancelled = True

    def close(self):
        self.closed = True


class _BlockingTtsCall:
    """TTS call that holds the audio gate open until a test signals release."""

    def __init__(self, pcm: bytes, started: threading.Event, release: threading.Event):
        self._pcm = pcm
        self._started = started
        self._release = release
        self._aborted = threading.Event()

    def iter_chunks(self):
        self._started.set()
        self._release.wait(timeout=3.0)
        if not self._aborted.is_set():
            yield self._pcm

    def read(self) -> bytes:
        return b"".join(self.iter_chunks())

    def abort(self) -> None:
        self._aborted.set()
        self._release.set()


class _FakeShmWorkerEngine:
    """In-process fake EngineWorker supporting optional SR/IS SHM ring or legacy I."""

    def __init__(
        self,
        *,
        shm_ring: bool = True,
        reject_attach: bool = False,
        reject_image: bool = False,
        max_slice_nums: bool = True,
        shm_slots: int = 3,
        shm_max_bytes: int = 4096,
        chunks: tuple[int, ...] = (66, 64, 64),
        worker_acks_shm: bool = False,
        vision_framing: str = "minicpmo5",
    ) -> None:
        self.arch = "qwen35moe"
        self.ctx = 8192
        self.vision = "mmproj-minicpmo55.gguf"
        self.model_path = "MiniCPM-o-5_5-Q4_K_M.gguf"
        self.vision_framing = vision_framing
        self.capabilities: dict[str, str] = {
            "vision": "1",
            "vision_chunks": "1",
            "vision_framing": vision_framing,
            "max_slice_nums": "1" if max_slice_nums else "0",
            "shm_ring": "1" if shm_ring else "0",
            "shm_ring_slots": str(shm_slots),
            "shm_ring_max_bytes": str(shm_max_bytes),
        }
        self.supports_vision = True
        self.supports_max_slice_nums = max_slice_nums
        self.supports_shm_ring = shm_ring
        self._vision_shm_ring = None
        self._vision_shm_ring_failed = False
        self.broken = False
        self.reject_attach = reject_attach
        self.reject_image = reject_image
        self.chunks = chunks
        self.worker_acks_shm = worker_acks_shm
        self.commands: list[str] = []
        self.received_pixels: list[bytes] = []
        self._attached_ring: vshm.VisionShmRing | None = None
        self._next_row = 100000

    def _write_all(self, data: bytes) -> None:
        line = data.decode("utf-8", errors="replace").strip()
        self.commands.append(line)
        if line.startswith("SR_CLOSE"):
            if self._attached_ring is not None:
                self._attached_ring.close()
                self._attached_ring = None

    def exchange(self, cmd_bytes: bytes) -> bytes:
        line = cmd_bytes.decode("utf-8", errors="replace").strip()
        self.commands.append(line)
        parts = line.split()
        op = parts[0]
        if op == "SR":
            if self.reject_attach:
                return b"@@ERR shm attach refused\n"
            ring_name, slots_s, payload_s = parts[1], int(parts[2]), int(parts[3])
            self._attached_ring = vshm.VisionShmRing.attach(
                ring_name,
                expected_slot_count=slots_s,
                expected_slot_payload_bytes=payload_s,
            )
            return f"@@SHM_OK {ring_name} {slots_s} {payload_s}\n".encode("ascii")
        if op == "IS":
            key, slot_idx, seq, w, h, blen = map(int, parts[1:7])
            assert self._attached_ring is not None
            lease = self._attached_ring.acquire_next(expected_seq=seq, copy=True)
            assert lease.slot_index == slot_idx
            assert lease.width == w and lease.height == h and lease.byte_len == blen
            self.received_pixels.append(lease.to_bytes())
            if self.reject_image:
                return b"@@ERR simulated vision decode failure\n"
            if self.worker_acks_shm:
                self._attached_ring.ack(seq)
            rows = sum(self.chunks)
            first = self._next_row
            self._next_row += rows
            chunks_str = ",".join(str(c) for c in self.chunks)
            return f"@@IMG {key} {rows} {first} 0.012 chunks={chunks_str}\n".encode("ascii")
        if op == "I":
            key, w, h, path = int(parts[1]), int(parts[2]), int(parts[3]), parts[4]
            raw = Path(path).read_bytes()
            assert len(raw) == w * h * 3
            self.received_pixels.append(raw)
            if self.reject_image:
                return b"@@ERR simulated legacy I failure\n"
            rows = sum(self.chunks)
            first = self._next_row
            self._next_row += rows
            chunks_str = ",".join(str(c) for c in self.chunks)
            return f"@@IMG {key} {rows} {first} 0.018 chunks={chunks_str}\n".encode("ascii")
        raise AssertionError(f"Unexpected wire command: {line}")

    def close_attached(self) -> None:
        if self._attached_ring is not None:
            self._attached_ring.close()
            self._attached_ring = None


# ---------------------------------------------------------------------------
# 1. Bounded SHM Raw-RGB Ring & Lazy FfmpegRawVideoReader Tests
# ---------------------------------------------------------------------------

class VisionShmRingTests(unittest.TestCase):
    def test_wraparound_monotonic_seq_ack_and_ownership(self) -> None:
        with vshm.VisionShmRing.create(slot_count=3, slot_payload_bytes=512) as prod:
            self.assertLessEqual(len(prod.name), vshm.SHM_RING_MAX_NAME_LEN)
            with vshm.VisionShmRing.attach(
                prod.name, expected_slot_count=3, expected_slot_payload_bytes=512
            ) as cons:
                for i in range(1, 11):
                    rgb = _make_rgb(8, 8, seed=i)
                    lease = prod.publish(
                        rgb, 8, 8, frame_key=100 + i, timestamp_us=i * 33_333, max_slice_nums=9
                    )
                    self.assertEqual(lease.seq, i)
                    self.assertEqual(lease.slot_index, (i - 1) % 3)
                    self.assertEqual(prod.slot_meta(lease.slot_index).owner, vshm.SLOT_READY)

                    got = cons.acquire_next(expected_seq=i, copy=True)
                    self.assertEqual(got.seq, i)
                    self.assertEqual(got.frame_key, 100 + i)
                    self.assertEqual(got.timestamp_us, i * 33_333)
                    self.assertEqual(got.to_bytes(), rgb)
                    self.assertEqual(cons.slot_meta(got.slot_index).owner, vshm.SLOT_READING)

                    cons.ack(i)
                    self.assertEqual(cons.slot_meta(got.slot_index).owner, vshm.SLOT_ACKED)
                    self.assertEqual(prod.ack_seq, i)

                self.assertEqual(prod.published_count, 10)
                self.assertEqual(prod.wraparound_count, 7)
                self.assertEqual(prod.in_flight_count, 0)

    def test_ring_full_backpressure_and_seq_ack_strictness(self) -> None:
        with vshm.VisionShmRing.create(slot_count=2, slot_payload_bytes=256) as prod:
            with vshm.VisionShmRing.attach(prod.name) as cons:
                rgb1 = _make_rgb(4, 4, seed=1)
                rgb2 = _make_rgb(4, 4, seed=2)
                l1 = prod.publish(rgb1, 4, 4)
                l2 = prod.publish(rgb2, 4, 4)
                self.assertEqual((l1.seq, l2.seq), (1, 2))
                self.assertEqual(prod.in_flight_count, 2)

                # Third publish while 2 slots in-flight MUST fail closed with ShmRingFullError.
                with self.assertRaises(vshm.ShmRingFullError):
                    prod.publish(_make_rgb(4, 4, seed=3), 4, 4)

                # Out-of-order / future / zero / bool ACKs MUST fail closed.
                for bad_seq in (0, -1, 2, 3, True):
                    with self.assertRaises(vshm.ShmRingProtocolError):
                        cons.ack(bad_seq)

                # Acquire and ACK seq 1; duplicate/stale ACK 1 must then fail closed.
                got1 = cons.acquire_next(expected_seq=1, copy=False)
                self.assertEqual(got1.to_bytes(), rgb1)
                cons.ack(1)
                with self.assertRaises(vshm.ShmRingProtocolError):
                    cons.ack(1)

                # Now wraparound into slot 0 succeeds for seq 3 without clobbering seq 2!
                l3 = prod.publish(_make_rgb(4, 4, seed=3), 4, 4)
                self.assertEqual((l3.seq, l3.slot_index), (3, 0))
                got2 = cons.acquire_next(expected_seq=2, copy=True)
                self.assertEqual(got2.to_bytes(), rgb2)
                cons.ack(2)
                got3 = cons.acquire_next(expected_seq=3, copy=True)
                self.assertEqual(got3.to_bytes(), _make_rgb(4, 4, seed=3))
                cons.ack(3)

    def test_malformed_and_oversized_frames_rejected_and_teardown_clean(self) -> None:
        with vshm.VisionShmRing.create(slot_count=2, slot_payload_bytes=64) as ring:
            # Oversized payload (> 64 bytes)
            with self.assertRaises(vshm.ShmRingValidationError):
                ring.publish(_make_rgb(6, 6), 6, 6)
            # Byte length mismatch
            with self.assertRaises(vshm.ShmRingValidationError):
                ring.publish(b"\x00" * 10, 2, 2)
            # Bad dimensions (zero, negative, bool, > MAX_FRAME_DIM)
            for w, h, buf in (
                (0, 2, b""),
                (2, -1, b""),
                (True, 2, b"\x00" * 6),
                (vshm.MAX_FRAME_DIM + 1, 1, b""),
            ):
                with self.assertRaises(vshm.ShmRingValidationError):
                    ring.publish(buf, w, h)
            # Bad max_slice_nums
            for bad_ms in (0, 10, -1, False):
                with self.assertRaises(vshm.ShmRingValidationError):
                    ring.publish(_make_rgb(2, 2), 2, 2, max_slice_nums=bad_ms)
            self.assertEqual(ring.write_seq, 0)
            self.assertGreater(ring.rejected_count, 0)

        # After context-exit close, further ops raise ShmRingClosedError and close() is idempotent.
        self.assertTrue(ring.is_closed)
        ring.close()
        with self.assertRaises(vshm.ShmRingClosedError):
            ring.publish(_make_rgb(2, 2), 2, 2)

    def test_lazy_ffmpeg_raw_video_reader_zero_subprocess_and_stream_framing(self) -> None:
        popen_called = False

        def fail_popen(*_a, **_kw):
            nonlocal popen_called
            popen_called = True
            raise AssertionError("ffmpeg must never be spawned during lazy init or stream mode")

        # 1) Strictly lazy construction spawns ZERO subprocesses.
        reader_lazy = vshm.FfmpegRawVideoReader(
            "camera.mp4",
            width=16,
            height=8,
            fps=30.0,
            max_frames=5,
            popen_factory=fail_popen,
        )
        self.assertFalse(reader_lazy.started)
        self.assertFalse(popen_called)
        cmd = reader_lazy.build_command()
        self.assertEqual(cmd[0], "ffmpeg")
        self.assertIn("scale=16:8", cmd)
        self.assertIn("rawvideo", cmd)
        self.assertIn("rgb24", cmd)
        self.assertEqual(cmd[-1], "pipe:1")
        reader_lazy.close()
        self.assertFalse(popen_called)

        # 2) Continuous single-decode raw RGB24 reading from offline stream -> SHM ring.
        f0, f1, f2 = _make_rgb(4, 3, 1), _make_rgb(4, 3, 2), _make_rgb(4, 3, 3)
        raw_stream = io.BytesIO(f0 + f1 + f2)
        with vshm.FfmpegRawVideoReader("synthetic.raw", width=4, height=3, fps=25.0, stream=raw_stream) as r:
            frames = list(r.iter_frames())
        self.assertEqual(len(frames), 3)
        self.assertEqual([f.pixels for f in frames], [f0, f1, f2])
        self.assertEqual([f.frame_index for f in frames], [0, 1, 2])
        self.assertEqual([f.timestamp_us for f in frames], [0, 40_000, 80_000])

        # 3) Truncated trailing frame fails closed unless allow_truncated_tail=True.
        bad_stream = io.BytesIO(f0 + f1[:-3])
        with vshm.FfmpegRawVideoReader("trunc.raw", width=4, height=3, stream=bad_stream) as r:
            self.assertEqual(r.read_frame().pixels, f0)
            with self.assertRaises(vshm.ShmRingValidationError):
                r.read_frame()

        ok_trunc = io.BytesIO(f0 + f1[:-3])
        with vshm.FfmpegRawVideoReader(
            "trunc_ok.raw", width=4, height=3, stream=ok_trunc, allow_truncated_tail=True
        ) as r:
            self.assertEqual(len(list(r.iter_frames())), 1)

    def test_universal_server_shm_negotiation_and_legacy_fallback(self) -> None:
        # Case A: worker advertises shm_ring=1 -> negotiates SR, sends IS, never writes legacy I.
        eng_shm = _FakeShmWorkerEngine(shm_ring=True, shm_slots=2, shm_max_bytes=1024, worker_acks_shm=True)
        rgb = _make_rgb(8, 8, seed=7)
        try:
            with mock.patch.object(us, "_exchange_line", side_effect=lambda e, b: e.exchange(b)):
                pic1 = us._register_image(eng_shm, (8, 8, rgb))
                pic2 = us._register_image(eng_shm, (8, 8, _make_rgb(8, 8, seed=9)), max_slice_nums=1)
            self.assertEqual(pic1.chunks, (66, 64, 64))
            self.assertEqual(pic2.max_slice_nums, 1)
            self.assertTrue(eng_shm.commands[0].startswith("SR "))
            self.assertTrue(eng_shm.commands[1].startswith("IS "))
            self.assertTrue(eng_shm.commands[2].startswith("IS "))
            self.assertIn("max_slices=1", eng_shm.commands[2])
            self.assertFalse(any(c.startswith("I ") for c in eng_shm.commands))
            self.assertEqual(eng_shm.received_pixels[0], rgb)

            # Frame larger than ring slot_payload_bytes seamlessly falls back to legacy I!
            big_rgb = _make_rgb(32, 32, seed=11)  # 3072 > 1024
            with mock.patch.object(us, "_exchange_line", side_effect=lambda e, b: e.exchange(b)):
                pic3 = us._register_image(eng_shm, (32, 32, big_rgb))
            self.assertEqual(len(pic3), sum(eng_shm.chunks))
            self.assertTrue(eng_shm.commands[-1].startswith("I "))
        finally:
            eng_shm.close_attached()
            us._close_worker_shm_ring(eng_shm, send_close=True)
            self.assertIsNone(eng_shm._vision_shm_ring)

        # Case B: worker rejects SR with @@ERR -> closes SHM, falls back seamlessly to legacy I.
        eng_rej = _FakeShmWorkerEngine(shm_ring=True, reject_attach=True)
        try:
            with mock.patch.object(us, "_exchange_line", side_effect=lambda e, b: e.exchange(b)):
                pic = us._register_image(eng_rej, (8, 8, rgb))
            self.assertEqual(len(pic), sum(eng_rej.chunks))
            self.assertTrue(eng_rej.commands[0].startswith("SR "))
            self.assertTrue(eng_rej.commands[1].startswith("I "))
            self.assertTrue(eng_rej._vision_shm_ring_failed)
            self.assertIsNone(eng_rej._vision_shm_ring)
        finally:
            eng_rej.close_attached()
            us._close_worker_shm_ring(eng_rej, send_close=False)

        # Case C: worker does NOT advertise shm_ring=1 -> legacy I only, zero SharedMemory created.
        eng_leg = _FakeShmWorkerEngine(shm_ring=False)
        with mock.patch.object(vshm.VisionShmRing, "create", side_effect=AssertionError("SHM must not be created")):
            with mock.patch.object(us, "_exchange_line", side_effect=lambda e, b: e.exchange(b)):
                pic = us._register_image(eng_leg, (8, 8, rgb))
        self.assertEqual(len(pic), sum(eng_leg.chunks))
        self.assertEqual(len(eng_leg.commands), 1)
        self.assertTrue(eng_leg.commands[0].startswith("I "))

        # Case D: worker returns @@ERR on IS -> aborts in-flight slot so ring stays healthy.
        eng_err = _FakeShmWorkerEngine(shm_ring=True, reject_image=True)
        try:
            with mock.patch.object(us, "_exchange_line", side_effect=lambda e, b: e.exchange(b)):
                with self.assertRaises(us.ChatRequestError):
                    us._register_image(eng_err, (8, 8, rgb))
            self.assertIsNotNone(eng_err._vision_shm_ring)
            self.assertEqual(eng_err._vision_shm_ring.in_flight_count, 0)
            self.assertEqual(eng_err._vision_shm_ring.aborted_count, 1)
        finally:
            eng_err.close_attached()
            us._close_worker_shm_ring(eng_err, send_close=False)


# ---------------------------------------------------------------------------
# 2. Exact Lossless Temporal Slice Cache, Policies, #790 Scope Honesty
# ---------------------------------------------------------------------------

class OmniVisionPolicyAndCacheTests(unittest.TestCase):
    def test_default_policy_is_full_detail_lossless(self) -> None:
        cfg = ovp.OmniVideoPolicyConfig()
        self.assertEqual(cfg.policy, ovp.POLICY_FULL)
        self.assertEqual(cfg.default_max_slice_nums, 9)
        self.assertEqual(cfg.default_scope_label, ovp.SCOPE_FRESH_FULL_DETAIL)

        # Unwired session fails closed on process_frame() — no synthetic SHA-256 placeholder fallback (#796).
        unwired = ovp.OmniVideoStreamSession("ws_sess_unwired")
        try:
            unwired.append_frame(12, 12, _make_rgb(12, 12, 1), timestamp_ms=50)
            frame_u = unwired.drain_next_frame(timeout_s=0.1)
            with self.assertRaises(ovp.OmniVideoError) as ctx:
                unwired.process_frame(frame_u)
            self.assertEqual(ctx.exception.code, "video_pipeline_unwired")
            self.assertEqual(unwired.committed_frames, ())
        finally:
            unwired.close()

        pipe = _FakeSessionVideoPipeline("ws_sess_default")
        sess = ovp.OmniVideoStreamSession("ws_sess_default", callbacks=pipe.as_callbacks())
        try:
            receipt = sess.append_frame(12, 12, _make_rgb(12, 12, 1), timestamp_ms=100)
            self.assertEqual(receipt.status, ovp.STAGE_QUEUED)
            self.assertEqual(receipt.pipeline_stages, (ovp.STAGE_POLICY_DECISION, ovp.STAGE_QUEUED))
            self.assertEqual(receipt.decision.policy, ovp.POLICY_FULL)
            self.assertEqual(receipt.decision.max_slice_nums, 9)
            self.assertEqual(receipt.decision.estimated_visual_tokens, 578)
            self.assertTrue(receipt.decision.is_fresh_full_detail)
            self.assertEqual(receipt.decision.scope_label, ovp.SCOPE_FRESH_FULL_DETAIL)
            frame = sess.drain_next_frame(timeout_s=0.1)
            processed = sess.process_frame(frame)
            ovp.validate_no_scope_conflation([processed])
            self.assertTrue(processed.committed)
            self.assertEqual(processed.status, ovp.STAGE_COMMITTED)
            self.assertEqual(
                processed.pipeline_stages,
                (
                    ovp.STAGE_POLICY_DECISION,
                    ovp.STAGE_QUEUED,
                    ovp.STAGE_ENCODED,
                    ovp.STAGE_PREFILLED,
                    ovp.STAGE_COMMITTED,
                ),
            )
            self.assertTrue(processed.decision.is_fresh_full_detail)
            self.assertEqual(processed.cached_slices, 0)
            self.assertEqual(processed.committed_tokens, 578)
            self.assertIsNotNone(processed.commit_receipt)
        finally:
            sess.close()

    def test_exact_slice_cache_hit_and_miss_across_all_key_dimensions(self) -> None:
        cache = ovp.ExactTemporalSliceCache(max_bytes=1024 * 1024, max_entries=64, bound_session_id="ws_s1")
        rgb_a = _make_rgb(8, 8, seed=1)
        rgb_b = _make_rgb(8, 8, seed=2)

        base_key = ovp.SliceCacheKey.from_slice_rgb(
            session_id="ws_s1",
            rgb_bytes=rgb_a,
            width=8,
            height=8,
            slice_index=0,
            grid_cols=2,
            grid_rows=2,
            model_weights_sha256="model_sha_v1",
            vision_weights_sha256="vision_sha_v1",
            precision_mode="kv=f16:mode=balanced:dtype=fp16",
            max_slice_nums=9,
        )
        self.assertTrue(cache.put(base_key, b"encoded_tile_0", byte_size=128))
        # Exact match -> HIT
        self.assertEqual(cache.lookup(base_key), b"encoded_tile_0")
        self.assertEqual(cache.hits, 1)

        # Any single change in pixels, geometry, model weights, vision weights, or precision -> MISS!
        mutated_keys = [
            # 1) pixel change
            ovp.SliceCacheKey.from_slice_rgb(
                session_id="ws_s1", rgb_bytes=rgb_b, width=8, height=8, slice_index=0,
                grid_cols=2, grid_rows=2, model_weights_sha256="model_sha_v1",
                vision_weights_sha256="vision_sha_v1", precision_mode="kv=f16:mode=balanced:dtype=fp16",
                max_slice_nums=9,
            ),
            # 2) geometry change (width/height)
            ovp.SliceCacheKey.from_slice_rgb(
                session_id="ws_s1", rgb_bytes=rgb_a, width=16, height=4, slice_index=0,
                grid_cols=2, grid_rows=2, model_weights_sha256="model_sha_v1",
                vision_weights_sha256="vision_sha_v1", precision_mode="kv=f16:mode=balanced:dtype=fp16",
                max_slice_nums=9,
            ),
            # 3) grid geometry change
            ovp.SliceCacheKey.from_slice_rgb(
                session_id="ws_s1", rgb_bytes=rgb_a, width=8, height=8, slice_index=0,
                grid_cols=3, grid_rows=2, model_weights_sha256="model_sha_v1",
                vision_weights_sha256="vision_sha_v1", precision_mode="kv=f16:mode=balanced:dtype=fp16",
                max_slice_nums=9,
            ),
            # 4) model weights SHA-256 change
            ovp.SliceCacheKey.from_slice_rgb(
                session_id="ws_s1", rgb_bytes=rgb_a, width=8, height=8, slice_index=0,
                grid_cols=2, grid_rows=2, model_weights_sha256="model_sha_v2",
                vision_weights_sha256="vision_sha_v1", precision_mode="kv=f16:mode=balanced:dtype=fp16",
                max_slice_nums=9,
            ),
            # 5) vision weights SHA-256 change
            ovp.SliceCacheKey.from_slice_rgb(
                session_id="ws_s1", rgb_bytes=rgb_a, width=8, height=8, slice_index=0,
                grid_cols=2, grid_rows=2, model_weights_sha256="model_sha_v1",
                vision_weights_sha256="vision_sha_v2", precision_mode="kv=f16:mode=balanced:dtype=fp16",
                max_slice_nums=9,
            ),
            # 6) precision/mode change
            ovp.SliceCacheKey.from_slice_rgb(
                session_id="ws_s1", rgb_bytes=rgb_a, width=8, height=8, slice_index=0,
                grid_cols=2, grid_rows=2, model_weights_sha256="model_sha_v1",
                vision_weights_sha256="vision_sha_v1", precision_mode="kv=q8_0:mode=speed:dtype=fp16",
                max_slice_nums=9,
            ),
        ]
        for key in mutated_keys:
            self.assertIsNone(cache.lookup(key))
        self.assertEqual(cache.misses, len(mutated_keys))

    def test_exact_slice_cache_bounded_lru_and_stateless_http_isolation(self) -> None:
        # Strict byte + entry caps over 60 long-session frames -> zero unbounded growth.
        cache = ovp.ExactTemporalSliceCache(max_bytes=300, max_entries=3, bound_session_id="ws_long")
        keys = []
        for idx in range(60):
            k = ovp.SliceCacheKey.from_slice_rgb(
                session_id="ws_long",
                rgb_bytes=_make_rgb(4, 4, seed=idx),
                width=4,
                height=4,
                slice_index=0,
                grid_cols=1,
                grid_rows=1,
                model_weights_sha256="m1",
                vision_weights_sha256="v1",
                precision_mode="kv=f16",
                max_slice_nums=9,
            )
            keys.append(k)
            self.assertTrue(cache.put(k, f"v{idx}".encode(), byte_size=100))
            self.assertLessEqual(cache.entry_count, 3)
            self.assertLessEqual(cache.current_bytes, 300)

        self.assertEqual(cache.peak_entries, 3)
        self.assertEqual(cache.peak_bytes, 300)
        self.assertEqual(cache.evictions, 57)

        # Touch oldest of the remaining 3 (keys[57]) so keys[58] becomes LRU and gets evicted next.
        self.assertEqual(cache.lookup(keys[57]), b"v57")
        k_extra = ovp.SliceCacheKey.from_slice_rgb(
            session_id="ws_long", rgb_bytes=_make_rgb(4, 4, seed=200), width=4, height=4,
            slice_index=0, grid_cols=1, grid_rows=1, model_weights_sha256="m1",
            vision_weights_sha256="v1", precision_mode="kv=f16", max_slice_nums=9,
        )
        self.assertTrue(cache.put(k_extra, b"v200", byte_size=100))
        self.assertEqual(cache.lookup(keys[57]), b"v57")
        self.assertIsNone(cache.lookup(keys[58]))

        # Single oversize entry is rejected WITHOUT evicting valid cached entries.
        before_entries = cache.entry_count
        self.assertFalse(cache.put(keys[0], b"huge", byte_size=301))
        self.assertEqual(cache.oversize_rejections, 1)
        self.assertEqual(cache.entry_count, before_entries)

        # Stateless single-image HTTP isolation: MUST raise StatelessHttpCacheIsolationError.
        with self.assertRaises(ovp.StatelessHttpCacheIsolationError):
            cache.lookup(keys[57], is_stateless_http=True)
        with self.assertRaises(ovp.StatelessHttpCacheIsolationError):
            cache.put(keys[57], b"x", byte_size=10, is_stateless_http=True)
        for bad_sid in ("", "   ", "http_stateless_req1", "ws_other_session"):
            bad_k = ovp.SliceCacheKey.from_slice_rgb(
                session_id=bad_sid, rgb_bytes=_make_rgb(4, 4, seed=1), width=4, height=4,
                slice_index=0, grid_cols=1, grid_rows=1, model_weights_sha256="m1",
                vision_weights_sha256="v1", precision_mode="kv=f16", max_slice_nums=9,
            )
            with self.assertRaises(ovp.StatelessHttpCacheIsolationError):
                cache.lookup(bad_k)

        http_ctx = ovp.SliceCacheContext.for_stateless_http()
        self.assertFalse(http_ctx.cache_enabled)
        self.assertIsNone(http_ctx.cache)
        with self.assertRaises(ovp.StatelessHttpCacheIsolationError):
            http_ctx.lookup(keys[57])
        with self.assertRaises(ovp.StatelessHttpCacheIsolationError):
            http_ctx.put(keys[57], b"x")

    def test_exact_slice_cache_session_end_to_end_honest_scope(self) -> None:
        cfg = ovp.OmniVideoPolicyConfig(
            policy=ovp.POLICY_EXACT_SLICE_CACHE,
            model_weights_sha256="thinker_sha_a",
            vision_weights_sha256="vit_sha_a",
            precision_mode="kv=f16:mode=balanced",
            cache_max_bytes=512 * 1024,
            cache_max_entries=128,
        )
        pipe = _FakeSessionVideoPipeline("ws_screen_share")
        sess = ovp.OmniVideoStreamSession("ws_screen_share", cfg, callbacks=pipe.as_callbacks())
        try:
            # Frame 1: cold miss on all slices -> exact_slice_cache_lossless_cold
            rgb1 = _make_rgb(12, 12, seed=42)
            sess.append_frame(12, 12, rgb1, timestamp_ms=100)
            p1 = sess.process_frame(sess.drain_next_frame(timeout_s=0.1))
            self.assertTrue(p1.committed)
            self.assertEqual(p1.cached_slices, 0)
            self.assertEqual(p1.encoded_slices, p1.total_slices)
            self.assertEqual(p1.decision.scope_label, ovp.SCOPE_EXACT_SLICE_CACHE_COLD)
            self.assertFalse(p1.decision.is_fresh_full_detail)
            encode_calls_after_f1 = len(pipe.encode_calls)
            self.assertGreater(encode_calls_after_f1, 0)

            # Frame 2: identical screen frame -> 100% cache hit (0 new encoder calls, prefill still commits!)
            sess.append_frame(12, 12, rgb1, timestamp_ms=200)
            p2 = sess.process_frame(sess.drain_next_frame(timeout_s=0.1))
            self.assertTrue(p2.committed)
            self.assertEqual(p2.cached_slices, p2.total_slices)
            self.assertEqual(p2.encoded_slices, 0)
            self.assertEqual(len(pipe.encode_calls), encode_calls_after_f1)
            self.assertEqual(p2.decision.scope_label, ovp.SCOPE_EXACT_SLICE_CACHE_LOSSLESS)
            self.assertFalse(p2.decision.is_fresh_full_detail)

            ovp.validate_no_scope_conflation([p1, p2])
        finally:
            sess.close()

    def test_adaptive_keyframes_ondemand_hd_overview_and_790_scope_guard(self) -> None:
        # Overview policy: always ms=1 (66 tok), overview_ms1, never fresh_full_detail.
        pipe_ov = _FakeSessionVideoPipeline("ws_ov")
        sess_ov = ovp.OmniVideoStreamSession(
            "ws_ov", ovp.OmniVideoPolicyConfig(policy=ovp.POLICY_OVERVIEW), callbacks=pipe_ov.as_callbacks()
        )
        try:
            sess_ov.append_frame(12, 12, _make_rgb(12, 12, 1), timestamp_ms=10)
            p_ov = sess_ov.process_frame(sess_ov.drain_next_frame(timeout_s=0.1))
            self.assertTrue(p_ov.committed)
            self.assertEqual(p_ov.decision.max_slice_nums, 1)
            self.assertEqual(p_ov.decision.estimated_visual_tokens, 66)
            self.assertEqual(p_ov.decision.scope_label, ovp.SCOPE_OVERVIEW_MS1)
            self.assertFalse(p_ov.decision.is_fresh_full_detail)
            ovp.validate_no_scope_conflation([p_ov])
        finally:
            sess_ov.close()

        # Adaptive policy: overview frames + periodic keyframes (every 3 frames) + on-demand HD.
        pipe_ad = _FakeSessionVideoPipeline("ws_ad")
        sess_ad = ovp.OmniVideoStreamSession(
            "ws_ad",
            ovp.OmniVideoPolicyConfig(
                policy=ovp.POLICY_ADAPTIVE,
                keyframe_interval_frames=3,
                max_pending_frames=8,
            ),
            callbacks=pipe_ad.as_callbacks(),
        )
        try:
            decisions = []
            # Frames 1, 2 -> overview; Frame 3 -> periodic keyframe
            for idx in (1, 2, 3):
                sess_ad.append_frame(12, 12, _make_rgb(12, 12, idx), timestamp_ms=idx * 100)
                decisions.append(sess_ad.process_frame(sess_ad.drain_next_frame(timeout_s=0.1)).decision)
            # Trigger on-demand HD for frame 4!
            hd_ack = sess_ad.request_hd(reason="user_read_small_text")
            self.assertTrue(hd_ack["applied_on_next_frame"])
            sess_ad.append_frame(12, 12, _make_rgb(12, 12, 4), timestamp_ms=400)
            decisions.append(sess_ad.process_frame(sess_ad.drain_next_frame(timeout_s=0.1)).decision)
            # Frame 5 -> back to overview
            sess_ad.append_frame(12, 12, _make_rgb(12, 12, 5), timestamp_ms=500)
            decisions.append(sess_ad.process_frame(sess_ad.drain_next_frame(timeout_s=0.1)).decision)

            self.assertEqual(
                [d.scope_label for d in decisions],
                [
                    ovp.SCOPE_ADAPTIVE_OVERVIEW_MS1,
                    ovp.SCOPE_ADAPTIVE_OVERVIEW_MS1,
                    ovp.SCOPE_ADAPTIVE_KEYFRAME_MS9,
                    ovp.SCOPE_ADAPTIVE_ONDEMAND_HD_MS9,
                    ovp.SCOPE_ADAPTIVE_OVERVIEW_MS1,
                ],
            )
            self.assertEqual([d.max_slice_nums for d in decisions], [1, 1, 9, 9, 1])
            self.assertEqual(decisions[3].hd_reason, "user_read_small_text")
            self.assertTrue(all(not d.is_fresh_full_detail for d in decisions))
            ovp.validate_no_scope_conflation(decisions)

            # Conflated decision claiming is_fresh_full_detail=True on adaptive/overview/cached MUST fail!
            for bad in (
                ovp.FrameScheduleDecision(
                    frame_seq=1, timestamp_ms=10, policy=ovp.POLICY_ADAPTIVE, max_slice_nums=9,
                    estimated_visual_tokens=578, scope_label=ovp.SCOPE_FRESH_FULL_DETAIL,
                    session_scope=ovp.POLICY_ADAPTIVE, fidelity_class="adaptive_hd",
                    is_fresh_full_detail=True, is_hd_frame=True,
                ),
                ovp.FrameScheduleDecision(
                    frame_seq=2, timestamp_ms=20, policy=ovp.POLICY_FULL, max_slice_nums=1,
                    estimated_visual_tokens=66, scope_label=ovp.SCOPE_FRESH_FULL_DETAIL,
                    session_scope=ovp.POLICY_FULL, fidelity_class="lossless_full",
                    is_fresh_full_detail=True, is_hd_frame=False,
                ),
                ovp.FrameScheduleDecision(
                    frame_seq=3, timestamp_ms=30, policy=ovp.POLICY_FULL, max_slice_nums=9,
                    estimated_visual_tokens=578, scope_label=ovp.SCOPE_FRESH_FULL_DETAIL,
                    session_scope=ovp.POLICY_FULL, fidelity_class="lossless_full",
                    is_fresh_full_detail=True, is_hd_frame=True, cached_slices=2, total_slices=9,
                ),
            ):
                with self.assertRaises(ValueError):
                    ovp.validate_no_scope_conflation([bad])
        finally:
            sess_ad.close()


# ---------------------------------------------------------------------------
# 3. WebSocket Omni Streaming Session, Backpressure, Audio/TTS Yielding
# ---------------------------------------------------------------------------

class OmniVideoWebSocketAndYieldTests(unittest.TestCase):
    def test_supports_omni_video_helper_for_minicpmo55_vs_audio_only(self) -> None:
        # #796: MiniCPM-o 5.5 worker WITHOUT wired native callbacks MUST fail closed (False).
        mco_eng = _FakeShmWorkerEngine(shm_ring=False, vision_framing="minicpmo5")
        mco_eng.capabilities["omni_video"] = "1"
        self.assertFalse(us.supports_omni_video(mco_eng))

        # Only when real session-bound encoder + prefill callbacks are wired may it report True.
        factory = lambda sid: _FakeSessionVideoPipeline(sid).as_callbacks()
        self.assertTrue(us.supports_omni_video(mco_eng, video_pipeline_factory=factory))

        # Attaching ONLY one callback (encoder without prefill) still fails closed.
        mco_partial = _FakeShmWorkerEngine(shm_ring=False, vision_framing="minicpmo5")
        mco_partial.omni_video_encode_slices = lambda slices, dec: [{"slice_id": "s0"}] * len(slices)
        self.assertFalse(us.supports_omni_video(mco_partial))

        # Attaching BOTH encoder and prefill callbacks on the worker enables it honestly.
        mco_partial.omni_video_prefill_chunk = lambda idx, tok, emb, dec: {
            "frame_id": "f1", "committed_tokens": tok
        }
        self.assertTrue(us.supports_omni_video(mco_partial))

        # MiniCPM-o without vision projector enabled -> False even if a factory is passed.
        mco_novis = _FakeShmWorkerEngine(shm_ring=False, vision_framing="minicpmo5")
        mco_novis.capabilities["vision"] = "0"
        mco_novis.vision = ""
        self.assertFalse(us.supports_omni_video(mco_novis, video_pipeline_factory=factory))

        # Standard text/audio Qwen3 worker without vision -> False even if a factory is passed.
        qwen_audio = types.SimpleNamespace(
            arch="qwen3", model_path="Qwen3-4B-Q8_0.gguf", vision="", vision_framing="", capabilities={"vision": "0"}
        )
        self.assertFalse(us.supports_omni_video(qwen_audio, video_pipeline_factory=factory))

    def test_ordered_append_backpressure_hd_propagation_and_audio_yield(self) -> None:
        gate = ovp.AudioPriorityGate()
        cfg = ovp.OmniVideoPolicyConfig(
            policy=ovp.POLICY_ADAPTIVE,
            keyframe_interval_frames=20,
            max_pending_frames=2,
            vit_batch_size=2,
            prefill_chunk_tokens=128,
            audio_yield_timeout_s=0.02,
        )
        pipe = _FakeSessionVideoPipeline("ws_bp")
        sess = ovp.OmniVideoStreamSession("ws_bp", cfg, audio_gate=gate, callbacks=pipe.as_callbacks())
        try:
            # Non-monotonic timestamp fails closed
            sess.append_frame(12, 12, _make_rgb(12, 12, 1), timestamp_ms=100, force_hd=True, hd_reason="pin_hd")
            with self.assertRaises(ovp.OmniVideoError) as ctx:
                sess.append_frame(12, 12, _make_rgb(12, 12, 2), timestamp_ms=100)
            self.assertEqual(ctx.exception.code, "non_monotonic_timestamp")
            with self.assertRaises(ovp.OmniVideoError):
                sess.append_frame(12, 12, _make_rgb(12, 12, 2), timestamp_ms=50)

            # Frame 2 fills queue (size=2). Frame 3 drops stale Frame 1 AND propagates its force_hd!
            r2 = sess.append_frame(12, 12, _make_rgb(12, 12, 2), timestamp_ms=200)
            self.assertEqual(r2.dropped_stale, 0)
            r3 = sess.append_frame(12, 12, _make_rgb(12, 12, 3), timestamp_ms=300)
            self.assertEqual(r3.dropped_stale, 1)
            self.assertTrue(r3.propagated_hd)
            self.assertEqual(sess.dropped_stale_frames, 1)
            self.assertEqual(sess.pending_frames, 2)

            # Audio busy -> process_frame yields cleanly between ViT batches AND between prefill chunks!
            gate.set_audio_busy(True)
            f_next = sess.drain_next_frame(timeout_s=0.1)
            self.assertEqual(f_next.frame_seq, 2)
            # Drain Frame 3 (which inherited force_hd=True -> 9 slices -> multiple ViT batches + prefill chunks)
            f_hd = sess.drain_next_frame(timeout_s=0.1)
            self.assertEqual(f_hd.frame_seq, 3)
            self.assertTrue(f_hd.force_hd)
            self.assertEqual(f_hd.hd_reason, "pin_hd")

            processed = sess.process_frame(f_hd)
            self.assertFalse(processed.cancelled)
            self.assertEqual(processed.decision.scope_label, ovp.SCOPE_ADAPTIVE_ONDEMAND_HD_MS9)
            self.assertGreater(processed.vit_batches_run, 1)
            self.assertGreater(processed.prefill_chunks_run, 1)
            self.assertGreater(processed.vit_batch_yields, 0)
            self.assertGreater(processed.prefill_chunk_yields, 0)
            self.assertGreater(gate.vit_batch_yields, 0)
            self.assertGreater(gate.prefill_chunk_yields, 0)

            # Cancellation clears pending frames and increments cancel_epoch.
            gate.set_audio_busy(False)
            sess.append_frame(12, 12, _make_rgb(12, 12, 4), timestamp_ms=400)
            cleared = sess.cancel(reason="barge_in")
            self.assertEqual(cleared, 1)
            self.assertEqual(sess.pending_frames, 0)
            self.assertEqual(sess.cancel_epoch, 1)
        finally:
            sess.close()

    def test_realtime_session_ws_video_disabled_vs_enabled_and_tts_yield(self) -> None:
        # 1) supports_video=False -> fail-closed on video config & events, identical audio-only payload.
        srv_off, cli_off = _ws_pair()
        sess_off = rt.RealtimeSession(
            srv_off, stt_factory=_DummyStt, llm=None, tts=None, supports_video=False
        )
        self.assertFalse(sess_off.supports_video())
        t_off = threading.Thread(target=sess_off.run, daemon=True)
        t_off.start()
        try:
            created = json.loads(cli_off.recv(2.0))
            self.assertEqual(created["type"], "session.created")
            self.assertNotIn("video", created["session"])

            cli_off.send(json.dumps({"type": "session.update", "session": {"video": {"policy": "adaptive"}}}))
            err1 = json.loads(cli_off.recv(2.0))
            self.assertEqual(err1["type"], "error")
            self.assertEqual(err1["error"]["code"], "unsupported_value")

            cli_off.send(json.dumps({
                "type": "input_video_buffer.append",
                "width": 4, "height": 4, "timestamp_ms": 100,
                "rgb_base64": base64.b64encode(_make_rgb(4, 4, 1)).decode("ascii"),
            }))
            err2 = json.loads(cli_off.recv(2.0))
            self.assertEqual(err2["type"], "error")
            self.assertEqual(err2["error"]["code"], "unsupported_value")
        finally:
            cli_off.close()
            t_off.join(timeout=3.0)
            self.assertFalse(t_off.is_alive())

        # 2) supports_video=True with wired session-bound callbacks -> ordered WS append, policy switch,
        #    HD trigger, backpressure, TTS yield & explicit committed receipt!
        srv_on, cli_on = _ws_pair()
        tts_started = threading.Event()
        tts_release = threading.Event()
        processed_events: list[dict] = []
        committed_events: list[dict] = []

        class _ScriptedLlm:
            def run_turn(self, messages, *, on_text, on_tx_id, cancel_event, sampling, max_tokens):
                on_tx_id(1, lambda _tid: cancel_event.set())
                on_text("Hello from MiniCPM-o.")
                return "stop"

        class _ScriptedTts:
            def open(self, text, voice, *, speed=None):
                return _BlockingTtsCall(b"\x01\x00" * 480, tts_started, tts_release)

        sess_on = rt.RealtimeSession(
            srv_on,
            stt_factory=_DummyStt,
            llm=_ScriptedLlm(),
            tts=_ScriptedTts(),
            supports_video=True,
            video_pipeline_factory=lambda sid: _FakeSessionVideoPipeline(sid).as_callbacks(),
            video_session_config={
                "policy": "full",
                "max_pending_frames": 2,
                "vit_batch_size": 2,
                "prefill_chunk_tokens": 128,
                "audio_yield_timeout_s": 0.02,
            },
        )
        self.assertTrue(sess_on.supports_video())
        t_on = threading.Thread(target=sess_on.run, daemon=True)
        t_on.start()

        def recv_until(target_types: set[str], max_msgs: int = 40) -> dict:
            for _ in range(max_msgs):
                ev = json.loads(cli_on.recv(3.0))
                if ev["type"] == "input_video_buffer.committed":
                    committed_events.append(ev)
                if ev["type"] == "input_video_buffer.processed":
                    processed_events.append(ev)
                if ev["type"] in target_types:
                    return ev
            raise AssertionError(f"Did not receive any of {target_types}")

        try:
            created = recv_until({"session.created"})
            self.assertEqual(created["session"]["video"]["policy"], "full")
            self.assertEqual(created["session"]["video"]["max_slice_nums"], 9)
            self.assertTrue(created["session"]["video"]["native_callbacks_wired"])

            # Switch to adaptive policy via session.update
            cli_on.send(json.dumps({
                "type": "session.update",
                "session": {"video": {"policy": "adaptive", "keyframe_interval_frames": 5}},
            }))
            updated = recv_until({"session.updated"})
            self.assertEqual(updated["session"]["video"]["policy"], "adaptive")

            # Start an active audio/TTS turn so audio_gate is held busy while video runs!
            cli_on.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
            }))
            recv_until({"conversation.item.created", "conversation.item.added"})
            cli_on.send(json.dumps({"type": "response.create"}))
            self.assertTrue(tts_started.wait(timeout=3.0))

            # Trigger on-demand HD and append a frame while TTS is actively running -> yields cleanly!
            cli_on.send(json.dumps({"type": "input_video_buffer.request_hd", "reason": "ws_zoom"}))
            hd_ev = recv_until({"input_video_buffer.hd_requested"})
            self.assertTrue(hd_ev["pending_hd"])

            cli_on.send(json.dumps({
                "type": "input_video_buffer.append",
                "width": 12,
                "height": 12,
                "timestamp_ms": 1000,
                "rgb_base64": base64.b64encode(_make_rgb(12, 12, 5)).decode("ascii"),
            }))
            app_ev = recv_until({"input_video_buffer.appended"})
            self.assertEqual(app_ev["frame_seq"], 1)
            self.assertEqual(app_ev["status"], ovp.STAGE_QUEUED)
            self.assertEqual(app_ev["pipeline_stages"], [ovp.STAGE_POLICY_DECISION, ovp.STAGE_QUEUED])
            self.assertEqual(app_ev["scope_label"], ovp.SCOPE_ADAPTIVE_ONDEMAND_HD_MS9)

            # Non-monotonic timestamp on WS fails closed with error event (session stays alive)
            cli_on.send(json.dumps({
                "type": "input_video_buffer.append",
                "width": 12,
                "height": 12,
                "timestamp_ms": 999,
                "rgb_base64": base64.b64encode(_make_rgb(12, 12, 6)).decode("ascii"),
            }))
            err_ts = recv_until({"error"})
            self.assertEqual(err_ts["error"]["code"], "non_monotonic_timestamp")

            # Wait for video frame processing while TTS held audio_gate busy, then release TTS.
            if not processed_events:
                recv_until({"input_video_buffer.processed"})
            tts_release.set()
            recv_until({"response.done"})

            self.assertTrue(committed_events)
            self.assertTrue(processed_events)
            last_proc = processed_events[-1]
            self.assertEqual(last_proc["status"], ovp.STAGE_COMMITTED)
            self.assertEqual(
                last_proc["pipeline_stages"],
                [
                    ovp.STAGE_POLICY_DECISION,
                    ovp.STAGE_QUEUED,
                    ovp.STAGE_ENCODED,
                    ovp.STAGE_PREFILLED,
                    ovp.STAGE_COMMITTED,
                ],
            )
            self.assertEqual(last_proc["scope_label"], ovp.SCOPE_ADAPTIVE_ONDEMAND_HD_MS9)
            self.assertGreater(last_proc["vit_batch_yields"] + last_proc["prefill_chunk_yields"], 0)

            # Clear video buffer cleanly
            cli_on.send(json.dumps({"type": "input_video_buffer.clear"}))
            clr_ev = recv_until({"input_video_buffer.cleared"})
            self.assertGreaterEqual(clr_ev["cancel_epoch"], 1)
        finally:
            tts_release.set()
            cli_on.close()
            t_on.join(timeout=3.0)
            self.assertFalse(t_on.is_alive())


# ---------------------------------------------------------------------------
# 3b. Issue #796: Capability Honesty, No-Op Removal, Commit Receipts & Isolation
# ---------------------------------------------------------------------------

class Issue796HonestRealtimeVideoContractTests(unittest.TestCase):
    """Inert offline fixtures proving all 4 Issue #796 invariants."""

    def _make_fake_minicpmo_pool(self) -> tuple[Any, Any]:
        eng = _FakeShmWorkerEngine(shm_ring=False, vision_framing="minicpmo5")
        eng.capabilities["omni_video"] = "1"
        eng.mode = "balanced"
        eng.kv = "f16"
        eng.tp = 1
        eng.mtp = 0
        eng.slots = 1
        eng.mtp_adaptive = False
        eng.mtp_tau = 0.0
        eng.mtp_tau_cum = 0.0
        eng.spec_kind = None
        eng.dflash_spec = False
        eng.draft = ""
        eng.observed_spec_kind = None
        eng.observed_spec_depth = 0
        eng.native_text_chat = ""
        eng.supports_json_schema = False
        eng.supports_prefix_ckpt = False
        eng.recovery_resets = 0
        eng.health = lambda: {"ready": True, "capabilities": dict(eng.capabilities)}

        replica = types.SimpleNamespace(engine=eng, scheduler=None, card=0)
        pool = types.SimpleNamespace(
            primary=replica,
            replicas=(replica,),
            health_summary=lambda: {
                "ready_replicas": 1,
                "replicas": 1,
                "capabilities": dict(eng.capabilities),
                "replica_status": [{"ready": True}],
            },
        )
        return pool, eng

    def _start_health_server(self, pool: Any, *, omni_video_pipeline_factory: Any = None) -> tuple[Any, threading.Thread, str]:
        handler_cls = us.make_http_handler(
            pool=pool,
            tok=None,
            tok_mode="hf",
            model_name="MiniCPM-o-5.5",
            card_groups=["0"],
            default_card=0,
            omni_video_pipeline_factory=omni_video_pipeline_factory,
        )
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        httpd.daemon_threads = False
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        return httpd, thread, f"127.0.0.1:{httpd.server_address[1]}"

    def _get_json(self, hostport: str, path: str) -> tuple[int, dict]:
        host, port_s = hostport.split(":")
        conn = http.client.HTTPConnection(host, int(port_s), timeout=5.0)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, body
        finally:
            conn.close()

    def test_a_no_callbacks_wired_fails_closed_across_health_bridge_and_policy(self) -> None:
        pool, eng = self._make_fake_minicpmo_pool()

        # 1) /health WITHOUT wired native video callbacks: omni_video_streaming=False, HTTP vision=True!
        httpd, th, addr = self._start_health_server(pool, omni_video_pipeline_factory=None)
        try:
            st, body = self._get_json(addr, "/health")
            self.assertEqual(st, 200)
            self.assertFalse(body["omni_video_streaming"])
            self.assertTrue(body["client_capabilities"]["vision"])
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()

        # 2) /health WITH explicit native video callbacks wired: omni_video_streaming=True!
        factory = lambda sid: _FakeSessionVideoPipeline(sid).as_callbacks()
        httpd2, th2, addr2 = self._start_health_server(pool, omni_video_pipeline_factory=factory)
        try:
            st2, body2 = self._get_json(addr2, "/health")
            self.assertEqual(st2, 200)
            self.assertTrue(body2["omni_video_streaming"])
            self.assertTrue(body2["client_capabilities"]["vision"])
        finally:
            httpd2.shutdown()
            th2.join(timeout=3.0)
            httpd2.server_close()

        # 3) RealtimeSession(supports_video=True) WITHOUT real callbacks MUST fail closed:
        #    supports_video() == False, zero video thread, zero processed/committed events!
        srv_ws, cli_ws = _ws_pair()
        sess = rt.RealtimeSession(srv_ws, stt_factory=_DummyStt, llm=None, tts=None, supports_video=True)
        self.assertFalse(sess.supports_video())
        self.assertIsNone(sess.video_session)
        t = threading.Thread(target=sess.run, daemon=True)
        t.start()
        seen_types: list[str] = []
        try:
            created = json.loads(cli_ws.recv(2.0))
            seen_types.append(created["type"])
            self.assertNotIn("video", created["session"])
            cli_ws.send(json.dumps({
                "type": "input_video_buffer.append",
                "width": 6, "height": 6, "timestamp_ms": 100,
                "rgb_base64": base64.b64encode(_make_rgb(6, 6, 1)).decode("ascii"),
            }))
            err = json.loads(cli_ws.recv(2.0))
            seen_types.append(err["type"])
            self.assertEqual(err["type"], "error")
            self.assertEqual(err["error"]["code"], "unsupported_value")
            self.assertNotIn("input_video_buffer.processed", seen_types)
            self.assertNotIn("input_video_buffer.committed", seen_types)
        finally:
            cli_ws.close()
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive())

        # 4) No-op prefill callback returning None MUST fail closed (never treated as committed).
        noop_sess = ovp.OmniVideoStreamSession(
            "ws_noop_check",
            ovp.OmniVideoPolicyConfig(policy=ovp.POLICY_EXACT_SLICE_CACHE),
            encoder_fn=lambda slices, dec: [{"slice_id": f"s{s.slice_index}"} for s in slices],
            prefill_fn=lambda idx, tok, emb, dec: None,
        )
        try:
            noop_sess.append_frame(6, 6, _make_rgb(6, 6, 2), timestamp_ms=100)
            with self.assertRaises(ovp.OmniVideoError) as ctx:
                noop_sess.process_frame(noop_sess.drain_next_frame(timeout_s=0.1))
            self.assertEqual(ctx.exception.code, "video_prefill_noop")
            self.assertEqual(noop_sess.committed_frames, ())
            self.assertEqual(noop_sess.slice_cache.entry_count, 0)
        finally:
            noop_sess.close()

    def test_b_valid_wired_callbacks_exact_receipt_stages_and_turn_context_injection(self) -> None:
        srv_ws, cli_ws = _ws_pair()
        pipelines: dict[str, _FakeSessionVideoPipeline] = {}
        llm_seen_messages: list[list[dict]] = []

        def factory(sid: str) -> ovp.OmniVideoCallbacks:
            p = _FakeSessionVideoPipeline(sid, frame_id_prefix="exact_frame")
            pipelines[sid] = p
            return p.as_callbacks()

        class _CaptureLlm:
            def run_turn(self, messages, *, on_text, on_tx_id, cancel_event, sampling, max_tokens):
                llm_seen_messages.append([dict(m) for m in messages])
                on_tx_id(1, lambda _tid: cancel_event.set())
                on_text("Saw the exact frame.")
                return "stop"

        class _FastTts:
            def open(self, text, voice, *, speed=None):
                class _Call:
                    def read(self):
                        return b"\x02\x00" * 240
                    def abort(self):
                        pass
                return _Call()

        # Single encoder batch (vit_batch_size=9) and single prefill chunk (prefill_chunk_tokens=578)
        # so both callbacks are called ONCE with exact committed_tokens=578!
        sess = rt.RealtimeSession(
            srv_ws,
            stt_factory=_DummyStt,
            llm=_CaptureLlm(),
            tts=_FastTts(),
            supports_video=True,
            video_pipeline_factory=factory,
            video_session_config={
                "policy": "full",
                "vit_batch_size": 9,
                "prefill_chunk_tokens": 578,
            },
        )
        self.assertTrue(sess.supports_video())
        t = threading.Thread(target=sess.run, daemon=True)
        t.start()
        try:
            created = json.loads(cli_ws.recv(3.0))
            sid = created["session"]["id"]
            self.assertIn(sid, pipelines)
            pipe = pipelines[sid]

            cli_ws.send(json.dumps({
                "type": "input_video_buffer.append",
                "width": 6,
                "height": 6,
                "timestamp_ms": 250,
                "rgb_base64": base64.b64encode(_make_rgb(6, 6, 9)).decode("ascii"),
            }))

            app_ev = json.loads(cli_ws.recv(3.0))
            self.assertEqual(app_ev["type"], "input_video_buffer.appended")
            self.assertEqual(app_ev["status"], ovp.STAGE_QUEUED)
            self.assertEqual(app_ev["pipeline_stages"], [ovp.STAGE_POLICY_DECISION, ovp.STAGE_QUEUED])

            comm_ev = json.loads(cli_ws.recv(3.0))
            self.assertEqual(comm_ev["type"], "input_video_buffer.committed")
            expected_fid = f"exact_frame_{sid}_1"
            self.assertEqual(comm_ev["frame_id"], expected_fid)
            self.assertEqual(comm_ev["committed_tokens"], 578)
            self.assertEqual(comm_ev["status"], ovp.STAGE_COMMITTED)
            self.assertEqual(
                comm_ev["pipeline_stages"],
                [
                    ovp.STAGE_POLICY_DECISION,
                    ovp.STAGE_QUEUED,
                    ovp.STAGE_ENCODED,
                    ovp.STAGE_PREFILLED,
                    ovp.STAGE_COMMITTED,
                ],
            )
            proc_ev = json.loads(cli_ws.recv(3.0))
            self.assertEqual(proc_ev["type"], "input_video_buffer.processed")
            self.assertEqual(proc_ev["frame_id"], expected_fid)
            self.assertEqual(proc_ev["committed_tokens"], 578)

            # Callbacks called ONCE each with exact committed tokens!
            self.assertEqual(len(pipe.encode_calls), 1)
            self.assertEqual(len(pipe.prefill_calls), 1)
            self.assertEqual(pipe.prefill_calls[0]["chunk_tokens"], 578)

            # Trigger next LLM turn -> exact frame ID is injected into turn context!
            cli_ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "What is on screen?"}]},
            }))
            json.loads(cli_ws.recv(3.0))
            cli_ws.send(json.dumps({"type": "response.create"}))
            while True:
                ev = json.loads(cli_ws.recv(3.0))
                if ev["type"] == "response.done":
                    self.assertEqual(ev["response"]["status"], "completed")
                    break

            self.assertEqual(len(llm_seen_messages), 1)
            sys_msg = llm_seen_messages[0][0]
            self.assertEqual(sys_msg["role"], "system")
            self.assertIn(expected_fid, sys_msg["content"])
            self.assertEqual(sys_msg["video_frames"][0]["frame_id"], expected_fid)
            self.assertEqual(sys_msg["video_frames"][0]["committed_tokens"], 578)
            self.assertEqual(sys_msg["video_frames"][0]["session_id"], sid)
        finally:
            cli_ws.close()
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive())

    def test_c_failure_cancel_and_reset_emit_zero_commit_and_no_stale_frame_in_turn(self) -> None:
        # Subcase 1 & 2: encoder failure and prefill failure -> ZERO commit/processed events, ZERO stale context!
        for fail_mode in ("encode", "prefill"):
            srv_ws, cli_ws = _ws_pair()
            llm_msgs: list[list[dict]] = []

            def make_fail_factory(mode: str):
                def _factory(sid: str) -> ovp.OmniVideoCallbacks:
                    return _FakeSessionVideoPipeline(
                        sid,
                        frame_id_prefix=f"bad_{mode}",
                        fail_encode=(mode == "encode"),
                        fail_prefill=(mode == "prefill"),
                    ).as_callbacks()
                return _factory

            class _Llm:
                def run_turn(self, messages, *, on_text, on_tx_id, cancel_event, sampling, max_tokens):
                    llm_msgs.append([dict(m) for m in messages])
                    on_tx_id(1, lambda _tid: cancel_event.set())
                    on_text("No stale frame.")
                    return "stop"

            class _Tts:
                def open(self, text, voice, *, speed=None):
                    class _C:
                        def read(self):
                            return b"\x02\x00" * 240
                        def abort(self):
                            pass
                    return _C()

            sess = rt.RealtimeSession(
                srv_ws, stt_factory=_DummyStt, llm=_Llm(), tts=_Tts(),
                supports_video=True,
                video_pipeline_factory=make_fail_factory(fail_mode),
                video_session_config={"policy": "exact_slice_cache"},
            )
            t = threading.Thread(target=sess.run, daemon=True)
            t.start()
            seen_types: list[str] = []
            try:
                json.loads(cli_ws.recv(3.0))  # session.created
                cli_ws.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 6, "height": 6, "timestamp_ms": 100,
                    "rgb_base64": base64.b64encode(_make_rgb(6, 6, 3)).decode("ascii"),
                }))
                while True:
                    ev = json.loads(cli_ws.recv(3.0))
                    seen_types.append(ev["type"])
                    if ev["type"] == "error":
                        break
                self.assertNotIn("input_video_buffer.committed", seen_types)
                self.assertNotIn("input_video_buffer.processed", seen_types)
                self.assertEqual(sess.video_session.committed_frames, ())
                self.assertEqual(sess.video_session.slice_cache.entry_count, 0)

                cli_ws.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]},
                }))
                json.loads(cli_ws.recv(3.0))
                cli_ws.send(json.dumps({"type": "response.create"}))
                while True:
                    ev = json.loads(cli_ws.recv(3.0))
                    seen_types.append(ev["type"])
                    if ev["type"] == "response.done":
                        break
                self.assertNotIn("input_video_buffer.committed", seen_types)
                self.assertNotIn("input_video_buffer.processed", seen_types)
                self.assertEqual(len(llm_msgs), 1)
                self.assertTrue(all("video_frames" not in m and f"bad_{fail_mode}" not in m["content"] for m in llm_msgs[0]))
            finally:
                cli_ws.close()
                t.join(timeout=3.0)
                self.assertFalse(t.is_alive())

        # Subcase 3 & 4: mid-flight cancel + explicit session reset -> zero commit and zero stale frame ID!
        srv_ws, cli_ws = _ws_pair()
        encode_started = threading.Event()
        encode_release = threading.Event()
        llm_msgs_cancel: list[list[dict]] = []
        created_pipe: dict[str, _FakeSessionVideoPipeline] = {}

        def cancel_factory(sid: str) -> ovp.OmniVideoCallbacks:
            p = _FakeSessionVideoPipeline(
                sid, frame_id_prefix="cancel_frame", encode_started=encode_started, encode_release=encode_release
            )
            created_pipe[sid] = p
            return p.as_callbacks()

        class _Llm2:
            def run_turn(self, messages, *, on_text, on_tx_id, cancel_event, sampling, max_tokens):
                llm_msgs_cancel.append([dict(m) for m in messages])
                on_tx_id(1, lambda _tid: cancel_event.set())
                on_text("Clean turn.")
                return "stop"

        class _Tts2:
            def open(self, text, voice, *, speed=None):
                class _C:
                    def read(self):
                        return b"\x02\x00" * 240
                    def abort(self):
                        pass
                return _C()

        sess_c = rt.RealtimeSession(
            srv_ws, stt_factory=_DummyStt, llm=_Llm2(), tts=_Tts2(),
            supports_video=True, video_pipeline_factory=cancel_factory,
            video_session_config={"policy": "overview"},
        )
        t_c = threading.Thread(target=sess_c.run, daemon=True)
        t_c.start()
        try:
            created = json.loads(cli_ws.recv(3.0))
            sid = created["session"]["id"]

            # Frame 1 starts encoding, then client cancels via input_video_buffer.clear before encode finishes.
            cli_ws.send(json.dumps({
                "type": "input_video_buffer.append",
                "width": 6, "height": 6, "timestamp_ms": 100,
                "rgb_base64": base64.b64encode(_make_rgb(6, 6, 4)).decode("ascii"),
            }))
            self.assertEqual(json.loads(cli_ws.recv(3.0))["type"], "input_video_buffer.appended")
            self.assertTrue(encode_started.wait(timeout=3.0))

            cli_ws.send(json.dumps({"type": "input_video_buffer.clear"}))
            clr = json.loads(cli_ws.recv(3.0))
            self.assertEqual(clr["type"], "input_video_buffer.cleared")
            encode_release.set()

            # Now append Frame 2 (commits), then reset via input_video_buffer.reset -> wipes committed context!
            cli_ws.send(json.dumps({
                "type": "input_video_buffer.append",
                "width": 6, "height": 6, "timestamp_ms": 200,
                "rgb_base64": base64.b64encode(_make_rgb(6, 6, 5)).decode("ascii"),
            }))
            seen_f2: list[dict] = []
            while True:
                ev = json.loads(cli_ws.recv(3.0))
                seen_f2.append(ev)
                if ev["type"] == "input_video_buffer.processed":
                    break
            # Frame 1 MUST NEVER have emitted committed/processed; only Frame 2 committed!
            committed_seqs = [e["frame_seq"] for e in seen_f2 if e["type"] == "input_video_buffer.committed"]
            self.assertEqual(committed_seqs, [2])

            cli_ws.send(json.dumps({"type": "input_video_buffer.reset"}))
            rst = json.loads(cli_ws.recv(3.0))
            self.assertEqual(rst["type"], "input_video_buffer.reset")
            self.assertEqual(sess_c.video_session.committed_frames, ())
            self.assertGreaterEqual(len(created_pipe[sid].reset_calls), 2)

            # Subsequent LLM turn MUST see ZERO stale frame IDs!
            cli_ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "After reset"}]},
            }))
            json.loads(cli_ws.recv(3.0))
            cli_ws.send(json.dumps({"type": "response.create"}))
            while True:
                ev = json.loads(cli_ws.recv(3.0))
                if ev["type"] == "response.done":
                    break
            self.assertEqual(len(llm_msgs_cancel), 1)
            self.assertTrue(all("video_frames" not in m and "cancel_frame" not in m["content"] for m in llm_msgs_cancel[0]))
        finally:
            encode_release.set()
            cli_ws.close()
            t_c.join(timeout=3.0)
            self.assertFalse(t_c.is_alive())

    def test_d_two_sessions_strict_context_receipt_and_cache_isolation(self) -> None:
        srv_a, cli_a = _ws_pair()
        srv_b, cli_b = _ws_pair()
        seen_a: list[list[dict]] = []
        seen_b: list[list[dict]] = []

        def make_llm(bucket: list[list[dict]]):
            class _CapLlm:
                def run_turn(self, messages, *, on_text, on_tx_id, cancel_event, sampling, max_tokens):
                    bucket.append([dict(m) for m in messages])
                    on_tx_id(1, lambda _tid: cancel_event.set())
                    on_text("Isolated reply.")
                    return "stop"
            return _CapLlm()

        class _FastTts:
            def open(self, text, voice, *, speed=None):
                class _C:
                    def read(self):
                        return b"\x02\x00" * 240
                    def abort(self):
                        pass
                return _C()

        sess_a = rt.RealtimeSession(
            srv_a, stt_factory=_DummyStt, llm=make_llm(seen_a), tts=_FastTts(),
            supports_video=True,
            video_pipeline_factory=lambda sid: _FakeSessionVideoPipeline(sid, frame_id_prefix="sessA_only").as_callbacks(),
            video_session_config={"policy": "exact_slice_cache", "vit_batch_size": 9, "prefill_chunk_tokens": 578},
        )
        sess_b = rt.RealtimeSession(
            srv_b, stt_factory=_DummyStt, llm=make_llm(seen_b), tts=_FastTts(),
            supports_video=True,
            video_pipeline_factory=lambda sid: _FakeSessionVideoPipeline(sid, frame_id_prefix="sessB_only").as_callbacks(),
            video_session_config={"policy": "exact_slice_cache", "vit_batch_size": 9, "prefill_chunk_tokens": 578},
        )
        ta = threading.Thread(target=sess_a.run, daemon=True)
        tb = threading.Thread(target=sess_b.run, daemon=True)
        ta.start()
        tb.start()
        try:
            sid_a = json.loads(cli_a.recv(3.0))["session"]["id"]
            sid_b = json.loads(cli_b.recv(3.0))["session"]["id"]
            self.assertNotEqual(sid_a, sid_b)

            # Send identical RGB pixels to BOTH sessions; each session must keep strictly isolated receipts & caches!
            same_rgb = base64.b64encode(_make_rgb(6, 6, 77)).decode("ascii")
            for cli in (cli_a, cli_b):
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 6, "height": 6, "timestamp_ms": 100, "rgb_base64": same_rgb,
                }))

            def wait_processed(cli: ws.WebSocket) -> dict:
                while True:
                    ev = json.loads(cli.recv(3.0))
                    if ev["type"] == "input_video_buffer.processed":
                        return ev

            proc_a = wait_processed(cli_a)
            proc_b = wait_processed(cli_b)
            # Both must have been cold misses (no cross-session cache bleed!).
            self.assertEqual(proc_a["cached_slices"], 0)
            self.assertEqual(proc_b["cached_slices"], 0)
            self.assertEqual(proc_a["frame_id"], f"sessA_only_{sid_a}_1")
            self.assertEqual(proc_b["frame_id"], f"sessB_only_{sid_b}_1")

            # Cross-session lookup against Session A's cache with Session B's session_id MUST fail closed!
            foreign_key = ovp.SliceCacheKey.from_slice_rgb(
                session_id=sid_b, rgb_bytes=_make_rgb(2, 2, 1), width=2, height=2,
                slice_index=0, grid_cols=3, grid_rows=3, model_weights_sha256="",
                vision_weights_sha256="", precision_mode=ovp.DEFAULT_PRECISION_MODE, max_slice_nums=9,
            )
            with self.assertRaises(ovp.StatelessHttpCacheIsolationError):
                sess_a.video_session.slice_cache.lookup(foreign_key)

            # Run turns on BOTH sessions and prove strict context isolation!
            for cli, text in ((cli_a, "Check A"), (cli_b, "Check B")):
                cli.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
                }))
                json.loads(cli.recv(3.0))
                cli.send(json.dumps({"type": "response.create"}))
                while True:
                    if json.loads(cli.recv(3.0))["type"] == "response.done":
                        break

            self.assertEqual(len(seen_a), 1)
            self.assertEqual(len(seen_b), 1)
            joined_a = json.dumps(seen_a[0])
            joined_b = json.dumps(seen_b[0])
            self.assertIn(f"sessA_only_{sid_a}_1", joined_a)
            self.assertNotIn("sessB_only", joined_a)
            self.assertNotIn(sid_b, joined_a)
            self.assertIn(f"sessB_only_{sid_b}_1", joined_b)
            self.assertNotIn("sessA_only", joined_b)
            self.assertNotIn(sid_a, joined_b)

            # Resetting Session A MUST NOT clear Session B's committed frame context!
            cli_a.send(json.dumps({"type": "input_video_buffer.reset"}))
            self.assertEqual(json.loads(cli_a.recv(3.0))["type"], "input_video_buffer.reset")
            self.assertEqual(sess_a.video_session.committed_frames, ())
            self.assertEqual(len(sess_b.video_session.committed_frames), 1)
        finally:
            cli_a.close()
            cli_b.close()
            ta.join(timeout=3.0)
            tb.join(timeout=3.0)
            self.assertFalse(ta.is_alive())
            self.assertFalse(tb.is_alive())


# ---------------------------------------------------------------------------
# 3c. Wave CU (W75M5M-Server): Real EngineWorker-Backed Adapter E2E Tests
# ---------------------------------------------------------------------------

_MCO_ID_IM_START = 248045
_MCO_ID_IM_END = 248046
_MCO_ID_IMAGE = 248078
_MCO_ID_IMAGE_END = 248079
_MCO_ID_SLICE = 248088
_MCO_ID_SLICE_END = 248089


class _MiniCpmO55MockTokenizer:
    """Inert MiniCPM-o 5.5 tokenizer supporting exact <image>/<slice> single-token delimiters."""

    SPECIALS = {
        "<|im_start|>": _MCO_ID_IM_START,
        "<|im_end|>": _MCO_ID_IM_END,
        "<image>": _MCO_ID_IMAGE,
        "</image>": _MCO_ID_IMAGE_END,
        "<slice>": _MCO_ID_SLICE,
        "</slice>": _MCO_ID_SLICE_END,
        "<think>": 248068,
        "</think>": 248069,
    }

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        if parse_special and text in self.SPECIALS:
            return [self.SPECIALS[text]]
        return [b + 10 for b in text.encode("utf-8")]

    def piece_bytes(self, tid: int) -> bytes:
        if 10 <= tid < 266:
            return bytes([tid - 10])
        return b""


class _InMemoryPipeEngineWorker:
    """Inert mock-pipe EngineWorker implementing real lock/_write_all/_readline_bytes & generate_with_reason."""

    def __init__(
        self,
        *,
        vision_framing: str = "minicpmo5",
        shm_ring: bool = True,
        vision_chunks: bool = True,
        max_slice_nums: bool = True,
        full_chunks: tuple[int, ...] = (66, 64, 64),
        overview_chunks: tuple[int, ...] = (66,),
        contradictory_chunks: tuple[int, ...] | None = None,
        omit_chunks_field: bool = False,
        reject_image: bool = False,
        shm_slots: int = 4,
        shm_max_bytes: int = 8192,
        picture_host_cache_bytes: int | None = None,
        picture_row_bytes: int = 1024,
        fail_on_evicted_prompt_id: bool = False,
    ) -> None:
        self.lock = threading.Lock()
        self.arch = "qwen35moe"
        self.mode = "balanced"
        self.kv = "f16"
        self.tp = 1
        self.mtp = 0
        self.mtp_adaptive = False
        self.mtp_tau = 0.0
        self.mtp_tau_cum = 0.0
        self.spec_kind = None
        self.dflash_spec = False
        self.draft = ""
        self.observed_spec_kind = None
        self.observed_spec_depth = 0
        self.native_text_chat = ""
        self.supports_json_schema = False
        self.supports_prefix_ckpt = False
        self.recovery_resets = 0
        self.slots = 1
        self.ctx = 8192
        self.eos_id = _MCO_ID_IM_END
        self.vision = "mmproj-minicpmo55.gguf"
        self.model_path = "MiniCPM-o-5_5-Q4_K_M.gguf" if vision_framing == "minicpmo5" else "Qwen35-VL.gguf"
        self.vision_framing = vision_framing
        self.capabilities: dict[str, str] = {
            "vision": "1",
            "vision_chunks": "1" if vision_chunks else "0",
            "vision_framing": vision_framing,
            "max_slice_nums": "1" if max_slice_nums else "0",
            "shm_ring": "1" if shm_ring else "0",
            "shm_ring_slots": str(shm_slots),
            "shm_ring_max_bytes": str(shm_max_bytes),
        }
        self.supports_vision = True
        self.supports_max_slice_nums = max_slice_nums
        self.supports_shm_ring = shm_ring
        self._vision_shm_ring = None
        self._vision_shm_ring_failed = False
        self.broken = False

        self.full_chunks = full_chunks
        self.overview_chunks = overview_chunks
        self.contradictory_chunks = contradictory_chunks
        self.omit_chunks_field = omit_chunks_field
        self.reject_image = reject_image

        self._reply_buf: list[bytes] = []
        self._attached_ring: vshm.VisionShmRing | None = None
        self._picture_id_base = 1073741824
        self._next_first_id = 1073741824
        self.picture_host_cache_bytes = picture_host_cache_bytes
        self.picture_row_bytes = picture_row_bytes
        self.fail_on_evicted_prompt_id = fail_on_evicted_prompt_id
        self._mock_host_cache: OrderedDict[int, tuple[int, int, int]] = OrderedDict()
        self._mock_host_bytes: int = 0
        self._mock_resident_ids: set[int] = set()
        self._mock_evicted_ids: set[int] = set()
        self.evicted_row_id_violations: list[int] = []
        self.commands: list[str] = []
        self.received_pixels: list[bytes] = []
        self.fed_prompts: list[list[int]] = []

    def _write_all(self, data: bytes) -> None:
        line = data.decode("utf-8", errors="replace").strip()
        self.commands.append(line)
        parts = line.split()
        op = parts[0]
        if op == "SR":
            ring_name, slots_s, payload_s = parts[1], int(parts[2]), int(parts[3])
            self._attached_ring = vshm.VisionShmRing.attach(
                ring_name,
                expected_slot_count=slots_s,
                expected_slot_payload_bytes=payload_s,
            )
            self._reply_buf.append(f"@@SHM_OK {ring_name} {slots_s} {payload_s}\n".encode("ascii"))
            return
        if op == "SR_CLOSE":
            if self._attached_ring is not None:
                self._attached_ring.close()
                self._attached_ring = None
            return
        if op == "IS":
            key, slot_idx, seq, w, h, blen = map(int, parts[1:7])
            assert self._attached_ring is not None
            lease = self._attached_ring.acquire_next(expected_seq=seq, copy=True)
            assert lease.slot_index == slot_idx
            assert lease.width == w and lease.height == h and lease.byte_len == blen
            self.received_pixels.append(lease.to_bytes())
            if not self.reject_image:
                self._attached_ring.ack(seq)
            req_ms = 9
            for tok in parts[7:]:
                if tok.startswith("max_slices="):
                    req_ms = int(tok.split("=", 1)[1])
            self._enqueue_img_reply(key, req_ms)
            return
        if op == "I":
            key, w, h, path = int(parts[1]), int(parts[2]), int(parts[3]), parts[4]
            raw = Path(path).read_bytes()
            assert len(raw) == w * h * 3
            self.received_pixels.append(raw)
            req_ms = 9
            for tok in parts[5:]:
                if tok.startswith("max_slices="):
                    req_ms = int(tok.split("=", 1)[1])
            self._enqueue_img_reply(key, req_ms)
            return
        raise AssertionError(f"Unexpected wire command: {line}")

    def _enqueue_img_reply(self, key: int, req_ms: int) -> None:
        if self.reject_image:
            self._reply_buf.append(b"@@ERR simulated worker vision error\n")
            return
        if self.contradictory_chunks is not None:
            chunks = self.contradictory_chunks
        else:
            chunks = self.overview_chunks if req_ms == 1 else self.full_chunks
        rows = sum(chunks)
        cached = False
        if self.picture_host_cache_bytes is not None:
            existing = self._mock_host_cache.get(key)
            if existing is not None and existing[1] == rows:
                first = existing[0]
                self._mock_host_cache.move_to_end(key)
                cached = True
            else:
                if existing is not None:
                    old_first, old_rows, old_bytes = self._mock_host_cache.pop(key)
                    self._mock_host_bytes = max(0, self._mock_host_bytes - old_bytes)
                    for rid in range(old_first, old_first + old_rows):
                        self._mock_resident_ids.discard(rid)
                        self._mock_evicted_ids.add(rid)
                first = self._next_first_id
                self._next_first_id += rows
                entry_bytes = rows * self.picture_row_bytes
                self._mock_host_cache[key] = (first, rows, entry_bytes)
                self._mock_host_bytes += entry_bytes
                for rid in range(first, first + rows):
                    self._mock_resident_ids.add(rid)
                    self._mock_evicted_ids.discard(rid)
                while self._mock_host_bytes > self.picture_host_cache_bytes and len(self._mock_host_cache) > 1:
                    _, (ev_first, ev_rows, ev_bytes) = self._mock_host_cache.popitem(last=False)
                    self._mock_host_bytes = max(0, self._mock_host_bytes - ev_bytes)
                    for rid in range(ev_first, ev_first + ev_rows):
                        self._mock_resident_ids.discard(rid)
                        self._mock_evicted_ids.add(rid)
        else:
            first = self._next_first_id
            self._next_first_id += rows
        parts = [f"@@IMG {key} {rows} {first} 0.015"]
        if cached:
            parts.append("cached")
        if not self.omit_chunks_field and chunks:
            parts.append("chunks=" + ",".join(str(c) for c in chunks))
        self._reply_buf.append((" ".join(parts) + "\n").encode("ascii"))

    def validate_prompt_ids(self, prompt_ids: list[int]) -> None:
        if not self.fail_on_evicted_prompt_id:
            return
        for tid in prompt_ids:
            if tid in self._mock_evicted_ids or (
                tid >= self._picture_id_base and tid not in self._mock_resident_ids
            ):
                self.evicted_row_id_violations.append(tid)
                raise AssertionError(
                    f"Worker received evicted/non-resident picture row ID {tid} in prefill prompt!"
                )

    def _readline_bytes(self) -> bytes:
        return self._reply_buf.pop(0)

    def send_cancel(self, timeout: float = 0.05, tx_id: int = 0) -> bool:
        _ = (timeout, tx_id)
        return True

    def close_attached(self) -> None:
        if self._attached_ring is not None:
            self._attached_ring.close()
            self._attached_ring = None


class _MockVoiceMiniServer:
    """Minimal pure-stdlib loopback voice server (STT WS + PCM TTS HTTP) for real /v1/realtime E2E."""

    def __init__(self) -> None:
        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a) -> None:
                pass

            def do_GET(self) -> None:
                if self.path.split("?", 1)[0] == "/v1/audio/transcriptions/stream":
                    conn = ws.ws_upgrade(self, protocols=())
                    if conn is None:
                        return
                    try:
                        with conn:
                            conn.send(json.dumps({"type": "ready", "sample_rate": 24000, "encoding": "pcm_s16le", "vad": "silero"}))
                            while not conn.closing:
                                try:
                                    msg = conn.recv(5.0)
                                except TimeoutError:
                                    continue
                                except ws.WsClosed:
                                    break
                                if isinstance(msg, str):
                                    ctl = json.loads(msg)
                                    if ctl.get("type") == "reset":
                                        conn.send(json.dumps({"type": "reset_ack", "seq": ctl.get("seq", 0)}))
                    finally:
                        conn.close(timeout=0.5)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 0:
                    self.rfile.read(n)
                pcm = b"\x02\x00" * 240
                self.send_response(200)
                self.send_header("Content-Type", "audio/pcm; rate=24000")
                self.send_header("X-Arcane-Audio-Sample-Rate", "24000")
                self.send_header("X-Arcane-Audio-Channels", "1")
                self.send_header("X-Arcane-Audio-Sample-Format", "s16le")
                self.send_header("Content-Length", str(len(pcm)))
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                self.wfile.write(pcm)
                self.wfile.flush()

        class _Server(http.server.ThreadingHTTPServer):
            daemon_threads = False

        self._httpd = _Server(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._thread.join(timeout=3.0)
        self._httpd.server_close()


class W75M5MServerEndToEndAdapterTests(unittest.TestCase):
    """End-to-end tests wiring real MiniCpmOEngineVideoAdapter through universal_server /health & /v1/realtime."""

    def _start_universal_server(
        self,
        worker: _InMemoryPipeEngineWorker,
        *,
        voice_url: str,
        model_name: str = "MiniCPM-o-5.5",
        omni_video_pipeline_factory: Any = None,
    ) -> tuple[Any, threading.Thread, str]:
        tok = _MiniCpmO55MockTokenizer()

        class _Replica:
            def __init__(self, eng: _InMemoryPipeEngineWorker) -> None:
                self.engine = eng
                self.scheduler = None
                self.card = 0

            def generate_with_reason(
                self,
                prompt_ids: list[int],
                max_tokens: int,
                stop_ids: list[int],
                on_token,
                *,
                cancel_event: threading.Event,
                sampling=None,
                on_tx_id=None,
                prepare_prompt_locked=None,
            ):
                _ = (max_tokens, stop_ids, cancel_event, sampling)
                with self.engine.lock:
                    if prepare_prompt_locked is not None:
                        prompt_ids = prepare_prompt_locked(prompt_ids)
                    self.engine.fed_prompts.append(list(prompt_ids))
                if callable(on_tx_id):
                    on_tx_id(1)
                for tid in tok.encode("Ok.", parse_special=False):
                    on_token(tid)
                return 3, "stop"

        replica = _Replica(worker)

        class _Pool:
            def __init__(self) -> None:
                self.primary = replica
                self.replicas = (replica,)

            def acquire(self, *_a, **_kw):
                return replica

            def release(self, *_a, **_kw) -> None:
                pass

            def health_summary(self) -> dict:
                return {
                    "ready_replicas": 1,
                    "replicas": 1,
                    "capabilities": dict(worker.capabilities),
                    "replica_status": [{"ready": True}],
                }

        handler_cls = us.make_http_handler(
            pool=_Pool(),
            tok=tok,
            tok_mode="hf",
            model_name=model_name,
            card_groups=["0"],
            default_card=0,
            voice_server=voice_url,
            omni_video_pipeline_factory=omni_video_pipeline_factory,
        )

        class _Server(http.server.ThreadingHTTPServer):
            daemon_threads = False

        httpd = _Server(("127.0.0.1", 0), handler_cls)
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        th.start()
        return httpd, th, f"127.0.0.1:{httpd.server_address[1]}"

    @staticmethod
    def _http_get_json(hostport: str, path: str) -> tuple[int, dict]:
        host, port_s = hostport.split(":")
        conn = http.client.HTTPConnection(host, int(port_s), timeout=5.0)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    @staticmethod
    def _ws_recv_until(client: ws.WebSocket, stop_types: set[str], max_msgs: int = 40) -> tuple[dict, list[dict]]:
        seen: list[dict] = []
        for _ in range(max_msgs):
            ev = json.loads(client.recv(5.0))
            seen.append(ev)
            if ev["type"] in stop_types:
                return ev, seen
        raise AssertionError(f"Did not receive {stop_types}; saw {[e['type'] for e in seen]}")

    def test_e2e_shm_path_wire_commands_wrap_vision_ids_and_turn_prompt_injection(self) -> None:
        voice = _MockVoiceMiniServer()
        worker = _InMemoryPipeEngineWorker(
            vision_framing="minicpmo5", shm_ring=True, vision_chunks=True, max_slice_nums=True,
            full_chunks=(66, 64, 64), overview_chunks=(66,),
        )
        httpd, th, addr = self._start_universal_server(worker, voice_url=voice.url)
        try:
            st, health = self._http_get_json(addr, "/health")
            self.assertEqual(st, 200)
            self.assertTrue(health["omni_video_streaming"])
            self.assertTrue(health["vision_shm_ring"])
            self.assertTrue(health["client_capabilities"]["vision"])

            with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli:
                created, _ = self._ws_recv_until(cli, {"session.created"})
                self.assertEqual(created["session"]["video"]["policy"], "full")
                self.assertTrue(created["session"]["video"]["native_callbacks_wired"])

                # Frame 1 (full, ms=9) -> SR + IS (zero legacy I!) -> @@IMG chunks=66,64,64
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 8, "height": 8, "timestamp_ms": 100,
                    "rgb_base64": base64.b64encode(_make_rgb(8, 8, 11)).decode("ascii"),
                }))
                proc1, evs1 = self._ws_recv_until(cli, {"input_video_buffer.processed"})
                self.assertTrue(any(e["type"] == "input_video_buffer.appended" and e["status"] == ovp.STAGE_QUEUED for e in evs1))
                self.assertTrue(any(e["type"] == "input_video_buffer.committed" and e["status"] == ovp.STAGE_COMMITTED for e in evs1))
                meta1 = proc1["commit_receipt"]["metadata"]
                self.assertEqual(meta1["transport"], "shm")
                self.assertEqual(meta1["chunks"], [66, 64, 64])
                self.assertEqual(proc1["committed_tokens"], 66 + 64 + 64 + 2 * 3)  # 3 chunks * 2 delimiters
                self.assertTrue(worker.commands[0].startswith("SR "))
                self.assertTrue(worker.commands[1].startswith("IS "))
                self.assertFalse(any(c.startswith("I ") for c in worker.commands))

                # Subsequent turn prompt fed to EngineWorker MUST contain exact _wrap_vision_ids() tokens!
                cli.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Describe frame 1."}]},
                }))
                self._ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
                cli.send(json.dumps({"type": "response.create"}))
                done1, _ = self._ws_recv_until(cli, {"response.done"})
                self.assertEqual(done1["response"]["status"], "completed")

                self.assertEqual(len(worker.fed_prompts), 1)
                prompt1 = worker.fed_prompts[0]
                expected_wrapped_1 = meta1["wrapped_token_ids"]
                self.assertEqual(expected_wrapped_1[0], _MCO_ID_IMAGE)
                self.assertEqual(expected_wrapped_1[1 + 66], _MCO_ID_IMAGE_END)
                self.assertEqual(expected_wrapped_1[1 + 66 + 1], _MCO_ID_SLICE)
                self.assertEqual(expected_wrapped_1[-1], _MCO_ID_SLICE_END)
                # Exact contiguous subsequence inside prompt_ids sent to EngineWorker!
                n = len(expected_wrapped_1)
                self.assertTrue(
                    any(prompt1[i:i + n] == expected_wrapped_1 for i in range(len(prompt1) - n + 1)),
                    "EngineWorker prompt_ids must contain exact _wrap_vision_ids() sequence",
                )

                # Reset + switch to overview (ms=1) -> IS ... max_slices=1 -> chunks=66 -> <image> only, zero <slice>!
                cli.send(json.dumps({"type": "input_video_buffer.reset"}))
                self._ws_recv_until(cli, {"input_video_buffer.reset"})
                cli.send(json.dumps({"type": "session.update", "session": {"video": {"policy": "overview"}}}))
                self._ws_recv_until(cli, {"session.updated"})
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 8, "height": 8, "timestamp_ms": 200,
                    "rgb_base64": base64.b64encode(_make_rgb(8, 8, 22)).decode("ascii"),
                }))
                proc2, _ = self._ws_recv_until(cli, {"input_video_buffer.processed"})
                meta2 = proc2["commit_receipt"]["metadata"]
                self.assertEqual(meta2["chunks"], [66])
                self.assertIn("max_slices=1", worker.commands[-1])
                self.assertNotIn(_MCO_ID_SLICE, meta2["wrapped_token_ids"])

                cli.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Describe frame 2."}]},
                }))
                self._ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
                cli.send(json.dumps({"type": "response.create"}))
                self._ws_recv_until(cli, {"response.done"})
                prompt2 = worker.fed_prompts[1]
                self.assertIn(_MCO_ID_IMAGE, prompt2)
                self.assertNotIn(_MCO_ID_SLICE, prompt2)
                self.assertNotIn(meta1["first_id"], prompt2)  # Frame 1 cleared on reset!
                self.assertIn(meta2["first_id"], prompt2)
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            worker.close_attached()
            us._close_worker_shm_ring(worker, send_close=False)
            voice.close()

    def test_e2e_legacy_i_fallback_path_and_framed_prompt_tokens(self) -> None:
        voice = _MockVoiceMiniServer()
        worker = _InMemoryPipeEngineWorker(
            vision_framing="minicpmo5", shm_ring=False, vision_chunks=True, max_slice_nums=True,
            full_chunks=(64, 64), overview_chunks=(64,),
        )
        httpd, th, addr = self._start_universal_server(worker, voice_url=voice.url)
        try:
            st, health = self._http_get_json(addr, "/health")
            self.assertEqual(st, 200)
            self.assertTrue(health["omni_video_streaming"])
            self.assertFalse(health["vision_shm_ring"])

            with mock.patch.object(vshm.VisionShmRing, "create", side_effect=AssertionError("SHM must not be used")):
                with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli:
                    self._ws_recv_until(cli, {"session.created"})
                    cli.send(json.dumps({
                        "type": "input_video_buffer.append",
                        "width": 6, "height": 6, "timestamp_ms": 100,
                        "rgb_base64": base64.b64encode(_make_rgb(6, 6, 3)).decode("ascii"),
                    }))
                    proc, _ = self._ws_recv_until(cli, {"input_video_buffer.processed"})
                    meta = proc["commit_receipt"]["metadata"]
                    self.assertEqual(meta["transport"], "legacy_i")
                    self.assertEqual(meta["chunks"], [64, 64])
                    self.assertTrue(any(c.startswith("I ") for c in worker.commands))
                    self.assertFalse(any(c.startswith(("SR ", "IS ")) for c in worker.commands))

                    cli.send(json.dumps({
                        "type": "conversation.item.create",
                        "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Legacy check."}]},
                    }))
                    self._ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
                    cli.send(json.dumps({"type": "response.create"}))
                    self._ws_recv_until(cli, {"response.done"})
                    prompt = worker.fed_prompts[0]
                    self.assertIn(_MCO_ID_IMAGE, prompt)
                    self.assertIn(_MCO_ID_SLICE, prompt)
                    self.assertIn(meta["first_id"], prompt)
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            worker.close_attached()
            voice.close()

    def test_e2e_non_minicpmo_vision_worker_fails_closed(self) -> None:
        voice = _MockVoiceMiniServer()
        # Vision worker WITHOUT vision_framing="minicpmo5" (e.g. Qwen3.5-VL / Gemma-4 / LFM2-VL)
        worker = _InMemoryPipeEngineWorker(vision_framing="qwen35", shm_ring=False)
        httpd, th, addr = self._start_universal_server(worker, voice_url=voice.url, model_name="Qwen3.5-VL")
        try:
            st, health = self._http_get_json(addr, "/health")
            self.assertEqual(st, 200)
            self.assertFalse(health["omni_video_streaming"])
            self.assertTrue(health["client_capabilities"]["vision"])

            with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli:
                created, _ = self._ws_recv_until(cli, {"session.created"})
                self.assertNotIn("video", created["session"])
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 6, "height": 6, "timestamp_ms": 100,
                    "rgb_base64": base64.b64encode(_make_rgb(6, 6, 4)).decode("ascii"),
                }))
                err, seen = self._ws_recv_until(cli, {"error"})
                self.assertEqual(err["error"]["code"], "unsupported_value")
                self.assertFalse(any(e["type"] in ("input_video_buffer.committed", "input_video_buffer.processed") for e in seen))
                self.assertEqual(worker.commands, [])
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            voice.close()

    def test_e2e_contradictory_chunks_and_worker_error_emit_zero_commit_and_no_stale_tokens(self) -> None:
        voice = _MockVoiceMiniServer()
        # Contradictory @@IMG: cap=1 requested (overview) but worker returns 5 chunks!
        worker = _InMemoryPipeEngineWorker(
            vision_framing="minicpmo5", shm_ring=True, vision_chunks=True, max_slice_nums=True,
            contradictory_chunks=(63, 63, 63, 63, 63),
        )
        httpd, th, addr = self._start_universal_server(worker, voice_url=voice.url)
        try:
            with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli:
                self._ws_recv_until(cli, {"session.created"})
                cli.send(json.dumps({"type": "session.update", "session": {"video": {"policy": "overview"}}}))
                self._ws_recv_until(cli, {"session.updated"})
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 6, "height": 6, "timestamp_ms": 100,
                    "rgb_base64": base64.b64encode(_make_rgb(6, 6, 5)).decode("ascii"),
                }))
                err1, seen1 = self._ws_recv_until(cli, {"error"})
                self.assertIn("Contradictory @@IMG", err1["error"]["message"])
                self.assertFalse(any(e["type"] in ("input_video_buffer.committed", "input_video_buffer.processed") for e in seen1))

                # Also test worker @@ERR rejection -> zero commit!
                worker.contradictory_chunks = None
                worker.reject_image = True
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 6, "height": 6, "timestamp_ms": 200,
                    "rgb_base64": base64.b64encode(_make_rgb(6, 6, 6)).decode("ascii"),
                }))
                err2, seen2 = self._ws_recv_until(cli, {"error"})
                self.assertFalse(any(e["type"] in ("input_video_buffer.committed", "input_video_buffer.processed") for e in seen2))

                # Next LLM turn MUST contain ZERO visual tokens!
                cli.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "No vision here."}]},
                }))
                self._ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
                cli.send(json.dumps({"type": "response.create"}))
                self._ws_recv_until(cli, {"response.done"})
                prompt = worker.fed_prompts[0]
                self.assertNotIn(_MCO_ID_IMAGE, prompt)
                self.assertNotIn(_MCO_ID_SLICE, prompt)
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            worker.close_attached()
            us._close_worker_shm_ring(worker, send_close=False)
            voice.close()

    def test_e2e_two_concurrent_sessions_strict_visual_token_isolation(self) -> None:
        voice = _MockVoiceMiniServer()
        worker = _InMemoryPipeEngineWorker(
            vision_framing="minicpmo5", shm_ring=True, vision_chunks=True, max_slice_nums=True,
            full_chunks=(66, 64), overview_chunks=(66,),
        )
        httpd, th, addr = self._start_universal_server(worker, voice_url=voice.url)
        try:
            with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli_a, \
                    ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli_b:
                self._ws_recv_until(cli_a, {"session.created"})
                self._ws_recv_until(cli_b, {"session.created"})

                # Send identical RGB24 pixels to Session A and Session B -> distinct keys & distinct first_ids!
                same_rgb = base64.b64encode(_make_rgb(8, 8, 99)).decode("ascii")
                cli_a.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 8, "height": 8, "timestamp_ms": 100, "rgb_base64": same_rgb,
                }))
                proc_a, _ = self._ws_recv_until(cli_a, {"input_video_buffer.processed"})
                cli_b.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 8, "height": 8, "timestamp_ms": 100, "rgb_base64": same_rgb,
                }))
                proc_b, _ = self._ws_recv_until(cli_b, {"input_video_buffer.processed"})

                meta_a = proc_a["commit_receipt"]["metadata"]
                meta_b = proc_b["commit_receipt"]["metadata"]
                self.assertNotEqual(meta_a["picture_key"], meta_b["picture_key"])
                self.assertNotEqual(meta_a["first_id"], meta_b["first_id"])

                # Run Turn on Session A -> prompt_ids contain ONLY Session A's visual tokens!
                cli_a.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn A"}]},
                }))
                self._ws_recv_until(cli_a, {"conversation.item.created", "conversation.item.added"})
                cli_a.send(json.dumps({"type": "response.create"}))
                self._ws_recv_until(cli_a, {"response.done"})
                prompt_a = worker.fed_prompts[-1]
                self.assertIn(meta_a["first_id"], prompt_a)
                self.assertNotIn(meta_b["first_id"], prompt_a)

                # Run Turn on Session B -> prompt_ids contain ONLY Session B's visual tokens!
                cli_b.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn B"}]},
                }))
                self._ws_recv_until(cli_b, {"conversation.item.created", "conversation.item.added"})
                cli_b.send(json.dumps({"type": "response.create"}))
                self._ws_recv_until(cli_b, {"response.done"})
                prompt_b = worker.fed_prompts[-1]
                self.assertIn(meta_b["first_id"], prompt_b)
                self.assertNotIn(meta_a["first_id"], prompt_b)
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            worker.close_attached()
            us._close_worker_shm_ring(worker, send_close=False)
            voice.close()


# ---------------------------------------------------------------------------
# 3d. Wave CW (#796): Multi-Replica Worker-Local Ownership & Mid-Encode Race
# ---------------------------------------------------------------------------

class WaveCWMultiReplicaOwnershipAndRaceTests(unittest.TestCase):
    """Seals the 19:05Z #796 multi-replica picture-ID ownership bug and mid-encode clear/reset race."""

    def _make_replica(
        self,
        index: int,
        *,
        worker_id: str,
        pid: int,
        first_id: int = 300000,
        shm_ring: bool = True,
        full_chunks: tuple[int, ...] = (66, 64),
    ) -> tuple[Any, _InMemoryPipeEngineWorker]:
        tok = _MiniCpmO55MockTokenizer()
        worker = _InMemoryPipeEngineWorker(
            vision_framing="minicpmo5",
            shm_ring=shm_ring,
            vision_chunks=True,
            max_slice_nums=True,
            full_chunks=full_chunks,
            overview_chunks=(66,),
        )
        worker.worker_id = worker_id
        worker.worker_generation = 0
        worker.proc = types.SimpleNamespace(pid=pid, poll=lambda: None)
        worker.ready = True
        worker._picture_id_base = first_id
        worker._next_first_id = first_id

        class _ReplicaStub:
            def __init__(self, idx: int, eng: _InMemoryPipeEngineWorker) -> None:
                self.index = idx
                self.engine = eng
                self.scheduler = None
                self.card = idx
                self.in_flight = 0
                self.requests_total = 0
                self.tokens_generated = 0
                self.prefixes: OrderedDict = OrderedDict()

            def generate_with_reason(
                self,
                prompt_ids: list[int],
                max_tokens: int,
                stop_ids: list[int],
                on_token,
                *,
                cancel_event: threading.Event,
                sampling=None,
                on_tx_id=None,
                prepare_prompt_locked=None,
            ):
                _ = (max_tokens, stop_ids, cancel_event, sampling)
                with self.engine.lock:
                    if prepare_prompt_locked is not None:
                        prompt_ids = prepare_prompt_locked(prompt_ids)
                    self.engine.validate_prompt_ids(prompt_ids)
                    self.engine.fed_prompts.append(list(prompt_ids))
                if callable(on_tx_id):
                    on_tx_id(1)
                for tid in tok.encode("Ok.", parse_special=False):
                    on_token(tid)
                return 3, "stop"

        return _ReplicaStub(index, worker), worker

    def _start_pool_server(
        self,
        real_pool: Any,
        *,
        voice_url: str,
        omni_video_pipeline_factory: Any = None,
    ) -> tuple[Any, threading.Thread, str]:
        tok = _MiniCpmO55MockTokenizer()
        handler_cls = us.make_http_handler(
            pool=real_pool,
            tok=tok,
            tok_mode="hf",
            model_name="MiniCPM-o-5.5",
            card_groups=[str(i) for i in range(len(real_pool.replicas))],
            default_card=0,
            voice_server=voice_url,
            omni_video_pipeline_factory=omni_video_pipeline_factory,
        )

        class _Server(http.server.ThreadingHTTPServer):
            daemon_threads = False

        httpd = _Server(("127.0.0.1", 0), handler_cls)
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        th.start()
        return httpd, th, f"127.0.0.1:{httpd.server_address[1]}"

    @staticmethod
    def _ws_recv_until(client: ws.WebSocket, stop_types: set[str], max_msgs: int = 40) -> tuple[dict, list[dict]]:
        seen: list[dict] = []
        for _ in range(max_msgs):
            ev = json.loads(client.recv(5.0))
            seen.append(ev)
            if ev["type"] in stop_types:
                return ev, seen
        raise AssertionError(f"Did not receive {stop_types}; saw {[e['type'] for e in seen]}")

    def test_1_two_idle_replicas_sequential_turns_zero_foreign_row_ids_to_secondary(self) -> None:
        voice = _MockVoiceMiniServer()
        rep_a, eng_a = self._make_replica(0, worker_id="mco-primary", pid=1001, first_id=300000)
        rep_b, eng_b = self._make_replica(1, worker_id="mco-secondary", pid=2002, first_id=300000)
        real_pool = us.ReplicaPool([rep_a, rep_b])
        httpd, th, addr = self._start_pool_server(real_pool, voice_url=voice.url)
        try:
            with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli:
                self._ws_recv_until(cli, {"session.created"})
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 8, "height": 8, "timestamp_ms": 100,
                    "rgb_base64": base64.b64encode(_make_rgb(8, 8, 1)).decode("ascii"),
                }))
                proc, _ = self._ws_recv_until(cli, {"input_video_buffer.processed"})
                rcpt = proc["commit_receipt"]
                self.assertEqual(rcpt["worker_id"], "mco-primary")
                self.assertEqual(rcpt["worker_pid"], 1001)
                self.assertEqual(rcpt["worker_generation"], 0)
                self.assertEqual(rcpt["metadata"]["first_id"], 300000)

                # Turn 1 AND Turn 2 on 2-idle-replica pool: Turn 2 would round-robin to secondary
                # via requests_total, so acquire_pinned MUST pin Turn 2 back to primary!
                for idx in (1, 2):
                    cli.send(json.dumps({
                        "type": "conversation.item.create",
                        "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": f"Turn {idx}"}]},
                    }))
                    self._ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
                    cli.send(json.dumps({"type": "response.create"}))
                    done, _ = self._ws_recv_until(cli, {"response.done"})
                    self.assertEqual(done["response"]["status"], "completed")

                self.assertEqual(len(eng_a.fed_prompts), 2)
                self.assertEqual(eng_b.fed_prompts, [])
                self.assertTrue(all(300000 in p for p in eng_a.fed_prompts))
                self.assertEqual((rep_a.in_flight, rep_b.in_flight), (0, 0))
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            eng_a.close_attached()
            eng_b.close_attached()
            us._close_worker_shm_ring(eng_a, send_close=False)
            us._close_worker_shm_ring(eng_b, send_close=False)
            voice.close()

    def test_2_busy_primary_contention_refuses_silent_fallback_to_secondary(self) -> None:
        voice = _MockVoiceMiniServer()
        rep_a, eng_a = self._make_replica(0, worker_id="mco-primary", pid=1001, first_id=300000)
        rep_b, eng_b = self._make_replica(1, worker_id="mco-secondary", pid=2002, first_id=300000)
        real_pool = us.ReplicaPool([rep_a, rep_b])
        httpd, th, addr = self._start_pool_server(real_pool, voice_url=voice.url)
        held = None
        try:
            with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli:
                self._ws_recv_until(cli, {"session.created"})
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 8, "height": 8, "timestamp_ms": 100,
                    "rgb_base64": base64.b64encode(_make_rgb(8, 8, 2)).decode("ascii"),
                }))
                self._ws_recv_until(cli, {"input_video_buffer.processed"})

                # Hold primary busy so pool.acquire() hands out secondary!
                held = real_pool.acquire()
                self.assertIs(held, rep_a)
                self.assertEqual(rep_a.in_flight, 1)

                cli.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "While primary busy"}]},
                }))
                self._ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
                cli.send(json.dumps({"type": "response.create"}))
                done_fail, _ = self._ws_recv_until(cli, {"response.done"})
                self.assertEqual(done_fail["response"]["status"], "failed")
                # ZERO foreign row IDs ever injected into secondary, and secondary lease cleanly released!
                self.assertEqual(eng_b.fed_prompts, [])
                self.assertEqual(rep_b.in_flight, 0)

                # Once primary is released, next turn runs cleanly on primary!
                real_pool.release(held)
                held = None
                cli.send(json.dumps({"type": "response.create"}))
                done_ok, _ = self._ws_recv_until(cli, {"response.done"})
                self.assertEqual(done_ok["response"]["status"], "completed")
                self.assertEqual(len(eng_a.fed_prompts), 1)
                self.assertIn(300000, eng_a.fed_prompts[0])
                self.assertEqual(eng_b.fed_prompts, [])
                self.assertEqual((rep_a.in_flight, rep_b.in_flight), (0, 0))
        finally:
            if held is not None:
                real_pool.release(held)
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            eng_a.close_attached()
            eng_b.close_attached()
            us._close_worker_shm_ring(eng_a, send_close=False)
            us._close_worker_shm_ring(eng_b, send_close=False)
            voice.close()

    def test_3_unrelated_row_id_collision_300000_across_replicas_zero_misresolution(self) -> None:
        tok = _MiniCpmO55MockTokenizer()
        rep_a, eng_a = self._make_replica(0, worker_id="mco-primary", pid=1001, first_id=300000, shm_ring=False)
        rep_b, eng_b = self._make_replica(1, worker_id="mco-secondary", pid=2002, first_id=300000, shm_ring=False)
        real_pool = us.ReplicaPool([rep_a, rep_b])
        binding_a = (real_pool, 0, tok, "MiniCPM-o-5.5", None, "", "preserve", None, None)
        binding_b = (real_pool, 1, tok, "MiniCPM-o-5.5", None, "", "preserve", None, None)

        # Register frameA on primary -> first_id=300000, AND frameB on secondary -> SAME numeric first_id=300000!
        ad_a = us.MiniCpmOEngineVideoAdapter(session_id="sess_col_a", engine=eng_a, tok=tok)
        ad_b = us.MiniCpmOEngineVideoAdapter(session_id="sess_col_b", engine=eng_b, tok=tok)
        sess_a = ovp.OmniVideoStreamSession("sess_col_a", callbacks=ad_a.as_callbacks())
        sess_b = ovp.OmniVideoStreamSession("sess_col_b", callbacks=ad_b.as_callbacks())
        try:
            sess_a.append_frame(6, 6, _make_rgb(6, 6, 10), timestamp_ms=100)
            proc_a = sess_a.process_frame(sess_a.drain_next_frame(timeout_s=0.1))
            sess_b.append_frame(6, 6, _make_rgb(6, 6, 20), timestamp_ms=100)
            proc_b = sess_b.process_frame(sess_b.drain_next_frame(timeout_s=0.1))

            self.assertEqual(proc_a.commit_receipt.metadata["first_id"], 300000)
            self.assertEqual(proc_b.commit_receipt.metadata["first_id"], 300000)
            self.assertEqual(proc_a.commit_receipt.worker_id, "mco-primary")
            self.assertEqual(proc_b.commit_receipt.worker_id, "mco-secondary")

            msg_a = [
                {"role": "system", "content": "[omni_video_context a]", "video_frames": [proc_a.commit_receipt.to_dict()]},
                {"role": "user", "content": "What is frameA?"},
            ]
            msg_b = [
                {"role": "system", "content": "[omni_video_context b]", "video_frames": [proc_b.commit_receipt.to_dict()]},
                {"role": "user", "content": "What is frameB?"},
            ]

            # Matching worker succeeds:
            turn_a = us._RealtimeTurn(rep_a, binding_a)
            pids_a, *_ = turn_a.prompt(msg_a)
            self.assertIn(300000, pids_a)
            turn_b = us._RealtimeTurn(rep_b, binding_b)
            pids_b, *_ = turn_b.prompt(msg_b)
            self.assertIn(300000, pids_b)

            # Cross-worker with colliding row ID 300000 MUST fail closed (zero mis-resolution)!
            with self.assertRaises(us.WorkerUnavailable):
                us._RealtimeTurn(rep_b, binding_b).prompt(msg_a)
            with self.assertRaises(us.WorkerUnavailable):
                us._RealtimeTurn(rep_a, binding_a).prompt(msg_b)
        finally:
            sess_a.close()
            sess_b.close()

    def test_4_worker_restart_pid_and_generation_bump_rejects_stale_receipts(self) -> None:
        voice = _MockVoiceMiniServer()
        rep_a, eng_a = self._make_replica(0, worker_id="mco-primary", pid=4001, first_id=300000)
        real_pool = us.ReplicaPool([rep_a])
        httpd, th, addr = self._start_pool_server(real_pool, voice_url=voice.url)
        try:
            with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli:
                self._ws_recv_until(cli, {"session.created"})
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 6, "height": 6, "timestamp_ms": 100,
                    "rgb_base64": base64.b64encode(_make_rgb(6, 6, 30)).decode("ascii"),
                }))
                self._ws_recv_until(cli, {"input_video_buffer.processed"})

                # Baseline Turn 1 succeeds on (pid=4001, gen=0)
                cli.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Before restart"}]},
                }))
                self._ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
                cli.send(json.dumps({"type": "response.create"}))
                done1, _ = self._ws_recv_until(cli, {"response.done"})
                self.assertEqual(done1["response"]["status"], "completed")
                self.assertEqual(len(eng_a.fed_prompts), 1)

                # Subcase A: Subprocess restart -> PID changes 4001 -> 4099 -> stale receipt MUST fail closed!
                eng_a.proc = types.SimpleNamespace(pid=4099, poll=lambda: None)
                cli.send(json.dumps({"type": "response.create"}))
                done_pid, _ = self._ws_recv_until(cli, {"response.done"})
                self.assertEqual(done_pid["response"]["status"], "failed")
                self.assertEqual(len(eng_a.fed_prompts), 1)  # ZERO stale row IDs sent!

                # Subcase B: Generation/reset bump -> recovery_resets 0 -> 1 -> stale receipt MUST fail closed!
                eng_a.proc = types.SimpleNamespace(pid=4001, poll=lambda: None)
                eng_a.recovery_resets = 1
                cli.send(json.dumps({"type": "response.create"}))
                done_gen, _ = self._ws_recv_until(cli, {"response.done"})
                self.assertEqual(done_gen["response"]["status"], "failed")
                self.assertEqual(len(eng_a.fed_prompts), 1)  # ZERO stale row IDs sent!

                # After explicit video reset + fresh frame on new generation, next turn succeeds cleanly!
                cli.send(json.dumps({"type": "input_video_buffer.reset"}))
                self._ws_recv_until(cli, {"input_video_buffer.reset"})
                cli.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 6, "height": 6, "timestamp_ms": 200,
                    "rgb_base64": base64.b64encode(_make_rgb(6, 6, 31)).decode("ascii"),
                }))
                proc_new, _ = self._ws_recv_until(cli, {"input_video_buffer.processed"})
                self.assertEqual(proc_new["commit_receipt"]["worker_generation"], 1)
                new_fid = proc_new["commit_receipt"]["metadata"]["first_id"]
                self.assertNotEqual(new_fid, 300000)

                cli.send(json.dumps({"type": "response.create"}))
                done_new, _ = self._ws_recv_until(cli, {"response.done"})
                self.assertEqual(done_new["response"]["status"], "completed")
                self.assertEqual(len(eng_a.fed_prompts), 2)
                self.assertIn(new_fid, eng_a.fed_prompts[1])
                self.assertNotIn(300000, eng_a.fed_prompts[1])
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            eng_a.close_attached()
            us._close_worker_shm_ring(eng_a, send_close=False)
            voice.close()

    def test_5_mid_encode_clear_and_reset_before_publication_race_zero_commit_and_tokens(self) -> None:
        tok = _MiniCpmO55MockTokenizer()

        # Subcase A: clear() fires right AFTER encode_frame() finishes on worker and BEFORE prefill/publication!
        # Subcase B: reset() fires right AFTER prefill_frame() returns and BEFORE atomic commit publication!
        for race_point, ws_cmd, ws_ack in (
            ("after_encode", "input_video_buffer.clear", "input_video_buffer.cleared"),
            ("after_prefill", "input_video_buffer.reset", "input_video_buffer.reset"),
        ):
            with self.subTest(race_point=race_point):
                voice = _MockVoiceMiniServer()
                rep_a, eng_a = self._make_replica(0, worker_id="mco-race", pid=5001, first_id=300000)
                real_pool = us.ReplicaPool([rep_a])
                gate_reached = threading.Event()
                gate_release = threading.Event()

                def gated_factory(sid: str):
                    adapter = us.MiniCpmOEngineVideoAdapter(session_id=sid, engine=eng_a, tok=tok)
                    orig_enc = adapter.encode_frame
                    orig_pre = adapter.prefill_frame

                    def wrapped_enc(frame, decision):
                        res = orig_enc(frame, decision)
                        if race_point == "after_encode":
                            gate_reached.set()
                            gate_release.wait(timeout=5.0)
                        return res

                    def wrapped_pre(encoded_pic, frame, decision):
                        res = orig_pre(encoded_pic, frame, decision)
                        if race_point == "after_prefill":
                            gate_reached.set()
                            gate_release.wait(timeout=5.0)
                        return res

                    return ovp.OmniVideoCallbacks(
                        encode_frame=wrapped_enc,
                        prefill_frame=wrapped_pre,
                        session_id=sid,
                        on_reset=adapter.on_reset,
                        on_close=adapter.on_close,
                    )

                httpd, th, addr = self._start_pool_server(
                    real_pool, voice_url=voice.url, omni_video_pipeline_factory=gated_factory
                )
                try:
                    with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli:
                        self._ws_recv_until(cli, {"session.created"})
                        cli.send(json.dumps({
                            "type": "input_video_buffer.append",
                            "width": 6, "height": 6, "timestamp_ms": 100,
                            "rgb_base64": base64.b64encode(_make_rgb(6, 6, 40)).decode("ascii"),
                        }))
                        self._ws_recv_until(cli, {"input_video_buffer.appended"})
                        # Wait deterministically until worker thread finished encode/prefill and paused!
                        self.assertTrue(gate_reached.wait(timeout=5.0))

                        # Fire clear/reset BEFORE publication can proceed!
                        cli.send(json.dumps({"type": ws_cmd}))
                        self._ws_recv_until(cli, {ws_ack})
                        gate_release.set()

                        # Run a text turn -> verify ZERO committed/processed events and ZERO visual tokens!
                        cli.send(json.dumps({
                            "type": "conversation.item.create",
                            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Post-race turn"}]},
                        }))
                        _, evs_item = self._ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
                        cli.send(json.dumps({"type": "response.create"}))
                        done, evs_turn = self._ws_recv_until(cli, {"response.done"})
                        self.assertEqual(done["response"]["status"], "completed")
                        all_after = evs_item + evs_turn
                        self.assertFalse(
                            any(e["type"] in ("input_video_buffer.committed", "input_video_buffer.processed")
                                for e in all_after),
                            f"Stale commit emitted after {ws_cmd}: {[e['type'] for e in all_after]}",
                        )
                        self.assertEqual(len(eng_a.fed_prompts), 1)
                        self.assertNotIn(_MCO_ID_IMAGE, eng_a.fed_prompts[0])
                        self.assertNotIn(300000, eng_a.fed_prompts[0])
                finally:
                    gate_release.set()
                    httpd.shutdown()
                    th.join(timeout=3.0)
                    httpd.server_close()
                    eng_a.close_attached()
                    us._close_worker_shm_ring(eng_a, send_close=False)
                    voice.close()

        # Also prove multi-replica pool lacking acquire_pinned fails closed on omni_video_streaming!
        rep_x, eng_x = self._make_replica(0, worker_id="mco-x", pid=6001)
        rep_y, eng_y = self._make_replica(1, worker_id="mco-y", pid=6002)
        unpinned_pool = types.SimpleNamespace(
            primary=rep_x,
            replicas=(rep_x, rep_y),
            health_summary=lambda: {
                "ready_replicas": 2,
                "replicas": 2,
                "capabilities": dict(eng_x.capabilities),
                "replica_status": [{"ready": True}, {"ready": True}],
            },
        )
        self.assertFalse(us._pool_supports_pinned_video_ownership(unpinned_pool))
        self.assertTrue(us._pool_supports_pinned_video_ownership(us.ReplicaPool([rep_x, rep_y])))


# ---------------------------------------------------------------------------
# 3e. Wave CZ (#796): Same-Worker Picture-Row Eviction & Bridge Lock Race
# ---------------------------------------------------------------------------

class WaveCZEvictionLifetimeAndBridgeLockRaceTests(unittest.TestCase):
    """Seals the 19:35Z #796 same-worker picture-row LRU eviction lifetime bug & after-process bridge lock race."""

    def _make_tiny_cache_replica(
        self,
        *,
        worker_id: str = "mco-evict",
        pid: int = 7001,
        first_id: int = 300000,
        picture_host_cache_bytes: int = 200 * 1024,
        picture_row_bytes: int = 1024,
        max_owned_frame_bytes: int | None = None,
        shm_ring: bool = True,
    ) -> tuple[Any, _InMemoryPipeEngineWorker]:
        tok = _MiniCpmO55MockTokenizer()
        worker = _InMemoryPipeEngineWorker(
            vision_framing="minicpmo5",
            shm_ring=shm_ring,
            vision_chunks=True,
            max_slice_nums=True,
            full_chunks=(66, 64),  # 130 rows * 1024 B = 130 KiB => fits 1 frame in 200 KiB cap, 2nd frame evicts 1st!
            overview_chunks=(66,),
            picture_host_cache_bytes=picture_host_cache_bytes,
            picture_row_bytes=picture_row_bytes,
            fail_on_evicted_prompt_id=True,
        )
        worker.worker_id = worker_id
        worker.worker_generation = 0
        worker.proc = types.SimpleNamespace(pid=pid, poll=lambda: None)
        worker.ready = True
        worker._picture_id_base = first_id
        worker._next_first_id = first_id
        if max_owned_frame_bytes is not None:
            worker.omni_video_max_owned_frame_bytes = max_owned_frame_bytes

        class _ReplicaStub:
            def __init__(self, eng: _InMemoryPipeEngineWorker) -> None:
                self.index = 0
                self.engine = eng
                self.scheduler = None
                self.card = 0
                self.in_flight = 0
                self.requests_total = 0
                self.tokens_generated = 0
                self.prefixes: OrderedDict = OrderedDict()

            def generate_with_reason(
                self,
                prompt_ids: list[int],
                max_tokens: int,
                stop_ids: list[int],
                on_token,
                *,
                cancel_event: threading.Event,
                sampling=None,
                on_tx_id=None,
                prepare_prompt_locked=None,
            ):
                _ = (max_tokens, stop_ids, cancel_event, sampling)
                with self.engine.lock:
                    if prepare_prompt_locked is not None:
                        prompt_ids = prepare_prompt_locked(prompt_ids)
                    self.engine.validate_prompt_ids(prompt_ids)
                    self.engine.fed_prompts.append(list(prompt_ids))
                if callable(on_tx_id):
                    on_tx_id(1)
                for tid in tok.encode("Ok.", parse_special=False):
                    on_token(tid)
                return 3, "stop"

        return _ReplicaStub(worker), worker

    def _start_pool_server(
        self,
        real_pool: Any,
        *,
        voice_url: str,
        omni_video_pipeline_factory: Any = None,
    ) -> tuple[Any, threading.Thread, str]:
        tok = _MiniCpmO55MockTokenizer()
        handler_cls = us.make_http_handler(
            pool=real_pool,
            tok=tok,
            tok_mode="hf",
            model_name="MiniCPM-o-5.5",
            card_groups=["0"],
            default_card=0,
            voice_server=voice_url,
            omni_video_pipeline_factory=omni_video_pipeline_factory,
        )

        class _Server(http.server.ThreadingHTTPServer):
            daemon_threads = False

        httpd = _Server(("127.0.0.1", 0), handler_cls)
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        th.start()
        return httpd, th, f"127.0.0.1:{httpd.server_address[1]}"

    @staticmethod
    def _ws_recv_until(client: ws.WebSocket, stop_types: set[str], max_msgs: int = 40) -> tuple[dict, list[dict]]:
        seen: list[dict] = []
        for _ in range(max_msgs):
            ev = json.loads(client.recv(5.0))
            seen.append(ev)
            if ev["type"] in stop_types:
                return ev, seen
        raise AssertionError(f"Did not receive {stop_types}; saw {[e['type'] for e in seen]}")

    def test_1_same_worker_tiny_host_cache_eviction_reregisters_owned_pixels_and_never_injects_evicted_ids(self) -> None:
        """Session B AND stateless HTTP requests LRU-evict Session A on the same worker -> clean re-registration!"""
        voice = _MockVoiceMiniServer()
        rep, eng = self._make_tiny_cache_replica(worker_id="mco-evict-ok", pid=7001, first_id=300000)
        real_pool = us.ReplicaPool([rep])
        httpd, th, addr = self._start_pool_server(real_pool, voice_url=voice.url)
        try:
            with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli_a, \
                    ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli_b:
                self._ws_recv_until(cli_a, {"session.created"})
                self._ws_recv_until(cli_b, {"session.created"})

                # 1. Session A commits Frame A -> resident at old_id=300000
                cli_a.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 8, "height": 8, "timestamp_ms": 100,
                    "rgb_base64": base64.b64encode(_make_rgb(8, 8, 11)).decode("ascii"),
                }))
                proc_a, _ = self._ws_recv_until(cli_a, {"input_video_buffer.processed"})
                meta_a = proc_a["commit_receipt"]["metadata"]
                old_id = meta_a["first_id"]
                key_a = meta_a["picture_key"]
                rows_a = meta_a["total_rows"]
                self.assertEqual(old_id, 300000)
                self.assertIn(old_id, eng._mock_resident_ids)
                self.assertTrue(us._is_worker_picture_resident(eng, picture_key=key_a, first_id=old_id, total_rows=rows_a))

                # 2. Session B shares the EXACT same worker PID & generation and registers Frame B ->
                #    tiny 200 KiB host cache LRU-evicts Session A's old_id=300000!
                cli_b.send(json.dumps({
                    "type": "input_video_buffer.append",
                    "width": 8, "height": 8, "timestamp_ms": 100,
                    "rgb_base64": base64.b64encode(_make_rgb(8, 8, 22)).decode("ascii"),
                }))
                proc_b, _ = self._ws_recv_until(cli_b, {"input_video_buffer.processed"})
                b_id = proc_b["commit_receipt"]["metadata"]["first_id"]
                self.assertNotEqual(b_id, old_id)
                self.assertIn(old_id, eng._mock_evicted_ids)
                self.assertNotIn(old_id, eng._mock_resident_ids)
                self.assertFalse(us._is_worker_picture_resident(eng, picture_key=key_a, first_id=old_id, total_rows=rows_a))

                # 3. Session A Turn 1: detects eviction, re-registers Session A's owned pixels onto pinned worker,
                #    receives fresh new_id != old_id, and injects ONLY new_id (mock worker asserts ZERO evicted IDs!).
                cmds_before_turn1 = len(eng.commands)
                cli_a.send(json.dumps({
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn after Session B eviction"}]},
                }))
                self._ws_recv_until(cli_a, {"conversation.item.created", "conversation.item.added"})
                cli_a.send(json.dumps({"type": "response.create"}))
                done1, _ = self._ws_recv_until(cli_a, {"response.done"})
                self.assertEqual(done1["response"]["status"], "completed")
                self.assertEqual(eng.evicted_row_id_violations, [])
                # Exactly one re-registration IS command ran for Turn 1!
                rereg_cmds_1 = [c for c in eng.commands[cmds_before_turn1:] if c.startswith(("IS ", "I "))]
                self.assertEqual(len(rereg_cmds_1), 1)
                prompt1 = eng.fed_prompts[-1]
                self.assertNotIn(old_id, prompt1)
                self.assertNotIn(b_id, prompt1)
                self.assertIn(_MCO_ID_IMAGE, prompt1)
                self.assertIn(_MCO_ID_SLICE, prompt1)
                new_id = next(tid for tid in prompt1 if tid >= 300000)
                self.assertNotEqual(new_id, old_id)
                self.assertIn(new_id, eng._mock_resident_ids)

                # 4. Session A Turn 2 while new_id is STILL resident -> zero extra I/IS round-trip!
                cmds_before_turn2 = len(eng.commands)
                cli_a.send(json.dumps({"type": "response.create"}))
                done2, _ = self._ws_recv_until(cli_a, {"response.done"})
                self.assertEqual(done2["response"]["status"], "completed")
                self.assertEqual([c for c in eng.commands[cmds_before_turn2:] if c.startswith(("IS ", "I "))], [])
                prompt2 = eng.fed_prompts[-1]
                self.assertIn(new_id, prompt2)
                self.assertNotIn(old_id, prompt2)

                # 5. Stateless HTTP single-image registration on the SAME worker evicts Session A's new_id!
                http_pic = us._register_image(eng, (8, 8, _make_rgb(8, 8, 77)))
                self.assertTrue(len(http_pic) > 0)
                self.assertIn(new_id, eng._mock_evicted_ids)
                self.assertNotIn(new_id, eng._mock_resident_ids)

                # 6. Session A Turn 3 detects HTTP-caused eviction -> cleanly re-registers -> newest_id only!
                cli_a.send(json.dumps({"type": "response.create"}))
                done3, _ = self._ws_recv_until(cli_a, {"response.done"})
                self.assertEqual(done3["response"]["status"], "completed")
                self.assertEqual(eng.evicted_row_id_violations, [])
                prompt3 = eng.fed_prompts[-1]
                self.assertNotIn(old_id, prompt3)
                self.assertNotIn(new_id, prompt3)
                newest_id = next(tid for tid in prompt3 if tid >= 300000)
                self.assertNotIn(newest_id, (old_id, new_id))
                self.assertIn(newest_id, eng._mock_resident_ids)
        finally:
            httpd.shutdown()
            th.join(timeout=3.0)
            httpd.server_close()
            eng.close_attached()
            us._close_worker_shm_ring(eng, send_close=False)
            voice.close()

    def test_2_same_worker_eviction_fails_closed_when_owned_pixels_over_budget_or_dropped(self) -> None:
        """When evicted frame's owned RGB pixels exceed budget or were dropped, turn fails closed with 0 evicted IDs."""
        tok = _MiniCpmO55MockTokenizer()
        for mode in ("over_budget", "dropped_pixels"):
            with self.subTest(mode=mode):
                voice = _MockVoiceMiniServer()
                cap_owned = 64 if mode == "over_budget" else 1024 * 1024
                rep, eng = self._make_tiny_cache_replica(
                    worker_id=f"mco-evict-fail-{mode}",
                    pid=7101,
                    first_id=300000,
                    max_owned_frame_bytes=cap_owned,
                )
                real_pool = us.ReplicaPool([rep])
                created_adapters: list[Any] = []

                def track_factory(sid: str):
                    ad = us.MiniCpmOEngineVideoAdapter(session_id=sid, engine=eng, tok=tok)
                    created_adapters.append(ad)
                    return ad.as_callbacks()

                httpd, th, addr = self._start_pool_server(
                    real_pool, voice_url=voice.url, omni_video_pipeline_factory=track_factory
                )
                try:
                    with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli_a, \
                            ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli_b:
                        self._ws_recv_until(cli_a, {"session.created"})
                        self._ws_recv_until(cli_b, {"session.created"})

                        # Session A commits 8x8 RGB frame (192 bytes > 64 bytes in over_budget mode)
                        cli_a.send(json.dumps({
                            "type": "input_video_buffer.append",
                            "width": 8, "height": 8, "timestamp_ms": 100,
                            "rgb_base64": base64.b64encode(_make_rgb(8, 8, 33)).decode("ascii"),
                        }))
                        proc_a, _ = self._ws_recv_until(cli_a, {"input_video_buffer.processed"})
                        old_id = proc_a["commit_receipt"]["metadata"]["first_id"]
                        if mode == "dropped_pixels":
                            for ad in created_adapters:
                                ad.drop_owned_pixels()

                        # Session B evicts Session A's old_id from the shared worker's tiny host cache
                        cli_b.send(json.dumps({
                            "type": "input_video_buffer.append",
                            "width": 8, "height": 8, "timestamp_ms": 100,
                            "rgb_base64": base64.b64encode(_make_rgb(8, 8, 44)).decode("ascii"),
                        }))
                        self._ws_recv_until(cli_b, {"input_video_buffer.processed"})
                        self.assertIn(old_id, eng._mock_evicted_ids)

                        # Session A's turn MUST expire fail-closed and NEVER submit evicted old_id to prefill!
                        cli_a.send(json.dumps({
                            "type": "conversation.item.create",
                            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Should fail closed"}]},
                        }))
                        self._ws_recv_until(cli_a, {"conversation.item.created", "conversation.item.added"})
                        cli_a.send(json.dumps({"type": "response.create"}))
                        done_fail, _ = self._ws_recv_until(cli_a, {"response.done"})
                        self.assertEqual(done_fail["response"]["status"], "failed")
                        self.assertEqual(eng.fed_prompts, [])
                        self.assertEqual(eng.evicted_row_id_violations, [])
                finally:
                    httpd.shutdown()
                    th.join(timeout=3.0)
                    httpd.server_close()
                    eng.close_attached()
                    us._close_worker_shm_ring(eng, send_close=False)
                    voice.close()

    def test_3_after_process_frame_before_event_bridge_lock_race_zero_commit_and_tokens(self) -> None:
        """Exact window AFTER process_frame() returns committed=True and BEFORE _video_loop() acquires _section()."""
        for ws_cmd, ws_ack in (
            ("input_video_buffer.clear", "input_video_buffer.cleared"),
            ("input_video_buffer.reset", "input_video_buffer.reset"),
        ):
            with self.subTest(ws_cmd=ws_cmd):
                voice = _MockVoiceMiniServer()
                rep, eng = self._make_tiny_cache_replica(
                    worker_id=f"mco-bridge-race-{ws_ack}",
                    pid=7201,
                    first_id=300000,
                    picture_host_cache_bytes=16 * 1024 * 1024,
                )
                real_pool = us.ReplicaPool([rep])
                after_process_reached = threading.Event()
                release_before_section = threading.Event()
                observed_committed_return: list[bool] = []
                orig_process_frame = ovp.OmniVideoStreamSession.process_frame

                def paused_after_process_frame(sess_self, frame, **kwargs):
                    res = orig_process_frame(sess_self, frame, **kwargs)
                    if res.committed and res.commit_receipt is not None and not after_process_reached.is_set():
                        observed_committed_return.append(True)
                        # Pause deterministically AFTER process_frame() committed & returned,
                        # and STRICTLY BEFORE _video_loop() acquires self._section() to emit events!
                        after_process_reached.set()
                        release_before_section.wait(timeout=5.0)
                    return res

                httpd, th, addr = self._start_pool_server(real_pool, voice_url=voice.url)
                try:
                    with mock.patch.object(ovp.OmniVideoStreamSession, "process_frame", paused_after_process_frame):
                        with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli:
                            self._ws_recv_until(cli, {"session.created"})
                            cli.send(json.dumps({
                                "type": "input_video_buffer.append",
                                "width": 6, "height": 6, "timestamp_ms": 100,
                                "rgb_base64": base64.b64encode(_make_rgb(6, 6, 55)).decode("ascii"),
                            }))
                            self._ws_recv_until(cli, {"input_video_buffer.appended"})
                            # Confirm process_frame() ALREADY committed and returned, and _video_loop() is paused before _section()!
                            self.assertTrue(after_process_reached.wait(timeout=5.0))
                            self.assertEqual(observed_committed_return, [True])

                            # Fire clear/reset while _video_loop() is paused between process_frame() return and _section()!
                            cli.send(json.dumps({"type": ws_cmd}))
                            self._ws_recv_until(cli, {ws_ack})
                            release_before_section.set()

                            # Run next turn -> ZERO committed/processed events emitted and ZERO visual tokens leaked!
                            cli.send(json.dumps({
                                "type": "conversation.item.create",
                                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Post-lock-race turn"}]},
                            }))
                            _, evs_item = self._ws_recv_until(cli, {"conversation.item.created", "conversation.item.added"})
                            cli.send(json.dumps({"type": "response.create"}))
                            done, evs_turn = self._ws_recv_until(cli, {"response.done"})
                            self.assertEqual(done["response"]["status"], "completed")

                            all_after = evs_item + evs_turn
                            self.assertFalse(
                                any(e["type"] in ("input_video_buffer.committed", "input_video_buffer.processed")
                                    for e in all_after),
                                f"Stale committed/processed event leaked after {ws_cmd}: {[e['type'] for e in all_after]}",
                            )
                            self.assertEqual(len(eng.fed_prompts), 1)
                            self.assertNotIn(_MCO_ID_IMAGE, eng.fed_prompts[0])
                            self.assertNotIn(300000, eng.fed_prompts[0])
                finally:
                    release_before_section.set()
                    httpd.shutdown()
                    th.join(timeout=3.0)
                    httpd.server_close()
                    eng.close_attached()
                    us._close_worker_shm_ring(eng, send_close=False)
                    voice.close()


# ---------------------------------------------------------------------------
# 3f. Wave DB (#796): Atomic Wire+Shadow Registration & Locked Prefill Validation
# ---------------------------------------------------------------------------

class WaveDBShadowTrackerOrderingAndPrefillLockTests(unittest.TestCase):
    """Seals the 19:50Z #796 shadow-tracker inversion race & prompt()-to-F TOCTOU window."""

    def test_1_concurrent_ia_ib_interleaving_preserves_native_vs_shadow_lru_order(self) -> None:
        """Concurrent I(A) & I(B) (and SHM IS(A) & HTTP I(B)) on a 1-picture cache cannot invert LRU order."""
        tok = _MiniCpmO55MockTokenizer()
        for scenario in ("http_i_vs_http_i", "realtime_shm_vs_http_i"):
            with self.subTest(scenario=scenario):
                use_shm = scenario == "realtime_shm_vs_http_i"
                worker = _InMemoryPipeEngineWorker(
                    vision_framing="minicpmo5",
                    shm_ring=use_shm,
                    vision_chunks=True,
                    max_slice_nums=True,
                    full_chunks=(66, 64),  # 130 rows * 1024 B = 130 KiB => 1-picture cache under 200 KiB cap!
                    overview_chunks=(66,),
                    picture_host_cache_bytes=200 * 1024,
                    picture_row_bytes=1024,
                    fail_on_evicted_prompt_id=True,
                )
                worker.worker_id = f"mco-order-{scenario}"
                worker.worker_generation = 0
                worker.proc = types.SimpleNamespace(pid=8001, poll=lambda: None)
                worker.ready = True
                worker._picture_id_base = 300000
                worker._next_first_id = 300000

                wire_order: list[int] = []
                shadow_order: list[int] = []
                a_at_shadow = threading.Event()
                release_a_shadow = threading.Event()
                b_started = threading.Event()
                b_wire_entered = threading.Event()
                orig_write_all = worker._write_all
                orig_record = us._record_worker_picture_residency
                a_key_holder: list[int] = []
                errors: list[BaseException] = []
                results: dict[str, Any] = {}

                def tracked_write_all(data: bytes) -> None:
                    line = data.decode("utf-8", errors="replace").strip()
                    parts = line.split()
                    if parts and parts[0] in ("I", "IS"):
                        k = int(parts[1])
                        wire_order.append(k)
                        if a_key_holder and k != a_key_holder[0]:
                            b_wire_entered.set()
                    orig_write_all(data)

                worker._write_all = tracked_write_all

                def paused_record(eng, picture_key, first_id, total_rows, *, cached=False):
                    if eng is worker and not a_key_holder:
                        a_key_holder.append(picture_key)
                        a_at_shadow.set()
                        # Hold Thread A right before updating shadow state while Thread B tries to run I(B)!
                        release_a_shadow.wait(timeout=5.0)
                    shadow_order.append(picture_key)
                    return orig_record(eng, picture_key, first_id, total_rows, cached=cached)

                adapter = (
                    us.MiniCpmOEngineVideoAdapter(session_id="sess_db_order", engine=worker, tok=tok)
                    if use_shm
                    else None
                )
                try:
                    with mock.patch.object(us, "_record_worker_picture_residency", paused_record):
                        def run_a() -> None:
                            try:
                                if use_shm:
                                    frame = ovp.VideoFrame(
                                        frame_seq=1, timestamp_ms=100, width=8, height=8,
                                        rgb_bytes=_make_rgb(8, 8, 11),
                                    )
                                    dec = ovp.FrameScheduleDecision(
                                        frame_seq=1, timestamp_ms=100, policy="full",
                                        max_slice_nums=9, estimated_visual_tokens=578,
                                        scope_label="fresh_full_detail", session_scope="full",
                                        fidelity_class="lossless_full", is_fresh_full_detail=True,
                                        is_hd_frame=True,
                                    )
                                    enc = adapter.encode_frame(frame, dec)
                                    results["a"] = (enc["picture_key"], enc["first_id"], enc["total_rows"])
                                else:
                                    pic_a = us._register_image(worker, (8, 8, _make_rgb(8, 8, 11)))
                                    results["a"] = (pic_a.key, int(pic_a[0]), len(pic_a))
                            except BaseException as exc:
                                errors.append(exc)

                        def run_b() -> None:
                            try:
                                b_started.set()
                                pic_b = us._register_image(worker, (8, 8, _make_rgb(8, 8, 22)))
                                results["b"] = (pic_b.key, int(pic_b[0]), len(pic_b))
                            except BaseException as exc:
                                errors.append(exc)

                        th_a = threading.Thread(target=run_a, daemon=True)
                        th_a.start()
                        # Wait deterministically until Thread A finished wire I(A)/IS(A) and entered shadow publish!
                        self.assertTrue(a_at_shadow.wait(timeout=5.0))

                        # Spawn Thread B trying to run I(B) while Thread A has not yet recorded A in shadow tracker!
                        th_b = threading.Thread(target=run_b, daemon=True)
                        th_b.start()
                        self.assertTrue(b_started.wait(timeout=5.0))
                        # Because worker.lock serializes wire+shadow atomically, Thread B MUST NOT enter wire I(B)!
                        self.assertFalse(
                            b_wire_entered.wait(timeout=0.05),
                            "Thread B entered wire I(B) before Thread A published A to shadow tracker!",
                        )

                        # Release Thread A -> finishes shadow publish + releases worker.lock -> Thread B runs cleanly!
                        release_a_shadow.set()
                        th_a.join(timeout=5.0)
                        th_b.join(timeout=5.0)
                        self.assertFalse(th_a.is_alive())
                        self.assertFalse(th_b.is_alive())
                        self.assertEqual(errors, [])

                    key_a, fid_a, rows_a = results["a"]
                    key_b, fid_b, rows_b = results["b"]
                    self.assertNotEqual(key_a, key_b)
                    # Wire order == Shadow order (zero inversion!)
                    self.assertEqual(wire_order, [key_a, key_b])
                    self.assertEqual(shadow_order, [key_a, key_b])
                    # Native cache residency == Shadow tracker residency (ONLY B resident, A evicted!)
                    self.assertEqual(list(worker._mock_host_cache.keys()), [key_b])
                    self.assertEqual(us._engine_picture_cache_tracker(worker).stats()["resident_keys"], [key_b])
                    self.assertFalse(
                        us._is_worker_picture_resident(worker, picture_key=key_a, first_id=fid_a, total_rows=rows_a)
                    )
                    self.assertTrue(
                        us._is_worker_picture_resident(worker, picture_key=key_b, first_id=fid_b, total_rows=rows_b)
                    )
                    self.assertIn(fid_a, worker._mock_evicted_ids)
                    self.assertIn(fid_b, worker._mock_resident_ids)
                finally:
                    release_a_shadow.set()
                    if adapter is not None:
                        adapter.on_close("sess_db_order")
                    worker.close_attached()
                    us._close_worker_shm_ring(worker, send_close=False)

    def _make_real_engine_worker_for_locked_prefill(
        self,
        *,
        supports_cancel: bool,
        max_owned_frame_bytes: int | None = None,
    ) -> tuple[us.EngineWorker, list[str], dict[str, Any]]:
        """Construct a genuine universal_server.EngineWorker backed by an in-memory 1-picture mock pipe."""
        ew = object.__new__(us.EngineWorker)
        ew.lock = threading.Lock()
        ew._tx_lock = threading.RLock()
        ew._tx_seq = 0
        ew._active_tx = 0
        ew._cancel_sent = False
        ew._cancel_write_failed = False
        ew._drain_timeout = 5.0
        ew._drain_deadline = None
        ew._stall_timeout = 30.0
        ew._prefill_stall_timeout = 30.0
        ew._reply_timeout_override = None
        ew._reply_phase = ""
        ew._reply_command = ""
        ew._json_active = False
        ew._sampling_active = False
        ew._rx_buf = bytearray()
        ew.arch = "qwen35moe"
        ew.mode = "balanced"
        ew.kv = "f16"
        ew.tp = 1
        ew.mtp = 0
        ew.has_g2 = True
        ew.supports_cancel = supports_cancel
        ew.supports_sampling = False
        ew.supports_json_schema = False
        ew.supports_prefix_ckpt = False
        ew.supports_vision = True
        ew.supports_max_slice_nums = True
        ew.supports_shm_ring = False
        ew._vision_shm_ring = None
        ew._vision_shm_ring_failed = False
        ew.native_text_chat = ""
        ew.recovery_resets = 0
        ew.slots = 1
        ew.ctx = 8192
        ew.eos_id = _MCO_ID_IM_END
        ew.vision = "mmproj-minicpmo55.gguf"
        ew.model_path = "MiniCPM-o-5_5-Q4_K_M.gguf"
        ew.vision_framing = "minicpmo5"
        ew.capabilities = {
            "vision": "1",
            "vision_chunks": "1",
            "vision_framing": "minicpmo5",
            "max_slice_nums": "1",
            "shm_ring": "0",
        }
        ew.broken = False
        ew.ready = True
        ew.worker_id = f"real-ew-cancel={int(supports_cancel)}"
        ew.worker_generation = 0
        ew.proc = types.SimpleNamespace(pid=8200 + int(supports_cancel), poll=lambda: None)
        ew.picture_host_cache_bytes = 200 * 1024
        ew.picture_row_bytes = 1024
        if max_owned_frame_bytes is not None:
            ew.omni_video_max_owned_frame_bytes = max_owned_frame_bytes

        wire_cmds: list[str] = []
        state: dict[str, Any] = {
            "replies": [],
            "next_first_id": 300000,
            "host_cache": OrderedDict(),
            "host_bytes": 0,
            "resident_ids": set(),
            "evicted_ids": set(),
            "fed_prompts": [],
            "evicted_violations": [],
        }

        def handle_line(line: str) -> None:
            wire_cmds.append(line)
            parts = line.split()
            op = parts[0]
            if op == "R":
                state["replies"].append(b"@@OK\n")
            elif op == "I":
                key = int(parts[1])
                chunks = (66, 64)
                rows = sum(chunks)
                existing = state["host_cache"].get(key)
                if existing is not None and existing[1] == rows:
                    first = existing[0]
                    state["host_cache"].move_to_end(key)
                    cached_s = " cached"
                else:
                    first = state["next_first_id"]
                    state["next_first_id"] += rows
                    eb = rows * 1024
                    state["host_cache"][key] = (first, rows, eb)
                    state["host_bytes"] += eb
                    for rid in range(first, first + rows):
                        state["resident_ids"].add(rid)
                        state["evicted_ids"].discard(rid)
                    while state["host_bytes"] > 200 * 1024 and len(state["host_cache"]) > 1:
                        _, (ef, er, eb2) = state["host_cache"].popitem(last=False)
                        state["host_bytes"] = max(0, state["host_bytes"] - eb2)
                        for rid in range(ef, ef + er):
                            state["resident_ids"].discard(rid)
                            state["evicted_ids"].add(rid)
                    cached_s = ""
                state["replies"].append(
                    f"@@IMG {key} {rows} {first} 0.010{cached_s} chunks=66,64\n".encode("ascii")
                )
            elif op in ("F", "KP"):
                pids = [int(t) for t in parts[1:]]
                for tid in pids:
                    if tid in state["evicted_ids"] or (tid >= 300000 and tid not in state["resident_ids"]):
                        state["evicted_violations"].append(tid)
                        raise AssertionError(f"Real EngineWorker received evicted row ID {tid} in {op}!")
                state["fed_prompts"].append(pids)
                state["replies"].append(f"@@FED {len(pids)} {_MCO_ID_IM_END} 1.0\n".encode("ascii"))
            elif op in ("G", "G2"):
                ok_tid = _MiniCpmO55MockTokenizer().encode("Ok", parse_special=False)[0]
                state["replies"].append(f"@@TOK {ok_tid}\n".encode("ascii"))
                state["replies"].append(b"@@DONE 1 1.0\n")
            else:
                raise AssertionError(f"Unexpected wire command on real EngineWorker mock pipe: {line!r}")

        def write_all(data: bytes) -> None:
            for raw_ln in data.decode("ascii").splitlines():
                ln = raw_ln.strip()
                if ln:
                    handle_line(ln)

        ew._write_all = write_all
        ew._write_all_guarded = write_all
        ew._readline_bytes = lambda: state["replies"].pop(0)
        ew._read_lines_batch = lambda: [state["replies"].pop(0).strip()]
        return ew, wire_cmds, state

    def test_2_concurrent_ib_between_prompt_and_consuming_f_re_registers_or_fails_closed_under_worker_lock(self) -> None:
        """I(B) evicting A AFTER prompt() returns and BEFORE consuming F/KP acquires worker.lock."""
        tok = _MiniCpmO55MockTokenizer()

        # Part A: Full E2E /v1/realtime server — pause right AFTER _RealtimeTurn.prompt() returns!
        for mode in ("owned_retained", "owned_over_budget", "owned_dropped"):
            with self.subTest(part="e2e_realtime", mode=mode):
                voice = _MockVoiceMiniServer()
                cap_owned = 64 if mode == "owned_over_budget" else 1024 * 1024
                rep, eng = WaveCZEvictionLifetimeAndBridgeLockRaceTests()._make_tiny_cache_replica(
                    worker_id=f"mco-toctou-{mode}",
                    pid=8101,
                    first_id=300000,
                    max_owned_frame_bytes=cap_owned,
                )
                real_pool = us.ReplicaPool([rep])
                created_adapters: list[Any] = []

                def track_factory(sid: str):
                    ad = us.MiniCpmOEngineVideoAdapter(session_id=sid, engine=eng, tok=tok)
                    created_adapters.append(ad)
                    return ad.as_callbacks()

                after_prompt = threading.Event()
                release_after_prompt = threading.Event()
                orig_prompt = us._RealtimeTurn.prompt

                def paused_prompt(turn_self, messages):
                    res = orig_prompt(turn_self, messages)
                    if not after_prompt.is_set():
                        after_prompt.set()
                        release_after_prompt.wait(timeout=5.0)
                    return res

                httpd, th, addr = WaveCZEvictionLifetimeAndBridgeLockRaceTests()._start_pool_server(
                    real_pool, voice_url=voice.url, omni_video_pipeline_factory=track_factory
                )
                try:
                    with ws.ws_connect(f"ws://{addr}/v1/realtime", protocols=("realtime",), timeout=5.0) as cli:
                        WaveCZEvictionLifetimeAndBridgeLockRaceTests._ws_recv_until(cli, {"session.created"})
                        cli.send(json.dumps({
                            "type": "input_video_buffer.append",
                            "width": 8, "height": 8, "timestamp_ms": 100,
                            "rgb_base64": base64.b64encode(_make_rgb(8, 8, 61)).decode("ascii"),
                        }))
                        proc, _ = WaveCZEvictionLifetimeAndBridgeLockRaceTests._ws_recv_until(
                            cli, {"input_video_buffer.processed"}
                        )
                        old_id = proc["commit_receipt"]["metadata"]["first_id"]
                        key_a = proc["commit_receipt"]["metadata"]["picture_key"]
                        rows_a = proc["commit_receipt"]["metadata"]["total_rows"]
                        self.assertEqual(old_id, 300000)
                        if mode == "owned_dropped":
                            for ad in created_adapters:
                                ad.drop_owned_pixels()

                        with mock.patch.object(us._RealtimeTurn, "prompt", paused_prompt):
                            cli.send(json.dumps({
                                "type": "conversation.item.create",
                                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "TOCTOU turn"}]},
                            }))
                            WaveCZEvictionLifetimeAndBridgeLockRaceTests._ws_recv_until(
                                cli, {"conversation.item.created", "conversation.item.added"}
                            )
                            cli.send(json.dumps({"type": "response.create"}))
                            # Wait deterministically until prompt() ALREADY validated & returned, BEFORE worker.lock!
                            self.assertTrue(after_prompt.wait(timeout=5.0))

                            # Inject concurrent I(B) in the exact TOCTOU gap, evicting A's old_id=300000!
                            pic_b = us._register_image(eng, (8, 8, _make_rgb(8, 8, 62)))
                            self.assertGreater(len(pic_b), 0)
                            self.assertIn(old_id, eng._mock_evicted_ids)
                            self.assertFalse(
                                us._is_worker_picture_resident(eng, picture_key=key_a, first_id=old_id, total_rows=rows_a)
                            )

                            # Resume turn into generate_with_reason() -> acquires worker.lock & runs prepare_prompt_locked!
                            release_after_prompt.set()
                            done, _ = WaveCZEvictionLifetimeAndBridgeLockRaceTests._ws_recv_until(
                                cli, {"response.done"}
                            )

                        self.assertEqual(eng.evicted_row_id_violations, [])
                        if mode == "owned_retained":
                            self.assertEqual(done["response"]["status"], "completed")
                            self.assertEqual(len(eng.fed_prompts), 1)
                            prompt_ids = eng.fed_prompts[0]
                            self.assertNotIn(old_id, prompt_ids)
                            new_id = next(tid for tid in prompt_ids if tid >= 300000)
                            self.assertNotEqual(new_id, old_id)
                            self.assertIn(new_id, eng._mock_resident_ids)
                        else:
                            self.assertEqual(done["response"]["status"], "failed")
                            self.assertEqual(eng.fed_prompts, [])
                finally:
                    release_after_prompt.set()
                    httpd.shutdown()
                    th.join(timeout=3.0)
                    httpd.server_close()
                    eng.close_attached()
                    us._close_worker_shm_ring(eng, send_close=False)
                    voice.close()

        # Part B: REAL production EngineWorker.generate_with_reason (BOTH R/F/G and cancellable KP/G2 paths!)
        for supports_cancel in (False, True):
            for retained in (True, False):
                with self.subTest(part="real_engine_worker", supports_cancel=supports_cancel, retained=retained):
                    ew, wire_cmds, state = self._make_real_engine_worker_for_locked_prefill(
                        supports_cancel=supports_cancel,
                        max_owned_frame_bytes=(1024 * 1024 if retained else 64),
                    )
                    rep = us.ReplicaWorker(index=0, card_spec="0", engine=ew, scheduler=None)
                    real_pool = us.ReplicaPool([rep])
                    binding = (real_pool, 0, tok, "MiniCPM-o-5.5", None, "", "preserve", None, None)

                    adapter = us.MiniCpmOEngineVideoAdapter(
                        session_id=f"sess_real_ew_{int(supports_cancel)}_{int(retained)}",
                        engine=ew,
                        tok=tok,
                    )
                    sess = ovp.OmniVideoStreamSession(adapter.session_id, callbacks=adapter.as_callbacks())
                    after_prompt = threading.Event()
                    release_after_prompt = threading.Event()
                    orig_prompt = us._RealtimeTurn.prompt

                    def paused_real_prompt(turn_self, messages):
                        res = orig_prompt(turn_self, messages)
                        if not after_prompt.is_set():
                            after_prompt.set()
                            release_after_prompt.wait(timeout=5.0)
                        return res

                    try:
                        sess.append_frame(8, 8, _make_rgb(8, 8, 71), timestamp_ms=100)
                        proc = sess.process_frame(sess.drain_next_frame(timeout_s=0.1))
                        old_id = proc.commit_receipt.metadata["first_id"]
                        self.assertEqual(old_id, 300000)

                        messages = [
                            {"role": "system", "content": "[omni_video_context s]", "video_frames": [proc.commit_receipt.to_dict()]},
                            {"role": "user", "content": "Real EngineWorker locked check"},
                        ]
                        turn = us._RealtimeTurn(rep, binding)
                        gen_outcome: dict[str, Any] = {}

                        def run_turn() -> None:
                            try:
                                with mock.patch.object(us._RealtimeTurn, "prompt", paused_real_prompt):
                                    gen_outcome["reason"] = turn.generate(
                                        messages,
                                        on_text=lambda _t: None,
                                        on_tx_id=lambda _id: None,
                                        cancel_event=threading.Event(),
                                        sampling=None,
                                        max_tokens=16,
                                    )
                            except BaseException as exc:
                                gen_outcome["exc"] = exc

                        th = threading.Thread(target=run_turn, daemon=True)
                        th.start()
                        self.assertTrue(after_prompt.wait(timeout=5.0))

                        # Evict A via concurrent I(B) right after prompt() and BEFORE EngineWorker acquires self.lock!
                        us._register_image(ew, (8, 8, _make_rgb(8, 8, 72)))
                        self.assertIn(old_id, state["evicted_ids"])
                        release_after_prompt.set()
                        th.join(timeout=5.0)
                        self.assertFalse(th.is_alive())
                        self.assertEqual(state["evicted_violations"], [])

                        if retained:
                            self.assertNotIn("exc", gen_outcome)
                            self.assertEqual(len(state["fed_prompts"]), 1)
                            fed = state["fed_prompts"][0]
                            self.assertNotIn(old_id, fed)
                            fresh_id = next(tid for tid in fed if tid >= 300000)
                            self.assertNotEqual(fresh_id, old_id)
                            self.assertIn(fresh_id, state["resident_ids"])
                            expected_op = "KP " if supports_cancel else "F "
                            self.assertTrue(any(c.startswith(expected_op) for c in wire_cmds))
                        else:
                            self.assertIsInstance(gen_outcome.get("exc"), us.WorkerUnavailable)
                            self.assertEqual(state["fed_prompts"], [])
                            self.assertFalse(any(c.startswith(("F ", "KP ", "R")) for c in wire_cmds))
                    finally:
                        release_after_prompt.set()
                        sess.close()


# ---------------------------------------------------------------------------
# 4. Static Stdlib-Only & Zero-Sleep Hygiene
# ---------------------------------------------------------------------------

class WaveCLStaticHygieneTests(unittest.TestCase):
    def test_wave_cl_modules_are_stdlib_only_and_zero_sleep(self) -> None:
        allowed_local = {"ws_stdlib", "realtime_bridge", "omni_vision_policy", "vision_shm_ring", ""}
        targets = (
            SERVE_DIR / "vision_shm_ring.py",
            SERVE_DIR / "omni_vision_policy.py",
            SERVE_DIR / "realtime_bridge.py",
            Path(__file__).resolve(),
        )
        for path in targets:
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
                    self.fail(f"{path.name}: forbidden .sleep() call at line {node.lineno}")


if __name__ == "__main__":
    unittest.main()
