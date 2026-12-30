#!/usr/bin/env python3
"""Wave CL (W75M5I-Py + W75M5M-A): Offline tests for Bounded SHM Raw-RGB Ring,
Lazy FfmpegRawVideoReader, Native MiniCPM-o 5.5 Omni Video Streaming Session,
Exact Lossless Temporal Slice Cache, and Opt-In Adaptive/Overview Video Policies.

100% offline, pure Python stdlib, zero GPU, zero real ffmpeg subprocesses, zero time.sleep.
"""
from __future__ import annotations

import ast
import base64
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

        sess = ovp.OmniVideoStreamSession("ws_sess_default")
        try:
            receipt = sess.append_frame(12, 12, _make_rgb(12, 12, 1), timestamp_ms=100)
            self.assertEqual(receipt.decision.policy, ovp.POLICY_FULL)
            self.assertEqual(receipt.decision.max_slice_nums, 9)
            self.assertEqual(receipt.decision.estimated_visual_tokens, 578)
            self.assertTrue(receipt.decision.is_fresh_full_detail)
            self.assertEqual(receipt.decision.scope_label, ovp.SCOPE_FRESH_FULL_DETAIL)
            frame = sess.drain_next_frame(timeout_s=0.1)
            processed = sess.process_frame(frame)
            ovp.validate_no_scope_conflation([processed])
            self.assertTrue(processed.decision.is_fresh_full_detail)
            self.assertEqual(processed.cached_slices, 0)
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
        sess = ovp.OmniVideoStreamSession("ws_screen_share", cfg)
        try:
            # Frame 1: cold miss on all slices -> exact_slice_cache_lossless_cold
            rgb1 = _make_rgb(12, 12, seed=42)
            sess.append_frame(12, 12, rgb1, timestamp_ms=100)
            p1 = sess.process_frame(sess.drain_next_frame(timeout_s=0.1))
            self.assertEqual(p1.cached_slices, 0)
            self.assertEqual(p1.encoded_slices, p1.total_slices)
            self.assertEqual(p1.decision.scope_label, ovp.SCOPE_EXACT_SLICE_CACHE_COLD)
            self.assertFalse(p1.decision.is_fresh_full_detail)

            # Frame 2: identical screen frame -> 100% cache hit -> exact_slice_cache_lossless
            sess.append_frame(12, 12, rgb1, timestamp_ms=200)
            p2 = sess.process_frame(sess.drain_next_frame(timeout_s=0.1))
            self.assertEqual(p2.cached_slices, p2.total_slices)
            self.assertEqual(p2.encoded_slices, 0)
            self.assertEqual(p2.decision.scope_label, ovp.SCOPE_EXACT_SLICE_CACHE_LOSSLESS)
            self.assertFalse(p2.decision.is_fresh_full_detail)

            ovp.validate_no_scope_conflation([p1, p2])
        finally:
            sess.close()

    def test_adaptive_keyframes_ondemand_hd_overview_and_790_scope_guard(self) -> None:
        # Overview policy: always ms=1 (66 tok), overview_ms1, never fresh_full_detail.
        sess_ov = ovp.OmniVideoStreamSession(
            "ws_ov", ovp.OmniVideoPolicyConfig(policy=ovp.POLICY_OVERVIEW)
        )
        try:
            sess_ov.append_frame(12, 12, _make_rgb(12, 12, 1), timestamp_ms=10)
            p_ov = sess_ov.process_frame(sess_ov.drain_next_frame(timeout_s=0.1))
            self.assertEqual(p_ov.decision.max_slice_nums, 1)
            self.assertEqual(p_ov.decision.estimated_visual_tokens, 66)
            self.assertEqual(p_ov.decision.scope_label, ovp.SCOPE_OVERVIEW_MS1)
            self.assertFalse(p_ov.decision.is_fresh_full_detail)
            ovp.validate_no_scope_conflation([p_ov])
        finally:
            sess_ov.close()

        # Adaptive policy: overview frames + periodic keyframes (every 3 frames) + on-demand HD.
        sess_ad = ovp.OmniVideoStreamSession(
            "ws_ad",
            ovp.OmniVideoPolicyConfig(
                policy=ovp.POLICY_ADAPTIVE,
                keyframe_interval_frames=3,
                max_pending_frames=8,
            ),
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
        mco_eng = _FakeShmWorkerEngine(shm_ring=False, vision_framing="minicpmo5")
        self.assertTrue(us.supports_omni_video(mco_eng))

        # MiniCPM-o without vision projector enabled -> False
        mco_novis = _FakeShmWorkerEngine(shm_ring=False, vision_framing="minicpmo5")
        mco_novis.capabilities["vision"] = "0"
        mco_novis.vision = ""
        self.assertFalse(us.supports_omni_video(mco_novis))

        # Standard text/audio Qwen3 worker without vision -> False
        qwen_audio = types.SimpleNamespace(
            arch="qwen3", model_path="Qwen3-4B-Q8_0.gguf", vision="", vision_framing="", capabilities={"vision": "0"}
        )
        self.assertFalse(us.supports_omni_video(qwen_audio))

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
        sess = ovp.OmniVideoStreamSession("ws_bp", cfg, audio_gate=gate)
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

        # 2) supports_video=True -> ordered WS frame append, policy switch, HD trigger, backpressure & TTS yield!
        srv_on, cli_on = _ws_pair()
        tts_started = threading.Event()
        tts_release = threading.Event()
        processed_events: list[dict] = []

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

        def recv_until(target_types: set[str], max_msgs: int = 30) -> dict:
            for _ in range(max_msgs):
                ev = json.loads(cli_on.recv(3.0))
                if ev["type"] == "input_video_buffer.processed":
                    processed_events.append(ev)
                if ev["type"] in target_types:
                    return ev
            raise AssertionError(f"Did not receive any of {target_types}")

        try:
            created = recv_until({"session.created"})
            self.assertEqual(created["session"]["video"]["policy"], "full")
            self.assertEqual(created["session"]["video"]["max_slice_nums"], 9)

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

            self.assertTrue(processed_events)
            last_proc = processed_events[-1]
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
