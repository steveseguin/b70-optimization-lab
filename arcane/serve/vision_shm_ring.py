"""Bounded POSIX/Windows shared-memory raw-RGB24 ring buffer and lazy ffmpeg reader.

Pure Python standard-library implementation (no third-party dependencies, no blocking
sleeps). Provides:
- ``VisionShmRing``: bounded shared-memory ring with explicit little-endian binary
  control header, per-slot descriptors, strict monotonic sequence numbers, explicit
  ownership/completion ACKs, fail-closed attach/publish validation, and idempotent
  resource teardown on Windows 11 and Linux/POSIX.
- Wire protocol capability negotiation and formatting helpers (``SR`` / ``IS`` /
  ``SR_CLOSE`` / ``@@SHM_OK``) with seamless fallback to legacy pipe ``I``.
- ``FfmpegRawVideoReader``: strictly lazy single-decode raw RGB24 video frame reader
  supporting direct binary stream or ``popen_factory`` injection for offline tests.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import math
from multiprocessing import shared_memory
import os
import re
import secrets
import struct
import subprocess
import sys
import threading
import time
from typing import Any, BinaryIO

__all__ = [
    # Binary layout & bounds constants
    "SHM_RING_MAGIC",
    "SHM_RING_VERSION",
    "SHM_RING_NAME_PREFIX",
    "SHM_RING_MAX_NAME_LEN",
    "HEADER_SIZE",
    "SLOT_DESC_SIZE",
    "DEFAULT_SLOT_COUNT",
    "MIN_SLOT_COUNT",
    "MAX_SLOT_COUNT",
    "DEFAULT_SLOT_PAYLOAD_BYTES",
    "MIN_SLOT_PAYLOAD_BYTES",
    "MAX_SLOT_PAYLOAD_BYTES",
    "MAX_FRAME_DIM",
    "RGB24_CHANNELS",
    "MIN_MAX_SLICE_NUMS",
    "MAX_MAX_SLICE_NUMS",
    "DEFAULT_MAX_SLICE_NUMS",
    "HEADER_FLAG_ACTIVE",
    "HEADER_FLAG_CLOSED",
    "SLOT_FREE",
    "SLOT_WRITING",
    "SLOT_READY",
    "SLOT_READING",
    "SLOT_ACKED",
    "PIXEL_FMT_RGB24",
    "SLOT_FLAG_NONE",
    # Exceptions
    "ShmRingError",
    "ShmRingFullError",
    "ShmRingValidationError",
    "ShmRingProtocolError",
    "ShmRingClosedError",
    # Core types & ring
    "ShmRingConfig",
    "ShmRingSlotMeta",
    "ShmRingSlotLease",
    "ShmRingNegotiation",
    "VisionShmRing",
    # Wire protocol helpers
    "worker_supports_shm_ring",
    "parse_shm_ring_caps",
    "format_shm_attach_command",
    "format_shm_close_command",
    "format_shm_image_command",
    "parse_shm_attach_reply",
    # Lazy ffmpeg reader
    "RawRgbFrame",
    "FfmpegRawVideoReader",
]

# ---------------------------------------------------------------------------
# Constants & Binary Layout
# ---------------------------------------------------------------------------

SHM_RING_MAGIC = b"ARCNSRM1"
SHM_RING_VERSION = 1
SHM_RING_NAME_PREFIX = "arc_vshm_"
SHM_RING_MAX_NAME_LEN = 30

HEADER_SIZE = 64
SLOT_DESC_SIZE = 64

# Control header (64 bytes, little-endian, naturally aligned):
#   magic (8s), version (I), slot_count (I), slot_payload_bytes (Q),
#   write_seq (Q), ack_seq (Q), flags (I), reserved (20x)
_HEADER_STRUCT = struct.Struct("<8sIIQQQI20x")
assert _HEADER_STRUCT.size == HEADER_SIZE

# Per-slot descriptor (64 bytes, little-endian, naturally aligned):
#   seq (Q), owner (I), pixel_format (I), width (I), height (I),
#   byte_len (Q), frame_key (Q), timestamp_us (Q), max_slice_nums (I),
#   flags (I), reserved (8x)
_SLOT_DESC_STRUCT = struct.Struct("<QIIIIQQQII8x")
assert _SLOT_DESC_STRUCT.size == SLOT_DESC_SIZE

DEFAULT_SLOT_COUNT = 4
MIN_SLOT_COUNT = 1
MAX_SLOT_COUNT = 64

DEFAULT_SLOT_PAYLOAD_BYTES = 16 * 1024 * 1024
MIN_SLOT_PAYLOAD_BYTES = 1
MAX_SLOT_PAYLOAD_BYTES = 64 * 1024 * 1024

MAX_FRAME_DIM = 16384
RGB24_CHANNELS = 3

MIN_MAX_SLICE_NUMS = 1
MAX_MAX_SLICE_NUMS = 9
DEFAULT_MAX_SLICE_NUMS = 9

HEADER_FLAG_ACTIVE = 1 << 0
HEADER_FLAG_CLOSED = 1 << 1
_HEADER_KNOWN_FLAGS = HEADER_FLAG_ACTIVE | HEADER_FLAG_CLOSED

SLOT_FREE = 0
SLOT_WRITING = 1
SLOT_READY = 2
SLOT_READING = 3
SLOT_ACKED = 4
_VALID_SLOT_OWNERS = frozenset((SLOT_FREE, SLOT_WRITING, SLOT_READY, SLOT_READING, SLOT_ACKED))

PIXEL_FMT_RGB24 = 1
SLOT_FLAG_NONE = 0

_UINT32_MAX = 0xFFFFFFFF
_UINT64_MAX = 0xFFFFFFFFFFFFFFFF
_SAFE_SHM_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,29}\Z")

# Track shared memory names created by this process so POSIX consumer attaches
# in another process can safely unregister from multiprocessing.resource_tracker
# without interfering with same-process creator cleanup.
_OWNED_SHM_LOCK = threading.Lock()
_OWNED_SHM_NAMES: set[str] = set()

PixelsSegment = bytes | bytearray | memoryview
PixelsInput = PixelsSegment | tuple[PixelsSegment, ...]


# ---------------------------------------------------------------------------
# Exception Hierarchy
# ---------------------------------------------------------------------------


class ShmRingError(Exception):
    """Base exception for all shared-memory vision ring errors."""


class ShmRingFullError(ShmRingError):
    """Raised when all ring slots are occupied by un-ACKed in-flight frames."""


class ShmRingValidationError(ShmRingError):
    """Raised on invalid configuration, frame bounds, payload, or corrupt SHM header."""


class ShmRingProtocolError(ShmRingError):
    """Raised on sequence violations, invalid ACKs, or illegal slot ownership transitions."""


class ShmRingClosedError(ShmRingError):
    """Raised when operating on a closed shared-memory ring or video reader."""


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ShmRingValidationError(f"{name} must be an int (got {type(value).__name__})")
    return value


def _validate_shm_name(name: Any) -> str:
    if not isinstance(name, str) or not name:
        raise ShmRingValidationError("shared memory name must be a non-empty string")
    if len(name) > SHM_RING_MAX_NAME_LEN:
        raise ShmRingValidationError(
            f"shared memory name length {len(name)} exceeds max {SHM_RING_MAX_NAME_LEN}"
        )
    if _SAFE_SHM_NAME_RE.fullmatch(name) is None:
        raise ShmRingValidationError(
            f"shared memory name {name!r} contains invalid characters"
        )
    return name


def _generate_shm_name() -> str:
    pid_hex = f"{os.getpid() & 0xFFFFF:x}"
    rand_hex = secrets.token_hex(4)
    name = f"{SHM_RING_NAME_PREFIX}{pid_hex}_{rand_hex}"
    # Prefix (9) + up to 5 + '_' (1) + 8 = at most 23 chars <= 30.
    return _validate_shm_name(name)


def _normalize_pixel_segments(pixels: Any) -> tuple[tuple[memoryview, ...], int, list[memoryview]]:
    """Validate pixels input and return (byte-views, total_len, views_to_release).

    Accepts ``bytes``, ``bytearray``, C-contiguous ``memoryview``, or a ``tuple``
    of those segment types for zero-copy multi-segment writes.
    """
    raw_segments: tuple[Any, ...]
    if isinstance(pixels, (bytes, bytearray, memoryview)):
        raw_segments = (pixels,)
    elif isinstance(pixels, tuple):
        raw_segments = pixels
    else:
        raise ShmRingValidationError(
            f"pixels must be bytes, bytearray, memoryview, or tuple of them (got {type(pixels).__name__})"
        )

    views: list[memoryview] = []
    to_release: list[memoryview] = []
    total_len = 0
    try:
        for idx, seg in enumerate(raw_segments):
            if isinstance(seg, (bytes, bytearray)):
                mv = memoryview(seg)
                to_release.append(mv)
                views.append(mv)
                total_len += mv.nbytes
            elif isinstance(seg, memoryview):
                if seg.ndim > 0 and not seg.c_contiguous:
                    raise ShmRingValidationError(
                        f"pixels segment {idx} memoryview must be C-contiguous"
                    )
                try:
                    byte_mv = seg.cast("B")
                except (TypeError, ValueError) as exc:
                    raise ShmRingValidationError(
                        f"pixels segment {idx} memoryview cannot be viewed as bytes: {exc}"
                    ) from exc
                to_release.append(byte_mv)
                views.append(byte_mv)
                total_len += byte_mv.nbytes
            else:
                raise ShmRingValidationError(
                    f"pixels tuple element {idx} must be bytes, bytearray, or memoryview "
                    f"(got {type(seg).__name__})"
                )
    except Exception:
        for mv in to_release:
            mv.release()
        raise
    return tuple(views), total_len, to_release


def _unregister_posix_attached_shm(shm: shared_memory.SharedMemory) -> None:
    """Prevent POSIX resource_tracker from warning/unlinking creator-owned SHM on consumer exit."""
    if sys.platform == "win32":
        return
    with _OWNED_SHM_LOCK:
        owned_locally = shm.name in _OWNED_SHM_NAMES
    if owned_locally:
        return
    try:
        from multiprocessing import resource_tracker  # type: ignore[attr-defined]

        shm_internal_name = getattr(shm, "_name", None)
        if isinstance(shm_internal_name, str) and shm_internal_name:
            resource_tracker.unregister(shm_internal_name, "shared_memory")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Configuration & Metadata Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShmRingConfig:
    """Validated configuration for a bounded shared-memory raw-RGB24 ring."""

    slot_count: int = DEFAULT_SLOT_COUNT
    slot_payload_bytes: int = DEFAULT_SLOT_PAYLOAD_BYTES
    name: str | None = None

    def __post_init__(self) -> None:
        sc = _require_int(self.slot_count, "slot_count")
        if not (MIN_SLOT_COUNT <= sc <= MAX_SLOT_COUNT):
            raise ShmRingValidationError(
                f"slot_count must be in {MIN_SLOT_COUNT}..{MAX_SLOT_COUNT} (got {sc})"
            )
        pb = _require_int(self.slot_payload_bytes, "slot_payload_bytes")
        if not (MIN_SLOT_PAYLOAD_BYTES <= pb <= MAX_SLOT_PAYLOAD_BYTES):
            raise ShmRingValidationError(
                f"slot_payload_bytes must be in {MIN_SLOT_PAYLOAD_BYTES}..{MAX_SLOT_PAYLOAD_BYTES} "
                f"(got {pb})"
            )
        if self.name is not None:
            _validate_shm_name(self.name)

    @property
    def header_bytes(self) -> int:
        return HEADER_SIZE

    @property
    def descriptor_table_bytes(self) -> int:
        return self.slot_count * SLOT_DESC_SIZE

    @property
    def payload_base_offset(self) -> int:
        return HEADER_SIZE + self.slot_count * SLOT_DESC_SIZE

    @property
    def total_bytes(self) -> int:
        return self.payload_base_offset + self.slot_count * self.slot_payload_bytes


@dataclass(frozen=True)
class ShmRingSlotMeta:
    """Snapshot of a single shared-memory ring slot descriptor."""

    slot_index: int
    seq: int
    owner: int
    pixel_format: int
    width: int
    height: int
    byte_len: int
    frame_key: int
    timestamp_us: int
    max_slice_nums: int
    flags: int = SLOT_FLAG_NONE


@dataclass(frozen=True)
class ShmRingSlotLease:
    """Published or acquired slot lease carrying metadata and optional RGB24 payload."""

    ring_name: str
    slot_index: int
    seq: int
    owner: int
    pixel_format: int
    width: int
    height: int
    byte_len: int
    frame_key: int
    timestamp_us: int
    max_slice_nums: int
    flags: int = SLOT_FLAG_NONE
    payload: bytes | memoryview | None = None

    @property
    def meta(self) -> ShmRingSlotMeta:
        return ShmRingSlotMeta(
            slot_index=self.slot_index,
            seq=self.seq,
            owner=self.owner,
            pixel_format=self.pixel_format,
            width=self.width,
            height=self.height,
            byte_len=self.byte_len,
            frame_key=self.frame_key,
            timestamp_us=self.timestamp_us,
            max_slice_nums=self.max_slice_nums,
            flags=self.flags,
        )

    def to_bytes(self) -> bytes:
        """Return payload as immutable bytes (empty bytes if lease has no payload)."""
        if self.payload is None:
            return b""
        if isinstance(self.payload, bytes):
            return self.payload
        return self.payload.tobytes()

    def release(self) -> None:
        """Release any underlying memoryview held by this lease (idempotent)."""
        if isinstance(self.payload, memoryview):
            try:
                self.payload.release()
            except ValueError:
                pass


@dataclass(frozen=True)
class ShmRingNegotiation:
    """Parsed worker capability negotiation parameters for shared-memory vision ring."""

    supported: bool
    slot_count: int = DEFAULT_SLOT_COUNT
    slot_payload_bytes: int = DEFAULT_SLOT_PAYLOAD_BYTES


# ---------------------------------------------------------------------------
# VisionShmRing
# ---------------------------------------------------------------------------


class VisionShmRing:
    """Bounded shared-memory raw-RGB24 ring supporting creator and consumer attach modes."""

    def __init__(
        self,
        *,
        shm: shared_memory.SharedMemory,
        config: ShmRingConfig,
        is_creator: bool,
        initial_write_seq: int = 0,
        initial_ack_seq: int = 0,
    ) -> None:
        self._shm: shared_memory.SharedMemory | None = shm
        self._config = config
        self._name = shm.name
        self._slot_count = config.slot_count
        self._slot_payload_bytes = config.slot_payload_bytes
        self._payload_base = config.payload_base_offset
        self._total_bytes = config.total_bytes
        self._is_creator = is_creator

        self._lock = threading.RLock()
        self._closed = False
        self._active_views: dict[int, list[memoryview]] = {}

        # Monotonic counters & cached sequence snapshots (valid even after close())
        self._cached_write_seq = initial_write_seq
        self._cached_ack_seq = initial_ack_seq
        self._local_acked_seq = initial_ack_seq
        self._published_count = 0
        self._acked_count = 0
        self._aborted_count = 0
        self._wraparound_count = 0
        self._rejected_count = 0

    # --- Constructors -------------------------------------------------------

    @classmethod
    def create(
        cls,
        slot_count: int = DEFAULT_SLOT_COUNT,
        slot_payload_bytes: int = DEFAULT_SLOT_PAYLOAD_BYTES,
        *,
        name: str | None = None,
        config: ShmRingConfig | None = None,
    ) -> VisionShmRing:
        """Create and initialize a new shared-memory raw-RGB24 ring."""
        cfg = (
            config
            if config is not None
            else ShmRingConfig(
                slot_count=slot_count,
                slot_payload_bytes=slot_payload_bytes,
                name=name,
            )
        )
        if not isinstance(cfg, ShmRingConfig):
            raise ShmRingValidationError("config must be a ShmRingConfig instance")

        shm: shared_memory.SharedMemory | None = None
        if cfg.name is not None:
            try:
                shm = shared_memory.SharedMemory(
                    name=cfg.name, create=True, size=cfg.total_bytes
                )
            except OSError as exc:
                raise ShmRingValidationError(
                    f"failed to create shared memory ring {cfg.name!r}: {exc}"
                ) from exc
        else:
            last_exc: Exception | None = None
            for _ in range(16):
                candidate = _generate_shm_name()
                try:
                    shm = shared_memory.SharedMemory(
                        name=candidate, create=True, size=cfg.total_bytes
                    )
                    break
                except FileExistsError as exc:
                    last_exc = exc
                    continue
                except OSError as exc:
                    raise ShmRingValidationError(
                        f"failed to create shared memory ring: {exc}"
                    ) from exc
            if shm is None:
                raise ShmRingValidationError(
                    f"failed to allocate unique shared memory ring name: {last_exc}"
                )

        try:
            if shm.buf is None or shm.size < cfg.total_bytes:
                raise ShmRingValidationError(
                    f"shared memory allocation too small: got {shm.size}, need {cfg.total_bytes}"
                )
            # Zero-initialize header + descriptor table (payload pages are OS-zeroed).
            meta_bytes = cfg.payload_base_offset
            shm.buf[:meta_bytes] = bytes(meta_bytes)
            _HEADER_STRUCT.pack_into(
                shm.buf,
                0,
                SHM_RING_MAGIC,
                SHM_RING_VERSION,
                cfg.slot_count,
                cfg.slot_payload_bytes,
                0,  # write_seq
                0,  # ack_seq
                HEADER_FLAG_ACTIVE,
            )
        except Exception:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
            raise

        with _OWNED_SHM_LOCK:
            _OWNED_SHM_NAMES.add(shm.name)

        resolved_cfg = ShmRingConfig(
            slot_count=cfg.slot_count,
            slot_payload_bytes=cfg.slot_payload_bytes,
            name=shm.name,
        )
        return cls(shm=shm, config=resolved_cfg, is_creator=True)

    @classmethod
    def attach(
        cls,
        name: str,
        *,
        expected_slot_count: int | None = None,
        expected_slot_payload_bytes: int | None = None,
    ) -> VisionShmRing:
        """Attach to an existing shared-memory ring, validating header fail-closed."""
        ring_name = _validate_shm_name(name)
        if expected_slot_count is not None:
            _require_int(expected_slot_count, "expected_slot_count")
        if expected_slot_payload_bytes is not None:
            _require_int(expected_slot_payload_bytes, "expected_slot_payload_bytes")

        try:
            shm = shared_memory.SharedMemory(name=ring_name, create=False)
        except OSError as exc:
            raise ShmRingValidationError(
                f"failed to attach to shared memory ring {ring_name!r}: {exc}"
            ) from exc

        _unregister_posix_attached_shm(shm)

        try:
            if shm.buf is None or shm.size < HEADER_SIZE:
                raise ShmRingValidationError(
                    f"shared memory ring {ring_name!r} smaller than control header ({shm.size} < {HEADER_SIZE})"
                )
            magic, version, slot_count, slot_payload_bytes, write_seq, ack_seq, flags = (
                _HEADER_STRUCT.unpack_from(shm.buf, 0)
            )
            if magic != SHM_RING_MAGIC:
                raise ShmRingValidationError(
                    f"invalid shared memory ring magic {magic!r} (expected {SHM_RING_MAGIC!r})"
                )
            if version != SHM_RING_VERSION:
                raise ShmRingValidationError(
                    f"unsupported shared memory ring version {version} (expected {SHM_RING_VERSION})"
                )
            if flags & ~_HEADER_KNOWN_FLAGS:
                raise ShmRingValidationError(
                    f"corrupt shared memory ring header flags: 0x{flags:x}"
                )
            if flags & HEADER_FLAG_CLOSED:
                raise ShmRingClosedError(f"shared memory ring {ring_name!r} is closed")
            if not (flags & HEADER_FLAG_ACTIVE):
                raise ShmRingValidationError(
                    f"shared memory ring {ring_name!r} is not marked active"
                )

            cfg = ShmRingConfig(
                slot_count=slot_count,
                slot_payload_bytes=slot_payload_bytes,
                name=ring_name,
            )
            if expected_slot_count is not None and slot_count != expected_slot_count:
                raise ShmRingValidationError(
                    f"slot_count mismatch on attach: header={slot_count}, expected={expected_slot_count}"
                )
            if (
                expected_slot_payload_bytes is not None
                and slot_payload_bytes != expected_slot_payload_bytes
            ):
                raise ShmRingValidationError(
                    f"slot_payload_bytes mismatch on attach: header={slot_payload_bytes}, "
                    f"expected={expected_slot_payload_bytes}"
                )
            if shm.size < cfg.total_bytes:
                raise ShmRingValidationError(
                    f"shared memory ring {ring_name!r} truncated: size={shm.size} < required={cfg.total_bytes}"
                )
            if ack_seq > write_seq or (write_seq - ack_seq) > slot_count:
                raise ShmRingValidationError(
                    f"corrupt sequence counters on attach: write_seq={write_seq}, "
                    f"ack_seq={ack_seq}, slot_count={slot_count}"
                )
        except Exception:
            try:
                shm.close()
            except Exception:
                pass
            raise

        return cls(
            shm=shm,
            config=cfg,
            is_creator=False,
            initial_write_seq=write_seq,
            initial_ack_seq=ack_seq,
        )

    # --- Properties & Stats -------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def config(self) -> ShmRingConfig:
        return self._config

    @property
    def slot_count(self) -> int:
        return self._slot_count

    @property
    def slot_payload_bytes(self) -> int:
        return self._slot_payload_bytes

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def is_creator(self) -> bool:
        return self._is_creator

    @property
    def is_closed(self) -> bool:
        with self._lock:
            if self._closed or self._shm is None or self._shm.buf is None:
                return True
            try:
                _, _, _, _, _, _, flags = _HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            except (ValueError, BufferError):
                return True
            return bool(flags & HEADER_FLAG_CLOSED)

    @property
    def write_seq(self) -> int:
        with self._lock:
            if self._closed or self._shm is None or self._shm.buf is None:
                return self._cached_write_seq
            _, _, _, _, write_seq, ack_seq, _ = _HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            self._cached_write_seq = write_seq
            self._cached_ack_seq = ack_seq
            return write_seq

    @property
    def ack_seq(self) -> int:
        with self._lock:
            if self._closed or self._shm is None or self._shm.buf is None:
                return self._cached_ack_seq
            _, _, _, _, write_seq, ack_seq, _ = _HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            self._cached_write_seq = write_seq
            self._cached_ack_seq = ack_seq
            return ack_seq

    @property
    def published_count(self) -> int:
        with self._lock:
            return self._published_count

    @property
    def acked_count(self) -> int:
        with self._lock:
            return self._acked_count

    @property
    def aborted_count(self) -> int:
        with self._lock:
            return self._aborted_count

    @property
    def wraparound_count(self) -> int:
        with self._lock:
            return self._wraparound_count

    @property
    def rejected_count(self) -> int:
        with self._lock:
            return self._rejected_count

    @property
    def in_flight_count(self) -> int:
        with self._lock:
            if self._closed or self._shm is None or self._shm.buf is None:
                return max(0, self._cached_write_seq - self._cached_ack_seq)
            _, _, _, _, write_seq, ack_seq, _ = _HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            self._cached_write_seq = write_seq
            self._cached_ack_seq = ack_seq
            return max(0, write_seq - ack_seq)

    def stats(self) -> dict[str, int]:
        """Return a snapshot dictionary of ring counters and sequence numbers."""
        with self._lock:
            wseq = self.write_seq
            aseq = self.ack_seq
            return {
                "published_count": self._published_count,
                "acked_count": self._acked_count,
                "aborted_count": self._aborted_count,
                "wraparound_count": self._wraparound_count,
                "rejected_count": self._rejected_count,
                "in_flight_count": max(0, wseq - aseq),
                "write_seq": wseq,
                "ack_seq": aseq,
            }

    # --- Internal Buffer Helpers --------------------------------------------

    def _require_open_buf(self) -> memoryview:
        if self._closed or self._shm is None or self._shm.buf is None:
            raise ShmRingClosedError(f"shared memory ring {self._name!r} is closed")
        return self._shm.buf

    def _read_header_checked(self, buf: memoryview) -> tuple[int, int, int]:
        magic, version, slot_count, slot_payload_bytes, write_seq, ack_seq, flags = (
            _HEADER_STRUCT.unpack_from(buf, 0)
        )
        if magic != SHM_RING_MAGIC or version != SHM_RING_VERSION:
            raise ShmRingValidationError("shared memory ring header corrupted")
        if slot_count != self._slot_count or slot_payload_bytes != self._slot_payload_bytes:
            raise ShmRingValidationError("shared memory ring geometry mismatch")
        if flags & ~_HEADER_KNOWN_FLAGS:
            raise ShmRingValidationError(f"corrupt header flags 0x{flags:x}")
        if flags & HEADER_FLAG_CLOSED:
            raise ShmRingClosedError(f"shared memory ring {self._name!r} is closed")
        if not (flags & HEADER_FLAG_ACTIVE):
            raise ShmRingValidationError("shared memory ring header is inactive")
        if ack_seq > write_seq:
            raise ShmRingProtocolError(
                f"corrupt header sequence invariant: ack_seq={ack_seq} > write_seq={write_seq}"
            )
        self._cached_write_seq = write_seq
        self._cached_ack_seq = ack_seq
        return write_seq, ack_seq, flags

    def _write_header(
        self, buf: memoryview, *, write_seq: int, ack_seq: int, flags: int
    ) -> None:
        _HEADER_STRUCT.pack_into(
            buf,
            0,
            SHM_RING_MAGIC,
            SHM_RING_VERSION,
            self._slot_count,
            self._slot_payload_bytes,
            write_seq,
            ack_seq,
            flags,
        )
        self._cached_write_seq = write_seq
        self._cached_ack_seq = ack_seq

    def _desc_offset(self, slot_index: int) -> int:
        return HEADER_SIZE + slot_index * SLOT_DESC_SIZE

    def _payload_offset(self, slot_index: int) -> int:
        return self._payload_base + slot_index * self._slot_payload_bytes

    def _read_slot_desc(self, buf: memoryview, slot_index: int) -> ShmRingSlotMeta:
        (
            seq,
            owner,
            pixel_format,
            width,
            height,
            byte_len,
            frame_key,
            timestamp_us,
            max_slice_nums,
            flags,
        ) = _SLOT_DESC_STRUCT.unpack_from(buf, self._desc_offset(slot_index))
        return ShmRingSlotMeta(
            slot_index=slot_index,
            seq=seq,
            owner=owner,
            pixel_format=pixel_format,
            width=width,
            height=height,
            byte_len=byte_len,
            frame_key=frame_key,
            timestamp_us=timestamp_us,
            max_slice_nums=max_slice_nums,
            flags=flags,
        )

    def _write_slot_desc(
        self,
        buf: memoryview,
        *,
        slot_index: int,
        seq: int,
        owner: int,
        pixel_format: int,
        width: int,
        height: int,
        byte_len: int,
        frame_key: int,
        timestamp_us: int,
        max_slice_nums: int,
        flags: int,
    ) -> None:
        _SLOT_DESC_STRUCT.pack_into(
            buf,
            self._desc_offset(slot_index),
            seq,
            owner,
            pixel_format,
            width,
            height,
            byte_len,
            frame_key,
            timestamp_us,
            max_slice_nums,
            flags,
        )

    def _release_views_for_seq(self, seq: int) -> None:
        views = self._active_views.pop(seq, None)
        if not views:
            return
        for mv in views:
            try:
                mv.release()
            except ValueError:
                pass

    def _release_all_views(self) -> None:
        for views in self._active_views.values():
            for mv in views:
                try:
                    mv.release()
                except ValueError:
                    pass
        self._active_views.clear()

    def slot_meta(self, slot_index: int) -> ShmRingSlotMeta:
        """Inspect descriptor metadata for a given ring slot index."""
        idx = _require_int(slot_index, "slot_index")
        if not (0 <= idx < self._slot_count):
            raise ShmRingValidationError(
                f"slot_index {idx} out of range 0..{self._slot_count - 1}"
            )
        with self._lock:
            buf = self._require_open_buf()
            return self._read_slot_desc(buf, idx)

    # --- Producer API -------------------------------------------------------

    def publish(
        self,
        pixels: PixelsInput,
        width: int,
        height: int,
        *,
        frame_key: int | None = None,
        timestamp_us: int = 0,
        max_slice_nums: int = DEFAULT_MAX_SLICE_NUMS,
        flags: int = SLOT_FLAG_NONE,
    ) -> ShmRingSlotLease:
        """Validate and publish a raw RGB24 frame into the next free/ACKed ring slot.

        Never overwrites an in-flight/un-ACKed slot; raises ``ShmRingFullError`` when
        all slots are occupied.
        """
        with self._lock:
            try:
                buf = self._require_open_buf()
                write_seq, ack_seq, hdr_flags = self._read_header_checked(buf)
            except ShmRingError:
                self._rejected_count += 1
                raise

            to_release: list[memoryview] = []
            try:
                w = _require_int(width, "width")
                h = _require_int(height, "height")
                if w <= 0 or w > MAX_FRAME_DIM:
                    raise ShmRingValidationError(
                        f"width must be in 1..{MAX_FRAME_DIM} (got {w})"
                    )
                if h <= 0 or h > MAX_FRAME_DIM:
                    raise ShmRingValidationError(
                        f"height must be in 1..{MAX_FRAME_DIM} (got {h})"
                    )
                ms = _require_int(max_slice_nums, "max_slice_nums")
                if not (MIN_MAX_SLICE_NUMS <= ms <= MAX_MAX_SLICE_NUMS):
                    raise ShmRingValidationError(
                        f"max_slice_nums must be in {MIN_MAX_SLICE_NUMS}..{MAX_MAX_SLICE_NUMS} (got {ms})"
                    )
                ts = _require_int(timestamp_us, "timestamp_us")
                if ts < 0 or ts > _UINT64_MAX:
                    raise ShmRingValidationError(
                        f"timestamp_us must be in 0..{_UINT64_MAX} (got {ts})"
                    )
                slot_flags = _require_int(flags, "flags")
                if slot_flags < 0 or slot_flags > _UINT32_MAX:
                    raise ShmRingValidationError(
                        f"flags must be in 0..{_UINT32_MAX} (got {slot_flags})"
                    )
                if frame_key is not None:
                    fk = _require_int(frame_key, "frame_key")
                    if fk < 0 or fk > _UINT64_MAX:
                        raise ShmRingValidationError(
                            f"frame_key must be in 0..{_UINT64_MAX} (got {fk})"
                        )
                else:
                    fk = None

                segments, total_len, to_release = _normalize_pixel_segments(pixels)
                expected_bytes = w * h * RGB24_CHANNELS
                if total_len != expected_bytes:
                    raise ShmRingValidationError(
                        f"RGB24 byte length mismatch: got {total_len}, expected {w}*{h}*3={expected_bytes}"
                    )
                if total_len > self._slot_payload_bytes:
                    raise ShmRingValidationError(
                        f"frame payload {total_len} bytes exceeds slot_payload_bytes={self._slot_payload_bytes}"
                    )

                in_flight = write_seq - ack_seq
                if in_flight >= self._slot_count:
                    raise ShmRingFullError(
                        f"shared memory ring {self._name!r} is full "
                        f"(in_flight={in_flight}, slot_count={self._slot_count})"
                    )

                next_seq = write_seq + 1
                if next_seq > _UINT64_MAX:
                    raise ShmRingProtocolError("sequence counter uint64 overflow")
                slot_index = (next_seq - 1) % self._slot_count
                existing = self._read_slot_desc(buf, slot_index)
                if existing.owner not in (SLOT_FREE, SLOT_ACKED):
                    raise ShmRingFullError(
                        f"target slot {slot_index} is still in-flight (owner={existing.owner}, seq={existing.seq})"
                    )

                effective_fk = next_seq if fk is None else fk
                wrapped = next_seq > self._slot_count

                # Transition slot to WRITING before payload copy.
                self._write_slot_desc(
                    buf,
                    slot_index=slot_index,
                    seq=next_seq,
                    owner=SLOT_WRITING,
                    pixel_format=PIXEL_FMT_RGB24,
                    width=w,
                    height=h,
                    byte_len=total_len,
                    frame_key=effective_fk,
                    timestamp_us=ts,
                    max_slice_nums=ms,
                    flags=slot_flags,
                )

                # Zero-copy direct write from each segment into shared memory payload slot.
                cursor = self._payload_offset(slot_index)
                for seg_mv in segments:
                    seg_len = seg_mv.nbytes
                    if seg_len:
                        buf[cursor : cursor + seg_len] = seg_mv
                        cursor += seg_len

                # Publish descriptor as READY, then advance monotonic write_seq.
                self._write_slot_desc(
                    buf,
                    slot_index=slot_index,
                    seq=next_seq,
                    owner=SLOT_READY,
                    pixel_format=PIXEL_FMT_RGB24,
                    width=w,
                    height=h,
                    byte_len=total_len,
                    frame_key=effective_fk,
                    timestamp_us=ts,
                    max_slice_nums=ms,
                    flags=slot_flags,
                )
                self._write_header(buf, write_seq=next_seq, ack_seq=ack_seq, flags=hdr_flags)

                self._published_count += 1
                if wrapped:
                    self._wraparound_count += 1

                return ShmRingSlotLease(
                    ring_name=self._name,
                    slot_index=slot_index,
                    seq=next_seq,
                    owner=SLOT_READY,
                    pixel_format=PIXEL_FMT_RGB24,
                    width=w,
                    height=h,
                    byte_len=total_len,
                    frame_key=effective_fk,
                    timestamp_us=ts,
                    max_slice_nums=ms,
                    flags=slot_flags,
                    payload=None,
                )
            except ShmRingError:
                self._rejected_count += 1
                raise
            finally:
                for mv in to_release:
                    try:
                        mv.release()
                    except ValueError:
                        pass

    def publish_frame(
        self,
        frame: RawRgbFrame,
        *,
        frame_key: int | None = None,
        max_slice_nums: int = DEFAULT_MAX_SLICE_NUMS,
        flags: int = SLOT_FLAG_NONE,
    ) -> ShmRingSlotLease:
        """Convenience helper to publish a ``RawRgbFrame`` directly into the ring."""
        if not isinstance(frame, RawRgbFrame):
            self._rejected_count += 1
            raise ShmRingValidationError(
                f"frame must be a RawRgbFrame (got {type(frame).__name__})"
            )
        return self.publish(
            frame.pixels,
            frame.width,
            frame.height,
            frame_key=frame_key,
            timestamp_us=frame.timestamp_us,
            max_slice_nums=max_slice_nums,
            flags=flags,
        )

    # --- Consumer & ACK API -------------------------------------------------

    def acquire_next(
        self,
        expected_seq: int | None = None,
        *,
        copy: bool = True,
    ) -> ShmRingSlotLease:
        """Acquire the next monotonic READY slot for reading.

        Transitions slot ownership ``SLOT_READY -> SLOT_READING``, validates descriptor
        dimensions/byte bounds fail-closed, and returns a ``ShmRingSlotLease`` carrying
        the RGB24 payload (immutable ``bytes`` when ``copy=True`` or a tracked read-only
        ``memoryview`` released on ``ack()`` / ``close()`` when ``copy=False``).
        """
        with self._lock:
            try:
                buf = self._require_open_buf()
                write_seq, ack_seq, _ = self._read_header_checked(buf)
                next_seq = ack_seq + 1

                if expected_seq is not None:
                    exp = _require_int(expected_seq, "expected_seq")
                    if exp != next_seq:
                        raise ShmRingProtocolError(
                            f"acquire_next expected_seq={exp} does not match next monotonic seq={next_seq}"
                        )

                if write_seq < next_seq:
                    raise ShmRingProtocolError(
                        f"no ready slot available (write_seq={write_seq}, ack_seq={ack_seq})"
                    )

                slot_index = (next_seq - 1) % self._slot_count
                desc = self._read_slot_desc(buf, slot_index)
                if desc.owner != SLOT_READY:
                    raise ShmRingProtocolError(
                        f"slot {slot_index} is not SLOT_READY (owner={desc.owner}, expected={SLOT_READY})"
                    )
                if desc.seq != next_seq:
                    raise ShmRingProtocolError(
                        f"slot {slot_index} sequence mismatch: desc.seq={desc.seq}, expected={next_seq}"
                    )

                # Fail-closed bounds validation on consumer side.
                if desc.pixel_format != PIXEL_FMT_RGB24:
                    raise ShmRingValidationError(
                        f"unsupported pixel_format={desc.pixel_format} (expected {PIXEL_FMT_RGB24})"
                    )
                if desc.width <= 0 or desc.width > MAX_FRAME_DIM:
                    raise ShmRingValidationError(
                        f"invalid slot width={desc.width} (allowed 1..{MAX_FRAME_DIM})"
                    )
                if desc.height <= 0 or desc.height > MAX_FRAME_DIM:
                    raise ShmRingValidationError(
                        f"invalid slot height={desc.height} (allowed 1..{MAX_FRAME_DIM})"
                    )
                expected_bytes = desc.width * desc.height * RGB24_CHANNELS
                if desc.byte_len != expected_bytes:
                    raise ShmRingValidationError(
                        f"slot byte_len={desc.byte_len} != width*height*3 ({expected_bytes})"
                    )
                if desc.byte_len > self._slot_payload_bytes:
                    raise ShmRingValidationError(
                        f"slot byte_len={desc.byte_len} exceeds slot_payload_bytes={self._slot_payload_bytes}"
                    )
                if not (MIN_MAX_SLICE_NUMS <= desc.max_slice_nums <= MAX_MAX_SLICE_NUMS):
                    raise ShmRingValidationError(
                        f"invalid slot max_slice_nums={desc.max_slice_nums}"
                    )

                # Transition owner SLOT_READY -> SLOT_READING.
                self._write_slot_desc(
                    buf,
                    slot_index=slot_index,
                    seq=desc.seq,
                    owner=SLOT_READING,
                    pixel_format=desc.pixel_format,
                    width=desc.width,
                    height=desc.height,
                    byte_len=desc.byte_len,
                    frame_key=desc.frame_key,
                    timestamp_us=desc.timestamp_us,
                    max_slice_nums=desc.max_slice_nums,
                    flags=desc.flags,
                )

                start = self._payload_offset(slot_index)
                end = start + desc.byte_len
                payload: bytes | memoryview
                if copy:
                    payload = bytes(buf[start:end])
                else:
                    view = buf[start:end].toreadonly()
                    self._active_views.setdefault(next_seq, []).append(view)
                    payload = view

                return ShmRingSlotLease(
                    ring_name=self._name,
                    slot_index=slot_index,
                    seq=desc.seq,
                    owner=SLOT_READING,
                    pixel_format=desc.pixel_format,
                    width=desc.width,
                    height=desc.height,
                    byte_len=desc.byte_len,
                    frame_key=desc.frame_key,
                    timestamp_us=desc.timestamp_us,
                    max_slice_nums=desc.max_slice_nums,
                    flags=desc.flags,
                    payload=payload,
                )
            except ShmRingError:
                self._rejected_count += 1
                raise

    def ack(self, seq: int) -> None:
        """Explicitly acknowledge completion of ``seq == ack_seq + 1``.

        Rejects duplicate, out-of-order, stale, or future sequence numbers with
        ``ShmRingProtocolError`` and marks the slot ``SLOT_ACKED`` (reclaimable).
        """
        with self._lock:
            try:
                buf = self._require_open_buf()
                if isinstance(seq, bool) or not isinstance(seq, int):
                    raise ShmRingProtocolError(
                        f"ack seq must be an int (got {type(seq).__name__})"
                    )
                write_seq, ack_seq, hdr_flags = self._read_header_checked(buf)
                expected_seq = ack_seq + 1
                if seq <= 0 or seq != expected_seq:
                    raise ShmRingProtocolError(
                        f"invalid ack seq={seq}: expected monotonic next seq={expected_seq} "
                        f"(write_seq={write_seq}, ack_seq={ack_seq})"
                    )
                if seq > write_seq:
                    raise ShmRingProtocolError(
                        f"cannot ack unpublished future seq={seq} (write_seq={write_seq})"
                    )

                slot_index = (seq - 1) % self._slot_count
                desc = self._read_slot_desc(buf, slot_index)
                if desc.seq != seq:
                    raise ShmRingProtocolError(
                        f"slot {slot_index} seq mismatch on ack: desc.seq={desc.seq}, seq={seq}"
                    )
                if desc.owner not in (SLOT_READING, SLOT_READY):
                    raise ShmRingProtocolError(
                        f"slot {slot_index} cannot be acked from owner state {desc.owner}"
                    )

                self._release_views_for_seq(seq)
                self._write_slot_desc(
                    buf,
                    slot_index=slot_index,
                    seq=desc.seq,
                    owner=SLOT_ACKED,
                    pixel_format=desc.pixel_format,
                    width=desc.width,
                    height=desc.height,
                    byte_len=desc.byte_len,
                    frame_key=desc.frame_key,
                    timestamp_us=desc.timestamp_us,
                    max_slice_nums=desc.max_slice_nums,
                    flags=desc.flags,
                )
                self._write_header(buf, write_seq=write_seq, ack_seq=seq, flags=hdr_flags)
                self._local_acked_seq = max(self._local_acked_seq, seq)
                self._acked_count += 1
            except ShmRingError:
                self._rejected_count += 1
                raise

    def host_ack_after_wire_reply(self, seq: int) -> None:
        """Host-side ACK helper invoked after receiving the worker's wire reply.

        If the worker already transitioned the slot to ``SLOT_ACKED`` and advanced
        ``ack_seq`` to ``seq`` in shared memory, reconciles local accounting cleanly;
        otherwise performs the strict monotonic ``ack(seq)`` transition. Still rejects
        duplicate, stale, out-of-order, or future sequences with ``ShmRingProtocolError``.
        """
        with self._lock:
            buf = self._require_open_buf()
            if isinstance(seq, bool) or not isinstance(seq, int):
                self._rejected_count += 1
                raise ShmRingProtocolError(
                    f"host_ack seq must be an int (got {type(seq).__name__})"
                )
            write_seq, ack_seq, _ = self._read_header_checked(buf)
            if seq == ack_seq + 1:
                self.ack(seq)
                return
            # Worker may have already ACKed this exact sequence in SHM before replying.
            if (
                seq > 0
                and seq <= write_seq
                and seq <= ack_seq
                and seq == self._local_acked_seq + 1
            ):
                slot_index = (seq - 1) % self._slot_count
                desc = self._read_slot_desc(buf, slot_index)
                if desc.seq == seq and desc.owner == SLOT_ACKED:
                    self._release_views_for_seq(seq)
                    self._local_acked_seq = seq
                    self._acked_count += 1
                    return
            self._rejected_count += 1
            raise ShmRingProtocolError(
                f"invalid host_ack_after_wire_reply seq={seq} "
                f"(write_seq={write_seq}, ack_seq={ack_seq}, local_acked={self._local_acked_seq})"
            )

    def abort_in_flight(self, seq: int) -> None:
        """Host-side cleanup releasing an in-flight slot after worker error/disconnect."""
        with self._lock:
            try:
                buf = self._require_open_buf()
                if isinstance(seq, bool) or not isinstance(seq, int):
                    raise ShmRingProtocolError(
                        f"abort seq must be an int (got {type(seq).__name__})"
                    )
                write_seq, ack_seq, hdr_flags = self._read_header_checked(buf)
                expected_seq = ack_seq + 1
                if seq <= 0 or seq != expected_seq or seq > write_seq:
                    raise ShmRingProtocolError(
                        f"cannot abort seq={seq}: expected in-flight seq={expected_seq} "
                        f"(write_seq={write_seq}, ack_seq={ack_seq})"
                    )
                slot_index = (seq - 1) % self._slot_count
                desc = self._read_slot_desc(buf, slot_index)
                if desc.seq != seq or desc.owner not in (
                    SLOT_WRITING,
                    SLOT_READY,
                    SLOT_READING,
                ):
                    raise ShmRingProtocolError(
                        f"slot {slot_index} is not an active in-flight slot for seq={seq} "
                        f"(desc.seq={desc.seq}, owner={desc.owner})"
                    )

                self._release_views_for_seq(seq)
                self._write_slot_desc(
                    buf,
                    slot_index=slot_index,
                    seq=desc.seq,
                    owner=SLOT_ACKED,
                    pixel_format=desc.pixel_format,
                    width=desc.width,
                    height=desc.height,
                    byte_len=desc.byte_len,
                    frame_key=desc.frame_key,
                    timestamp_us=desc.timestamp_us,
                    max_slice_nums=desc.max_slice_nums,
                    flags=desc.flags,
                )
                self._write_header(buf, write_seq=write_seq, ack_seq=seq, flags=hdr_flags)
                self._local_acked_seq = max(self._local_acked_seq, seq)
                self._aborted_count += 1
            except ShmRingError:
                self._rejected_count += 1
                raise

    # --- Teardown & Context Manager -----------------------------------------

    def close(self) -> None:
        """Close the shared-memory mapping cleanly (and unlink if creator). Idempotent."""
        with self._lock:
            if self._closed and self._shm is None:
                return
            self._closed = True
            shm = self._shm
            self._shm = None

            try:
                if shm is not None and shm.buf is not None:
                    try:
                        _, _, _, _, wseq, aseq, flags = _HEADER_STRUCT.unpack_from(shm.buf, 0)
                        self._cached_write_seq = wseq
                        self._cached_ack_seq = aseq
                        if self._is_creator:
                            closed_flags = (flags & ~HEADER_FLAG_ACTIVE) | HEADER_FLAG_CLOSED
                            _HEADER_STRUCT.pack_into(
                                shm.buf,
                                0,
                                SHM_RING_MAGIC,
                                SHM_RING_VERSION,
                                self._slot_count,
                                self._slot_payload_bytes,
                                wseq,
                                aseq,
                                closed_flags,
                            )
                    except (ValueError, BufferError, struct.error):
                        pass
            finally:
                try:
                    self._release_all_views()
                finally:
                    if shm is not None:
                        try:
                            shm.close()
                        finally:
                            if self._is_creator:
                                with _OWNED_SHM_LOCK:
                                    _OWNED_SHM_NAMES.discard(shm.name)
                                try:
                                    shm.unlink()
                                except FileNotFoundError:
                                    pass

    def __enter__(self) -> VisionShmRing:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Wire Protocol Negotiation & Seamless Fallback Helpers
# ---------------------------------------------------------------------------


def worker_supports_shm_ring(engine: Any) -> bool:
    """Return True only when worker advertises ``shm_ring=1`` (explicit capability wins)."""
    caps = getattr(engine, "capabilities", None)
    if isinstance(caps, Mapping) and "shm_ring" in caps:
        return caps.get("shm_ring") == "1"
    return bool(getattr(engine, "supports_shm_ring", False))


def _parse_clamped_cap_int(raw: Any, *, default: int, minimum: int, maximum: int) -> int:
    if raw is None or isinstance(raw, bool):
        return max(minimum, min(default, maximum))
    if isinstance(raw, int):
        return max(minimum, min(raw, maximum))
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("ascii")
        except UnicodeDecodeError:
            return max(minimum, min(default, maximum))
    if isinstance(raw, str):
        text = raw.strip()
        if not text or len(text) > 32:
            return max(minimum, min(default, maximum))
        try:
            parsed = int(text, 10)
        except ValueError:
            return max(minimum, min(default, maximum))
        return max(minimum, min(parsed, maximum))
    return max(minimum, min(default, maximum))


def parse_shm_ring_caps(
    engine: Any,
    *,
    default_slots: int = DEFAULT_SLOT_COUNT,
    default_payload_bytes: int = DEFAULT_SLOT_PAYLOAD_BYTES,
) -> ShmRingNegotiation:
    """Parse optional ``shm_ring_slots`` and ``shm_ring_max_bytes`` with clamped bounds."""
    supported = worker_supports_shm_ring(engine)
    caps = getattr(engine, "capabilities", None)
    cap_map: Mapping[str, Any] = caps if isinstance(caps, Mapping) else {}
    slots = _parse_clamped_cap_int(
        cap_map.get("shm_ring_slots"),
        default=default_slots,
        minimum=MIN_SLOT_COUNT,
        maximum=MAX_SLOT_COUNT,
    )
    max_bytes = _parse_clamped_cap_int(
        cap_map.get("shm_ring_max_bytes"),
        default=default_payload_bytes,
        minimum=MIN_SLOT_PAYLOAD_BYTES,
        maximum=MAX_SLOT_PAYLOAD_BYTES,
    )
    return ShmRingNegotiation(
        supported=supported,
        slot_count=slots,
        slot_payload_bytes=max_bytes,
    )


def format_shm_attach_command(ring: VisionShmRing) -> str:
    """Format the ``SR <name> <slot_count> <slot_payload_bytes>\\n`` wire attach command."""
    name = _validate_shm_name(ring.name)
    sc = _require_int(ring.slot_count, "slot_count")
    pb = _require_int(ring.slot_payload_bytes, "slot_payload_bytes")
    return f"SR {name} {sc} {pb}\n"


def format_shm_close_command(ring: VisionShmRing | str) -> str:
    """Format the ``SR_CLOSE <name>\\n`` wire detach/close command."""
    raw_name = ring if isinstance(ring, str) else ring.name
    name = _validate_shm_name(raw_name)
    return f"SR_CLOSE {name}\n"


def format_shm_image_command(lease: ShmRingSlotLease, *, slice_cache: bool = False) -> str:
    """Format ``IS <frame_key> <slot_index> <seq> <width> <height> <byte_len>[ max_slices=N][ slice_cache=1]\\n``."""
    fk = _require_int(lease.frame_key, "frame_key")
    si = _require_int(lease.slot_index, "slot_index")
    seq = _require_int(lease.seq, "seq")
    w = _require_int(lease.width, "width")
    h = _require_int(lease.height, "height")
    bl = _require_int(lease.byte_len, "byte_len")
    ms = _require_int(lease.max_slice_nums, "max_slice_nums")
    if fk < 0 or si < 0 or seq <= 0 or w <= 0 or h <= 0 or bl != w * h * RGB24_CHANNELS:
        raise ShmRingValidationError("invalid slot lease fields for IS command")
    if not (MIN_MAX_SLICE_NUMS <= ms <= MAX_MAX_SLICE_NUMS):
        raise ShmRingValidationError(
            f"max_slice_nums must be in {MIN_MAX_SLICE_NUMS}..{MAX_MAX_SLICE_NUMS} (got {ms})"
        )
    parts = [f"IS {fk} {si} {seq} {w} {h} {bl}"]
    if ms != DEFAULT_MAX_SLICE_NUMS:
        parts.append(f"max_slices={ms}")
    if slice_cache:
        parts.append("slice_cache=1")
    return " ".join(parts) + "\n"


def parse_shm_attach_reply(
    reply_tokens: Sequence[str | bytes] | str | bytes,
    ring: VisionShmRing,
) -> bool:
    """Strictly parse ``@@SHM_OK <name> <slot_count> <slot_payload_bytes>``.

    Returns ``False`` on ``@@ERR``, malformed reply, or any geometry/name mismatch so
    the caller can cleanly fall back to legacy pipe ``I``.
    """
    raw_items: list[str | bytes]
    if isinstance(reply_tokens, bytes):
        try:
            raw_items = list(reply_tokens.decode("ascii").split())
        except UnicodeDecodeError:
            return False
    elif isinstance(reply_tokens, str):
        raw_items = list(reply_tokens.split())
    elif isinstance(reply_tokens, Sequence):
        raw_items = list(reply_tokens)
    else:
        return False

    if len(raw_items) != 4:
        return False

    tokens: list[str] = []
    for item in raw_items:
        if isinstance(item, bytes):
            try:
                tokens.append(item.decode("ascii"))
            except UnicodeDecodeError:
                return False
        elif isinstance(item, str):
            tokens.append(item)
        else:
            return False

    if tokens[0] != "@@SHM_OK":
        return False
    if tokens[1] != ring.name:
        return False
    if tokens[2] != str(ring.slot_count):
        return False
    if tokens[3] != str(ring.slot_payload_bytes):
        return False
    return True


# ---------------------------------------------------------------------------
# Lazy Single-Decode FfmpegRawVideoReader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawRgbFrame:
    """Single decoded raw RGB24 video frame."""

    frame_index: int
    width: int
    height: int
    pixels: bytes
    timestamp_us: int

    @property
    def byte_len(self) -> int:
        return len(self.pixels)

    @property
    def pixel_format(self) -> int:
        return PIXEL_FMT_RGB24


def _format_fps(fps: float) -> str:
    val = float(fps)
    if val.is_integer():
        return str(int(val))
    return f"{val:.6f}".rstrip("0").rstrip(".")


class FfmpegRawVideoReader:
    """Strictly lazy continuous single-decode raw RGB24 video frame reader.

    Never spawns ``ffmpeg`` or touches I/O during ``__init__``. Supports direct binary
    ``stream`` injection (e.g. ``io.BytesIO``) or custom ``popen_factory`` for offline,
    subprocess-free tests.
    """

    def __init__(
        self,
        source: str | os.PathLike[str],
        *,
        width: int,
        height: int,
        fps: float | None = None,
        ffmpeg_bin: str = "ffmpeg",
        max_frames: int | None = None,
        extra_input_args: Sequence[str] = (),
        extra_filter: str | None = None,
        stream: BinaryIO | None = None,
        popen_factory: Callable[..., Any] | None = None,
        allow_truncated_tail: bool = False,
    ) -> None:
        if isinstance(source, os.PathLike):
            source_str = os.fspath(source)
        elif isinstance(source, str):
            source_str = source
        else:
            raise ShmRingValidationError(
                f"source must be str or PathLike (got {type(source).__name__})"
            )
        if "\x00" in source_str:
            raise ShmRingValidationError("source must not contain NUL bytes")
        if stream is None and not source_str:
            raise ShmRingValidationError("source must be non-empty when stream is not provided")

        w = _require_int(width, "width")
        h = _require_int(height, "height")
        if w <= 0 or w > MAX_FRAME_DIM:
            raise ShmRingValidationError(f"width must be in 1..{MAX_FRAME_DIM} (got {w})")
        if h <= 0 or h > MAX_FRAME_DIM:
            raise ShmRingValidationError(f"height must be in 1..{MAX_FRAME_DIM} (got {h})")

        validated_fps: float | None = None
        if fps is not None:
            if isinstance(fps, bool) or not isinstance(fps, (int, float)):
                raise ShmRingValidationError(
                    f"fps must be a positive finite number or None (got {type(fps).__name__})"
                )
            fps_f = float(fps)
            if not math.isfinite(fps_f) or fps_f <= 0.0:
                raise ShmRingValidationError(f"fps must be finite and > 0 (got {fps!r})")
            validated_fps = fps_f

        validated_max_frames: int | None = None
        if max_frames is not None:
            mf = _require_int(max_frames, "max_frames")
            if mf <= 0:
                raise ShmRingValidationError(f"max_frames must be > 0 (got {mf})")
            validated_max_frames = mf

        if not isinstance(ffmpeg_bin, str) or not ffmpeg_bin or "\x00" in ffmpeg_bin:
            raise ShmRingValidationError("ffmpeg_bin must be a non-empty string without NUL bytes")

        if isinstance(extra_input_args, (str, bytes)):
            raise ShmRingValidationError("extra_input_args must be a sequence of str arguments")
        args_tuple: list[str] = []
        for idx, arg in enumerate(extra_input_args):
            if not isinstance(arg, str) or "\x00" in arg:
                raise ShmRingValidationError(
                    f"extra_input_args[{idx}] must be a str without NUL bytes"
                )
            args_tuple.append(arg)

        if extra_filter is not None:
            if not isinstance(extra_filter, str) or "\x00" in extra_filter:
                raise ShmRingValidationError(
                    "extra_filter must be a str without NUL bytes or None"
                )

        if stream is not None and popen_factory is not None:
            raise ShmRingValidationError(
                "specify at most one of stream or popen_factory"
            )
        if popen_factory is not None and not callable(popen_factory):
            raise ShmRingValidationError("popen_factory must be callable")
        if not isinstance(allow_truncated_tail, bool):
            raise ShmRingValidationError("allow_truncated_tail must be a bool")

        self._source = source_str
        self._width = w
        self._height = h
        self._frame_bytes = w * h * RGB24_CHANNELS
        self._fps = validated_fps
        self._ffmpeg_bin = ffmpeg_bin
        self._max_frames = validated_max_frames
        self._extra_input_args = tuple(args_tuple)
        self._extra_filter = extra_filter.strip() if extra_filter else None
        self._injected_stream = stream
        self._popen_factory = popen_factory
        self._allow_truncated_tail = allow_truncated_tail

        # Strictly lazy runtime state: nothing spawned or opened yet.
        self._proc: Any = None
        self._stream: BinaryIO | None = None
        self._started = False
        self._eof = False
        self._closed = False
        self._frames_read = 0
        self._start_ns = 0
        self._last_ts_us = -1

    @property
    def source(self) -> str:
        return self._source

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def frame_bytes(self) -> int:
        return self._frame_bytes

    @property
    def fps(self) -> float | None:
        return self._fps

    @property
    def max_frames(self) -> int | None:
        return self._max_frames

    @property
    def frames_read(self) -> int:
        return self._frames_read

    @property
    def started(self) -> bool:
        return self._started

    @property
    def closed(self) -> bool:
        return self._closed

    def build_command(self) -> list[str]:
        """Build the single-decode ffmpeg argv list with zero shell interpolation."""
        cmd: list[str] = [
            self._ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
        ]
        if self._extra_input_args:
            cmd.extend(self._extra_input_args)
        cmd.extend(["-i", self._source])

        vf_parts = [f"scale={self._width}:{self._height}"]
        if self._extra_filter:
            vf_parts.append(self._extra_filter)
        cmd.extend(["-vf", ",".join(vf_parts)])

        if self._fps is not None:
            cmd.extend(["-r", _format_fps(self._fps)])
        if self._max_frames is not None:
            cmd.extend(["-frames:v", str(self._max_frames)])

        cmd.extend([
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        return cmd

    def _ensure_started(self) -> None:
        if self._started:
            return
        self._start_ns = time.monotonic_ns()
        if self._injected_stream is not None:
            self._stream = self._injected_stream
            self._started = True
            return

        cmd = self.build_command()
        factory = self._popen_factory if self._popen_factory is not None else subprocess.Popen
        proc = factory(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
        )
        stdout = getattr(proc, "stdout", None)
        if stdout is None:
            self._proc = proc
            self.close()
            raise ShmRingError("ffmpeg subprocess did not provide a readable stdout pipe")
        self._proc = proc
        self._stream = stdout
        self._started = True

    def _next_timestamp_us(self, frame_index: int) -> int:
        if self._fps is not None:
            ts = int(round(frame_index * 1_000_000.0 / self._fps))
        else:
            ts = 0 if frame_index == 0 else (time.monotonic_ns() - self._start_ns) // 1000
        if frame_index > 0 and ts <= self._last_ts_us:
            ts = self._last_ts_us + 1
        self._last_ts_us = ts
        return ts

    def read_frame(self) -> RawRgbFrame | None:
        """Read one exact raw RGB24 frame (``width * height * 3`` bytes), or ``None`` on EOF."""
        if self._eof:
            return None
        if self._closed:
            raise ShmRingClosedError("FfmpegRawVideoReader is closed")
        if self._max_frames is not None and self._frames_read >= self._max_frames:
            self._eof = True
            return None

        self._ensure_started()
        assert self._stream is not None

        needed = self._frame_bytes
        buf = bytearray()
        while len(buf) < needed:
            chunk = self._stream.read(needed - len(buf))
            if not chunk:
                break
            buf.extend(chunk)

        if not buf:
            self._eof = True
            return None

        if len(buf) < needed:
            self._eof = True
            if self._allow_truncated_tail:
                return None
            raise ShmRingValidationError(
                f"truncated trailing raw RGB24 frame: got {len(buf)} bytes, expected {needed}"
            )

        frame_index = self._frames_read
        self._frames_read += 1
        ts_us = self._next_timestamp_us(frame_index)
        return RawRgbFrame(
            frame_index=frame_index,
            width=self._width,
            height=self._height,
            pixels=bytes(buf),
            timestamp_us=ts_us,
        )

    def iter_frames(self) -> Iterator[RawRgbFrame]:
        """Yield decoded ``RawRgbFrame`` objects up to ``max_frames`` and close cleanly."""
        try:
            while True:
                frame = self.read_frame()
                if frame is None:
                    break
                yield frame
        finally:
            self.close()

    def close(self) -> None:
        """Terminate and reap any spawned ffmpeg subprocess cleanly (idempotent)."""
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        self._proc = None
        self._stream = None
        if proc is None:
            return

        for pipe_attr in ("stdout", "stderr"):
            pipe = getattr(proc, pipe_attr, None)
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

        try:
            poll_fn = getattr(proc, "poll", None)
            still_running = poll_fn() is None if callable(poll_fn) else True
            if still_running:
                term_fn = getattr(proc, "terminate", None)
                if callable(term_fn):
                    try:
                        term_fn()
                    except OSError:
                        pass
                wait_fn = getattr(proc, "wait", None)
                if callable(wait_fn):
                    try:
                        wait_fn(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        kill_fn = getattr(proc, "kill", None)
                        if callable(kill_fn):
                            try:
                                kill_fn()
                            except OSError:
                                pass
                        try:
                            wait_fn(timeout=2.0)
                        except Exception:
                            pass
            else:
                wait_fn = getattr(proc, "wait", None)
                if callable(wait_fn):
                    try:
                        wait_fn(timeout=0)
                    except Exception:
                        pass
        except Exception:
            pass

    def __enter__(self) -> FfmpegRawVideoReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
