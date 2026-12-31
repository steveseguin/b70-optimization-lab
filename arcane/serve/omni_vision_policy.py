"""Omni vision streaming policy, exact temporal slice cache, and cooperative audio-yielding session.

Pure Python stdlib only, zero ``time.sleep`` calls.

Policies (strictly and honestly labeled per #790 and #796):
  - ``full`` (STRICT DEFAULT): ``max_slice_nums = 9`` (up to 578 visual tokens), uncached full-detail
    lossless fidelity (``scope_label="fresh_full_detail"``, ``is_fresh_full_detail=True``).
  - ``exact_slice_cache`` (opt-in, lossless): ``max_slice_nums = 9`` using a strictly bounded LRU
    ``ExactTemporalSliceCache`` keyed by ``(session_id, slice_pixel_sha256, width, height, slice_index,
    grid_cols, grid_rows, model_weights_sha256, vision_weights_sha256, precision_mode, max_slice_nums)``.
    Completely isolated from stateless single-image HTTP requests.
  - ``overview`` (opt-in): ``max_slice_nums = 1`` (66 visual tokens overview per frame),
    ``scope_label="overview_ms1"``, ``is_fresh_full_detail=False``.
  - ``adaptive`` (opt-in): ``max_slice_nums = 1`` overview every frame + periodic full-detail keyframes
    (``keyframe_interval_frames`` and/or ``keyframe_interval_ms``) at ``max_slice_nums = 9`` + on-demand
    HD triggers (``request_hd(reason=...)``) at ``max_slice_nums = 9``.

Issue #796 Pipeline Honesty Contract:
  - ``process_frame()`` NEVER synthesizes SHA-256 or placeholder embeddings, NEVER counts no-op prefill
    chunks, and NEVER caches placeholder bytes under a real model identity.
  - Both a real session-bound encoder callback (``encode_slices`` / ``vit_batch_fn``) and a real
    session-bound prefill callback (``prefill_chunk`` / ``prefill_chunk_fn``) returning an explicit
    commit receipt (frame/image identity + positive ``committed_tokens``) are REQUIRED; otherwise
    ``process_frame()`` fails closed with ``OmniVideoError(code="video_pipeline_unwired")``.
  - Frame pipeline statuses are explicitly separated:
    ``policy_decision`` -> ``queued`` -> ``encoded`` -> ``prefilled`` -> ``committed``
    (plus ``rejected``, ``cancelled``, ``failed``).
"""
from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
import hashlib
import math
import sys
import threading
import time
from typing import Any, Callable, Iterable, Iterator

POLICY_FULL = "full"
POLICY_EXACT_SLICE_CACHE = "exact_slice_cache"
POLICY_OVERVIEW = "overview"
POLICY_ADAPTIVE = "adaptive"
POLICY_ADAPTIVE_OVERVIEW = "adaptive_overview"

_POLICY_ALIASES: dict[str, str] = {
    POLICY_ADAPTIVE_OVERVIEW: POLICY_ADAPTIVE,
}

VALID_VIDEO_POLICIES = frozenset({
    POLICY_FULL,
    POLICY_EXACT_SLICE_CACHE,
    POLICY_OVERVIEW,
    POLICY_ADAPTIVE,
})

FULL_MAX_SLICE_NUMS = 9
OVERVIEW_MAX_SLICE_NUMS = 1
FULL_ESTIMATED_VISUAL_TOKENS = 578
OVERVIEW_ESTIMATED_VISUAL_TOKENS = 66

DEFAULT_KEYFRAME_INTERVAL_FRAMES = 10
DEFAULT_CACHE_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_CACHE_MAX_ENTRIES = 512
DEFAULT_MAX_PENDING_FRAMES = 2
MIN_PENDING_FRAMES = 1
MAX_PENDING_FRAMES = 32
DEFAULT_MAX_FRAME_BYTES = 32 * 1024 * 1024
DEFAULT_PRECISION_MODE = "kv=f16:mode=balanced:dtype=fp16"
DEFAULT_VIT_BATCH_SIZE = 4
DEFAULT_PREFILL_CHUNK_TOKENS = 128
DEFAULT_AUDIO_YIELD_TIMEOUT_S = 0.05

STATELESS_HTTP_SESSION_PREFIX = "http_stateless"

SCOPE_FRESH_FULL_DETAIL = "fresh_full_detail"
SCOPE_EXACT_SLICE_CACHE_LOSSLESS = "exact_slice_cache_lossless"
SCOPE_EXACT_SLICE_CACHE_COLD = "exact_slice_cache_lossless_cold"
SCOPE_OVERVIEW_MS1 = "overview_ms1"
SCOPE_ADAPTIVE_OVERVIEW_MS1 = "adaptive_overview_ms1"
SCOPE_ADAPTIVE_KEYFRAME_MS9 = "adaptive_keyframe_ms9"
SCOPE_ADAPTIVE_ONDEMAND_HD_MS9 = "adaptive_ondemand_hd_ms9"

STAGE_POLICY_DECISION = "policy_decision"
STAGE_QUEUED = "queued"
STAGE_ENCODED = "encoded"
STAGE_PREFILLED = "prefilled"
STAGE_COMMITTED = "committed"
STAGE_REJECTED = "rejected"
STAGE_CANCELLED = "cancelled"
STAGE_FAILED = "failed"

_CONFIG_KEYS = frozenset({
    "policy",
    "full_max_slice_nums",
    "overview_max_slice_nums",
    "keyframe_interval_frames",
    "keyframe_interval_ms",
    "cache_max_bytes",
    "cache_max_entries",
    "max_pending_frames",
    "max_frame_bytes",
    "model_weights_sha256",
    "vision_weights_sha256",
    "precision_mode",
    "vit_batch_size",
    "prefill_chunk_tokens",
    "audio_yield_timeout_s",
})


class VideoPolicy(str, Enum):
    """Honestly labeled omni vision streaming policies."""

    FULL = POLICY_FULL
    EXACT_SLICE_CACHE = POLICY_EXACT_SLICE_CACHE
    OVERVIEW = POLICY_OVERVIEW
    ADAPTIVE = POLICY_ADAPTIVE


class VideoFrameStatus(str, Enum):
    """Explicitly separated video frame pipeline states (#796)."""

    POLICY_DECISION = STAGE_POLICY_DECISION
    QUEUED = STAGE_QUEUED
    ENCODED = STAGE_ENCODED
    PREFILLED = STAGE_PREFILLED
    COMMITTED = STAGE_COMMITTED
    REJECTED = STAGE_REJECTED
    CANCELLED = STAGE_CANCELLED
    FAILED = STAGE_FAILED


class OmniVideoError(ValueError):
    """Structured fail-closed validation or runtime error for omni video streaming."""

    def __init__(self, message: str, code: str = "invalid_video_value", param: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.param = param


class StatelessHttpCacheIsolationError(RuntimeError):
    """Raised when a stateless single-image HTTP caller or foreign session attempts to touch slice cache state."""


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_valid_streaming_session_id(session_id: Any) -> bool:
    if not isinstance(session_id, str):
        return False
    stripped = session_id.strip()
    if not stripped:
        return False
    if stripped.lower().startswith(STATELESS_HTTP_SESSION_PREFIX):
        return False
    return True


def _normalize_policy(policy: Any, param: str = "policy") -> str:
    if isinstance(policy, VideoPolicy):
        return policy.value
    if not isinstance(policy, str):
        raise OmniVideoError(f"{param} must be a string", "invalid_video_policy", param)
    normalized = policy.strip().lower()
    normalized = _POLICY_ALIASES.get(normalized, normalized)
    if normalized not in VALID_VIDEO_POLICIES:
        allowed = ", ".join(sorted(VALID_VIDEO_POLICIES | set(_POLICY_ALIASES)))
        raise OmniVideoError(
            f"Unsupported video policy {policy!r}; expected one of: {allowed}",
            "unsupported_value",
            param,
        )
    return normalized


def estimate_visual_tokens(max_slice_nums: int) -> int:
    """Estimate visual token budget for a MiniCPM-o / omni slice budget (66 for ms=1, up to 578 for ms=9)."""
    if max_slice_nums <= 1:
        return OVERVIEW_ESTIMATED_VISUAL_TOKENS
    if max_slice_nums >= FULL_MAX_SLICE_NUMS:
        return FULL_ESTIMATED_VISUAL_TOKENS
    return OVERVIEW_ESTIMATED_VISUAL_TOKENS + (
        (FULL_ESTIMATED_VISUAL_TOKENS - OVERVIEW_ESTIMATED_VISUAL_TOKENS) * max_slice_nums
    ) // FULL_MAX_SLICE_NUMS


def hash_slice_rgb_bytes(rgb_bytes: bytes | bytearray | memoryview) -> str:
    """Compute exact SHA-256 hex digest of post-resize raw RGB bytes for a single slice (cache keying only)."""
    return hashlib.sha256(bytes(rgb_bytes)).hexdigest()


@dataclass(frozen=True)
class OmniVideoPolicyConfig:
    """Validated configuration for an ``OmniVideoStreamSession``."""

    policy: str = POLICY_FULL
    full_max_slice_nums: int = FULL_MAX_SLICE_NUMS
    overview_max_slice_nums: int = OVERVIEW_MAX_SLICE_NUMS
    keyframe_interval_frames: int = DEFAULT_KEYFRAME_INTERVAL_FRAMES
    keyframe_interval_ms: int | None = None
    cache_max_bytes: int = DEFAULT_CACHE_MAX_BYTES
    cache_max_entries: int = DEFAULT_CACHE_MAX_ENTRIES
    max_pending_frames: int = DEFAULT_MAX_PENDING_FRAMES
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES
    model_weights_sha256: str = ""
    vision_weights_sha256: str = ""
    precision_mode: str = DEFAULT_PRECISION_MODE
    vit_batch_size: int = DEFAULT_VIT_BATCH_SIZE
    prefill_chunk_tokens: int = DEFAULT_PREFILL_CHUNK_TOKENS
    audio_yield_timeout_s: float = DEFAULT_AUDIO_YIELD_TIMEOUT_S

    def __post_init__(self) -> None:
        normalized = _normalize_policy(self.policy, "policy")
        object.__setattr__(self, "policy", normalized)

        if not _is_strict_int(self.full_max_slice_nums) or not (1 <= self.full_max_slice_nums <= FULL_MAX_SLICE_NUMS):
            raise OmniVideoError(
                f"full_max_slice_nums must be an integer in 1..{FULL_MAX_SLICE_NUMS}",
                "invalid_video_config",
                "full_max_slice_nums",
            )
        if not _is_strict_int(self.overview_max_slice_nums) or not (
            1 <= self.overview_max_slice_nums <= FULL_MAX_SLICE_NUMS
        ):
            raise OmniVideoError(
                f"overview_max_slice_nums must be an integer in 1..{FULL_MAX_SLICE_NUMS}",
                "invalid_video_config",
                "overview_max_slice_nums",
            )
        if not _is_strict_int(self.keyframe_interval_frames) or self.keyframe_interval_frames < 1:
            raise OmniVideoError(
                "keyframe_interval_frames must be an integer >= 1",
                "invalid_video_config",
                "keyframe_interval_frames",
            )
        if self.keyframe_interval_ms is not None:
            if not _is_strict_int(self.keyframe_interval_ms) or self.keyframe_interval_ms < 1:
                raise OmniVideoError(
                    "keyframe_interval_ms must be null or an integer >= 1",
                    "invalid_video_config",
                    "keyframe_interval_ms",
                )
        if not _is_strict_int(self.cache_max_bytes) or self.cache_max_bytes <= 0:
            raise OmniVideoError(
                "cache_max_bytes must be a positive integer",
                "invalid_video_config",
                "cache_max_bytes",
            )
        if not _is_strict_int(self.cache_max_entries) or self.cache_max_entries <= 0:
            raise OmniVideoError(
                "cache_max_entries must be a positive integer",
                "invalid_video_config",
                "cache_max_entries",
            )
        if not _is_strict_int(self.max_pending_frames) or not (
            MIN_PENDING_FRAMES <= self.max_pending_frames <= MAX_PENDING_FRAMES
        ):
            raise OmniVideoError(
                f"max_pending_frames must be an integer in {MIN_PENDING_FRAMES}..{MAX_PENDING_FRAMES}",
                "invalid_video_config",
                "max_pending_frames",
            )
        if not _is_strict_int(self.max_frame_bytes) or self.max_frame_bytes <= 0:
            raise OmniVideoError(
                "max_frame_bytes must be a positive integer",
                "invalid_video_config",
                "max_frame_bytes",
            )
        for field_name in ("model_weights_sha256", "vision_weights_sha256", "precision_mode"):
            val = getattr(self, field_name)
            if not isinstance(val, str):
                raise OmniVideoError(f"{field_name} must be a string", "invalid_video_config", field_name)
        if not _is_strict_int(self.vit_batch_size) or self.vit_batch_size < 1:
            raise OmniVideoError(
                "vit_batch_size must be an integer >= 1",
                "invalid_video_config",
                "vit_batch_size",
            )
        if not _is_strict_int(self.prefill_chunk_tokens) or self.prefill_chunk_tokens < 1:
            raise OmniVideoError(
                "prefill_chunk_tokens must be an integer >= 1",
                "invalid_video_config",
                "prefill_chunk_tokens",
            )
        if (
            isinstance(self.audio_yield_timeout_s, bool)
            or not isinstance(self.audio_yield_timeout_s, (int, float))
            or not math.isfinite(self.audio_yield_timeout_s)
            or self.audio_yield_timeout_s <= 0
        ):
            raise OmniVideoError(
                "audio_yield_timeout_s must be a positive finite number",
                "invalid_video_config",
                "audio_yield_timeout_s",
            )
        object.__setattr__(self, "audio_yield_timeout_s", float(self.audio_yield_timeout_s))

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any] | None,
        *,
        base: OmniVideoPolicyConfig | None = None,
        param_prefix: str = "session.video",
    ) -> OmniVideoPolicyConfig:
        if data is None:
            return base if base is not None else cls()
        if not isinstance(data, dict):
            raise OmniVideoError(f"{param_prefix} must be an object", "invalid_video_config", param_prefix)
        extra = set(data) - _CONFIG_KEYS
        if extra:
            bad = sorted(extra)[0]
            raise OmniVideoError(
                f"Unsupported video option {bad!r}",
                "unsupported_value",
                f"{param_prefix}.{bad}",
            )
        seed = base if base is not None else cls()
        merged: dict[str, Any] = {
            "policy": seed.policy,
            "full_max_slice_nums": seed.full_max_slice_nums,
            "overview_max_slice_nums": seed.overview_max_slice_nums,
            "keyframe_interval_frames": seed.keyframe_interval_frames,
            "keyframe_interval_ms": seed.keyframe_interval_ms,
            "cache_max_bytes": seed.cache_max_bytes,
            "cache_max_entries": seed.cache_max_entries,
            "max_pending_frames": seed.max_pending_frames,
            "max_frame_bytes": seed.max_frame_bytes,
            "model_weights_sha256": seed.model_weights_sha256,
            "vision_weights_sha256": seed.vision_weights_sha256,
            "precision_mode": seed.precision_mode,
            "vit_batch_size": seed.vit_batch_size,
            "prefill_chunk_tokens": seed.prefill_chunk_tokens,
            "audio_yield_timeout_s": seed.audio_yield_timeout_s,
        }
        merged.update(data)
        try:
            return cls(**merged)
        except OmniVideoError as exc:
            param = f"{param_prefix}.{exc.param}" if exc.param and not exc.param.startswith(param_prefix) else exc.param
            raise OmniVideoError(str(exc), exc.code, param) from None

    @property
    def default_max_slice_nums(self) -> int:
        if self.policy in (POLICY_FULL, POLICY_EXACT_SLICE_CACHE):
            return self.full_max_slice_nums
        return self.overview_max_slice_nums

    @property
    def fidelity_class(self) -> str:
        if self.policy in (POLICY_FULL, POLICY_EXACT_SLICE_CACHE):
            return "lossless_full"
        if self.policy == POLICY_OVERVIEW:
            return "overview_reduced"
        return "adaptive_mixed"

    @property
    def default_scope_label(self) -> str:
        if self.policy == POLICY_FULL:
            return SCOPE_FRESH_FULL_DETAIL
        if self.policy == POLICY_EXACT_SLICE_CACHE:
            return SCOPE_EXACT_SLICE_CACHE_COLD
        if self.policy == POLICY_OVERVIEW:
            return SCOPE_OVERVIEW_MS1
        return SCOPE_ADAPTIVE_OVERVIEW_MS1

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "policy": self.policy,
            "max_slice_nums": self.default_max_slice_nums,
            "full_max_slice_nums": self.full_max_slice_nums,
            "overview_max_slice_nums": self.overview_max_slice_nums,
            "keyframe_interval_frames": self.keyframe_interval_frames,
            "keyframe_interval_ms": self.keyframe_interval_ms,
            "cache_max_bytes": self.cache_max_bytes,
            "cache_max_entries": self.cache_max_entries,
            "max_pending_frames": self.max_pending_frames,
            "max_frame_bytes": self.max_frame_bytes,
            "precision_mode": self.precision_mode,
            "fidelity_class": self.fidelity_class,
            "scope_label": self.default_scope_label,
            "is_fresh_full_detail": self.policy == POLICY_FULL and self.full_max_slice_nums >= FULL_MAX_SLICE_NUMS,
        }


# Exact temporal slice cache ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class SliceCacheKey:
    """Composite exact key for a single temporal vision slice inside one streaming session."""

    session_id: str
    slice_pixel_sha256: str
    width: int
    height: int
    slice_index: int
    grid_cols: int
    grid_rows: int
    model_weights_sha256: str
    vision_weights_sha256: str
    precision_mode: str
    max_slice_nums: int

    def __post_init__(self) -> None:
        if not isinstance(self.slice_pixel_sha256, str) or not self.slice_pixel_sha256:
            raise OmniVideoError("slice_pixel_sha256 must be a non-empty hex digest", "invalid_cache_key")
        if not _is_strict_int(self.width) or self.width <= 0:
            raise OmniVideoError("width must be a positive integer", "invalid_cache_key")
        if not _is_strict_int(self.height) or self.height <= 0:
            raise OmniVideoError("height must be a positive integer", "invalid_cache_key")
        if not _is_strict_int(self.slice_index) or self.slice_index < 0:
            raise OmniVideoError("slice_index must be a nonnegative integer", "invalid_cache_key")
        if not _is_strict_int(self.grid_cols) or self.grid_cols < 1:
            raise OmniVideoError("grid_cols must be an integer >= 1", "invalid_cache_key")
        if not _is_strict_int(self.grid_rows) or self.grid_rows < 1:
            raise OmniVideoError("grid_rows must be an integer >= 1", "invalid_cache_key")
        if not _is_strict_int(self.max_slice_nums) or self.max_slice_nums < 1:
            raise OmniVideoError("max_slice_nums must be an integer >= 1", "invalid_cache_key")
        if not isinstance(self.model_weights_sha256, str):
            raise OmniVideoError("model_weights_sha256 must be a string", "invalid_cache_key")
        if not isinstance(self.vision_weights_sha256, str):
            raise OmniVideoError("vision_weights_sha256 must be a string", "invalid_cache_key")
        if not isinstance(self.precision_mode, str):
            raise OmniVideoError("precision_mode must be a string", "invalid_cache_key")

    @classmethod
    def from_slice_rgb(
        cls,
        *,
        session_id: str,
        rgb_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
        slice_index: int,
        grid_cols: int,
        grid_rows: int,
        model_weights_sha256: str,
        vision_weights_sha256: str,
        precision_mode: str,
        max_slice_nums: int,
    ) -> SliceCacheKey:
        return cls(
            session_id=session_id,
            slice_pixel_sha256=hash_slice_rgb_bytes(rgb_bytes),
            width=width,
            height=height,
            slice_index=slice_index,
            grid_cols=grid_cols,
            grid_rows=grid_rows,
            model_weights_sha256=model_weights_sha256,
            vision_weights_sha256=vision_weights_sha256,
            precision_mode=precision_mode,
            max_slice_nums=max_slice_nums,
        )


def _estimate_value_bytes(value: Any) -> int:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    return max(1, sys.getsizeof(value))


class ExactTemporalSliceCache:
    """Strictly bounded LRU cache for exact lossless temporal vision slice reuse.

    Enforces BOTH ``max_bytes`` and ``max_entries`` via ``collections.OrderedDict`` and strictly refuses
    stateless single-image HTTP requests (raising ``StatelessHttpCacheIsolationError``).
    """

    def __init__(
        self,
        *,
        max_bytes: int = DEFAULT_CACHE_MAX_BYTES,
        max_entries: int = DEFAULT_CACHE_MAX_ENTRIES,
        bound_session_id: str | None = None,
    ) -> None:
        if not _is_strict_int(max_bytes) or max_bytes <= 0:
            raise OmniVideoError("max_bytes must be a positive integer", "invalid_cache_config", "max_bytes")
        if not _is_strict_int(max_entries) or max_entries <= 0:
            raise OmniVideoError("max_entries must be a positive integer", "invalid_cache_config", "max_entries")
        if bound_session_id is not None and not _is_valid_streaming_session_id(bound_session_id):
            raise StatelessHttpCacheIsolationError(
                f"ExactTemporalSliceCache cannot bind to invalid or stateless HTTP session_id {bound_session_id!r}"
            )
        self._max_bytes = max_bytes
        self._max_entries = max_entries
        self._bound_session_id = bound_session_id
        self._lock = threading.RLock()
        self._entries: OrderedDict[SliceCacheKey, tuple[Any, int]] = OrderedDict()
        self._current_bytes = 0
        self._peak_bytes = 0
        self._peak_entries = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._oversize_rejections = 0
        self._stateless_http_rejections = 0

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def bound_session_id(self) -> str | None:
        return self._bound_session_id

    @property
    def current_bytes(self) -> int:
        with self._lock:
            return self._current_bytes

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def peak_bytes(self) -> int:
        with self._lock:
            return self._peak_bytes

    @property
    def peak_entries(self) -> int:
        with self._lock:
            return self._peak_entries

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    @property
    def oversize_rejections(self) -> int:
        with self._lock:
            return self._oversize_rejections

    @property
    def stateless_http_rejections(self) -> int:
        with self._lock:
            return self._stateless_http_rejections

    def _assert_isolated_locked(self, key: SliceCacheKey, *, is_stateless_http: bool) -> None:
        if not isinstance(key, SliceCacheKey):
            raise TypeError(f"Expected SliceCacheKey, got {type(key).__name__}")
        if is_stateless_http or not _is_valid_streaming_session_id(key.session_id):
            self._stateless_http_rejections += 1
            raise StatelessHttpCacheIsolationError(
                "ExactTemporalSliceCache is strictly isolated from stateless single-image HTTP requests "
                f"(is_stateless_http={is_stateless_http}, session_id={key.session_id!r})"
            )
        if self._bound_session_id is not None and key.session_id != self._bound_session_id:
            self._stateless_http_rejections += 1
            raise StatelessHttpCacheIsolationError(
                f"Cross-session slice cache access denied: cache bound to {self._bound_session_id!r}, "
                f"got {key.session_id!r}"
            )

    def lookup(self, key: SliceCacheKey, *, is_stateless_http: bool = False, default: Any = None) -> Any:
        with self._lock:
            self._assert_isolated_locked(key, is_stateless_http=is_stateless_http)
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return default
            self._entries.move_to_end(key)
            self._hits += 1
            return entry[0]

    get = lookup

    def put(
        self,
        key: SliceCacheKey,
        value: Any,
        *,
        byte_size: int | None = None,
        is_stateless_http: bool = False,
    ) -> bool:
        with self._lock:
            self._assert_isolated_locked(key, is_stateless_http=is_stateless_http)
            if value is None:
                raise OmniVideoError("Cannot cache None slice embedding", "invalid_cache_entry", "value")
            size = _estimate_value_bytes(value) if byte_size is None else byte_size
            if not _is_strict_int(size) or size < 0:
                raise OmniVideoError("byte_size must be a nonnegative integer", "invalid_cache_entry", "byte_size")
            if size > self._max_bytes:
                # Never evict valid cached entries for a single uncacheable oversize item.
                self._oversize_rejections += 1
                return False
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._current_bytes -= existing[1]
            while self._entries and (
                self._current_bytes + size > self._max_bytes or len(self._entries) >= self._max_entries
            ):
                _, (_, evicted_bytes) = self._entries.popitem(last=False)
                self._current_bytes -= evicted_bytes
                self._evictions += 1
            self._entries[key] = (value, size)
            self._current_bytes += size
            if self._current_bytes > self._peak_bytes:
                self._peak_bytes = self._current_bytes
            if len(self._entries) > self._peak_entries:
                self._peak_entries = len(self._entries)
            return True

    def invalidate_session(self, session_id: str) -> int:
        with self._lock:
            to_remove = [k for k in self._entries if k.session_id == session_id]
            for key in to_remove:
                _, size = self._entries.pop(key)
                self._current_bytes -= size
            return len(to_remove)

    def clear(self) -> int:
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            self._current_bytes = 0
            return count

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
                "evictions": self._evictions,
                "oversize_rejections": self._oversize_rejections,
                "stateless_http_rejections": self._stateless_http_rejections,
                "current_bytes": self._current_bytes,
                "entry_count": len(self._entries),
                "peak_bytes": self._peak_bytes,
                "peak_entries": self._peak_entries,
                "max_bytes": self._max_bytes,
                "max_entries": self._max_entries,
            }


@dataclass(frozen=True)
class SliceCacheContext:
    """Explicit cache capability token isolating stateless HTTP requests from streaming slice caches."""

    is_stateless_http: bool
    session_id: str | None
    cache_enabled: bool
    cache: ExactTemporalSliceCache | None

    @classmethod
    def for_stateless_http(cls) -> SliceCacheContext:
        return cls(is_stateless_http=True, session_id=None, cache_enabled=False, cache=None)

    @classmethod
    def for_streaming_session(
        cls,
        session_id: str,
        cache: ExactTemporalSliceCache | None,
        *,
        cache_enabled: bool = True,
    ) -> SliceCacheContext:
        if not _is_valid_streaming_session_id(session_id):
            raise StatelessHttpCacheIsolationError(
                f"Streaming SliceCacheContext requires a valid non-HTTP session_id, got {session_id!r}"
            )
        return cls(
            is_stateless_http=False,
            session_id=session_id,
            cache_enabled=bool(cache_enabled and cache is not None),
            cache=cache if cache_enabled else None,
        )

    def lookup(self, key: SliceCacheKey, *, default: Any = None) -> Any:
        if self.is_stateless_http:
            raise StatelessHttpCacheIsolationError(
                "Stateless HTTP SliceCacheContext cannot perform temporal slice cache lookups"
            )
        if not self.cache_enabled or self.cache is None:
            return default
        return self.cache.lookup(key, is_stateless_http=False, default=default)

    def put(self, key: SliceCacheKey, value: Any, *, byte_size: int | None = None) -> bool:
        if self.is_stateless_http:
            raise StatelessHttpCacheIsolationError(
                "Stateless HTTP SliceCacheContext cannot write to temporal slice cache"
            )
        if not self.cache_enabled or self.cache is None:
            return False
        return self.cache.put(key, value, byte_size=byte_size, is_stateless_http=False)


# Honest #790 scope labels & decisions ------------------------------------------------------------------------

@dataclass(frozen=True)
class FrameScheduleDecision:
    """Explicit #790-labeled per-frame scheduling decision."""

    frame_seq: int
    timestamp_ms: int | float
    policy: str
    max_slice_nums: int
    estimated_visual_tokens: int
    scope_label: str
    session_scope: str
    fidelity_class: str
    is_fresh_full_detail: bool
    is_hd_frame: bool
    hd_reason: str = ""
    cached_slices: int = 0
    total_slices: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_seq": self.frame_seq,
            "timestamp_ms": self.timestamp_ms,
            "policy": self.policy,
            "max_slice_nums": self.max_slice_nums,
            "estimated_visual_tokens": self.estimated_visual_tokens,
            "scope_label": self.scope_label,
            "session_scope": self.session_scope,
            "fidelity_class": self.fidelity_class,
            "is_fresh_full_detail": self.is_fresh_full_detail,
            "is_hd_frame": self.is_hd_frame,
            "hd_reason": self.hd_reason,
            "cached_slices": self.cached_slices,
            "total_slices": self.total_slices,
        }


def validate_no_scope_conflation(decisions: Iterable[Any]) -> None:
    """Enforce #790 accounting honesty: never conflate reduced, adaptive, or cached frames with fresh full-detail.

    Raises ``ValueError`` if any decision claims ``is_fresh_full_detail=True`` when
    ``policy != "full"`` or ``max_slice_nums < 9`` or ``cached_slices > 0``, or if scope labels
    contradict the policy/cache state.
    """
    for idx, item in enumerate(decisions):
        if isinstance(item, ProcessedVideoFrame):
            decision = item.decision
        elif isinstance(item, FrameScheduleDecision):
            decision = item
        elif isinstance(item, dict):
            decision = FrameScheduleDecision(
                frame_seq=int(item.get("frame_seq", idx + 1)),
                timestamp_ms=item.get("timestamp_ms", 0),
                policy=str(item.get("policy", "")),
                max_slice_nums=int(item.get("max_slice_nums", 0)),
                estimated_visual_tokens=int(item.get("estimated_visual_tokens", 0)),
                scope_label=str(item.get("scope_label", "")),
                session_scope=str(item.get("session_scope", "")),
                fidelity_class=str(item.get("fidelity_class", "")),
                is_fresh_full_detail=bool(item.get("is_fresh_full_detail", False)),
                is_hd_frame=bool(item.get("is_hd_frame", False)),
                hd_reason=str(item.get("hd_reason", "")),
                cached_slices=int(item.get("cached_slices", 0)),
                total_slices=int(item.get("total_slices", 0)),
            )
        else:
            raise TypeError(f"Unsupported decision object at index {idx}: {type(item).__name__}")

        if decision.is_fresh_full_detail:
            if decision.policy != POLICY_FULL:
                raise ValueError(
                    f"Scope conflation at frame_seq={decision.frame_seq}: is_fresh_full_detail=True "
                    f"is forbidden for policy={decision.policy!r}"
                )
            if decision.max_slice_nums < FULL_MAX_SLICE_NUMS:
                raise ValueError(
                    f"Scope conflation at frame_seq={decision.frame_seq}: is_fresh_full_detail=True "
                    f"requires max_slice_nums>={FULL_MAX_SLICE_NUMS}, got {decision.max_slice_nums}"
                )
            if decision.cached_slices > 0:
                raise ValueError(
                    f"Scope conflation at frame_seq={decision.frame_seq}: is_fresh_full_detail=True "
                    f"is forbidden when cached_slices={decision.cached_slices} > 0"
                )
            if decision.scope_label != SCOPE_FRESH_FULL_DETAIL:
                raise ValueError(
                    f"Scope conflation at frame_seq={decision.frame_seq}: is_fresh_full_detail=True "
                    f"must use scope_label={SCOPE_FRESH_FULL_DETAIL!r}, got {decision.scope_label!r}"
                )
        elif decision.scope_label == SCOPE_FRESH_FULL_DETAIL:
            raise ValueError(
                f"Scope conflation at frame_seq={decision.frame_seq}: scope_label={SCOPE_FRESH_FULL_DETAIL!r} "
                "requires is_fresh_full_detail=True"
            )

        if decision.policy == POLICY_EXACT_SLICE_CACHE:
            expected_label = (
                SCOPE_EXACT_SLICE_CACHE_LOSSLESS if decision.cached_slices > 0 else SCOPE_EXACT_SLICE_CACHE_COLD
            )
            if decision.scope_label != expected_label:
                raise ValueError(
                    f"Scope conflation at frame_seq={decision.frame_seq}: policy='exact_slice_cache' "
                    f"with cached_slices={decision.cached_slices} must have scope_label={expected_label!r}, "
                    f"got {decision.scope_label!r}"
                )
        elif decision.policy == POLICY_OVERVIEW:
            if decision.scope_label != SCOPE_OVERVIEW_MS1:
                raise ValueError(
                    f"Scope conflation at frame_seq={decision.frame_seq}: policy='overview' "
                    f"must have scope_label={SCOPE_OVERVIEW_MS1!r}, got {decision.scope_label!r}"
                )
        elif decision.policy == POLICY_ADAPTIVE:
            if decision.scope_label not in (
                SCOPE_ADAPTIVE_OVERVIEW_MS1,
                SCOPE_ADAPTIVE_KEYFRAME_MS9,
                SCOPE_ADAPTIVE_ONDEMAND_HD_MS9,
            ):
                raise ValueError(
                    f"Scope conflation at frame_seq={decision.frame_seq}: invalid adaptive scope_label "
                    f"{decision.scope_label!r}"
                )


# Cooperative Audio / TTS priority gate -----------------------------------------------------------------------

class AudioPriorityGate:
    """Cooperative audio/TTS yielding gate between ViT batches and prefill chunks.

    Uses ``threading.Condition.wait(...)`` exclusively (zero ``time.sleep`` calls).
    """

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._manual_busy = False
        self._scope_depth = 0
        self._vit_batch_yields = 0
        self._prefill_chunk_yields = 0
        self._other_yields = 0
        self._total_yield_wait_ms = 0.0

    def _is_busy_locked(self) -> bool:
        return self._manual_busy or self._scope_depth > 0

    @property
    def is_audio_busy(self) -> bool:
        with self._cond:
            return self._is_busy_locked()

    @property
    def vit_batch_yields(self) -> int:
        with self._cond:
            return self._vit_batch_yields

    @property
    def prefill_chunk_yields(self) -> int:
        with self._cond:
            return self._prefill_chunk_yields

    @property
    def total_yields(self) -> int:
        with self._cond:
            return self._vit_batch_yields + self._prefill_chunk_yields + self._other_yields

    def set_audio_busy(self, busy: bool) -> None:
        with self._cond:
            self._manual_busy = bool(busy)
            if not self._is_busy_locked():
                self._cond.notify_all()

    @contextmanager
    def audio_priority_scope(self) -> Iterator[None]:
        with self._cond:
            self._scope_depth += 1
        try:
            yield
        finally:
            with self._cond:
                self._scope_depth = max(0, self._scope_depth - 1)
                if not self._is_busy_locked():
                    self._cond.notify_all()

    def wake_waiters(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def yield_for_audio(
        self,
        stage: str,
        *,
        cancel_event: threading.Event | None = None,
        timeout_s: float = DEFAULT_AUDIO_YIELD_TIMEOUT_S,
    ) -> bool:
        """Yield cleanly when audio/TTS is busy. Returns ``True`` if it yielded, ``False`` otherwise."""
        with self._cond:
            if not self._is_busy_locked():
                return False
            if stage == "vit_batch":
                self._vit_batch_yields += 1
            elif stage == "prefill_chunk":
                self._prefill_chunk_yields += 1
            else:
                self._other_yields += 1
            start = time.monotonic()
            deadline = start + max(0.0, float(timeout_s))
            while self._is_busy_locked():
                if cancel_event is not None and cancel_event.is_set():
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                wait_slice = min(remaining, 0.01) if cancel_event is not None else remaining
                self._cond.wait(timeout=wait_slice)
            self._total_yield_wait_ms += max(0.0, (time.monotonic() - start) * 1000.0)
            return True

    def stats(self) -> dict[str, Any]:
        with self._cond:
            return {
                "is_audio_busy": self._is_busy_locked(),
                "vit_batch_yields": self._vit_batch_yields,
                "prefill_chunk_yields": self._prefill_chunk_yields,
                "other_yields": self._other_yields,
                "total_yields": self._vit_batch_yields + self._prefill_chunk_yields + self._other_yields,
                "total_yield_wait_ms": round(self._total_yield_wait_ms, 3),
            }


# Frame slicing, native callback bundle & commit receipts -----------------------------------------------------

@dataclass(frozen=True)
class VideoSlice:
    """One deterministic post-resize RGB slice extracted from a video frame."""

    slice_index: int
    width: int
    height: int
    grid_cols: int
    grid_rows: int
    rgb_bytes: bytes
    pixel_sha256: str


@dataclass(frozen=True)
class OmniVideoCallbacks:
    """Session-bound native video encoder + prefill callback bundle (#796 / W75M5M-Server)."""

    encode_slices: Callable[[list[VideoSlice], FrameScheduleDecision], list[Any]] | None = None
    prefill_chunk: Callable[[int, int, list[Any], FrameScheduleDecision], Any] | None = None
    session_id: str = ""
    on_reset: Callable[[str], None] | None = None
    on_close: Callable[[str], None] | None = None
    encode_frame: Callable[[VideoFrame, FrameScheduleDecision], Any] | None = None
    prefill_frame: Callable[[Any, VideoFrame, FrameScheduleDecision], Any] | None = None

    def is_valid(self, expected_session_id: str | None = None) -> bool:
        has_slice_pair = callable(self.encode_slices) and callable(self.prefill_chunk)
        has_frame_pair = callable(self.encode_frame) and callable(self.prefill_frame)
        if not (has_slice_pair or has_frame_pair):
            return False
        if expected_session_id is not None and self.session_id and self.session_id != expected_session_id:
            return False
        return True


@dataclass(frozen=True)
class VideoCommitReceipt:
    """Exact session-scoped commit receipt returned by native encoder + prefill callbacks (#796)."""

    session_id: str
    frame_seq: int
    frame_id: str
    image_id: str
    timestamp_ms: int | float
    committed_tokens: int
    slice_ids: tuple[str, ...] = ()
    scope_label: str = ""
    policy: str = ""
    max_slice_nums: int = 0
    cached_slices: int = 0
    total_slices: int = 0
    cancel_epoch: int = 0
    session_reset_epoch: int = 0
    worker_id: str = ""
    worker_pid: int = 0
    worker_generation: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "frame_seq": self.frame_seq,
            "frame_id": self.frame_id,
            "image_id": self.image_id,
            "timestamp_ms": self.timestamp_ms,
            "committed_tokens": self.committed_tokens,
            "slice_ids": list(self.slice_ids),
            "scope_label": self.scope_label,
            "policy": self.policy,
            "max_slice_nums": self.max_slice_nums,
            "cached_slices": self.cached_slices,
            "total_slices": self.total_slices,
            "cancel_epoch": self.cancel_epoch,
            "session_reset_epoch": self.session_reset_epoch,
            "worker_id": self.worker_id,
            "worker_pid": self.worker_pid,
            "worker_generation": self.worker_generation,
            "metadata": dict(self.metadata),
        }


def choose_slice_grid(width: int, height: int, max_slice_nums: int) -> tuple[int, int]:
    """Choose deterministic ``(grid_cols, grid_rows)`` with ``grid_cols * grid_rows <= max_slice_nums``."""
    if max_slice_nums <= 1 or (width == 1 and height == 1):
        return 1, 1
    best = (1, 1)
    best_count = 1
    best_aspect_err = float("inf")
    aspect = width / float(height)
    max_cols = min(width, max_slice_nums)
    max_rows = min(height, max_slice_nums)
    for cols in range(1, max_cols + 1):
        for rows in range(1, min(max_rows, max_slice_nums // cols) + 1):
            count = cols * rows
            err = abs((cols / float(rows)) - aspect)
            if count > best_count or (count == best_count and err < best_aspect_err):
                best = (cols, rows)
                best_count = count
                best_aspect_err = err
    return best


def slice_rgb_frame(
    width: int,
    height: int,
    rgb_bytes: bytes,
    *,
    max_slice_nums: int,
) -> list[VideoSlice]:
    """Partition an RGB24 frame into deterministic slices (1 overview slice for ms=1, grid tiles up to ms=9)."""
    grid_cols, grid_rows = choose_slice_grid(width, height, max_slice_nums)
    if grid_cols == 1 and grid_rows == 1:
        return [
            VideoSlice(
                slice_index=0,
                width=width,
                height=height,
                grid_cols=1,
                grid_rows=1,
                rgb_bytes=rgb_bytes,
                pixel_sha256=hash_slice_rgb_bytes(rgb_bytes),
            )
        ]

    row_stride = width * 3
    slices: list[VideoSlice] = []
    slice_index = 0
    for gy in range(grid_rows):
        y0 = (gy * height) // grid_rows
        y1 = ((gy + 1) * height) // grid_rows
        sh = y1 - y0
        for gx in range(grid_cols):
            x0 = (gx * width) // grid_cols
            x1 = ((gx + 1) * width) // grid_cols
            sw = x1 - x0
            buf = bytearray(sw * sh * 3)
            dst = 0
            seg_len = sw * 3
            for row in range(y0, y1):
                src = row * row_stride + x0 * 3
                buf[dst:dst + seg_len] = rgb_bytes[src:src + seg_len]
                dst += seg_len
            tile_bytes = bytes(buf)
            slices.append(
                VideoSlice(
                    slice_index=slice_index,
                    width=sw,
                    height=sh,
                    grid_cols=grid_cols,
                    grid_rows=grid_rows,
                    rgb_bytes=tile_bytes,
                    pixel_sha256=hash_slice_rgb_bytes(tile_bytes),
                )
            )
            slice_index += 1
    return slices


@dataclass(frozen=True)
class VideoFrame:
    """One validated, sequenced RGB24 frame queued in an ``OmniVideoStreamSession``."""

    frame_seq: int
    timestamp_ms: int | float
    width: int
    height: int
    rgb_bytes: bytes
    force_hd: bool = False
    hd_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    cancel_epoch: int = 0
    enqueued_monotonic: float = 0.0


@dataclass(frozen=True)
class AppendFrameReceipt:
    """Receipt returned synchronously by ``OmniVideoStreamSession.append_frame`` (queued, NOT yet committed)."""

    frame_seq: int
    timestamp_ms: int | float
    decision: FrameScheduleDecision
    dropped_stale: int
    pending_frames: int
    propagated_hd: bool = False
    status: str = STAGE_QUEUED
    pipeline_stages: tuple[str, ...] = (STAGE_POLICY_DECISION, STAGE_QUEUED)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_seq": self.frame_seq,
            "timestamp_ms": self.timestamp_ms,
            "status": self.status,
            "pipeline_stages": list(self.pipeline_stages),
            "policy": self.decision.policy,
            "scope_label": self.decision.scope_label,
            "max_slice_nums": self.decision.max_slice_nums,
            "is_fresh_full_detail": self.decision.is_fresh_full_detail,
            "is_hd_frame": self.decision.is_hd_frame,
            "hd_reason": self.decision.hd_reason,
            "dropped_stale": self.dropped_stale,
            "pending_frames": self.pending_frames,
            "propagated_hd": self.propagated_hd,
        }


@dataclass(frozen=True)
class ProcessedVideoFrame:
    """Outcome of processing a single streaming video frame with full #790 scope, #796 status & commit receipt."""

    frame_seq: int
    timestamp_ms: int | float
    width: int
    height: int
    decision: FrameScheduleDecision
    total_slices: int
    cached_slices: int
    encoded_slices: int
    vit_batches_run: int
    prefill_chunks_run: int
    vit_batch_yields: int
    prefill_chunk_yields: int
    cancelled: bool
    cancel_epoch: int
    elapsed_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = STAGE_COMMITTED
    pipeline_stages: tuple[str, ...] = ()
    committed: bool = False
    committed_tokens: int = 0
    commit_receipt: VideoCommitReceipt | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {
            "frame_seq": self.frame_seq,
            "timestamp_ms": self.timestamp_ms,
            "width": self.width,
            "height": self.height,
            "status": self.status,
            "pipeline_stages": list(self.pipeline_stages),
            "committed": self.committed,
            "committed_tokens": self.committed_tokens,
            "commit_receipt": self.commit_receipt.to_dict() if self.commit_receipt is not None else None,
            "decision": self.decision.to_dict(),
            "policy": self.decision.policy,
            "scope_label": self.decision.scope_label,
            "max_slice_nums": self.decision.max_slice_nums,
            "is_fresh_full_detail": self.decision.is_fresh_full_detail,
            "is_hd_frame": self.decision.is_hd_frame,
            "hd_reason": self.decision.hd_reason,
            "total_slices": self.total_slices,
            "cached_slices": self.cached_slices,
            "encoded_slices": self.encoded_slices,
            "vit_batches_run": self.vit_batches_run,
            "prefill_chunks_run": self.prefill_chunks_run,
            "vit_batch_yields": self.vit_batch_yields,
            "prefill_chunk_yields": self.prefill_chunk_yields,
            "cancelled": self.cancelled,
            "cancel_epoch": self.cancel_epoch,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }
        if self.commit_receipt is not None:
            out["frame_id"] = self.commit_receipt.frame_id
            out["image_id"] = self.commit_receipt.image_id
        return out


def _validate_encoded_slice(item: Any) -> None:
    if item is None:
        raise OmniVideoError("Encoder callback returned None for a video slice", "video_encode_empty")
    if isinstance(item, (bytes, bytearray, memoryview)) and len(item) == 0:
        raise OmniVideoError("Encoder callback returned empty bytes for a video slice", "video_encode_empty")
    if isinstance(item, str) and not item:
        raise OmniVideoError("Encoder callback returned empty string for a video slice", "video_encode_empty")


def _extract_slice_ids(embeddings: list[Any]) -> tuple[str, ...]:
    ids: list[str] = []
    for item in embeddings:
        if isinstance(item, dict):
            sid = item.get("slice_id")
            if isinstance(sid, str) and sid:
                ids.append(sid)
        else:
            sid = getattr(item, "slice_id", None)
            if isinstance(sid, str) and sid:
                ids.append(sid)
    return tuple(ids)


def _parse_prefill_chunk_result(
    result: Any,
    *,
    session_id: str,
) -> tuple[int, str, str, tuple[str, ...], dict[str, Any], tuple[str, int, int]]:
    """Validate and normalize a real prefill callback response; rejects no-op ``None`` or foreign sessions."""
    if result is None:
        raise OmniVideoError(
            "Prefill callback returned None (no-op prefill is forbidden under #796)",
            "video_prefill_noop",
        )
    if isinstance(result, VideoCommitReceipt):
        if result.session_id and result.session_id != session_id:
            raise StatelessHttpCacheIsolationError(
                f"Cross-session prefill receipt rejected: expected {session_id!r}, got {result.session_id!r}"
            )
        if not _is_strict_int(result.committed_tokens) or result.committed_tokens <= 0:
            raise OmniVideoError(
                "Prefill receipt committed_tokens must be a positive integer",
                "video_prefill_incomplete",
            )
        fid = result.frame_id or result.image_id
        iid = result.image_id or fid
        if not fid:
            raise OmniVideoError(
                "Prefill receipt must include non-empty frame_id or image_id",
                "video_prefill_incomplete",
            )
        worker_ident = (
            str(result.worker_id or ""),
            int(result.worker_pid) if _is_strict_int(result.worker_pid) else 0,
            int(result.worker_generation) if _is_strict_int(result.worker_generation) else 0,
        )
        return result.committed_tokens, fid, iid, tuple(result.slice_ids), dict(result.metadata), worker_ident

    if isinstance(result, dict):
        res_sid = result.get("session_id")
        if res_sid is not None and res_sid != "" and res_sid != session_id:
            raise StatelessHttpCacheIsolationError(
                f"Cross-session prefill receipt rejected: expected {session_id!r}, got {res_sid!r}"
            )
        tok = result.get("committed_tokens")
        if not _is_strict_int(tok) or tok <= 0:
            raise OmniVideoError(
                "Prefill callback dict must include positive integer committed_tokens",
                "video_prefill_incomplete",
            )
        raw_fid = result.get("frame_id")
        raw_iid = result.get("image_id")
        fid = raw_fid.strip() if isinstance(raw_fid, str) else ""
        iid = raw_iid.strip() if isinstance(raw_iid, str) else ""
        fid = fid or iid
        iid = iid or fid
        raw_sids = result.get("slice_ids") or ()
        sids = tuple(str(s) for s in raw_sids if isinstance(s, str) and s) if isinstance(raw_sids, (list, tuple)) else ()
        raw_meta = result.get("metadata")
        meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        wid = str(result.get("worker_id") or meta.get("worker_id") or "")
        raw_pid = result.get("worker_pid", meta.get("worker_pid", 0))
        raw_gen = result.get("worker_generation", meta.get("worker_generation", 0))
        worker_ident = (
            wid,
            int(raw_pid) if _is_strict_int(raw_pid) else 0,
            int(raw_gen) if _is_strict_int(raw_gen) else 0,
        )
        return tok, fid, iid, sids, meta, worker_ident

    raise OmniVideoError(
        f"Prefill callback must return VideoCommitReceipt or dict, got {type(result).__name__}",
        "video_prefill_invalid",
    )


class OmniVideoStreamSession:
    """Persistent stateful omni video streaming session with policy scheduling, backpressure, cache & yielding."""

    _MAX_DECISION_HISTORY = 256
    _MAX_COMMITTED_FRAMES = 64

    def __init__(
        self,
        session_id: str,
        config: OmniVideoPolicyConfig | None = None,
        *,
        audio_gate: AudioPriorityGate | None = None,
        slice_cache: ExactTemporalSliceCache | None = None,
        encoder_fn: Callable[[list[VideoSlice], FrameScheduleDecision], list[Any]] | None = None,
        prefill_fn: Callable[[int, int, list[Any], FrameScheduleDecision], Any] | None = None,
        encode_frame_fn: Callable[[VideoFrame, FrameScheduleDecision], Any] | None = None,
        prefill_frame_fn: Callable[[Any, VideoFrame, FrameScheduleDecision], Any] | None = None,
        callbacks: OmniVideoCallbacks | None = None,
        on_reset: Callable[[str], None] | None = None,
        on_close: Callable[[str], None] | None = None,
    ) -> None:
        if not _is_valid_streaming_session_id(session_id):
            raise StatelessHttpCacheIsolationError(
                f"OmniVideoStreamSession requires a valid non-HTTP session_id, got {session_id!r}"
            )
        self._session_id = session_id
        self._config = config if config is not None else OmniVideoPolicyConfig()
        self._audio_gate = audio_gate if audio_gate is not None else AudioPriorityGate()

        if callbacks is not None:
            if not isinstance(callbacks, OmniVideoCallbacks):
                raise TypeError(f"Expected OmniVideoCallbacks, got {type(callbacks).__name__}")
            if callbacks.session_id and callbacks.session_id != session_id:
                raise StatelessHttpCacheIsolationError(
                    f"OmniVideoCallbacks bound to {callbacks.session_id!r}, not {session_id!r}"
                )
            encoder_fn = encoder_fn if encoder_fn is not None else callbacks.encode_slices
            prefill_fn = prefill_fn if prefill_fn is not None else callbacks.prefill_chunk
            encode_frame_fn = encode_frame_fn if encode_frame_fn is not None else callbacks.encode_frame
            prefill_frame_fn = prefill_frame_fn if prefill_frame_fn is not None else callbacks.prefill_frame
            on_reset = on_reset if on_reset is not None else callbacks.on_reset
            on_close = on_close if on_close is not None else callbacks.on_close

        self._encoder_fn = encoder_fn
        self._prefill_fn = prefill_fn
        self._encode_frame_fn = encode_frame_fn
        self._prefill_frame_fn = prefill_frame_fn
        self._on_reset = on_reset
        self._on_close = on_close

        if slice_cache is not None:
            if slice_cache.bound_session_id not in (None, session_id):
                raise StatelessHttpCacheIsolationError(
                    f"Provided slice_cache is bound to {slice_cache.bound_session_id!r}, not {session_id!r}"
                )
            self._slice_cache: ExactTemporalSliceCache | None = slice_cache
        elif self._config.policy == POLICY_EXACT_SLICE_CACHE:
            self._slice_cache = ExactTemporalSliceCache(
                max_bytes=self._config.cache_max_bytes,
                max_entries=self._config.cache_max_entries,
                bound_session_id=session_id,
            )
        else:
            self._slice_cache = None

        self._cond = threading.Condition(threading.RLock())
        self._pending: deque[VideoFrame] = deque()
        self._committed_frames: deque[VideoCommitReceipt] = deque(maxlen=self._MAX_COMMITTED_FRAMES)
        self._frame_seq = 0
        self._last_timestamp_ms: int | float | None = None
        self._dropped_stale_frames = 0
        self._processed_frames = 0
        self._engine_slice_hits = 0
        self._engine_slice_misses = 0
        self._engine_slice_counters_seen = False
        self._engine_slice_cache_supported: bool | None = None
        self._cancel_epoch = 0
        self._reset_epoch = 0
        self._cancel_event = threading.Event()
        self._closed = False

        # Adaptive scheduler state
        self._pending_hd = False
        self._pending_hd_reason = ""
        self._frames_since_keyframe = 0
        self._last_keyframe_ts_ms: int | float | None = None
        self._recent_decisions: deque[FrameScheduleDecision] = deque(maxlen=self._MAX_DECISION_HISTORY)

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def has_native_callbacks(self) -> bool:
        return (
            (callable(self._encoder_fn) and callable(self._prefill_fn))
            or (callable(self._encode_frame_fn) and callable(self._prefill_frame_fn))
        )

    @property
    def config(self) -> OmniVideoPolicyConfig:
        with self._cond:
            return self._config

    @property
    def audio_gate(self) -> AudioPriorityGate:
        return self._audio_gate

    @property
    def slice_cache(self) -> ExactTemporalSliceCache | None:
        with self._cond:
            return self._slice_cache

    @property
    def cache_context(self) -> SliceCacheContext:
        with self._cond:
            enabled = self._config.policy == POLICY_EXACT_SLICE_CACHE and self._slice_cache is not None
            return SliceCacheContext.for_streaming_session(
                self._session_id,
                self._slice_cache,
                cache_enabled=enabled,
            )

    @property
    def cancel_epoch(self) -> int:
        with self._cond:
            return self._cancel_epoch

    @property
    def session_reset_epoch(self) -> int:
        with self._cond:
            return self._reset_epoch

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def dropped_stale_frames(self) -> int:
        with self._cond:
            return self._dropped_stale_frames

    @property
    def pending_frames(self) -> int:
        with self._cond:
            return len(self._pending)

    @property
    def last_timestamp_ms(self) -> int | float | None:
        with self._cond:
            return self._last_timestamp_ms

    @property
    def last_frame_seq(self) -> int:
        with self._cond:
            return self._frame_seq

    @property
    def processed_frames(self) -> int:
        with self._cond:
            return self._processed_frames

    @property
    def recent_decisions(self) -> list[FrameScheduleDecision]:
        with self._cond:
            return list(self._recent_decisions)

    @property
    def committed_frames(self) -> tuple[VideoCommitReceipt, ...]:
        with self._cond:
            epoch = self._cancel_epoch
            reset_epoch = self._reset_epoch
            return tuple(
                r for r in self._committed_frames
                if (
                    r.session_id == self._session_id
                    and r.cancel_epoch == epoch
                    and r.session_reset_epoch == reset_epoch
                )
            )

    def is_receipt_current(self, receipt: VideoCommitReceipt | None) -> bool:
        """True only while session is open and ``receipt`` belongs to the active unreset epoch."""
        if receipt is None:
            return False
        with self._cond:
            if self._closed:
                return False
            if (
                receipt.session_id != self._session_id
                or receipt.cancel_epoch != self._cancel_epoch
                or receipt.session_reset_epoch != self._reset_epoch
            ):
                return False
            return any(r is receipt or r.frame_id == receipt.frame_id for r in self._committed_frames)

    @property
    def latest_commit_receipt(self) -> VideoCommitReceipt | None:
        committed = self.committed_frames
        return committed[-1] if committed else None

    def format_turn_context(self) -> tuple[str, list[dict[str, Any]]] | None:
        """Build session-scoped committed video context for injection into the next LLM turn."""
        receipts = self.committed_frames
        if not receipts:
            return None
        parts = [
            f"frame_id={r.frame_id} image_id={r.image_id} seq={r.frame_seq} "
            f"tokens={r.committed_tokens} scope={r.scope_label}"
            for r in receipts
        ]
        summary = f"[omni_video_context session_id={self._session_id} frames=[{'; '.join(parts)}]]"
        return summary, [r.to_dict() for r in receipts]

    def update_config(self, updates: dict[str, Any] | OmniVideoPolicyConfig) -> OmniVideoPolicyConfig:
        with self._cond:
            if self._closed:
                raise OmniVideoError("video session is closed", "session_closed")
            if isinstance(updates, OmniVideoPolicyConfig):
                next_cfg = updates
            else:
                next_cfg = OmniVideoPolicyConfig.from_dict(updates, base=self._config)
            old_cfg = self._config
            self._config = next_cfg
            if next_cfg.policy == POLICY_EXACT_SLICE_CACHE:
                if (
                    self._slice_cache is None
                    or old_cfg.cache_max_bytes != next_cfg.cache_max_bytes
                    or old_cfg.cache_max_entries != next_cfg.cache_max_entries
                ):
                    self._slice_cache = ExactTemporalSliceCache(
                        max_bytes=next_cfg.cache_max_bytes,
                        max_entries=next_cfg.cache_max_entries,
                        bound_session_id=self._session_id,
                    )
            while len(self._pending) > next_cfg.max_pending_frames:
                dropped = self._pending.popleft()
                self._dropped_stale_frames += 1
                if dropped.force_hd:
                    if self._pending:
                        newest = self._pending[-1]
                        if not newest.force_hd:
                            self._pending[-1] = replace(
                                newest,
                                force_hd=True,
                                hd_reason=dropped.hd_reason or "on_demand",
                            )
                    else:
                        self._pending_hd = True
                        self._pending_hd_reason = dropped.hd_reason or "on_demand"
            return next_cfg

    def request_hd(self, reason: str = "on_demand") -> dict[str, Any]:
        if not isinstance(reason, str):
            raise OmniVideoError("reason must be a string", "invalid_video_value", "reason")
        clean_reason = reason.strip() or "on_demand"
        with self._cond:
            if self._closed:
                raise OmniVideoError("video session is closed", "session_closed")
            self._pending_hd = True
            self._pending_hd_reason = clean_reason
            policy = self._config.policy
            return {
                "reason": clean_reason,
                "policy": policy,
                "pending_hd": True,
                "applied_on_next_frame": policy == POLICY_ADAPTIVE,
            }

    def _build_decision_locked(
        self,
        *,
        frame_seq: int,
        timestamp_ms: int | float,
        force_hd: bool,
        hd_reason: str,
        mutate_adaptive: bool,
    ) -> FrameScheduleDecision:
        cfg = self._config
        policy = cfg.policy
        if policy == POLICY_FULL:
            ms = cfg.full_max_slice_nums
            is_fresh = ms >= FULL_MAX_SLICE_NUMS
            return FrameScheduleDecision(
                frame_seq=frame_seq,
                timestamp_ms=timestamp_ms,
                policy=policy,
                max_slice_nums=ms,
                estimated_visual_tokens=estimate_visual_tokens(ms),
                scope_label=SCOPE_FRESH_FULL_DETAIL if is_fresh else f"full_ms{ms}",
                session_scope=POLICY_FULL,
                fidelity_class="lossless_full",
                is_fresh_full_detail=is_fresh,
                is_hd_frame=ms >= FULL_MAX_SLICE_NUMS,
                hd_reason="policy_full" if ms >= FULL_MAX_SLICE_NUMS else "",
            )
        if policy == POLICY_EXACT_SLICE_CACHE:
            ms = cfg.full_max_slice_nums
            return FrameScheduleDecision(
                frame_seq=frame_seq,
                timestamp_ms=timestamp_ms,
                policy=policy,
                max_slice_nums=ms,
                estimated_visual_tokens=estimate_visual_tokens(ms),
                scope_label=SCOPE_EXACT_SLICE_CACHE_COLD,
                session_scope=POLICY_EXACT_SLICE_CACHE,
                fidelity_class="lossless_full",
                is_fresh_full_detail=False,
                is_hd_frame=True,
                hd_reason="exact_slice_cache",
            )
        if policy == POLICY_OVERVIEW:
            ms = cfg.overview_max_slice_nums
            return FrameScheduleDecision(
                frame_seq=frame_seq,
                timestamp_ms=timestamp_ms,
                policy=policy,
                max_slice_nums=ms,
                estimated_visual_tokens=estimate_visual_tokens(ms),
                scope_label=SCOPE_OVERVIEW_MS1,
                session_scope=POLICY_OVERVIEW,
                fidelity_class="overview_reduced",
                is_fresh_full_detail=False,
                is_hd_frame=False,
                hd_reason="",
            )

        # POLICY_ADAPTIVE
        next_count = self._frames_since_keyframe + 1
        last_kf_ts = self._last_keyframe_ts_ms
        due_by_frames = next_count >= cfg.keyframe_interval_frames
        due_by_time = (
            cfg.keyframe_interval_ms is not None
            and last_kf_ts is not None
            and (timestamp_ms - last_kf_ts) >= cfg.keyframe_interval_ms
        )
        if force_hd:
            ms = cfg.full_max_slice_nums
            if mutate_adaptive:
                self._frames_since_keyframe = 0
                self._last_keyframe_ts_ms = timestamp_ms
            return FrameScheduleDecision(
                frame_seq=frame_seq,
                timestamp_ms=timestamp_ms,
                policy=policy,
                max_slice_nums=ms,
                estimated_visual_tokens=estimate_visual_tokens(ms),
                scope_label=SCOPE_ADAPTIVE_ONDEMAND_HD_MS9,
                session_scope=POLICY_ADAPTIVE,
                fidelity_class="adaptive_hd",
                is_fresh_full_detail=False,
                is_hd_frame=True,
                hd_reason=hd_reason or "on_demand",
            )
        if due_by_frames or due_by_time:
            ms = cfg.full_max_slice_nums
            if mutate_adaptive:
                self._frames_since_keyframe = 0
                self._last_keyframe_ts_ms = timestamp_ms
            return FrameScheduleDecision(
                frame_seq=frame_seq,
                timestamp_ms=timestamp_ms,
                policy=policy,
                max_slice_nums=ms,
                estimated_visual_tokens=estimate_visual_tokens(ms),
                scope_label=SCOPE_ADAPTIVE_KEYFRAME_MS9,
                session_scope=POLICY_ADAPTIVE,
                fidelity_class="adaptive_hd",
                is_fresh_full_detail=False,
                is_hd_frame=True,
                hd_reason="periodic_keyframe",
            )
        ms = cfg.overview_max_slice_nums
        if mutate_adaptive:
            self._frames_since_keyframe = next_count
            if self._last_keyframe_ts_ms is None:
                self._last_keyframe_ts_ms = timestamp_ms
        return FrameScheduleDecision(
            frame_seq=frame_seq,
            timestamp_ms=timestamp_ms,
            policy=policy,
            max_slice_nums=ms,
            estimated_visual_tokens=estimate_visual_tokens(ms),
            scope_label=SCOPE_ADAPTIVE_OVERVIEW_MS1,
            session_scope=POLICY_ADAPTIVE,
            fidelity_class="adaptive_overview",
            is_fresh_full_detail=False,
            is_hd_frame=False,
            hd_reason="",
        )

    def append_frame(
        self,
        width: int,
        height: int,
        rgb_bytes: bytes | bytearray | memoryview,
        *,
        timestamp_ms: int | float,
        force_hd: bool = False,
        hd_reason: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> AppendFrameReceipt:
        if (
            isinstance(timestamp_ms, bool)
            or not isinstance(timestamp_ms, (int, float))
            or not math.isfinite(timestamp_ms)
            or timestamp_ms < 0
        ):
            raise OmniVideoError(
                "timestamp_ms must be a finite nonnegative number",
                "non_monotonic_timestamp",
                "timestamp_ms",
            )
        ts_val: int | float = (
            int(timestamp_ms)
            if isinstance(timestamp_ms, int) or float(timestamp_ms).is_integer()
            else float(timestamp_ms)
        )
        if not _is_strict_int(width) or width <= 0:
            raise OmniVideoError("width must be a positive integer", "invalid_video_frame", "width")
        if not _is_strict_int(height) or height <= 0:
            raise OmniVideoError("height must be a positive integer", "invalid_video_frame", "height")
        if not isinstance(rgb_bytes, (bytes, bytearray, memoryview)):
            raise OmniVideoError("rgb_bytes must be bytes-like", "invalid_video_frame", "rgb_bytes")
        if not isinstance(force_hd, bool):
            raise OmniVideoError("force_hd must be a boolean", "invalid_video_frame", "force_hd")
        if not isinstance(hd_reason, str):
            raise OmniVideoError("hd_reason must be a string", "invalid_video_frame", "hd_reason")
        if metadata is not None and not isinstance(metadata, dict):
            raise OmniVideoError("metadata must be an object or null", "invalid_video_frame", "metadata")

        raw = bytes(rgb_bytes)
        expected_bytes = width * height * 3

        with self._cond:
            if self._closed:
                raise OmniVideoError("video session is closed", "session_closed")
            if len(raw) > self._config.max_frame_bytes or expected_bytes > self._config.max_frame_bytes:
                raise OmniVideoError(
                    f"video frame size ({len(raw)} bytes) exceeds max_frame_bytes ({self._config.max_frame_bytes})",
                    "invalid_video_frame",
                    "rgb_bytes",
                )
            if len(raw) != expected_bytes:
                raise OmniVideoError(
                    f"RGB payload length {len(raw)} does not match width*height*3 ({expected_bytes})",
                    "invalid_video_frame",
                    "rgb_bytes",
                )
            if self._last_timestamp_ms is not None and ts_val <= self._last_timestamp_ms:
                raise OmniVideoError(
                    f"timestamp_ms {ts_val} must be strictly greater than previous {self._last_timestamp_ms}",
                    "non_monotonic_timestamp",
                    "timestamp_ms",
                )

            eff_force_hd = force_hd
            eff_hd_reason = hd_reason.strip() if force_hd else ""
            if self._pending_hd:
                if not eff_force_hd:
                    eff_force_hd = True
                    eff_hd_reason = self._pending_hd_reason or "on_demand"
                self._pending_hd = False
                self._pending_hd_reason = ""

            dropped_stale = 0
            propagated_hd = False
            while len(self._pending) >= self._config.max_pending_frames:
                stale = self._pending.popleft()
                dropped_stale += 1
                self._dropped_stale_frames += 1
                if stale.force_hd:
                    if not eff_force_hd:
                        eff_force_hd = True
                        eff_hd_reason = stale.hd_reason or "on_demand"
                    propagated_hd = True

            self._frame_seq += 1
            self._last_timestamp_ms = ts_val
            frame = VideoFrame(
                frame_seq=self._frame_seq,
                timestamp_ms=ts_val,
                width=width,
                height=height,
                rgb_bytes=raw,
                force_hd=eff_force_hd,
                hd_reason=eff_hd_reason or ("on_demand" if eff_force_hd else ""),
                metadata=dict(metadata) if metadata else {},
                cancel_epoch=self._cancel_epoch,
                enqueued_monotonic=time.monotonic(),
            )
            self._pending.append(frame)
            preview = self._build_decision_locked(
                frame_seq=frame.frame_seq,
                timestamp_ms=frame.timestamp_ms,
                force_hd=frame.force_hd,
                hd_reason=frame.hd_reason,
                mutate_adaptive=False,
            )
            self._cond.notify_all()
            return AppendFrameReceipt(
                frame_seq=frame.frame_seq,
                timestamp_ms=frame.timestamp_ms,
                decision=preview,
                dropped_stale=dropped_stale,
                pending_frames=len(self._pending),
                propagated_hd=propagated_hd,
                status=STAGE_QUEUED,
                pipeline_stages=(STAGE_POLICY_DECISION, STAGE_QUEUED),
            )

    def drain_next_frame(self, *, timeout_s: float | None = None) -> VideoFrame | None:
        """Pop the oldest pending frame, optionally waiting up to ``timeout_s`` via Condition.wait."""
        with self._cond:
            if timeout_s is not None and not self._pending and not self._closed:
                deadline = time.monotonic() + max(0.0, float(timeout_s))
                while not self._pending and not self._closed:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)
            if self._closed or not self._pending:
                return None
            frame = self._pending.popleft()
            if self._pending_hd and not frame.force_hd:
                frame = replace(frame, force_hd=True, hd_reason=self._pending_hd_reason or "on_demand")
                self._pending_hd = False
                self._pending_hd_reason = ""
            return frame

    def _is_cancelled(
        self,
        frame_epoch: int,
        cancel_event: threading.Event | None,
        *,
        start_reset_epoch: int | None = None,
    ) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return True
        with self._cond:
            if self._closed or frame_epoch != self._cancel_epoch:
                return True
            if start_reset_epoch is not None and self._reset_epoch != start_reset_epoch:
                return True
            return False

    def process_frame(
        self,
        frame: VideoFrame,
        *,
        vit_batch_fn: Callable[[list[VideoSlice], FrameScheduleDecision], list[Any]] | None = None,
        prefill_chunk_fn: Callable[[int, int, list[Any], FrameScheduleDecision], Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ProcessedVideoFrame:
        """Process one frame strictly through real session-bound encoder + prefill callbacks (#796).

        Fails closed with ``OmniVideoError(code="video_pipeline_unwired")`` when either real callback
        is missing — NEVER generates placeholder embeddings, NEVER runs no-op prefills, and NEVER
        commits or caches partial/failed/cancelled frames.
        """
        t0 = time.monotonic()
        use_frame_callbacks = (
            vit_batch_fn is None
            and prefill_chunk_fn is None
            and callable(self._encode_frame_fn)
            and callable(self._prefill_frame_fn)
        )
        enc_fn = vit_batch_fn if vit_batch_fn is not None else self._encoder_fn
        pre_fn = prefill_chunk_fn if prefill_chunk_fn is not None else self._prefill_fn
        if not use_frame_callbacks and (not callable(enc_fn) or not callable(pre_fn)):
            raise OmniVideoError(
                "Real session-bound encoder and prefill callbacks are required to process video frames "
                "(placeholder embeddings and no-op prefills are disabled)",
                "video_pipeline_unwired",
            )

        stages: list[str] = [STAGE_POLICY_DECISION, STAGE_QUEUED]
        with self._cond:
            cfg = self._config
            session_cancel_ev = self._cancel_event
            start_reset_epoch = self._reset_epoch
            if self._closed or frame.cancel_epoch != self._cancel_epoch or (
                cancel_event is not None and cancel_event.is_set()
            ):
                preview = self._build_decision_locked(
                    frame_seq=frame.frame_seq,
                    timestamp_ms=frame.timestamp_ms,
                    force_hd=frame.force_hd,
                    hd_reason=frame.hd_reason,
                    mutate_adaptive=False,
                )
                return ProcessedVideoFrame(
                    frame_seq=frame.frame_seq,
                    timestamp_ms=frame.timestamp_ms,
                    width=frame.width,
                    height=frame.height,
                    decision=preview,
                    total_slices=0,
                    cached_slices=0,
                    encoded_slices=0,
                    vit_batches_run=0,
                    prefill_chunks_run=0,
                    vit_batch_yields=0,
                    prefill_chunk_yields=0,
                    cancelled=True,
                    cancel_epoch=self._cancel_epoch,
                    elapsed_ms=(time.monotonic() - t0) * 1000.0,
                    metadata=dict(frame.metadata),
                    status=STAGE_CANCELLED,
                    pipeline_stages=(*stages, STAGE_CANCELLED),
                    committed=False,
                    committed_tokens=0,
                    commit_receipt=None,
                )
            decision = self._build_decision_locked(
                frame_seq=frame.frame_seq,
                timestamp_ms=frame.timestamp_ms,
                force_hd=frame.force_hd,
                hd_reason=frame.hd_reason,
                mutate_adaptive=True,
            )
            cache_ctx = SliceCacheContext.for_streaming_session(
                self._session_id,
                self._slice_cache,
                cache_enabled=(cfg.policy == POLICY_EXACT_SLICE_CACHE and self._slice_cache is not None),
            )

        effective_cancel = cancel_event if cancel_event is not None else session_cancel_ev

        if use_frame_callbacks:
            return self._process_frame_native(
                frame,
                decision=decision,
                cfg=cfg,
                effective_cancel=effective_cancel,
                start_reset_epoch=start_reset_epoch,
                stages=stages,
                t0=t0,
            )

        slices = slice_rgb_frame(frame.width, frame.height, frame.rgb_bytes, max_slice_nums=decision.max_slice_nums)
        total_slices = len(slices)

        embeddings: list[Any] = [None] * total_slices
        uncached: list[tuple[int, VideoSlice, SliceCacheKey | None]] = []
        pending_cache_puts: list[tuple[SliceCacheKey, Any]] = []
        cached_slices = 0

        if decision.policy == POLICY_EXACT_SLICE_CACHE:
            for idx, sl in enumerate(slices):
                key = SliceCacheKey(
                    session_id=self._session_id,
                    slice_pixel_sha256=sl.pixel_sha256,
                    width=sl.width,
                    height=sl.height,
                    slice_index=sl.slice_index,
                    grid_cols=sl.grid_cols,
                    grid_rows=sl.grid_rows,
                    model_weights_sha256=cfg.model_weights_sha256,
                    vision_weights_sha256=cfg.vision_weights_sha256,
                    precision_mode=cfg.precision_mode,
                    max_slice_nums=decision.max_slice_nums,
                )
                cached_val = cache_ctx.lookup(key)
                if cached_val is not None:
                    embeddings[idx] = cached_val
                    cached_slices += 1
                else:
                    uncached.append((idx, sl, key))
            decision = replace(
                decision,
                scope_label=(
                    SCOPE_EXACT_SLICE_CACHE_LOSSLESS if cached_slices > 0 else SCOPE_EXACT_SLICE_CACHE_COLD
                ),
                is_fresh_full_detail=False,
                cached_slices=cached_slices,
                total_slices=total_slices,
            )
        else:
            decision = replace(decision, cached_slices=0, total_slices=total_slices)
            for idx, sl in enumerate(slices):
                uncached.append((idx, sl, None))

        vit_batches_run = 0
        vit_batch_yields = 0
        encoded_slices = 0
        prefill_chunks_run = 0
        prefill_chunk_yields = 0
        cancelled = False

        # Stage 1: Real ViT batch encoding with cooperative audio/TTS yielding between batches.
        for start in range(0, len(uncached), cfg.vit_batch_size):
            if self._is_cancelled(frame.cancel_epoch, effective_cancel, start_reset_epoch=start_reset_epoch):
                cancelled = True
                break
            if self._audio_gate.yield_for_audio(
                "vit_batch",
                cancel_event=effective_cancel,
                timeout_s=cfg.audio_yield_timeout_s,
            ):
                vit_batch_yields += 1
            if self._is_cancelled(frame.cancel_epoch, effective_cancel, start_reset_epoch=start_reset_epoch):
                cancelled = True
                break
            batch_items = uncached[start:start + cfg.vit_batch_size]
            batch_slices = [item[1] for item in batch_items]
            batch_out = enc_fn(batch_slices, decision)
            if not isinstance(batch_out, (list, tuple)) or len(batch_out) != len(batch_slices):
                got_len = len(batch_out) if isinstance(batch_out, (list, tuple)) else type(batch_out).__name__
                raise OmniVideoError(
                    f"Encoder callback returned {got_len} embeddings for {len(batch_slices)} slices",
                    "vit_batch_mismatch",
                )
            for (idx, _sl, key), emb in zip(batch_items, batch_out):
                _validate_encoded_slice(emb)
                embeddings[idx] = emb
                encoded_slices += 1
                if key is not None:
                    pending_cache_puts.append((key, emb))
            vit_batches_run += 1

        if not cancelled and self._is_cancelled(
            frame.cancel_epoch, effective_cancel, start_reset_epoch=start_reset_epoch
        ):
            cancelled = True
        if not cancelled:
            stages.append(STAGE_ENCODED)

        # Stage 2: Real prefill chunks with cooperative audio/TTS yielding between chunks.
        committed_tokens_total = 0
        receipt_frame_id = ""
        receipt_image_id = ""
        receipt_slice_ids: list[str] = []
        receipt_meta: dict[str, Any] = {}
        receipt_worker_ident: tuple[str, int, int] = ("", 0, 0)

        if not cancelled:
            total_tokens = max(1, decision.estimated_visual_tokens)
            chunk_idx = 0
            for tok_start in range(0, total_tokens, cfg.prefill_chunk_tokens):
                if self._is_cancelled(frame.cancel_epoch, effective_cancel, start_reset_epoch=start_reset_epoch):
                    cancelled = True
                    break
                if self._audio_gate.yield_for_audio(
                    "prefill_chunk",
                    cancel_event=effective_cancel,
                    timeout_s=cfg.audio_yield_timeout_s,
                ):
                    prefill_chunk_yields += 1
                if self._is_cancelled(frame.cancel_epoch, effective_cancel, start_reset_epoch=start_reset_epoch):
                    cancelled = True
                    break
                chunk_tokens = min(cfg.prefill_chunk_tokens, total_tokens - tok_start)
                chunk_res = pre_fn(chunk_idx, chunk_tokens, embeddings, decision)
                c_tok, c_fid, c_iid, c_sids, c_meta, c_wident = _parse_prefill_chunk_result(
                    chunk_res, session_id=self._session_id
                )
                committed_tokens_total += c_tok
                if c_fid:
                    receipt_frame_id = c_fid
                if c_iid:
                    receipt_image_id = c_iid
                for sid in c_sids:
                    if sid not in receipt_slice_ids:
                        receipt_slice_ids.append(sid)
                if c_meta:
                    receipt_meta.update(c_meta)
                if c_wident[0]:
                    receipt_worker_ident = c_wident
                prefill_chunks_run += 1
                chunk_idx += 1

        if not cancelled:
            if prefill_chunks_run <= 0 or committed_tokens_total <= 0 or not (receipt_frame_id or receipt_image_id):
                raise OmniVideoError(
                    "Prefill callback did not produce a valid commit receipt with frame_id/image_id "
                    "and positive committed_tokens",
                    "video_prefill_incomplete",
                )
            stages.append(STAGE_PREFILLED)

        validate_no_scope_conflation((decision,))

        # Stage 3: Atomic session commit (only if not cancelled/reset/closed during encode or prefill).
        commit_receipt: VideoCommitReceipt | None = None
        with self._cond:
            if (
                cancelled
                or self._closed
                or frame.cancel_epoch != self._cancel_epoch
                or self._reset_epoch != start_reset_epoch
                or (effective_cancel is not None and effective_cancel.is_set())
            ):
                cancelled = True
                final_stages = (*stages, STAGE_CANCELLED)
                final_status = STAGE_CANCELLED
                cur_epoch = self._cancel_epoch
            else:
                final_sids = tuple(receipt_slice_ids) if receipt_slice_ids else _extract_slice_ids(embeddings)
                final_fid = receipt_frame_id or receipt_image_id
                final_iid = receipt_image_id or final_fid
                commit_receipt = VideoCommitReceipt(
                    session_id=self._session_id,
                    frame_seq=frame.frame_seq,
                    frame_id=final_fid,
                    image_id=final_iid,
                    timestamp_ms=frame.timestamp_ms,
                    committed_tokens=committed_tokens_total,
                    slice_ids=final_sids,
                    scope_label=decision.scope_label,
                    policy=decision.policy,
                    max_slice_nums=decision.max_slice_nums,
                    cached_slices=cached_slices,
                    total_slices=total_slices,
                    cancel_epoch=self._cancel_epoch,
                    session_reset_epoch=self._reset_epoch,
                    worker_id=receipt_worker_ident[0],
                    worker_pid=receipt_worker_ident[1],
                    worker_generation=receipt_worker_ident[2],
                    metadata=receipt_meta,
                )
                # Only cache real encoder outputs once the frame actually commits cleanly.
                for key, emb in pending_cache_puts:
                    cache_ctx.put(key, emb)
                self._committed_frames.append(commit_receipt)
                self._processed_frames += 1
                self._recent_decisions.append(decision)
                final_stages = (*stages, STAGE_COMMITTED)
                final_status = STAGE_COMMITTED
                cur_epoch = self._cancel_epoch

        return ProcessedVideoFrame(
            frame_seq=frame.frame_seq,
            timestamp_ms=frame.timestamp_ms,
            width=frame.width,
            height=frame.height,
            decision=decision,
            total_slices=total_slices,
            cached_slices=cached_slices,
            encoded_slices=encoded_slices,
            vit_batches_run=vit_batches_run,
            prefill_chunks_run=prefill_chunks_run,
            vit_batch_yields=vit_batch_yields,
            prefill_chunk_yields=prefill_chunk_yields,
            cancelled=cancelled,
            cancel_epoch=cur_epoch,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            metadata=dict(frame.metadata),
            status=final_status,
            pipeline_stages=final_stages,
            committed=commit_receipt is not None,
            committed_tokens=commit_receipt.committed_tokens if commit_receipt is not None else 0,
            commit_receipt=commit_receipt,
        )

    def _process_frame_native(
        self,
        frame: VideoFrame,
        *,
        decision: FrameScheduleDecision,
        cfg: OmniVideoPolicyConfig,
        effective_cancel: threading.Event,
        start_reset_epoch: int,
        stages: list[str],
        t0: float,
    ) -> ProcessedVideoFrame:
        """Whole-frame EngineWorker-backed encode + prefill path (W75M5M-Server / #796 epoch-guarded)."""
        enc_frame_fn = self._encode_frame_fn
        pre_frame_fn = self._prefill_frame_fn
        if not callable(enc_frame_fn) or not callable(pre_frame_fn):
            raise OmniVideoError(
                "Real session-bound frame encoder and prefill callbacks are required",
                "video_pipeline_unwired",
            )

        vit_batches_run = 0
        vit_batch_yields = 0
        prefill_chunks_run = 0
        prefill_chunk_yields = 0
        total_slices = 1
        cached_slices = 0
        encoded_slices = 0
        cancelled = False

        # Stage 1: Cooperative audio yield + real whole-frame EngineWorker registration (SR/IS or I).
        if self._is_cancelled(frame.cancel_epoch, effective_cancel, start_reset_epoch=start_reset_epoch):
            cancelled = True
        else:
            if self._audio_gate.yield_for_audio(
                "vit_batch",
                cancel_event=effective_cancel,
                timeout_s=cfg.audio_yield_timeout_s,
            ):
                vit_batch_yields += 1
            if self._is_cancelled(frame.cancel_epoch, effective_cancel, start_reset_epoch=start_reset_epoch):
                cancelled = True

        encoded_pic: Any = None
        if not cancelled:
            encoded_pic = enc_frame_fn(frame, decision)
            if encoded_pic is None:
                raise OmniVideoError(
                    "Native frame encoder callback returned None",
                    "video_encode_empty",
                )
            vit_batches_run = 1
            if isinstance(encoded_pic, dict):
                raw_chunks = encoded_pic.get("chunks") or ()
                total_slices = len(raw_chunks) if isinstance(raw_chunks, (list, tuple)) and raw_chunks else 1
                is_cached = bool(encoded_pic.get("cached", False))
                raw_sh = encoded_pic.get("slice_hits")
                raw_sm = encoded_pic.get("slice_misses")
                raw_st = encoded_pic.get("slice_total")
                raw_sc_sup = encoded_pic.get("engine_slice_cache_supported")
            else:
                raw_chunks = getattr(encoded_pic, "chunks", ()) or ()
                total_slices = len(raw_chunks) if raw_chunks else 1
                is_cached = bool(getattr(encoded_pic, "cached", False))
                raw_sh = getattr(encoded_pic, "slice_hits", None)
                raw_sm = getattr(encoded_pic, "slice_misses", None)
                raw_st = getattr(encoded_pic, "slice_total", None)
                raw_sc_sup = getattr(encoded_pic, "engine_slice_cache_supported", None)

            if _is_strict_int(raw_st) and raw_st > 0:
                total_slices = max(total_slices, raw_st)
            if _is_strict_int(raw_sh) and raw_sh >= 0:
                cached_slices = min(raw_sh, total_slices)
                encoded_slices = (
                    raw_sm if (_is_strict_int(raw_sm) and raw_sm >= 0) else max(0, total_slices - cached_slices)
                )
            else:
                cached_slices = total_slices if is_cached else 0
                encoded_slices = 0 if is_cached else total_slices
            if decision.policy == POLICY_EXACT_SLICE_CACHE:
                decision = replace(
                    decision,
                    scope_label=(
                        SCOPE_EXACT_SLICE_CACHE_LOSSLESS if cached_slices > 0 else SCOPE_EXACT_SLICE_CACHE_COLD
                    ),
                    is_fresh_full_detail=False,
                    cached_slices=cached_slices,
                    total_slices=total_slices,
                )
            else:
                decision = replace(decision, cached_slices=cached_slices, total_slices=total_slices)
            with self._cond:
                if isinstance(raw_sc_sup, bool):
                    self._engine_slice_cache_supported = raw_sc_sup
                if _is_strict_int(raw_sh) and raw_sh >= 0:
                    self._engine_slice_counters_seen = True
                    self._engine_slice_hits += raw_sh
                    if _is_strict_int(raw_sm) and raw_sm >= 0:
                        self._engine_slice_misses += raw_sm
                    else:
                        self._engine_slice_misses += max(0, total_slices - cached_slices)
            # Re-check reset/clear epoch immediately after encode_frame() returns before prefill!
            if self._is_cancelled(frame.cancel_epoch, effective_cancel, start_reset_epoch=start_reset_epoch):
                cancelled = True
            else:
                stages.append(STAGE_ENCODED)

        # Stage 2: Cooperative audio yield + real visual framing / commit callback.
        committed_tokens_total = 0
        receipt_frame_id = ""
        receipt_image_id = ""
        receipt_slice_ids: tuple[str, ...] = ()
        receipt_meta: dict[str, Any] = {}
        receipt_worker_ident: tuple[str, int, int] = ("", 0, 0)

        if not cancelled:
            if self._is_cancelled(frame.cancel_epoch, effective_cancel, start_reset_epoch=start_reset_epoch):
                cancelled = True
            else:
                if self._audio_gate.yield_for_audio(
                    "prefill_chunk",
                    cancel_event=effective_cancel,
                    timeout_s=cfg.audio_yield_timeout_s,
                ):
                    prefill_chunk_yields += 1
                if self._is_cancelled(frame.cancel_epoch, effective_cancel, start_reset_epoch=start_reset_epoch):
                    cancelled = True

        if not cancelled:
            pre_res = pre_frame_fn(encoded_pic, frame, decision)
            c_tok, c_fid, c_iid, c_sids, c_meta, c_wident = _parse_prefill_chunk_result(
                pre_res, session_id=self._session_id
            )
            committed_tokens_total = c_tok
            receipt_frame_id = c_fid
            receipt_image_id = c_iid
            receipt_slice_ids = c_sids
            receipt_meta = c_meta
            receipt_worker_ident = c_wident
            prefill_chunks_run = 1
            if committed_tokens_total <= 0 or not (receipt_frame_id or receipt_image_id):
                raise OmniVideoError(
                    "Native frame prefill callback did not produce a valid commit receipt",
                    "video_prefill_incomplete",
                )
            stages.append(STAGE_PREFILLED)

        validate_no_scope_conflation((decision,))

        # Stage 3: Atomic session commit (re-checks cancellation/reset_epoch/close under lock).
        commit_receipt: VideoCommitReceipt | None = None
        with self._cond:
            if (
                cancelled
                or self._closed
                or frame.cancel_epoch != self._cancel_epoch
                or self._reset_epoch != start_reset_epoch
                or (effective_cancel is not None and effective_cancel.is_set())
            ):
                cancelled = True
                final_stages = (*stages, STAGE_CANCELLED)
                final_status = STAGE_CANCELLED
                cur_epoch = self._cancel_epoch
            else:
                final_fid = receipt_frame_id or receipt_image_id
                final_iid = receipt_image_id or final_fid
                commit_receipt = VideoCommitReceipt(
                    session_id=self._session_id,
                    frame_seq=frame.frame_seq,
                    frame_id=final_fid,
                    image_id=final_iid,
                    timestamp_ms=frame.timestamp_ms,
                    committed_tokens=committed_tokens_total,
                    slice_ids=receipt_slice_ids,
                    scope_label=decision.scope_label,
                    policy=decision.policy,
                    max_slice_nums=decision.max_slice_nums,
                    cached_slices=cached_slices,
                    total_slices=total_slices,
                    cancel_epoch=self._cancel_epoch,
                    session_reset_epoch=self._reset_epoch,
                    worker_id=receipt_worker_ident[0],
                    worker_pid=receipt_worker_ident[1],
                    worker_generation=receipt_worker_ident[2],
                    metadata=receipt_meta,
                )
                self._committed_frames.append(commit_receipt)
                self._processed_frames += 1
                self._recent_decisions.append(decision)
                final_stages = (*stages, STAGE_COMMITTED)
                final_status = STAGE_COMMITTED
                cur_epoch = self._cancel_epoch

        return ProcessedVideoFrame(
            frame_seq=frame.frame_seq,
            timestamp_ms=frame.timestamp_ms,
            width=frame.width,
            height=frame.height,
            decision=decision,
            total_slices=total_slices,
            cached_slices=cached_slices,
            encoded_slices=encoded_slices,
            vit_batches_run=vit_batches_run,
            prefill_chunks_run=prefill_chunks_run,
            vit_batch_yields=vit_batch_yields,
            prefill_chunk_yields=prefill_chunk_yields,
            cancelled=cancelled,
            cancel_epoch=cur_epoch,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            metadata=dict(frame.metadata),
            status=final_status,
            pipeline_stages=final_stages,
            committed=commit_receipt is not None,
            committed_tokens=commit_receipt.committed_tokens if commit_receipt is not None else 0,
            commit_receipt=commit_receipt,
        )

    def cancel(self, reason: str = "client_cancelled") -> int:
        """Increment cancel & reset epochs, drop pending & committed frame context, signal cancel_event, wake waiters."""
        _ = reason
        with self._cond:
            self._cancel_epoch += 1
            self._reset_epoch += 1
            self._cancel_event.set()
            self._cancel_event = threading.Event()
            self._pending.clear()
            self._committed_frames.clear()
            self._pending_hd = False
            self._pending_hd_reason = ""
            epoch = self._cancel_epoch
            on_reset = self._on_reset
            self._cond.notify_all()
        self._audio_gate.wake_waiters()
        if callable(on_reset):
            on_reset(self._session_id)
        return epoch

    def reset(self, reason: str = "session_reset") -> int:
        """Full session video reset: bump epochs, cancel in-flight work, clear committed context, cache & counters."""
        _ = reason
        with self._cond:
            self._cancel_epoch += 1
            self._reset_epoch += 1
            self._cancel_event.set()
            self._cancel_event = threading.Event()
            self._pending.clear()
            self._committed_frames.clear()
            self._pending_hd = False
            self._pending_hd_reason = ""
            self._frames_since_keyframe = 0
            self._last_keyframe_ts_ms = None
            if self._slice_cache is not None:
                self._slice_cache.clear()
            epoch = self._cancel_epoch
            on_reset = self._on_reset
            self._cond.notify_all()
        self._audio_gate.wake_waiters()
        if callable(on_reset):
            on_reset(self._session_id)
        return epoch

    def close(self) -> None:
        """Cancel in-flight work, bump epochs, clear pending frames, committed context & slice cache, mark closed."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cancel_epoch += 1
            self._reset_epoch += 1
            self._cancel_event.set()
            self._pending.clear()
            self._committed_frames.clear()
            self._pending_hd = False
            self._pending_hd_reason = ""
            if self._slice_cache is not None:
                self._slice_cache.clear()
            on_close = self._on_close
            self._cond.notify_all()
        self._audio_gate.wake_waiters()
        if callable(on_close):
            on_close(self._session_id)

    def public_config(self) -> dict[str, Any]:
        with self._cond:
            cfg = self._config.to_public_dict()
            cfg["native_callbacks_wired"] = self.has_native_callbacks
            return cfg

    def stats(self) -> dict[str, Any]:
        with self._cond:
            return {
                "session_id": self._session_id,
                "policy": self._config.policy,
                "closed": self._closed,
                "native_callbacks_wired": self.has_native_callbacks,
                "frame_seq": self._frame_seq,
                "last_timestamp_ms": self._last_timestamp_ms,
                "pending_frames": len(self._pending),
                "committed_frames": len(self._committed_frames),
                "processed_frames": self._processed_frames,
                "dropped_stale_frames": self._dropped_stale_frames,
                "cancel_epoch": self._cancel_epoch,
                "session_reset_epoch": self._reset_epoch,
                "audio_gate": self._audio_gate.stats(),
                "slice_cache": self._slice_cache.stats() if self._slice_cache is not None else None,
                "engine_slice_cache": {
                    "supported": self._engine_slice_cache_supported,
                    "counters_seen": self._engine_slice_counters_seen,
                    "hits": self._engine_slice_hits if self._engine_slice_counters_seen else None,
                    "misses": self._engine_slice_misses if self._engine_slice_counters_seen else None,
                },
            }


__all__ = [
    "POLICY_FULL",
    "POLICY_EXACT_SLICE_CACHE",
    "POLICY_OVERVIEW",
    "POLICY_ADAPTIVE",
    "POLICY_ADAPTIVE_OVERVIEW",
    "VALID_VIDEO_POLICIES",
    "FULL_MAX_SLICE_NUMS",
    "OVERVIEW_MAX_SLICE_NUMS",
    "FULL_ESTIMATED_VISUAL_TOKENS",
    "OVERVIEW_ESTIMATED_VISUAL_TOKENS",
    "DEFAULT_KEYFRAME_INTERVAL_FRAMES",
    "DEFAULT_CACHE_MAX_BYTES",
    "DEFAULT_CACHE_MAX_ENTRIES",
    "DEFAULT_MAX_PENDING_FRAMES",
    "MIN_PENDING_FRAMES",
    "MAX_PENDING_FRAMES",
    "DEFAULT_MAX_FRAME_BYTES",
    "DEFAULT_PRECISION_MODE",
    "DEFAULT_VIT_BATCH_SIZE",
    "DEFAULT_PREFILL_CHUNK_TOKENS",
    "DEFAULT_AUDIO_YIELD_TIMEOUT_S",
    "STATELESS_HTTP_SESSION_PREFIX",
    "SCOPE_FRESH_FULL_DETAIL",
    "SCOPE_EXACT_SLICE_CACHE_LOSSLESS",
    "SCOPE_EXACT_SLICE_CACHE_COLD",
    "SCOPE_OVERVIEW_MS1",
    "SCOPE_ADAPTIVE_OVERVIEW_MS1",
    "SCOPE_ADAPTIVE_KEYFRAME_MS9",
    "SCOPE_ADAPTIVE_ONDEMAND_HD_MS9",
    "STAGE_POLICY_DECISION",
    "STAGE_QUEUED",
    "STAGE_ENCODED",
    "STAGE_PREFILLED",
    "STAGE_COMMITTED",
    "STAGE_REJECTED",
    "STAGE_CANCELLED",
    "STAGE_FAILED",
    "VideoPolicy",
    "VideoFrameStatus",
    "OmniVideoError",
    "StatelessHttpCacheIsolationError",
    "OmniVideoPolicyConfig",
    "SliceCacheKey",
    "ExactTemporalSliceCache",
    "SliceCacheContext",
    "FrameScheduleDecision",
    "AudioPriorityGate",
    "VideoSlice",
    "OmniVideoCallbacks",
    "VideoCommitReceipt",
    "VideoFrame",
    "AppendFrameReceipt",
    "ProcessedVideoFrame",
    "OmniVideoStreamSession",
    "estimate_visual_tokens",
    "hash_slice_rgb_bytes",
    "choose_slice_grid",
    "slice_rgb_frame",
    "validate_no_scope_conflation",
]
